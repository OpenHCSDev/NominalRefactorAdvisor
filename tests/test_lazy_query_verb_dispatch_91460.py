"""Regression tests for 91460: lazy single-verb QueryVerb dispatch avoids audit-verb startup."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from nominal_refactor_advisor.query import (
    _extract_requested_verb,
    _query_verb_module_index,
    registered_query_verbs,
)


def test_extract_requested_verb_skips_global_flags_and_preserves_top_level_help_91460() -> None:
    assert _extract_requested_verb(["symbol", "Foo", "--root", "pkg/a.py", "--source"]) == "symbol"
    assert _extract_requested_verb(["--root", "pkg/a.py", "--json", "symbol", "Foo"]) == "symbol"
    assert _extract_requested_verb(["--with", "other", "mro", "Bar"]) == "mro"
    assert _extract_requested_verb(["--help"]) is None
    assert _extract_requested_verb(["-h"]) is None
    assert _extract_requested_verb(["symbol", "--help"]) == "symbol"


def test_query_verb_module_index_covers_all_registered_verbs_91460() -> None:
    indexed = _query_verb_module_index()
    registered = registered_query_verbs()
    for verb_name, verb_cls in registered.items():
        assert indexed.get(verb_name) == verb_cls.__module__


def test_symbol_query_does_not_import_audit_or_leverage_verbs_91460(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text(
        "class ObjectLabelValue:\n    value: int = 1\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(repo_root)
    )
    probe = f"""
import json, sys
from nominal_refactor_advisor.query import run_query_argv
code = run_query_argv(["symbol", "ObjectLabelValue", "--root", {str(target)!r}, "--source", "--no-cache"])
loaded_verbs = sorted(
    name for name in sys.modules
    if name.startswith("nominal_refactor_advisor.query_verbs.")
)
print("MARKER:" + json.dumps({{"code": code, "loaded_verbs": loaded_verbs}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    marker_line = next(line for line in proc.stdout.splitlines() if line.startswith("MARKER:"))
    data = json.loads(marker_line.removeprefix("MARKER:"))
    assert data["code"] == 0
    assert "nominal_refactor_advisor.query_verbs.structure" in data["loaded_verbs"]
    assert "nominal_refactor_advisor.query_verbs.audit" not in data["loaded_verbs"]
    assert "nominal_refactor_advisor.query_verbs.leverage" not in data["loaded_verbs"]
    assert "nominal_refactor_advisor.query_verbs.analysis" not in data["loaded_verbs"]


def test_symbol_query_does_not_import_audit_or_codemod_engine_100351(tmp_path: Path) -> None:
    target = tmp_path / "sample.py"
    target.write_text(
        "class ObjectLabelValue:\n    value: int = 1\n",
        encoding="utf-8",
    )
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = (
        f"{repo_root}{os.pathsep}{existing_pythonpath}"
        if existing_pythonpath
        else str(repo_root)
    )
    probe = f"""
import json, sys
from nominal_refactor_advisor.query import run_query_argv
code = run_query_argv(["symbol", "ObjectLabelValue", "--root", {str(target)!r}, "--source", "--no-cache"])
loaded = sorted(
    name for name in sys.modules
    if name.startswith("nominal_refactor_advisor.")
)
print("MARKER:" + json.dumps({{"code": code, "loaded": loaded}}))
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    marker_line = next(line for line in proc.stdout.splitlines() if line.startswith("MARKER:"))
    data = json.loads(marker_line.removeprefix("MARKER:"))
    loaded = set(data["loaded"])
    assert data["code"] == 0
    assert "nominal_refactor_advisor.query_verbs.structure" in loaded
    assert "nominal_refactor_advisor.query_stale_references" in loaded
    assert "nominal_refactor_advisor.query_verbs.stale_members" not in loaded
    assert "nominal_refactor_advisor.codemod_composed_imports" not in loaded
    assert "nominal_refactor_advisor.codemod_source_edits" not in loaded
    assert "nominal_refactor_advisor.analysis" not in loaded
    assert not any(
        m == "nominal_refactor_advisor.audit" or m.startswith("nominal_refactor_advisor.audit.")
        for m in loaded
    )
