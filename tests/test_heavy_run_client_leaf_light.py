"""Verify heavy_run_client stays leaf-light (Stage 2 / #89396)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from nominal_refactor_advisor.heavy_run_envelope import ActivatedCorpus, SubmittedInputReceipt
from nominal_refactor_advisor.submission_inputs import SubmittedSourceCorpus


_FORBIDDEN_TRANSITIVE_MODULES = (
    "nominal_refactor_advisor.analysis_scope",
    "nominal_refactor_advisor.submission_inputs",
    "nominal_refactor_advisor.installed_source",
    "nominal_refactor_advisor.ast_tools",
    "nominal_refactor_advisor.query_index",
    "tree_sitter",
    "tree_sitter_python",
)


def test_heavy_run_client_import_is_leaf_light() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else str(repo_root)
    probe = (
        "import json, sys; "
        "import nominal_refactor_advisor.heavy_run_client; "
        "print(json.dumps(sorted(sys.modules)))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", probe],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    loaded = set(json.loads(completed.stdout))
    leaked = [mod for mod in _FORBIDDEN_TRANSITIVE_MODULES if mod in loaded]
    assert leaked == [], f"heavy_run_client pulled in heavy modules: {leaked}"


def test_submitted_source_corpus_implements_activated_corpus() -> None:
    assert issubclass(SubmittedSourceCorpus, ActivatedCorpus)
    receipt = SubmittedInputReceipt(roots=(Path("."),), module_count=1, source_bytes=12)
    assert receipt.module_count == 1
