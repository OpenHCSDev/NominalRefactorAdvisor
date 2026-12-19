from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from nominal_refactor_advisor.query import _build_query_parser, registered_query_verbs, run_query_argv
from nominal_refactor_advisor.query_fast_absent import ABSENT_CLASS_PRECHECK, ABSENT_SYMBOL_PRECHECK, run_fast_absent_precheck
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.external_deps import ExternalDepsQueryVerb
from nominal_refactor_advisor.query_verbs.mro import MroQueryVerb
from nominal_refactor_advisor.query_verbs.structure import SymbolQueryVerb
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory


def _make_repo(tmp_path: Path, count: int = 35) -> Path:
    repo = tmp_path / "repo"
    pkg = repo / "pkg"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for idx in range(count):
        (pkg / f"mod_{idx}.py").write_text(
            f"class ArrayPipeMainWindow{idx}:\n    def render_{idx}(self) -> int:\n        return {idx}\n",
            encoding="utf-8",
        )
    return repo


def test_positional_root_uses_execution_working_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    caller_cwd = tmp_path / "caller_repo"
    sub_root = caller_cwd / "external" / "arraypipe" / "src"
    sub_root.mkdir(parents=True)
    (sub_root / "app.py").write_text("class ArrayPipeMainWindow:\n    pass\n", encoding="utf-8")

    daemon_cwd = tmp_path / "daemon_cwd"
    daemon_cwd.mkdir()
    monkeypatch.chdir(daemon_cwd)

    parser = _build_query_parser(registered_query_verbs())
    args = parser.parse_args(["mro", "BaseMainWindow", "external/arraypipe/src", "--json"])
    with ExecutionWorkingDirectory.activated(caller_cwd):
        assert MroQueryVerb.target_tokens(args) == ("BaseMainWindow",)
        assert MroQueryVerb.resolve_root(args) == sub_root.resolve()

    file_args = parser.parse_args(["mro", "BaseMainWindow", "external/arraypipe/src/app.py"])
    with ExecutionWorkingDirectory.activated(caller_cwd):
        with pytest.raises(ValueError, match="Positional file target"):
            MroQueryVerb.resolve_root(file_args)

    ext_args = parser.parse_args(["external-deps", "--pkg", "numpy", "external/arraypipe/src"])
    with ExecutionWorkingDirectory.activated(caller_cwd):
        assert ExternalDepsQueryVerb.resolve_root(ext_args) == sub_root.resolve()


def test_fast_absent_classes_short_circuits_without_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    def _forbid_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("RepositoryQueryIndex.load should not be called for absent class")

    monkeypatch.setattr(RepositoryQueryIndex, "load", classmethod(_forbid_load))
    code = run_query_argv(
        ["mro", "BaseMainWindow", str(repo), "--no-cache", "--json"],
        use_heavy_run=False,
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "not_found"
    assert payload["kind"] == "class"
    assert payload["target"] == "BaseMainWindow"
    assert str(repo.resolve()) in payload["read_roots"]
    assert any(name.startswith("ArrayPipeMainWindow") for name in payload.get("suggestions", ()))


def test_fast_absent_symbols_short_circuits_without_compiling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = _make_repo(tmp_path)

    def _forbid_load(*args: object, **kwargs: object) -> object:
        raise AssertionError("RepositoryQueryIndex.load should not be called for absent symbol")

    monkeypatch.setattr(RepositoryQueryIndex, "load", classmethod(_forbid_load))
    code = run_query_argv(
        ["symbol", "ConfigReferenceRstRenderer", str(repo), "--no-cache", "--json"],
        use_heavy_run=False,
    )
    assert code == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"] == "not_found"
    assert payload["kind"] == "symbol"
    assert payload["target"] == "ConfigReferenceRstRenderer"
    assert str(repo.resolve()) in payload["read_roots"]


def test_fast_absent_falls_back_on_nfkc_unicode_and_non_utf8(tmp_path: Path) -> None:
    repo = _make_repo(tmp_path)
    # Mathematical bold "Foo" NFKC-normalizes to "Foo" in Python 3 identifiers.
    (repo / "pkg" / "unicode_mod.py").write_text("class \U0001d405\U0001d428\U0001d428:\n    pass\n", encoding="utf-8")
    assert run_fast_absent_precheck(ABSENT_CLASS_PRECHECK, repo, ("Foo",), min_files=1) is None

    repo2 = _make_repo(tmp_path / "latin1")
    (repo2 / "pkg" / "latin1_mod.py").write_bytes(b"# -*- coding: latin-1 -*-\n# caf\xe9\n")
    assert run_fast_absent_precheck(ABSENT_CLASS_PRECHECK, repo2, ("TotallyAbsent",), min_files=1) is None


def test_fast_absent_symbols_follows_reexported_external_base(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ext_root = tmp_path / "ext_site"
    ext_pkg = ext_root / "fake_ext_pkg_98026"
    ext_pkg.mkdir(parents=True)
    (ext_pkg / "__init__.py").write_text("from .core import ExtWidget\n", encoding="utf-8")
    (ext_pkg / "core.py").write_text(
        "class ExtWidget:\n    def inherited_ext_method(self) -> None:\n        pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(ext_root))
    sys.modules.pop("fake_ext_pkg_98026", None)
    sys.modules.pop("fake_ext_pkg_98026.core", None)

    repo = _make_repo(tmp_path)
    (repo / "pkg" / "child.py").write_text(
        "from fake_ext_pkg_98026 import ExtWidget\n\nclass MyChild(ExtWidget):\n    pass\n",
        encoding="utf-8",
    )
    # Must fall back (return None) because inherited_ext_method exists on re-exported ExtWidget.
    assert (
        run_fast_absent_precheck(
            ABSENT_SYMBOL_PRECHECK, repo, ("inherited_ext_method",), min_files=1
        )
        is None
    )
    # Completely absent symbol still fast-rejects even with external base present.
    absent = run_fast_absent_precheck(
        ABSENT_SYMBOL_PRECHECK, repo, ("DefinitelyMissingSymbol98026",), min_files=1
    )
    assert absent is not None
    assert absent[0].exit_code == 1
