"""Regression tests for resolving relative positional query roots via ExecutionWorkingDirectory (#98026)."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.query import parse_query_argv


def test_batch_verb_positional_relative_root_uses_execution_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In a resident worker whose OS cwd differs from caller cwd, trailing relative ROOT still scopes the query."""
    caller_repo = tmp_path / "caller_repo"
    sub_root = caller_repo / "external" / "arraypipe" / "src"
    sub_root.mkdir(parents=True)

    worker_cwd = tmp_path / "worker_cwd"
    worker_cwd.mkdir()
    monkeypatch.chdir(worker_cwd)

    with ExecutionWorkingDirectory.activated(caller_repo):
        verb_cls, args = parse_query_argv(("mro", "BaseMainWindow", "external/arraypipe/src", "--json"))
        assert verb_cls.target_tokens(args) == ("BaseMainWindow",)
        assert verb_cls.resolve_root(args).resolve() == sub_root.resolve()


def test_batch_verb_rejects_relative_file_target_under_execution_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Relative file path passed positionally is still detected via ExecutionWorkingDirectory."""
    caller_repo = tmp_path / "caller_repo"
    caller_repo.mkdir()
    target_file = caller_repo / "mod.py"
    target_file.write_text("class A: pass\n", encoding="utf-8")

    worker_cwd = tmp_path / "worker_cwd"
    worker_cwd.mkdir()
    monkeypatch.chdir(worker_cwd)

    with ExecutionWorkingDirectory.activated(caller_repo):
        with pytest.raises(ValueError, match="pass a file root explicitly with --root FILE"):
            parse_query_argv(("symbol", "A", "mod.py"))


def test_external_deps_relative_directory_uses_execution_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`nra query external-deps <rel-dir>` resolves via ExecutionWorkingDirectory inside a resident worker."""
    caller_repo = tmp_path / "caller_repo"
    sub_root = caller_repo / "pkg"
    sub_root.mkdir(parents=True)

    worker_cwd = tmp_path / "worker_cwd"
    worker_cwd.mkdir()
    monkeypatch.chdir(worker_cwd)

    with ExecutionWorkingDirectory.activated(caller_repo):
        verb_cls, args = parse_query_argv(("external-deps", "pkg", "--pkg", "numpy"))
        assert verb_cls.resolve_root(args).resolve() == sub_root.resolve()
