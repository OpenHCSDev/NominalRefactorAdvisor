from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.cli_diff_specs import (
    DiffRequestInvocation,
    _build_thin_diff_parser,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.diff_base import run_diff_base_analysis
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_nested_packaging_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "openhcs"
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    (repo / "pyproject.toml").write_text('[project]\nname = "openhcs"\n', encoding="utf-8")
    (repo / "openhcs").mkdir()
    (repo / "openhcs" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "openhcs" / "core.py").write_text("VALUE = 1\n", encoding="utf-8")

    nested_pkg = repo / "packaging" / "mcpb" / "openhcs"
    (nested_pkg / "server").mkdir(parents=True)
    (nested_pkg / "pyproject.toml").write_text('[project]\nname = "openhcs-mcpb"\n', encoding="utf-8")
    entry = nested_pkg / "server" / "main.py"
    entry.write_text("def run() -> int:\n    return 1\n", encoding="utf-8")

    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, entry


def _build_invocation(argv: tuple[str, ...]) -> DiffRequestInvocation:
    parsed = _build_thin_diff_parser().parse_args(list(argv))
    return DiffRequestInvocation(args=parsed, argv=argv)


def test_nested_packaging_diff_captures_git_repo_root_and_runs(tmp_path: Path) -> None:
    """Regression for #99544: diffing a nested-pyproject packaging entry captures the Git repo root."""
    repo, entry = _init_nested_packaging_repo(tmp_path)
    entry.write_text("def run() -> int:\n    return 2\n", encoding="utf-8")

    # Sanity-check the triggering precondition: DeclaredRoot stops at the nested pyproject.toml.
    assert DeclaredRoot.enclosing_repo_root(entry) == (repo / "packaging" / "mcpb" / "openhcs").resolve()

    argv = ("packaging/mcpb/openhcs/server/main.py", "--diff-base", "main", "--no-economics", "--analysis-workers", "1")
    with ExecutionWorkingDirectory.activated(repo):
        request = _build_invocation(argv).create_request()

    resolved_repo = repo.resolve()
    assert resolved_repo in request.reader_roots

    corpus = request.capture_inputs()
    with (
        ExecutionWorkingDirectory.activated(repo),
        corpus.activated(),
        request.diff_inputs.activated(),
    ):
        report = run_diff_base_analysis(
            tuple(Path(path) for path in request.diff_inputs.invocation.requested_paths),
            base_ref="main",
            config=DetectorConfig(),
            source_policy=request.diff_inputs.source_policy,
            cache_dir=Path(request.diff_inputs.invocation.cache_dir) if request.diff_inputs.invocation.cache_dir else None,
            use_parse_cache=request.diff_inputs.invocation.use_parse_cache,
            analysis_workers=1,
            auto_context_root=True,
        )

    assert report.new_findings == ()


def test_deleted_only_nested_packaging_file_captures_git_repo_root(tmp_path: Path) -> None:
    """Deleting a file in a nested subproject still captures repo_root without failing on missing path."""
    repo, entry = _init_nested_packaging_repo(tmp_path)
    entry.unlink()

    argv = ("packaging/mcpb/openhcs/server", "--diff-base", "main", "--no-economics")
    with ExecutionWorkingDirectory.activated(repo):
        request = _build_invocation(argv).create_request()

    assert repo.resolve() in request.reader_roots
    corpus = request.capture_inputs()
    assert corpus.files
