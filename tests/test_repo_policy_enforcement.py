"""Tests for repo-level [tool.nominal-refactor-advisor] policy defaults in --diff-base."""

from __future__ import annotations

import subprocess
from pathlib import Path

from nominal_refactor_advisor.cli import CliArguments, DiffBaseCliCommand
from nominal_refactor_advisor.diff_compression_gate import (
    load_repo_compression_defaults,
    resolve_diff_base_policy,
)


def _git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)


def test_load_repo_defaults_reads_yield_and_fail_on_new(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor]\n"
        "require-compression = true\n"
        "min-net-reduction = 12\n"
        "min-gone = 5\n"
        "drain-plan = true\n"
        "fail-on-new = true\n",
        encoding="utf-8",
    )
    sub = tmp_path / "pkg" / "mod.py"
    sub.parent.mkdir()
    sub.write_text("x = 1\n", encoding="utf-8")

    defaults = load_repo_compression_defaults(sub)
    assert defaults.require_compression is True
    assert defaults.min_net_reduction == 12
    assert defaults.min_gone == 5
    assert defaults.drain_plan is True
    assert defaults.fail_on_new is True


def test_load_repo_defaults_ignores_invalid_types(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor]\n"
        "min-gone = true\n"
        "drain-plan = 'yes'\n"
        "fail-on-new = 1\n",
        encoding="utf-8",
    )
    defaults = load_repo_compression_defaults(tmp_path)
    assert defaults.min_gone == 0
    assert defaults.drain_plan is False
    assert defaults.fail_on_new is False


def test_resolve_diff_base_policy_precedence_and_no_yield_bypass(tmp_path: Path) -> None:
    (tmp_path / "pyproject.toml").write_text(
        "[tool.nominal-refactor-advisor]\n"
        "require-compression = true\n"
        "min-net-reduction = 10\n"
        "min-gone = 4\n"
        "drain-plan = true\n"
        "fail-on-new = true\n",
        encoding="utf-8",
    )
    # allow_zero_compression only bypasses compression, never yield or fail-on-new
    policy = resolve_diff_base_policy(
        start_path=tmp_path,
        require_compression=False,
        min_net_reduction=0,
        allow_zero_compression=True,
    )
    assert policy.require_compression is False
    assert policy.optional_min_net_reduction is None
    assert policy.min_gone == 4
    assert policy.drain_plan is True
    assert policy.fail_on_new is True

    # Explicit CLI --min-gone overrides repo min-gone
    overridden = resolve_diff_base_policy(
        start_path=tmp_path,
        require_compression=False,
        min_net_reduction=0,
        allow_zero_compression=False,
        min_gone=9,
    )
    assert overridden.min_gone == 9


def test_diff_base_cli_enforces_pyproject_min_gone_without_cli_flag(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test")

    (repo / "pyproject.toml").write_text(
        "[project]\nname = 'demo'\nversion = '0.1.0'\n\n"
        "[tool.nominal-refactor-advisor]\n"
        "min-gone = 2\n",
        encoding="utf-8",
    )
    mod = repo / "app.py"
    mod.write_text("def greet() -> str:\n    return 'hi'\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "base")

    # Small clean edit (0 GONE findings) should fail the repo-level min-gone = 2 gate
    mod.write_text("def greet() -> str:\n    return 'hello'\n", encoding="utf-8")
    inv = CliArguments.from_argv((str(repo), "--diff-base", "HEAD"))
    cmd = DiffBaseCliCommand(parser=inv.parser, args=inv.args, argv=inv.argv)
    assert cmd.exit_code == 1
    assert "YIELD GATE: FAIL" in cmd.markdown
