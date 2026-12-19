from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.diff_base import _build_diff_refactor_frontier
from nominal_refactor_advisor.models import RefactorFinding, SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_frontier import RefactorPlanFrontier


def _sample_module_and_finding(tmp_path: Path):
    src = tmp_path / "sample.py"
    src.write_text(
        "class A:\n    def f(self, x: int) -> int:\n        return x + 1\n",
        encoding="utf-8",
    )
    modules = parse_python_module_roots((tmp_path,))
    finding = RefactorFinding(
        pattern_id=next(iter(PatternId)),
        detector_id="dead_private_helper",
        title="Unused helper",
        summary="Unused helper",
        why="Unused",
        capability_gap="dead helper",
        relation_context="sample.A.f",
        evidence=(
            SourceLocation(
                file_path=str(src),
                line=2,
                symbol="A.f",
            ),
        ),
    )
    return modules, finding


def test_from_source_context_skips_snapshot_when_prove_recipes_false(
    tmp_path: Path, monkeypatch
) -> None:
    modules, finding = _sample_module_and_finding(tmp_path)

    def _forbid(*args, **kwargs):
        raise AssertionError("CodemodSourceSnapshot.from_modules must not run when prove_recipes=False")

    monkeypatch.setattr(CodemodSourceSnapshot, "from_modules", classmethod(_forbid))
    frontier = _build_diff_refactor_frontier(
        (finding,),
        tmp_path,
        head_modules=modules,
        prove_recipes=False,
    )
    assert isinstance(frontier, RefactorPlanFrontier)
    assert frontier.executions == ()
    assert frontier.proved_ready_finding_ids == frozenset()


def test_cli_accepts_prove_recipes_flag_default_false() -> None:
    default_cli = CliArguments.from_argv(("--diff-base", "origin/main", "."))
    assert default_cli.args.prove_recipes is False
    explicit_cli = CliArguments.from_argv(("--diff-base", "origin/main", "--prove-recipes", "."))
    assert explicit_cli.args.prove_recipes is True
