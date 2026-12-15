"""Tests for one-shot `nra fix PATH [--detector ...] --apply --drop-failing` and touched-file recipes callout."""

from __future__ import annotations

from pathlib import Path
import pytest

import nominal_refactor_advisor.cli as cli_module
from nominal_refactor_advisor.cli import CliArguments, run_fix_argv
from nominal_refactor_advisor.refactor_frontier import codemod_detector_ids
from nominal_refactor_advisor.diff_base import (
    DiffBaseReport,
    PythonModuleInputs,
    _touched_file_recipes_callout,
)
from nominal_refactor_advisor.models import (
    ConfidenceLevel,
    FindingMetrics,
    PatternId,
    RefactorFinding,
    SourceLocation,
)



def _sample_finding(
    *,
    file_path: str,
    line: int,
    detector_id: str,
    symbol: str = "fn",
) -> RefactorFinding:
    return RefactorFinding(
        detector_id=detector_id,
        pattern_id=next(iter(PatternId)),
        title=f"Sample finding at {symbol}",
        summary="Deterministic codemod available",
        why="Sample why",
        relation_context="Sample relation",
        capability_gap="Sample gap",
        confidence=ConfidenceLevel.HIGH,
        evidence=(SourceLocation(file_path, line, symbol),),
        metrics=FindingMetrics(),
    )


def test_oneshot_fix_routes_path_and_flags_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`nra fix PATH [PATH ...] [--detector ...] [--apply] [--drop-failing]` routes cleanly."""

    captured: list[CliArguments] = []

    def _fake_main(invocation: CliArguments) -> int:
        captured.append(invocation)
        return 0

    monkeypatch.setattr(cli_module, "_main_without_deadline", _fake_main)

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_a.write_text("x = 1\n", encoding="utf-8")
    mod_b.write_text("y = 2\n", encoding="utf-8")

    # 1. Directory dry-run (no :LINE, no --frontier)
    assert run_fix_argv((str(pkg), "--detector", "type_test_dispatch")) == 0
    inv1 = captured[-1]
    assert inv1.args.codemod_synthesize_plan is True
    assert inv1.args.codemod_apply is False
    assert inv1.args.drop_failing is False
    assert inv1.args.codemod_goal_detectors == ["type_test_dispatch"]
    assert inv1.args.paths == [str(pkg)]

    # 2. Multi-file one-shot transactional apply
    assert (
        run_fix_argv((str(mod_a), str(mod_b), "--apply", "--drop-failing")) == 0
    )
    inv2 = captured[-1]
    assert inv2.args.codemod_synthesize_plan is True
    assert inv2.args.codemod_apply is True
    assert inv2.args.drop_failing is True
    assert inv2.args.paths == [str(mod_a), str(mod_b)]

    # 3. Single FILE:LINE anchor still routes to --codemod-fix-at
    assert run_fix_argv((f"{mod_a}:1", "--apply")) == 0
    inv3 = captured[-1]
    assert inv3.args.codemod_fix_at == f"{mod_a}:1"
    assert inv3.args.codemod_apply is True

    # 4. --frontier with --drop-failing
    assert run_fix_argv(("--frontier", str(pkg), "--apply", "--drop-failing")) == 0
    inv4 = captured[-1]
    assert inv4.args.codemod_synthesize_plan is True
    assert inv4.args.codemod_apply is True
    assert inv4.args.drop_failing is True


def test_oneshot_fix_rejects_pick_on_bulk_path_targets(tmp_path: Path) -> None:
    """--pick is rejected cleanly when targeting bulk paths instead of FILE:LINE."""

    target = tmp_path / "a.py"
    target.write_text("x = 1\n", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        run_fix_argv((str(target), "--pick", "owner=Foo"))
    assert exc.value.code == 2


def test_touched_file_recipes_callout_rendered_at_top_of_diff_base(
    tmp_path: Path,
) -> None:
    """DiffBaseReport surfaces TOUCHED-FILE RECIPES with detector counts and 1-shot command."""

    det = sorted(codemod_detector_ids())[0]
    f1 = _sample_finding(file_path="pkg/a.py", line=12, detector_id=det, symbol="f1")
    f2 = _sample_finding(file_path="pkg/b.py", line=30, detector_id=det, symbol="f2")
    callout = _touched_file_recipes_callout((f1, f2))
    assert callout is not None
    assert "TOUCHED-FILE RECIPES: 2 deterministic auto-fixable finding(s)" in callout
    assert f"{det} x2" in callout
    assert "`nra fix pkg/a.py pkg/b.py --apply --drop-failing`" in callout

    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root=tmp_path,
        changed_files=("pkg/a.py", "pkg/b.py"),
        new_findings=(f1,),
        gone_findings=(),
        touched_symbol_existing=(f2,),
        unchanged_count=0,
        head_finding_count=2,
        base_finding_count=1,
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=PythonModuleInputs.current(),
    )
    md = report.format_markdown()
    assert "TOUCHED-FILE RECIPES:" in md
    assert md.index("TOUCHED-FILE RECIPES:") < md.index("## NEW (1)")

    # Non-autofixable findings produce no callout
    manual = _sample_finding(
        file_path="pkg/c.py",
        line=5,
        detector_id="nonexistent_manual_only_detector",
        symbol="f3",
    )
    assert _touched_file_recipes_callout((manual,)) is None
