from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from nominal_refactor_advisor.cli import (
    CliArguments,
    CodemodCliExecution,
    CodemodExecutionMode,
    CodemodPlanExecutionRequest,
    DiffBaseCliCommand,
    load_codemod_plan_sequence,
)
from nominal_refactor_advisor.codemod_runtime import (
    CodemodPlanDocument,
    CodemodPlanSequence,
    CodemodSourceSnapshot,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.diff_base import _batch_fix_banner, run_diff_base_analysis
from nominal_refactor_advisor.diff_compression_gate import (
    AutoFixPlanCoverage,
    evaluate_yield_gate,
)
from nominal_refactor_advisor.json_reports import json_report_object
from nominal_refactor_advisor.models import (
    ConfidenceLevel,
    FindingMetrics,
    PatternId,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.refactor_frontier import codemod_detector_ids
from nominal_refactor_advisor.refactors.class_member_authority import (
    PromoteClassMembersToAncestorOperation,
)
from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy


def _git(repo: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )


def _init_git_repo(repo: Path) -> None:
    _git(repo, "init")
    _git(repo, "config", "user.email", "test@example.com")
    _git(repo, "config", "user.name", "Test User")


def _sample_autofix_finding(
    *,
    file_path: str,
    line: int,
    symbol: str,
) -> RefactorFinding:
    detector_id = sorted(codemod_detector_ids())[0]
    pattern_id = next(iter(PatternId))
    return RefactorFinding(
        detector_id=detector_id,
        pattern_id=pattern_id,
        title=f"Sample finding at {symbol}",
        summary="Sample summary",
        why="Sample why",
        relation_context="Sample relation",
        capability_gap="Sample gap",
        confidence=ConfidenceLevel.HIGH,
        evidence=(SourceLocation(file_path, line, symbol),),
        metrics=FindingMetrics(),
    )


def test_cli_flags_parse_transactional_and_yield_gates(tmp_path: Path) -> None:
    """--drop-failing, --min-gone, and --drain-plan parse cleanly in CliArguments."""

    parsed = CliArguments.from_argv(
        (
            str(tmp_path),
            "--diff-base",
            "HEAD",
            "--min-gone",
            "5",
            "--drain-plan",
            "--drop-failing",
        )
    )
    assert parsed.args.min_gone == 5
    assert parsed.args.drain_plan is True
    assert parsed.args.drop_failing is True


def test_transactional_simulate_and_cli_apply_keeps_passing_and_drops_failing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--drop-failing keeps passing recipes and drops failing ones without poisoning the tree."""

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    good_file = pkg / "good.py"
    good_file.write_text(
        "class Header:\n"
        "    pass\n"
        "\n"
        "class Frame(Header):\n"
        "    HEADER = 'Comms in'\n"
        "    HEADER_PREFIX = HEADER + ' : '\n"
    )
    good_op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol(str(good_file), "Frame"),
        destination=SourceRewriteTarget.for_symbol(str(good_file), "Header"),
        member_names=("HEADER", "HEADER_PREFIX"),
    )
    bad_op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol(str(good_file), "NoSuchFrame"),
        destination=SourceRewriteTarget.for_symbol(str(good_file), "NoSuchHeader"),
        member_names=("MISSING",),
    )
    doc = CodemodPlanDocument(
        recipes=(
            RefactorRecipe(recipe_id="good-promote", operations=(good_op,)),
            RefactorRecipe(recipe_id="bad-promote-missing-class", operations=(bad_op,)),
        )
    )
    seq = CodemodPlanSequence.from_document(doc)
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(good_file): good_file.read_text()})

    # Strict all-or-nothing simulate must fail on the bad recipe
    with pytest.raises(Exception):
        seq.simulate(snapshot)

    # Transactional simulate keeps good-promote and drops bad-promote-missing-class
    sim = seq.simulate_transactional(snapshot)
    assert sim.is_clean
    assert sim.transactional_summary is not None
    summary = sim.transactional_summary
    assert summary.kept_ops == 1
    assert summary.total_ops == 2
    assert summary.kept_recipes == 1
    assert summary.total_recipes == 2
    assert len(summary.dropped) == 1
    assert summary.dropped[0].recipe_id == "bad-promote-missing-class"
    assert "Kept 1/2 ops (1/2 recipes), dropped 1" in summary.summary_line()

    # Round-trip through JSON plan file + CodemodCliExecution with --codemod-apply --drop-failing
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(json_report_object(doc), indent=2))
    loaded_seq = load_codemod_plan_sequence(plan_path)
    invocation = CliArguments.from_argv(
        (
            str(pkg),
            "--codemod-plan",
            str(plan_path),
            "--codemod-apply",
            "--drop-failing",
        )
    )
    execution = CodemodCliExecution(
        parser=invocation.parser,
        args=invocation.args,
        source_snapshot=snapshot,
        execution_request=CodemodPlanExecutionRequest(
            sequence=loaded_seq,
            mode=CodemodExecutionMode.APPLY,
            drop_failing=True,
        ),
    )
    exit_code = execution.run()
    assert exit_code == 0
    stdout = capsys.readouterr().out
    assert "Kept 1/2 ops (1/2 recipes), dropped 1" in stdout
    assert "bad-promote-missing-class" in stdout
    rewritten = good_file.read_text()
    assert rewritten.index("HEADER = 'Comms in'") < rewritten.index("class Frame(Header):")


def test_transactional_apply_all_failing_exits_nonzero(tmp_path: Path) -> None:
    """When every recipe fails under --drop-failing, CLI exits 1 and writes nothing."""

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod = pkg / "mod.py"
    original = "def keep_me() -> int:\n    return 42\n"
    mod.write_text(original)
    bad_op = PromoteClassMembersToAncestorOperation(
        target=SourceRewriteTarget.for_symbol(str(mod), "MissingChild"),
        destination=SourceRewriteTarget.for_symbol(str(mod), "MissingBase"),
        member_names=("MISSING",),
    )
    doc = CodemodPlanDocument(
        recipes=(RefactorRecipe(recipe_id="bad-only", operations=(bad_op,)),)
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(json_report_object(doc), indent=2))
    invocation = CliArguments.from_argv(
        (
            str(pkg),
            "--codemod-plan",
            str(plan_path),
            "--codemod-apply",
            "--drop-failing",
        )
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(mod): mod.read_text()})
    execution = CodemodCliExecution(
        parser=invocation.parser,
        args=invocation.args,
        source_snapshot=snapshot,
        execution_request=CodemodPlanExecutionRequest(
            sequence=CodemodPlanSequence.from_document(doc),
            mode=CodemodExecutionMode.APPLY,
            drop_failing=True,
        ),
    )
    exit_code = execution.run()
    assert exit_code == 1
    assert mod.read_text() == original


def test_autofix_coverage_and_promoted_bulk_plan_banner() -> None:
    """AutoFixPlanCoverage formats denominator + promoted bulk command with --drop-failing."""

    cov = AutoFixPlanCoverage(
        gone_autofix_count=23,
        remaining_autofix_count=217,
        total_autofix_count=240,
        remaining_autofix_files=tuple(f"pkg/mod_{i}.py" for i in range(10)),
    )
    assert cov.coverage_line() == (
        "Auto-fixable plan coverage: 23 / 240 (9.6%) — 217 1-command ops remaining"
    )
    promoted = cov.promoted_bulk_plan_line()
    assert promoted is not None
    assert "BULK PLAN (1 command -> -217 findings across 10 file(s)):" in promoted
    assert "--codemod-apply --drop-failing" in promoted

    f1 = _sample_autofix_finding(file_path="pkg/a.py", line=10, symbol="A.x")
    f2 = _sample_autofix_finding(file_path="pkg/b.py", line=20, symbol="B.y")
    banner = _batch_fix_banner([f1, f2])
    assert banner is not None
    assert banner.startswith("BULK PLAN (1 command -> -2 findings, 2 sites across 2 file(s)):")
    assert "--codemod-apply --drop-failing" in banner


def test_yield_gate_verdict_min_gone_and_drain_plan() -> None:
    """evaluate_yield_gate enforces both --min-gone and --drain-plan floors."""

    cov = AutoFixPlanCoverage(
        gone_autofix_count=1,
        remaining_autofix_count=4,
        total_autofix_count=5,
        remaining_autofix_files=("pkg/a.py", "pkg/b.py"),
    )
    fail_min = evaluate_yield_gate(
        actual_gone=1,
        min_gone=3,
        drain_plan=False,
        autofix_coverage=cov,
    )
    assert not fail_min.passed
    assert any("--min-gone" in r for r in fail_min.reasons)
    assert fail_min.recommended_command is not None

    pass_min = evaluate_yield_gate(
        actual_gone=3,
        min_gone=3,
        drain_plan=False,
        autofix_coverage=cov,
    )
    assert pass_min.passed
    assert "YIELD GATE: PASS" in pass_min.format_lines()[0]

    fail_drain = evaluate_yield_gate(
        actual_gone=1,
        min_gone=0,
        drain_plan=True,
        autofix_coverage=cov,
    )
    assert not fail_drain.passed
    assert any("--drain-plan" in r for r in fail_drain.reasons)

    drained_cov = AutoFixPlanCoverage(
        gone_autofix_count=5,
        remaining_autofix_count=0,
        total_autofix_count=5,
        remaining_autofix_files=(),
    )
    pass_drain = evaluate_yield_gate(
        actual_gone=5,
        min_gone=0,
        drain_plan=True,
        autofix_coverage=drained_cov,
    )
    assert pass_drain.passed


def test_diff_base_denominator_promoted_banner_and_yield_gates_e2e(tmp_path: Path) -> None:
    """End-to-end --diff-base shows denominator next to GONE, promotes bulk plan, and enforces --min-gone/--drain-plan."""

    _init_git_repo(tmp_path)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod_a = pkg / "a.py"
    mod_b = pkg / "b.py"
    mod_a.write_text(
        "class Alpha:\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + 1\n"
        "\n"
        "class AlphaChild(Alpha):\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + 1\n"
    )
    mod_b.write_text(
        "class Beta:\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + 2\n"
        "\n"
        "class BetaChild(Beta):\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + 2\n"
    )
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-m", "base")

    # Fix AlphaChild only, leaving BetaChild intact
    mod_a.write_text(
        "class Alpha:\n"
        "    def compute(self, x: int) -> int:\n"
        "        return x + 1\n"
        "\n"
        "class AlphaChild(Alpha):\n"
        "    pass\n"
    )

    report = run_diff_base_analysis(
        (pkg,),
        base_ref="HEAD",
        config=DetectorConfig(),
        source_policy=PythonSourcePathPolicy(),
        cache_dir=None,
        use_parse_cache=False,
        analysis_workers=1,
        auto_context_root=False,
        min_gone=1,
        drain_plan=False,
    )
    md = report.format_markdown()
    assert len(report.gone_findings) >= 1
    assert report.autofix_coverage is not None
    assert report.autofix_coverage.gone_autofix_count >= 1
    assert report.autofix_coverage.remaining_autofix_count >= 1
    assert "Auto-fixable plan coverage:" in md
    assert "BULK PLAN (1 command -> -" in md
    bulk_idx = md.index("BULK PLAN (1 command -> -")
    if "nra fix " in md:
        assert bulk_idx < md.index("nra fix ")
    assert report.yield_gate is not None
    assert report.yield_gate.passed

    # --min-gone higher than actual GONE fails via DiffBaseCliCommand exit 1
    fail_inv = CliArguments.from_argv((str(pkg), "--diff-base", "HEAD", "--min-gone", "99"))
    assert DiffBaseCliCommand(parser=fail_inv.parser, args=fail_inv.args, argv=fail_inv.argv).exit_code == 1

    # --drain-plan fails via DiffBaseCliCommand exit 1 because BetaChild remains
    drain_inv = CliArguments.from_argv((str(pkg), "--diff-base", "HEAD", "--drain-plan"))
    assert DiffBaseCliCommand(parser=drain_inv.parser, args=drain_inv.args, argv=drain_inv.argv).exit_code == 1
