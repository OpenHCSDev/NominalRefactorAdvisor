"""Tests for bounded fork prewarm waves (83552), flat nullable return-record diagnostics (84042), and `nra fix --finding-id` (82797)."""

from __future__ import annotations

from pathlib import Path

import nominal_refactor_advisor.cli as cli_module
from nominal_refactor_advisor.analysis import DetectorConfig, _PREWARM_FORK_WAVE_SIZE, analyze_modules
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.cli import CliArguments, run_fix_argv
from nominal_refactor_advisor.codemod import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_cli import _qualified_rewrite_target
from nominal_refactor_advisor.finding_fix import findings_matching_stable_id
from nominal_refactor_advisor.refactors.return_record import (
    IntroduceReturnRecordOperation,
    _nullable_field_names,
)


def test_return_record_surfaces_flat_nullable_migration_diagnostic(tmp_path: Path) -> None:
    """84042: Introducing a flat return record with nullable fields must surface a migration diagnostic and never claim clean-family completion."""
    mod = tmp_path / "batching.py"
    mod.write_text(
        "from typing import Optional\n\n"
        "def stack_batch(x: int) -> tuple[int, Optional[float], str | None]:\n"
        "    return x, None, None\n\n"
        "def consume(x: int) -> int:\n"
        "    ids, weights, vision = stack_batch(x)\n"
        "    return ids\n"
    )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    snapshot = CodemodSourceSnapshot.from_modules(modules, ())
    op = IntroduceReturnRecordOperation(
        target=_qualified_rewrite_target(str(mod.resolve()), "stack_batch"),
        record_name="PackedBatch",
        field_names=("ids", "weights", "vision"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits
    rationale = edits[0].rationale
    assert "initial flat-record migration step" in rationale
    assert "not a whole clean-family completion" in rationale
    assert "`weights`" in rationale and "`vision`" in rationale
    assert "foreign_absence" in rationale


def test_return_record_non_nullable_fields_omit_nullable_warning(tmp_path: Path) -> None:
    """Non-nullable return records stay concise without emitting a nullable-field foreign_absence warning."""
    mod = tmp_path / "coords.py"
    mod.write_text(
        "def make_point(x: int, y: int) -> tuple[int, int]:\n"
        "    return x, y\n\n"
        "def norm(x: int, y: int) -> int:\n"
        "    px, py = make_point(x, y)\n"
        "    return px + py\n"
    )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    snapshot = CodemodSourceSnapshot.from_modules(modules, ())
    op = IntroduceReturnRecordOperation(
        target=_qualified_rewrite_target(str(mod.resolve()), "make_point"),
        record_name="Point",
        field_names=("x", "y"),
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits
    assert "foreign_absence" not in edits[0].rationale
    assert _nullable_field_names(("x", "y"), ("int", "int")) == ()


def test_nra_fix_consumes_gate_finding_stable_id(tmp_path: Path, monkeypatch) -> None:
    """82797: `nra fix --finding-id <stable_id>` routes cleanly and resolves exact & prefix stable_ids."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod = pkg / "models.py"
    mod.write_text(
        "class Base:\n"
        "    pass\n\n"
        "class Alpha(Base):\n"
        "    pass\n\n"
        "class Beta(Base):\n"
        "    pass\n\n"
        "def label(item: Base) -> str:\n"
        "    if isinstance(item, Alpha):\n"
        "        return 'a'\n"
        "    if isinstance(item, Beta):\n"
        "        return 'b'\n"
        "    return 'other'\n"
    )
    modules = parse_python_module_roots((pkg,), use_parse_cache=False)
    findings = analyze_modules(modules, DetectorConfig(), analysis_workers=0)
    assert findings
    target = findings[0]
    assert findings_matching_stable_id(findings, target.stable_id) == (target,)
    assert findings_matching_stable_id(findings, target.stable_id[:8]) == (target,)

    captured: list[CliArguments] = []
    monkeypatch.setattr(cli_module, "_main_without_deadline", lambda inv: (captured.append(inv), 0)[1])
    rc = run_fix_argv((str(pkg), "--finding-id", target.stable_id, "--pick", "owner=Base"))
    assert rc == 0
    inv = captured[-1]
    assert inv.args.codemod_fix_at == target.stable_id
    assert inv.args.codemod_fix_picks == ["owner=Base"]
    assert inv.args.paths == [str(pkg)]


def test_prewarm_fork_wave_size_bounds_transient_worker_batches() -> None:
    """83552: Fork prewarm waves stay bounded so large repos flush & reclaim heap between waves."""
    assert 32 <= _PREWARM_FORK_WAVE_SIZE <= 256
