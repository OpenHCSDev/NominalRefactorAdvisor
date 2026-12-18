"""Tests for unresolved-base dead-private-method suppression (84540), capped search status (84540), and leverage proof-vs-gross-span separation (84610)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.analysis import DetectorConfig, analyze_modules
from nominal_refactor_advisor.models import PatternId
from nominal_refactor_advisor.query_verbs.leverage import NetNegativeCollapseItem
from nominal_refactor_advisor.refactor_search import CappedMove, SearchTurn, StateScore, UnscoredMove


def test_dead_private_method_ignores_unresolved_external_base_hook(tmp_path: Path) -> None:
    """84540: A private method on a subclass of an out-of-scan base (e.g., SpacedReviews._draw_base_index) must not be labeled dead."""
    mod = tmp_path / "aux_runs.py"
    mod.write_text(
        "from external_pkg.window_samplers import SpacedReviews\n\n"
        "class _SpacedSelfPacedDifficultySampler(SpacedReviews):\n"
        "    def _draw_base_index(self) -> int:\n"
        "        return 0\n\n"
        "class Standalone:\n"
        "    def _truly_dead_helper(self) -> int:\n"
        "        return 1\n"
    )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    findings = [f for f in analyze_modules(modules, DetectorConfig(), analysis_workers=0) if f.pattern_id is PatternId.DEAD_PRIVATE_METHOD]
    symbols = {ev.symbol for f in findings for ev in f.evidence}
    assert "_SpacedSelfPacedDifficultySampler._draw_base_index" not in symbols
    assert "Standalone._truly_dead_helper" in symbols


def test_dead_private_method_still_flags_when_base_is_in_scan(tmp_path: Path) -> None:
    """When all bases are inside the scan and none call the private method, it is still reported dead."""
    mod = tmp_path / "local_family.py"
    mod.write_text(
        "class Base:\n"
        "    def run(self) -> int:\n"
        "        return self._live_hook()\n"
        "    def _live_hook(self) -> int:\n"
        "        return 1\n\n"
        "class Child(Base):\n"
        "    def _live_hook(self) -> int:\n"
        "        return 2\n"
        "    def _orphan_method(self) -> int:\n"
        "        return 3\n"
    )
    modules = parse_python_module_roots((tmp_path,), use_parse_cache=False)
    findings = [f for f in analyze_modules(modules, DetectorConfig(), analysis_workers=0) if f.pattern_id is PatternId.DEAD_PRIVATE_METHOD]
    symbols = {ev.symbol for f in findings for ev in f.evidence}
    assert "Child._live_hook" not in symbols
    assert "Child._orphan_method" in symbols


def test_search_turn_distinguishes_capped_unexplored_from_exhausted() -> None:
    """84540: Empty front with capped concepts reports frontier_status='capped_unexplored', not 'exhausted'."""
    score = StateScore(findings=35, derived=0, add_member_edits=0)
    capped_turn = SearchTurn(
        start=score,
        moves=(
            CappedMove("nominal_boundary", "12 targets exceed the per-concept cap of 8", target_count=12, max_targets=8),
            CappedMove("refactor", "23 targets exceed the per-concept cap of 8", target_count=23, max_targets=8),
        ),
    )
    assert capped_turn.front == ()
    assert capped_turn.frontier_status == "capped_unexplored"
    assert [m.concept for m in capped_turn.capped_concepts] == ["nominal_boundary", "refactor"]

    exhausted_turn = SearchTurn(
        start=score,
        moves=(UnscoredMove("nominal_boundary", "no targets"),),
    )
    assert exhausted_turn.front == ()
    assert exhausted_turn.frontier_status == "exhausted"
    assert exhausted_turn.capped_concepts == ()


def test_leverage_proved_removal_outranks_unproved_gross_span_and_omits_fake_net_loc() -> None:
    """84610: Proved applied removals always outrank unproved gross spans, and unproved items never relabel gross shared work as estimated_net_loc."""
    gross_matrix = NetNegativeCollapseItem(
        location="cache_key_encoding.py:10",
        estimated_net_loc=-118,
        net_classes=0,
        kind="singledispatch_matrix",
        title="5-op foreign-type matrix",
        detail="5 operations x 4 types",
        next_command="nra query parallel-paths",
        executable=False,
    )
    proved_removal = NetNegativeCollapseItem(
        location="models.py:20",
        estimated_net_loc=-40,
        net_classes=-2,
        kind="collapse_hollow_subclasses",
        title="Base (2 hollow subclasses)",
        detail="executable codemod",
        next_command="nra codemod collapse-hollow-subclasses",
        executable=True,
    )
    ranked = sorted([gross_matrix, proved_removal], key=NetNegativeCollapseItem.rank_key)
    assert ranked[0] is proved_removal

    gross_payload = gross_matrix.to_payload()
    assert gross_payload["measured_net_loc"] is None
    assert gross_payload["estimated_net_loc"] is None
    assert gross_payload["gross_shared_work_loc"] == 118
    assert gross_payload["shared_work_loc"] == 118

    proved_payload = proved_removal.to_payload()
    assert proved_payload["measured_net_loc"] == -40
    assert proved_payload["estimated_net_loc"] == -40
