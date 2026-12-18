"""Regression tests for 82828, 82832, and 82882."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from nominal_refactor_advisor.analysis import analyze_paths
from nominal_refactor_advisor.class_overlap import ClassOverlapMetrics
from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.class_overlap import CreateMixinOperation
from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation


def _write_pkg(root: Path, files: dict[str, str]) -> None:
    for rel, content in files.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_82832_generic_dataclass_constant_default_has_known_field_position() -> None:
    """Dataclass constant defaults inheriting typing.Generic resolve as non-field values."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_pkg(
            root,
            {
                "pkg/__init__.py": "",
                "pkg/wire.py": (
                    "from abc import ABC\n"
                    "from dataclasses import dataclass\n"
                    "from typing import Generic, TypeVar\n\n"
                    "T = TypeVar('T')\n\n"
                    "class WireDecodableMixin(ABC, Generic[T]):\n"
                    "    pass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class DeferredRouting(WireDecodableMixin['DeferredRouting']):\n"
                    "    steps: int = 0\n\n"
                    "EMPTY_DEFERRED_ROUTING = DeferredRouting()\n"
                ),
                "pkg/rows.py": (
                    "from dataclasses import dataclass\n"
                    "from pkg.wire import DeferredRouting, EMPTY_DEFERRED_ROUTING\n\n"
                    "@dataclass(frozen=True)\n"
                    "class BatchRow:\n"
                    "    visits: int\n"
                    "    trajectory: str\n"
                    "    replay_routing: DeferredRouting = EMPTY_DEFERRED_ROUTING\n\n"
                    "@dataclass(frozen=True)\n"
                    "class ReplayRow:\n"
                    "    visits: int\n"
                    "    trajectory: str\n"
                    "    replay_id: int = 0\n"
                ),
            },
        )
        rows_file = root / "pkg/rows.py"
        op = CreateMixinOperation(
            target=SourceRewriteTarget(file_path=str(rows_file), qualname="BatchRow"),
            member_names=("visits", "trajectory"),
            mixin_name="VisitTrajectoryMixin",
            docstring="Shared visit and trajectory fields.",
            composers=(
                SourceRewriteTarget(file_path=str(rows_file), qualname="BatchRow"),
                SourceRewriteTarget(file_path=str(rows_file), qualname="ReplayRow"),
            ),
            home_module=None,
        )
        result = run_codemod((op,), paths=[root], apply=True)
        assert result.is_clean, f"extract-mixin failed: {result}"
        new_src = rows_file.read_text(encoding="utf-8")
        assert "class VisitTrajectoryMixin" in new_src


def test_82882_collapse_mixin_preserves_attached_field_doc_comments() -> None:
    """collapse-mixin keeps contiguous #: and # comments attached to moved declarations."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_pkg(
            root,
            {
                "pkg/__init__.py": "",
                "pkg/policy.py": (
                    "from typing import ClassVar\n\n"
                    "class CapabilityMixin:\n"
                    "    '''Shared knobs.'''\n"
                    "    __slots__ = ()\n"
                    "    #: Leave headroom for transient allocations.\n"
                    "    target_vram_fraction: ClassVar[float] = 0.85\n"
                    "    #: Inverse-variance timing resolution threshold.\n"
                    "    #: Second doc line for threshold.\n"
                    "    min_throughput_gain: ClassVar[float] = 0.02\n\n"
                    "    # Helper comment\n"
                    "    def describe(self) -> float:\n"
                    "        return self.target_vram_fraction\n\n"
                    "class ConcretePolicy(CapabilityMixin):\n"
                    "    name: str = 'default'\n"
                ),
            },
        )
        policy_file = root / "pkg/policy.py"
        op = CollapseSingleConsumerMixinOperation(
            target=SourceRewriteTarget(file_path=str(policy_file), qualname="CapabilityMixin"),
        )
        result = run_codemod((op,), paths=[root], apply=True)
        assert result.is_clean, f"collapse-mixin failed: {result}"
        new_src = policy_file.read_text(encoding="utf-8")
        assert "#: Leave headroom for transient allocations." in new_src
        assert "#: Inverse-variance timing resolution threshold." in new_src
        assert "#: Second doc line for threshold." in new_src
        assert "# Helper comment" in new_src
        assert "class CapabilityMixin" not in new_src


def test_82828_missing_mixin_splits_direct_and_inherited_declarations() -> None:
    """missing_mixin reports direct vs inherited declarations separately and keeps owner_candidates direct-only."""
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        _write_pkg(
            root,
            {
                "pkg/__init__.py": "",
                "pkg/rows.py": (
                    "from dataclasses import dataclass\n\n"
                    "@dataclass(frozen=True)\n"
                    "class BaseRow:\n"
                    "    entropy_count: int = 0\n\n"
                    "@dataclass(frozen=True)\n"
                    "class BatchRow(BaseRow):\n"
                    "    visits: int = 0\n"
                    "    trajectory: str = ''\n"
                    "    batch_id: int = 0\n\n"
                    "@dataclass(frozen=True)\n"
                    "class ReplayRow:\n"
                    "    entropy_count: int = 0\n"
                    "    visits: int = 0\n"
                    "    trajectory: str = ''\n"
                    "    replay_id: int = 0\n"
                ),
            },
        )
        report = analyze_paths([root])
        findings = [
            f
            for f in report
            if isinstance(f.metrics, ClassOverlapMetrics)
            and "BatchRow" in f.summary
            and "ReplayRow" in f.summary
        ]
        assert findings, f"expected missing_mixin finding, got: {[f.summary for f in report]}"
        finding = findings[0]
        metrics = finding.metrics
        assert isinstance(metrics, ClassOverlapMetrics)
        assert "entropy_count" in metrics.inherited_declaration_names
        for owner_cand in metrics.owner_candidates:
            assert "entropy_count" not in owner_cand.block
            assert set(owner_cand.block) == {"visits", "trajectory"}
        assert "2 direct declaration(s)" in finding.summary
        assert "plus 1 inherited (entropy_count)" in finding.summary


if __name__ == "__main__":
    test_82832_generic_dataclass_constant_default_has_known_field_position()
    test_82882_collapse_mixin_preserves_attached_field_doc_comments()
    test_82828_missing_mixin_splits_direct_and_inherited_declarations()
    print("ALL 3 REGRESSION TESTS PASSED!")
