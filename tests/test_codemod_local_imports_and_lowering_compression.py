from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

from nominal_refactor_advisor.refactors.collapse_mixin import CollapseSingleConsumerMixinOperation
from nominal_refactor_advisor.codemod import run_codemod, snapshot_from_paths
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.collapse_sole_subclass import CollapseSoleSubclassOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import (
    structural_net_loc_delta_after_dynamic_lowering,
)
from nominal_refactor_advisor.refactors.procedure_class_dissolve import DissolveProcedureClassOperation


def test_collapse_sole_subclass_rewrites_function_local_imports_and_deduplicates(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "batches.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class CalibrationForwardBatch:
                tokens: int


            @dataclass(frozen=True)
            class HealBatch(CalibrationForwardBatch):
                def total_tokens(self) -> int:
                    return self.tokens
            """
        ).lstrip(),
        encoding="utf-8",
    )
    test_mod = pkg / "test_batches.py"
    test_mod.write_text(
        textwrap.dedent(
            """
            def test_local_import_only() -> None:
                from pkg.batches import HealBatch

                batch = HealBatch(tokens=8)
                assert batch.total_tokens() == 8


            def test_local_import_with_base_present() -> None:
                from pkg.batches import CalibrationForwardBatch, HealBatch

                batch: CalibrationForwardBatch = HealBatch(tokens=4)
                assert batch.total_tokens() == 4
            """
        ).lstrip(),
        encoding="utf-8",
    )

    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res = run_codemod(
        (CollapseSoleSubclassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="HealBatch")),),
        apply=True,
        snapshot=snap,
    )
    assert res.applied
    rewritten_test = test_mod.read_text(encoding="utf-8")
    assert "HealBatch" not in rewritten_test
    assert "    from pkg.batches import CalibrationForwardBatch\n" in rewritten_test
    assert "import CalibrationForwardBatch, CalibrationForwardBatch" not in rewritten_test
    assert "CalibrationForwardBatch(tokens=8)" in rewritten_test


def test_collapse_sole_subclass_refuses_conflicting_local_binding(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod = pkg / "models.py"
    mod.write_text(
        textwrap.dedent(
            """
            class BaseCard:
                pass


            class SubCard(BaseCard):
                def ping(self) -> int:
                    return 1
            """
        ).lstrip(),
        encoding="utf-8",
    )
    consumer = pkg / "use_cards.py"
    consumer.write_text(
        textwrap.dedent(
            """
            def run(BaseCard: int) -> int:
                from pkg.models import SubCard

                return SubCard().ping() + BaseCard
            """
        ).lstrip(),
        encoding="utf-8",
    )

    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    with pytest.raises(ValueError, match="locally binds `BaseCard`"):
        run_codemod(
            (CollapseSoleSubclassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="SubCard")),),
            apply=False,
            snapshot=snap,
        )


def test_collapse_mixin_onto_dynamic_consumer_passes_structural_compression_and_verify_net_negative(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mixin_mod = pkg / "oracle_mixin.py"
    mixin_mod.write_text(
        textwrap.dedent(
            """
            class SuffixReplayOracle:
                def score_window(self, x: int) -> int:
                    return x + 1
            """
        ).lstrip(),
        encoding="utf-8",
    )
    consumer_mod = pkg / "consumer.py"
    consumer_mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import make_dataclass
            from pkg.oracle_mixin import SuffixReplayOracle

            LiveReplayConsumer = make_dataclass(
                "LiveReplayConsumer",
                [("a", int, 1), ("b", int, 2), ("c", int, 3), ("d", int, 4), ("e", int, 5), ("f", int, 6), ("g", int, 7), ("h", int, 8)],
                bases=(SuffixReplayOracle,),
                frozen=True,
            )
            """
        ).lstrip(),
        encoding="utf-8",
    )

    before_sources = {
        str(mixin_mod): mixin_mod.read_text(encoding="utf-8"),
        str(consumer_mod): consumer_mod.read_text(encoding="utf-8"),
    }
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    res = run_codemod(
        (CollapseSingleConsumerMixinOperation(target=SourceRewriteTarget(file_path=str(mixin_mod), qualname="SuffixReplayOracle")),),
        apply=True,
        snapshot=snap,
    )
    assert res.applied
    after_sources = {
        str(mixin_mod): mixin_mod.read_text(encoding="utf-8") if mixin_mod.exists() else "",
        str(consumer_mod): consumer_mod.read_text(encoding="utf-8"),
    }
    assert "SuffixReplayOracle" not in after_sources[str(consumer_mod)]
    assert "def score_window" in after_sources[str(consumer_mod)]
    assert structural_net_loc_delta_after_dynamic_lowering(before_sources, after_sources) < 0


def test_dissolve_procedure_class_handles_multiline_indented_constructor_args(tmp_path: Path) -> None:
    mod = tmp_path / "proc.py"
    mod.write_text(
        textwrap.dedent(
            """
            from dataclasses import dataclass


            @dataclass(frozen=True)
            class _LocalHelper:
                left: int
                right: int

                def run(self) -> int:
                    return self.left + self.right


            def compute(x: int) -> int:
                helper = _LocalHelper(
                    left=(
                        x
                        + 1
                    ),
                    right=2,
                )
                return helper.run()
            """
        ).lstrip(),
        encoding="utf-8",
    )
    snap = snapshot_from_paths((str(tmp_path),), include_tests=True)
    try:
        res = run_codemod(
            (DissolveProcedureClassOperation(target=SourceRewriteTarget(file_path=str(mod), qualname="_LocalHelper")),),
            apply=False,
            snapshot=snap,
        )
        assert res.simulation is not None
    except NeedsInput:
        pass
