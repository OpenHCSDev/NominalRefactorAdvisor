"""Duplicate classes and missing mixins (#68, shapes 5 and 6)."""

from __future__ import annotations

from abc import ABC
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from pathlib import Path
from typing import ClassVar, TypeVar, cast

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModuleSet,
    ScanCache,
)
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjectionFamily,
    ModuleClassOverlapProjection,
)

from nominal_refactor_advisor.refactors.class_overlap import (
    ClassOverlapFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.twin_classes import (
    TwinClassMergeFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.class_overlap import (
    ClassOverlapCandidate,
    ClassOverlapMetrics,
    ClassOverlapShape,
    ClassOverlapVerdicts,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactProjectionContextCacheKey,
    DetectorConfig,
    finding_spec_template,
)


@ScanCache.cached
def _focused_class_overlap_verdicts(
    modules: ParsedModuleSet,
    config: DetectorConfig,
) -> tuple[CompactClassRepositoryContext, ClassOverlapVerdicts]:
    projections = tuple(
        CompactModuleClassProjectionFamily._required_module_projection(module)
        if module.has_family_batch(CompactModuleClassProjectionFamily)
        else module.fact(ModuleClassOverlapProjection).projection
        for module in modules
    )
    context = CompactClassRepositoryContext.from_projections(projections, config)
    verdicts = context.cached(
        ClassOverlapVerdicts,
        lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index),
    )
    return context, verdicts


_OverlapCandidateT = TypeVar("_OverlapCandidateT")


class FocusedClassOverlapDetectorBase(
    CompactClassRepositoryCandidateDetector[_OverlapCandidateT],
):
    """Shared base for detectors reading one scan's `ClassOverlapVerdicts`."""

    compact_class_projection_fact = ModuleClassOverlapProjection
    supports_focused_report_scope = True

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        super().prebuild_in_memory_shared_context(
            projections_by_family, shared_contexts, config
        )
        builder = cls.compact_shared_context_builder
        family = cls.module_projection_family
        if builder is None or family not in projections_by_family:
            return
        context = cast(
            CompactClassRepositoryContext,
            shared_contexts[CompactProjectionContextCacheKey(family, builder)],
        )
        verdicts = cls._verdicts_for_compact_context(context)
        _ = verdicts.candidates

    @staticmethod
    def _verdicts_for_compact_context(
        context: CompactClassRepositoryContext,
    ) -> ClassOverlapVerdicts:
        return context.cached(
            ClassOverlapVerdicts,
            lambda: ClassOverlapVerdicts(
                tuple(context.projections), context.class_index
            ),
        )

    @staticmethod
    def _focused_target_symbols(
        modules: ParsedModuleSet,
        includes_path: Callable[[Path], bool],
    ) -> frozenset[str]:
        return frozenset(
            cls_info.symbol
            for module in modules
            if includes_path(module.path)
            for cls_info in (
                CompactModuleClassProjectionFamily._required_module_projection(module)
                if module.has_family_batch(CompactModuleClassProjectionFamily)
                else module.fact(ModuleClassOverlapProjection).projection
            ).classes
        )


class ClassOverlapDetectorABC(
    FocusedClassOverlapDetectorBase[ClassOverlapCandidate],
    ClassOverlapFindingRecipeSynthesizer,
):
    """One #68 shape read off the scan's shared class-overlap verdicts."""

    shape: ClassVar[ClassOverlapShape]

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_symbols = self._focused_target_symbols(modules, includes_path)
        if not target_symbols:
            return []
        _context, verdicts = _focused_class_overlap_verdicts(modules, config)
        candidates = tuple(
            candidate
            for candidate in verdicts.reportable_candidates_touching(target_symbols)
            if candidate.shape is type(self).shape
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ClassOverlapCandidate, ...]:
        del config
        verdicts = self._verdicts_for_compact_context(context)
        return tuple(
            candidate
            for candidate in verdicts.reportable_candidates
            if candidate.shape is type(self).shape
        )

    def _finding_for_candidate(self, candidate: ClassOverlapCandidate) -> RefactorFinding:
        concept = "; ".join(
            f"{receipt.weight:+.1f} {receipt.detail}"
            for receipt in candidate.receipts
            if not receipt.kind.guards
        )
        refusals = "; ".join(receipt.detail for receipt in candidate.refusals)
        restating = ", ".join(
            f"`{indexed_class.qualname}`" for indexed_class in candidate.restating_classes
        )
        return self.build_finding(
            (
                f"{restating} restate {len(candidate.overlap.shared)} declaration(s) "
                f"of `{candidate.owner.qualname}` ({', '.join(candidate.shared_names)}); "
                f"concept score {candidate.confidence:.2f} (uncalibrated) from: "
                f"{concept}. Move {candidate.move.value}: "
                + (f"refused: {refusals}." if refusals else "permitted.")
                + (
                    " Owner to pick, confidence uncalibrated (see metrics.owner_candidates): "
                    + "; ".join(
                        f"{owner.confidence:.2f} {owner.describe()}"
                        + (
                            ""
                            if owner.permitted
                            else (
                                " (keyword-cure: "
                                if owner.keyword_cure
                                else " (refused: "
                            )
                            + ", ".join(
                                dict.fromkeys(receipt.kind.value for receipt in owner.refusals)
                            )
                            + ")"
                        )
                        for owner in candidate.owner_candidates
                    )
                    + "."
                    if candidate.owner_candidates
                    else ""
                )
            ),
            candidate.evidence,
            metrics=ClassOverlapMetrics.of(candidate),
        )


class DuplicateClassDetector(TwinClassMergeFindingRecipeSynthesizer, ClassOverlapDetectorABC):
    """A class whose every declaration another class already makes; twins merge
    into one when no use tells them apart beyond a subclass test."""

    shape = ClassOverlapShape.DUPLICATE_CLASS
    finding_spec = finding_spec_template(
        PatternId.DUPLICATE_CLASS,
        "A class restates a class that already exists",
        "Every declaration of this class is one another class already makes, with the same syntax and bindings. Either it is that class, or it composes it; keeping both bodies keeps two copies that drift apart.",
        "one declaration of the body, composed or referenced by every class that needs it",
        "a class body contained in another class's body, after normalizing positions and docstrings and resolving every free name",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY),
        (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST),
    )


class MissingMixinDetector(ClassOverlapDetectorABC):
    """Two classes sharing a block of declarations, each keeping its own."""

    shape = ClassOverlapShape.MISSING_MIXIN
    finding_spec = finding_spec_template(
        PatternId.MISSING_MIXIN,
        "Two classes declare the same block",
        "Two classes make the same block of declarations and each keeps declarations of its own. The block is one capability declared twice; it belongs in a mixin, or in the base the two alone share.",
        "one mixin or shared base declaring the block, composed by both classes",
        "three or more identical declarations shared by two classes that each keep differences",
        (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING),
        (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST),
    )


__all__ = (
    "ClassOverlapDetectorABC",
    "DuplicateClassDetector",
    "FocusedClassOverlapDetectorBase",
    "MissingMixinDetector",
)
