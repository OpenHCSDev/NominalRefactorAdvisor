"""Detect manually enumerated crossing capability products via bipartite graph optimization."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjectionFamily,
    ModuleClassOverlapProjection,
)
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._class_overlap import (
    FocusedClassOverlapDetectorBase,
    _focused_header_overlap_state,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_factorization import (
    ProductFactorizationCandidate,
    product_factorization_candidates,
)
from nominal_refactor_advisor.refactors.product_mixins import (
    ManualProductEnumerationFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class ManualProductEnumerationDetector(
    FocusedClassOverlapDetectorBase[ProductFactorizationCandidate],
    ManualProductEnumerationFindingRecipeSynthesizer,
):
    """Three or more classes manually enumerating crossing capability bundles."""

    finding_spec = finding_spec_template(
        PatternId.MANUAL_PRODUCT_ENUMERATION,
        "Classes manually enumerate a crossing product of capabilities",
        "Three or more classes in a connected component manually re-declare crossing capability bundles (single-parent ancestry gap d_down > 0), including manual Cartesian products. Extracting pairwise mixins one overlap at a time leaves the crossing fragmented; declaring each orthogonal capability mixin once and composing them via multiple inheritance at the owner derives the whole product automatically (Paper 1 Proposition 4.2, Theorem 4.5, Corollary 4.12).",
        "one orthogonal mixin per capability bundle composed via multiple inheritance at the owning classes",
        "connected component of >= 3 classes with >= 2 crossing capability bundles (each >= 1 identical concrete method or >= 2 identical declarations) and positive single-parent ancestry gap d_down > 0",
        (
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
            CapabilityTag.MRO_ORDERING,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.NORMALIZED_AST,
        ),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
        metrics=lambda candidate: candidate.metrics(),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_symbols = self._focused_target_symbols(modules, includes_path)
        if not target_symbols:
            return []
        _light_projections, _class_index, bodies, _aliases = (
            _focused_header_overlap_state(modules)
        )
        if not bodies.overlaps_sharing_with(target_symbols):
            return []
        projections = tuple(
            CompactModuleClassProjectionFamily._required_module_projection(module)
            if module.has_family_batch(CompactModuleClassProjectionFamily)
            else module.fact(ModuleClassOverlapProjection).projection
            for module in modules
        )
        context = CompactClassRepositoryContext.from_projections(projections, config)
        verdicts = self._verdicts_for_compact_context(context)
        candidates = tuple(
            candidate
            for candidate in product_factorization_candidates(verdicts)
            if candidate.class_symbols & target_symbols
        )
        return [
            self._finding_for_candidate(candidate) for candidate in candidates
        ]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[ProductFactorizationCandidate, ...]:
        del config
        return product_factorization_candidates(
            self._verdicts_for_compact_context(context)
        )


__all__ = ("ManualProductEnumerationDetector",)
