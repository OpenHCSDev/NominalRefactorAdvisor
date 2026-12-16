"""Detect manually enumerated crossing capability products via bipartite graph optimization."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, suspend_cyclic_gc
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._class_overlap import (
    FocusedClassOverlapDetectorBase,
    _focused_header_overlap_state,
    _hydrate_overlap_verdicts,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.product_factorization import (
    ProductFactorizationCandidate,
    focused_product_factorization_seed_symbols,
    product_factorization_candidates,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.refactor_concepts import ClassBodyCompositionConcept
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import PrewarmSynthesizerMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.product_mixins import plan_from_bundles


class ManualProductEnumerationDetector(
    FocusedClassOverlapDetectorBase[ProductFactorizationCandidate],
    PrewarmSynthesizerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassBodyCompositionConcept,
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
        del config
        target_symbols = self._focused_target_symbols(modules, includes_path)
        if not target_symbols:
            return []
        with suspend_cyclic_gc():
            light_projections, class_index, bodies, _aliases = (
                _focused_header_overlap_state(modules)
            )
            light_verdicts = ClassOverlapVerdicts(light_projections, class_index)
            light_verdicts.__dict__["bodies"] = bodies
            pass1_seed, pass2_seed = focused_product_factorization_seed_symbols(
                light_verdicts, target_symbols
            )
            if not pass1_seed and not pass2_seed:
                return []
            if pass2_seed:
                overlap_hydrate_seed = frozenset(
                    sym
                    for candidate in light_verdicts.candidates_touching(pass2_seed)
                    for sym in (candidate.owner.symbol, *candidate.restating_symbols)
                )
                if overlap_hydrate_seed:
                    verdicts = _hydrate_overlap_verdicts(modules, overlap_hydrate_seed)
                    reportable = verdicts.reportable_candidates_touching(
                        overlap_hydrate_seed
                    )
                else:
                    verdicts = light_verdicts
                    reportable = ()
                combined_seed = pass1_seed | pass2_seed
            else:
                verdicts = light_verdicts
                reportable = ()
                combined_seed = pass1_seed
            candidates = tuple(
                candidate
                for candidate in product_factorization_candidates(
                    verdicts,
                    reportable_candidates=reportable,
                    seed_symbols=combined_seed,
                    pass2_symbols=pass2_seed,
                )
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
        verdicts = self._verdicts_for_compact_context(context)
        target_symbols = context.focused_class_symbols
        if target_symbols is not None:
            if not target_symbols:
                return ()
            pass1_seed, pass2_seed = focused_product_factorization_seed_symbols(
                verdicts, target_symbols
            )
            if not pass1_seed and not pass2_seed:
                return ()
            if pass2_seed:
                overlap_seed = frozenset(
                    sym
                    for candidate in verdicts.candidates_touching(pass2_seed)
                    for sym in (candidate.owner.symbol, *candidate.restating_symbols)
                )
                reportable = (
                    verdicts.reportable_candidates_touching(overlap_seed)
                    if overlap_seed
                    else ()
                )
            else:
                reportable = ()
            return tuple(
                candidate
                for candidate in product_factorization_candidates(
                    verdicts,
                    reportable_candidates=reportable,
                    seed_symbols=pass1_seed | pass2_seed,
                    pass2_symbols=pass2_seed,
                )
                if candidate.class_symbols & target_symbols
            )
        return product_factorization_candidates(verdicts)

    def _build_product_recipe(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> RefactorRecipe:
        bundles = finding.metrics.product_factorization_bundles()
        if not bundles:
            raise NeedsInput(
                "a manual product enumeration finding needs its bundles",
                NeededInput.PROOF,
            )
        snapshot = context.execution_snapshot()
        plan = plan_from_bundles(
            snapshot,
            finding.metrics.product_factorization_family_base(),
            bundles,
        )
        if plan is None:
            raise NeedsInput(
                "crossing capability bundles are no longer present in the current source",
                NeededInput.PROOF,
            )
        base_pick = finding.metrics.picked_base
        owner_name = finding.metrics.base_pick_owner_name(finding.authority_evidence)
        explicit_axes = () if base_pick is None else base_pick.explicit_product_axes()
        if not explicit_axes:
            raise NeedsInput(plan.owner_pick_hint(owner_name), NeededInput.OWNER_PICK)
        picks_by_members = {
            tuple(sorted(axis_pick.members)): axis_pick
            for axis_pick in explicit_axes
        }
        operation = plan.with_picks(plan.axes[0].anchor, picks_by_members)
        return RefactorRecipe(
            recipe_id=f"{finding.stable_id}-product-mixins",
            reason=finding.summary,
        ).with_proved_operation(operation, context)

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.stopped_evaluation(
                NeedsInput(
                    "a manual product enumeration finding needs source context",
                    NeededInput.PROOF,
                )
            )
        try:
            recipe = self._build_product_recipe(finding, context)
        except (NeedsInput, CodemodOperationPreflightError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = ("ManualProductEnumerationDetector",)
