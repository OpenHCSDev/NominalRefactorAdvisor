"""Detect capability mixins repeated across leaf subclasses of a shared base."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.forgotten_capability import (
    ForgottenCapabilityCandidate,
)
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import (
    RepeatedLeafMixinCandidate,
    repeated_leaf_mixin_candidates,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import HoistRepeatedLeafMixinOperation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactor_concepts import RepeatedLeafMixinConcept
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target


class RepeatedLeafMixinDetector(
    CompactClassRepositoryCandidateDetector[RepeatedLeafMixinCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    RepeatedLeafMixinConcept,
):
    """A capability mixin manually repeated on sibling leaf subclasses instead of their shared base."""

    finding_spec = finding_spec_template(
        PatternId.REPEATED_LEAF_MIXIN,
        "Leaf subclasses repeat a capability mixin that belongs on their shared base",
        "Subclasses of a shared base manually repeat the same non-conflicting mixin parent in their base lists instead of inheriting it once on the owning base (Proposition 4.2, Theorem 4.14).",
        "the shared owning base inheriting the mixin once, with redundant leaf base entries removed",
        "resolved class-hierarchy graph where sibling leaves under a shared base repeat a non-conflicting mixin (either 100% leaf coverage or a non-discriminating read-only capability mixin)",
        (
            CapabilityTag.MRO_ORDERING,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
        (
            ObservationTag.CLASS_FAMILY,
        ),
    )
    supports_focused_report_scope = True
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
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        discriminated_cache: dict[str, bool] = {}

        def _is_discriminated(name: str) -> bool:
            cached = discriminated_cache.get(name)
            if cached is not None:
                return cached
            for module in modules:
                if name not in module.source:
                    continue
                for proj in collect_family_items(
                    module, CompactModuleClassProjectionFamily
                ):
                    if any(
                        ref.role.distinguishes_identity
                        and ref.reference_parts
                        and ref.reference_parts[-1] == name
                        for ref in proj.class_references
                    ) or any(
                        guard.type_reference_parts
                        and guard.type_reference_parts[-1] == name
                        for guard in proj.exact_type_guards
                    ):
                        discriminated_cache[name] = True
                        return True
            discriminated_cache[name] = False
            return False

        candidates = tuple(
            candidate
            for candidate in repeated_leaf_mixin_candidates(
                class_index,
                target_paths=target_paths,
                is_discriminated=_is_discriminated,
            )
            if ForgottenCapabilityCandidate.for_pair(
                class_index, candidate.mixin.symbol, candidate.base.symbol
            )
            is None
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[RepeatedLeafMixinCandidate, ...]:
        del config
        # Leaves repeating family base `B` beside capability `C` read here as "hoist `B`
        # onto `C`"; when members of `B` forgot `C`, the fix is `B` inheriting `C`
        # (Pattern 134), and making `C` inherit `B` would hide the members that forgot it.
        return tuple(
            candidate
            for candidate in repeated_leaf_mixin_candidates(
                context.class_index, context.projections
            )
            if ForgottenCapabilityCandidate.for_pair(
                context.class_index, candidate.mixin.symbol, candidate.base.symbol
            )
            is None
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None:
            return self.rejected_evaluation(
                "hoisting a repeated leaf mixin requires source context",
                (NeededInput.PROOF,),
            )
        return self._evaluate_hoist(finding, finding.evidence, context)

    def _evaluate_hoist(
        self,
        finding: RefactorFinding,
        evidence_items: tuple[SourceLocation, ...],
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        if len(evidence_items) < 2:
            return self.rejected_evaluation(
                "hoisting a repeated leaf mixin requires base and mixin evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev = evidence_items[0]
        mixin_ev = evidence_items[1]
        base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol)
        mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)
        if base_sym is None or mixin_sym is None:
            return self.rejected_evaluation(
                f"`{base_ev.symbol}` or `{mixin_ev.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        base_cls = index.classes_by_symbol[base_sym]
        mixin_cls = index.classes_by_symbol[mixin_sym]
        covered_targets = tuple(
            source_rewrite_target(index.classes_by_symbol[sym])
            for ev in evidence_items[2:]
            if (sym := index.symbol_for(file_path=ev.file_path, qualname=ev.symbol))
            is not None
        )
        if not covered_targets:
            return self.rejected_evaluation(
                f"no covered leaf subclasses remain for `{mixin_cls.qualname}` under `{base_cls.qualname}`",
                (NeededInput.PROOF,),
            )
        operation = HoistRepeatedLeafMixinOperation(
            target=source_rewrite_target(base_cls),
            mixin_target=source_rewrite_target(mixin_cls),
            covered_targets=covered_targets,
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Hoist `{mixin_cls.qualname}` onto `{base_cls.qualname}` so covered leaves "
                    "inherit it once from their shared base."
                ),
            ).with_proved_operation(operation, context)
        except (NeedsInput, ValueError) as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = ("RepeatedLeafMixinDetector",)
