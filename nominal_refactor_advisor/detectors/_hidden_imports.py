"""Imports of scanned modules the load-time graph does not see."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, ScanCache

from nominal_refactor_advisor.detectors._base import (
    CompactContextCandidateDetector,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.hidden_imports import (
    CompactHiddenImportPlan,
    HiddenImportModuleFacts,
    HiddenImportModuleFamily,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.hidden_imports import HiddenImportPlan
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.refactors.hidden_imports import PromoteHiddenImportsOperation
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.stage_proof import ImportScopeStages
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept


class CompactHiddenImportCandidateDetector[HiddenImportCandidateT](
    CompactContextCandidateDetector[
        HiddenImportModuleFacts,
        CompactHiddenImportPlan,
        HiddenImportCandidateT,
    ],
):
    """Candidate detector sharing one compact hidden-import plan across detectors."""

    module_projection_family = HiddenImportModuleFamily
    compact_shared_context_builder = staticmethod(
        CompactHiddenImportPlan.from_projections
    )

    @classmethod
    def _compact_context_from_projections(
        cls,
        projections: Sequence[HiddenImportModuleFacts],
        config: DetectorConfig,
    ) -> CompactHiddenImportPlan:
        return CompactHiddenImportPlan.from_projections(projections, config)

    @classmethod
    def _compact_context_from_shared(
        cls,
        context: object | None,
    ) -> CompactHiddenImportPlan:
        return CompactHiddenImportPlan.require(context)


@dataclass(frozen=True)
class HiddenImportCandidate:
    """One module's hidden imports, as the plan judged them."""

    file_path: str
    module_name: str
    line: int
    accepted: int
    reaching: tuple[str, ...]
    """The module each import refused for a cycle would load the importer through."""
    unpromotable: int


@ScanCache.cached
def _focused_hidden_import_plan(
    modules: ParsedModuleSet,
) -> CompactHiddenImportPlan:
    projections = tuple(
        fact
        for module in modules
        for fact in module.family_batch(HiddenImportModuleFamily).items
    )
    return CompactHiddenImportPlan.from_projections(projections)


class HiddenImportDetector(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    NominalBoundaryConcept,
    CompactHiddenImportCandidateDetector[HiddenImportCandidate],
):
    """A module whose guarded or function-local imports close no load-time cycle."""

    stage_proof = ImportScopeStages
    action_key_child_subject = "hidden_imports"
    candidate_type = HiddenImportCandidate
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(
        PatternId.HIDDEN_IMPORT,
        "A module hides imports that close no cycle",
        "The module imports a scanned module under `TYPE_CHECKING` or inside a function, and importing it at the top closes no load-time cycle, even with every other accepted promotion in place: the hidden edge guards against a cycle that is not there.",
        "the imports at the module's top",
        "a guarded or function-local import of a scanned module whose targets reach no module that loads the importer, judged against the graph with every earlier accepted import added",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        has_target_hidden = any(
            fact.hidden
            for module in target_modules
            for fact in module.family_batch(HiddenImportModuleFamily).items
        )
        if not has_target_hidden:
            return []
        target_names = frozenset(m.module_name for m in target_modules)
        context = _focused_hidden_import_plan(modules)
        candidates = tuple(
            HiddenImportCandidate(
                summary.file_path,
                summary.module_name,
                summary.first_accepted_line,
                summary.accepted_count,
                summary.cycle_reaching,
                summary.unpromotable_count,
            )
            for summary in context.module_summaries
            if summary.module_name in target_names
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_context(
        self,
        context: CompactHiddenImportPlan,
        config: DetectorConfig,
    ) -> tuple[HiddenImportCandidate, ...]:
        del config
        return tuple(
            HiddenImportCandidate(
                summary.file_path,
                summary.module_name,
                summary.first_accepted_line,
                summary.accepted_count,
                summary.cycle_reaching,
                summary.unpromotable_count,
            )
            for summary in context.module_summaries
        )

    def _finding_for_candidate(self, candidate: HiddenImportCandidate) -> RefactorFinding:
        kept = (
            f"; {len(candidate.reaching)} stay, closing a cycle through "
            + ", ".join(f"`{module}`" for module in sorted(set(candidate.reaching)))
            if candidate.reaching
            else ""
        )
        unpromotable = f"; {candidate.unpromotable} need a source change first" if candidate.unpromotable else ""
        return self.build_finding(
            f"`{candidate.module_name}` hides {candidate.accepted} import(s) that close no cycle{kept}{unpromotable}.",
            (SourceLocation(candidate.file_path, candidate.line, candidate.module_name),),
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "promoting hidden imports needs source context and its module",
                (NeededInput.PROOF,),
            )
        operation = PromoteHiddenImportsOperation(target=SourceRewriteTarget(file_path=evidence.file_path))
        plan = context.module_set.fact(HiddenImportPlan)
        accepted = plan.accepted_in(evidence.file_path)
        refused = plan.refused_in(evidence.file_path)
        reason = (
            f"Promote {len(accepted)} accepted hidden import(s); leave {len(refused)} "
            "refused import(s) in place."
            if refused
            else "Each moved import closes no load-time cycle, even with every other accepted one in place."
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=reason,
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = (
    "CompactHiddenImportCandidateDetector",
    "HiddenImportCandidate",
    "HiddenImportDetector",
)
