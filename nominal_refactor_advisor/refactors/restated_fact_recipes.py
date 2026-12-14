"""Executable recipes for restated-fact findings whose factoring an operation performs."""

from __future__ import annotations


from nominal_refactor_advisor.codemod_runtime import (
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ForwarderInlineConcept
from nominal_refactor_advisor.refactors.class_overlap import (
    FoldSharedDeclarationsIntoBaseOperation,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PrewarmTypeCheckerMixin,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.function_operations import InlineForwarderOperation
from nominal_refactor_advisor.refactors.module_move import DissolveModuleOperation
from nominal_refactor_advisor.refactors.sibling_overrides import (
    SiblingOverrideFindingRecipeSynthesizer,
    sibling_override_candidates,
)


class ForwarderInlineFindingRecipeSynthesizer(
    PrewarmTypeCheckerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ForwarderInlineConcept,
):
    """Inline every forward of a facade that proves, one operation each.

    The finding's evidence after the facade's own line names each forwarding
    member. A forward the operation refuses stays, and its refusal is the
    recipe's rejection only when no forward proves.
    """

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "inlining forwarders requires source context and the forwarding members",
                (NeededInput.PROOF,),
            )
        proved: list[InlineForwarderOperation] = []
        refused: list[str] = []
        refused_needs: list[NeededInput] = []
        for member in finding.evidence[1:]:
            operation = InlineForwarderOperation(
                target=SourceRewriteTarget(file_path=member.file_path, qualname=member.symbol),
                rationale=f"Read the held object where {member.symbol} only forwarded to it.",
            )
            try:
                operation.source_edits(context)
            except ValueError as error:
                refused.append(f"{member.symbol}: {error}")
                refused_needs.extend(NeedsInput.needs_of(error))
                continue
            proved.append(operation)
        if not proved:
            return self.rejected_evaluation("; ".join(refused), tuple(refused_needs))
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-inline-forwarders",
            reason="Consumers read the held object; the forwards are deleted.",
        )
        for operation in proved:
            recipe = recipe.with_operation(operation)
        return self.executable_evaluation(recipe)




