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
from nominal_refactor_advisor.refactor_concepts import (
    AttributeAliasMethodConcept,
    DeadModuleDissolutionConcept,
    ForwarderInlineConcept,
)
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
from nominal_refactor_advisor.refactors.module_collapse import DeleteDeadModuleOperation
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


class DeadModuleDissolutionFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    DeadModuleDissolutionConcept,
):
    """Dissolve an empty/re-export dead module, or delete an unreached dead module outright."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "dissolving a dead module requires source context and its path",
                (NeededInput.PROOF,),
            )
        target = SourceRewriteTarget(file_path=evidence.file_path)
        dissolve = DissolveModuleOperation(
            target=target,
            rationale="Nothing imports the module.",
        )
        try:
            dissolve.source_edits(context)
            dissolve.source_file_deletions(context)
        except ValueError:
            delete_dead = DeleteDeadModuleOperation(
                target=target,
                rationale="Nothing imports the module.",
            )
            try:
                delete_dead.source_edits(context)
                delete_dead.source_file_deletions(context)
            except ValueError as error:
                return self.stopped_evaluation(error)
            return self.executable_evaluation(
                RefactorRecipe(
                    recipe_id=f"{finding.stable_id}-delete-dead-module",
                    reason="Delete the dead module nothing reaches.",
                ).with_operation(delete_dead)
            )
        return self.executable_evaluation(
            RefactorRecipe(
                recipe_id=f"{finding.stable_id}-dissolve-module",
                reason="Delete the module nothing imports.",
            ).with_operation(dissolve)
        )


class AttributeAliasMethodFindingRecipeSynthesizer(
    PrewarmTypeCheckerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    AttributeAliasMethodConcept,
):
    """Inline a lone attribute-alias method/property at every consumer, or lift a
    repeated alias onto the shared base its declaring classes inherit."""

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "factoring an attribute-alias method requires source context and member evidence",
                (NeededInput.PROOF,),
            )
        if len(finding.evidence) == 1:
            return self._evaluate_lone_alias(finding, context)
        return self._evaluate_repeated_alias(finding, context)

    def _evaluate_lone_alias(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        member = finding.evidence[0]
        operation = InlineForwarderOperation(
            target=SourceRewriteTarget(file_path=member.file_path, qualname=member.symbol),
            rationale=f"Read the receiver attribute directly instead of calling alias `{member.symbol}`.",
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=f"Consumers read the aliased attribute directly; `{member.symbol}` is deleted.",
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    def _evaluate_repeated_alias(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        evidence_keys = frozenset(
            (location.file_path, location.symbol) for location in finding.evidence
        )
        override_candidate = next(
            (
                cand
                for cand in sibling_override_candidates(snapshot.class_overlap_verdicts)
                if frozenset(
                    (indexed.file_path, f"{indexed.qualname}.{cand.name}")
                    for indexed, _line in cand.answering
                )
                == evidence_keys
            ),
            None,
        )
        if override_candidate is not None:
            return override_candidate.evaluate_override_recipe(
                finding, context, SiblingOverrideFindingRecipeSynthesizer()
            )
        index = snapshot.overlap_class_index
        member_names = {
            location.symbol.rsplit(".", 1)[-1]
            for location in finding.evidence
            if "." in location.symbol
        }
        if len(member_names) != 1:
            return self.rejected_evaluation(
                "repeated attribute-alias evidence does not name a single member",
                (NeededInput.PROOF,),
            )
        (method_name,) = tuple(member_names)
        declaring_classes = []
        for location in finding.evidence:
            class_qualname = location.symbol.rsplit(".", 1)[0]
            class_symbol = index.symbol_for(
                file_path=location.file_path, qualname=class_qualname
            )
            if class_symbol is None:
                return self.rejected_evaluation(
                    f"`{location.symbol}` left the source",
                    (NeededInput.PROOF,),
                )
            declaring_classes.append(index.classes_by_symbol[class_symbol])
        shared_direct_bases = set.intersection(
            *(
                {
                    base
                    for base in indexed.resolved_base_symbols
                    if base in index.classes_by_symbol
                }
                for indexed in declaring_classes
            )
        )
        if len(shared_direct_bases) != 1:
            names = ", ".join(f"`{indexed.qualname}`" for indexed in declaring_classes)
            return self.rejected_evaluation(
                f"repeated attribute alias `{method_name}` across {names} has no single "
                "shared direct scanned base; declare or pick a shared base",
                (NeededInput.OWNER_PICK,),
            )
        base = index.classes_by_symbol[next(iter(shared_direct_bases))]
        operation = FoldSharedDeclarationsIntoBaseOperation(
            target=SourceRewriteTarget(
                file_path=base.file_path,
                qualname=base.qualname,
            ),
            member_names=(method_name,),
            rationale=(
                f"Declare `{method_name}` once on `{base.qualname}` and delete the "
                "repeated aliases on its subclasses."
            ),
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Every subclass of `{base.qualname}` declares `{method_name}` "
                    "identically; hoist it onto the shared base."
                ),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
