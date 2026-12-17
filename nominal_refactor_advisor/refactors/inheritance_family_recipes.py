"""Standalone finding-recipe synthesizers for inheritance, mixin, and sibling-duplication detectors."""

from __future__ import annotations

import ast
from collections.abc import Sequence
from dataclasses import replace

from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
    RefactorRecipeOperation,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_base import (
    CollapseIntermediateClassAuthorityOperation,
    DeleteUnusedBaseOperation,
    HoistSharedBaseOperation,
)
from nominal_refactor_advisor.refactors.class_member_authority import (
    PromoteClassMembersToAncestorOperation,
    PromoteExactLeafMethodsToAncestorOperation,
)
from nominal_refactor_advisor.refactors.collapse_shadow_enum import (
    CollapseShadowEnumStrategyOperation,
)
from nominal_refactor_advisor.refactors.finding_recipes import (
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ParallelMirroredLeafFamilyFindingRecipeSynthesizer,
    PrimaryEvidenceActionKeysMixin,
)
from nominal_refactor_advisor.refactors.frontier_cleanup import (
    DeleteOrphanedNoOpHookOperation,
    DeleteShadowedClassDeclarationOperation,
    RemoveFirstPartyDefensiveGuardOperation,
)
from nominal_refactor_advisor.refactors.module_collapse import DeleteDeadModuleOperation
from nominal_refactor_advisor.refactors.rebase_class import ReorderShadowedBasesOperation
from nominal_refactor_advisor.refactors.restated_fact_recipes import (
    AttributeAliasMethodFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.semantic_overlap_method import (
    SemanticOverlapMethodFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.refactors.sibling_overrides import (
    LiftSiblingOverrideOperation,
)
from nominal_refactor_advisor.refactors.sibling_predicate import (
    ExtractSiblingPredicateHelperOperation,
    _ClassNodeLocator,
)

_INERT_BASES: frozenset[str] = frozenset(
    {
        "builtins.object",
        "object",
        "abc.ABC",
        "ABC",
        "typing.Generic",
        "Generic",
        "typing.Protocol",
        "Protocol",
    }
)


class _DirectMethodFinder(ShallowAstNodeProbe):
    """Locate one direct `def`/`async def` statement in a class body without `isinstance`."""

    def __init__(self, method_name: str) -> None:
        self._method_name = method_name
        self.matched: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == self._method_name:
            self.matched = node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        if node.name == self._method_name:
            self.matched = node

    @classmethod
    def find(
        cls,
        class_node: ast.ClassDef,
        method_name: str,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        finder = cls(method_name)
        for stmt in class_node.body:
            finder.visit(stmt)
            if finder.matched is not None:
                return finder.matched
        return None


def _class_qualname(symbol: str) -> str:
    """Return the enclosing class qualname for a `Class.method` or `Class` evidence symbol."""

    return symbol.rpartition(".")[0] if "." in symbol else symbol


def _registered_detectors(*detector_ids: str) -> tuple[type[IssueDetector], ...]:
    resolved: list[type[IssueDetector]] = []
    for detector_id in detector_ids:
        det = IssueDetector.registered_detector_type_for_id(detector_id)
        if det is not None:
            resolved.append(det)
    return tuple(resolved)


def _prove_operations_recipe(
    synthesizer: FindingRecipeSynthesizer,
    *,
    recipe_id: str,
    reason: str,
    operations: Sequence[RefactorRecipeOperation],
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    recipe = RefactorRecipe(recipe_id=recipe_id, reason=reason)
    try:
        for operation in operations:
            recipe = recipe.with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


def _delete_base_op(target: SourceRewriteTarget, rationale: str) -> DeleteUnusedBaseOperation:
    return DeleteUnusedBaseOperation(target=target, rationale=rationale)


def _collapse_base_op(
    target: SourceRewriteTarget,
    replacement: SourceRewriteTarget,
    rationale: str,
) -> CollapseIntermediateClassAuthorityOperation:
    return CollapseIntermediateClassAuthorityOperation(
        target=target,
        replacement_base=replacement,
        rationale=rationale,
    )


class RedundantMixinCollapseFindingRecipeSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Collapse redundant single-consumer, marker, or deep-MRO intermediate mixins."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "single_consumer_mixin",
            "single_field_marker_mixin",
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "collapsing a redundant mixin requires source context and class evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index
        primary = finding.evidence[0]
        sym = index.symbol_for(
            file_path=primary.file_path, qualname=_class_qualname(primary.symbol)
        )
        if sym is None or sym not in family_index.classes_by_symbol:
            return self.rejected_evaluation(
                f"`{primary.symbol}` is not a scanned class in current source",
                (NeededInput.PROOF,),
            )
        cls_info = family_index.classes_by_symbol[sym]
        if finding.detector_id == "mro_depth_ceiling":
            return self._evaluate_mro_collapse(finding, sym, context)
        non_neutral = tuple(
            base for base in cls_info.resolved_base_symbols if base not in _INERT_BASES
        )
        target = SourceRewriteTarget.for_symbol(cls_info.file_path, cls_info.qualname)
        if not non_neutral:
            op: RefactorRecipeOperation = _delete_base_op(target, (
                    f"Delete redundant mixin `{cls_info.qualname}` and remove it "
                    "from subclass base lists."
                ))
        elif len(non_neutral) == 1 and non_neutral[0] in family_index.classes_by_symbol:
            parent_cls = family_index.classes_by_symbol[non_neutral[0]]
            op = _collapse_base_op(target, SourceRewriteTarget.for_symbol(parent_cls.file_path, parent_cls.qualname), (
                    f"Collapse single-parent mixin `{cls_info.qualname}` into "
                    f"`{parent_cls.qualname}`."
                ))
        else:
            return self.rejected_evaluation(
                f"`{cls_info.qualname}` carries multiple non-neutral bases "
                f"({', '.join(non_neutral)}); fold its members into its consumer directly",
                (NeededInput.SOURCE_CHANGE,),
            )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-collapse-redundant-mixin",
            reason=f"Collapse redundant mixin `{cls_info.qualname}` out of the hierarchy.",
            operations=(op,),
            context=context,
        )

    def _evaluate_mro_collapse(
        self,
        finding: RefactorFinding,
        leaf_sym: str,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        operations: list[RefactorRecipeOperation] = []
        for anc_sym in family_index.ancestor_symbols(leaf_sym):
            if anc_sym == leaf_sym or anc_sym not in family_index.classes_by_symbol:
                continue
            anc_cls = family_index.classes_by_symbol[anc_sym]
            non_neutral = tuple(
                base
                for base in anc_cls.resolved_base_symbols
                if base not in _INERT_BASES
            )
            if len(non_neutral) != 1 or non_neutral[0] not in family_index.classes_by_symbol:
                continue
            parent_cls = family_index.classes_by_symbol[non_neutral[0]]
            operations.append(
                _collapse_base_op(SourceRewriteTarget.for_symbol(anc_cls.file_path, anc_cls.qualname), SourceRewriteTarget.for_symbol(parent_cls.file_path, parent_cls.qualname), (
                        f"Collapse intermediate base `{anc_cls.qualname}` into "
                        f"`{parent_cls.qualname}` to reduce MRO depth."
                    ))
            )
        if not operations:
            return self.rejected_evaluation(
                "no behavior-free single-parent intermediate base found in MRO",
                (NeededInput.SOURCE_CHANGE,),
            )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-collapse-mro-intermediates",
            reason="Collapse behavior-free intermediate bases to bring MRO depth under ceiling.",
            operations=operations,
            context=context,
        )


class SiblingHierarchyHoistFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Hoist duplicated sibling methods or shared capabilities onto their proved common ancestor."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "sibling_method_duplication",
            "near_duplicate_template_block",
            "under_hoisted_capability",
            "repeated_base_bundle",
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "sibling hierarchy hoisting requires source context and at least 2 evidence sites",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index
        resolved_syms: list[str] = []
        evidence_methods: set[str] = set()
        for loc in finding.evidence:
            owner_cand = _class_qualname(loc.symbol)
            if "." in loc.symbol:
                evidence_methods.add(loc.symbol.rpartition(".")[2])
            if owner_cand in family_index.classes_by_symbol:
                sym: str | None = owner_cand
            else:
                sym = index.symbol_for(file_path=loc.file_path, qualname=owner_cand)
            if sym is not None and sym in family_index.classes_by_symbol:
                if sym not in resolved_syms:
                    resolved_syms.append(sym)
        if len(resolved_syms) < 2:
            return self.rejected_evaluation(
                "fewer than 2 evidence classes resolved in current source snapshot",
                (NeededInput.PROOF,),
            )
        if finding.detector_id == "under_hoisted_capability":
            base_cls = family_index.classes_by_symbol[resolved_syms[0]]
            cap_cls = family_index.classes_by_symbol[resolved_syms[1]]
            op: RefactorRecipeOperation = HoistSharedBaseOperation(
                target=SourceRewriteTarget.for_symbol(cap_cls.file_path, cap_cls.qualname),
                hoisted_base=SourceRewriteTarget.for_symbol(base_cls.file_path, base_cls.qualname),
                rationale=(
                    f"Hoist shared base `{base_cls.qualname}` onto `{cap_cls.qualname}`."
                ),
            )
            return _prove_operations_recipe(
                self,
                recipe_id=f"{finding.stable_id}-hoist-under-hoisted-capability",
                reason=f"Hoist `{base_cls.qualname}` onto `{cap_cls.qualname}` across the family.",
                operations=(op,),
                context=context,
            )
        ancestors_by_sym = {
            sym: {
                a
                for a in (set(family_index.ancestor_symbols(sym)) | {sym})
                if a in family_index.classes_by_symbol
            }
            for sym in resolved_syms
        }
        common_ancestors = (
            set.intersection(*ancestors_by_sym.values()) if ancestors_by_sym else set()
        )
        common_ancestors = {
            a
            for a in common_ancestors
            if sum(
                1
                for sym in resolved_syms
                if sym != a and a in family_index.ancestor_symbols(sym)
            )
            >= 2
        }
        if not common_ancestors:
            return self.rejected_evaluation(
                "sibling evidence classes share no repository-declared common ancestor",
                (NeededInput.SOURCE_CHANGE,),
            )
        ancestor_sym = max(
            common_ancestors,
            key=lambda a: len(family_index.ancestor_symbols(a)),
        )
        ancestor_cls = family_index.classes_by_symbol[ancestor_sym]
        ancestor_target = SourceRewriteTarget.for_symbol(
            ancestor_cls.file_path, ancestor_cls.qualname
        )
        promote_op = PromoteExactLeafMethodsToAncestorOperation(
            target=ancestor_target,
            rationale=(
                f"Promote duplicated sibling methods onto common ancestor "
                f"`{ancestor_cls.qualname}`."
            ),
        )
        promoted = _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-hoist-to-common-ancestor",
            reason=f"Promote duplicated sibling members to `{ancestor_cls.qualname}`.",
            operations=(promote_op,),
            context=context,
        )
        if promoted.status.candidate or len(evidence_methods) != 1:
            return promoted
        shared_method = next(iter(evidence_methods))
        lift_op = LiftSiblingOverrideOperation(
            target=ancestor_target,
            member_name=shared_method,
            rationale=(
                f"Lift duplicated sibling method `{shared_method}` onto `{ancestor_cls.qualname}`."
            ),
        )
        lifted = _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-lift-sibling-method",
            reason=f"Lift duplicated sibling method `{shared_method}` onto `{ancestor_cls.qualname}`.",
            operations=(lift_op,),
            context=context,
        )
        if lifted.status.candidate:
            return lifted

        # Soundness check (Paper1 H <= R_req, Paper4 Thm 2.6): only hoist onto
        # `ancestor_cls` when every evidence sibling defines an AST-identical
        # `shared_method`, `ancestor_cls` does not already declare it, and every
        # other descendant of `ancestor_cls` either inherits from a participating
        # sibling or already declares its own `shared_method`.
        compact_index = snapshot.compact_class_index
        compact_ancestor = compact_index.class_for(ancestor_sym)
        if compact_ancestor is None or shared_method in compact_ancestor.direct_declared_member_names:
            return promoted
        resolved_set = frozenset(resolved_syms)
        for desc_sym in compact_index.descendant_symbols(ancestor_sym):
            if desc_sym in resolved_set:
                continue
            desc_cls = compact_index.class_for(desc_sym)
            if desc_cls is None:
                return promoted
            if shared_method in desc_cls.direct_declared_member_names:
                continue
            if not any(anc in resolved_set for anc in compact_index.ancestor_symbols(desc_sym)):
                return promoted

        method_dumps: set[str] = set()
        promote_ops: list[RefactorRecipeOperation] = []
        for sym in resolved_syms:
            sib_cls = family_index.classes_by_symbol[sym]
            sib_parsed = snapshot.parsed_module_for_source_path(sib_cls.file_path)
            sib_node = _ClassNodeLocator.find(sib_parsed.module, sib_cls.qualname)
            if sib_node is None:
                return promoted
            method_node = _DirectMethodFinder.find(sib_node, shared_method)
            if method_node is None:
                return promoted
            method_dumps.add(ast.dump(method_node, include_attributes=False))
            promote_ops.append(
                PromoteClassMembersToAncestorOperation(
                    target=SourceRewriteTarget.for_symbol(sib_cls.file_path, sib_cls.qualname),
                    destination=ancestor_target,
                    member_names=(shared_method,),
                    rationale=(
                        f"Promote identical sibling method `{shared_method}` from "
                        f"`{sib_cls.qualname}` onto `{ancestor_cls.qualname}`."
                    ),
                )
            )
        if len(method_dumps) != 1:
            return promoted
        coalesced = _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-promote-identical-sibling-method",
            reason=(
                f"Promote identical sibling method `{shared_method}` onto "
                f"`{ancestor_cls.qualname}`."
            ),
            operations=tuple(promote_ops),
            context=context,
        )
        return coalesced if coalesced.status.candidate else promoted


class RepeatedSiblingPredicateFindingRecipeSynthesizer(
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Extract a repeated non-trivial boolean predicate across >=3 sibling methods onto one class helper."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("repeated_sibling_predicate")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "repeated sibling predicate extraction requires source context and evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        family_index = snapshot.required_class_family_index
        index = snapshot.overlap_class_index
        first_loc = finding.evidence[0]
        owner_cand = _class_qualname(first_loc.symbol)
        if owner_cand in family_index.classes_by_symbol:
            cls_sym: str | None = owner_cand
        else:
            cls_sym = index.symbol_for(file_path=first_loc.file_path, qualname=owner_cand)
        if cls_sym is None or cls_sym not in family_index.classes_by_symbol:
            return self.rejected_evaluation(
                f"owning class for `{first_loc.symbol}` not resolved in current source snapshot",
                (NeededInput.PROOF,),
            )
        cls_rec = family_index.classes_by_symbol[cls_sym]
        op = ExtractSiblingPredicateHelperOperation(
            target=SourceRewriteTarget.for_symbol(cls_rec.file_path, cls_rec.qualname),
            predicate_key="",
            rationale=(
                f"Extract repeated sibling predicate on `{cls_rec.qualname}` into one shared helper."
            ),
        )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-extract-sibling-predicate",
            reason=f"Extract repeated sibling predicate onto `{cls_rec.qualname}`.",
            operations=(op,),
            context=context,
        )


class SemanticOverlapFamilyStandaloneSynthesizer(
    SemanticOverlapMethodFindingRecipeSynthesizer
):
    """Standalone synthesizer binding semantic-overlap family detectors without MRO bloat."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors(
            "semantic_overlap_method_family",
            "overlapping_inheritance_families",
        )


class RepeatedPropertyAliasStandaloneSynthesizer(
    AttributeAliasMethodFindingRecipeSynthesizer
):
    """Standalone synthesizer binding repeated property alias hooks without MRO bloat."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("repeated_property_alias_hooks")


class ParallelUnrootedFamilyStandaloneSynthesizer(
    ParallelMirroredLeafFamilyFindingRecipeSynthesizer
):
    """Standalone synthesizer binding parallel unrooted families without MRO bloat."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("parallel_unrooted_family")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        initial = super().evaluate_recipe_for_finding(finding, context)
        if initial.candidate_recipes or context is None:
            return initial
        if not finding.evidence:
            return initial
        if "lacks authority evidence" not in initial.rejection_reason:
            return initial
        loc = finding.evidence[0]
        snapshot = context.execution_snapshot()
        repo_sym = snapshot.overlap_class_index.symbol_for(
            file_path=loc.file_path, qualname=_class_qualname(loc.symbol)
        )
        authority_loc = replace(loc, symbol=repo_sym) if repo_sym is not None else loc
        return super().evaluate_recipe_for_finding(
            replace(
                finding,
                authority_evidence=authority_loc,
                evidence=(authority_loc, *finding.evidence[1:]),
            ),
            context,
        )


def _earlier_same_name_class_line(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    live_line: int,
) -> int | None:
    """Find the earlier same-name `ClassDef` line in the same body as the `ClassDef` at `live_line`."""
    module_node = snapshot.module_nodes_by_file_path.get(file_path)
    if module_node is None:
        return None

    def _search(body: Sequence[ast.stmt]) -> int | None:
        first_by_name: dict[str, int] = {}
        for stmt in body:
            match stmt:
                case ast.ClassDef() as cls_node:
                    if cls_node.lineno == live_line and cls_node.name in first_by_name:
                        return first_by_name[cls_node.name]
                    first_by_name.setdefault(cls_node.name, cls_node.lineno)
                    nested = _search(cls_node.body)
                    if nested is not None:
                        return nested
                case _:
                    pass
        return None

    return _search(module_node.body)


class ShadowEnumStrategyStandaloneSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Wire `ShadowEnumStrategyDetector` (P167) into `nra fix --frontier`."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("shadow_enum_strategy")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "collapsing a shadow-enum strategy requires source context and class evidence",
                (NeededInput.PROOF,),
            )
        primary = finding.evidence[0]
        base_qualname = _class_qualname(primary.symbol)
        operation = CollapseShadowEnumStrategyOperation(
            target=SourceRewriteTarget(file_path=primary.file_path, qualname=base_qualname),
            rationale=f"Fold shadow-enum strategy `{base_qualname}` onto its mirrored Enum.",
        )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-collapse-shadow-enum-strategy",
            reason=f"Fold shadow-enum strategy `{base_qualname}` onto its mirrored Enum.",
            operations=(operation,),
            context=context,
        )


class BaseMethodShadowsSiblingMixinStandaloneSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Wire `BaseMethodShadowsSiblingMixinDetector` into `nra fix --frontier`."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("base_method_shadows_sibling_mixin")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 3:
            return self.rejected_evaluation(
                "reordering shadowed bases requires source context and subclass/base/mixin evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        sub_ev, base_ev, mixin_ev = finding.evidence[0], finding.evidence[1], finding.evidence[2]
        sub_qualname, _, method_name = sub_ev.symbol.rpartition(".")
        base_sym = index.symbol_for(
            file_path=base_ev.file_path, qualname=_class_qualname(base_ev.symbol)
        )
        mixin_sym = index.symbol_for(
            file_path=mixin_ev.file_path, qualname=_class_qualname(mixin_ev.symbol)
        )
        if not sub_qualname or not method_name:
            return self.rejected_evaluation(
                f"evidence `{sub_ev.symbol}` does not name `Class.method`",
                (NeededInput.PROOF,),
            )
        if base_sym is None or mixin_sym is None:
            return self.rejected_evaluation(
                f"could not resolve shadowed MRO family symbols for `{sub_ev.symbol}`",
                (NeededInput.PROOF,),
            )
        operation = ReorderShadowedBasesOperation(
            target=SourceRewriteTarget(file_path=sub_ev.file_path, qualname=sub_qualname),
            shadowing_base=base_sym,
            shadowed_mixin=mixin_sym,
            method_name=method_name,
            rationale=(
                f"Place `{mixin_sym}` ahead of `{base_sym}` on `{sub_qualname}` so "
                f"`{method_name}` resolves to the sibling mixin override."
            ),
        )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-reorder-shadowed-bases",
            reason=f"Reorder `{sub_qualname}` bases so `{mixin_sym}.{method_name}` is not shadowed.",
            operations=(operation,),
            context=context,
        )


class DuplicateClassDeclarationStandaloneSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Wire `DuplicateClassDeclarationDetector` into `nra fix --frontier`."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("duplicate_class_declaration")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "deleting a duplicate class requires source context and primary evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        shadowed_line = _earlier_same_name_class_line(snapshot, primary.file_path, primary.line)
        if shadowed_line is None:
            return self.rejected_evaluation(
                f"could not locate shadowed duplicate class before {primary.file_path}:{primary.line}",
                (NeededInput.SOURCE_CHANGE,),
            )
        operation = DeleteShadowedClassDeclarationOperation(
            target=SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol),
            shadowed_line=shadowed_line,
            live_line=primary.line,
            rationale=f"Delete shadowed duplicate class `{primary.symbol}` at line {shadowed_line}.",
        )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-delete-shadowed-class",
            reason=f"Delete identical shadowed duplicate class `{primary.symbol}`.",
            operations=(operation,),
            context=context,
        )


class OrphanedNoOpHookStandaloneSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Wire `OrphanedNoOpHookDetector` into `nra fix --frontier`."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("orphaned_noop_hook")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or len(finding.evidence) < 2:
            return self.rejected_evaluation(
                "deleting an orphaned no-op hook requires source context and call/hook evidence",
                (NeededInput.PROOF,),
            )
        hook_loc = finding.evidence[1]
        owner_symbol, _, method_name = hook_loc.symbol.rpartition(".")
        if not owner_symbol or not method_name:
            return self.rejected_evaluation(
                f"hook evidence `{hook_loc.symbol}` does not name `Class.method`",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        owner_cls = snapshot.required_class_family_index.class_for(owner_symbol)
        owner_qualname = (
            owner_cls.qualname
            if owner_cls is not None
            else owner_symbol
        )
        operation = DeleteOrphanedNoOpHookOperation(
            target=SourceRewriteTarget(file_path=hook_loc.file_path, qualname=owner_qualname),
            method_name=method_name,
            rationale=f"Delete unoverridden no-op hook `{hook_loc.symbol}` and its dead calls.",
        )
        return _prove_operations_recipe(
            self,
            recipe_id=f"{finding.stable_id}-delete-orphaned-noop-hook",
            reason=f"Delete unoverridden no-op hook `{hook_loc.symbol}` and its pure dead calls.",
            operations=(operation,),
            context=context,
        )


class FirstPartyDefensiveShimStandaloneSynthesizer(
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """Wire `FirstPartyDefensiveShimDetector` (P163) into `nra fix --frontier`."""

    @classmethod
    def target_detector_types(cls) -> tuple[type[IssueDetector], ...]:
        return _registered_detectors("first_party_defensive_shim")

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "removing a first-party defensive shim requires source context and evidence",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        primary = finding.evidence[0]
        parsed = snapshot.parsed_module_for_source_path(primary.file_path)
        if primary.line == 1 and primary.symbol == parsed.module_name:
            operation: RefactorRecipeOperation = DeleteDeadModuleOperation(
                target=SourceRewriteTarget(file_path=primary.file_path, qualname=""),
                rationale=f"Delete unreferenced first-party re-export stub `{parsed.module_name}`.",
            )
            recipe_id = f"{finding.stable_id}-delete-reexport-stub"
            reason = f"Delete unreferenced first-party re-export stub `{parsed.module_name}`."
        else:
            operation = RemoveFirstPartyDefensiveGuardOperation(
                target=SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol),
                line=primary.line,
                rationale=f"Remove first-party defensive guard at `{primary.file_path}:{primary.line}`.",
            )
            recipe_id = f"{finding.stable_id}-remove-first-party-guard"
            reason = f"Remove first-party defensive guard at `{primary.file_path}:{primary.line}`."
        return _prove_operations_recipe(
            self,
            recipe_id=recipe_id,
            reason=reason,
            operations=(operation,),
            context=context,
        )
