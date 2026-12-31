from __future__ import annotations
from nominal_refactor_advisor.codemod_runtime import FindingRecipeActionKey
from nominal_refactor_advisor.refactors.finding_recipes import StandaloneRecipeSynthesizer
import ast
from collections.abc import Sequence
from dataclasses import replace
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipeOperation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_base import CollapseIntermediateClassAuthorityOperation, DeleteUnusedBaseOperation, HoistSharedBaseOperation
from nominal_refactor_advisor.refactors.class_member_authority import PromoteClassMembersToAncestorOperation, PromoteExactLeafMethodsToAncestorOperation
from nominal_refactor_advisor.refactors.collapse_shadow_enum import CollapseShadowEnumStrategyOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, ParallelMirroredLeafFamilyFindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.refactors.frontier_cleanup import DeleteOrphanedNoOpHookOperation, DeleteShadowedClassDeclarationOperation, EliminateManufacturedAbsenceOperation, EnforceAbstractMethodOperation, RemoveFirstPartyDefensiveGuardOperation, UnpackTupleSubscriptSideEffectOperation
from nominal_refactor_advisor.refactors.module_collapse import DeleteDeadModuleOperation
from nominal_refactor_advisor.refactors.rebase_class import ReorderShadowedBasesOperation
from nominal_refactor_advisor.refactors.restated_fact_recipes import AttributeAliasMethodFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.semantic_overlap_method import SemanticOverlapMethodFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.sibling_overrides import LiftSiblingOverrideOperation
from nominal_refactor_advisor.refactors.sibling_predicate import (
    ExtractSiblingPredicateHelperOperation,
    find,
)
_INERT_BASES: frozenset[str] = frozenset({'builtins.object', 'object', 'abc.ABC', 'ABC', 'typing.Generic', 'Generic', 'typing.Protocol', 'Protocol'})

def _direct_method_finder(class_node: ast.ClassDef, method_name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    (matched): ast.FunctionDef | ast.AsyncFunctionDef | None = None
    def _visit(_node):
        nonlocal matched
        match _node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node:
                if node.name == method_name: matched = node
    for stmt in class_node.body:
        _visit(stmt)
        if matched is not None: return matched
    return None

def _class_qualname(symbol: str) -> str: return symbol.rpartition('.')[0] if '.' in symbol else symbol

def _collapse_base_op(target: SourceRewriteTarget, replacement: SourceRewriteTarget, rationale: str) -> CollapseIntermediateClassAuthorityOperation: return CollapseIntermediateClassAuthorityOperation(target=target, replacement_base=replacement, rationale=rationale)

def _redundant_mixin_collapse_finding_recipe_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    snapshot = context.execution_snapshot()
    family_index = snapshot.required_class_family_index
    primary = finding.evidence[0]
    if (sym := snapshot.overlap_class_index.symbol_for(file_path=primary.file_path, qualname=_class_qualname(primary.symbol))) is None or sym not in family_index.classes_by_symbol:
        return self.rejected_evaluation(f'`{primary.symbol}` is not a scanned class in current source', (NeededInput.PROOF,))
    cls_info = family_index.classes_by_symbol[sym]
    if finding.detector_id == 'mro_depth_ceiling':
        _family_index = context.execution_snapshot().required_class_family_index
        operations: list[RefactorRecipeOperation] = []
        for anc_sym in _family_index.ancestor_symbols(sym):
            if anc_sym == sym or anc_sym not in _family_index.classes_by_symbol:
                continue
            anc_cls = _family_index.classes_by_symbol[anc_sym]
            if len((_non_neutral := tuple((_base for _base in anc_cls.resolved_base_symbols if _base not in _INERT_BASES)))) != 1 or _non_neutral[0] not in _family_index.classes_by_symbol:
                continue
            _parent_cls = _family_index.classes_by_symbol[_non_neutral[0]]
            operations.append(_collapse_base_op(SourceRewriteTarget.for_symbol(anc_cls.file_path, anc_cls.qualname), SourceRewriteTarget.for_symbol(_parent_cls.file_path, _parent_cls.qualname), f'Collapse intermediate base `{anc_cls.qualname}` into `{_parent_cls.qualname}` to reduce MRO depth.'))
        return self.rejected_evaluation('no behavior-free single-parent intermediate base found in MRO', (NeededInput.SOURCE_CHANGE,)) if not operations else self.prove_operations_for_finding(finding, context, operations, 'Collapse behavior-free intermediate bases to bring MRO depth under ceiling.', recipe_id=f'{finding.stable_id}-collapse-mro-intermediates')
    non_neutral = tuple((base for base in cls_info.resolved_base_symbols if base not in _INERT_BASES))
    target = SourceRewriteTarget.for_symbol(cls_info.file_path, cls_info.qualname)
    if not non_neutral:
        op: RefactorRecipeOperation = DeleteUnusedBaseOperation(target=target, rationale=f'Delete redundant mixin `{cls_info.qualname}` and remove it from subclass base lists.')
    elif len(non_neutral) == 1 and non_neutral[0] in family_index.classes_by_symbol:
        parent_cls = family_index.classes_by_symbol[non_neutral[0]]
        op = _collapse_base_op(target, SourceRewriteTarget.for_symbol(parent_cls.file_path, parent_cls.qualname), f'Collapse single-parent mixin `{cls_info.qualname}` into `{parent_cls.qualname}`.')
    else:
        return self.rejected_evaluation(f"`{cls_info.qualname}` carries multiple non-neutral bases ({', '.join(non_neutral)}); fold its members into its consumer directly", (NeededInput.SOURCE_CHANGE,))
    return self.prove_operations_for_finding(finding, context, (op,), f'Collapse redundant mixin `{cls_info.qualname}` out of the hierarchy.', recipe_id=f'{finding.stable_id}-collapse-redundant-mixin')
RedundantMixinCollapseFindingRecipeSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('single_consumer_mixin', 'single_field_marker_mixin'), synthesize_fn=_redundant_mixin_collapse_finding_recipe_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, requires_evidence=True)

def _sibling_hierarchy_hoist_finding_recipe_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    snapshot = context.execution_snapshot()
    family_index = snapshot.required_class_family_index
    index = snapshot.overlap_class_index
    resolved_syms: list[str] = []
    evidence_methods: set[str] = set()
    for loc in finding.evidence:
        owner_cand = _class_qualname(loc.symbol)
        if '.' in loc.symbol:
            evidence_methods.add(loc.symbol.rpartition('.')[2])
        if owner_cand in family_index.classes_by_symbol:
            sym: str | None = owner_cand
        else:
            sym = index.symbol_for(file_path=loc.file_path, qualname=owner_cand)
        if sym is not None and sym in family_index.classes_by_symbol and (sym not in resolved_syms):
            resolved_syms.append(sym)
    if len(resolved_syms) < 2:
        return self.rejected_evaluation('fewer than 2 evidence classes resolved in current source snapshot', (NeededInput.PROOF,))
    if finding.detector_id == 'under_hoisted_capability':
        base_cls = family_index.classes_by_symbol[resolved_syms[0]]
        cap_cls = family_index.classes_by_symbol[resolved_syms[1]]
        return self.prove_operations_for_finding(finding, context, (HoistSharedBaseOperation(target=SourceRewriteTarget.for_symbol(cap_cls.file_path, cap_cls.qualname), hoisted_base=SourceRewriteTarget.for_symbol(base_cls.file_path, base_cls.qualname), rationale=f'Hoist shared base `{base_cls.qualname}` onto `{cap_cls.qualname}`.'),), f'Hoist `{base_cls.qualname}` onto `{cap_cls.qualname}` across the family.', recipe_id=f'{finding.stable_id}-hoist-under-hoisted-capability')
    ancestors_by_sym = {sym: {a for a in set(family_index.ancestor_symbols(sym)) | {sym} if a in family_index.classes_by_symbol} for sym in resolved_syms}
    common_ancestors = set.intersection(*ancestors_by_sym.values()) if ancestors_by_sym else set()
    if not (common_ancestors := {a for a in common_ancestors if sum((1 for sym in resolved_syms if sym != a and a in family_index.ancestor_symbols(sym))) >= 2}):
        return self.rejected_evaluation('sibling evidence classes share no repository-declared common ancestor', (NeededInput.SOURCE_CHANGE,))
    ancestor_sym = max(common_ancestors, key=lambda a: len(family_index.ancestor_symbols(a)))
    ancestor_cls = family_index.classes_by_symbol[ancestor_sym]
    ancestor_target = SourceRewriteTarget.for_symbol(ancestor_cls.file_path, ancestor_cls.qualname)
    if (promoted := self.prove_operations_for_finding(finding, context, (PromoteExactLeafMethodsToAncestorOperation(target=ancestor_target, rationale=f'Promote duplicated sibling methods onto common ancestor `{ancestor_cls.qualname}`.'),), f'Promote duplicated sibling members to `{ancestor_cls.qualname}`.', recipe_id=f'{finding.stable_id}-hoist-to-common-ancestor')).status.candidate or len(evidence_methods) != 1:
        return promoted
    shared_method = next(iter(evidence_methods))
    if (lifted := self.prove_operations_for_finding(finding, context, (LiftSiblingOverrideOperation(target=ancestor_target, member_name=shared_method, rationale=f'Lift duplicated sibling method `{shared_method}` onto `{ancestor_cls.qualname}`.'),), f'Lift duplicated sibling method `{shared_method}` onto `{ancestor_cls.qualname}`.', recipe_id=f'{finding.stable_id}-lift-sibling-method')).status.candidate:
        return lifted
    if (compact_ancestor := (compact_index := snapshot.compact_class_index).class_for(ancestor_sym)) is None or shared_method in compact_ancestor.direct_declared_member_names:
        return promoted
    resolved_set = frozenset(resolved_syms)
    for desc_sym in compact_index.descendant_symbols(ancestor_sym):
        if desc_sym in resolved_set:
            continue
        if (desc_cls := compact_index.class_for(desc_sym)) is None:
            return promoted
        if shared_method in desc_cls.direct_declared_member_names:
            continue
        if not any((anc in resolved_set for anc in compact_index.ancestor_symbols(desc_sym))):
            return promoted
    method_dumps: set[str] = set()
    promote_ops: list[RefactorRecipeOperation] = []
    for sym in resolved_syms:
        if (sib_node := find(snapshot.parsed_module_for_source_path((sib_cls := family_index.classes_by_symbol[sym]).file_path).module, sib_cls.qualname)) is None or (method_node := _direct_method_finder(sib_node, shared_method)) is None:
            return promoted
        method_dumps.add(ast.dump(method_node, include_attributes=False))
        promote_ops.append(PromoteClassMembersToAncestorOperation(target=SourceRewriteTarget.for_symbol(sib_cls.file_path, sib_cls.qualname), destination=ancestor_target, member_names=(shared_method,), rationale=f'Promote identical sibling method `{shared_method}` from `{sib_cls.qualname}` onto `{ancestor_cls.qualname}`.'))
    if len(method_dumps) != 1:
        return promoted
    coalesced = self.prove_operations_for_finding(finding, context, tuple(promote_ops), f'Promote identical sibling method `{shared_method}` onto `{ancestor_cls.qualname}`.', recipe_id=f'{finding.stable_id}-promote-identical-sibling-method')
    return coalesced if coalesced.status.candidate else promoted
SiblingHierarchyHoistFindingRecipeSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('sibling_method_duplication', 'near_duplicate_template_block', 'under_hoisted_capability', 'repeated_base_bundle'), synthesize_fn=_sibling_hierarchy_hoist_finding_recipe_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=FindingEvidenceActionKeysMixin().action_keys_for_finding, missing_context_reason='sibling hierarchy hoisting requires source context and at least 2 evidence sites', min_evidence_count=2, missing_evidence_reason='sibling hierarchy hoisting requires source context and at least 2 evidence sites')

def _repeated_sibling_predicate_finding_recipe_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    snapshot = context.execution_snapshot()
    family_index = snapshot.required_class_family_index
    index = snapshot.overlap_class_index
    if (owner_cand := _class_qualname((first_loc := finding.evidence[0]).symbol)) in family_index.classes_by_symbol:
        cls_sym: str | None = owner_cand
    else:
        cls_sym = index.symbol_for(file_path=first_loc.file_path, qualname=owner_cand)
    if cls_sym is None or cls_sym not in family_index.classes_by_symbol:
        return self.rejected_evaluation(f'owning class for `{first_loc.symbol}` not resolved in current source snapshot', (NeededInput.PROOF,))
    cls_rec = family_index.classes_by_symbol[cls_sym]
    return self.prove_operations_for_finding(finding, context, (ExtractSiblingPredicateHelperOperation(target=SourceRewriteTarget.for_symbol(cls_rec.file_path, cls_rec.qualname), predicate_key='', rationale=f'Extract repeated sibling predicate on `{cls_rec.qualname}` into one shared helper.'),), f'Extract repeated sibling predicate onto `{cls_rec.qualname}`.', recipe_id=f'{finding.stable_id}-extract-sibling-predicate')
RepeatedSiblingPredicateFindingRecipeSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('repeated_sibling_predicate',), synthesize_fn=_repeated_sibling_predicate_finding_recipe_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=FindingEvidenceActionKeysMixin().action_keys_for_finding, requires_evidence=True)
class SemanticOverlapFamilyStandaloneSynthesizer(SemanticOverlapMethodFindingRecipeSynthesizer):
    target_detector_names = ('semantic_overlap_method_family', 'overlapping_inheritance_families')
class RepeatedPropertyAliasStandaloneSynthesizer(AttributeAliasMethodFindingRecipeSynthesizer):
    target_detector_names = ('repeated_property_alias_hooks',)

class ParallelUnrootedFamilyStandaloneSynthesizer(ParallelMirroredLeafFamilyFindingRecipeSynthesizer):
    target_detector_names = ('parallel_unrooted_family',)
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if (initial := super().evaluate_recipe_for_finding(finding, context)).candidate_recipes or context is None or (not finding.evidence) or ('lacks authority evidence' not in initial.rejection_reason): return initial
        loc = finding.evidence[0]
        repo_sym = context.execution_snapshot().overlap_class_index.symbol_for(file_path=loc.file_path, qualname=_class_qualname(loc.symbol))
        authority_loc = replace(loc, symbol=repo_sym) if repo_sym is not None else loc
        return super().evaluate_recipe_for_finding(replace(finding, authority_evidence=authority_loc, evidence=(authority_loc, *finding.evidence[1:])), context)

def _earlier_same_name_class_line(snapshot: CodemodSourceSnapshot, file_path: str, live_line: int) -> int | None:
    if (module_node := snapshot.module_nodes_by_file_path.get(file_path)) is None: return None
    def _search(body: Sequence[ast.stmt]) -> int | None:
        first_by_name: dict[str, int] = {}
        for stmt in body:
            match stmt:
                case ast.ClassDef() as cls_node:
                    if cls_node.lineno == live_line and cls_node.name in first_by_name: return first_by_name[cls_node.name]
                    first_by_name.setdefault(cls_node.name, cls_node.lineno)
                    if (nested := _search(cls_node.body)) is not None: return nested
                case _: pass
        return None
    return _search(module_node.body)

def _shadow_enum_strategy_standalone_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    primary = finding.evidence[0]
    base_qualname = _class_qualname(primary.symbol)
    return self.prove_operations_for_finding(finding, context, (CollapseShadowEnumStrategyOperation(target=SourceRewriteTarget(file_path=primary.file_path, qualname=base_qualname), rationale=f'Fold shadow-enum strategy `{base_qualname}` onto its mirrored Enum.'),), f'Fold shadow-enum strategy `{base_qualname}` onto its mirrored Enum.', recipe_id=f'{finding.stable_id}-collapse-shadow-enum-strategy')
ShadowEnumStrategyStandaloneSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('shadow_enum_strategy',), synthesize_fn=_shadow_enum_strategy_standalone_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, requires_evidence=True)

def _base_method_shadows_sibling_mixin_standalone_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    index = context.execution_snapshot().overlap_class_index
    sub_ev, base_ev, mixin_ev = (finding.evidence[0], finding.evidence[1], finding.evidence[2])
    sub_qualname, _, method_name = sub_ev.symbol.rpartition('.')
    base_sym = index.symbol_for(file_path=base_ev.file_path, qualname=_class_qualname(base_ev.symbol))
    mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=_class_qualname(mixin_ev.symbol))
    return self.rejected_evaluation(f'evidence `{sub_ev.symbol}` does not name `Class.method`', (NeededInput.PROOF,)) if not sub_qualname or not method_name else self.rejected_evaluation(f'could not resolve shadowed MRO family symbols for `{sub_ev.symbol}`', (NeededInput.PROOF,)) if base_sym is None or mixin_sym is None else self.prove_operations_for_finding(finding, context, (ReorderShadowedBasesOperation(target=SourceRewriteTarget(file_path=sub_ev.file_path, qualname=sub_qualname), shadowing_base=base_sym, shadowed_mixin=mixin_sym, method_name=method_name, rationale=f'Place `{mixin_sym}` ahead of `{base_sym}` on `{sub_qualname}` so `{method_name}` resolves to the sibling mixin override.'),), f'Reorder `{sub_qualname}` bases so `{mixin_sym}.{method_name}` is not shadowed.', recipe_id=f'{finding.stable_id}-reorder-shadowed-bases')
BaseMethodShadowsSiblingMixinStandaloneSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('base_method_shadows_sibling_mixin',), synthesize_fn=_base_method_shadows_sibling_mixin_standalone_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, missing_context_reason='reordering shadowed bases requires source context and subclass/base/mixin evidence', min_evidence_count=3, missing_evidence_reason='reordering shadowed bases requires source context and subclass/base/mixin evidence')

def _duplicate_class_declaration_standalone_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    snapshot = context.execution_snapshot()
    primary = finding.evidence[0]
    return self.rejected_evaluation(f'could not locate shadowed duplicate class before {primary.file_path}:{primary.line}', (NeededInput.SOURCE_CHANGE,)) if (shadowed_line := _earlier_same_name_class_line(snapshot, primary.file_path, primary.line)) is None else self.prove_operations_for_finding(finding, context, (DeleteShadowedClassDeclarationOperation(target=SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol), shadowed_line=shadowed_line, live_line=primary.line, rationale=f'Delete shadowed duplicate class `{primary.symbol}` at line {shadowed_line}.'),), f'Delete identical shadowed duplicate class `{primary.symbol}`.', recipe_id=f'{finding.stable_id}-delete-shadowed-class')
DuplicateClassDeclarationStandaloneSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('duplicate_class_declaration',), synthesize_fn=_duplicate_class_declaration_standalone_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, requires_evidence=True)

def _orphaned_no_op_hook_standalone_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    hook_loc = finding.evidence[1]
    owner_symbol, _, method_name = hook_loc.symbol.rpartition('.')
    if not owner_symbol or not method_name:
        return self.rejected_evaluation(f'hook evidence `{hook_loc.symbol}` does not name `Class.method`', (NeededInput.PROOF,))
    owner_cls = context.execution_snapshot().required_class_family_index.class_for(owner_symbol)
    return self.prove_operations_for_finding(finding, context, (DeleteOrphanedNoOpHookOperation(target=SourceRewriteTarget(file_path=hook_loc.file_path, qualname=owner_cls.qualname if owner_cls is not None else owner_symbol), method_name=method_name, rationale=f'Delete unoverridden no-op hook `{hook_loc.symbol}` and its dead calls.'),), f'Delete unoverridden no-op hook `{hook_loc.symbol}` and its pure dead calls.', recipe_id=f'{finding.stable_id}-delete-orphaned-noop-hook')
OrphanedNoOpHookStandaloneSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('orphaned_noop_hook',), synthesize_fn=_orphaned_no_op_hook_standalone_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, missing_context_reason='deleting an orphaned no-op hook requires source context and call/hook evidence', min_evidence_count=2, missing_evidence_reason='deleting an orphaned no-op hook requires source context and call/hook evidence')

def _first_party_defensive_shim_standalone_synthesizer_synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
    snapshot = context.execution_snapshot()
    primary = finding.evidence[0]
    parsed = snapshot.parsed_module_for_source_path(primary.file_path)
    if primary.line == 1 and primary.symbol == parsed.module_name:
        operation: RefactorRecipeOperation = DeleteDeadModuleOperation(target=SourceRewriteTarget(file_path=primary.file_path, qualname=''), rationale=f'Delete unreferenced first-party re-export stub `{parsed.module_name}`.')
        recipe_id = f'{finding.stable_id}-delete-reexport-stub'
        reason = f'Delete unreferenced first-party re-export stub `{parsed.module_name}`.'
    else:
        operation = RemoveFirstPartyDefensiveGuardOperation(target=SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol), line=primary.line, rationale=f'Remove first-party defensive guard at `{primary.file_path}:{primary.line}`.')
        recipe_id = f'{finding.stable_id}-remove-first-party-guard'
        reason = f'Remove first-party defensive guard at `{primary.file_path}:{primary.line}`.'
    return self.prove_operations_for_finding(finding, context, (operation,), reason, recipe_id=recipe_id)
FirstPartyDefensiveShimStandaloneSynthesizer = StandaloneRecipeSynthesizer(detector_ids=('first_party_defensive_shim',), synthesize_fn=_first_party_defensive_shim_standalone_synthesizer_synthesize_recipe_for_finding, concept_types=(ClassFamilyAuthorityConcept,), action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding, requires_evidence=True)


def _pseudo_abstract_owner_qualname(finding: RefactorFinding) -> tuple[str, str] | None:
    if not finding.evidence:
        return None
    primary = finding.evidence[0]
    owner_qual, sep, _method_name = primary.symbol.rpartition(".")
    return (primary.file_path, owner_qual) if sep and owner_qual else None


def _pseudo_abstract_action_keys(finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
    if (resolved := _pseudo_abstract_owner_qualname(finding)) is None:
        return ()
    return FindingRecipeActionKey.from_finding_file_subjects(finding, (resolved,))


def _pseudo_abstract_method_standalone_synthesizer_synthesize_recipe_for_finding(
    self, finding: RefactorFinding, context: CodemodSelectorContext
) -> FindingRecipeEvaluation:
    if (resolved := _pseudo_abstract_owner_qualname(finding)) is None:
        return self.rejected_evaluation(
            "pseudo-abstract method evidence does not name `Class.method`",
            (NeededInput.PROOF,),
        )
    file_path, owner_qual = resolved
    operation = EnforceAbstractMethodOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=owner_qual),
        rationale=f"Enforce `ABC` + `@abstractmethod` on `{owner_qual}`.",
    )
    return self.prove_operations_for_finding(
        finding,
        context,
        (operation,),
        f"Enforce `ABC` + `@abstractmethod` on `{owner_qual}`.",
        recipe_id=f"{finding.stable_id}-enforce-abstract-method",
    )


PseudoAbstractMethodStandaloneSynthesizer = StandaloneRecipeSynthesizer(
    detector_ids=("pseudo_abstract_method",),
    synthesize_fn=_pseudo_abstract_method_standalone_synthesizer_synthesize_recipe_for_finding,
    concept_types=(ClassFamilyAuthorityConcept,),
    action_keys_fn=_pseudo_abstract_action_keys,
    requires_evidence=True,
)



def _strip_module_prefix(snapshot: CodemodSourceSnapshot, file_path: str, symbol: str) -> str:
    mod_name = snapshot.parsed_module_for_source_path(file_path).module_name
    prefix = f"{mod_name}."
    return symbol[len(prefix) :] if symbol.startswith(prefix) else symbol


def _has_paired_same_callable_evidence(ev) -> bool:
    if len(ev) != 2:
        return False
    return ev[0].file_path == ev[1].file_path and ev[0].symbol == ev[1].symbol


def _manufactured_absence_standalone_synthesizer_synthesize_recipe_for_finding(
    self, finding: RefactorFinding, context: CodemodSelectorContext
) -> FindingRecipeEvaluation:
    ev = finding.evidence
    if not _has_paired_same_callable_evidence(ev):
        return self.rejected_evaluation(
            f"stateful nullable attribute or `has_*` sentinel carrier `{ev[0].symbol}` requires nominal state-subtype factoring in source",
            (NeededInput.SOURCE_CHANGE,),
        )
    snapshot = context.execution_snapshot()
    qualname = _strip_module_prefix(snapshot, ev[0].file_path, ev[0].symbol)
    op = EliminateManufacturedAbsenceOperation(
        target=SourceRewriteTarget(file_path=ev[0].file_path, qualname=qualname),
        bind_line=ev[0].line,
        compare_line=ev[1].line,
        rationale=f"Eliminate manufactured `None` `.get()` probe in `{ev[0].symbol}`.",
    )
    return self.prove_operations_for_finding(
        finding,
        context,
        (op,),
        f"Replace manufactured `None` `.get()` probe in `{ev[0].symbol}` with direct membership lookup.",
        recipe_id=f"{finding.stable_id}-eliminate-manufactured-absence",
    )


ManufacturedAbsenceStandaloneSynthesizer = StandaloneRecipeSynthesizer(
    detector_ids=("manufactured_absence",),
    synthesize_fn=_manufactured_absence_standalone_synthesizer_synthesize_recipe_for_finding,
    concept_types=(ClassFamilyAuthorityConcept,),
    action_keys_fn=FindingEvidenceActionKeysMixin().action_keys_for_finding,
    requires_evidence=True,
)


def _tuple_subscript_side_effect_standalone_synthesizer_synthesize_recipe_for_finding(
    self, finding: RefactorFinding, context: CodemodSelectorContext
) -> FindingRecipeEvaluation:
    primary = finding.evidence[0]
    snapshot = context.execution_snapshot()
    qualname = _strip_module_prefix(snapshot, primary.file_path, primary.symbol)
    op = UnpackTupleSubscriptSideEffectOperation(
        target=SourceRewriteTarget(file_path=primary.file_path, qualname=qualname),
        line=primary.line,
        rationale=f"Unpack subscripted tuple side effect at `{primary.file_path}:{primary.line}`.",
    )
    return self.prove_operations_for_finding(
        finding,
        context,
        (op,),
        f"Unpack subscripted tuple side effect in `{primary.symbol}` into sequential statements.",
        recipe_id=f"{finding.stable_id}-unpack-tuple-subscript-side-effect",
    )


TupleSubscriptSideEffectStandaloneSynthesizer = StandaloneRecipeSynthesizer(
    detector_ids=("tuple_subscript_side_effect",),
    synthesize_fn=_tuple_subscript_side_effect_standalone_synthesizer_synthesize_recipe_for_finding,
    concept_types=(ClassFamilyAuthorityConcept,),
    action_keys_fn=PrimaryEvidenceActionKeysMixin().action_keys_for_finding,
    requires_evidence=True,
)
