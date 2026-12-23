from __future__ import annotations
import ast
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet, ScanCache, collect_family_items, statements_without_docstring
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjection, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import ClassLineNumbersGroup, CompactClassRepositoryContext, CompactContextCandidateDetector, ConcreteTypeUnionContractCandidate, ConfiguredModuleCollectorCandidateDetector, DetectorConfig, DynamicSelfFieldSelectionCandidate, ModuleCollectorCandidateDetector, OverlappingInheritanceFamiliesCandidate, PropertyAliasHookGroup, ReflectiveSelfAttributeCandidate, RegisteredUnionSurfaceCandidate, RepeatedBaseBundleCandidate, SemanticOverlapMethodCandidate, SemanticOverlapMethodFamilyCandidate, StringBackedReflectiveNominalLookupCandidate, declare_candidate_rule_detector, high_confidence_certified_spec, high_confidence_spec
from nominal_refactor_advisor.detectors._helpers import CompactMethodFamilyContext, _concrete_type_union_contract_candidates, _dynamic_self_field_selection_candidates, _property_alias_hook_groups, _reflective_self_attribute_candidates, _registered_union_surface_candidates, _repeated_base_bundle_candidates, _string_backed_reflective_nominal_lookup_candidates
from nominal_refactor_advisor.exact_method_authority import ExactLeafMethodAncestorPromotionComponent, ExactMethodRoleComponent
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding, RegistrationMetrics, RepeatedMethodMetrics, SentinelSimulationMetrics
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_member_authority import PromoteExactLeafMethodsToAncestorOperation
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.semantic_overlap_method import SemanticOverlapMethodFindingRecipeSynthesizer
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from collections import defaultdict
from collections.abc import Callable, Hashable
from typing import ClassVar, TypeVar
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.semantic_match import Maybe, as_ast, ast_sequence, attribute_call_match, constant_value, name_id, named_call_assignment, single_assign_target, single_item
from nominal_refactor_advisor.detectors._base import ClassMethodFamilyCandidate
from nominal_refactor_advisor.detectors._substrate_support import statements_without_docstring

@dataclass(frozen=True)
class AccumulatorFoldFamilyCandidate(ClassMethodFamilyCandidate):
    accumulator_type_name: str
    result_method_name: str
    source_parameter_names: tuple[str, ...]
    step_method_names: tuple[str, ...]
@dataclass(frozen=True)
class RegexGroupExtractorFamilyCandidate(ClassMethodFamilyCandidate):
    pattern_attribute_names: tuple[str, ...]
    matcher_names: tuple[str, ...]
    group_index: int
@dataclass(frozen=True)
class _AccumulatorFoldStatements:
    assign: ast.stmt
    loop: ast.For
    returned: ast.Return
@dataclass(frozen=True)
class _AccumulatorFoldContext:
    statements: _AccumulatorFoldStatements
    accumulator_name: str
    accumulator_type_name: str
    step_call: ast.Call
@dataclass(frozen=True)
class _AccumulatorFoldMethod:
    method_name: str
    line: int
    source_parameter_name: str
    accumulator_type_name: str
    step_method_name: str
    result_method_name: str
    @property
    def shape_key(self): return (self.accumulator_type_name, self.result_method_name)
_ParsedFamilyMethod = TypeVar('_ParsedFamilyMethod')
_ShapeKey = TypeVar('_ShapeKey', bound=Hashable)
def class_method_groups_shape_projector_project(method_parser: Callable[[ast.FunctionDef], _ParsedFamilyMethod | None], shape_key: Callable[[_ParsedFamilyMethod], _ShapeKey], module: ParsedModule) -> tuple[tuple[ast.ClassDef, tuple[_ParsedFamilyMethod, ...]], ...]:
    groups: list[tuple[ast.ClassDef, tuple[_ParsedFamilyMethod, ...]]] = []
    for class_node in (node for node in module.syntax_index.breadth_first_nodes if isinstance(node, ast.ClassDef)):
        grouped: dict[_ShapeKey, list[_ParsedFamilyMethod]] = defaultdict(list)
        for statement in class_node.body:
            if isinstance(statement, ast.FunctionDef) and (method := method_parser(statement)) is not None: grouped[shape_key(method)].append(method)
        groups.extend(((class_node, sorted_tuple(methods, key=lambda item: (item.line, item.method_name))) for methods in grouped.values() if not len(methods) < 2))
    return tuple(groups)
def _accumulator_fold_method(method: ast.FunctionDef) -> _AccumulatorFoldMethod | None:
    if (fold_shape := _accumulator_fold_shape(statements_without_docstring(method.body))) is None: return None
    accumulator_name, accumulator_type_name, loop, step_call, result_call = fold_shape
    if len((args := method.args.args)) <= (offset := (1 if args and args[0].arg in {'self', 'cls'} else 0)): return None
    source_parameter = args[offset].arg
    return None if not (isinstance(loop.iter, ast.Name) and loop.iter.id == source_parameter) else _AccumulatorFoldMethod(method_name=method.name, line=method.lineno, source_parameter_name=source_parameter, accumulator_type_name=accumulator_type_name, step_method_name=step_call.func.attr, result_method_name=result_call.func.attr)
def _accumulator_fold_shape(body: list[ast.stmt]) -> tuple[str, str, ast.For, ast.Call, ast.Call] | None:
    return Maybe.of(tuple(body) if len(body) == 3 else None).project(lambda statements: _AccumulatorFoldStatements(assign=statements[0], loop=statements[1], returned=statements[2]) if isinstance(statements[1], ast.For) and isinstance(statements[2], ast.Return) else None).combine(lambda statements: _accumulator_initializer(statements.assign), lambda statements, accumulator: _AccumulatorFoldContext(statements=statements, accumulator_name=accumulator[0], accumulator_type_name=accumulator[1], step_call=_accumulator_step_call(statements.loop, accumulator[0])) if _accumulator_step_call(statements.loop, accumulator[0]) is not None else None).combine(lambda context: _accumulator_result_call(context.statements.returned, context.accumulator_name), lambda context, result_call: (context.accumulator_name, context.accumulator_type_name, context.statements.loop, context.step_call, result_call)).unwrap_or_none()
def _accumulator_initializer(statement: ast.stmt) -> tuple[str, str] | None:
    if not isinstance(statement, ast.Assign): return None
    target = as_ast(single_assign_target(statement), ast.Name)
    call = as_ast(statement.value, ast.Call)
    return None if target is None or call is None or call.args or call.keywords else (target.id, ast.unparse(call.func))
def _accumulator_step_call(loop: ast.For, accumulator_name: str) -> ast.Call | None:
    target = as_ast(loop.target, ast.Name)
    expression = as_ast(single_item(loop.body), ast.Expr)
    call = as_ast(expression.value if expression is not None else None, ast.Call)
    arg = single_item(call.args) if call is not None else None
    return None if not (target is not None and call is not None and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and (call.func.value.id == accumulator_name) and (not call.keywords) and isinstance(arg, ast.Name) and (arg.id == target.id)) else call
def _accumulator_result_call(returned: ast.Return, accumulator_name: str) -> ast.Call | None:
    return None if not ((call := as_ast(returned.value, ast.Call)) is not None and isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and (call.func.value.id == accumulator_name) and (not call.args) and (not call.keywords)) else call
def _accumulator_fold_family_candidates(module: ParsedModule) -> tuple[AccumulatorFoldFamilyCandidate, ...]:
    return sorted_tuple([AccumulatorFoldFamilyCandidate(file_path=module.file_path, class_name=class_node.name, accumulator_type_name=ordered[0].accumulator_type_name, result_method_name=ordered[0].result_method_name, method_names=tuple((method.method_name for method in ordered)), line_numbers=tuple((method.line for method in ordered)), source_parameter_names=tuple((method.source_parameter_name for method in ordered)), step_method_names=tuple((method.step_method_name for method in ordered))) for class_node, ordered in class_method_groups_shape_projector_project(_accumulator_fold_method, lambda method: method.shape_key, module) if not len({method.step_method_name for method in ordered}) < 2], key=lambda item: (item.file_path, item.line_numbers, item.class_name))
@dataclass(frozen=True)
class _RegexGroupExtractorMethod:
    method_name: str
    line: int
    pattern_attribute_name: str
    matcher_name: str
    group_index: int
    supported_matcher_names: ClassVar[frozenset[str]] = frozenset({'search', 'match', 'fullmatch'})
    @classmethod
    def from_method(cls, method: ast.FunctionDef) -> _RegexGroupExtractorMethod | None:
        if (statements := ast_sequence(statements_without_docstring(method.body), ast.Assign, ast.Return)) is None: return None
        assign, returned = statements
        if (assignment := named_call_assignment(assign)) is None or (matcher := attribute_call_match(assignment.call, method_names=cls.supported_matcher_names, owner_type=ast.Attribute, owner_name='self', single_argument_required=True)) is None or (conditional := as_ast(returned.value, ast.IfExp)) is None or (name_id(conditional.test) != assignment.target_name):
            return None
        group_call = as_ast(conditional.body, ast.Call)
        if not CompactValueExpression.project(conditional.orelse).value_is_none_literal or group_call is None: return None
        group = attribute_call_match(group_call, method_name='group', owner_type=ast.Name, owner_name=assignment.target_name, single_argument_required=True)
        return None if not isinstance((group_index := (constant_value(group.single_argument) if group else None)), int) else cls(method_name=method.name, line=method.lineno, pattern_attribute_name=matcher.owner.attr, matcher_name=matcher.attribute.attr, group_index=group_index)
def _regex_group_extractor_family_candidates(module: ParsedModule) -> tuple[RegexGroupExtractorFamilyCandidate, ...]:
    candidates: list[RegexGroupExtractorFamilyCandidate] = []
    for class_node in (node for node in module.syntax_index.breadth_first_nodes if isinstance(node, ast.ClassDef)):
        methods = tuple((extractor for statement in class_node.body if isinstance(statement, ast.FunctionDef) for extractor in (_RegexGroupExtractorMethod.from_method(statement),) if extractor is not None))
        grouped: dict[int, list[_RegexGroupExtractorMethod]] = defaultdict(list)
        for method in methods: grouped[method.group_index].append(method)
        for group_index, grouped_methods in grouped.items():
            if len(grouped_methods) < 2: continue
            ordered = sorted_tuple(grouped_methods, key=lambda item: (item.line, item.method_name))
            candidates.append(RegexGroupExtractorFamilyCandidate(file_path=module.file_path, class_name=class_node.name, method_names=tuple((method.method_name for method in ordered)), line_numbers=tuple((method.line for method in ordered)), pattern_attribute_names=tuple((method.pattern_attribute_name for method in ordered)), matcher_names=tuple((method.matcher_name for method in ordered)), group_index=group_index))
    return tuple(candidates)

_REFLECTIVE_ATTRIBUTE_CONTRACT_REPLACEMENT_SHAPE = ObjectFamilyShape(shared_objects=('nominal_attribute_contract',))
MethodFamilyCandidateT = TypeVar('MethodFamilyCandidateT')
class RepeatedPropertyAliasHookDetector(ModuleCollectorCandidateDetector[PropertyAliasHookGroup]):
    detector_id = 'repeated_property_alias_hooks'
    candidate_collector = _property_alias_hook_groups
    finding_spec = high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Repeated property hook aliases should move into a shared base or mixin', 'Several subclasses re-declare the same one-line property hook over the same backing attribute. That is non-orthogonal hook duplication and should live once in a shared base or mixin.', 'single authoritative hook property implementation for a nominal subclass family', 'same property hook alias repeats across siblings of one base family', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST))
    def _finding_for_candidate(self, hg: PropertyAliasHookGroup) -> RefactorFinding:
        return self.build_finding(f"Subclasses {', '.join(hg.class_names)} of `{hg.base_name}` all implement `{hg.property_name}` as `return self.{hg.returned_attribute}`.", tuple((SourceLocation(hg.file_path, ln, f'{cn}.{hg.property_name}') for cn, ln in zip(hg.class_names, hg.line_numbers, strict=True))), metrics=hg.repeated_method_metrics)
@ScanCache.cached
def _focused_method_family_context(modules: ParsedModuleSet, needed_paths: frozenset[str]) -> CompactMethodFamilyContext:
    return CompactMethodFamilyContext.from_projections(tuple((i for m in modules if m.file_path in needed_paths for i in collect_family_items(m, CompactModuleClassProjectionFamily))), class_index=CompactClassFamilyIndex.from_modules(modules.modules))
class _CompactMethodFamilyDetectorBase(CompactContextCandidateDetector[CompactModuleClassProjection, CompactMethodFamilyContext, MethodFamilyCandidateT], Generic[MethodFamilyCandidateT]):
    module_projection_family = CompactModuleClassProjectionFamily
    supports_focused_report_scope = True
    compact_shared_context_builder = staticmethod(CompactClassRepositoryContext.from_projections)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (in_scope := frozenset((m.file_path for m in modules if includes_path(m.path)))): return []
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = ci.classes_by_symbol
        if not (in_syms := {sym for sym, c in classes.items() if c.file_path in in_scope}): return []
        touched = {s for sym in in_syms for s in (sym, *ci.ancestor_symbols(sym), *ci.descendant_symbols(sym))}
        needed = {s for sym in touched for s in (sym, *ci.ancestor_symbols(sym), *ci.descendant_symbols(sym))}
        return [self._finding_for_candidate(c) for c in self._candidates_from_compact_context(_focused_method_family_context(modules, frozenset((classes[s].file_path for s in needed if s in classes)) | in_scope), config)]
    @classmethod
    def _compact_context_from_projections(cls, projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> CompactMethodFamilyContext: return CompactMethodFamilyContext.from_projections(projections)
    @classmethod
    def _compact_context_from_shared(cls, context: object | None) -> CompactMethodFamilyContext: return (r := CompactClassRepositoryContext.require(context)).cached(CompactMethodFamilyContext, lambda: CompactMethodFamilyContext.from_projections(r.projections, class_index=r.class_index))
    def _candidates_from_compact_context(self, context: CompactMethodFamilyContext, config: DetectorConfig) -> Sequence[MethodFamilyCandidateT]: return context.candidates_for(type(self).required_candidate_type())
class _CompactExactTinyMethodRoleDetectorBase(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept, _CompactMethodFamilyDetectorBase[ExactMethodRoleComponent]):
    def evaluate_recipe_for_finding(self, finding, context=None): return self.rejected_evaluation('Exact-method role factoring requires an explicit semantic authority name; author factor_exact_method_role against any evidence method', (NeededInput.OWNER_PICK,))
class _CompactExactLeafMethodAncestorPromotionDetectorBase(FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept, _CompactMethodFamilyDetectorBase[ExactLeafMethodAncestorPromotionComponent]):
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (loc := finding.authority_evidence) is None: return self.rejected_evaluation('closed-family method promotion lacks authority evidence', (NeededInput.PROOF,))
        target = context.required_class_target_for_authority_evidence(loc)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-promote-exact-leaf-methods', reason='Move the complete exact method set to its proved existing nominal authority.').with_authority_claim(ast_target_authority_claim_from_target(target)).with_operation(PromoteExactLeafMethodsToAncestorOperation(target=SourceRewriteTarget(target_id=target.target_id), rationale='')))
class _CompactSemanticOverlapMethodDetectorBase(SemanticOverlapMethodFindingRecipeSynthesizer, _CompactMethodFamilyDetectorBase[SemanticOverlapMethodCandidate]): pass
declare_candidate_rule_detector(ExactMethodRoleComponent, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Exact tiny methods expose one repeated nominal role', 'Several classes without one nominal ancestor own the same complete tiny method declaration. The exact method role is one maintenance object, but the current snapshot does not prove whether an existing authority or a new inheritance boundary should own it.', 'one proved nominal authority derives the exact method role for every participant', 'unrelated classes repeat the same promotion-safe method declaration with a closed receiver contract; ownership placement remains a practitioner decision', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.METHOD_ROLE, ObservationTag.REPEATED_METHOD_ROLES, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'{c.method_names} are repeated exactly across {c.participant_class_names} without one nominal ancestor and contain {c.statement_count} shared statement(s); no ownership placement is selected from this snapshot.', evidence=lambda c: c.evidence_locations, compression_certificate=lambda c: c.compression_certificate, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.participant_class_names), statement_count=c.statement_count, class_count=len(c.participant_class_names), method_symbols=c.method_symbols), detector_name='ExactTinyMethodRoleDetector', detector_base=_CompactExactTinyMethodRoleDetectorBase)
ExactLeafMethodAncestorPromotionDetector = declare_candidate_rule_detector(ExactLeafMethodAncestorPromotionComponent, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Closed leaf family repeats methods owned by its direct authority', 'Every direct leaf of one resolved nominal authority owns the same complete promotion-safe method set. The complete direct-child relation, exact source identity, receiver contract, and absence of competing ancestor definitions prove the existing authority as the unique promotion target.', 'the existing direct authority owns each exact shared method once', 'all direct children are leaves, the authority is unique, and the complete exact method batch is closed over authority-declared receiver members', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.METHOD_ROLE, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'{c.participant_class_names} repeat exact methods {c.method_names} across every direct leaf of `{c.authority_name}`; the closed inheritance relation proves that existing class as the unique owner.', evidence=lambda c: c.evidence_locations, authority_evidence=lambda c: c.evidence_locations[0], compression_certificate=lambda c: c.compression_certificate, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.participant_class_symbols), statement_count=c.statement_count, class_count=len(c.participant_class_symbols), method_symbols=c.method_symbols), detector_name='ExactLeafMethodAncestorPromotionDetector', detector_base=_CompactExactLeafMethodAncestorPromotionDetectorBase)
declare_candidate_rule_detector(SemanticOverlapMethodCandidate, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Sibling implementations expose one repeated algorithm', 'Sibling classes that share a base implement the same statement skeleton at several maintenance sites. The common statements and varying expression coordinates prove semantic overlap, but do not by themselves prove where that algorithm belongs in the reachable inheritance design.', 'one proved nominal authority derives the shared algorithm without duplicating its residue semantics', 'same method across sibling classes has an anti-unifiable statement skeleton with small residue', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.method_name}` in siblings {c.class_names} over `{c.base_name}` shares {c.shared_statement_count} statements with {c.varying_coordinate_count} residue coordinate(s): classvars {c.classvar_names}, properties {c.property_hook_names}, hooks {c.behavior_hook_names}. The observed leaf residue basis is {c.leaf_residue_names} across {c.residue_declaration_count} residue declaration(s), with a shared/residue ratio of {c.shared_to_residue_ratio:.2f}. Its enclosing class-set evidence contains {c.lattice_node_count} lattice node(s), {c.lattice_edge_count} lattice edge(s), family methods {c.family_method_names}, strict-subset families {c.strict_subset_family_specs}, and partial-overlap families {c.partial_overlap_family_specs}; no hierarchy placement is selected from this snapshot.', evidence=lambda c: c.evidence_locations, compression_certificate=lambda c: c.compression_certificate, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.class_names), statement_count=c.shared_statement_count, class_count=len(c.class_names), method_symbols=tuple((f'{cn}.{c.method_name}' for cn in c.class_names))), detector_name='SemanticOverlapMethodDetector', detector_base=_CompactSemanticOverlapMethodDetectorBase)
declare_candidate_rule_detector(SemanticOverlapMethodFamilyCandidate, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Class-family methods expose one repeated algorithm family', 'A class family has several methods with compatible anti-unifiable bodies over the same base and subclass set. Their combined evidence establishes a shared maintenance object while leaving its correct inheritance placement unresolved.', 'one proved nominal authority derives the complete shared method family and its irreducible residue', 'multiple semantic-overlap method observations share the same base and subclass family', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.base_name}` subclasses {c.class_names} repeat family methods {c.method_names} with {c.shared_statement_count} shared statements and {c.residue_declaration_count} residue declaration(s). The observed leaf residue basis is {c.leaf_residue_names}, with a shared/residue ratio of {c.shared_to_residue_ratio:.2f}. The surrounding class sets contain {c.lattice_node_count} lattice node(s), {c.lattice_edge_count} lattice edge(s), strict-subset families {c.strict_subset_family_specs}, and partial-overlap families {c.partial_overlap_family_specs}; no hierarchy placement is selected from this snapshot.', evidence=lambda c: c.evidence_locations, compression_certificate=lambda c: c.compression_certificate, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.method_symbols), statement_count=c.shared_statement_count, class_count=len(c.class_names), method_symbols=c.method_symbols), detector_name='SemanticOverlapMethodFamilyDetector', detector_base=_CompactMethodFamilyDetectorBase)
declare_candidate_rule_detector(OverlappingInheritanceFamiliesCandidate, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Overlapping inheritance families require one authority proof', 'A base class has several intersecting subclass method families. Each family is only a local view; the complete class-set lattice is the evidence boundary that any safe authority assignment must cover.', 'one proved authority assignment covers the complete inheritance lattice without duplicating algorithms or residue semantics', 'multiple semantic-overlap method families under one root have intersecting but non-identical subclass sets', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.base_name}` has an inheritance lattice over classes {c.class_names}: families {c.family_specs}, methods {c.method_names}, {c.lattice_node_count} lattice node(s), {c.lattice_edge_count} edge(s), strict-subset families {c.strict_subset_family_specs}, partial-overlap families {c.partial_overlap_family_specs}, {c.shared_statement_count} shared statements, {c.residue_declaration_count} residue declarations, and observed residue basis {c.leaf_residue_names}. No hierarchy placement is selected from this snapshot.', evidence=lambda c: c.evidence_locations, compression_certificate=lambda c: c.compression_certificate, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.method_symbols), statement_count=c.shared_statement_count, class_count=len(c.class_names), method_symbols=c.method_symbols), detector_name='OverlappingInheritanceFamiliesDetector', detector_base=_CompactMethodFamilyDetectorBase)
class ReflectiveSelfAttributeEscapeDetector(ModuleCollectorCandidateDetector[ReflectiveSelfAttributeCandidate]):
    candidate_collector = _reflective_self_attribute_candidates
    finding_spec = high_confidence_spec(PatternId.CONFIG_CONTRACTS, 'Reflective self-attribute access hides a nominal contract', 'A class uses reflective self-attribute access with a hardcoded string instead of declaring the field or property on the nominal carrier. That keeps the contract partial, stringly, and fail-soft.', 'declared fail-loud nominal attribute contract on the carrier family', 'class template probes its own required state through reflective string access', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.NORMALIZED_AST))
    def _finding_for_candidate(self, rc): return self.build_finding(f"`{rc.class_name}.{rc.method_name}` uses `{rc.reflective_builtin}(self, '{rc.attribute_name}')` instead of declaring `{rc.attribute_name}` on the nominal carrier.", (SourceLocation(rc.file_path, rc.line, f'{rc.class_name}.{rc.method_name}'),), compression_certificate=CompressionCertificate.from_object_family(manual_object_count=4, replacement_shape=_REFLECTIVE_ATTRIBUTE_CONTRACT_REPLACEMENT_SHAPE, semantic_axes=(rc.attribute_name, rc.reflective_builtin)))
declare_candidate_rule_detector(RepeatedBaseBundleCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Repeated MRO base bundle should become a named ABC mixin', 'Several classes repeat the same contiguous base bundle. That bundle is already a semantic composition unit, so it should have a nominal name and be reused as one ABC/mixin rather than respelled across implementation classes.', 'named ABC/mixin for one repeated semantic MRO bundle', 'class family repeats the same composable base sequence in each class declaration', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda c: f'Classes {c.class_names} repeat MRO bundle {c.base_names} across {c.class_count} declarations.', evidence=lambda c: c.evidence, metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=c.class_count, mapping_name='mro-base-bundle', field_names=c.base_names), detector_name='RepeatedBaseBundleDetector', candidate_collector=_repeated_base_bundle_candidates)
declare_candidate_rule_detector(RegisteredUnionSurfaceCandidate, high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Manual sibling-registry unions should derive from one authoritative query', 'A module manually unions sibling class-level registry queries even though one authoritative query or shared root can derive the full family set.', 'one derived registry-union query on an authoritative metaclass-registry root or traversal helper', 'manual union of sibling registry queries repeats information already present in class-time registration', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.ENUMERATION)), summary=lambda u: f'`{u.owner_name}` manually unions `{u.accessor_name}` across roots {u.root_names}.', evidence=lambda u: (SourceLocation(u.file_path, u.line, u.owner_name),), metrics=lambda u: RegistrationMetrics.from_class_names(registration_site_count=len(u.root_names), registry_name=u.accessor_name, class_names=u.root_names), candidate_collector=_registered_union_surface_candidates)
declare_candidate_rule_detector(ConcreteTypeUnionContractCandidate, high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'Concrete class-object union should be a shared nominal contract', 'A function accepts a union of concrete class objects, then treats the parameter as one constructor or class-level capability. That concrete roster is a local re-encoding of a nominal contract.', 'one shared ABC used as type[SharedContract] or a TypeVar bound to it', 'function parameter annotation unions concrete class objects while the body calls common class-level behavior on that parameter', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE)), summary=lambda c: f'`{c.function_name}.{c.parameter_name}` is annotated as a concrete class-object union {c.member_type_names}, but the function only uses class-level operations {c.observed_attribute_names}. Type it as `type[{c.suggested_contract_name}]` instead.', evidence=lambda c: (SourceLocation(c.file_path, c.line, f'{c.function_name}.{c.parameter_name}'),), candidate_collector=_concrete_type_union_contract_candidates)
@dataclass(frozen=True)
class CatalogInstallingMixinFamilyCandidate(ClassLineNumbersGroup):
    catalog_attribute_names: tuple[str, ...]
def _catalog_installing_mixin_family_candidates(module: ParsedModule) -> tuple[CatalogInstallingMixinFamilyCandidate, ...]:
    items: list[tuple[str, str, int]] = []
    for cls in module.syntax_index.breadth_first_nodes:
        if not isinstance(cls, ast.ClassDef): continue
        for stmt in cls.body:
            if not isinstance(stmt, ast.FunctionDef) or stmt.name != '__init_subclass__': continue
            match statements_without_docstring(stmt.body):
                case [ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr='__init_subclass__'), args=[], keywords=[])), ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Attribute(value=ast.Name(id='cls'), attr=cat_attr), attr='install'), args=[ast.Name(id='cls')], keywords=[]))]:
                    items.append((cls.name, cat_attr, stmt.lineno))
    if len(items) < 2: return ()
    ordered = sorted_tuple(items, key=lambda x: (x[2], x[0]))
    return (CatalogInstallingMixinFamilyCandidate(file_path=module.file_path, class_names=tuple((x[0] for x in ordered)), catalog_attribute_names=tuple((x[1] for x in ordered)), line_numbers=tuple((x[2] for x in ordered))),)
declare_candidate_rule_detector(AccumulatorFoldFamilyCandidate, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Accumulator folds should derive from one fold algebra', 'Several methods instantiate the same accumulator, stream one source iterable through different accumulator step hooks, and return the same projection. The loop skeleton is an algebraic fold and should be one reusable composition primitive.', 'single accumulator-fold substrate with declarative step hooks', 'same owner class repeats accumulator initialization, loop, and result projection with only the step hook varying', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda c: f'`{c.class_name}` repeats `{c.accumulator_type_name}` folds across methods {c.method_names}; step hooks are {c.step_method_names} and result hook is `{c.result_method_name}`.', evidence=lambda c: c.evidence, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.method_names), statement_count=3, class_count=1, method_symbols=tuple((f'{c.class_name}.{n}' for n in c.method_names))), candidate_collector=_accumulator_fold_family_candidates)
declare_candidate_rule_detector(CatalogInstallingMixinFamilyCandidate, high_confidence_certified_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Catalog-installing mixins should share one subclass hook', 'Several mixins repeat the same `__init_subclass__` template: delegate to `super()` and install one classvar-held catalog. Only the catalog attribute is orthogonal; the subclass hook is one shared algorithm.', 'one reusable catalog-installing subclass hook with declarative catalog attribute residue', 'sibling mixins repeat an identical class-creation hook over different catalog classvars', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING, CapabilityTag.AUTHORITATIVE_MAPPING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'Mixins {c.class_names} repeat catalog installation over attributes {c.catalog_attribute_names}.', evidence=lambda c: c.evidence, metrics=lambda c: RepeatedMethodMetrics.from_duplicate_family(duplicate_site_count=len(c.class_names), statement_count=2, class_count=len(c.class_names), method_symbols=tuple((f'{cn}.__init_subclass__' for cn in c.class_names))), candidate_collector=_catalog_installing_mixin_family_candidates)
declare_candidate_rule_detector(RegexGroupExtractorFamilyCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Regex group extractor methods should derive from descriptors', 'Several methods repeat `match = pattern.<mode>(text); return match.group(n) if match else None`. The pattern field and matcher mode are data; the extractor algorithm should be one descriptor or helper substrate.', 'one regex group extraction descriptor with declared pattern and matcher coordinates', 'same class repeats regex group extractor methods over different pattern fields', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda c: f'`{c.class_name}` repeats regex group-{c.group_index} extractors {c.method_names} over patterns {c.pattern_attribute_names}.', evidence=lambda c: c.evidence, metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.method_names), mapping_name=c.class_name, field_names=c.pattern_attribute_names), candidate_collector=_regex_group_extractor_family_candidates)
declare_candidate_rule_detector(DynamicSelfFieldSelectionCandidate, high_confidence_spec(PatternId.CONFIG_CONTRACTS, 'Dynamic self-field selection hides a nominal contract', 'A class selects one of its own fields through reflective indirection instead of declaring one fail-loud hook or one canonical field.', 'declared nominal count/value hook instead of selector-driven reflective lookup', 'class template selects its own state through dynamic reflective field names', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)), summary=lambda c: f'`{c.class_name}.{c.method_name}` uses `{c.reflective_builtin}(self, {c.selector_expression})` instead of one declared nominal value.', candidate_collector=_dynamic_self_field_selection_candidates)
declare_candidate_rule_detector(StringBackedReflectiveNominalLookupCandidate, high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'String-backed reflective lookup is simulating nominal identity', 'The docs say a class family should not smuggle behavior through string selectors and reflection. When subclasses only supply constant names that are resolved through globals, getattr, or __dict__, the boundary should become one declared nominal hook or typed handle.', 'declared nominal hook or typed family handle instead of string selector plus reflection', 'class family encodes behavior with constant selector strings and resolves it reflectively', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.STRING_DISPATCH, ObservationTag.SEMANTIC_STRING_LITERAL, ObservationTag.CLASS_FAMILY)), summary=lambda c: f'`{c.class_name}.{c.method_name}` resolves `{c.selector_attr_name}` through `{c.lookup_kind}` over {len(c.concrete_class_names)} concrete classes.', metrics=lambda c: SentinelSimulationMetrics(class_count=len(c.concrete_class_names), branch_site_count=1), detector_base=ConfiguredModuleCollectorCandidateDetector, candidate_collector=_string_backed_reflective_nominal_lookup_candidates)
