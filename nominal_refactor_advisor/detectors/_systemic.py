from __future__ import annotations
import ast
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar, Generic, TypeVar
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, StatementValues, single_name_targets
from nominal_refactor_advisor.ast_tools import CollectedFamily, CompactModuleIdentity, ParsedModule, ParsedModuleSet, PythonSourcePathPolicy, ScanCache, SourceModule, collect_family_items, statements_without_docstring
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassMappingKeyAuthority, CompactIndexedClass, CompactModuleClassProjection, CompactModuleClassProjectionFamily, build_compact_class_family_index
from nominal_refactor_advisor.class_syntax_facets import CompactClosedAxisBranchFunction, CompactNamedProjectionSurface, CompactSortedKeyCall
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_target_selectors import SourceIndexTargetSelector
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descent import Cases, Descent
from nominal_refactor_advisor.detectors._base import CandidateCollectorBoilerplateCandidate, ClassLineWitnessCandidate, ClassMethodLineWitnessCandidate, CollectionProjectionPropertyFamilyCandidate, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactModuleProjectionDetectorMixin, CompactProjectionCandidateDetector, CompactProjectionGroups, ConcreteTypeCaseFunctionCandidate, ConfiguredModuleCollectorCandidateDetector, CrossModuleAxisShadowFamilyCandidate, DataclassNamespaceCliMirrorCandidate, DeclarativeDetectorClassCandidate, DerivedWrapperSpecShadowCandidate, DetectorConfig, DirectBuildFindingRendererCandidate, EnumMetadataTableCandidate, FindingSpecConstructionCandidate, FindingSpecSemanticField, ImplicitSelfContractMixinCandidate, InjectiveTypeRegistryCandidate, IssueDetector, KeyedRecordInfrastructureCandidate, KeyedRegistryAxisFact, ManualFiberTagCandidate, ManualStructuralRecordMechanicsGroupCandidate, ModuleCollectorCandidateDetector, NonInjectiveTypeRegistryCandidate, ParallelKeyedAxisFamilyCandidate, ParallelKeyedTableAndFamilyCandidate, RegistryProjectionPolicyAuthorityCandidate, RegistryProjectionSurfaceCandidate, RegistryProjectionSurfaceEvidence, RegistryProjectionSurfaceKind, RepeatedConcreteTypeCaseAnalysisCandidate, RepeatedKeyedFamilyCandidate, RepeatedResultAssemblyPipelineCandidate, RequireAnyTargetProjectionMixin, ResidualClosedAxisBranchingCandidate, ResidualClosedAxisIndirectionCandidate, SchemaAccessorFamilyCandidate, SemanticMirrorIssueDetector, SourceModuleCollectorCandidateDetector, StaticTypedObservationDetectorCandidate, StructuralConfusabilityCandidate, TupleIndexSemanticOpacityCandidate, TypedCandidateCastBoilerplateCandidate, WitnessCarrierFamilyCandidate, _attribute_family_subject_expression, _attribute_names_for_roots, _axis_dispatch_metrics, _compact_keyed_family_axis_specs_from_index, _compact_keyed_table_axis_specs, _compact_manual_selector_axis_specs, _cross_module_axis_shadow_family_candidates_from_specs, _derived_wrapper_spec_shadow_candidates, _keyed_record_infrastructure_candidates, _KeyedFamilyAxisSpec, _manual_fiber_tag_candidates, _manual_structural_record_mechanics_group_candidates, _module_union_type_aliases, _parallel_keyed_axis_family_candidates_from_specs, _parallel_keyed_table_and_family_candidates_from_specs, _registry_maturity_missing_signals, _registry_projection_policy_authority_candidates, _registry_projection_surface_candidate, _residual_closed_axis_branching_candidates_from_compact_specs, _residual_closed_axis_indirection_candidates, _self_attr_name, _self_cast_alias_names, _structural_confusability_candidates, _top_level_attribute_aliases, _witness_carrier_family_candidates, declare_candidate_rule_detector, finding_spec_factory_for_constructor_name, finding_spec_factory_for_defaults, high_confidence_certified_spec, high_confidence_spec
from nominal_refactor_advisor.detectors._helpers import _cli_argument_spec_fields, _dataclass_config_field_names, _enum_metadata_table_candidates, _finding_spec_build_boilerplate_candidates, _from_namespace_keyword_names, _repeated_result_assembly_pipeline_candidates, _schema_accessor_family_candidates, _static_typed_observation_detector_candidates, _typed_candidate_cast_boilerplate_candidates, collect_source, tuple_index_semantic_opacity_candidate_collector_collect
from nominal_refactor_advisor.detectors._substrate_support import _camel_case, _class_methods, _is_abstract_class, _is_abstract_method
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import DispatchCountMetrics, HierarchyCandidateMetrics, MappingMetrics, OrchestrationMetrics, RefactorFinding, RegistrationMetrics
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import AutoRegisterConcept, AutoRegisterMroOrderingConcept, ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.autoregister import AutoRegisterMroOrderingDerivation, DeriveAutoRegisterMroOrderingOperation
from nominal_refactor_advisor.refactors.candidate_collector import DeclareCandidateFindingRendererOperation, DeclareDetectorClassOperation, DeriveCandidateCollectorOperation, SourceReprovedLineWitnessFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_member_authority import ClassMemberPromotionTargets
from nominal_refactor_advisor.refactors.collection_projection_property import CollectionProjectionPropertyFamilyFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.enum_switch_push import evaluate_enum_switch_finding
from nominal_refactor_advisor.refactors.finding_recipes import DescentFindingRecipeSynthesizer, FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, SingleSourcePathFindingMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.target_deletion import DeleteInheritedAutoRegisterConfigurationOperation
from nominal_refactor_advisor.registry_identity import INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.semantic_match import name_id
from nominal_refactor_advisor.semantic_shape_algebra import InjectiveTypeRegistryProof
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from nominal_refactor_advisor.source_location import SourceLineReference, SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

def _finding_spec_construction_candidate(module: ParsedModule, node: ast.Call) -> FindingSpecConstructionCandidate | None:
    cname = ExpressionReference.decoded(node.func).terminal_name
    if cname is None or (factory := finding_spec_factory_for_constructor_name(cname)) is None: return None
    resolved = factory.semantic_defaults
    sem_kws: list[tuple[FindingSpecSemanticField, str | None, object]] = []
    for kw in CallKeywords.of(node.keywords).named:
        if (f := FindingSpecSemanticField.from_keyword_name(kw.name)) is None: continue
        vname = ExpressionReference.decoded(kw.value).terminal_name
        sval = None if vname is None else f.semantic_value_from_import_name(vname)
        sem_kws.append((f, vname, sval))
        if sval is not None: resolved = replace(resolved, **{f.value: sval})
    if (rec := finding_spec_factory_for_defaults(resolved)) is None: return None
    redundant = [(f.value, vn) for f, vn, sv in sem_kws if sv is not None and vn is not None and (sv == rec.semantic_defaults.value_for_field(f))]
    return FindingSpecConstructionCandidate(file_path=module.file_path, line=node.lineno, constructor_name=cname, recommended_builder_name=rec.builder_name, redundant_keyword_names=tuple((k for k, _ in redundant)), redundant_keyword_values=tuple((v for _, v in redundant)))

def finding_spec_construction_candidate_collector_collect(module: ParsedModule) -> tuple[FindingSpecConstructionCandidate, ...]: return tuple((cand for node in module.module.body if isinstance(node, ast.ClassDef) for _, assigned in StatementValues.keyed(((t, s) for s in node.body if isinstance(s, (ast.Assign, ast.AnnAssign)) for t in single_name_targets(s) if t.id == 'finding_spec')).supplied if isinstance(assigned.value, ast.Call) and (cand := _finding_spec_construction_candidate(module, assigned.value)) is not None))
CompactConcreteTypeCaseFunctionFact = declare_record('CompactConcreteTypeCaseFunctionFact', [('line', 'int'), ('function_name', 'str'), ('subject_expression', 'str'), ('subject_role', 'str'), ('type_names_by_check', 'tuple[tuple[str, ...], ...]'), ('union_aliases', 'tuple[tuple[str, tuple[str, ...]], ...]')], _bases=(CompactModuleIdentity,))
CompactImplicitSelfMixinFact = declare_record('CompactImplicitSelfMixinFact', [('qualname', 'str'), ('method_names', 'tuple[str, ...]'), ('method_lines', 'tuple[int, ...]'), ('cast_type_names', 'tuple[str, ...]'), ('accessed_attribute_names', 'tuple[str, ...]')], _bases=(SourceLineReference,))
CompactRemainingSystemicModuleProjection = declare_record('CompactRemainingSystemicModuleProjection', [('concrete_type_functions', 'tuple[CompactConcreteTypeCaseFunctionFact, ...]'), ('implicit_self_mixins', 'tuple[CompactImplicitSelfMixinFact, ...]')], _bases=(CompactModuleIdentity,))

def _compact_concrete_type_case_function_facts(module: ParsedModule) -> tuple[CompactConcreteTypeCaseFunctionFact, ...]:
    if 'isinstance' not in module.source: return ()
    union_aliases = tuple(sorted(_module_union_type_aliases(module).items()))
    facts: list[CompactConcreteTypeCaseFunctionFact] = []
    for qualname, fn in module.syntax_index.named_functions:
        aliases = _top_level_attribute_aliases(fn)
        grouped: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for sub in module.syntax_index.function_walks[fn]:
            if (iargs := BuiltinCallName.isinstance_arguments(sub)) is None: continue
            if (sexpr := _attribute_family_subject_expression(iargs[0], alias_sources=aliases)) is None: continue
            tnames = sorted_tuple({tn for i in (iargs[1].elts if isinstance(iargs[1], ast.Tuple) else (iargs[1],)) if (tn := ExpressionReference.decoded(i).terminal_name) not in {None, 'None', 'NoneType'}})
            if tnames: grouped[sexpr].append(tnames)
        facts.extend((CompactConcreteTypeCaseFunctionFact(file_path=module.file_path, module_name=module.module_name, line=fn.lineno, function_name=qualname, subject_expression=se, subject_role=se.rsplit('.', 1)[-1], type_names_by_check=tuple(ch), union_aliases=union_aliases) for se, ch in sorted(grouped.items())))
    return sorted_tuple(facts, key=lambda i: (i.file_path, i.subject_role, i.line))

def _iter_qualified_classes(statements: Sequence[ast.stmt], parent: str | None=None) -> Iterator[tuple[str, ast.ClassDef]]:
    for s in statements:
        if isinstance(s, ast.ClassDef):
            q = s.name if parent is None else f'{parent}.{s.name}'
            yield (q, s)
            yield from _iter_qualified_classes(s.body, q)

def _compact_implicit_self_mixin_facts(module: ParsedModule) -> tuple[CompactImplicitSelfMixinFact, ...]:
    if 'class ' not in module.source: return ()
    facts: list[CompactImplicitSelfMixinFact] = []
    for qname, cnode in _iter_qualified_classes(module.module.body):
        if not cnode.name.endswith('Mixin') or _is_abstract_class(cnode): continue
        mnames: list[str] = []
        mlines: list[int] = []
        ctypes: set[str] = set()
        attrs: set[str] = set()
        for m in _class_methods(cnode):
            if _is_abstract_method(m): continue
            aliases, mcasts = _self_cast_alias_names(m)
            if not aliases: continue
            mnames.append(m.name)
            mlines.append(m.lineno)
            ctypes.update(mcasts)
            attrs.update(_attribute_names_for_roots(m, root_names=set(aliases)))
        if mnames: facts.append(CompactImplicitSelfMixinFact(file_path=module.file_path, qualname=qname, line=cnode.lineno, method_names=tuple(mnames), method_lines=tuple(mlines), cast_type_names=sorted_tuple(ctypes), accessed_attribute_names=sorted_tuple(attrs)))
    return tuple(facts)
CompactRemainingSystemicModuleProjectionFamily = declare_member('CompactRemainingSystemicModuleProjectionFamily', (CollectedFamily[CompactRemainingSystemicModuleProjection],), item_type=CompactRemainingSystemicModuleProjection, cache_payload_max_bytes=1000000, collect=classmethod(lambda cls, m: [CompactRemainingSystemicModuleProjection(file_path=m.file_path, module_name=m.module_name, concrete_type_functions=_compact_concrete_type_case_function_facts(m), implicit_self_mixins=_compact_implicit_self_mixin_facts(m))]))

def _compact_class_for_detector_name(ci: CompactClassFamilyIndex, *, module_name: str, class_name: str) -> CompactIndexedClass | None:
    if (local := ci.class_for(f'{module_name}.{class_name}')) is not None: return local
    syms = ci.symbols_by_simple_name.get(class_name, ())
    return ci.class_for(syms[0]) if len(syms) == 1 else None

def _compact_display_name(ic: CompactIndexedClass, ci: CompactClassFamilyIndex) -> str:
    return ic.simple_name if len(ci.symbols_by_simple_name.get(ic.simple_name, ())) <= 1 else ic.symbol

def _compact_repeated_concrete_type_case_candidates(projections: Sequence[CompactRemainingSystemicModuleProjection], class_projections: Sequence[CompactModuleClassProjection], config: DetectorConfig, *, class_index: CompactClassFamilyIndex | None=None) -> tuple[RepeatedConcreteTypeCaseAnalysisCandidate, ...]:
    if class_index is None: class_index = build_compact_class_family_index(class_projections)
    min_fns, min_cls = (config.min_type_case_functions, config.min_reflective_selector_values)
    out: list[RepeatedConcreteTypeCaseAnalysisCandidate] = []
    for proj in projections:
        grouped: dict[str, list[ConcreteTypeCaseFunctionCandidate]] = defaultdict(list)
        for fact in proj.concrete_type_functions:
            rchecks: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
            for tnames in fact.type_names_by_check:
                conc: list[str] = []
                abst: list[str] = []
                for tn in tnames:
                    if (ic := _compact_class_for_detector_name(class_index, module_name=fact.module_name, class_name=tn)) is None: continue
                    (abst if ic.is_abstract else conc).append(_compact_display_name(ic, class_index))
                if conc: rchecks.append((sorted_tuple(set(conc)), sorted_tuple(set(abst))))
            if len((cnames := sorted_tuple({n for c, _ in rchecks for n in c}))) < 2: continue
            ualiases = sorted_tuple((a for a, ms in fact.union_aliases if set(cnames) <= set(ms)))
            grouped[fact.subject_role].append(ConcreteTypeCaseFunctionCandidate(file_path=fact.file_path, line=fact.line, function_name=fact.function_name, subject_expression=fact.subject_expression, subject_role=fact.subject_role, concrete_class_names=cnames, abstract_class_names=sorted_tuple({n for _, a in rchecks for n in a}), union_alias_names=ualiases, case_site_count=len(rchecks)))
        for _, fns in sorted(grouped.items()):
            if len(fns) < min_fns: continue
            cnames = sorted_tuple({n for f in fns for n in f.concrete_class_names})
            if len(cnames) < min_cls: continue
            icls = tuple((ic for cn in cnames if (ic := _compact_class_for_detector_name(class_index, module_name=proj.module_name, class_name=cn)) is not None))
            ab_names: tuple[str, ...] = ()
            if len(icls) >= 2:
                common = set.intersection(*(set(class_index.ancestor_symbols(ic.symbol)) for ic in icls))
                ab_names = sorted_tuple((_compact_display_name(ic, class_index) for s in sorted(common) if (ic := class_index.class_for(s)) is not None and ic.is_abstract))
            if not ab_names and (not any((f.union_alias_names for f in fns))) and (max(len(CLASS_NAME_ALGEBRA.longest_common_suffix(cnames)), len(CLASS_NAME_ALGEBRA.longest_common_prefix(cnames))) < 6): continue
            out.append(RepeatedConcreteTypeCaseAnalysisCandidate(file_path=proj.file_path, functions=sorted_tuple(fns, key=lambda i: (i.line, i.function_name)), abstract_base_names=ab_names))
    return tuple(out)

def _compact_implicit_self_contract_mixin_candidates(projections: Sequence[CompactRemainingSystemicModuleProjection], class_projections: Sequence[CompactModuleClassProjection], config: DetectorConfig, *, class_index: CompactClassFamilyIndex | None=None) -> tuple[ImplicitSelfContractMixinCandidate, ...]:
    if class_index is None: class_index = build_compact_class_family_index(class_projections)
    facts_by_sym = {sym: f for p in projections for f in p.implicit_self_mixins if (sym := class_index.symbol_for(file_path=f.file_path, qualname=f.qualname)) is not None}
    out: list[ImplicitSelfContractMixinCandidate] = []
    for sym, fact in sorted(facts_by_sym.items()):
        if (ic := class_index.class_for(sym)) is None: continue
        consumers = tuple((d for ds in class_index.descendant_symbols(sym) if (d := class_index.class_for(ds)) is not None and (not d.is_abstract)))
        if len(consumers) >= config.min_family_consumers: out.append(ImplicitSelfContractMixinCandidate(file_path=fact.file_path, line=fact.line, mixin_name=_compact_display_name(ic, class_index), method_names=fact.method_names, method_lines=fact.method_lines, cast_type_names=fact.cast_type_names, consumer_class_names=sorted_tuple((_compact_display_name(c, class_index) for c in consumers)), consumer_lines=tuple((c.line for c in consumers)), accessed_attribute_names=fact.accessed_attribute_names))
    return tuple(out)
_DataclassNamespaceProjection = declare_record('_DataclassNamespaceProjection', [('file_path', 'str'), ('line', 'int'), ('field_names', 'tuple[str, ...]'), ('class_name', 'str'), ('namespace_field_names', 'tuple[str, ...]'), ('from_namespace_line', 'int')])
_CliArgumentSpecProjection = declare_record('_CliArgumentSpecProjection', [('file_path', 'str'), ('line', 'int'), ('field_names', 'tuple[str, ...]'), ('name', 'str')])
_DataclassNamespaceCliModuleProjection = declare_record('_DataclassNamespaceCliModuleProjection', [('dataclasses', 'tuple[_DataclassNamespaceProjection, ...]'), ('cli_specs', 'tuple[_CliArgumentSpecProjection, ...]')])

def _native_dataclass_namespace_cli_projections(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> list[_DataclassNamespaceCliModuleProjection] | None:
    if not syntax_index.is_complete: return None
    fp = source_module.file_path
    try:
        dcs: list[_DataclassNamespaceProjection] = []
        for cn in syntax_index.top_level_classes():
            if b'dataclass' not in syntax_index.decorated_source_for(cn) or b'from_namespace' not in syntax_index.source_for(cn): continue
            pc = syntax_index.class_for(cn)
            if (fnames := _dataclass_config_field_names(pc)) and (ns := _from_namespace_keyword_names(pc)) is not None: dcs.append(_DataclassNamespaceProjection(file_path=fp, line=pc.lineno, class_name=pc.name, field_names=fnames, namespace_field_names=ns[1], from_namespace_line=ns[0]))
        stmts = [syntax_index.statement_for(n) for n in syntax_index.top_level_assignment_statements() if b'ArgumentSpec' in syntax_index.source_for(n)]
        specs = tuple((_CliArgumentSpecProjection(file_path=fp, name=n, line=ln, field_names=fn) for n, ln, fn in _cli_argument_spec_fields(source_module.parsed_module(ast.Module(body=stmts, type_ignores=[])))))
        return [] if not dcs and (not specs) else [_DataclassNamespaceCliModuleProjection(dataclasses=tuple(dcs), cli_specs=specs)]
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
        return None

class _DataclassNamespaceCliModuleProjectionFamily(CollectedFamily[_DataclassNamespaceCliModuleProjection]):
    item_type = _DataclassNamespaceCliModuleProjection
    report_presence_predicate = staticmethod(lambda items, cfg: any((i.dataclasses or i.cli_specs for i in items if isinstance(i, _DataclassNamespaceCliModuleProjection))))
    source_collector = staticmethod(_native_dataclass_namespace_cli_projections)

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[_DataclassNamespaceCliModuleProjection]:
        fp = parsed_module.file_path
        dcs = [_DataclassNamespaceProjection(file_path=fp, line=n.lineno, class_name=n.name, field_names=fn, namespace_field_names=ns[1], from_namespace_line=ns[0]) for n in parsed_module.module.body if isinstance(n, ast.ClassDef) and (fn := _dataclass_config_field_names(n)) and ((ns := _from_namespace_keyword_names(n)) is not None)]
        specs = tuple((_CliArgumentSpecProjection(file_path=fp, name=n, line=ln, field_names=fn) for n, ln, fn in _cli_argument_spec_fields(parsed_module)))
        return [] if not dcs and (not specs) else [_DataclassNamespaceCliModuleProjection(dataclasses=tuple(dcs), cli_specs=specs)]

def _dataclass_namespace_cli_mirror_candidates_from_projections(projections: Sequence[_DataclassNamespaceCliModuleProjection]) -> tuple[DataclassNamespaceCliMirrorCandidate, ...]:
    specs = tuple((s for p in projections for s in p.cli_specs))
    out: list[DataclassNamespaceCliMirrorCandidate] = []
    for p in projections:
        for dc in p.dataclasses:
            mirrored = tuple((n for n in dc.namespace_field_names if n in dc.field_names))
            if len(mirrored) < 4: continue
            for sp in specs:
                cli_fields = tuple((n for n in sp.field_names if n in dc.field_names))
                if len(tuple((n for n in mirrored if n in cli_fields))) >= 4: out.append(DataclassNamespaceCliMirrorCandidate(file_path=dc.file_path, line=dc.line, class_name=dc.class_name, argument_spec_name=sp.name, field_names=mirrored, cli_field_names=cli_fields, from_namespace_line=dc.from_namespace_line, argument_spec_file_path=sp.file_path, argument_spec_line=sp.line))
    return tuple(out)
_SINGLE_TEMPLATE_CALL_METRICS = OrchestrationMetrics(function_line_count=0, branch_site_count=0, call_site_count=1, parameter_count=1, callee_family_count=1)
ProjectionPropertyFamilyCandidate = declare_record('ProjectionPropertyFamilyCandidate', [('property_names', 'tuple[str, ...]'), ('line_numbers', 'tuple[int, ...]'), ('base_names', 'tuple[str, ...]')], _bases=(ClassLineWitnessCandidate,), namespace={'evidence_locations': property(lambda self: tuple((SourceLocation(self.file_path, ln, f'{self.class_name}.{pn}') for ln, pn in zip(self.line_numbers, self.property_names, strict=True))))})

def _path_projection_base(returned: ast.AST | None) -> str | None:
    node, saw = (returned, False)
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        ok = isinstance(node.right, ast.Constant) and isinstance(node.right.value, str) or (isinstance(node.right, ast.JoinedStr) and all((isinstance(v, ast.Constant) or (isinstance(v, ast.FormattedValue) and _self_attr_name(v.value) is not None) for v in node.right.values)))
        if not ok: return None
        saw = True
        node = node.left
    return _self_attr_name(node) if saw else None

def _projection_property_family_candidates(module: ParsedModule) -> tuple[ProjectionPropertyFamilyCandidate, ...]:
    out: list[ProjectionPropertyFamilyCandidate] = []
    for cnode in module.syntax_index.instances_of(ast.ClassDef):
        props = [(s, bn) for s in FunctionDefinition.within(cnode.body) if any((ExpressionReference.decoded(d).terminal_name == 'property' for d in s.decorator_list)) and len((body := statements_without_docstring(s.body))) == 1 and isinstance(body[0], ast.Return) and ((bn := _path_projection_base(body[0].value)) is not None)]
        if len(props) >= 3:
            ordered = sorted_tuple(props, key=lambda i: i[0].lineno)
            out.append(ProjectionPropertyFamilyCandidate(file_path=module.file_path, line=cnode.lineno, class_name=cnode.name, property_names=tuple((f.name for f, _ in ordered)), line_numbers=tuple((f.lineno for f, _ in ordered)), base_names=sorted_tuple({bn for _, bn in ordered})))
    return sorted_tuple(out, key=lambda i: (i.file_path, i.line, i.class_name))
declare_candidate_rule_detector(ProjectionPropertyFamilyCandidate, high_confidence_certified_spec(PatternId.DESCRIPTOR_DERIVED_VIEW, 'Path projection properties should be derived descriptors', 'Several properties project Path-valued views from owned base fields through the same `/` algebra. That is a descriptor-derived view family: the varying suffixes should be data while the projection algorithm lives in one reusable descriptor.', 'single descriptor authority for repeated Path projection properties', 'same class repeats Path projection properties over owned base fields', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.UNIT_RATE_COHERENCE), (ObservationTag.PROJECTION_HELPER, ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW)), summary=lambda c: f"`{c.class_name}` repeats Path projection properties {', '.join(c.property_names)} over bases {', '.join(c.base_names)}.", evidence=lambda c: c.evidence_locations, metrics=lambda c: MappingMetrics(mapping_site_count=len(c.property_names), field_count=len(c.base_names), mapping_name=f'{c.class_name} path projection', field_names=c.property_names, source_name=', '.join(c.base_names)), candidate_collector=_projection_property_family_candidates)

def _collection_projection_property_shape(returned: ast.AST | None) -> tuple[str, str] | None:
    if not isinstance(returned, ast.Call) or name_id(returned.func) not in {'tuple', 'list', 'set', 'frozenset'} or len(returned.args) != 1 or returned.keywords: return None
    if not isinstance((gen := returned.args[0]), ast.GeneratorExp) or len(gen.generators) != 1 or gen.generators[0].ifs: return None
    comp = gen.generators[0]
    if (col := _self_attr_name(comp.iter)) is None or not isinstance(gen.elt, ast.Attribute) or (tgt := name_id(comp.target)) is None or (name_id(gen.elt.value) != tgt): return None
    return (col, gen.elt.attr)

def _collection_projection_property_family_candidates(module: ParsedModule) -> tuple[CollectionProjectionPropertyFamilyCandidate, ...]:
    out: list[CollectionProjectionPropertyFamilyCandidate] = []
    for cnode in module.syntax_index.instances_of(ast.ClassDef):
        grouped: dict[str, list[tuple[ast.FunctionDef | ast.AsyncFunctionDef, str]]] = defaultdict(list)
        for s in _class_methods(cnode):
            if any((ExpressionReference.decoded(d).terminal_name == 'property' for d in s.decorator_list)) and len((body := statements_without_docstring(s.body))) == 1 and isinstance(body[0], ast.Return) and ((sh := _collection_projection_property_shape(body[0].value)) is not None): grouped[sh[0]].append((s, sh[1]))
        for cname, props in grouped.items():
            if len(props) >= 2:
                ordered = sorted_tuple(props, key=lambda i: i[0].lineno)
                out.append(CollectionProjectionPropertyFamilyCandidate(file_path=module.file_path, line=cnode.lineno, class_name=cnode.name, property_names=tuple((s.name for s, _ in ordered)), line_numbers=tuple((s.lineno for s, _ in ordered)), collection_name=cname, projected_attribute_names=tuple((a for _, a in ordered)), line_count=(cnode.end_lineno or cnode.lineno) - cnode.lineno + 1))
    return sorted_tuple(out, key=lambda i: (i.file_path, i.line, i.class_name))
CollectionProjectionPropertyFamilyDetectorBase = declare_member('CollectionProjectionPropertyFamilyDetectorBase', (CollectionProjectionPropertyFamilyFindingRecipeSynthesizer, ModuleCollectorCandidateDetector[CollectionProjectionPropertyFamilyCandidate]))
declare_candidate_rule_detector(CollectionProjectionPropertyFamilyCandidate, high_confidence_certified_spec(PatternId.DESCRIPTOR_DERIVED_VIEW, 'Collection projection properties should be derived descriptors', 'Sibling properties that only map one owned collection to member attributes are descriptor-derived views. Repeating `tuple(item.attr for item in self.collection)` per property makes each projected attribute look like behavior when the actual semantic object is the collection projection relation.', 'single collection-projection descriptor parameterized by collection and member attribute', 'same class repeats collection projection properties over one owned collection', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.UNIT_RATE_COHERENCE), (ObservationTag.PROJECTION_HELPER, ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW)), summary=lambda c: f'`{c.class_name}` repeats collection projection properties {c.property_names} over `self.{c.collection_name}` for member attributes {c.projected_attribute_names}.', evidence=lambda c: c.evidence_locations, metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.property_names), mapping_name=f'{c.class_name}.{c.collection_name}', field_names=c.projected_attribute_names), detector_base=CollectionProjectionPropertyFamilyDetectorBase, candidate_collector=_collection_projection_property_family_candidates)

class ResidualClosedAxisIndirectionDetector(ModuleCollectorCandidateDetector[ResidualClosedAxisIndirectionCandidate]):
    candidate_collector = staticmethod(_residual_closed_axis_indirection_candidates)
    finding_spec = high_confidence_spec(PatternId.NOMINAL_STRATEGY_FAMILY, 'Enum-keyed table and residual branches suggest scattered case ownership', 'A function indexes an enum-keyed table and also branches on that axis. For behavior-bearing cases, prefer a public ABC with shared algorithms on the parent and case-owned declarations, data and hooks on concrete subclasses; derive consumers and any needed registration from that family rather than retain another enum-to-handler roster. Compose independently meaningful capabilities through inheritance only after checking MRO, construction and substitutability. If the sites only encode values or an external vocabulary, establish that distinct role before recommending a hierarchy. This source observation does not prove case binding, callable effects, complete coverage or rewrite equivalence; preserve unmatched cases, branch priority and unknown-input behavior in a staged migration.', 'class-owned polymorphic behavior instead of independently maintained tables and case branches, where the domain contract supports it', 'same function indexes an enum-keyed table and branches on that enum axis', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.PROJECTION_DICT, ObservationTag.BRANCH_DISPATCH, ObservationTag.CLOSED_FAMILY_CASES))

    def _finding_for_candidate(self, c: ResidualClosedAxisIndirectionCandidate) -> RefactorFinding:
        return self.build_finding(f"`{c.qualname}` indexes `{c.table_name}` by `{c.dispatch_axis_expression}` for `{c.enum_name}` cases {', '.join(c.table_case_names)}, but still branches on residual cases {', '.join(c.residual_case_names)}.", c.evidence, metrics=DispatchCountMetrics.from_literal_family(dispatch_axis=c.enum_name, literal_cases=c.table_case_names))

class DerivedWrapperSpecShadowDetector(ModuleCollectorCandidateDetector[DerivedWrapperSpecShadowCandidate]):
    candidate_collector = staticmethod(_derived_wrapper_spec_shadow_candidates)
    finding_spec = high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Generated wrapper spec family should collapse into the authoritative spec family', 'The docs treat writable wrapper-spec tables as secondary authorities when they just point back at an existing spec family and feed code generation. Wrapper metadata should live on the authoritative spec records so generated wrappers are derived from one source rather than synchronized across parallel tables.', 'single authoritative spec family carrying wrapper-generation metadata', 'secondary spec table references an authoritative spec family entry-by-entry and is only consumed by wrapper generation', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT, ObservationTag.SCOPED_SHAPE_WRAPPER))

    def _finding_for_candidate(self, c: DerivedWrapperSpecShadowCandidate) -> RefactorFinding:
        plabel = c.primary_family_name or c.primary_constructor_name
        return self.build_finding(f"`{c.derived_family_name}` re-encodes wrapper metadata over authoritative family `{plabel}` through link field `{c.link_field_name}` for {', '.join(c.primary_constant_names[:4])}, then feeds generated wrappers via {', '.join(c.builder_names[:3])}.", c.evidence, metrics=MappingMetrics(mapping_site_count=len(c.primary_constant_names), field_count=max(len(c.extra_field_names), 1), mapping_name=c.derived_family_name, field_names=c.extra_field_names, source_name=plabel, identity_field_names=(c.link_field_name,)))

def _compact_keyed_family_axis_specs_from_context(context: object | None) -> tuple[_KeyedFamilyAxisSpec, ...]:
    repo = CompactClassRepositoryContext.require(context)
    return repo.cached(_compact_keyed_family_axis_specs_from_index, lambda: _compact_keyed_family_axis_specs_from_index(repo.class_index))

def _target_has_keyed_family_axis_root(pbf: dict[type[CollectedFamily], Sequence[object]], config: DetectorConfig) -> bool:
    return any((ic.declares_keyed_base and 'registry_key_attr' in ic.direct_declared_member_names for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection) for ic in p.classes))

@ScanCache.cached_for_families(CompactRemainingSystemicModuleProjectionFamily, CompactModuleClassProjectionFamily)
def _focused_keyed_family_axis_specs(modules: ParsedModuleSet) -> tuple[_KeyedFamilyAxisSpec, ...]:
    return _compact_keyed_family_axis_specs_from_index(CompactClassFamilyIndex.from_modules(tuple(modules)))

def _focused_axis_projections(modules: ParsedModuleSet, specs: tuple[_KeyedFamilyAxisSpec, ...], target_paths: frozenset[str]) -> tuple[CompactModuleClassProjection, ...]:
    toks = tuple(sorted({s.key_type_name for s in specs}))
    return tuple((p for m in modules if m.file_path in target_paths or any((t in m.source for t in toks)) or 'import *' in m.source for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
CompactCrossModuleAxisShadowFamilyCandidateBase = declare_member('CompactCrossModuleAxisShadowFamilyCandidateBase', (CompactClassRepositoryCandidateDetector[CrossModuleAxisShadowFamilyCandidate],), supports_focused_report_scope=True, compact_report_context_promotion_predicate=staticmethod(lambda pbf, cfg: _target_has_keyed_family_axis_root(pbf, cfg) or any((p.manual_selector_axes for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection)))), _candidates_from_compact_context=lambda self, ctx, cfg: _cross_module_axis_shadow_family_candidates_from_specs(_compact_keyed_family_axis_specs_from_context(ctx), _compact_manual_selector_axis_specs(ctx.projections)), detect_focused_report_scope=lambda self, mods, cfg, inc: [] if not (specs := _focused_keyed_family_axis_specs(mods)) or not (tp := frozenset((m.file_path for m in mods if inc(m.path)))) else self._findings_for_candidates(tuple((c for c in _cross_module_axis_shadow_family_candidates_from_specs(specs, _compact_manual_selector_axis_specs(_focused_axis_projections(mods, specs, tp))) if any((loc.file_path in tp for loc in c.evidence)))), cfg))
declare_candidate_rule_detector(CrossModuleAxisShadowFamilyCandidate, high_confidence_spec(PatternId.NOMINAL_STRATEGY_FAMILY, 'Cross-module shadow family should collapse into one axis authority', 'The docs require one authoritative owner per closed semantic axis. When one module already owns an enum/keyed family nominally and another module reintroduces a second family over the same cases, the axis has split authority and local behavior should derive from the authoritative family instead.', 'single authoritative closed-axis family reused across modules', 'same keyed enum axis is modeled by an authoritative family in one module and a shadow selector family in another', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.FACTORY_DISPATCH, ObservationTag.DATAFLOW_ROOT)), summary=lambda c: f"Axis `{c.key_type_name}` is already owned by `{c.authoritative.family_name}` but re-encoded by `{c.shadow.family_name}.{c.selector_method_name}` across cases {', '.join(c.shared_case_names[:4])}.", evidence=lambda c: c.evidence, metrics=lambda c: _axis_dispatch_metrics(c.shared_case_names, c.key_type_name), detector_base=CompactCrossModuleAxisShadowFamilyCandidateBase)
ResidualClosedAxisBranchingDetector = declare_member('ResidualClosedAxisBranchingDetector', (CompactClassRepositoryCandidateDetector[ResidualClosedAxisBranchingCandidate],), supports_focused_report_scope=True, compact_report_context_promotion_predicate=staticmethod(lambda pbf, cfg: _target_has_keyed_family_axis_root(pbf, cfg) or any((p.closed_axis_branch_functions for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection)))), finding_spec=high_confidence_spec(PatternId.CLOSED_FAMILY_DISPATCH, 'Manual closed-axis branching should derive from existing keyed authority', 'The docs require one authoritative owner per closed enum/key axis. When a keyed nominal family already owns that axis, downstream `if`/`match` ladders over the same cases become residual shadow dispatch.', 'behavior derived from authoritative keyed family rather than downstream enum branching', 'function branches on an enum axis already owned by a keyed nominal family in another module', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT)), _candidates_from_compact_context=lambda self, ctx, cfg: _residual_closed_axis_branching_candidates_from_compact_specs(ctx.projections, _compact_keyed_family_axis_specs_from_context(ctx)), detect_focused_report_scope=lambda self, mods, cfg, inc: [] if not (specs := _focused_keyed_family_axis_specs(mods)) or not (tp := frozenset((m.file_path for m in mods if inc(m.path)))) else self._findings_for_candidates(tuple((c for c in _residual_closed_axis_branching_candidates_from_compact_specs(_focused_axis_projections(mods, specs, tp), specs) if any((loc.file_path in tp for loc in c.evidence)))), cfg), _finding_for_candidate=lambda self, c: self.build_finding(f"`{c.qualname}` branches {c.branch_site_count} time(s) on axis `{c.key_type_name}` across cases {', '.join(c.case_names)}, even though authoritative family `{', '.join((fn for fn, _, _ in c.authoritative_families[:4]))}` already owns that axis.", c.evidence, metrics=DispatchCountMetrics(dispatch_site_count=c.branch_site_count, dispatch_axis=c.key_type_name, literal_cases=c.case_names)))
ExternalEnumCaseRecoverySite = declare_record('ExternalEnumCaseRecoverySite', [('function', 'CompactClosedAxisBranchFunction'), ('branch_site_count', 'int', 0), ('case_names', 'tuple[str, ...]', ())], namespace={'with_branches': lambda self, cnt, cnames: replace(self, branch_site_count=self.branch_site_count + cnt, case_names=sorted_tuple({*self.case_names, *cnames})), 'evidence': property(lambda self: SourceLocation(self.function.file_path, self.function.line, self.function.qualname))})

@dataclass(frozen=True)
class ExternalEnumCaseRecoveryCandidate:
    enum_class: CompactIndexedClass
    sites: tuple[ExternalEnumCaseRecoverySite, ...]
    case_names: tuple[str, ...]

    @property
    def branch_site_count(self) -> int:
        return sum((s.branch_site_count for s in self.sites))

    @property
    def authority_evidence(self) -> SourceLocation:
        return SourceLocation(self.enum_class.file_path, self.enum_class.line, self.enum_class.symbol)

    @property
    def projection_evidence(self) -> SourceLocation:
        if not self.sites: raise ValueError('external enum recovery requires one projection site')
        return self.sites[0].evidence

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (self.authority_evidence, *(s.evidence for s in self.sites[:5]))

def unique_direct_enum_classes(class_index: CompactClassFamilyIndex) -> dict[str, CompactIndexedClass]:
    return {sn: ec for sn, syms in class_index.symbols_by_simple_name.items() if len(syms) == 1 and (ec := class_index.classes_by_symbol[syms[0]]).direct_enum_member_names}

def declared_cases(enum_class: CompactIndexedClass) -> set[str]:
    return {f'{enum_class.simple_name}.{m}' for m in enum_class.direct_enum_member_names}

def _receiver_field_enum(ci: CompactClassFamilyIndex, enums: dict[str, CompactIndexedClass], fn: CompactClosedAxisBranchFunction, field_name: str) -> CompactIndexedClass | None:
    if (owner := ci.symbol_for(file_path=fn.file_path, qualname=fn.qualname.rpartition('.')[0])) is None: return None
    ann = {d.annotation_expression for s in (owner, *ci.ancestors_by_symbol.get(owner, ())) if (ic := ci.class_for(s)) is not None and (d := ic.direct_annotation_writes_by_name.get(field_name)) is not None}
    return enums.get(next(iter(ann))) if len(ann) == 1 else None

def recovered_enum_sites(class_index: CompactClassFamilyIndex, enum_classes: dict[str, CompactIndexedClass], function: CompactClosedAxisBranchFunction) -> dict[str, ExternalEnumCaseRecoverySite]:
    sites = {c.simple_name: ExternalEnumCaseRecoverySite(function).with_branches(ax.branch_site_count, set(ax.case_names) & declared_cases(c)) for ax in function.axes if (c := enum_classes.get(ax.key_type_name)) is not None}
    for read in function.receiver_field_reads:
        if (held := _receiver_field_enum(class_index, enum_classes, function, read.field_name)) is not None and (not set(read.attribute_names) <= set(held.direct_enum_member_names)): sites[held.simple_name] = sites.get(held.simple_name, ExternalEnumCaseRecoverySite(function)).with_branches(read.branch_site_count, declared_cases(held))
    return sites

def _collect_external_enum_sites(ci: CompactClassFamilyIndex, enums: dict[str, CompactIndexedClass], projections: Sequence[CompactModuleClassProjection], *, skip_names: set[str]=set()) -> dict[str, list[ExternalEnumCaseRecoverySite]]:
    by_enum: dict[str, list[ExternalEnumCaseRecoverySite]] = defaultdict(list)
    for proj in projections:
        for fn in proj.closed_axis_branch_functions:
            if PythonSourcePathPolicy.is_test_path(Path(fn.file_path)): continue
            for ename, site in recovered_enum_sites(ci, enums, fn).items():
                ecls = enums[ename]
                if ename not in skip_names and site.case_names and (not (fn.file_path == ecls.file_path and fn.qualname.startswith(f'{ecls.qualname}.'))): by_enum[ename].append(site)
    return by_enum

class ExternalEnumCaseRecoveryDetector(SemanticMirrorIssueDetector, CompactClassRepositoryCandidateDetector[ExternalEnumCaseRecoveryCandidate], DescentFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    recipe_reason = 'Members become subclasses and each branch on them becomes one override per class it decides.'
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(lambda pbf, cfg: any((p.closed_axis_branch_functions for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection))) and any((ic.direct_enum_member_names for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection) for ic in p.classes)))
    finding_spec = high_confidence_spec(PatternId.CLOSED_FAMILY_DISPATCH, 'External enum case recovery suggests class-owned polymorphic behavior', 'Functions outside an enum declaration inspect multiple declared cases. For behavior-bearing cases, prefer a public ABC whose concrete subclasses own their related declarations, data and behavior, with common algorithms inherited from the parent. Consumers should invoke that contract rather than inspect tags or maintain parallel tables; moving the same switch into a shared Enum method does not achieve this. A value-only enum or external wire vocabulary needs a separately justified role, not an automatic subclass conversion. Trace existing classes and alternative owners, then plan the complete consumer migration; this observation alone proves neither runtime binding nor a required hierarchy, complete coverage or behavioral equivalence.', 'a shared public contract with case-owned behavior rather than repeated member interpretation, subject to the domain decision', 'multiple declared enum members are inspected outside their nominal owner', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.BRANCH_DISPATCH, ObservationTag.CLOSED_FAMILY_CASES, ObservationTag.DATAFLOW_ROOT))

    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ExternalEnumCaseRecoveryCandidate, ...]:
        enums = unique_direct_enum_classes(context.class_index)
        keyed = {s.key_type_name for s in _compact_keyed_family_axis_specs_from_context(context)}
        by_enum = _collect_external_enum_sites(context.class_index, enums, context.projections, skip_names=keyed)
        return sorted_tuple((ExternalEnumCaseRecoveryCandidate(enum_class=enums[en], sites=tuple(ss), case_names=cn) for en, ss in by_enum.items() if len((cn := sorted_tuple({c for s in ss for c in s.case_names}))) >= config.min_string_cases), key=lambda c: c.enum_class.symbol)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(tuple(modules))
        if not (enums := unique_direct_enum_classes(ci)): return []
        keyed = {s.key_type_name for s in _focused_keyed_family_axis_specs(modules)}
        if not (active := {n: c for n, c in enums.items() if n not in keyed}): return []
        cand_names = {n for n, c in active.items() if c.file_path in tpaths}
        all_names = tuple(sorted(active))
        tprojs_by_path: dict[str, tuple[CompactModuleClassProjection, ...]] = {}
        for m in tmods:
            if not PythonSourcePathPolicy.is_test_path(m.path) and (any((n in m.source for n in all_names)) or 'import *' in m.source):
                projs = tuple(collect_family_items(m, CompactModuleClassProjectionFamily))
                tprojs_by_path[m.file_path] = projs
                cand_names.update(_collect_external_enum_sites(ci, active, projs))
        if not cand_names: return []
        subset = {n: active[n] for n in cand_names}
        sub_names = tuple(sorted(subset))
        rel_projs = [p for m in modules if not PythonSourcePathPolicy.is_test_path(m.path) and (any((n in m.source for n in sub_names)) or 'import *' in m.source) for p in tprojs_by_path.get(m.file_path) or tuple(collect_family_items(m, CompactModuleClassProjectionFamily))]
        by_enum = _collect_external_enum_sites(ci, subset, rel_projs)
        cands: list[ExternalEnumCaseRecoveryCandidate] = []
        for en, ss in by_enum.items():
            if len((cn := sorted_tuple({c for s in ss for c in s.case_names}))) >= config.min_string_cases:
                cand = ExternalEnumCaseRecoveryCandidate(enum_class=subset[en], sites=tuple(ss), case_names=cn)
                if any((loc.file_path in tpaths for loc in cand.evidence)): cands.append(cand)
        return self._findings_for_candidates(sorted_tuple(cands, key=lambda c: c.enum_class.symbol), config)

    def _finding_for_candidate(self, c: ExternalEnumCaseRecoveryCandidate) -> RefactorFinding:
        return self.build_finding(f"Enum `{c.enum_class.simple_name}` has {c.branch_site_count} external branch site(s) across {len(c.sites)} function(s) for cases {', '.join(c.case_names)}.", c.evidence, projection_evidence=c.projection_evidence, authority_evidence=c.authority_evidence, metrics=DispatchCountMetrics(dispatch_site_count=c.branch_site_count, dispatch_axis=c.enum_class.simple_name, literal_cases=c.case_names))

    def resolved_descent_types(self) -> tuple[type[Descent], ...]:
        return Cases.leaf_operations()

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        return direct if context is not None and (direct := evaluate_enum_switch_finding(self, finding, context)) is not None else super().evaluate_recipe_for_finding(finding, context)

class ParallelKeyedAxisFamilyDetector(CompactClassRepositoryCandidateDetector[ParallelKeyedAxisFamilyCandidate]):
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(_target_has_keyed_family_axis_root)
    finding_spec = high_confidence_spec(PatternId.NOMINAL_STRATEGY_FAMILY, 'Parallel keyed families should collapse into one axis authority', 'The docs require one authoritative nominal owner per closed semantic axis. When two modules each define a keyed family over the same enum/key cases, the axis has split ownership even if both sides are nominal.', 'single cross-module keyed-axis authority with module-local adapters derived from it', 'same keyed enum axis is modeled by multiple nominal families across modules', (CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.FACTORY_DISPATCH, ObservationTag.DATAFLOW_ROOT))

    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ParallelKeyedAxisFamilyCandidate, ...]:
        return _parallel_keyed_axis_family_candidates_from_specs(_compact_keyed_family_axis_specs_from_context(context))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (specs := _focused_keyed_family_axis_specs(modules)) or not (tp := frozenset((m.file_path for m in modules if includes_path(m.path)))): return []
        return self._findings_for_candidates(tuple((c for c in _parallel_keyed_axis_family_candidates_from_specs(specs) if any((loc.file_path in tp for loc in c.evidence)))), config)

    def _finding_for_candidate(self, c: ParallelKeyedAxisFamilyCandidate) -> RefactorFinding: return self.build_finding(f"Axis `{c.key_type_name}` is owned in parallel by `{c.left.family_name}` and `{c.right.family_name}` across cases {', '.join(c.shared_case_names[:4])}.{c.shared_family_label_clause}", c.evidence, metrics=_axis_dispatch_metrics(c.shared_case_names, c.key_type_name))
ParallelKeyedTableAndFamilyDetector = declare_member('ParallelKeyedTableAndFamilyDetector', (CompactClassRepositoryCandidateDetector[ParallelKeyedTableAndFamilyCandidate],), supports_focused_report_scope=True, compact_report_context_promotion_predicate=staticmethod(lambda pbf, cfg: any((p.keyed_table_axes for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection)))), finding_spec=high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Keyed table and keyed family should collapse into one auto-registered axis family', 'The docs require one authoritative owner per closed semantic axis. When a module keeps one keyed table of per-case records and a second keyed nominal family over the same cases, the axis is split across data and behavior. If the family already carries the runtime behavior boundary, the table should derive from that family instead of competing with it.', 'single authoritative metaclass-registry axis family with derived table/view projections', 'same enum/key axis is encoded by both a keyed table and a keyed nominal family', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.AUTHORITATIVE_DISPATCH, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT)), _candidates_from_compact_context=lambda self, ctx, cfg: _parallel_keyed_table_and_family_candidates_from_specs(_compact_keyed_family_axis_specs_from_context(ctx), _compact_keyed_table_axis_specs(ctx.projections)), detect_focused_report_scope=lambda self, mods, cfg, inc: [] if not (specs := _focused_keyed_family_axis_specs(mods)) or not (tp := frozenset((m.file_path for m in mods if inc(m.path)))) else self._findings_for_candidates(tuple((c for c in _parallel_keyed_table_and_family_candidates_from_specs(specs, _compact_keyed_table_axis_specs(_focused_axis_projections(mods, specs, tp))) if any((loc.file_path in tp for loc in c.evidence)))), cfg), _finding_for_candidate=lambda self, c: self.build_finding(f"Axis `{c.table.key_type_name}` is split between keyed table `{c.table.table_name}`{c.value_shape_clause} and keyed family `{c.family_name}` across cases {', '.join(c.shared_case_names[:4])}.", c.evidence, metrics=_axis_dispatch_metrics(c.shared_case_names, c.table.key_type_name)))

class InheritedAutoRegisterConfigBoilerplateDetector(CompactModuleProjectionDetectorMixin[CompactModuleClassProjection], FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, AutoRegisterConcept):
    recipe_id_suffix = 'delete-inherited-autoregister-config'
    recipe_reason = 'Delete AutoRegister registry protocol assignments already inherited from a nominal base.'
    module_projection_family = CompactModuleClassProjectionFamily
    compact_shared_context_builder = staticmethod(CompactClassRepositoryContext.from_projections)
    detector_id = 'inherited_autoregister_config_boilerplate'
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'AutoRegister root repeats inherited registry configuration', 'An AutoRegisterMeta root that directly repeats registry protocol fields already declared by a base is carrying boilerplate instead of relying on inheritance. The registry key, skip policy, and related protocol fields should be inherited from the shared nominal base. If AutoRegisterMeta cannot honor inherited registry config, fix the metaclass package rather than repeating the fields on every root.', 'inherited AutoRegister registry protocol configuration', 'AutoRegisterMeta class repeats registry protocol assignments from an inherited base', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT))

    def _findings_from_compact_projections(self, projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_class_index(build_compact_class_family_index(projections))

    def _findings_from_compact_context(self, projections: Sequence[CompactModuleClassProjection], context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_class_index(CompactClassRepositoryContext.require(context).class_index)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        tmods = tuple((m for m in modules if includes_path(m.path)))
        return [] if not tmods or all(('class ' not in m.source for m in tmods)) else self._findings_from_class_index(CompactClassFamilyIndex.from_modules(tuple(modules)), target_paths=frozenset((m.file_path for m in tmods)))

    def _findings_from_class_index(self, class_index: CompactClassFamilyIndex, *, target_paths: frozenset[str] | None=None) -> list[RefactorFinding]:
        return [self.build_finding(f"`{ic.simple_name}` repeats inherited AutoRegister registry field(s) {', '.join(rep)}.", (SourceLocation(ic.file_path, ic.line, ic.simple_name),), metrics=MappingMetrics.from_field_names(mapping_site_count=len(rep), mapping_name=ic.simple_name, field_names=rep)) for ic in sorted(class_index.classes_by_symbol.values(), key=lambda i: i.symbol) if ic.declares_autoregister_meta and (target_paths is None or ic.file_path in target_paths) and (rep := class_index.assignments_repeated_from_ancestors(ic.symbol, INHERITABLE_AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES))]

    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if (ev := finding.primary_evidence) is None: return self.rejected_evaluation('inherited AutoRegister cleanup lacks class evidence', (NeededInput.PROOF,))
        snap = context.execution_snapshot()
        tids = SourceIndexTargetSelector(node_kinds=(AstTargetNodeKind.CLASS,), file_paths=(ev.file_path,), qualnames=(ev.symbol,)).target_ids(snap)
        if len(tids) != 1: raise ValueError('Inherited AutoRegister evidence must resolve one exact class')
        target = snap.source_index.target_by_id[tids[0]]
        op = DeleteInheritedAutoRegisterConfigurationOperation(target=SourceRewriteTarget(target_id=target.target_id), rationale='')
        op.source_edits_from_snapshot(snap)
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-{self.recipe_id_suffix}', reason=self.recipe_reason).with_authority_claim(ast_target_authority_claim_from_target(target)).with_operation(op))
_EXPLICIT_CLASS_ORDER_AXIS_NAMES = ('priority', 'precedence', 'rank', 'order')

def _class_order_axis_label(axis_names: tuple[str, ...]) -> str:
    return f'`{axis_names[0]}`' if len(axis_names) == 1 else ' / '.join((f'`{n}`' for n in axis_names))

class _CompactClassIndexDetectorBase(CompactModuleProjectionDetectorMixin[CompactModuleClassProjection]):
    module_projection_family = CompactModuleClassProjectionFamily
    compact_shared_context_builder = staticmethod(CompactClassRepositoryContext.from_projections)

    def _findings_from_compact_projections(self, projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_class_index(projections, build_compact_class_family_index(projections))

    def _findings_from_compact_context(self, projections: Sequence[CompactModuleClassProjection], context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_from_class_index(projections, CompactClassRepositoryContext.require(context).class_index)

    def _findings_from_class_index(self, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> list[RefactorFinding]:
        return [self.build_finding(s, ev, metrics=m) for s, ev, m in self._finding_entries_from_class_index(projections, class_index)]

    @abstractmethod
    def _finding_entries_from_class_index(self, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]]:
        raise NotImplementedError

class AutoRegisterExplicitPriorityOrderingDetector(_CompactClassIndexDetectorBase, FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, AutoRegisterMroOrderingConcept, SingleSourcePathFindingMixin):
    detector_id = 'autoregister_explicit_priority_ordering'
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'AutoRegister family uses explicit priority ordering instead of MRO', 'An AutoRegisterMeta family whose registered leaves carry a `priority`, `precedence`, `rank`, or `order` class attribute is maintaining a second ordering authority beside the inheritance graph. If ordering is semantic, the nominal hierarchy and MRO should carry it; if ordering is only presentation, it should be a derived view outside the registered family.', 'MRO-owned ordering for registered semantic families', 'AutoRegisterMeta family declares or consumes a class-level priority-like axis to sort registered implementations', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT))

    def _entries_for_roots(self, roots: Sequence[tuple[CompactIndexedClass, dict[str, tuple[SourceLocation, ...]], tuple[str, ...]]], projections: Sequence[CompactModuleClassProjection]) -> list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]]:
        entries: list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]] = []
        for ic, sites_map, axes in roots:
            aset = frozenset(axes)
            if not any(({'cls', ic.simple_name} & frozenset(c.registry_owner_names) and aset & frozenset(c.key_attribute_names) for p in projections for c in p.sorted_key_calls)): continue
            ev_sites = tuple((loc for locs in sites_map.values() for loc in locs))
            entries.append((f'`{ic.simple_name}` orders registered implementations through explicit class-level {_class_order_axis_label(axes)} values.', (SourceLocation(ic.file_path, ic.line, ic.simple_name), *ev_sites), MappingMetrics(mapping_site_count=len(ev_sites), field_count=len(ev_sites), mapping_name=ic.simple_name, field_names=axes)))
        return entries

    def _order_axis_sites(self, ci: CompactClassFamilyIndex, ic: CompactIndexedClass) -> dict[str, tuple[SourceLocation, ...]]:
        by_axis: dict[str, list[SourceLocation]] = {a: [] for a in _EXPLICIT_CLASS_ORDER_AXIS_NAMES}
        for sym in (ic.symbol, *ci.descendant_symbols(ic.symbol)):
            if (cand := ci.class_for(sym)) is not None:
                for a in _EXPLICIT_CLASS_ORDER_AXIS_NAMES:
                    if (ln := cand.declared_member_lines_by_name.get(a)) is not None: by_axis[a].append(SourceLocation(cand.file_path, ln, cand.simple_name))
        return {a: tuple(locs) for a, locs in by_axis.items() if locs}

    def _autoregister_order_roots(self, ci: CompactClassFamilyIndex, *, target_paths: frozenset[str] | None=None) -> list[tuple[CompactIndexedClass, dict[str, tuple[SourceLocation, ...]], tuple[str, ...]]]:
        roots = []
        for ic in sorted(ci.classes_by_symbol.values(), key=lambda i: i.symbol):
            if not ic.declares_autoregister_meta: continue
            smap = self._order_axis_sites(ci, ic)
            axes = tuple((a for a, locs in smap.items() if locs))
            if axes and (target_paths is None or ic.file_path in target_paths or any((loc.file_path in target_paths for locs in smap.values() for loc in locs))): roots.append((ic, smap, axes))
        return roots

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in tmods)): return []
        roots = self._autoregister_order_roots(CompactClassFamilyIndex.from_modules(tuple(modules)), target_paths=frozenset((m.file_path for m in tmods)))
        if not roots: return []
        sprojs = tuple((p for m in modules if 'sorted(' in m.source for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return [self.build_finding(s, ev, metrics=m) for s, ev, m in self._entries_for_roots(roots, sprojs)]

    def _finding_entries_from_class_index(self, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]]:
        return self._entries_for_roots(self._autoregister_order_roots(class_index), projections)

    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None: return self.rejected_evaluation('MRO ordering extraction requires a source selector context', (NeededInput.PROOF,))
        if (sp := self.source_path(finding)) is None or (ev := finding.primary_evidence) is None: return self.rejected_evaluation('MRO ordering extraction requires one source file and root', (NeededInput.PROOF,))
        if not isinstance(finding.metrics, MappingMetrics): return self.rejected_evaluation('MRO ordering extraction requires mapping metrics', (NeededInput.PROOF,))
        if len(finding.metrics.plan_field_names) != 1: return self.rejected_evaluation('MRO ordering extraction requires one priority field', (NeededInput.PROOF,))
        if (root := ClassMemberPromotionTargets.optional_class_target(context.source_index, context.ast_target_nodes_by_id, source_path=sp, class_name=ev.symbol)) is None: return self.rejected_evaluation('MRO ordering extraction cannot resolve the family root', (NeededInput.PROOF,))
        try: deriv = AutoRegisterMroOrderingDerivation.discover(context, SourceRewriteTarget(target_id=root.target_id))
        except ValueError as err: return self.stopped_evaluation(err)
        if deriv.ordering_field_name != finding.metrics.plan_field_names[0]: return self.rejected_evaluation('MRO ordering extraction axis differs from finding evidence', (NeededInput.PROOF,))
        if len(deriv.ordering_axis_targets) != finding.metrics.mapping_site_count: return self.rejected_evaluation('MRO ordering extraction priority sites do not match finding evidence', (NeededInput.PROOF,))
        op = DeriveAutoRegisterMroOrderingOperation(target=SourceRewriteTarget(target_id=root.target_id), rationale='Derive registered-family precedence from its nominal MRO.')
        return self.executable_evaluation(RefactorRecipe(recipe_id=f'{finding.stable_id}-derive-mro-ordering', reason='Derive registered-family precedence from one nominal MRO composition.').with_operation(op))

class NominalInstanceExplicitOrderingDetector(_CompactClassIndexDetectorBase):
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Nominal declaration catalog uses explicit ordering instead of MRO', 'An abstract nominal value family carries a `priority`, `precedence`, `rank`, or `order` instance field, while class-owned declarations supply that field and a consumer sorts by it. The field is a second ordering authority beside the inheritance graph. Give each declaration one nominal catalog node and derive the sequence from its MRO.', 'MRO-owned sequence for nominal declaration catalogs', 'class-owned instances of an abstract family supply an explicit ordering axis consumed by sorted(..., key=...)', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))): return []
        tpaths = frozenset((m.file_path for m in tmods))
        ci = CompactClassFamilyIndex.from_modules(tuple(modules))
        iclasses = tuple(ci.classes_by_symbol.values())
        needed: set[str] = set()
        for root in iclasses:
            if not root.is_abstract or root.declares_autoregister_meta or (not (raxes := tuple((a for a in root.declared_member_lines_by_name if a in _EXPLICIT_CLASS_ORDER_AXIS_NAMES)))): continue
            dnames = frozenset((d.simple_name for s in ci.descendant_symbols(root.symbol) if (d := ci.class_for(s)) is not None))
            if len(dnames) < 2: continue
            for a in raxes:
                dfiles = {o.file_path for o in iclasses for c in o.direct_value_constructions if c.constructor_name in dnames and a in c.keyword_names}
                if dfiles and (root.file_path in tpaths or dfiles & tpaths): needed.update(dfiles)
        if not needed: return []
        sprojs = tuple((p for m in modules if m.file_path in needed and 'sorted(' in m.source for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return [] if not sprojs else [f for f in self._findings_from_class_index(sprojs, ci) if any((loc.file_path in tpaths for loc in f.evidence))]

    def _finding_entries_from_class_index(self, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]]:
        entries: list[tuple[str, tuple[SourceLocation, ...], MappingMetrics]] = []
        iclasses = tuple(class_index.classes_by_symbol.values())
        scalls = tuple((c for p in projections for c in p.sorted_key_calls))
        for root in sorted(iclasses, key=lambda i: i.symbol):
            if not root.is_abstract or root.declares_autoregister_meta or (not (rlines := {a: ln for a, ln in root.declared_member_lines_by_name.items() if a in _EXPLICIT_CLASS_ORDER_AXIS_NAMES})): continue
            dnames = frozenset((d.simple_name for s in class_index.descendant_symbols(root.symbol) if (d := class_index.class_for(s)) is not None))
            if len(dnames) < 2: continue
            aev = {a: ev for a in rlines if (ev := self._axis_evidence(a, dnames, iclasses, scalls)) is not None}
            if not aev: continue
            active = tuple(aev)
            ev_sites = tuple((loc for a in active for loc in aev[a]))
            entries.append((f'`{root.simple_name}` declarations are sequenced through explicit {_class_order_axis_label(active)} instance values.', (SourceLocation(root.file_path, root.line, root.simple_name), *(SourceLocation(root.file_path, rlines[a], a) for a in active), *ev_sites[:6]), MappingMetrics(mapping_site_count=len(ev_sites), field_count=len(ev_sites), mapping_name=root.simple_name, field_names=active)))
        return entries

    @staticmethod
    def _axis_evidence(axis_name: str, dnames: frozenset[str], iclasses: tuple[CompactIndexedClass, ...], scalls: tuple[CompactSortedKeyCall, ...]) -> tuple[SourceLocation, ...] | None:
        constructions = tuple(((o, c) for o in iclasses for c in o.direct_value_constructions if c.constructor_name in dnames and axis_name in c.keyword_names))
        if len(constructions) < 2: return None
        dfiles = frozenset((o.file_path for o, _ in constructions))
        mcalls = tuple((c for c in scalls if axis_name in c.key_attribute_names and c.file_path in dfiles))
        return None if not mcalls else (*(SourceLocation(o.file_path, c.line, f'{o.simple_name}.{c.assigned_name}') for o, c in constructions[:4]), SourceLocation(mcalls[0].file_path, mcalls[0].line, f'sorted(..., key=...{axis_name})'))

class RepeatedKeyedFamilyDetector(CompactProjectionCandidateDetector[CompactModuleClassProjection, RepeatedKeyedFamilyCandidate]):
    module_projection_family = CompactModuleClassProjectionFamily
    supports_focused_report_scope = True
    compact_report_context_promotion_predicate = staticmethod(lambda pbf, cfg: any((p.repeated_keyed_family_roots for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection))))
    finding_spec = high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Repeated keyed family scaffolding should collapse into one typed metaclass-registry base', 'The docs encourage aggressive metaprogramming when several nominal families repeat the same class-level registration and lookup shell. When many roots restate `registry_key_attr`, `_registry`, and `for_*` lookup methods, the family algorithm should live in one typed `metaclass-registry` base.', 'single typed metaclass-registry substrate for keyed nominal registries', 'same keyed family registration and lookup shell repeated across nominal family roots', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        tmods = tuple((m for m in modules if includes_path(m.path)))
        if not tmods or not any(('registry_key_attr' in m.source and '_registry' in m.source for m in tmods)): return []
        tpaths = frozenset((m.file_path for m in tmods))
        roots = tuple((r for m in modules if 'registry_key_attr' in m.source and '_registry' in m.source for p in collect_family_items(m, CompactModuleClassProjectionFamily) for r in p.repeated_keyed_family_roots))
        if not roots: return []
        sroots = frozenset((m.module_name.partition('.')[0] for m in modules))
        return self._findings_for_candidates(tuple((c for c in RepeatedKeyedFamilyCandidate.from_roots(roots, scanned_roots=sroots, minimum_root_count=config.min_keyed_family_roots) if any((r.file_path in tpaths for r in c.roots[:8])))), config)

    @staticmethod
    def _candidates_from_compact_projections(projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> tuple[RepeatedKeyedFamilyCandidate, ...]:
        return RepeatedKeyedFamilyCandidate.from_roots(tuple((r for p in projections for r in p.repeated_keyed_family_roots)), scanned_roots=frozenset((p.module_name.partition('.')[0] for p in projections)), minimum_root_count=config.min_keyed_family_roots)

    def _finding_for_candidate(self, c: RepeatedKeyedFamilyCandidate) -> RefactorFinding:
        return self.build_finding(f"Registry roots {', '.join((r.class_name for r in c.roots[:8]))} each repeat `{', '.join(sorted({r.registry_key_attr_name for r in c.roots[:8]}))}` + `_registry` + `{', '.join(sorted({r.lookup_method_name for r in c.roots[:8]}))}` " + (f'over `{c.family_base_name}`.' if c.family_base_name else 'with no shared base.'), tuple((SourceLocation(r.file_path, r.line, r.class_name) for r in c.roots[:8])))

def _compact_keyed_registry_axis_facts(projections: Sequence[CompactModuleClassProjection], config: DetectorConfig, *, class_index: CompactClassFamilyIndex | None=None) -> tuple[KeyedRegistryAxisFact, ...]:
    if class_index is None: class_index = build_compact_class_family_index(projections)
    mka = CompactClassMappingKeyAuthority(projections, class_index)
    rclasses = tuple(((ic, b) for ic in class_index.classes_by_symbol.values() if (b := ic.keyed_registry_axis_binding) is not None))
    rel_keys = frozenset(((_compact_display_name(ic, class_index), mn) for ic, _ in rclasses for mn in ic.keyed_registry_lookup_method_names))
    consumers: dict[tuple[str, str], set[str]] = defaultdict(set)
    for proj in projections:
        if (ri := proj.autoregister_reference_index) is not None:
            for edge in ri.encoded_edges.split(';'):
                if not edge: continue
                fi, reci, ai = (int(x) for x in edge.split(','))
                if (key := (ri.receiver_names[reci], ri.attribute_names[ai])) in rel_keys: consumers[key].add(ri.function_qualnames[fi])
    facts: list[KeyedRegistryAxisFact] = []
    for ic, (ktype, kattr) in sorted(rclasses, key=lambda i: i[0].symbol):
        if PythonSourcePathPolicy.is_test_path(Path(ic.file_path)): continue
        fname = _compact_display_name(ic, class_index)
        lmethods = ic.keyed_registry_lookup_method_names
        csyms = sorted_tuple({q for mn in lmethods for q in consumers.get((fname, mn), ()) if not q.startswith(f'{fname}.')})
        descs = tuple((d for s in class_index.descendant_symbols(ic.symbol) if (d := class_index.class_for(s)) is not None))
        cdescs = tuple((d for d in descs if not d.is_abstract))
        rcases = sorted_tuple({ex for d in descs if (ex := d.assignments_by_name.get(kattr)) is not None})
        kentries, unres = ([], set())
        for d in cdescs:
            dn = _compact_display_name(d, class_index)
            try:
                if (mem := class_index.direct_or_absent_value_declaration(d.symbol, kattr)) is not None: kentries.append((mem.value.resolve_mapping_key(mka, d), mem.expression, (dn,)))
            except (KeyError, ValueError): unres.add(dn)
        proof = InjectiveTypeRegistryProof.from_partially_resolved_key_entries(key_axis_name=ktype, key_entries=kentries, registered_type_names=tuple((_compact_display_name(d, class_index) for d in cdescs)), unresolved_type_names=unres, reverse_lookup_names=ic.keyed_registry_reverse_lookup_method_names, consumer_symbols=csyms)
        facts.append(KeyedRegistryAxisFact(file_path=ic.file_path, line=ic.line, class_name=fname, key_type_name=ktype, registry_key_attr_name=kattr, lookup_method_names=lmethods, registered_case_names=rcases, consumer_symbols=csyms, missing_maturity_signals=_registry_maturity_missing_signals(registered_case_count=len(rcases), lookup_method_names=lmethods, consumer_count=len(csyms), min_case_count=config.min_family_cases, min_consumer_count=config.min_family_consumers), injectivity_proof=proof))
    return tuple(facts)

def _compact_keyed_registry_axis_facts_from_context(context: object | None) -> tuple[KeyedRegistryAxisFact, ...]:
    repo = CompactClassRepositoryContext.require(context)
    return repo.cached(_compact_keyed_registry_axis_facts, lambda: _compact_keyed_registry_axis_facts(repo.projections, repo.config, class_index=repo.class_index))

def _resolve_ref_alias(ref: tuple[str, str | None], aliases: dict[str, str]) -> str:
    val, head = ref
    if head is None or head not in aliases: return val
    ch = aliases[head]
    return ch if val == head else f'{ch}{val[len(head):]}'

def _compact_registry_projection_surface_candidate(surface: CompactNamedProjectionSurface, *, fact: KeyedRegistryAxisFact, import_aliases: dict[str, str]) -> RegistryProjectionSurfaceCandidate | None:
    proof = fact.require_proof()
    pkeys, ptypes = (frozenset(proof.key_names), frozenset(proof.registered_type_names))
    if surface.sequence_references:
        rnames = tuple((_resolve_ref_alias(r, import_aliases) for r in surface.sequence_references))
        skeys = sorted_tuple(frozenset(rnames) & pkeys)
        stypes = sorted_tuple(frozenset(rnames) & ptypes)
        ev = RegistryProjectionSurfaceEvidence(surface_name=surface.surface_name, shared_key_names=skeys, shared_type_names=stypes, has_key_to_type_pairs=False, has_type_to_key_pairs=False)
        skind = RegistryProjectionSurfaceKind.for_evidence(ev)
        return None if skind is None or len(skeys) + len(stypes) < 2 else _registry_projection_surface_candidate(file_path=surface.file_path, fact=fact, evidence=ev, line=surface.line, surface_kind=skind, projected_names=rnames)
    knames = tuple((_resolve_ref_alias(r, import_aliases) for r in surface.dict_key_references))
    vnames = tuple((_resolve_ref_alias(r, import_aliases) for r in surface.dict_value_references))
    all_set = frozenset(knames) | frozenset(vnames)
    skeys, stypes = (sorted_tuple(all_set & pkeys), sorted_tuple(all_set & ptypes))
    ev = RegistryProjectionSurfaceEvidence(surface_name=surface.surface_name, shared_key_names=skeys, shared_type_names=stypes, has_key_to_type_pairs=bool(len(frozenset(knames) & pkeys) >= 2 and len(frozenset(vnames) & ptypes) >= 2), has_type_to_key_pairs=bool(len(frozenset(knames) & ptypes) >= 2 and len(frozenset(vnames) & pkeys) >= 2))
    skind = RegistryProjectionSurfaceKind.for_evidence(ev)
    return None if skind is None or len(skeys) + len(stypes) < 3 else _registry_projection_surface_candidate(file_path=surface.file_path, fact=fact, evidence=ev, line=surface.line, surface_kind=skind, projected_names=(*knames, *vnames))

def _compact_registry_projection_surface_candidates_from_facts(projections: Sequence[CompactModuleClassProjection], facts: tuple[KeyedRegistryAxisFact, ...]) -> tuple[RegistryProjectionSurfaceCandidate, ...]:
    by_path = {p.file_path: p for p in projections}
    out: list[RegistryProjectionSurfaceCandidate] = []
    for fact in facts:
        if not fact.is_mature_injective or (rproj := by_path.get(fact.file_path)) is None: continue
        rtypes = frozenset(fact.require_proof().registered_type_names)
        cnames = frozenset((fact.class_name, fact.key_type_name, *rtypes))
        for proj in projections:
            if proj.file_path == fact.file_path: aliases: dict[str, str] = {}
            else:
                aliases = {ln: cn for ln, qn in proj.import_aliases for cn in cnames if qn == f'{rproj.module_name}.{cn}'}
                avals = frozenset(aliases.values())
                if not (fact.key_type_name in avals or fact.class_name in avals or avals & rtypes): continue
            out.extend((c for s in proj.named_projection_surfaces if (c := _compact_registry_projection_surface_candidate(s, fact=fact, import_aliases=aliases)) is not None))
    return sorted_tuple(out, key=lambda i: (i.file_path, i.line, i.registry_class_name, i.surface_name))

@ScanCache.cached_for_families(CompactRemainingSystemicModuleProjectionFamily, CompactModuleClassProjectionFamily)
def _focused_keyed_registry_state(modules: ParsedModuleSet, min_cases: int, min_consumers: int) -> tuple[tuple[CompactModuleClassProjection, ...], tuple[KeyedRegistryAxisFact, ...]]:
    ci = CompactClassFamilyIndex.from_modules(tuple(modules))
    rclasses = tuple(((ic, b) for ic in ci.classes_by_symbol.values() if (b := ic.keyed_registry_axis_binding) is not None))
    if not rclasses: return ((), ())
    toks, involved = (set(), set())
    for ic, (ktype, _) in rclasses:
        involved.add(ic.file_path)
        toks.update((ic.simple_name, ktype))
        for s in ci.descendant_symbols(ic.symbol):
            if (d := ci.class_for(s)) is not None:
                involved.add(d.file_path)
                toks.add(d.simple_name)
    tt = tuple(sorted(toks))
    projs = tuple((p for m in modules if m.file_path in involved or any((t in m.source for t in tt)) or 'import *' in m.source for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
    return (projs, _compact_keyed_registry_axis_facts(projs, DetectorConfig(min_family_cases=min_cases, min_family_consumers=min_consumers), class_index=ci))
CompactKeyedRegistryCandidateT = TypeVar('CompactKeyedRegistryCandidateT')

class _CompactKeyedRegistryCandidateDetectorBase(CompactProjectionCandidateDetector[CompactModuleClassProjection, CompactKeyedRegistryCandidateT], Generic[CompactKeyedRegistryCandidateT]):
    module_projection_family = CompactModuleClassProjectionFamily
    supports_focused_report_scope = True
    compact_shared_context_builder = staticmethod(CompactClassRepositoryContext.from_projections)
    _facts_extractor: ClassVar[Callable[[Sequence[CompactModuleClassProjection], tuple[KeyedRegistryAxisFact, ...]], Sequence[object]]]

    def _candidates_from_compact_projections(self, projections: Sequence[CompactModuleClassProjection], config: DetectorConfig) -> Sequence[CompactKeyedRegistryCandidateT]:
        return type(self)._facts_extractor(projections, _compact_keyed_registry_axis_facts(projections, config))

    def _findings_from_compact_context(self, projections: Sequence[CompactModuleClassProjection], context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return self._findings_for_candidates(type(self)._facts_extractor(projections, _compact_keyed_registry_axis_facts_from_context(context)), config)

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        projs, facts = _focused_keyed_registry_state(modules, config.min_family_cases, config.min_family_consumers)
        if not facts or not (tp := frozenset((m.file_path for m in modules if includes_path(m.path)))): return []
        return [f for f in self._findings_for_candidates(type(self)._facts_extractor(projs, facts), config) if any((loc.file_path in tp for loc in f.evidence))]
_target_has_keyed_registry_root = lambda pbf, cfg: any((ic.declares_keyed_base and ic.constant_string_assignment('registry_key_attr') is not None for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection) for ic in p.classes))
_target_has_projection_surface = lambda pbf, cfg: any((p.named_projection_surfaces for p in pbf.get(CompactModuleClassProjectionFamily, ()) if isinstance(p, CompactModuleClassProjection)))
for _cand_type, _spec, _summary, _evidence, _metrics, _promo, _extractor in ((NonInjectiveTypeRegistryCandidate, high_confidence_certified_spec(PatternId.AUTO_REGISTER_META, 'Type registry must be injective over its key axis', 'A nominal registry is only type-safe when each concrete implementation has one canonical key and each key resolves to one implementation. Duplicate keys, duplicate type identities, or concrete descendants without keys mean the registry cannot serve as an injective authority.', 'injective type registry with one stable key per concrete implementation', 'registry key axis aliases multiple implementation types or misses concrete descendants', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION)), lambda c: f'`{c.class_name}` registry axis `{c.key_type_name}` is not injective: duplicate keys {c.injectivity_proof.duplicate_key_names}, duplicate types {c.injectivity_proof.duplicate_type_names}, missing keyed types {c.injectivity_proof.missing_type_names}.', lambda c: (c.evidence,), lambda c: RegistrationMetrics(registration_site_count=len(c.registered_case_names), registry_name=c.class_name), _target_has_keyed_registry_root, lambda projs, facts: NonInjectiveTypeRegistryCandidate.from_facts(facts)), (InjectiveTypeRegistryCandidate, high_confidence_spec(PatternId.AUTO_REGISTER_META, 'Mature injective registry is a metaclass-registration candidate', 'A registry with a stable key axis, lookup lifecycle, consumer fanout, and an injective type-to-key proof has the shape needed for declaration-owned registration. Replacing its mechanics with AutoRegisterMeta still requires proving that dynamic registration timing and external plugin lifecycle are compatible.', 'AutoRegisterMeta-backed ABC with an injective type-key proof', 'registry axis proves one key per implementation type plus mature lookup and consumer fanout, but migration lifecycle remains unproven', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION)), lambda c: f'`{c.class_name}` is a mature injective registry over `{c.key_type_name}`: keys {c.registered_case_names}, lookup {c.lookup_method_names}, consumers {c.consumer_symbols}; evaluate AutoRegisterMeta against its registration lifecycle.', lambda c: (c.evidence,), lambda c: RegistrationMetrics(registration_site_count=len(c.registered_case_names), registry_name=c.class_name), _target_has_keyed_registry_root, lambda projs, facts: InjectiveTypeRegistryCandidate.from_facts(facts)), (RegistryProjectionSurfaceCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Manual registry projection surfaces should derive from the injective registry', 'Once a registry proves one canonical key per implementation type, export rosters, key/type maps, and option lists are projections of that registry authority. Hand-maintaining those surfaces creates shadow authorities that can drift away from the type-safe registry.', 'generated projection surface derived from an injective registry proof', 'manual list or dict surface repeats keys/types already proven by an injective registry', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION)), lambda c: f'`{c.surface_evidence.surface_name}` is a manual `{c.projection_role}` `{c.surface_kind}` projection of injective registry `{c.registry_class_name}` over `{c.key_type_name}`: keys {c.surface_evidence.shared_key_names}, types {c.surface_evidence.shared_type_names}, coverage {c.projection_coverage_ratio:.2f}; target `{c.projection_target_name}`, materialization `{c.materialization_rule}`, decompression key `{c.decompression_key}`.' + c.coverage_note, lambda c: (SourceLocation(c.file_path, c.line, c.surface_evidence.surface_name),), lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.projected_names), mapping_name=c.surface_evidence.surface_name, field_names=(c.registry_class_name, c.key_type_name, c.projection_policy_name, c.projection_target_name, c.materialization_rule.value)), _target_has_projection_surface, _compact_registry_projection_surface_candidates_from_facts), (RegistryProjectionPolicyAuthorityCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Repeated registry subset projections should share a nominal policy authority', 'A partial projection of an injective registry is a quotient of the registry axis. When several surfaces repeat the same quotient hint, the hint should become a first-class projection policy instead of living as independent allowlists.', 'nominal registry projection policy reused by generated subset surfaces', 'multiple registry projection surfaces repeat the same subset hint without one owner', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.CLASS_FAMILY, ObservationTag.MANUAL_SYNCHRONIZATION)), lambda c: f'`{c.registry_class_name}` has repeated `{c.policy_hint}` subset projections {c.surface_names} across roles {tuple((r.value for r in c.surface_roles))}; move the quotient into one policy authority and materialize targets {c.projection_target_names} from specs.', lambda c: (c.evidence,), lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.surface_names), mapping_name=f'{c.policy_hint}_projection_policy', field_names=(c.registry_class_name, c.key_type_name, *(r.value for r in c.surface_roles), *(r.value for r in c.materialization_rules))), _target_has_projection_surface, lambda projs, facts: _registry_projection_policy_authority_candidates(_compact_registry_projection_surface_candidates_from_facts(projs, facts)))):
    _base = declare_member(f"_Compact{_cand_type.__name__.removesuffix('Candidate')}DetectorBase", (_CompactKeyedRegistryCandidateDetectorBase[_cand_type],), compact_report_context_promotion_predicate=staticmethod(_promo), _facts_extractor=staticmethod(_extractor))
    declare_candidate_rule_detector(_cand_type, _spec, summary=_summary, evidence=_evidence, metrics=_metrics, detector_base=_base)
KeyedRecordInfrastructureDetector = declare_member('KeyedRecordInfrastructureDetector', (ConfiguredModuleCollectorCandidateDetector[KeyedRecordInfrastructureCandidate],), candidate_collector=_keyed_record_infrastructure_candidates, finding_spec=high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Manual keyed-record infrastructure should derive from one substrate', 'Repeated keyed records, indexes, and lookup mechanics create writable mapping authorities beside their record declarations. The docs prefer one typed keyed-record substrate whose indexes and lookup behavior are derived from declared records.', 'single authoritative typed keyed-record substrate with derived indexes', 'manual keyed-record construction or registration and lookup mechanics repeat across tables', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.CLOSED_FAMILY_DISPATCH, CapabilityTag.PROVENANCE), (ObservationTag.BUILDER_CALL, ObservationTag.DATAFLOW_ROOT, ObservationTag.CLASS_FAMILY)), _finding_for_candidate=lambda self, c: self.build_finding(c.finding_summary, c.finding_evidence, metrics=c.finding_metrics))
ManualStructuralRecordMechanicsDetector = declare_member('ManualStructuralRecordMechanicsDetector', (ConfiguredModuleCollectorCandidateDetector[ManualStructuralRecordMechanicsGroupCandidate],), candidate_collector=_manual_structural_record_mechanics_group_candidates, finding_spec=high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Repeated structural record mechanics should derive from field metadata', 'When several frozen dataclass records hand-write validation, tuple-style field projection, round-trip reconstruction, and fieldwise transform logic, those mechanics have become a second authority beside the field declarations. The docs prefer one metadata-driven record substrate that derives those mechanics from typed fields.', 'single typed structural-record substrate with derived validation, projection, and transform mechanics', 'same dataclass record lifecycle mechanics repeated across sibling structural record classes', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT, ObservationTag.BUILDER_CALL)), _finding_for_candidate=lambda self, g: self.build_finding(f"Dataclass records {', '.join((i.class_name for i in g.classes[:6]))} each hand-roll `{', '.join(g.shared_method_names)}` plus fieldwise transforms {', '.join(g.transform_method_names[:6])} on top of base family `{', '.join(g.base_names)}`.", tuple((i.evidence for i in g.classes[:6]))))

class RepeatedConcreteTypeCaseAnalysisDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    module_projection_families = (CompactRemainingSystemicModuleProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = high_confidence_spec(PatternId.NOMINAL_INTERFACE_WITNESS, 'Repeated concrete-type recovery should become nominal family behavior', 'When several functions repeatedly recover the same semantic family through concrete `isinstance` checks on one carried attribute, the family boundary is still latent. The docs want one nominal ABC and concrete leaf behavior exposed through typed properties or hooks instead of repeated leaf decoding.', 'single ABC-backed family for the carried subject, with repeated case recovery moved into nominal properties or hooks', 'same attribute-carried family is re-decoded through repeated concrete runtime type checks across several functions', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.DATAFLOW_ROOT, ObservationTag.PARTIAL_VIEW))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        lprojs = tuple((i for m in modules if includes_path(m.path) for i in collect_family_items(m, CompactRemainingSystemicModuleProjectionFamily) if i.concrete_type_functions))
        return [] if not lprojs else self._normalize_findings([self._finding_for_candidate(c) for c in _compact_repeated_concrete_type_case_candidates(lprojs, (), config, class_index=CompactClassFamilyIndex.from_modules(tuple(modules)))], config)

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self._finding_for_candidate(c) for c in _compact_repeated_concrete_type_case_candidates(CompactRemainingSystemicModuleProjectionFamily.modules_in(projections_by_family), CompactModuleClassProjectionFamily.modules_in(projections_by_family), config, class_index=CompactClassFamilyIndex.require(context))]

    def _finding_for_candidate(self, c: RepeatedConcreteTypeCaseAnalysisCandidate) -> RefactorFinding:
        alias_s = f" Union alias(es): {', '.join(c.union_alias_names)}." if c.union_alias_names else ''
        base_s = f" Existing abstract base(s): {', '.join(c.abstract_base_names)}." if c.abstract_base_names else ''
        return self.build_finding(f"Functions {', '.join((f.function_name for f in c.functions[:6]))} repeatedly recover `{c.subject_role}` across concrete classes {', '.join(c.concrete_class_names[:6])}.{alias_s}{base_s}", c.evidence, metrics=DispatchCountMetrics(dispatch_site_count=len(c.functions), dispatch_axis=c.subject_role, literal_cases=c.concrete_class_names))

class ImplicitSelfContractMixinDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    supports_focused_report_scope = True
    module_projection_families = (CompactRemainingSystemicModuleProjectionFamily, CompactModuleClassProjectionFamily)
    finding_spec = high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Concrete mixins should not hide consumer contracts behind `self`-casts', 'The docs reserve mixins for orthogonal reusable concerns that participate in nominal MRO cleanly. When a concrete mixin erases `self` through `cast(..., self)` to reach consumer-owned fields, the mixin is carrying non-orthogonal family logic through a hidden contract instead of a declared base or policy.', 'declared nominal base or policy row for the shared algorithm instead of a hidden mixin self-contract', 'concrete mixin methods erase `self` through casts and depend on consumer-owned attributes across several subclasses', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.REPEATED_METHOD_ROLES, ObservationTag.PARTIAL_VIEW))

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        ci = CompactClassFamilyIndex.from_modules(modules.modules)
        classes = ci.classes_by_symbol
        if not (in_scope := {s for s, c in classes.items() if includes_path(Path(c.file_path))}): return []
        msyms = set(in_scope) | {a for s in in_scope for a in ci.ancestor_symbols(s)}
        mpaths = {classes[s].file_path for s in msyms if s in classes}
        cast_mods = [m for m in modules if m.file_path in mpaths and 'cast(' in m.source]
        rem = tuple((i for m in cast_mods for i in collect_family_items(m, CompactRemainingSystemicModuleProjectionFamily)))
        if not rem: return []
        findings = [self._finding_for_candidate(c) for c in _compact_implicit_self_contract_mixin_candidates(rem, (), config, class_index=ci)]
        return self._normalize_findings([f for f in findings if any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)

    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        return [self._finding_for_candidate(c) for c in _compact_implicit_self_contract_mixin_candidates(CompactRemainingSystemicModuleProjectionFamily.modules_in(projections_by_family), CompactModuleClassProjectionFamily.modules_in(projections_by_family), config, class_index=CompactClassFamilyIndex.require(context))]

    def _finding_for_candidate(self, c: ImplicitSelfContractMixinCandidate) -> RefactorFinding: return self.build_finding(f"`{c.mixin_name}` uses `cast(..., self)` ({', '.join(c.cast_type_names[:6])}) in `{', '.join(c.method_names)}` to reach consumer-owned attributes ({', '.join(c.accessed_attribute_names[:6])}) across subclasses {', '.join(c.consumer_class_names[:6])}.", c.evidence, metrics=HierarchyCandidateMetrics(duplicate_group_count=len(c.method_names), class_count=len(c.consumer_class_names) + 1))
declare_candidate_rule_detector(RepeatedResultAssemblyPipelineCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Repeated result-assembly pipeline should collapse into one authoritative assembler', 'Several owners repeat the same downstream result-assembly stages and differ only in the upstream source or projection that feeds the pipeline. The docs treat that as shared algorithm authority that should move into one template method or authoritative helper with one orthogonal source hook.', 'single authoritative result-assembly pipeline with one source hook', 'same staged assembly tail is repeated across sibling functions or methods', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY)), summary=lambda c: c.summary_text, evidence=lambda c: c.candidate_evidence, metrics=lambda c: c.finding_metrics, detector_base=ConfiguredModuleCollectorCandidateDetector, candidate_collector=_repeated_result_assembly_pipeline_candidates)
CandidateCollectorBoilerplateDetectorBase = declare_member('CandidateCollectorBoilerplateDetectorBase', (ModuleCollectorCandidateDetector[CandidateCollectorBoilerplateCandidate], SourceReprovedLineWitnessFindingRecipeSynthesizer, ClassFamilyAuthorityConcept), operation_type=DeriveCandidateCollectorOperation)
declare_candidate_rule_detector(CandidateCollectorBoilerplateCandidate, high_confidence_spec(PatternId.STAGED_ORCHESTRATION, 'Candidate detector should declare collector strategy', 'Detector classes repeatedly implement `_candidate_items()` as a one-line forwarding method. That is boilerplate control flow: the detector identity and finding rendering are semantic, while candidate collection is a typed class-level strategy that can be inherited.', 'typed metaprogrammed detector base that derives candidate collection from a declared strategy', 'detector class repeats collector forwarding method instead of declaring a collector', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.UNIT_RATE_COHERENCE), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.class_name}.{c.method_name}` only forwards to `{c.collector_name}`; inherit `{c.recommended_base_name}` and declare `candidate_collector` instead.', metrics=lambda c: OrchestrationMetrics(function_line_count=0, branch_site_count=1, call_site_count=1, parameter_count=2 if c.uses_config else 1, callee_family_count=1), candidate_collector=CandidateCollectorBoilerplateCandidate.from_module, detector_base=CandidateCollectorBoilerplateDetectorBase)
declare_candidate_rule_detector(TypedCandidateCastBoilerplateCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Candidate template method should receive typed candidates directly', 'Detector classes repeatedly accept `candidate: object`, immediately cast it to a nominal candidate type, and then never use the object-typed parameter again. That cast belongs in the generic detector base contract: the implementation hook should receive the typed candidate directly.', 'generic typed candidate detector base with no per-detector cast prelude', 'candidate-rendering template method starts with a local cast of its only payload parameter', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.class_name}.{c.method_name}` casts `{c.parameter_name}` to `{c.candidate_type_name}` before doing real work; parameterize `{c.detector_base_name}` and receive `{c.local_name}` as that type.', metrics=lambda c: _SINGLE_TEMPLATE_CALL_METRICS, candidate_collector=_typed_candidate_cast_boilerplate_candidates)
DeclarativeDetectorClassDetectorBase = declare_member('DeclarativeDetectorClassDetectorBase', (ModuleCollectorCandidateDetector[DeclarativeDetectorClassCandidate], SourceReprovedLineWitnessFindingRecipeSynthesizer, ClassFamilyAuthorityConcept), operation_type=DeclareDetectorClassOperation)
DeclarativeDetectorClassDetector = declare_candidate_rule_detector(DeclarativeDetectorClassCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Metadata-only detector class should be declared through detector algebra', 'A detector class whose body only assigns finding metadata and a renderer is not carrying implementation behavior. Its class shell is derivable from the candidate type, detector base, registry key, and declaration line.', 'one detector-declaration algebra that derives metadata-only detector classes', 'detector class repeats a nominal class shell around only declarative assignments', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda c: f'`{c.class_name}` is a {c.line_count}-line metadata-only detector over `{c.candidate_type_name}` with assignments {c.assignment_names}.', metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=c.line_count, mapping_name=c.class_name, field_names=c.assignment_names, source_name=c.base_name), candidate_collector=DeclarativeDetectorClassCandidate.from_module, detector_base=DeclarativeDetectorClassDetectorBase)
declare_candidate_rule_detector(StaticTypedObservationDetectorCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Static observation detector should derive from typed observation algebra', 'A static detector whose evidence method only collects one typed observation family and maps its line/symbol payload into `SourceLocation` is repeating the same module-observation algorithm. The detector should declare the observation family, item type, evidence threshold, and summary template while the ABC owns collection and evidence projection.', 'typed observation detector algebra with one shared collection/projection algorithm', 'detector class shell repeats collect/map/summary mechanics for one observation family', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.UNIT_RATE_COHERENCE), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.class_name}` repeats a {c.line_count}-line static observation shell over `{c.observation_family_name}` / `{c.observation_type_name}`.', metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=c.line_count, mapping_name=c.class_name, field_names=('finding_spec', 'observation_family', 'observation_type', 'minimum_evidence_count', 'summary_template'), source_name=c.observation_family_name), candidate_collector=_static_typed_observation_detector_candidates)
declare_candidate_rule_detector(SchemaAccessorFamilyCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Schema-shaped accessor family should derive from one projection schema', 'Several public methods on one class fetch one enum-keyed payload field with `self.required(...)` or `self.optional(...)`, then repeat local runtime guards or coercions before returning the value. That is a hidden field schema spread across methods: the enum member, requiredness, accepted type, coercion, and error policy should be declared once and projected through a typed accessor engine.', 'single authoritative projection schema for enum-keyed payload fields', 'same class repeats payload accessor methods over one closed enum/key axis', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda f: f'`{f.class_name}` repeats {len(f.method_names)} accessor methods over `{f.enum_name}` fields {f.field_names}; requiredness {f.requirement_modes} and coercions {f.coercion_kinds} are schema rows.', evidence=lambda f: f.evidence_locations, compression_certificate=lambda f: f.compression_certificate, metrics=lambda f: MappingMetrics.from_field_names(mapping_site_count=len(f.method_names), mapping_name=f.class_name, field_names=f.field_names, source_name=f.enum_name), candidate_collector=_schema_accessor_family_candidates)
declare_candidate_rule_detector(TupleIndexSemanticOpacityCandidate, high_confidence_certified_spec(PatternId.LOCAL_VALUE_AUTHORITY, 'Carrier tuple context should become a named semantic record', 'A typed carrier pipeline that accesses context as `pair[0]`, `pair[1]`, or nested numeric tuple paths has collapsed the control-flow smell but introduced a positional data smell. The semantic-compressor normal form is a named product record, authority-owned context object, or step result type whose field names carry the invariant.', 'named effect context record instead of positional tuple plumbing', 'effect pipeline stores semantic context in numeric tuple indexes', (CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.function_name}` uses positional tuple paths {c.index_expressions} inside carrier pipeline calls {c.carrier_call_names}.', compression_certificate=lambda c: CompressionCertificate.from_object_family(manual_object_count=c.nested_index_count + len(c.index_expressions), replacement_shape=ObjectFamilyShape(shared_objects=('named_effect_context',)), semantic_axes=c.index_expressions), metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=c.nested_index_count, mapping_name=c.function_name, field_names=c.index_expressions, source_name='carrier_tuple_context'), candidate_collector=tuple_index_semantic_opacity_candidate_collector_collect, source_candidate_collector=collect_source, detector_base=SourceModuleCollectorCandidateDetector)
FindingSpecConstructionBoilerplateDetector = declare_member('FindingSpecConstructionBoilerplateDetector', (ModuleCollectorCandidateDetector[FindingSpecConstructionCandidate],), candidate_collector=finding_spec_construction_candidate_collector_collect, finding_spec=high_confidence_spec(PatternId.AUTHORITATIVE_SCHEMA, 'FindingSpec construction should use its typed semantic factory', 'FindingSpec factories own semantic tier defaults and canonical coordinate order. Calling the record constructor directly repeats either that schema, those defaults, or both at every detector declaration.', 'one typed FindingSpec factory per semantic tier', 'FindingSpec record is constructed directly instead of through its semantic-tier factory', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), _finding_for_candidate=lambda self, c: self.build_finding(f"`{c.constructor_name}` constructs FindingSpec directly with {', '.join((f'{n}={v}' for n, v in zip(c.redundant_keyword_names, c.redundant_keyword_values, strict=True))) or 'no explicit semantic defaults'}; use the semantic-tier factory `{c.recommended_builder_name}`.", (c.evidence,), metrics=MappingMetrics.from_field_names(mapping_site_count=len(c.redundant_keyword_names), mapping_name=c.constructor_name, field_names=c.redundant_keyword_names)))
declare_candidate_rule_detector(ClassMethodLineWitnessCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Detector finding builder should derive detector_id', 'Concrete detectors repeatedly call `self.finding_spec.build(self.detector_id, ...)`. The detector id is instance-owned template context, not per-finding payload; a shared `build_finding(...)` hook should inject it once.', 'typed detector template method that injects detector identity into finding construction', 'finding renderer manually passes detector-owned identity into its own spec builder', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.AUTHORITATIVE_MAPPING), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.symbol}` calls `self.finding_spec.build(self.detector_id, ...)`; `build_finding(...)` can derive the detector id from the instance.', metrics=lambda c: _SINGLE_TEMPLATE_CALL_METRICS, detector_name='FindingSpecBuildBoilerplateDetector', candidate_collector=_finding_spec_build_boilerplate_candidates)
DirectBuildFindingRendererDetectorBase = declare_member('DirectBuildFindingRendererDetectorBase', (ModuleCollectorCandidateDetector[DirectBuildFindingRendererCandidate], SourceReprovedLineWitnessFindingRecipeSynthesizer, ClassFamilyAuthorityConcept), operation_type=DeclareCandidateFindingRendererOperation)
DirectBuildFindingRendererDetector = declare_candidate_rule_detector(DirectBuildFindingRendererCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Direct build_finding renderer should be a typed renderer value', 'A `_finding_for_candidate` method whose entire body is `return self.build_finding(...)` does not own control flow. It is a data renderer over one candidate type, so the candidate-to-finding algorithm should live once in the ABC and the detector should supply a typed renderer object.', 'typed candidate finding renderer reused by detector ABC machinery', 'detector method is only a build_finding payload declaration', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.METHOD_ROLE, ObservationTag.NORMALIZED_AST, ObservationTag.PARTIAL_VIEW)), summary=lambda r: f"`{r.class_name}.{r.method_name}` is a direct `build_finding(...)` renderer with {r.positional_arg_count} positional payloads and {', '.join(r.keyword_names) or 'no keywords'}.", metrics=lambda r: MappingMetrics.from_field_names(mapping_site_count=1, mapping_name=r.class_name, field_names=('summary', 'evidence', *r.keyword_names)), candidate_collector=DirectBuildFindingRendererCandidate.from_module, detector_base=DirectBuildFindingRendererDetectorBase)
declare_candidate_rule_detector(EnumMetadataTableCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Enum metadata table should be carried by enum members', 'An enum whose properties only index a module-level table by `self` splits member identity from member metadata. The metadata should move into enum construction so each member carries its own typed semantic record.', 'enum member construction owns the member metadata', 'enum properties read a parallel metadata table keyed by the same enum family', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.PROVENANCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.EXPORT_MAPPING, ObservationTag.NORMALIZED_AST)), summary=lambda c: f'`{c.class_name}` reads {c.property_names} from `{c.table_name}` across {c.case_count} enum cases.', metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=c.case_count, mapping_name=c.table_name, field_names=c.property_names, source_name=c.class_name), candidate_collector=_enum_metadata_table_candidates)

class CompactDataclassNamespaceCliMirrorCandidateBase(RequireAnyTargetProjectionMixin, CompactProjectionCandidateDetector[_DataclassNamespaceCliModuleProjection, DataclassNamespaceCliMirrorCandidate]):
    module_projection_family = _DataclassNamespaceCliModuleProjectionFamily
    supports_focused_report_scope = True

    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        dc_mods = [m for m in modules if 'dataclass' in m.source and 'from_namespace' in m.source]
        cli_mods = [m for m in modules if 'ArgumentSpec' in m.source]
        if not dc_mods or not cli_mods or (not any((includes_path(m.path) for m in (*dc_mods, *cli_mods)))): return []
        rel = list(dict.fromkeys((*dc_mods, *cli_mods)))
        projs = tuple((i for m in rel for i in collect_family_items(m, _DataclassNamespaceCliModuleProjectionFamily)))
        return self._normalize_findings([f for f in self._findings_for_candidates(_dataclass_namespace_cli_mirror_candidates_from_projections(projs), config) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))], config)

    def _candidates_from_compact_projections(self, projections: Sequence[_DataclassNamespaceCliModuleProjection], config: DetectorConfig) -> Sequence[DataclassNamespaceCliMirrorCandidate]: return _dataclass_namespace_cli_mirror_candidates_from_projections(projections)
declare_candidate_rule_detector(DataclassNamespaceCliMirrorCandidate, high_confidence_certified_spec(PatternId.AUTHORITATIVE_SCHEMA, 'Dataclass config surfaces should derive namespace and CLI adapters', 'A dataclass already owns its field names and defaults. Re-enumerating those fields in a namespace constructor and an argparse specification table creates parallel configuration surfaces that can drift from the typed record.', 'one dataclass field authority that derives namespace construction and CLI argument rows', 'dataclass fields are mirrored manually in both from-namespace construction and CLI argument specs', (CapabilityTag.AUTHORITATIVE_MAPPING, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.DATAFLOW_ROOT, ObservationTag.NORMALIZED_AST, ObservationTag.MANUAL_SYNCHRONIZATION)), summary=lambda c: f'`{c.class_name}` mirrors {len(c.field_names)} namespace fields and {len(c.cli_field_names)} CLI fields through `{c.argument_spec_name}` instead of deriving adapters from the dataclass.', evidence=lambda c: (SourceLocation(c.file_path, c.line, c.class_name), SourceLocation(c.file_path, c.from_namespace_line, f'{c.class_name}.from_namespace'), SourceLocation(c.argument_spec_file_path, c.argument_spec_line, c.argument_spec_name)), metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.field_names) + len(c.cli_field_names), mapping_name=c.class_name, field_names=c.field_names, source_name=c.argument_spec_name), detector_base=CompactDataclassNamespaceCliMirrorCandidateBase)
declare_candidate_rule_detector(ManualFiberTagCandidate, high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'Manual fiber tag should become nominal family', 'A string-valued instance tag is manually selecting behavior while the same instance still carries fields from several incompatible fibers. That leaves the family above the zero-incoherence threshold and admits disagreement states the host type system could rule out.', 'host-native nominal fiber decomposition with one subclass per behavior fiber', 'manual instance tag drives behavior while irrelevant coordinates remain constructible on every fiber', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE, CapabilityTag.FAIL_LOUD_CONTRACTS)), summary=lambda c: f'`{c.class_name}` branches on manual fiber tag `self.{c.tag_name}` across {c.tag_values} while carrying optional/nullable fiber fields {c.optional_field_names}.', metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.tag_values), mapping_name=c.class_name, field_names=c.optional_field_names, source_name=c.tag_name), candidate_collector=_manual_fiber_tag_candidates)
declare_candidate_rule_detector(StructuralConfusabilityCandidate, high_confidence_spec(PatternId.NOMINAL_BOUNDARY, 'Confusable structural records should carry nominal identity', 'Multiple dataclass records share the exact same structural field set without declaring a nominal discriminator or common parent hierarchy. Structural checks cannot distinguish them once serialized or narrowed.', 'distinct nominal types or declared parent family separating confusable record meanings', 'multiple unrelated record classes declare identical structural field names', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)), summary=lambda c: f"Records {', '.join(c.class_names)} share identical structural field set {c.shared_field_names} without a shared nominal family.", evidence=lambda c: c.evidence_locations, metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.class_names), mapping_name='/'.join(c.class_names[:4]), field_names=c.shared_field_names), candidate_collector=_structural_confusability_candidates)
declare_candidate_rule_detector(WitnessCarrierFamilyCandidate, high_confidence_spec(PatternId.SHARED_ALGORITHM_AUTHORITY, 'Repeated witness carrier family should collapse into one typed base', 'Multiple witness carrier classes repeat the same structural fields and evidence projection boilerplate across one module. Factor the shared fields and evidence projection onto one common carrier base.', 'shared typed witness carrier base owning repeated fields and evidence projection', 'sibling witness carrier classes repeat the same fields and projection hooks', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE)), summary=lambda c: f"Witness carriers {', '.join(c.class_names)} repeat shared fields {c.shared_field_names}.", evidence=lambda c: c.evidence_locations, metrics=lambda c: MappingMetrics.from_field_names(mapping_site_count=len(c.class_names), mapping_name='/'.join(c.class_names[:4]), field_names=c.shared_field_names), candidate_collector=_witness_carrier_family_candidates)
