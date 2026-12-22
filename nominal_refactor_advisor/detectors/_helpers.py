from __future__ import annotations
import ast
import re
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import Generic, TypeAlias, TypeVar, cast
from nominal_refactor_advisor.annotation_semantics import CLASSVAR_ANNOTATION_AUTHORITY, TypeWrapper
from nominal_refactor_advisor.ast_field_decoders import ParameterAnnotations, declared_annotations, end_line_numbers, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, StatementValue, StatementValues, single_name_targets
from nominal_refactor_advisor.ast_tools import ParsedModule, ScopedAstObservation, SourceModule, _walk_nodes, is_docstring_statement, statements_without_docstring, walk_function_body_nodes
from nominal_refactor_advisor.builtin_calls import BuiltinCall, BuiltinCallName
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjection, build_compact_class_family_index
from nominal_refactor_advisor.class_method_facets import CompactClassMethod, CompactClassMethodSemanticProfile, CompactMethodSemanticCoordinate, CompactMethodSemanticCoordinateKind, MethodFamilyResidueRole
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.class_syntax_facets import annotation_type_names
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection
from nominal_refactor_advisor.detectors._base import _PIPELINE_ASSIGN_STAGE, _PIPELINE_RETURN_STAGE, ClassMethodLineWitnessCandidate, ConcreteConfigFieldProbeCandidate, ConcreteTypeUnionContractCandidate, DerivedQueryIndexCandidate, DetectorConfig, DynamicSelfFieldSelectionCandidate, EnumMetadataTableCandidate, FindingAssemblyPipelineCandidate, FragmentedFamilyAuthorityCandidate, GuardedDelegatorCandidate, GuardedWrapperSpecPair, IssueDetector, NamedFunctionNode, OverlappingInheritanceFamiliesCandidate, PipelineAssemblyStage, PropertyAliasHookGroup, ReflectiveSelfAttributeCandidate, RegisteredUnionSurfaceCandidate, RepeatedBaseBundleCandidate, RepeatedResultAssemblyPipelineCandidate, ResultAssemblyPipelineFunction, SchemaAccessorFamilyCandidate, SemanticOverlapMethodCandidate, SemanticOverlapMethodFamilyCandidate, SemanticOverlapResidueAxisCandidate, StaticModulePatternDetector, StaticTypedObservationDetectorCandidate, StringBackedReflectiveNominalLookupCandidate, StructuralObservationPropertyCandidate, TupleIndexSemanticOpacityCandidate, TypedCandidateCastBoilerplateCandidate, _ast_node_candidates, _concrete_candidate_detector_base_name, _is_classmethod, _module_builder_call_shapes, _module_named_value_bindings, _named_function_candidates, _self_attr_name
from nominal_refactor_advisor.detectors._substrate_support import _IGNORED_BASE_NAMES, _class_ancestor_name_map, _class_methods, _constant_string, _declared_base_names, _descendant_names, _direct_assignments, _is_abstract_class, _is_private_symbol_name, _method_named, _module_class_defs_by_name, _selector_attribute_name
from nominal_refactor_advisor.exact_method_authority import ExactLeafMethodAncestorPromotionComponent, ExactLeafMethodAncestorPromotionComponentBuilder, ExactMethodRoleComponent, ExactMethodRoleComponentBuilder
from nominal_refactor_advisor.factorization import FactorizationRow, ResidueHookNamesCarrier, factorization_axis_catalog_certificate
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.observation_shapes import BuilderCallShape
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_algebra import FiniteAxisSystem, ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import ClassFamilyCompressionProfile, CompressionCertificate
from nominal_refactor_advisor.semantic_match import as_ast, assigned_named_value_binding, attribute_call_match, constant_value, iter_ast_nodes, name_id, named_call_assignment, named_value_binding, return_call, single_assign_target, single_item, single_return_value
from nominal_refactor_advisor.value_expression import CompactValueExpression
MethodFamilyCandidateItemT = TypeVar('MethodFamilyCandidateItemT', covariant=True)
_IMPLICIT_METHOD_PARAMETER_NAMES = frozenset({'self', 'cls'})
_SEQUENCE_WRAPPER_CALL_NAMES = BuiltinCallName.sequence_wrapper_names()
_CONCRETE_UNION_CONTRACT_IGNORED_BASE_NAMES = frozenset({'ABC', 'ABCMeta', 'Generic', 'Protocol', 'object'})
_CONCRETE_UNION_FACTORY_ATTRIBUTE_PREFIXES = ('build', 'create', 'from_', 'make')
_COMPOSABLE_BASE_NAME_SUFFIXES = ('ABC', 'Base', 'Carrier', 'Contract', 'Mixin', 'Template')
_STATIC_OBSERVATION_DETECTOR_BASE_NAMES = frozenset({StaticModulePatternDetector.__name__})
_STATIC_OBSERVATION_CONTROL_FLOW_NODES = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.Try, ast.Match)
_SCHEMA_ACCESSOR_FETCH_METHOD_NAMES = frozenset({'required', 'optional'})
_SCHEMA_ACCESSOR_MIN_METHODS = 4
_SCHEMA_ACCESSOR_COPY_CALL_NAMES = BuiltinCallName.schema_accessor_copy_call_names()
carrier_calls: frozenset[str] = frozenset({'Maybe.of', 'project', 'map', 'filter', 'with_projection', 'bind_all'})
excluded_root_names: frozenset[str] = frozenset({'args', 'body', 'items'})
pair_root_names: frozenset[str] = frozenset({'pair', 'pairs', 'call_pair'})

def _expression_root_names(node: ast.AST) -> set[str]:
    roots: set[str] = set()
    for sub in _walk_nodes(node):
        if isinstance(sub, ast.Name): roots.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            cur: ast.AST = sub
            while isinstance(cur, ast.Attribute): cur = cur.value
            if isinstance(cur, ast.Name): roots.add(cur.id)
    return roots

def _if_returns_none_only(node: ast.If) -> bool:
    return bool(len(node.body) == 1 and isinstance(node.body[0], ast.Return) and StatementValue.of(node.body[0]).compact_value().value_is_none_literal and (not node.orelse))

def _annotation_root_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name): return node.id
    if isinstance(node, ast.Attribute): return node.attr
    if isinstance(node, ast.Subscript): return _annotation_root_name(node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr): return _annotation_root_name(node.left) or _annotation_root_name(node.right)
    return None

def _typed_field_map(node: ast.ClassDef) -> tuple[tuple[str, str], ...]:
    typed: dict[str, str] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if not CLASSVAR_ANNOTATION_AUTHORITY.matches(stmt.annotation): typed.setdefault(stmt.target.id, ast.unparse(stmt.annotation))
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == '__init__':
            param_ann = {a.arg: ast.unparse(a.annotation) for a in ParameterAnnotations.of((*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)).annotated}
            for inner in stmt.body:
                target = inner.targets[0] if isinstance(inner, ast.Assign) and len(inner.targets) == 1 else inner.target if isinstance(inner, ast.AnnAssign) else None
                val = inner.value if isinstance(inner, (ast.Assign, ast.AnnAssign)) else None
                if (attr := _self_attr_name(target)) is not None and isinstance(val, ast.Name) and (val.id in param_ann): typed.setdefault(attr, param_ann[val.id])
    return sorted_tuple(typed.items())

def _aliases_to_self_attrs(method: NamedFunctionNode) -> dict[str, str]:
    aliases: dict[str, str] = {}
    for sub in _walk_nodes(method):
        if (binding := assigned_named_value_binding(sub)) is None: continue
        attr = _self_attr_name(binding.value)
        if attr is None and (vname := name_id(binding.value)) is not None: attr = aliases.get(vname)
        if attr is None: aliases.pop(binding.name, None)
        else: aliases[binding.name] = attr
    return aliases

def _class_direct_constant_string_assignments(node: ast.ClassDef) -> dict[str, str]:
    return {name: sval for name, val in _direct_assignments(node).items() if (sval := _constant_string(val)) is not None}

def _fragmented_family_authority_candidates(module: ParsedModule) -> tuple[FragmentedFamilyAuthorityCandidate, ...]:
    family_maps: dict[str, list[tuple[str, int, tuple[str, ...]]]] = defaultdict(list)
    for b in _module_named_value_bindings(module):
        if not isinstance(b.value, ast.Dict): continue
        pairs = tuple(((k.value.id, k.attr) for k in b.value.keys if isinstance(k, ast.Attribute) and isinstance(k.value, ast.Name)))
        if len(pairs) < 2 or len(pairs) != len(b.value.keys) or len((fnames := {fn for fn, _ in pairs})) != 1: continue
        family_maps[next(iter(fnames))].append((b.name, b.line, sorted_tuple((m for _, m in pairs))))
    candidates: list[FragmentedFamilyAuthorityCandidate] = []
    for fname, entries in family_maps.items():
        if len(entries) < 2: continue
        counts = Counter((k for _, _, ks in entries for k in set(ks)))
        if len((shared := sorted_tuple((k for k, c in counts.items() if c >= 2)))) < 3: continue
        ordered = sorted(entries, key=lambda i: i[1])
        candidates.append(FragmentedFamilyAuthorityCandidate(file_path=module.file_path, mapping_names=tuple((i[0] for i in ordered)), line_numbers=tuple((i[1] for i in ordered)), key_family_name=fname, shared_keys=shared, total_keys=sorted_tuple(counts)))
    return tuple(candidates)

def _call_display_name(node: ast.Call) -> str | None:
    return node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else None

def _finding_assembly_pipeline_candidates_for_class(module: ParsedModule, node: ast.ClassDef) -> Iterable[FindingAssemblyPipelineCandidate]:
    if not (node.name.endswith('Detector') or bool(IssueDetector.detector_family_base_names() & set(_declared_base_names(node)))): return
    if (method := _method_named(node, '_findings_for_module')) is None: return
    build_call = next((n for n in _walk_nodes(method) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and (n.func.attr == 'build') and isinstance(n.func.value, ast.Attribute) and (n.func.value.attr == 'finding_spec') and isinstance(n.func.value.value, ast.Name) and (n.func.value.value.id == 'self')), None)
    if build_call is None: return
    assigned: dict[str, str] = {}
    cand_src: str | None = None
    for stmt in statements_without_docstring(method.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) and isinstance(stmt.value, ast.Call) and ((cn := _call_display_name(stmt.value)) is not None): assigned[stmt.targets[0].id] = cn
        if isinstance(stmt, ast.For):
            cand_src = _call_display_name(stmt.iter) if isinstance(stmt.iter, ast.Call) else assigned.get(stmt.iter.id) if isinstance(stmt.iter, ast.Name) else None
            break
    metrics_type = next((_call_display_name(kw.value) for kw in build_call.keywords if kw.arg == 'metrics' and isinstance(kw.value, ast.Call)), None)
    if cand_src is not None and metrics_type is not None:
        yield FindingAssemblyPipelineCandidate(file_path=module.file_path, line=method.lineno, subject_name=node.name, name_family=(cand_src, metrics_type), method_name=method.name, candidate_source_name=cand_src, metrics_type_name=metrics_type)

def _finding_assembly_pipeline_candidates(module: ParsedModule) -> tuple[FindingAssemblyPipelineCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _finding_assembly_pipeline_candidates_for_class)

def _delegate_name_from_return(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call): return None
    outer = _call_display_name(node)
    if outer in _SEQUENCE_WRAPPER_CALL_NAMES and len(node.args) == 1 and isinstance(node.args[0], ast.Call): return _call_display_name(node.args[0])
    return outer

def _guarded_delegator_candidates_for_class(module: ParsedModule, node: ast.ClassDef) -> Iterable[GuardedDelegatorCandidate]:
    if not (node.name.endswith('ObservationSpec') or bool({'ObservationShapeSpec', 'FunctionObservationSpec', 'AssignObservationSpec', 'ContextForwardingShapeSpec'} & set(_declared_base_names(node)))) or _is_abstract_class(node): return
    guarded_returns: list[tuple[tuple[NamedFunctionNode, ast.If], ast.Return]] = []
    for stmt in FunctionDefinition.within(node.body):
        if stmt.name not in {'build_from_function', 'build_from_assign', 'build_from_observation', 'build_from_context'}: continue
        body = statements_without_docstring(stmt.body)
        while body and isinstance(body[0], ast.Assign): body = body[1:]
        if len(body) == 2 and isinstance(body[0], ast.If) and _if_returns_none_only(body[0]) and isinstance(body[1], ast.Return): guarded_returns.append(((stmt, body[0]), body[1]))
    for (stmt, guard), returned in StatementValues.keyed(guarded_returns).supplied:
        if (delegate_name := _delegate_name_from_return(returned.value)) is not None:
            guard_text = ast.unparse(guard.test)
            scope_role = ScopedAstObservation.scope_role_name_from_text(guard_text)
            yield GuardedDelegatorCandidate(file_path=module.file_path, line=stmt.lineno, subject_name=node.name, name_family=(guard.test.__class__.__name__, delegate_name, scope_role), method_name=stmt.name, guard_role=ScopedAstObservation.guard_role_name_from_text(guard_text), delegate_name=delegate_name, scope_role=scope_role)

def _guarded_delegator_candidates(module: ParsedModule) -> tuple[GuardedDelegatorCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _guarded_delegator_candidates_for_class)

def _name_mentions(node: ast.AST, name: str) -> bool:
    return any((isinstance(c, ast.Name) and c.id == name for c in _walk_nodes(node)))

def _raised_exception_name(stmt: ast.stmt) -> tuple[str, tuple[str, ...]] | None:
    if not isinstance(stmt, ast.Raise) or stmt.exc is None: return None
    if isinstance(stmt.exc, ast.Call):
        if (en := ExpressionReference.decoded(stmt.exc.func).terminal_name) is not None: return (en, sorted_tuple({c.id for c in _walk_nodes(stmt.exc) if isinstance(c, ast.Name)}))
    return (en, ()) if (en := ExpressionReference.decoded(stmt.exc).terminal_name) is not None else None

def _linear_query_signature(node: NamedFunctionNode) -> tuple[str, tuple[str, ...], str, str] | None:
    body = statements_without_docstring(node.body)
    if len(body) < 2: return None
    loop = next((s for s in body if isinstance(s, ast.For)), None)
    if loop is None or not isinstance(loop.target, ast.Name): return None
    res_name = loop.target.id
    ret_exprs = StatementValues.of((c for c in _walk_nodes(loop) if isinstance(c, ast.Return))).values
    if_tests = tuple((n.test for n in iter_ast_nodes(loop, ast.If)))
    if len(ret_exprs) != 1 or not _name_mentions(ret_exprs[0], res_name) or (not any((_name_mentions(t, res_name) for t in if_tests))): return None
    raised = next((r for s in body if (r := _raised_exception_name(s)) is not None), None)
    if raised is None or raised[0] not in {'KeyError', 'LookupError', 'ValueError'}: return None
    pnames = tuple((a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs) if a.arg not in _IMPLICIT_METHOD_PARAMETER_NAMES))
    qkeys = sorted_tuple((n for n in pnames if any((_name_mentions(t, n) for t in if_tests))))
    return (ast.unparse(loop.iter), qkeys, ast.unparse(ret_exprs[0]), raised[0]) if qkeys else None

def _derived_query_index_candidates(module: ParsedModule) -> tuple[DerivedQueryIndexCandidate, ...]:
    grouped: dict[tuple[str | None, str, str, str], list[tuple[str, int, tuple[str, ...]]]] = defaultdict(list)
    for qualname, fn in module.syntax_index.named_functions:
        if (sig := _linear_query_signature(fn)) is None: continue
        src_expr, qkeys, ret_expr, exc_name = sig
        owner = qualname.rpartition('.')[0] or qualname if _expression_root_names(ast.parse(src_expr, mode='eval').body) & _IMPLICIT_METHOD_PARAMETER_NAMES else None
        grouped[owner, src_expr, ret_expr, exc_name].append((qualname, fn.lineno, qkeys))
    candidates: list[DerivedQueryIndexCandidate] = []
    for (_, src_expr, ret_expr, exc_name), entries in grouped.items():
        if len(entries) < 2: continue
        ordered = sorted_tuple(entries, key=lambda i: (i[1], i[0]))
        qkeys = sorted_tuple({k for _, _, ks in ordered for k in ks})
        candidates.append(DerivedQueryIndexCandidate(file_path=module.file_path, line_numbers=tuple((i[1] for i in ordered)), function_names=tuple((i[0] for i in ordered)), source_expression=src_expr, query_key_names=qkeys, return_expressions=tuple((ret_expr for _ in ordered)), exception_names=(exc_name,)))
    return sorted_tuple(candidates, key=lambda i: (i.file_path, i.source_expression, i.function_names))

def _structural_observation_property_candidates_for_class(module: ParsedModule, node: ast.ClassDef) -> Iterable[StructuralObservationPropertyCandidate]:
    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef) and any((ExpressionReference.decoded(d).terminal_name == 'property' for d in stmt.decorator_list)):
            if len((body := statements_without_docstring(stmt.body))) == 1 and isinstance(body[0], ast.Return) and isinstance((ret := body[0].value), ast.Call):
                if (cname := ExpressionReference.decoded(ret.func).terminal_name) is not None and len((knames := sorted_tuple(CallKeywords.of(ret.keywords).names))) >= 6:
                    yield StructuralObservationPropertyCandidate(file_path=module.file_path, line=stmt.lineno, subject_name=node.name, name_family=knames, property_name=stmt.name, constructor_name=cname)

def _structural_observation_property_candidates(module: ParsedModule) -> tuple[StructuralObservationPropertyCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _structural_observation_property_candidates_for_class)

def _projection_builder_groups(module: ParsedModule, config: DetectorConfig) -> tuple[tuple[BuilderCallShape, ...], ...]:
    grouped: dict[tuple[str, tuple[str, ...]], list[BuilderCallShape]] = defaultdict(list)
    for b in _module_builder_call_shapes(module):
        if not b.is_nominal_owner_projection and len(b.field_names) >= config.min_projection_builder_keywords and all((v.startswith(('Name(', 'Attribute(', 'IfExp(', 'Constant(')) for v in b.value_fingerprint)): grouped[b.callee_name, b.field_names].append(b)
    cands = [sorted_tuple(bs, key=lambda i: (i.file_path, i.lineno)) for bs in grouped.values() if len(bs) >= 3 and min((arities := tuple((b.source_arity for b in bs)))) == 1 and (max(arities) <= 2) and (len({b.value_fingerprint for b in bs}) >= 2) and (len({b.symbol for b in bs}) >= 2)]
    return sorted_tuple(cands, key=lambda g: (g[0].file_path, g[0].lineno, g[0].callee_name))

def _property_alias_hook_groups(module: ParsedModule) -> tuple[PropertyAliasHookGroup, ...]:
    grouped: dict[tuple[str, str, str], list[tuple[str, int]]] = defaultdict(list)
    for node in module.syntax_index.breadth_first_nodes:
        if not isinstance(node, ast.ClassDef) or not (bnames := tuple((n for n in _declared_base_names(node) if n not in _IGNORED_BASE_NAMES))): continue
        for stmt in node.body:
            if isinstance(stmt, ast.FunctionDef) and len(stmt.args.args) == 1 and any((ExpressionReference.decoded(d).terminal_name == 'property' for d in stmt.decorator_list)):
                if len((body := statements_without_docstring(stmt.body))) == 1 and isinstance(body[0], ast.Return) and ((attr := _self_attr_name(body[0].value)) is not None):
                    for bname in bnames: grouped[bname, stmt.name, attr].append((node.name, stmt.lineno))
    return tuple((PropertyAliasHookGroup(file_path=module.file_path, base_name=bn, property_name=pn, returned_attribute=ra, class_names=tuple((cn for cn, _ in ordered)), line_numbers=tuple((ln for _, ln in ordered))) for (bn, pn, ra), items in sorted(grouped.items()) if len(items) >= 2 for ordered in (sorted_tuple(items, key=lambda i: (i[1], i[0])),)))

def _reflective_self_attribute_candidates_for_class(module: ParsedModule, node: ast.ClassDef) -> Iterable[ReflectiveSelfAttributeCandidate]:
    for stmt in FunctionDefinition.within(node.body):
        for sub in _walk_nodes(stmt):
            if isinstance(sub, ast.Call) and (args := (call := BuiltinCall.decoded(sub)).getattr_without_default_arguments()) is not None:
                recv, name_node = args
                if isinstance(recv, ast.Name) and recv.id == 'self' and ((aname := _constant_string(name_node)) is not None):
                    yield ReflectiveSelfAttributeCandidate(file_path=module.file_path, line=sub.lineno, subject_name=node.name, name_family=(aname,), method_name=stmt.name, reflective_builtin=call.builtin, attribute_name=aname)

def _reflective_self_attribute_candidates(module: ParsedModule) -> tuple[ReflectiveSelfAttributeCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _reflective_self_attribute_candidates_for_class)

def _guarded_wrapper_spec_pairs(module: ParsedModule) -> tuple[GuardedWrapperSpecPair, ...]:
    wrapper_fns: dict[str, tuple[int, tuple[str, ...]]] = {}
    for stmt in module.module.body:
        if not isinstance(stmt, ast.FunctionDef): continue
        body = statements_without_docstring(stmt.body)
        while body and isinstance(body[0], ast.Assign) and isinstance(single_assign_target(body[0]), ast.Name): body = body[1:]
        if len(body) != 2 or not isinstance(body[0], ast.If) or (not _if_returns_none_only(body[0])) or (not isinstance(body[1], ast.Return)) or (body[1].value is None): continue
        test = body[0].test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not) and ((iargs := BuiltinCallName.isinstance_arguments(test.operand)) is not None):
            tnode = iargs[1]
            ntypes = tuple((s for s in (tuple((ast.unparse(i) for i in tnode.elts)) if isinstance(tnode, ast.Tuple) else (ast.unparse(tnode),)) if s))
            if ntypes: wrapper_fns[stmt.name] = (stmt.lineno, ntypes)
    pairs: list[GuardedWrapperSpecPair] = []
    for stmt in module.module.body:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1: target, value = (stmt.targets[0], stmt.value)
        elif isinstance(stmt, ast.AnnAssign): target, value = (stmt.target, stmt.value)
        else: continue
        if not isinstance(target, ast.Name) or not isinstance(value, ast.Call) or (cname := ExpressionReference.decoded(value.func).terminal_name) is None: continue
        refs = [kw.value.id for kw in CallKeywords.of(value.keywords).named if isinstance(kw.value, ast.Name) and kw.value.id in wrapper_fns]
        nt_node = next((kw.value for kw in value.keywords if kw.arg == 'node_types'), None)
        if len(refs) != 1 or nt_node is None: continue
        ntypes = tuple((ast.unparse(i) for i in nt_node.elts)) if isinstance(nt_node, ast.Tuple) else (ast.unparse(nt_node),)
        fn_line, fn_ntypes = wrapper_fns[refs[0]]
        if ntypes == fn_ntypes: pairs.append(GuardedWrapperSpecPair(file_path=module.file_path, spec_name=target.id, spec_line=stmt.lineno, function_name=refs[0], function_line=fn_line, constructor_name=cname, node_types=fn_ntypes))
    return tuple(pairs)

def _dynamic_self_field_selection_candidates_for_class(module: ParsedModule, node: ast.ClassDef) -> Iterable[DynamicSelfFieldSelectionCandidate]:
    for stmt in FunctionDefinition.within(node.body):
        for sub in module.syntax_index.function_walks[stmt]:
            if isinstance(sub, ast.Call) and (args := (call := BuiltinCall.decoded(sub)).attribute_access_arguments()) is not None:
                recv, sel_node = args
                if isinstance(recv, ast.Name) and recv.id == 'self' and (_constant_string(sel_node) is None):
                    sel_expr = ast.unparse(sel_node)
                    if any((tok in sel_expr for tok in ('self.', 'type(self).', 'cls.'))):
                        yield DynamicSelfFieldSelectionCandidate(file_path=module.file_path, line=sub.lineno, subject_name=node.name, name_family=(sel_expr,), method_name=stmt.name, reflective_builtin=call.builtin, selector_expression=sel_expr)

def _dynamic_self_field_selection_candidates(module: ParsedModule) -> tuple[DynamicSelfFieldSelectionCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _dynamic_self_field_selection_candidates_for_class)

def _reflective_lookup_shape(node: ast.AST) -> tuple[str, str, ast.AST] | None:
    if isinstance(node, ast.Call):
        if (gargs := (call := BuiltinCall.decoded(node)).getattr_arguments()) is not None and _constant_string(gargs[1]) is None: return (call.builtin, ast.unparse(gargs[0]), gargs[1])
        if (dg := attribute_call_match(node, method_name='get', owner_type=ast.Attribute)) is not None and dg.owner.attr == '__dict__' and node.args and (_constant_string(node.args[0]) is None): return ('dict.get', ast.unparse(dg.owner.value), node.args[0])
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Call) and (_constant_string(node.slice) is None): return BuiltinCall.decoded(node.value).namespace_subscript_shape(node.slice)
    return None

def _string_backed_reflective_nominal_lookup_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[StringBackedReflectiveNominalLookupCandidate, ...]:
    defs_by_name = _module_class_defs_by_name(module)
    str_assigns = {cn: _class_direct_constant_string_assignments(n) for cn, n in defs_by_name.items()}
    cmap: dict[tuple[str, str, str, str, str], StringBackedReflectiveNominalLookupCandidate] = {}
    for cn, node in sorted(defs_by_name.items()):
        if len((descs := _descendant_names(defs_by_name, cn))) < config.min_reflective_selector_values: continue
        for m in _class_methods(node):
            for sub in _walk_nodes(m):
                if (shape := _reflective_lookup_shape(sub)) is None: continue
                lkind, rexpr, snode = shape
                if (sattr := _selector_attribute_name(snode)) is None: continue
                concrete = tuple((d for d in descs if sattr in str_assigns[d]))
                svals = sorted_tuple({str_assigns[d][sattr] for d in concrete})
                if len(concrete) >= config.min_reflective_selector_values and len(svals) >= config.min_reflective_selector_values: cmap[cn, m.name, sattr, lkind, rexpr] = StringBackedReflectiveNominalLookupCandidate(file_path=module.file_path, line=sub.lineno, class_name=cn, method_name=m.name, selector_attr_name=sattr, lookup_kind=lkind, receiver_expression=rexpr, concrete_class_names=concrete, selector_values=svals)
    return sorted_tuple(cmap.values(), key=lambda i: (i.file_path, i.line, i.class_name, i.method_name))

def _param_backed_name(expr: ast.AST, parameter_names: set[str]) -> str | None:
    if isinstance(expr, ast.Name) and expr.id in parameter_names: return expr.id
    if isinstance(expr, ast.IfExp):
        b, o = (_param_backed_name(expr.body, parameter_names), _param_backed_name(expr.orelse, parameter_names))
        if b is not None and o is None: return b
        if o is not None and b is None: return o
        return b if b == o else None
    if isinstance(expr, ast.BoolOp):
        names = {n for v in expr.values if (n := _param_backed_name(v, parameter_names)) is not None}
        return next(iter(names)) if len(names) == 1 else None
    return None

def _class_init_concrete_param_backed_attrs(node: ast.ClassDef) -> dict[str, str]:
    if (init_m := _method_named(node, '__init__')) is None: return {}
    param_types = {a.arg: annotation_type_names(ann) for a in (*init_m.args.posonlyargs, *init_m.args.args, *init_m.args.kwonlyargs) for ann in declared_annotations(a)}
    pnames = set(param_types)
    attrs: dict[str, str] = {}
    for sub in _walk_nodes(init_m):
        target = sub.targets[0] if isinstance(sub, ast.Assign) and len(sub.targets) == 1 else sub.target if isinstance(sub, ast.AnnAssign) else None
        val = sub.value if isinstance(sub, (ast.Assign, ast.AnnAssign)) else None
        if (aname := _self_attr_name(target)) is not None and val is not None and ((pname := _param_backed_name(val, pnames)) is not None) and (len((tnames := param_types.get(pname, ()))) == 1): attrs.setdefault(aname, tnames[0])
    return attrs

def _concrete_config_field_probe_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[ConcreteConfigFieldProbeCandidate, ...]:
    defs_by_name = _module_class_defs_by_name(module)
    field_sets = {cn: {fn for fn, _ in _typed_field_map(n)} for cn, n in defs_by_name.items()}
    candidates: list[ConcreteConfigFieldProbeCandidate] = []
    for cn, node in sorted(defs_by_name.items()):
        if not (cfg_attrs := _class_init_concrete_param_backed_attrs(node)): continue
        for m in _class_methods(node):
            aliases = _aliases_to_self_attrs(m)
            missing: dict[tuple[str, str], set[str]] = defaultdict(set)
            builtins_used: dict[tuple[str, str], set[str]] = defaultdict(set)
            lines: dict[tuple[str, str], int] = {}
            for sub in _walk_nodes(m):
                if not isinstance(sub, ast.Call) or (largs := (lookup := BuiltinCall.decoded(sub)).attribute_lookup_arguments()) is None: continue
                recv, nnode = largs
                if (pfield := _constant_string(nnode)) is None: continue
                cattr = _self_attr_name(recv) if isinstance(recv, ast.Attribute) else aliases.get(recv.id) if isinstance(recv, ast.Name) else None
                if cattr is None or (ctype := cfg_attrs.get(cattr)) is None or (cnode := defs_by_name.get(ctype)) is None or (_method_named(cnode, '__getattr__') is not None): continue
                if (dfields := field_sets.get(ctype)) and pfield not in dfields:
                    key = (cattr, ctype)
                    missing[key].add(pfield)
                    builtins_used[key].add(lookup.builtin)
                    lines.setdefault(key, sub.lineno)
            for (cattr, ctype), mfields in sorted(missing.items()):
                if len(mfields) >= 2: candidates.append(ConcreteConfigFieldProbeCandidate(file_path=module.file_path, line=lines[cattr, ctype], class_name=cn, method_name=m.name, config_attr_name=cattr, config_type_name=ctype, missing_field_names=sorted_tuple(mfields), probe_builtin_names=sorted_tuple(builtins_used[cattr, ctype])))
    return sorted_tuple(candidates, key=lambda i: (i.file_path, i.line, i.class_name, i.method_name))

def _repeated_base_bundle_candidates(module: ParsedModule) -> tuple[RepeatedBaseBundleCandidate, ...]:
    grouped: dict[tuple[str, ...], list[ast.ClassDef]] = defaultdict(list)
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not end_line_numbers(node): continue
        bnames = tuple((bn for base in node.bases if (bn := ExpressionReference.decoded(base).terminal_name) is not None))
        for s in range(len(bnames)):
            for e in range(s + 3, len(bnames) + 1):
                if all((n == 'ABC' or n.endswith(_COMPOSABLE_BASE_NAME_SUFFIXES) for n in bnames[s:e])): grouped[bnames[s:e]].append(node)
    qualified = [(b, sorted_tuple(ns, key=lambda n: n.lineno)) for b, ns in grouped.items() if len(ns) >= 3]
    maximal: list[tuple[tuple[str, ...], tuple[ast.ClassDef, ...]]] = []
    for bundle, nodes in sorted(qualified, key=lambda i: (-len(i[1]), -len(i[0]), i[0])):
        cnames = {n.name for n in nodes}
        if any((cnames <= {n.name for n in ens} and len(bundle) <= len(eb) and any((eb[i:i + len(bundle)] == bundle for i in range(len(eb) - len(bundle) + 1))) for eb, ens in maximal)): continue
        maximal.append((bundle, nodes))
    return tuple((RepeatedBaseBundleCandidate(file_path=module.file_path, class_names=tuple((n.name for n in nodes)), line_numbers=tuple((n.lineno for n in nodes)), base_names=bundle, bundle_width=len(bundle), class_count=len(nodes), line_count=sum(((n.end_lineno or n.lineno) - n.lineno + 1 for n in nodes))) for bundle, nodes in maximal))

def _registered_surface_roots(node: ast.AST) -> tuple[str, tuple[str, ...]] | None:
    calls: list[ast.Call] = []

    def collect(cur: ast.AST) -> bool:
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Add): return collect(cur.left) and collect(cur.right)
        if not isinstance(cur, ast.Call): return False
        calls.append(cur)
        return True
    if not collect(node) or len(calls) < 2: return None
    accessors = tuple((a for c in calls if (a := attribute_call_match(c, owner_type=ast.Name, argument_count=0, allow_keywords=False)) is not None))
    anames = {a.attribute.attr for a in accessors}
    return (next(iter(anames)), sorted_tuple((a.owner.id for a in accessors))) if len(anames) == 1 else None

def _registered_union_surface_candidates(module: ParsedModule) -> tuple[RegisteredUnionSurfaceCandidate, ...]:
    defs = {n.name: n for n in module.module.body if isinstance(n, ast.ClassDef)}
    out: list[RegisteredUnionSurfaceCandidate] = []
    for node in (*(fn for _, fn in module.syntax_index.named_functions), *module.syntax_index.instances_of(ast.Assign)):
        owner_val: tuple[str, ast.AST, int] | None = None
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for stmt in statements_without_docstring(node.body):
                if isinstance(stmt, ast.For):
                    owner_val = (node.name, stmt.iter, stmt.lineno)
                    break
                if isinstance(stmt, ast.Assign):
                    owner_val = (node.name, stmt.value, stmt.lineno)
                    break
        elif isinstance(node, ast.Assign) and (tname := name_id(single_item(node.targets))) is not None: owner_val = (tname, node.value, node.lineno)
        if owner_val is None or (surface := _registered_surface_roots(owner_val[1])) is None: continue
        aname, rnames = surface
        if len(rnames) >= 2 and all(((rn := defs.get(r)) is not None and (m := _method_named(rn, aname)) is not None and _is_classmethod(m) for r in rnames)): out.append(RegisteredUnionSurfaceCandidate(file_path=module.file_path, line=owner_val[2], owner_name=owner_val[0], accessor_name=aname, root_names=rnames))
    return tuple(out)

def _annotation_union_members(node: ast.AST) -> tuple[ast.AST, ...]:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr): return (*_annotation_union_members(node.left), *_annotation_union_members(node.right))
    if isinstance(node, ast.Subscript) and _annotation_root_name(node.value) == 'Union' and isinstance(node.slice, (ast.Tuple, ast.List)): return tuple(node.slice.elts)
    return (node,)

def _concrete_type_union_contract_candidates_for_function(module: ParsedModule, fn_name: str, function: NamedFunctionNode, defs: dict[str, ast.ClassDef], ancestors: dict[str, tuple[str, ...]]) -> Iterable[ConcreteTypeUnionContractCandidate]:
    body_nodes = walk_function_body_nodes(statements_without_docstring(function.body))
    for arg in ParameterAnnotations.of((*function.args.posonlyargs, *function.args.args, *function.args.kwonlyargs)).annotated:
        if arg.arg in _IMPLICIT_METHOD_PARAMETER_NAMES: continue
        umembers = _annotation_union_members(arg.annotation)
        mnames = tuple((mn for m in umembers if isinstance(m, ast.Subscript) and TypeWrapper.CLASS_OBJECT.spelled_by(_annotation_root_name(m.value)) and ((mn := _annotation_root_name(m.slice)) is not None)))
        if len(mnames) != len(umembers) or len((mnames := tuple(dict.fromkeys(mnames)))) < 2 or any((m not in defs for m in mnames)): continue
        obs = sorted_tuple({n.func.attr for n in body_nodes if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and (n.func.value.id == arg.arg)})
        if not obs: continue
        common_bases = sorted_tuple((bn for bn in set.intersection(*(set(_declared_base_names(defs[m])) | set(ancestors[m]) for m in mnames)) - _CONCRETE_UNION_CONTRACT_IGNORED_BASE_NAMES if (bnode := defs.get(bn)) is not None and all((_method_named(bnode, a) is not None for a in obs))))
        if common_bases: suggested = common_bases[0]
        else:
            token_rows = tuple((CLASS_NAME_ALGEBRA.ordered_tokens(m) for m in mnames))
            pt: list[str] = []
            st: list[str] = []
            if all(token_rows):
                for col in zip(*token_rows, strict=False):
                    if len(set(col)) != 1: break
                    pt.append(col[0])
                for col in zip(*(tuple(reversed(r)) for r in token_rows), strict=False):
                    if len(set(col)) != 1: break
                    st.append(col[0])
            edge = (*pt, *reversed(st))
            base = ''.join((t.title() for t in edge)) if edge else f'{mnames[0]}Family'
            suffix = 'Factory' if any((a.startswith(_CONCRETE_UNION_FACTORY_ATTRIBUTE_PREFIXES) for a in obs)) else 'Contract'
            suggested = base if base.endswith(suffix) else f'{base}{suffix}'
        yield ConcreteTypeUnionContractCandidate(file_path=module.file_path, line=arg.node.lineno, function_name=fn_name, parameter_name=arg.arg, member_type_names=mnames, observed_attribute_names=obs, suggested_contract_name=suggested, common_base_names=common_bases)

def _concrete_type_union_contract_candidates(module: ParsedModule) -> tuple[ConcreteTypeUnionContractCandidate, ...]:
    defs = _module_class_defs_by_name(module)
    return _named_function_candidates(module, _concrete_type_union_contract_candidates_for_function, defs, _class_ancestor_name_map({cn: set(_declared_base_names(n)) for cn, n in defs.items()}), sort_key=lambda i: (i.file_path, i.line, i.function_name))

@dataclass(frozen=True)
class _MethodFamilyMethodGroupProfile(ResidueHookNamesCarrier):
    shared_statement_count: int
    varying_coordinates: tuple[CompactMethodSemanticCoordinate, ...]
    compression_certificate: CompressionCertificate

    @classmethod
    def from_class_methods(cls, method_name: str, class_methods: tuple[tuple[CompactIndexedClass, CompactClassMethod], ...]) -> _MethodFamilyMethodGroupProfile | None:
        if len(class_methods) < 2: return None
        methods = tuple((m for _, m in class_methods))
        scounts = {m.statement_count for m in methods}
        if len(scounts) != 1 or (shared := next(iter(scounts))) < 3: return None
        profiles = tuple((m.semantic_profile for m in methods))
        if len({p.skeleton for p in profiles}) != 1: return None
        grouped: dict[tuple[tuple[str, ...], CompactMethodSemanticCoordinateKind], set[str]] = defaultdict(set)
        reps: dict[tuple[tuple[str, ...], CompactMethodSemanticCoordinateKind], CompactMethodSemanticCoordinate] = {}
        for p in profiles:
            for coord in p.coordinates:
                key = (coord.path, coord.kind)
                grouped[key].add(coord.value)
                reps.setdefault(key, coord)
        varying = tuple((reps[k] for k, vals in sorted(grouped.items()) if len(vals) >= 2))
        if not varying or len(varying) > max(4, shared * 2): return None
        by_role: dict[MethodFamilyResidueRole, list[str]] = defaultdict(list)
        for idx, coord in enumerate(varying, start=1): by_role[coord.kind.residue_role].append(coord.kind.residue_name(method_name, idx))
        cvars = tuple(dict.fromkeys(by_role[MethodFamilyResidueRole.CLASS_VARIABLE]))
        phooks = tuple(dict.fromkeys(by_role[MethodFamilyResidueRole.PROPERTY_HOOK]))
        bhooks = tuple(dict.fromkeys(by_role[MethodFamilyResidueRole.BEHAVIOR_HOOK]))
        cert = ClassFamilyCompressionProfile.from_repeated_method_family(class_count=len({c.symbol for c, _ in class_methods}), shared_statement_count=shared, hook_count=len(phooks) + len(bhooks), classvar_count=len(cvars)).compression_certificate
        return cls(shared_statement_count=shared, varying_coordinates=varying, classvar_names=cvars, property_hook_names=phooks, behavior_hook_names=bhooks, compression_certificate=cert) if cert.pays_rent else None
_MethodFamilyPlanBaseline = declare_record('_MethodFamilyPlanBaseline', [('by_path', 'dict[str, CompactModuleClassProjection]'), ('methods_by_class', 'dict[str, dict[str, CompactClassMethod]]'), ('class_symbols_by_base', 'dict[tuple[str, str], tuple[str, ...]]'), ('plans_by_base', 'dict[tuple[str, str], tuple[_MethodFamilyMethodPlan, ...]]'), ('all_plans', 'tuple[_MethodFamilyMethodPlan, ...]')])

@ScanCache.cached
def _base_method_family_plan_slot() -> list[_MethodFamilyPlanBaseline | None]:
    return [None]

@dataclass(frozen=True)
class _MethodFamilyMethodPlan:
    base_name: str
    class_names: tuple[str, ...]
    file_paths: tuple[str, ...]
    base_symbol: str
    method_name: str
    profile: _MethodFamilyMethodGroupProfile
    line_numbers: tuple[int, ...]
    line_count: int
    residue_kinds = CollectionAttributeProjection('profile.varying_coordinates', 'kind')

    @classmethod
    def from_class_methods(cls, base_symbol: str, base_name: str, method_name: str, class_methods: tuple[tuple[CompactIndexedClass, CompactClassMethod], ...]) -> _MethodFamilyMethodPlan | None:
        if (profile := _MethodFamilyMethodGroupProfile.from_class_methods(method_name, class_methods)) is None: return None
        return cls(base_symbol=base_symbol, base_name=base_name, method_name=method_name, profile=profile, class_names=tuple((c.simple_name for c, _ in class_methods)), file_paths=tuple((c.file_path for c, _ in class_methods)), line_numbers=tuple((m.line for _, m in class_methods)), line_count=sum((m.line_count for _, m in class_methods)))

    def is_more_specific_than(self, incumbent: _MethodFamilyMethodPlan, class_index: CompactClassFamilyIndex) -> bool:
        return incumbent.base_symbol in class_index.ancestor_symbols(self.base_symbol)

    @classmethod
    def most_specific(cls, method_plans: Iterable[_MethodFamilyMethodPlan], class_index: CompactClassFamilyIndex) -> tuple[_MethodFamilyMethodPlan, ...]:
        by_key: dict[tuple[str, tuple[str, ...]], list[_MethodFamilyMethodPlan]] = defaultdict(list)
        for plan in method_plans:
            key = (plan.method_name, plan.class_names)
            incumbents = by_key[key]
            if any((inc.base_symbol == plan.base_symbol or inc.is_more_specific_than(plan, class_index) for inc in incumbents)): continue
            by_key[key] = [inc for inc in incumbents if not plan.is_more_specific_than(inc, class_index)] + [plan]
        return tuple((p for grp in by_key.values() for p in grp))

    @staticmethod
    def _classes_by_base(class_index: CompactClassFamilyIndex) -> dict[tuple[str, str], list[CompactIndexedClass]]:
        by_base = {(bsym, base.simple_name): [c for dsym in dsyms if (c := class_index.class_for(dsym)) is not None] for bsym, dsyms in class_index.descendants_by_symbol.items() if (base := class_index.class_for(bsym)) is not None and ClassSymbolResolutionAuthority.establishes_nominal_family(base.simple_name)}
        for c in class_index.classes_by_symbol.values():
            resolved = {b.simple_name for bs in c.resolved_base_symbols if (b := class_index.class_for(bs)) is not None}
            for bref in c.base_references:
                if ClassSymbolResolutionAuthority.establishes_nominal_family(bref.qualified_name) and bref.simple_name not in resolved: by_base.setdefault((bref.qualified_name, bref.simple_name), []).append(c)
        return by_base

    @classmethod
    def _plans_for_classes(cls, base_symbol: str, base_name: str, indexed_classes: list[CompactIndexedClass], methods_by_class: dict[str, dict[str, CompactClassMethod]]) -> list[_MethodFamilyMethodPlan]:
        by_mname: dict[str, list[tuple[CompactIndexedClass, CompactClassMethod]]] = defaultdict(list)
        for ic in indexed_classes:
            for mname, m in methods_by_class.get(ic.symbol, {}).items(): by_mname[mname].append((ic, m))
        return [p for mname in sorted(by_mname) if (p := cls.from_class_methods(base_symbol, base_name, mname, tuple(by_mname[mname]))) is not None]

    @classmethod
    def from_projections(cls, projections: Sequence[CompactModuleClassProjection], class_index: CompactClassFamilyIndex) -> tuple[_MethodFamilyMethodPlan, ...]:
        base = _base_method_family_plan_slot()[0] if ScanCache.active() is not None else None
        if base is not None and len(projections) == len(base.by_path):
            changed = [p for p in projections if (old_p := base.by_path.get(p.file_path)) is None or (old_p is not p and old_p != p)]
            if not changed: return base.all_plans
            if len(changed) <= 64:
                methods_by_class = dict(base.methods_by_class)
                dirty: set[str] = set()
                for p in changed:
                    old_p = base.by_path.get(p.file_path)
                    old_c = {c.symbol: c for c in old_p.classes} if old_p is not None else {}
                    new_c = {c.symbol: c for c in p.classes}
                    dirty.update((sym for sym in old_c.keys() | new_c.keys() if old_c.get(sym) != new_c.get(sym)))
                    old_m: dict[str, dict[str, CompactClassMethod]] = defaultdict(dict)
                    if old_p is not None:
                        for m in old_p.class_methods: old_m[m.class_symbol][m.method_name] = m
                    new_m: dict[str, dict[str, CompactClassMethod]] = defaultdict(dict)
                    for m in p.class_methods: new_m[m.class_symbol][m.method_name] = m
                    for sym in old_m.keys() | new_m.keys():
                        if old_m.get(sym) != (nm := new_m.get(sym)):
                            dirty.add(sym)
                            if nm: methods_by_class[sym] = nm
                            else: methods_by_class.pop(sym, None)
                plans: list[_MethodFamilyMethodPlan] = []
                for (bsym, bname), iclasses in cls._classes_by_base(class_index).items():
                    if len(iclasses) < 2: continue
                    bkey = (bsym, bname)
                    cur_syms = tuple((c.symbol for c in iclasses))
                    if base.class_symbols_by_base.get(bkey) == cur_syms and all((sym not in dirty for sym in cur_syms)): plans.extend(base.plans_by_base.get(bkey, ()))
                    else: plans.extend(cls._plans_for_classes(bsym, bname, iclasses, methods_by_class))
                return cls.most_specific(plans, class_index)
        methods_by_class = defaultdict(dict)
        for proj in projections:
            for m in proj.class_methods: methods_by_class[m.class_symbol][m.method_name] = m
        record_baseline = ScanCache.active() is not None and base is None and (len(projections) >= 20)
        class_symbols_by_base: dict[tuple[str, str], tuple[str, ...]] = {}
        plans_by_base: dict[tuple[str, str], tuple[_MethodFamilyMethodPlan, ...]] = {}
        plans = []
        for (bsym, bname), iclasses in cls._classes_by_base(class_index).items():
            if len(iclasses) < 2: continue
            bplans = cls._plans_for_classes(bsym, bname, iclasses, methods_by_class)
            plans.extend(bplans)
            if record_baseline:
                bkey = (bsym, bname)
                class_symbols_by_base[bkey] = tuple((c.symbol for c in iclasses))
                if bplans: plans_by_base[bkey] = tuple(bplans)
        result = cls.most_specific(plans, class_index)
        if record_baseline and (slot := _base_method_family_plan_slot())[0] is None: slot[0] = _MethodFamilyPlanBaseline(by_path={p.file_path: p for p in projections}, methods_by_class=dict(methods_by_class), class_symbols_by_base=class_symbols_by_base, plans_by_base=plans_by_base, all_plans=result)
        return result

    def semantic_overlap_candidate(self, family: _MethodFamilyEvidence) -> SemanticOverlapMethodCandidate:
        return SemanticOverlapMethodCandidate(file_path=self.file_paths[0], line=min(self.line_numbers), base_name=self.base_name, method_name=self.method_name, class_names=self.class_names, file_paths=self.file_paths, line_numbers=self.line_numbers, shared_statement_count=self.profile.shared_statement_count, varying_coordinate_count=len(self.profile.varying_coordinates), classvar_names=self.profile.classvar_names, property_hook_names=self.profile.property_hook_names, behavior_hook_names=self.profile.behavior_hook_names, family_method_names=family.method_names, leaf_residue_names=family.leaf_residue_names, residue_declaration_count=family.residue_declaration_count, shared_to_residue_ratio=family.shared_to_residue_ratio, strict_subset_family_specs=family.strict_subset_family_specs, partial_overlap_family_specs=family.partial_overlap_family_specs, lattice_node_count=family.lattice_node_count, lattice_edge_count=family.lattice_edge_count, line_count=self.line_count, compression_certificate=self.profile.compression_certificate)

class _MethodPlanEvidenceABC(ABC):

    @property
    @abstractmethod
    def method_plans(self) -> tuple[_MethodFamilyMethodPlan, ...]:
        raise NotImplementedError

    @cached_property
    def method_names(self) -> tuple[str, ...]:
        return sorted_tuple((p.method_name for p in self.method_plans))

    @cached_property
    def classvar_names(self) -> tuple[str, ...]:
        return sorted_tuple((n for p in self.method_plans for n in p.profile.classvar_names))

    @cached_property
    def property_hook_names(self) -> tuple[str, ...]:
        return sorted_tuple((n for p in self.method_plans for n in p.profile.property_hook_names))

    @cached_property
    def behavior_hook_names(self) -> tuple[str, ...]:
        return sorted_tuple((n for p in self.method_plans for n in p.profile.behavior_hook_names))

    @cached_property
    def leaf_residue_names(self) -> tuple[str, ...]:
        return sorted_tuple((*self.classvar_names, *self.property_hook_names, *self.behavior_hook_names))

    @cached_property
    def residue_declaration_count(self) -> int:
        return sum((len(p.class_names) * (len(p.profile.classvar_names) + len(p.profile.property_hook_names) + len(p.profile.behavior_hook_names)) for p in self.method_plans))

    @cached_property
    def shared_statement_count(self) -> int:
        return sum((p.profile.shared_statement_count for p in self.method_plans))

    @cached_property
    def file_paths(self) -> tuple[str, ...]:
        return tuple((fp for p in self.method_plans for fp in p.file_paths))

    @cached_property
    def line_numbers(self) -> tuple[int, ...]:
        return tuple((ln for p in self.method_plans for ln in p.line_numbers))

    @cached_property
    def method_symbols(self) -> tuple[str, ...]:
        return tuple((f'{cn}.{p.method_name}' for p in self.method_plans for cn in p.class_names))

    @cached_property
    def line_count(self) -> int:
        return sum((p.line_count for p in self.method_plans))

@dataclass(frozen=True)
class _MethodFamilyEvidence(_MethodPlanEvidenceABC):
    _method_plans: tuple[_MethodFamilyMethodPlan, ...]
    strict_subset_family_specs: tuple[str, ...]
    partial_overlap_family_specs: tuple[str, ...]
    lattice_node_count: int
    lattice_edge_count: int
    method_plans = AliasProperty[tuple[_MethodFamilyMethodPlan, ...]]('_method_plans')

    @property
    def base_symbol(self) -> str:
        return self.method_plans[0].base_symbol

    @property
    def base_name(self) -> str:
        return self.method_plans[0].base_name

    @property
    def class_names(self) -> tuple[str, ...]:
        return self.method_plans[0].class_names

    @cached_property
    def shared_to_residue_ratio(self) -> float:
        return self.shared_statement_count / max(self.residue_declaration_count, 1)

    def semantic_overlap_candidates(self) -> tuple[SemanticOverlapMethodCandidate, ...]:
        return tuple((p.semantic_overlap_candidate(self) for p in self.method_plans))

    @property
    def group_spec(self) -> str:
        return f"{'+'.join(self.method_names)}[{','.join(self.class_names)}]"

    def family_candidate(self) -> SemanticOverlapMethodFamilyCandidate | None:
        if len(self.method_plans) < 2: return None
        rnames = self.leaf_residue_names
        cert = CompressionCertificate.from_object_family(manual_object_count=sum((len(self.class_names) * p.profile.shared_statement_count for p in self.method_plans)), replacement_shape=ObjectFamilyShape(shared_objects=('abc_base', 'family_template'), per_axis_objects=('residue_declaration',)), semantic_axes=(*self.class_names, *rnames), residual_object_count=len(self.class_names) * len(rnames), provenance_object_count=1, independent_source_count=len(set(self.method_plans[0].file_paths)))
        if not cert.pays_rent: return None
        return SemanticOverlapMethodFamilyCandidate(file_path=self.file_paths[0], line=min(self.line_numbers), base_name=self.base_name, class_names=self.class_names, method_names=self.method_names, file_paths=self.file_paths, line_numbers=self.line_numbers, method_symbols=self.method_symbols, shared_statement_count=self.shared_statement_count, residue_declaration_count=self.residue_declaration_count, classvar_names=self.classvar_names, property_hook_names=self.property_hook_names, behavior_hook_names=self.behavior_hook_names, leaf_residue_names=rnames, shared_to_residue_ratio=self.shared_to_residue_ratio, strict_subset_family_specs=self.strict_subset_family_specs, partial_overlap_family_specs=self.partial_overlap_family_specs, lattice_node_count=self.lattice_node_count, lattice_edge_count=self.lattice_edge_count, line_count=self.line_count, compression_certificate=cert)

    def residue_axis_candidate(self) -> SemanticOverlapResidueAxisCandidate | None:
        if len(self.method_plans) < 2 or len((sigs := {p.residue_kinds for p in self.method_plans})) != 1 or (not (rkinds := next(iter(sigs)))): return None
        axis_names = tuple((f'{i}:{rk}' for i, rk in enumerate(rkinds)))
        cert = factorization_axis_catalog_certificate((FactorizationRow.from_mapping(p.method_name, dict(zip(axis_names, rkinds)), source_name='|'.join(sorted_tuple(frozenset(p.file_paths)))) for p in self.method_plans), shared_objects=('residue_axis_catalog',), per_axis_objects=('residue_axis_row',))
        if not cert.pays_rent: return None
        return SemanticOverlapResidueAxisCandidate(file_path=self.file_paths[0], line=min(self.line_numbers), base_name=self.base_name, class_names=self.class_names, method_names=self.method_names, residue_kinds=rkinds, file_paths=self.file_paths, line_numbers=self.line_numbers, method_symbols=self.method_symbols, residue_site_count=len(self.method_plans) * len(rkinds), line_count=self.line_count, compression_certificate=cert)

    @staticmethod
    def _member_spec(method_name: str, class_names: tuple[str, ...]) -> str:
        return f"{method_name}[{','.join(class_names)}]"

    @classmethod
    def from_method_plans(cls, method_plans: tuple[_MethodFamilyMethodPlan, ...]) -> tuple[_MethodFamilyEvidence, ...]:
        exact_groups: dict[tuple[str, tuple[str, ...]], list[_MethodFamilyMethodPlan]] = defaultdict(list)
        by_base: dict[str, list[_MethodFamilyMethodPlan]] = defaultdict(list)
        subset_rows: dict[tuple[str, tuple[str, ...]], set[tuple[str, tuple[str, ...]]]] = defaultdict(set)
        overlaps: dict[tuple[str, tuple[str, ...]], set[str]] = defaultdict(set)
        nodes: dict[tuple[str, tuple[str, ...]], set[tuple[str, ...]]] = defaultdict(set)
        edges: dict[tuple[str, tuple[str, ...]], set[tuple[tuple[str, ...], tuple[str, ...]]]] = defaultdict(set)
        for p in method_plans:
            fk = (p.base_symbol, p.class_names)
            nodes[fk].add(sorted_tuple(set(p.class_names)))
            exact_groups[fk].append(p)
            by_base[p.base_symbol].append(p)
        for p in method_plans:
            fk = (p.base_symbol, p.class_names)
            fcls = set(p.class_names)
            fcnames = sorted_tuple(fcls)
            for other in by_base[p.base_symbol]:
                ocls = set(other.class_names)
                if ocls == fcls or not (inter := (fcls & ocls)): continue
                ocnames, icnames = (sorted_tuple(ocls), sorted_tuple(inter))
                nodes[fk].update((ocnames, icnames))
                if icnames != fcnames: edges[fk].add((icnames, fcnames))
                if icnames != ocnames: edges[fk].add((icnames, ocnames))
                if ocls < fcls: subset_rows[fk].add((other.method_name, ocnames))
                elif not fcls < ocls: overlaps[fk].add(cls._member_spec(other.method_name, ocnames))
        result: list[_MethodFamilyEvidence] = []
        for fk, group in exact_groups.items():
            srows = tuple(subset_rows[fk])
            nonorth: set[tuple[str, tuple[str, ...]]] = set()
            for i, lr in enumerate(srows):
                lc = set(lr[1])
                for rr in srows[i + 1:]:
                    rc = set(rr[1])
                    if lc & rc and (not lc < rc) and (not rc < lc): nonorth.update((lr, rr))
            sub_specs = sorted_tuple({cls._member_spec(m, c) for m, c in subset_rows[fk] - nonorth})
            ov_specs = sorted_tuple(overlaps[fk] | {cls._member_spec(m, c) for m, c in nonorth})
            result.append(cls(_method_plans=tuple(group), strict_subset_family_specs=sub_specs, partial_overlap_family_specs=ov_specs, lattice_node_count=len(nodes[fk]), lattice_edge_count=len(edges[fk])))
        return tuple(result)

@dataclass(frozen=True)
class _MethodFamilyBaseEvidence(_MethodPlanEvidenceABC):
    base_symbol: str
    families: tuple[_MethodFamilyEvidence, ...]

    @cached_property
    def method_plans(self) -> tuple[_MethodFamilyMethodPlan, ...]:
        return tuple((p for f in self.families for p in f.method_plans))

    def candidate(self) -> OverlappingInheritanceFamiliesCandidate | None:
        if len(self.families) < 2: return None
        csets = tuple((frozenset(f.class_names) for f in self.families))
        if not any((lc & rc and lc != rc for i, lc in enumerate(csets) for rc in csets[i + 1:])): return None
        cert = CompressionCertificate.from_object_family(manual_object_count=sum((len(p.class_names) * p.profile.shared_statement_count for p in self.method_plans)), replacement_shape=ObjectFamilyShape(shared_objects=('inheritance_lattice', 'abc_base'), per_axis_objects=('residue_declaration',)), semantic_axes=(*(p.method_name for p in self.method_plans), *(f.group_spec for f in self.families)), residual_object_count=self.residue_declaration_count, provenance_object_count=len(self.families), independent_source_count=len({cn for p in self.method_plans for cn in p.class_names}))
        if not cert.pays_rent: return None
        edges: set[tuple[tuple[str, ...], tuple[str, ...]]] = set()
        for i, lc in enumerate(csets):
            for rc in csets[i + 1:]:
                if not (inter := (lc & rc)): continue
                inames = sorted_tuple(inter)
                for cs in (lc, rc):
                    if inames != (cnames := sorted_tuple(cs)): edges.add((inames, cnames))
        lnodes = {f.class_names for f in self.families} | {sorted_tuple(set(l.class_names) & set(r.class_names)) for l in self.families for r in self.families if set(l.class_names) & set(r.class_names)}
        return OverlappingInheritanceFamiliesCandidate(file_path=self.file_paths[0], line=min(self.line_numbers), base_name=self.families[0].base_name, class_names=sorted_tuple({cn for p in self.method_plans for cn in p.class_names}), method_names=self.method_names, family_specs=tuple((f.group_spec for f in self.families)), strict_subset_family_specs=sorted_tuple((s for f in self.families for s in f.strict_subset_family_specs)), partial_overlap_family_specs=sorted_tuple((s for f in self.families for s in f.partial_overlap_family_specs)), file_paths=self.file_paths, line_numbers=self.line_numbers, method_symbols=self.method_symbols, shared_statement_count=self.shared_statement_count, residue_declaration_count=self.residue_declaration_count, leaf_residue_names=self.leaf_residue_names, lattice_node_count=len(lnodes), lattice_edge_count=len(edges), line_count=self.line_count, compression_certificate=cert)

@dataclass(frozen=True)
class CompactMethodFamilyContext:
    _by_type: dict[type[object], tuple[object, ...]]

    def candidates_for(self, candidate_type: type[MethodFamilyCandidateItemT]) -> tuple[MethodFamilyCandidateItemT, ...]:
        if candidate_type not in self._by_type: raise TypeError(f'{type(self).__name__} declares 0 candidate families for {candidate_type.__module__}.{candidate_type.__qualname__}')
        return cast(tuple[MethodFamilyCandidateItemT, ...], self._by_type[candidate_type])

    @classmethod
    def from_projections(cls, projections: Sequence[CompactModuleClassProjection], *, class_index: CompactClassFamilyIndex | None=None) -> CompactMethodFamilyContext:
        if class_index is None: class_index = build_compact_class_family_index(projections)
        families = _MethodFamilyEvidence.from_method_plans(_MethodFamilyMethodPlan.from_projections(projections, class_index))
        method_by_key: dict[tuple[str, str, tuple[str, ...]], SemanticOverlapMethodCandidate] = {}
        for fam in families:
            for c in fam.semantic_overlap_candidates(): method_by_key.setdefault((fam.base_symbol, c.method_name, c.class_names), c)
        exact_promo = ExactLeafMethodAncestorPromotionComponentBuilder.from_projections(projections, class_index=class_index)
        by_base: dict[str, list[_MethodFamilyEvidence]] = defaultdict(list)
        for fam in families: by_base[fam.base_symbol].append(fam)
        return cls({ExactMethodRoleComponent: ExactMethodRoleComponentBuilder(exact_promo).proven_components, ExactLeafMethodAncestorPromotionComponent: exact_promo.proven_components, SemanticOverlapMethodCandidate: sorted_tuple(method_by_key.values(), key=lambda c: (c.file_path, c.line, c.base_name, c.method_name)), SemanticOverlapMethodFamilyCandidate: sorted_tuple((c for f in families if (c := f.family_candidate()) is not None), key=lambda c: (c.file_path, c.line, c.base_name, c.method_names)), OverlappingInheritanceFamiliesCandidate: sorted_tuple((c for bs, fs in by_base.items() if (c := _MethodFamilyBaseEvidence(bs, tuple(fs)).candidate()) is not None), key=lambda c: (c.file_path, c.line, c.base_name)), SemanticOverlapResidueAxisCandidate: sorted_tuple((c for f in families if (c := f.residue_axis_candidate()) is not None), key=lambda c: (c.file_path, c.line, c.base_name, c.method_names))})

def _pipeline_stage(stmt: ast.stmt) -> PipelineAssemblyStage | None:
    if (assign := as_ast(stmt, ast.Assign)) is not None:
        call = as_ast(assign.value, ast.Call)
        target = single_assign_target(assign)
        arity = 1 if isinstance(target, ast.Name) else len(target.elts) if isinstance(target, (ast.Tuple, ast.List)) and target.elts and all((isinstance(i, ast.Name) for i in target.elts)) else None
        if call is None or arity is None: return None
        kind = _PIPELINE_ASSIGN_STAGE
    elif (call := return_call(stmt)) is not None: kind, arity = (_PIPELINE_RETURN_STAGE, 0)
    else: return None
    if (callee := ExpressionReference.decoded(call.func).terminal_name) is None: return None
    knames = CallKeywords.of(call.keywords).names
    return PipelineAssemblyStage(kind=kind, callee_name=callee, output_arity=arity, arg_count=len(call.args) + len(knames), keyword_names=knames)

def _pipeline_body_stages(fn: NamedFunctionNode) -> tuple[PipelineAssemblyStage, ...] | None:
    body = list(fn.body[1:]) if fn.body and is_docstring_statement(fn.body[0]) else list(fn.body)
    if len(body) < 2: return None
    stages: list[PipelineAssemblyStage] = []
    for stmt in body:
        if (st := _pipeline_stage(stmt)) is None: return None
        stages.append(st)
    return tuple(stages) if stages and stages[-1].kind == _PIPELINE_RETURN_STAGE else None

def _static_typed_observation_detector_candidates(module: ParsedModule) -> tuple[StaticTypedObservationDetectorCandidate, ...]:
    candidates: list[StaticTypedObservationDetectorCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or not (end_lines := end_line_numbers(node)) or (not _STATIC_OBSERVATION_DETECTOR_BASE_NAMES & set(_declared_base_names(node))): continue
        if (ev_m := _method_named(node, '_module_evidence')) is None or any((isinstance(ch, _STATIC_OBSERVATION_CONTROL_FLOW_NODES) for ch in _walk_nodes(ev_m))): continue
        calls = [(fn, on) for ch in _walk_nodes(ev_m) if isinstance(ch, ast.Call) and name_id(ch.func) == '_collect_typed_family_items' and (len(ch.args) >= 3) and (name_id(ch.args[0]) == 'module') if (fn := name_id(ch.args[1])) is not None and (on := name_id(ch.args[2])) is not None]
        if (col := single_item(tuple(calls))) is None: continue
        if not any((isinstance(ch, ast.Call) and name_id(ch.func) == 'SourceLocation' and (len(ch.args) >= 3) and all((isinstance(a, ast.Attribute) and a.attr == exp for a, exp in zip(ch.args[:3], ('file_path', 'line', 'symbol')))) for ch in _walk_nodes(ev_m))): continue
        if (min_m := _method_named(node, '_minimum_evidence')) is None: min_ev: int | None = 1
        else:
            ret = single_item(tuple((ch for ch in _walk_nodes(min_m) if isinstance(ch, ast.Return))))
            val = constant_value(ret.value) if ret is not None else None
            min_ev = val if isinstance(val, int) and (not isinstance(val, bool)) else None
        sum_m = _method_named(node, '_summary')
        sum_ret = single_item(tuple((ch for ch in _walk_nodes(sum_m) if isinstance(ch, ast.Return)))) if sum_m is not None else None
        sum_expr = module.source_segments.segment_for_node(sum_ret.value) or ast.unparse(sum_ret.value) if sum_ret is not None and sum_ret.value is not None else None
        if min_ev is not None and sum_expr is not None: candidates.append(StaticTypedObservationDetectorCandidate(file_path=module.file_path, line=node.lineno, class_name=node.name, observation_family_name=col[0], observation_type_name=col[1], minimum_evidence_count=min_ev, summary_expression=sum_expr, line_count=end_lines[0] - node.lineno + 1))
    return tuple(candidates)

def _typed_candidate_cast_boilerplate_candidates(module: ParsedModule) -> tuple[TypedCandidateCastBoilerplateCandidate, ...]:
    candidates: list[TypedCandidateCastBoilerplateCandidate] = []
    for node in module.module.body:
        if not isinstance(node, ast.ClassDef) or (base_name := _concrete_candidate_detector_base_name(module, node)) is None: continue
        for stmt in node.body:
            if not isinstance(stmt, ast.FunctionDef) or stmt.name != '_finding_for_candidate' or variadic_parameters(stmt.args): continue
            pnames = tuple((a.arg for a in (*stmt.args.posonlyargs, *stmt.args.args) if a.arg not in _IMPLICIT_METHOD_PARAMETER_NAMES))
            if len(pnames) != 1: continue
            pname = pnames[0]
            body = statements_without_docstring(stmt.body)
            assign = as_ast(single_item(body[:1]), ast.Assign)
            ca = named_call_assignment(assign) if assign is not None else None
            if ca is None or ExpressionReference.decoded(ca.call.func).terminal_name != 'cast' or len(ca.call.args) != 2 or (name_id(ca.call.args[1]) != pname): continue
            if not any((isinstance(n, ast.Name) and n.id == pname for s in body[1:] for n in _walk_nodes(s))): candidates.append(TypedCandidateCastBoilerplateCandidate(file_path=module.file_path, line=stmt.lineno, class_name=node.name, method_name=stmt.name, parameter_name=pname, local_name=ca.target_name, candidate_type_name=ast.unparse(ca.call.args[0]), detector_base_name=base_name))
    return tuple(candidates)

def _finding_spec_build_boilerplate_class_candidates(module: ParsedModule, node: ast.ClassDef) -> tuple[ClassMethodLineWitnessCandidate, ...]:
    if not any((isinstance(s, ast.Assign) and any((name_id(t) == 'detector_id' for t in s.targets)) for s in node.body)): return ()
    out: list[ClassMethodLineWitnessCandidate] = []
    for stmt in node.body:
        if not isinstance(stmt, ast.FunctionDef): continue
        for ch in _walk_nodes(stmt):
            if isinstance(ch, ast.Call) and ch.args and isinstance(ch.func, ast.Attribute) and (ch.func.attr == 'build') and isinstance(ch.func.value, ast.Attribute) and (ch.func.value.attr == 'finding_spec') and (name_id(ch.func.value.value) == 'self') and isinstance(ch.args[0], ast.Attribute) and (ch.args[0].attr == 'detector_id') and (name_id(ch.args[0].value) == 'self'): out.append(ClassMethodLineWitnessCandidate(file_path=module.file_path, line=ch.lineno, class_name=node.name, method_name=stmt.name))
    return tuple(out)

def _finding_spec_build_boilerplate_candidates(module: ParsedModule) -> tuple[ClassMethodLineWitnessCandidate, ...]:
    return _ast_node_candidates(module, ast.ClassDef, _finding_spec_build_boilerplate_class_candidates)

def _enum_metadata_table_candidates(module: ParsedModule) -> tuple[EnumMetadataTableCandidate, ...]:
    tables: dict[str, tuple[str, int]] = {}
    for stmt in module.module.body:
        b = named_value_binding(stmt)
        val = as_ast(b.value if b is not None else None, ast.Dict)
        if b is None or val is None: continue
        ekeys = tuple((k.value.id for k in val.keys if isinstance(k, ast.Attribute) and isinstance(k.value, ast.Name)))
        if len(ekeys) == len(val.keys) and len((enames := set(ekeys))) == 1: tables[b.name] = (next(iter(enames)), len(val.keys))
    candidates: list[EnumMetadataTableCandidate] = []
    for stmt in module.module.body:
        if not isinstance(stmt, ast.ClassDef): continue
        prop_tables: dict[str, list[str]] = defaultdict(list)
        for item in stmt.body:
            if not isinstance(item, ast.FunctionDef) or not any((name_id(d) == 'property' for d in item.decorator_list)): continue
            ret = single_return_value(statements_without_docstring(item.body))
            lookup = as_ast(ret.value if isinstance(ret, ast.Attribute) else ret, ast.Subscript)
            if lookup is not None and name_id(lookup.slice) == 'self' and ((tname := name_id(lookup.value)) is not None): prop_tables[tname].append(item.name)
        for tname, pnames in prop_tables.items():
            ename, count = tables.get(tname, (None, 0))
            if ename == stmt.name: candidates.append(EnumMetadataTableCandidate(file_path=module.file_path, line=stmt.lineno, class_name=stmt.name, table_name=tname, property_names=tuple(pnames), case_count=count))
    return tuple(candidates)

def _numeric_subscript_path(node: ast.AST) -> tuple[str, tuple[int, ...]] | None:
    idxs: list[int] = []
    cur = node
    while isinstance(cur, ast.Subscript):
        if not isinstance(cur.slice, ast.Constant) or not isinstance(cur.slice.value, int): return None
        idxs.append(cur.slice.value)
        cur = cur.value
    return None if (rname := name_id(cur)) is None else (rname, tuple(reversed(idxs)))

def for_function(module: ParsedModule, qualname: str, function: NamedFunctionNode) -> tuple[TupleIndexSemanticOpacityCandidate, ...]:
    nodes = walk_function_body_nodes(function.body)
    ccalls = sorted_tuple({cn for n in nodes if isinstance(n, ast.Call) if (cn := ExpressionReference.decoded(n.func).terminal_name) in carrier_calls})
    ipaths = sorted_tuple({f"{root}[{']['.join((str(i) for i in idxs))}]" for n in nodes if isinstance(n, ast.Subscript) and (path := _numeric_subscript_path(n)) is not None for root, idxs in (path,) if root not in excluded_root_names and (len(idxs) >= 2 or root in pair_root_names)})
    if ccalls and ipaths: return (TupleIndexSemanticOpacityCandidate(file_path=module.file_path, line=function.lineno, function_name=qualname, index_expressions=ipaths, nested_index_count=len(ipaths), carrier_call_names=ccalls),)
    return ()

def tuple_index_semantic_opacity_candidate_collector_collect(module: ParsedModule) -> tuple[TupleIndexSemanticOpacityCandidate, ...]:
    return _named_function_candidates(module, for_function, sort_key=lambda c: (c.file_path, c.line, c.function_name))

def collect_source(module: SourceModule, syntax_index: NativePythonSyntaxIndex, config: DetectorConfig) -> tuple[TupleIndexSemanticOpacityCandidate, ...] | None:
    return None if any((tok in module.source for tok in carrier_calls)) and re.search('\\[[^\\]]*\\d[^\\]]*\\]', module.source) is not None else ()

def _dataclass_config_field_names(node: ast.ClassDef) -> tuple[str, ...]:
    if not any((name_id(d) == 'dataclass' or (isinstance(d, ast.Call) and name_id(d.func) == 'dataclass') for d in node.decorator_list)): return ()
    return tuple((s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)))

def _from_namespace_keyword_names(node: ast.ClassDef) -> tuple[int, tuple[str, ...]] | None:
    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == 'from_namespace':
            for call in _walk_nodes(stmt):
                if isinstance(call, ast.Call) and name_id(call.func) == 'cls' and (knames := CallKeywords.of(call.keywords).names): return (stmt.lineno, knames)
    return None

def _argument_spec_field_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call) or not (name_id(node.func) or '').endswith('ArgumentSpec'): return None
    kws = {kw.arg: kw.value for kw in node.keywords}
    flags = as_ast(kws.get('flags'), ast.Tuple)
    if flags is None or not flags.elts: return None
    first_flag = constant_value(flags.elts[0])
    if not isinstance(first_flag, str) or not first_flag.startswith('--'): return None
    dest = constant_value(kws.get('dest'))
    return dest if isinstance(dest, str) else first_flag.removeprefix('--').replace('-', '_')

def _cli_argument_spec_fields(module: ParsedModule) -> tuple[tuple[str, int, tuple[str, ...]], ...]:
    return tuple(((b.name, b.line, fnames) for stmt in module.module.body if (b := named_value_binding(stmt)) is not None and isinstance(b.value, ast.Tuple) if (fnames := tuple((fn for el in b.value.elts if (fn := _argument_spec_field_name(el)) is not None)))))

def _repeated_result_assembly_pipeline_candidates(module: ParsedModule, config: DetectorConfig) -> tuple[RepeatedResultAssemblyPipelineCandidate, ...]:
    fns = sorted_tuple((ResultAssemblyPipelineFunction(file_path=module.file_path, qualname=q, lineno=fn.lineno, stages=st) for q, fn in module.syntax_index.named_functions if (st := _pipeline_body_stages(fn)) is not None), key=lambda i: (i.lineno, i.qualname))
    if len(fns) < 2: return ()
    grouped: dict[tuple[tuple[object, ...], ...], tuple[tuple[PipelineAssemblyStage, ...], set[ResultAssemblyPipelineFunction]]] = {}
    for left, right in combinations(fns, 2):
        tail: list[PipelineAssemblyStage] = []
        li, ri = (len(left.stages) - 1, len(right.stages) - 1)
        while li >= 0 and ri >= 0 and (left.stages[li].shape_key == right.stages[ri].shape_key):
            tail.append(left.stages[li])
            li -= 1
            ri -= 1
        shared = tuple(reversed(tail))
        if len(shared) < config.min_shared_pipeline_stages or len(shared) >= len(left.stages) or len(shared) >= len(right.stages) or (shared[-1].kind != _PIPELINE_RETURN_STAGE) or (len({s.callee_name for s in shared}) < config.min_shared_pipeline_stages - 1): continue
        key = tuple((s.shape_key for s in shared))
        grouped.setdefault(key, (shared, set()))[1].update((left, right))
    cands = [RepeatedResultAssemblyPipelineCandidate(file_path=module.file_path, shared_tail=st, functions=sorted_tuple(g, key=lambda i: (i.lineno, i.qualname))) for st, g in grouped.values() if len(g) >= 2]
    filtered: list[RepeatedResultAssemblyPipelineCandidate] = []
    for cand in sorted(cands, key=lambda i: (-len(i.shared_tail), -len(i.functions), i.functions[0].qualname)):
        fnames = tuple((f.qualname for f in cand.functions))
        if not any((len(e.shared_tail) >= len(cand.shared_tail) and fnames == tuple((f.qualname for f in e.functions)) for e in filtered)): filtered.append(cand)
    return tuple(filtered)

def _schema_accessor_fetch_call(value: ast.AST) -> tuple[str, str, str] | None:
    if not isinstance(value, ast.Call) or len(value.args) != 1 or value.keywords: return None
    if not isinstance(value.func, ast.Attribute) or not isinstance(value.func.value, ast.Name) or value.func.value.id != 'self' or (value.func.attr not in _SCHEMA_ACCESSOR_FETCH_METHOD_NAMES): return None
    chain = ExpressionReference.decoded(value.args[0]).attribute_chain
    return (value.func.attr, '.'.join(chain[:-1]), chain[-1]) if chain is not None and len(chain) >= 2 else None

def _schema_accessor_method_row(method: NamedFunctionNode) -> tuple[str, str, str, str, str, int, int] | None:
    if method.name in _SCHEMA_ACCESSOR_FETCH_METHOD_NAMES or _is_private_symbol_name(method.name): return None
    fetches = tuple(((t.id, *fetch) for t, assigned in StatementValues.keyed(((t, s) for s in statements_without_docstring(list(method.body)) if isinstance(s, ast.Assign | ast.AnnAssign) for t in single_name_targets(s))).supplied if (fetch := _schema_accessor_fetch_call(assigned.value)) is not None))
    if len(fetches) != 1: return None
    local, mode, ename, fname = fetches[0]
    kinds: set[str] = set()
    for n in _walk_nodes(method):
        if isinstance(n, ast.Compare) and _name_mentions(n, local) and any((CompactValueExpression.project(op).value_is_none_literal for op in (n.left, *n.comparators))): kinds.add('none_guard')
        elif isinstance(n, ast.Call):
            cn = ExpressionReference.decoded(n.func).terminal_name
            if BuiltinCallName.is_isinstance_name(cn) and n.args and _name_mentions(n.args[0], local): kinds.add('runtime_type_guard')
            elif cn in _SCHEMA_ACCESSOR_COPY_CALL_NAMES and any((_name_mentions(a, local) for a in n.args)): kinds.add(f'{cn}_coercion')
            elif isinstance(n.func, ast.Attribute) and n.func.attr.startswith('from_') and any((_name_mentions(a, local) for a in n.args)): kinds.add(n.func.attr)
    if not kinds or not any((_name_mentions(r, local) for r in StatementValues.of((n for n in _walk_nodes(method) if isinstance(n, ast.Return))).values)): return None
    return (method.name, ename, fname, mode, '+'.join(sorted(kinds)), method.lineno, max(1, (method.end_lineno or method.lineno) - method.lineno + 1))

def _schema_accessor_family_candidates(module: ParsedModule) -> tuple[SchemaAccessorFamilyCandidate, ...]:
    candidates: list[SchemaAccessorFamilyCandidate] = []
    for cls_node in module.syntax_index.instances_of(ast.ClassDef):
        grouped: dict[str, list[tuple[str, str, str, str, str, int, int]]] = defaultdict(list)
        for m in _class_methods(cls_node):
            if (row := _schema_accessor_method_row(m)) is not None: grouped[row[1]].append(row)
        for ename, rows in grouped.items():
            if len(rows) < _SCHEMA_ACCESSOR_MIN_METHODS: continue
            ordered = tuple(sorted(rows, key=lambda i: (i[5], i[0])))
            fnames = tuple((r[2] for r in ordered))
            if len(frozenset(fnames)) < _SCHEMA_ACCESSOR_MIN_METHODS: continue
            if not FiniteAxisSystem.from_rows(((r[0], {'method': r[0], 'enum': ename, 'field': r[2], 'fetch_mode': r[3], 'coercion': r[4]}) for r in ordered)).determines(('field',), 'method'): continue
            lcount = sum((r[6] for r in ordered))
            ckinds = tuple((r[4] for r in ordered))
            cert = CompressionCertificate.from_object_family(manual_object_count=max(lcount, len(ordered) * max(len(frozenset(ckinds)), 1)), replacement_shape=ObjectFamilyShape.from_roles(('payload_projection_schema', 'typed_payload_projector'), axis=('projection_row',)), semantic_axes=tuple((f'{ename}.{fn}' for fn in fnames)), residual_object_count=len(frozenset(ckinds)))
            if cert.pays_rent: candidates.append(SchemaAccessorFamilyCandidate(file_path=module.file_path, line=cls_node.lineno, class_name=cls_node.name, enum_name=ename, method_names=tuple((r[0] for r in ordered)), field_names=fnames, requirement_modes=tuple((r[3] for r in ordered)), coercion_kinds=ckinds, line_numbers=tuple((r[5] for r in ordered)), line_count=lcount, compression_certificate=cert))
    return tuple(sorted(candidates, key=lambda i: (i.file_path, i.line, i.class_name, i.enum_name)))
__all__ = tuple((name for name in globals() if not name.startswith('__')))
