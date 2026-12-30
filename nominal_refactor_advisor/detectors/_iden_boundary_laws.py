from __future__ import annotations
from nominal_refactor_advisor.ast_tools import collected_family
from dataclasses import dataclass
import ast
from functools import singledispatch
import re
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from enum import Enum, IntEnum, StrEnum
from pathlib import Path
from typing import NamedTuple, Protocol
from nominal_refactor_advisor.ast_field_decoders import ParameterAnnotations
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference, StatementValues, iter_ast_preorder, single_name_targets, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, fast_ast_nodes
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.dataclass_projectors import DATACLASS_PROJECTOR_CALL_NAMES
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _path_outside_scope
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_hints import package_of_module
from nominal_refactor_advisor.semantic_match import base_simple_name as _base_simple_name, is_classvar_annotation as _is_classvar_annotation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_MIN_RECORD_SCHEMA_FIELDS = 3
_MIN_MULTI_KEY_SCHEMA_MATCH = 3
_MIN_SCHEMA_OVERLAP_RATIO = 0.6
_MAX_AMBIGUOUS_WIRE_KEY_CLASSES = 30
_MIN_EMISSION_KWARGS = 5
_MIN_PRODUCER_TOKEN_OVERLAP = 2
_DECODER_NAME_PREFIXES = ('from_', 'decode', 'parse', 'deserialize', 'load', 'read_')
_WIRE_DECODE_CALL_NAMES = frozenset({'loads', 'load', 'safe_load', 'json_loads', 'read_json', 'read_jsonl', 'iter_jsonl'})
_REFLECTION_CALL_NAMES = frozenset({'asdict', 'astuple', 'fields', 'vars', 'getattr', 'model_dump', 'to_dict', 'replace'})
_NON_CARRIER_BASES = frozenset({DeclaredFamily.__name__, Protocol.__name__, Enum.__name__, IntEnum.__name__, StrEnum.__name__, BaseException.__name__})
_NOMINAL_RECORD_BASES = frozenset({NamedTuple.__name__, 'TypedDict', 'BaseModel'})
_MAPPING_TYPE_NAMES = frozenset({'Mapping', 'MutableMapping', 'dict', 'Dict'})
_UNTYPED_VALUE_NAMES = frozenset({'object', 'Any'})
_COMMON_STOP_TOKENS = frozenset({'step', 'row', 'rows', 'val', 'value', 'values', 'count', 'sum', 'mean', 'avg', 'total', 'num', 'max', 'min', 'is', 'has', 'get', 'set'})
_UNIT_FAMILIES: tuple[tuple[str, frozenset[str]], ...] = (('time', frozenset({'ns', 'us', 'ms', 's', 'sec', 'secs', 'min', 'mins', 'hr', 'hrs'})), ('bytes', frozenset({'bytes', 'kb', 'kib', 'mb', 'mib', 'gb', 'gib'})), ('length', frozenset({'nm', 'um', 'mm', 'cm', 'km', 'px'})), ('angle', frozenset({'deg', 'rad'})), ('frequency', frozenset({'hz', 'khz', 'mhz', 'ghz'})), ('proportion', frozenset({'pct', 'percent', 'bps', 'ratio', 'frac'})))
_OPPOSING_SCOPE_GROUPS: tuple[tuple[str, frozenset[str], frozenset[str]], ...] = (('estimate_vs_observed', frozenset({'pred', 'predicted', 'est', 'estimated', 'forecast'}), frozenset({'elapsed', 'measured', 'observed', 'obs', 'true', 'real'})), ('data_split', frozenset({'train', 'tr'}), frozenset({'val', 'valid', 'eval', 'test', 'unseen', 'heldout', 'ood'})), ('clock_domain', frozenset({'wall'}), frozenset({'cpu', 'gpu', 'sys', 'user'})), ('scale_domain', frozenset({'raw', 'unscaled'}), frozenset({'norm', 'normalized', 'scaled', 'log'})))
_NUMERIC_WRAPPER_CALLS = frozenset({'float', 'int', 'abs'})
_BUILTIN_CARRIER_BASES = frozenset({'object', 'ABC', 'Generic', 'Protocol', 'NamedTuple', 'TypedDict'})
_TYPING_WRAPPER_NAMES = frozenset({'None', 'Optional', 'Union', 'Any', 'Final', 'ClassVar', 'Annotated', 'Sequence', 'Mapping', 'MutableMapping', 'MutableSequence', 'Iterable', 'Iterator', 'Callable', 'Literal', 'Tuple', 'List', 'Dict', 'Set', 'FrozenSet', 'Collection', 'Type', 'Generic', 'Protocol', 'Self'})
_NOMINAL_TYPE_NAME_RE = re.compile('\\b_?[A-Z][A-Za-z0-9_]*\\b')
_REPLACE_CALL_ARITY: dict[str, int] = {'replace': 1, '_replace': 0}
_UNIT_OP_LABELS: dict[type[ast.AST], str] = {ast.Sub: '-', ast.Div: '/', ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}
@dataclass(frozen=True, slots=True)
class NominalSchemaRecord(FastSlottedState):
    schema_symbol: str
    location: SourceLocation
    field_names: frozenset[str]
    optional_none_fields: frozenset[str]
@dataclass(frozen=True, slots=True)
class DictKeyReadGroupRecord(FastSlottedState):
    function_name: str
    receiver_name: str
    is_wire_decoded: bool
    read_keys: tuple[str, ...]
    location: SourceLocation
    decoded_into_classes: tuple[str, ...] = ()
@dataclass(frozen=True, slots=True)
class CarrierClassRecord(FastSlottedState):
    carrier_symbol: str
    location: SourceLocation
    declared_fields: tuple[str, ...]
    is_excluded_carrier: bool
    uses_reflection: bool
    annotated_fields: tuple[str, ...] = ()
@dataclass(frozen=True, slots=True)
class DeadDerivedCarrierReadRecord(FastSlottedState):
    function_name: str
    local_name: str
    source_attrs: tuple[str, ...]
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class RecordEmissionCallRecord(FastSlottedState):
    record_name: str
    function_name: str
    passed_kwargs: frozenset[str]
    function_symbols: frozenset[str]
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class ClassBoolFlagRecord(FastSlottedState):
    owner_symbol: str
    flag_name: str
    bool_value: bool
    is_classvar_bool: bool
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class UnitScopeConflationSiteRecord(FastSlottedState):
    left_name: str
    right_name: str
    operator_label: str
    mismatch_kind: str
    mismatch_detail: str
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class IdenBoundaryModuleProjection(FastSlottedState):
    file_path: str
    module_name: str
    nominal_schemas: tuple[NominalSchemaRecord, ...]
    dict_read_groups: tuple[DictKeyReadGroupRecord, ...]
    carrier_classes: tuple[CarrierClassRecord, ...]
    dead_derived_reads: tuple[DeadDerivedCarrierReadRecord, ...]
    emission_calls: tuple[RecordEmissionCallRecord, ...]
    non_init_attr_writes: frozenset[str]
    attr_load_reads: frozenset[str]
    string_literals: frozenset[str]
    reflected_class_names: frozenset[str]
    class_bool_flags: tuple[ClassBoolFlagRecord, ...]
    branched_attr_names: tuple[tuple[str, SourceLocation], ...]
    unit_scope_sites: tuple[UnitScopeConflationSiteRecord, ...]
    reflected_owner_symbols: frozenset[str] = frozenset()
    projected_target_names: frozenset[str] = frozenset()
    replace_kwarg_writes: tuple[tuple[str, frozenset[str]], ...] = ()
    class_field_type_names: tuple[tuple[str, tuple[str, ...]], ...] = ()
    branched_attr_sites: tuple[tuple[str, str, SourceLocation], ...] = ()
    substantive_attr_reads: frozenset[str] = frozenset()

def _meaningful_tokens(name: str) -> frozenset[str]:
    return frozenset((tok for tok in name.strip('_').lower().split('_') if len(tok) >= 3 and tok not in _COMMON_STOP_TOKENS))

def _classify_unit_scope_pair(left_name: str, right_name: str) -> tuple[str, str] | None:
    if not left_name or not right_name or left_name == right_name: return None
    lt = tuple((tok for tok in left_name.strip('_').lower().split('_') if tok))
    rt = tuple((tok for tok in right_name.strip('_').lower().split('_') if tok))
    if len(lt) < 2 or len(rt) < 2: return None
    lu = next(((fam, lt[-1]) for fam, units in _UNIT_FAMILIES if lt[-1] in units), None)
    ru = next(((fam, rt[-1]) for fam, units in _UNIT_FAMILIES if rt[-1] in units), None)
    if lu is not None and ru is not None and lu[0] == ru[0] and lu[1] != ru[1]: return ('unit_mismatch', f'{lu[0]} units `_{lu[1]}` vs `_{ru[1]}`')
    if lt[1:] != rt[1:] or not lt[1:]: return None
    return next((('scope_conflation', f"{g} scopes `{lt[0]}_*` vs `{rt[0]}_*` on `{'_'.join(lt[1:])}`") for g, a, b in _OPPOSING_SCOPE_GROUPS if (lt[0] in a and rt[0] in b) or (lt[0] in b and rt[0] in a)), None)

def _collect_unit_scope_sites(mod_nodes: Sequence[ast.AST], file_path: str) -> list[UnitScopeConflationSiteRecord]:
    sites: list[UnitScopeConflationSiteRecord] = []
    seen: set[tuple[int, str, str]] = set()
    def _unwrap(expr: ast.expr) -> str:
        while isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id in _NUMERIC_WRAPPER_CALLS and len(expr.args) == 1: expr = expr.args[0]
        return expr.id if isinstance(expr, ast.Name) else expr.attr if isinstance(expr, ast.Attribute) else ''
    def _record(left_expr: ast.expr, right_expr: ast.expr, op: ast.AST, lineno: int) -> None:
        ln, rn = (_unwrap(left_expr), _unwrap(right_expr))
        if (label := _UNIT_OP_LABELS.get(type(op))) and (classified := _classify_unit_scope_pair(ln, rn)) is not None and (key := (lineno, min(ln, rn), max(ln, rn))) not in seen:
            seen.add(key)
            sites.append(UnitScopeConflationSiteRecord(ln, rn, label, classified[0], classified[1], SourceLocation(file_path, lineno, f'{ln} {label} {rn}')))
    for node in mod_nodes:
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Sub, ast.Div)): _record(node.left, node.right, node.op, node.lineno)
        elif isinstance(node, ast.Compare):
            left = node.left
            for op, comp in zip(node.ops, node.comparators):
                _record(left, comp, op, node.lineno)
                left = comp
    return sites

def _decoded_into_classes_by_receiver(fn: ast.FunctionDef | ast.AsyncFunctionDef, receivers: Sequence[str]) -> dict[str, tuple[str, ...]]:
    if not receivers: return {}
    def _ctx_names(root: ast.AST, ctx_type: type[ast.expr_context]) -> set[str]:
        return {n.id for n in ast.walk(root) if isinstance(n, ast.Name) and isinstance(n.ctx, ctx_type)}
    deps: list[tuple[set[str], set[str]]] = []
    class_calls: list[tuple[str, set[str]]] = []
    for node in iter_ast_preorder(fn):
        match node:
            case ast.Assign():
                rhs = _ctx_names(node.value, ast.Load)
                if (lhs := {x for t in node.targets for x in _ctx_names(t, ast.Store)}) and rhs: deps.append((lhs, rhs))
            case ast.AnnAssign():
                for val in StatementValues.of((node,)).values:
                    if (lhs := _ctx_names(node.target, ast.Store)) and (rhs := _ctx_names(val, ast.Load)): deps.append((lhs, rhs))
            case ast.comprehension() | ast.For():
                if (lhs := _ctx_names(node.target, ast.Store)) and (rhs := _ctx_names(node.iter, ast.Load)): deps.append((lhs, rhs))
            case ast.Call():
                if (stripped := (called := _base_simple_name(node.func)).lstrip('_')) and stripped[0].isupper():
                    if (arg_names := ({x for arg in node.args for x in _ctx_names(arg, ast.Load)} | {x for kw in node.keywords for x in _ctx_names(kw.value, ast.Load)})): class_calls.append((called, arg_names))
    if not class_calls: return {}
    result: dict[str, tuple[str, ...]] = {}
    for recv in receivers:
        tainted, changed = ({recv}, True)
        while changed:
            changed = False
            for lhs, rhs in deps:
                if rhs & tainted and not (lhs <= tainted):
                    tainted.update(lhs)
                    changed = True
        if (matched := sorted({called for called, arg_names in class_calls if arg_names & tainted})): result[recv] = tuple(matched)
    return result

def _collect_dict_reads_in_function(fn: ast.FunctionDef | ast.AsyncFunctionDef, fn_nodes: Sequence[ast.AST], file_path: str, inside_record_class: bool) -> list[DictKeyReadGroupRecord]:
    if inside_record_class or fn.name.lstrip('_').lower().startswith(_DECODER_NAME_PREFIXES): return []
    def _recv_key(e: ast.expr) -> str: return e.id if isinstance(e, ast.Name) else f'{e.value.id}.{e.attr}' if isinstance(e, ast.Attribute) and isinstance(e.value, ast.Name) else ''
    wire_vars: set[str] = {arg.arg for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs) if isinstance(arg.annotation, ast.Subscript) and _base_simple_name(arg.annotation.value) in _MAPPING_TYPE_NAMES and isinstance(arg.annotation.slice, ast.Tuple) and len(arg.annotation.slice.elts) == 2 and _base_simple_name(arg.annotation.slice.elts[0]) == 'str' and _base_simple_name(arg.annotation.slice.elts[1]) in _UNTYPED_VALUE_NAMES}
    reads_by_receiver: dict[str, list[tuple[str, int]]] = defaultdict(list)
    for node in fn_nodes:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and _base_simple_name(node.value.func) in _WIRE_DECODE_CALL_NAMES:
            wire_vars.update((k for t in node.targets if (k := _recv_key(t))))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.value, ast.Call) and _base_simple_name(node.value.func) in _WIRE_DECODE_CALL_NAMES and (k := _recv_key(node.target)):
            wire_vars.add(k)
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str) and node.slice.value and (recv := _recv_key(node.value)):
            reads_by_receiver[recv].append((node.slice.value, node.lineno))
        elif isinstance(node, ast.Call) and node.args and isinstance(node.func, ast.Attribute) and node.func.attr == 'get' and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str) and node.args[0].value and (recv := _recv_key(node.func.value)):
            reads_by_receiver[recv].append((node.args[0].value, node.lineno))
    qualifying = [(recv, recv in wire_vars, keys, items[0][1]) for recv, items in reads_by_receiver.items() for keys in (tuple(dict.fromkeys((k for k, _ in items))),) if recv in wire_vars or len(keys) >= _MIN_MULTI_KEY_SCHEMA_MATCH]
    if not qualifying: return []
    decoded = _decoded_into_classes_by_receiver(fn, tuple((r for r, _, _, _ in qualifying)))
    return [DictKeyReadGroupRecord(fn.name, recv, is_wire, keys, SourceLocation(file_path, ln, fn.name), decoded.get(recv, ())) for recv, is_wire, keys, ln in qualifying]

def _is_nominal_type_name(name: str) -> bool:
    return bool((s := name.lstrip('_'))) and s[0].isupper() and name not in _TYPING_WRAPPER_NAMES

def _annotation_type_names(annotation: ast.expr) -> tuple[str, ...]:
    return tuple(dict.fromkeys((m for m in _NOMINAL_TYPE_NAME_RE.findall(ast.unparse(annotation)) if _is_nominal_type_name(m))))

def _call_result_type_name(expr: ast.expr) -> str:
    return 'Namespace' if (called := ExpressionReference.decoded(expr).called_name) in ('parse_args', 'parse_known_args') else called if _is_nominal_type_name(called) else ''

def _record_scope_boundary_facts(root_node: ast.AST, file_path: str, initial_types: dict[str, str], class_attr_types: dict[str, str], replace_kwarg_writes: list[tuple[str, frozenset[str]]], branched_attr_sites: list[tuple[str, str, SourceLocation]]) -> None:
    local_types = dict(initial_types)
    calls: list[ast.Call] = []
    branch_tests: list[ast.expr] = []
    def _resolve(expr: ast.expr) -> str:
        ref = ExpressionReference.decoded(expr)
        if (ident := ref.identifier): return local_types.get(ident, ident if _is_nominal_type_name(ident) else '')
        chain = ref.attribute_chain or ()
        return class_attr_types.get(chain[1], '') if len(chain) == 2 and chain[0] == 'self' else _call_result_type_name(expr)
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.AnnAssign():
                if (ident := ExpressionReference.decoded(node.target).identifier) and len((names := _annotation_type_names(node.annotation))) == 1: local_types[ident] = names[0]
            case ast.Assign():
                if (inferred := _call_result_type_name(node.value)):
                    for tgt in single_name_targets(node): local_types[tgt.id] = inferred
            case ast.For() | ast.AsyncFor():
                if (tid := ExpressionReference.decoded(node.target).identifier) and (iid := ExpressionReference.decoded(node.iter).identifier) in local_types: local_types.setdefault(tid, local_types[iid])
            case ast.Call(): calls.append(node)
            case ast.If() | ast.IfExp() | ast.While(): branch_tests.append(node.test)
        visit_children(node, _visit)
    _visit(root_node)
    for call in calls:
        if not (kw_names := frozenset(CallKeywords.of(call.keywords).names)) or (arity := _REPLACE_CALL_ARITY.get((ref := ExpressionReference.decoded(call.func)).terminal_name or '')) is None or len(call.args) != arity: continue
        resolved = _resolve(call.args[0]) if call.args else (local_types.get(chain[0], '') if len((chain := (ref.attribute_chain or ()))) == 2 else '')
        replace_kwarg_writes.append((resolved.rpartition('.')[2] if resolved else '', kw_names))
    for test in branch_tests:
        for node in ast.walk(test):
            if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load) and not (node.attr.startswith('__') and node.attr.endswith('__')):
                branched_attr_sites.append((node.attr, _resolve(node.value), SourceLocation(file_path, node.lineno, node.attr)))

def _collect_class_info(stmt: ast.ClassDef, *, class_symbol: str, file_path: str, has_reflection_token: bool, nominal_schemas: list[NominalSchemaRecord], carrier_classes: list[CarrierClassRecord], class_bool_flags: list[ClassBoolFlagRecord], reflected_owner_symbols: set[str], class_field_type_names: list[tuple[str, tuple[str, ...]]], class_attr_types_by_symbol: dict[str, dict[str, str]]) -> bool:
    base_names = {_base_simple_name(base) for base in stmt.bases}
    is_nominal_record = any((isinstance(d, ast.Name) and d.id == 'dataclass' or (isinstance(d, ast.Attribute) and d.attr == 'dataclass') or (isinstance(d, ast.Call) and _base_simple_name(d.func) == 'dataclass') for d in stmt.decorator_list)) or bool(base_names & _NOMINAL_RECORD_BASES)
    is_excluded_carrier = bool(base_names & _NON_CARRIER_BASES) or any((kw.arg == 'declared_name' for kw in stmt.keywords))
    instance_fields: list[str] = []
    annotated_fields: list[str] = []
    optional_none_fields: set[str] = set()
    field_type_names: list[str] = []
    attr_types: dict[str, str] = {}
    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            name = item.target.id
            if _is_classvar_annotation(item.annotation):
                if isinstance(item.value, ast.Constant) and isinstance(item.value.value, bool) and isinstance(item.annotation, ast.Subscript) and _base_simple_name(item.annotation.value) == 'ClassVar' and _base_simple_name(item.annotation.slice) == 'bool':
                    class_bool_flags.append(ClassBoolFlagRecord(class_symbol, name, item.value.value, True, SourceLocation(file_path, item.lineno, f'{stmt.name}.{name}')))
            elif not (name.startswith('__') and name.endswith('__')):
                instance_fields.append(name)
                annotated_fields.append(name)
                ann_types = _annotation_type_names(item.annotation)
                field_type_names.extend(ann_types)
                if len(ann_types) == 1: attr_types[name] = ann_types[0]
                if isinstance(item.value, ast.Constant) and item.value.value is None: optional_none_fields.add(name)
        elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance((t := item.targets[0]), ast.Name) and isinstance(item.value, ast.Constant) and isinstance(item.value.value, bool) and not (t.id.startswith('__') and t.id.endswith('__')):
            class_bool_flags.append(ClassBoolFlagRecord(class_symbol, t.id, item.value.value, False, SourceLocation(file_path, item.lineno, f'{stmt.name}.{t.id}')))
        elif isinstance(item, ast.FunctionDef) and item.name == '__init__':
            for sub in fast_ast_nodes(item):
                if isinstance(sub, ast.Assign):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Attribute) and isinstance(tgt.value, ast.Name) and tgt.value.id == 'self' and tgt.attr not in instance_fields: instance_fields.append(tgt.attr)
    uses_reflection = has_reflection_token and any(((isinstance(n, ast.Call) and _base_simple_name(n.func) in _REFLECTION_CALL_NAMES) or (isinstance(n, ast.Attribute) and n.attr in ('__dict__', '__dataclass_fields__')) for n in fast_ast_nodes(stmt)))
    if uses_reflection: reflected_owner_symbols.add(class_symbol)
    if field_type_names: class_field_type_names.append((class_symbol, tuple(dict.fromkeys(field_type_names))))
    if attr_types: class_attr_types_by_symbol[class_symbol] = attr_types
    if is_nominal_record and len(instance_fields) >= _MIN_RECORD_SCHEMA_FIELDS:
        nominal_schemas.append(NominalSchemaRecord(class_symbol, SourceLocation(file_path, stmt.lineno, stmt.name), frozenset(instance_fields), frozenset(optional_none_fields)))
    if len(instance_fields) >= 2:
        carrier_classes.append(CarrierClassRecord(class_symbol, SourceLocation(file_path, stmt.lineno, stmt.name), tuple(dict.fromkeys(instance_fields)), is_excluded_carrier, uses_reflection, tuple(dict.fromkeys(annotated_fields))))
    return is_nominal_record

@singledispatch
def _mark_inert_display_nodes(node: ast.AST, out: set[int]) -> None:
    del node, out


@_mark_inert_display_nodes.register(ast.FormattedValue)
def _(node: ast.FormattedValue, out: set[int]) -> None:
    out.update(id(sub) for sub in fast_ast_nodes(node.value))


def _is_unary_display_call(node: ast.Call) -> bool:
    if _base_simple_name(node.func) not in {'str', 'repr', 'ascii'}:
        return False
    return len(node.args) == 1 and not node.keywords


@_mark_inert_display_nodes.register(ast.Call)
def _(node: ast.Call, out: set[int]) -> None:
    if _is_unary_display_call(node):
        out.update(id(sub) for sub in fast_ast_nodes(node.args[0]))


def _iden_boundary_module_family_collect(parsed_module: ParsedModule) -> list[IdenBoundaryModuleProjection]:
    if is_test_module_path(parsed_module.file_path):
        return []
    source, file_path, mod_name = (parsed_module.source, parsed_module.file_path, parsed_module.module_name)
    has_reflection_token = '__dict__' in source or '__dataclass_fields__' in source or any((tok in source for tok in _REFLECTION_CALL_NAMES))
    nominal_schemas: list[NominalSchemaRecord] = []
    dict_read_groups: list[DictKeyReadGroupRecord] = []
    carrier_classes: list[CarrierClassRecord] = []
    dead_derived_reads: list[DeadDerivedCarrierReadRecord] = []
    emission_calls: list[RecordEmissionCallRecord] = []
    class_bool_flags: list[ClassBoolFlagRecord] = []
    non_init_attr_writes: set[str] = set()
    attr_load_reads: set[str] = set()
    string_literals: set[str] = set()
    reflected_class_names: set[str] = set()
    reflected_owner_symbols: set[str] = set()
    projected_target_names: set[str] = set()
    replace_kwarg_writes: list[tuple[str, frozenset[str]]] = []
    class_field_type_names: list[tuple[str, tuple[str, ...]]] = []
    class_attr_types_by_symbol: dict[str, dict[str, str]] = {}
    branched_attr_sites: list[tuple[str, str, SourceLocation]] = []

    def visit_body(statements: Sequence[ast.stmt], class_stack: tuple[str, ...], inside_record_class: bool) -> None:
        enclosing_sym = f"{mod_name}.{'.'.join(class_stack)}" if class_stack else ''
        enclosing_attr_types = class_attr_types_by_symbol.get(enclosing_sym, {})
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                next_stack = (*class_stack, stmt.name)
                is_rec = _collect_class_info(stmt, class_symbol=f"{mod_name}.{'.'.join(next_stack)}", file_path=file_path, has_reflection_token=has_reflection_token, nominal_schemas=nominal_schemas, carrier_classes=carrier_classes, class_bool_flags=class_bool_flags, reflected_owner_symbols=reflected_owner_symbols, class_field_type_names=class_field_type_names, class_attr_types_by_symbol=class_attr_types_by_symbol)
                visit_body(stmt.body, next_stack, is_rec)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                stmt_nodes = fast_ast_nodes(stmt)
                initial_types: dict[str, str] = {'self': enclosing_sym, 'cls': enclosing_sym} if enclosing_sym else {}
                initial_types.update({p.arg: names[0] for p in ParameterAnnotations.of((*stmt.args.posonlyargs, *stmt.args.args, *stmt.args.kwonlyargs)).annotated if len((names := _annotation_type_names(p.annotation))) == 1})
                dict_read_groups.extend(_collect_dict_reads_in_function(stmt, stmt_nodes, file_path, inside_record_class))
                loaded_names: set[str] = set()
                assigned_exprs: list[tuple[str, ast.expr, int]] = []
                fn_syms: set[str] = set()
                raw_emits: list[tuple[str, frozenset[str], int]] = []
                for n in stmt_nodes:
                    if isinstance(n, ast.Name):
                        fn_syms.add(n.id)
                        if isinstance(n.ctx, ast.Load):
                            loaded_names.add(n.id)
                    elif isinstance(n, ast.Attribute):
                        fn_syms.add(n.attr)
                    elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance((tgt := n.targets[0]), ast.Name) and (not tgt.id.startswith('_')):
                        assigned_exprs.append((tgt.id, n.value, n.lineno))
                    elif isinstance(n, ast.Call) and (stripped := (called := _base_simple_name(n.func)).lstrip('_')) and stripped[0].isupper() and (len((kw_names := frozenset((kw.arg for kw in n.keywords if kw.arg is not None)))) >= _MIN_EMISSION_KWARGS):
                        raw_emits.append((called, kw_names, n.lineno))
                dead_derived_reads.extend((DeadDerivedCarrierReadRecord(stmt.name, ln_name, attrs, SourceLocation(file_path, ln, ln_name)) for ln_name, val_expr, ln in assigned_exprs if ln_name not in loaded_names and (attrs := tuple(dict.fromkeys((sub.attr for sub in fast_ast_nodes(val_expr) if isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load) and isinstance(sub.value, ast.Name) and (sub.value.id != 'self')))))))
                frozen_syms = frozenset(fn_syms)
                emission_calls.extend((RecordEmissionCallRecord(rname, stmt.name, kws, frozen_syms, SourceLocation(file_path, ln, rname)) for rname, kws, ln in raw_emits))
                _record_scope_boundary_facts(stmt, file_path, initial_types, enclosing_attr_types, replace_kwarg_writes, branched_attr_sites)
                if not (class_stack and stmt.name == '__init__'):
                    for sub in stmt_nodes:
                        if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Attribute):
                            non_init_attr_writes.add(sub.target.attr)
                        elif isinstance(sub, ast.Assign):
                            non_init_attr_writes.update((tgt.attr for tgt in sub.targets if isinstance(tgt, ast.Attribute)))
            else:
                _record_scope_boundary_facts(stmt, file_path, {}, enclosing_attr_types, replace_kwarg_writes, branched_attr_sites)
    visit_body(parsed_module.module.body, (), False)
    mod_nodes = fast_ast_nodes(parsed_module.module)
    inert_display_attr_ids: set[int] = set()
    for node in mod_nodes:
        _mark_inert_display_nodes(node, inert_display_attr_ids)
    substantive_attr_reads: set[str] = set()
    for node in mod_nodes:
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, ast.Load):
            attr_load_reads.add(node.attr)
            if id(node) not in inert_display_attr_ids:
                substantive_attr_reads.add(node.attr)
        elif isinstance(node, ast.Constant) and isinstance((val := node.value), str) and val and (len(val) <= 64) and (' ' not in val):
            string_literals.add(val)
        elif isinstance(node, ast.Call) and node.args and (arg_name := _base_simple_name(node.args[0])):
            if (called := _base_simple_name(node.func)) in _REFLECTION_CALL_NAMES:
                reflected_class_names.add(arg_name)
            elif called in DATACLASS_PROJECTOR_CALL_NAMES:
                projected_target_names.add(arg_name)
    return [IdenBoundaryModuleProjection(file_path, mod_name, tuple(nominal_schemas), tuple(dict_read_groups), tuple(carrier_classes), tuple(dead_derived_reads), tuple(emission_calls), frozenset(non_init_attr_writes), frozenset(attr_load_reads), frozenset(string_literals), frozenset(reflected_class_names), tuple(class_bool_flags), tuple(((a, loc) for a, _r, loc in branched_attr_sites)), tuple(_collect_unit_scope_sites(mod_nodes, file_path)), frozenset(reflected_owner_symbols), frozenset(projected_target_names), tuple(replace_kwarg_writes), tuple(class_field_type_names), tuple(branched_attr_sites), frozenset(substantive_attr_reads))]
IdenBoundaryModuleFamily = collected_family('IdenBoundaryModuleFamily', _iden_boundary_module_family_collect, item_type=IdenBoundaryModuleProjection, focused_report_local_only=False)


class StringlyTypedWireReadDetector(SingleProjectionSpecDetector[IdenBoundaryModuleProjection]):
    primary_projection_family = IdenBoundaryModuleFamily
    detector_id = 'stringly_typed_wire_read'
    finding_spec = finding_spec_template(PatternId.STRINGLY_TYPED_WIRE_READ, 'Stringly-typed wire/dict read bypasses an existing nominal record schema', 'Reading raw string keys via `d[...]` or `d.get(...)` on wire/JSON rows or schema dicts when a nominal record class already declares those fields silently hides key renames and wrong-key defaults. Decode once at the boundary into the nominal record and read typed attributes.', 'boundary decode into the declared nominal record followed by typed attribute access', 'raw string-key dict subscripting or `.get()` matching a declared nominal record schema', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        if not (schemas := [schema for proj in projections for schema in proj.nominal_schemas]): return []
        ancestor_names_by_class: dict[str, set[str]] = defaultdict(set)
        for sym, cls in class_index.classes_by_symbol.items():
            names = ancestor_names_by_class[cls.simple_name]
            names.add(cls.simple_name)
            names.update(anc.simple_name for anc in class_index.ancestor_classes(sym))
        schemas_by_key: dict[str, list[NominalSchemaRecord]] = defaultdict(list)
        for schema in schemas:
            for key in schema.field_names: schemas_by_key[key].append(schema)
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths): continue
            for group in proj.dict_read_groups:
                read_set = frozenset(group.read_keys)
                counts: dict[str, tuple[NominalSchemaRecord, int]] = {}
                for key in read_set:
                    holders = schemas_by_key.get(key, ())
                    if group.is_wire_decoded and len(holders) > _MAX_AMBIGUOUS_WIRE_KEY_CLASSES: continue
                    for s in holders:
                        prev = counts.get(s.schema_symbol)
                        counts[s.schema_symbol] = (s, (prev[1] + 1) if prev is not None else 1)
                if not counts: continue
                best_schema, best_overlap = max(counts.values(), key=lambda r: r[1])
                if not ((group.is_wire_decoded and best_overlap >= 2) or (best_overlap >= _MIN_MULTI_KEY_SCHEMA_MATCH and best_overlap / len(read_set) >= _MIN_SCHEMA_OVERLAP_RATIO)) or any((best_schema.location.symbol in ancestor_names_by_class.get(cname, (cname,)) for cname in group.decoded_into_classes)): continue
                matches.append((f"`{group.function_name}` reads {('wire/JSON-decoded row' if group.is_wire_decoded else 'raw dict')} `{group.receiver_name}` with string keys ({', '.join((repr(k) for k in group.read_keys[:4]))}) overlapping nominal record `{best_schema.location.symbol}` ({best_overlap}/{len(read_set)} keys): decode into `{best_schema.location.symbol}` at the boundary and read typed attributes instead of raw dict keys.", (group.location, best_schema.location)))
        return matches

def _inherits_external_framework_base(indexed: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    lineage = [indexed, *(anc for anc_sym in class_index.ancestor_symbols(indexed.symbol) if (anc := class_index.classes_by_symbol.get(anc_sym)) is not None)]
    return any((sum((1 for b in c.declared_base_names if b.rsplit('.', 1)[-1] not in _BUILTIN_CARRIER_BASES)) > sum((1 for s in c.resolved_base_symbols if s in class_index.classes_by_symbol)) for c in lineage))

class _CarrierFieldBoundaryDetector(SingleProjectionSpecDetector[IdenBoundaryModuleProjection]):
    primary_projection_family = IdenBoundaryModuleFamily
    @staticmethod
    def _effective_reflected_symbols(class_index: CompactClassFamilyIndex, reflected_owner_symbols: frozenset[str], reflected_names: frozenset[str], field_type_names_by_symbol: dict[str, tuple[str, ...]]) -> frozenset[str]:
        direct: set[str] = set(reflected_owner_symbols)
        symbols_by_simple: dict[str, list[str]] = defaultdict(list)
        for sym in class_index.classes_by_symbol:
            simple = sym.rpartition('.')[2]
            symbols_by_simple[simple].append(sym)
            if simple in reflected_names: direct.add(sym)
        if not direct: return frozenset()
        effective, work = (set(direct), list(direct))
        while work:
            sym = work.pop()
            neighbors: list[str] = []
            if sym in class_index.classes_by_symbol: neighbors.extend((*class_index.descendant_symbols(sym), *class_index.ancestor_symbols(sym)))
            for type_name in field_type_names_by_symbol.get(sym, ()): neighbors.extend(symbols_by_simple.get(type_name, ()))
            for nb in neighbors:
                if nb not in effective:
                    effective.add(nb)
                    work.append(nb)
        return frozenset(effective)
    @staticmethod
    def _projected_field_reads_by_module(class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection]) -> dict[str, set[str]]:
        if not any((proj.projected_target_names for proj in projections)): return {}
        fields_by_name: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            for c in proj.carrier_classes: fields_by_name[c.location.symbol].update(c.declared_fields)
            for s in proj.nominal_schemas: fields_by_name[s.location.symbol].update(s.field_names)
        all_targets = {name for proj in projections for name in proj.projected_target_names}
        for sym, indexed in class_index.classes_by_symbol.items():
            if (simple := indexed.qualname.rpartition('.')[2]) in all_targets and (std_fields := class_index.standard_dataclass_fields(sym)) is not None:
                fields_by_name[simple].update((fname for fname, _owner, _f in std_fields))
        reads_by_attr: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            for tname in proj.projected_target_names:
                for fname in fields_by_name.get(tname, ()): reads_by_attr[fname].add(proj.module_name)
        return reads_by_attr
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        reflected_names: set[str] = set()
        reflected_owners: set[str] = set()
        field_types: dict[str, tuple[str, ...]] = {}
        for proj in projections:
            reflected_names.update(proj.reflected_class_names)
            reflected_owners.update(proj.reflected_owner_symbols)
            for owner_sym, tnames in proj.class_field_type_names: field_types[owner_sym] = tnames
        for proj in projections: reflected_owners.update((c.carrier_symbol for c in proj.carrier_classes if c.uses_reflection or c.location.symbol in reflected_names))
        return self._match_carrier_specs(class_index, projections, in_scope_paths, self._effective_reflected_symbols(class_index, frozenset(reflected_owners), frozenset(reflected_names), field_types), self._projected_field_reads_by_module(class_index, projections))
    @abstractmethod
    def _match_carrier_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str], effective_reflected: frozenset[str], projected_reads: dict[str, set[str]]) -> list[tuple[str, tuple[SourceLocation, ...]]]: raise NotImplementedError

class DroppedCarrierFieldDetector(_CarrierFieldBoundaryDetector):
    detector_id = 'dropped_carrier_field'
    finding_spec = finding_spec_template(PatternId.DROPPED_CARRIER_FIELD, 'Intermediate carrier or emitted record field is computed/declared but dropped downstream', 'A field written on an intermediate carrier with zero production reads, reduced into a dead unforwarded local, or declared as an optional `= None` field on an emitted record that is never passed to the constructor despite matching in-function carrier symbols is silently dropped. Wire the field into the emitted record or delete the dead computation.', 'every computed carrier field forwarded into its emitted downstream record or deleted', 'a dropped carrier field or never-populated emitted record field matching producer symbols', (CapabilityTag.FAIL_LOUD_CONTRACTS, CapabilityTag.PROVENANCE), (ObservationTag.CLASS_FAMILY,))
    def _match_carrier_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str], effective_reflected: frozenset[str], projected_reads: dict[str, set[str]]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        all_reads, all_writes, untyped_replace = (set(projected_reads), set(), set())
        carrier_fields_by_name: dict[str, list[CarrierClassRecord]] = defaultdict(list)
        schemas_by_name: dict[str, list[NominalSchemaRecord]] = defaultdict(list)
        opt_none_by_sym: dict[str, frozenset[str]] = {}
        passed_kwargs_by_rec: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            all_reads.update(proj.attr_load_reads)
            all_writes.update(proj.non_init_attr_writes)
            for c in proj.carrier_classes:
                if not (c.is_excluded_carrier or c.uses_reflection):
                    for f in c.declared_fields: carrier_fields_by_name[f].append(c)
            for s in proj.nominal_schemas:
                schemas_by_name[s.location.symbol].append(s)
                opt_none_by_sym[s.schema_symbol] = s.optional_none_fields
            for call in proj.emission_calls: passed_kwargs_by_rec[call.record_name].update(call.passed_kwargs)
            for tname, kws in proj.replace_kwarg_writes: (passed_kwargs_by_rec[tname] if tname else untyped_replace).update(kws)
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths): continue
            for c in proj.carrier_classes:
                if c.is_excluded_carrier or c.carrier_symbol in effective_reflected or ((indexed := class_index.classes_by_symbol.get(c.carrier_symbol)) is not None and indexed.is_abstract): continue
                cand_fields = c.annotated_fields if indexed is not None and _inherits_external_framework_base(indexed, class_index) else c.declared_fields
                if any((f in all_reads for f in c.declared_fields)) and (dropped := [f for f in cand_fields if f in all_writes and f not in all_reads]):
                    matches.append((f"Carrier `{c.location.symbol}` writes/accumulates {', '.join((f'`{f}`' for f in dropped[:4]))} with zero production attribute reads (silently dropped before downstream emission): forward into the emitted record or remove the dead field.", (c.location,)))
            for dead in proj.dead_derived_reads:
                if (matched := [c for a in dead.source_attrs if a in all_writes for c in carrier_fields_by_name.get(a, ()) if c.carrier_symbol not in effective_reflected]):
                    matches.append((f"`{dead.function_name}` computes `{dead.local_name}` from carrier `{matched[0].location.symbol}` ({', '.join((f'`{a}`' for a in dead.source_attrs[:3]))}) but never reads or forwards `{dead.local_name}` downstream: wire it into the emitted record or delete it.", (dead.location, matched[0].location)))
            for call in proj.emission_calls:
                if len((schemas := schemas_by_name.get(call.record_name, ()))) != 1: continue
                schema = schemas[0]
                populated = set(passed_kwargs_by_rec.get(call.record_name, ())) | all_writes | untyped_replace
                inherited_opt = set(schema.optional_none_fields)
                for anc_sym in class_index.ancestor_symbols(schema.schema_symbol):
                    inherited_opt.update(opt_none_by_sym.get(anc_sym, ()))
                    populated.update(passed_kwargs_by_rec.get(anc_sym.rpartition('.')[2], ()))
                for desc_sym in class_index.descendant_symbols(schema.schema_symbol): populated.update(passed_kwargs_by_rec.get(desc_sym.rpartition('.')[2], ()))
                for opt_f in sorted(inherited_opt):
                    if opt_f in populated or opt_f in proj.string_literals or len((ftoks := _meaningful_tokens(opt_f))) < _MIN_PRODUCER_TOKEN_OVERLAP: continue
                    if (matching_sym := next((sym for sym in sorted(call.function_symbols) if sym != opt_f and len(ftoks & _meaningful_tokens(sym)) >= _MIN_PRODUCER_TOKEN_OVERLAP), None)) is not None:
                        matches.append((f'`{call.function_name}` emits `{call.record_name}(...)` without passing optional field `{opt_f}` (never populated anywhere in production) despite computing/reading `{matching_sym}` in the same scope: forward `{opt_f}` into `{call.record_name}` or delete the dead field.', (call.location, schema.location)))
        return matches

class BarePrimitiveUnitScopeConflationDetector(SingleProjectionSpecDetector[IdenBoundaryModuleProjection]):
    primary_projection_family = IdenBoundaryModuleFamily
    detector_id = 'bare_primitive_unit_scope_conflation'
    finding_spec = finding_spec_template(PatternId.BARE_PRIMITIVE_UNIT_SCOPE_CONFLATION, 'Bare-primitive comparison, ratio, or delta conflates distinct unit or scope qualifiers', 'Comparing, dividing, or subtracting two bare `float`/`int` fields or variables carrying distinct unit suffixes or opposing measurement/split scope qualifiers invites silent unit or scope conflation. Wrap distinct units and scopes in nominal types with explicit conversion methods.', 'distinct nominal unit/scope types with explicit conversion methods', 'a comparison, ratio, or delta between bare primitives with distinct unit or scope qualifiers', (CapabilityTag.UNIT_RATE_COHERENCE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index, projections, in_scope_paths): return [(f'Bare-primitive `{site.left_name} {site.operator_label} {site.right_name}` mixes {site.mismatch_detail}: introduce distinct nominal unit/scope types with explicit conversion instead of comparing bare numbers.', (site.location,)) for proj in sorted(projections, key=lambda item: item.file_path) if not _path_outside_scope((proj.file_path,), in_scope_paths) for site in proj.unit_scope_sites]

class BooleanCapabilityPatchDetector(SingleProjectionSpecDetector[IdenBoundaryModuleProjection]):
    primary_projection_family = IdenBoundaryModuleFamily
    detector_id = 'boolean_capability_patch'
    finding_spec = finding_spec_template(PatternId.BOOLEAN_CAPABILITY_PATCH, 'Base hierarchy boolean opt-out flag patched onto subtypes instead of nominal dispatch', 'Declaring a `ClassVar[bool]` or class-level boolean flag on a base hierarchy that subclasses flip and consumers branch on (`if x.<flag>:`) patches around a capability mismatch instead of modeling distinct nominal subtypes or protocols. Replace the boolean flag with subtype methods or a dedicated capability protocol.', 'distinct nominal subtypes or capability protocols without boolean opt-out flags', 'a base-class boolean flag flipped by subclasses and branched on by consumers', (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLOSED_FAMILY_DISPATCH), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        flags_by_class: dict[str, dict[str, ClassBoolFlagRecord]] = defaultdict(dict)
        branch_sites_by_attr: dict[str, list[tuple[str, SourceLocation]]] = defaultdict(list)
        for proj in projections:
            for rec in proj.class_bool_flags: flags_by_class[rec.owner_symbol][rec.flag_name] = rec
            for attr, recv_type, loc in (proj.branched_attr_sites or tuple(((a, '', loc) for a, loc in proj.branched_attr_names))): branch_sites_by_attr[attr].append((recv_type, loc))
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for base_sym in sorted(flags_by_class):
            if not (descendants := class_index.descendant_symbols(base_sym)) or (base_cls := class_index.classes_by_symbol.get(base_sym)) is None or is_test_module_path(base_cls.file_path): continue
            family_symbols = {base_sym, *descendants}
            family_simple_names = {sym.rpartition('.')[2] for sym in family_symbols}
            for flag_name, base_flag in sorted(flags_by_class[base_sym].items()):
                if not (branch_locs := [loc for recv_type, loc in branch_sites_by_attr.get(flag_name, ()) if recv_type in family_symbols or recv_type in family_simple_names]): continue
                if not (flipped_subs := [flags_by_class[d][flag_name] for d in sorted(descendants) if flag_name in flags_by_class.get(d, {}) and flags_by_class[d][flag_name].bool_value != base_flag.bool_value]): continue
                if _path_outside_scope((base_flag.location.file_path, *(s.location.file_path for s in flipped_subs), *(loc.file_path for loc in branch_locs[:3])), in_scope_paths): continue
                matches.append((f'Base `{base_cls.simple_name}` declares boolean capability flag `{flag_name}` (default `{base_flag.bool_value}`, flipped in {len(flipped_subs)} subclass(es) and branched on at {len(branch_locs)} site(s)): push the divergent behavior onto distinct nominal subtypes or a capability protocol and delete the flag.', (base_flag.location, flipped_subs[0].location, branch_locs[0])))
        return matches

class MisplacedCarrierFieldDetector(_CarrierFieldBoundaryDetector):
    detector_id = 'misplaced_carrier_field'
    finding_spec = finding_spec_template(PatternId.MISPLACED_CARRIER_FIELD, 'Lower-layer carrier record parks fields consumed only in upper layer(s)', 'relocate upper-layer-only fields off the lower-layer carrier record into the upper-layer package(s) that consume them', 'a carrier record whose own package reads other fields of the record, while one or more declared fields have zero readers in the defining package/stratum and all readers live in distinct upper package(s)/stratum(s)', 'Parking upper-layer-only fields on a lower-layer carrier record forces lower layers to bridge or erase upper-layer types; relocate the field group to the upper-layer package(s) that actually read it.', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.ATTRIBUTE_PROBE,))
    def _match_carrier_specs(self, class_index: CompactClassFamilyIndex, projections: Sequence[IdenBoundaryModuleProjection], in_scope_paths: frozenset[str], effective_reflected: frozenset[str], projected_reads: dict[str, set[str]]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        reader_mods_by_attr: dict[str, set[str]] = defaultdict(set, {f: set(ms) for f, ms in projected_reads.items()})
        substantive_mods_by_attr: dict[str, set[str]] = defaultdict(set, {f: set(ms) for f, ms in projected_reads.items()})
        declared_pkgs_by_field: dict[str, set[str]] = defaultdict(set)
        for proj in projections:
            pkg = package_of_module(proj.module_name) or proj.module_name
            for attr in proj.attr_load_reads: reader_mods_by_attr[attr].add(proj.module_name)
            for attr in (proj.substantive_attr_reads or proj.attr_load_reads): substantive_mods_by_attr[attr].add(proj.module_name)
            for c in proj.carrier_classes:
                if not (c.is_excluded_carrier or c.uses_reflection):
                    for f in c.declared_fields: declared_pkgs_by_field[f].add(pkg)
            for s in proj.nominal_schemas:
                for f in s.field_names: declared_pkgs_by_field[f].add(pkg)
        stratum_graph = candidate if projections and (candidate := DeclaredRoot.stratum_graph_for(Path(projections[0].file_path))).has_strata else None
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for proj in sorted(projections, key=lambda item: item.file_path):
            if _path_outside_scope((proj.file_path,), in_scope_paths) or not (owner_pkg := package_of_module(proj.module_name)): continue
            owner_stratum = stratum_graph.stratum_for_module(proj.module_name) if stratum_graph is not None else None
            for c in proj.carrier_classes:
                if c.is_excluded_carrier or c.carrier_symbol in effective_reflected or ((indexed := class_index.classes_by_symbol.get(c.carrier_symbol)) is not None and indexed.is_abstract) or len(c.declared_fields) < 2: continue
                if not any(((rpkg := package_of_module(rm)) == owner_pkg or rpkg.startswith(f'{owner_pkg}.') for f in c.declared_fields for rm in reader_mods_by_attr.get(f, ()))): continue
                misplaced, ext_mods, ext_pkgs = ([], set(), set())
                for f in c.declared_fields:
                    if f.startswith('_') or not (readers := (substantive_mods_by_attr.get(f) or reader_mods_by_attr.get(f, set()))): continue
                    field_pkgs: set[str] = set()
                    in_owner_layer = False
                    for rm in readers:
                        rpkg = package_of_module(rm)
                        if rpkg == owner_pkg or rpkg.startswith(f'{owner_pkg}.') or (stratum_graph is not None and owner_stratum is not None and (rs := stratum_graph.stratum_for_module(rm)) is not None and (rs == owner_stratum or stratum_graph.allows(owner_stratum, rs))):
                            in_owner_layer = True
                            break
                        field_pkgs.add(rpkg or rm)
                    if not in_owner_layer and field_pkgs and not (declared_pkgs_by_field.get(f, set()) & field_pkgs):
                        misplaced.append(f)
                        ext_mods.update(readers)
                        ext_pkgs.update(field_pkgs)
                if not misplaced: continue
                f_prev = ', '.join((f'`{f}`' for f in misplaced[:5])) + (f' (+{len(misplaced) - 5} more)' if len(misplaced) > 5 else '')
                pkgs_s = sorted(ext_pkgs)
                p_prev = ', '.join((f'`{p}`' for p in pkgs_s[:4])) + (f' (+{len(pkgs_s) - 4} more)' if len(pkgs_s) > 4 else '')
                matches.append((f'`{c.location.symbol}` (in `{owner_pkg}`) parks field(s) {f_prev} with zero readers in `{owner_pkg}` — all {len(ext_mods)} production reader module(s) live in {p_prev}. Relocate this field group to the upper-layer package(s) rather than bridging it through `{c.location.symbol}`.', (c.location,)))
        return matches

__all__ = ('BarePrimitiveUnitScopeConflationDetector', 'BooleanCapabilityPatchDetector', 'CarrierClassRecord', 'ClassBoolFlagRecord', 'DeadDerivedCarrierReadRecord', 'DictKeyReadGroupRecord', 'DroppedCarrierFieldDetector', 'MisplacedCarrierFieldDetector', 'IdenBoundaryModuleFamily', 'IdenBoundaryModuleProjection', 'NominalSchemaRecord', 'RecordEmissionCallRecord', 'StringlyTypedWireReadDetector', 'UnitScopeConflationSiteRecord')
