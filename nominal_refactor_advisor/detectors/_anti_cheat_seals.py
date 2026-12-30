from __future__ import annotations
from metaclass_registry.mro_dispatch import MroDispatch, handles
from nominal_refactor_advisor.detectors._non_nominal_and_codec_guards import is_non_nominal_exception_allowed
from nominal_refactor_advisor.ast_tools import collected_family
import ast
from abc import abstractmethod
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum, IntEnum, StrEnum
from typing import Protocol
from nominal_refactor_advisor.ast_tools import ParsedModule, fast_ast_nodes, statements_without_docstring
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass
from nominal_refactor_advisor.class_symbols import _synthetic_dynamic_class_defs
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import SingleProjectionSpecDetector, finding_spec_template, path_outside_scope as _path_outside_scope
from nominal_refactor_advisor.detectors._non_nominal_and_codec_guards import FreeFunctionReceiverClusterDetector
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._slop_factories import CeremonyBoundWrapperDetector, SlopFactoryModuleFamily, SlopFactoryModuleProjection
from nominal_refactor_advisor.models import SourceLocation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.anti_cheat_codemods import evaluate_inline_delegating_wrapper_finding, evaluate_move_free_functions_finding
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import materialize_dynamic_factory_operation
from nominal_refactor_advisor.refactors.collapse_wrapper import CollapseSingleCallerWrapperOperation
from nominal_refactor_advisor.refactors.false_distinctions import ClassTargetFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer, PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.semantic_match import as_ast, is_classvar_annotation as _is_classvar_annotation, is_load_context
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.value_graph import FastSlottedState
_MAX_FACADE_FIELDS = 3
_MAX_FACADE_CALL_SITES = 2
_MIN_FACADE_DELEGATION_RATIO = 0.7
_HIGH_FORWARDER_HOST_MIN_METHODS = 4
_HIGH_FORWARDER_HOST_MIN_RATIO = 0.8
_MIN_FREE_FUNC_PRIVATE_CLUSTER = 3
_EXCLUDED_BASE_MARKERS = frozenset({DeclaredFamily.__name__, 'NullMember', Protocol.__name__, Enum.__name__, IntEnum.__name__, StrEnum.__name__, 'ABC', 'Exception', 'BaseException'})
_AST_VISITOR_BASE_MARKERS = frozenset({'NodeVisitor', 'NodeTransformer'})
_REFLECTION_BUILTINS = frozenset({'getattr', 'hasattr', 'setattr'})
_REFLECTION_HOOK_METHODS = frozenset({'__init_subclass__', '__new__', '__getattr__', '__getattribute__', '__setattr__', '__delattr__', '__set_name__', '__getstate__', '__setstate__', '__reduce__', '__reduce_ex__', '__copy__', '__deepcopy__'})
_TEARDOWN_METHOD_NAMES = frozenset({'__del__', '__exit__', '__aexit__'})
_CLEANUP_CALL_TOKENS = frozenset({'close', 'unlink', 'remove', 'rmtree', 'shutdown', 'kill', 'terminate', 'cancel', 'stop', 'release', 'disconnect', 'flush', 'join', 'put_nowait', 'get_nowait', 'set_result', 'set_exception', 'cleanup', 'dispose', 'destroy'})
_LOGGING_CALL_TOKENS = frozenset({'debug', 'info', 'warning', 'warn', 'error', 'exception', 'critical', 'log', 'print', 'write', 'emit', 'record', 'report'})
_BROAD_EXCEPT_NAMES = frozenset({'Exception', 'BaseException'})
_LOOKUP_EXCEPT_NAMES = frozenset({'KeyError', 'ValueError', 'LookupError', 'AttributeError', 'TypeError'})
_IO_DESER_EXCEPT_NAMES = frozenset({'OSError', 'IOError', 'FileNotFoundError', 'PermissionError', 'TimeoutError', 'PickleError', 'EOFError', 'JSONDecodeError', 'UnicodeDecodeError', 'UnicodeError', 'ImportError', 'ModuleNotFoundError'})
_DECODER_CALL_PREFIXES = ('member_named', 'from_', 'parse_', 'decode_', 'resolve_', 'for_')
_METADATA_CLASSVAR_NAMES = frozenset({'affix', 'pattern_id', 'display_name', 'manifest_filename', 'item_type', 'spec', '__slots__', '__match_args__'})
_DYNAMIC_NAMESPACE_TARGET = '__dynamic_namespace__'
_NOOP_LIFECYCLE_METHODS = frozenset({'close', 'flush', 'reset', 'clear', 'noop', 'no_op', 'teardown', 'cleanup', 'shutdown', 'dispose'})
@dataclass(frozen=True, slots=True)
class FacadeCandidateRecord(FastSlottedState):
    class_symbol: str
    simple_name: str
    location: SourceLocation
    owner_field_name: str
    owner_type_name: str
    field_count: int
    is_frozen_slotted_two_field: bool
    non_dunder_method_count: int
    delegating_method_count: int
    has_independent_mutable_state: bool
    is_excluded_hierarchy: bool
    other_state_fields: tuple[str, ...] = ()
@dataclass(frozen=True, slots=True)
class PrivateAttrFreeFuncRecord(FastSlottedState):
    func_name: str
    location: SourceLocation
    first_param_type: str
    private_attrs: tuple[str, ...]
@dataclass(frozen=True, slots=True)
class ReflectionEscapeSiteRecord(FastSlottedState):
    builtin_name: str
    target_type_name: str
    attr_literal: str
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class SilentExceptSiteRecord(FastSlottedState):
    caught_names: tuple[str, ...]
    fallback_kind: str
    wraps_nominal_decoder: bool
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class ClassVarTagRecord(FastSlottedState):
    class_symbol: str
    attr_name: str
    value_repr: str
    is_explicit_classvar: bool
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class ClassMethodBodyRecord(FastSlottedState):
    class_symbol: str
    method_name: str
    is_noop: bool
    is_abstract_or_protocol: bool
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class AttrBranchSiteRecord(FastSlottedState):
    attr_name: str
    compared_values: tuple[str, ...]
    location: SourceLocation
@dataclass(frozen=True, slots=True)
class DynamicClassFactorySiteRecord(FastSlottedState):
    factory_name: str
    synthesized_name: str
    location: SourceLocation

@dataclass(frozen=True, slots=True)
class AntiCheatSealsModuleProjection(FastSlottedState):
    file_path: str
    module_name: str
    facade_candidates: tuple[FacadeCandidateRecord, ...]
    private_attr_free_funcs: tuple[PrivateAttrFreeFuncRecord, ...]
    reflection_sites: tuple[ReflectionEscapeSiteRecord, ...]
    silent_except_sites: tuple[SilentExceptSiteRecord, ...]
    classvar_tags: tuple[ClassVarTagRecord, ...]
    class_methods: tuple[ClassMethodBodyRecord, ...]
    attr_branch_sites: tuple[AttrBranchSiteRecord, ...]
    dynamic_class_factories: tuple[DynamicClassFactorySiteRecord, ...] = ()

def _annotation_simple_name(node: ast.expr | None) -> str | None:
    match node:
        case ast.Name(): return node.id
        case ast.Attribute(): return node.attr
        case ast.Constant(value=str() as raw):
            raw = raw.strip()
            return (parts[0].rsplit('.', 1)[-1].split('[', 1)[0] if len((parts := [p.strip() for p in raw.split('|') if p.strip() != 'None'])) == 1 else None) if '|' in raw else raw.rsplit('.', 1)[-1].split('[', 1)[0]
        case ast.Subscript():
            return (_annotation_simple_name(node.slice.elts[0]) if isinstance(node.slice, ast.Tuple) and node.slice.elts else _annotation_simple_name(node.slice)) if (base := _annotation_simple_name(node.value)) in {'Optional', 'Annotated', 'Final', 'ClassVar'} else base
        case ast.BinOp(op=ast.BitOr()):
            left, right = (_annotation_simple_name(node.left), _annotation_simple_name(node.right))
            return right if left == 'None' else left if right == 'None' else None
    return None

def _non_bool_constant_repr(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant): return None if isinstance(node.value, bool) or not isinstance(node.value, (str, int)) else repr(node.value)
    return f'{node.value.id}.{node.attr}' if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id and node.value.id[0].isupper() and not node.attr.startswith('_') else None

def _method_delegates_to_owner(method: ast.FunctionDef | ast.AsyncFunctionDef, owner_field: str) -> bool:
    if len((stmts := statements_without_docstring(method.body))) != 1: return False
    if isinstance((stmt := stmts[0]), (ast.Expr, ast.Return)):
        expr: ast.AST | None = stmt.value
        if isinstance(expr, ast.Await): expr = expr.value
        if isinstance(expr, ast.Call): expr = expr.func
    elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1: expr = stmt.targets[0]
    elif isinstance(stmt, ast.AugAssign): expr = stmt.target
    else: return False
    return isinstance(expr, ast.Attribute) and ast.unparse(expr.value) == f'self.{owner_field}'

def _extract_facade_candidate(stmt: ast.ClassDef, *, class_symbol: str, file_path: str) -> FacadeCandidateRecord | None:
    if any((_annotation_simple_name(base) in _EXCLUDED_BASE_MARKERS for base in stmt.bases)): return None
    fields: dict[str, str | None] = {}
    init_fn: ast.FunctionDef | None = None
    non_dunder_methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    for item in stmt.body:
        if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
            if not _is_classvar_annotation(item.annotation): fields[item.target.id] = _annotation_simple_name(item.annotation)
        elif isinstance(item, ast.FunctionDef) and item.name == '__init__': init_fn = item
        elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and not (item.name.startswith('__') and item.name.endswith('__')): non_dunder_methods.append(item)
    if init_fn is not None:
        param_types = {arg.arg: _annotation_simple_name(arg.annotation) for arg in init_fn.args.args[1:] + init_fn.args.kwonlyargs}
        for node in ast.walk(init_fn):
            if isinstance(node, ast.Assign):
                val_type = param_types.get(node.value.id) if isinstance(node.value, ast.Name) else None
                for t in node.targets:
                    if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self': fields.setdefault(t.attr, val_type)
            elif isinstance(node, ast.AnnAssign) and isinstance((t := node.target), ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self':
                fields.setdefault(t.attr, (_annotation_simple_name(node.annotation) or (param_types.get(node.value.id) if isinstance(node.value, ast.Name) else None)))
    if not 1 <= len(fields) <= _MAX_FACADE_FIELDS or not non_dunder_methods or not (typed_fields := [(fname, ftype) for fname, ftype in fields.items() if ftype is not None and ftype[0].isupper()]): return None
    owner_field, owner_type, delegating_count = max(((fname, ftype, sum((1 for m in non_dunder_methods if _method_delegates_to_owner(m, fname)))) for fname, ftype in typed_fields), key=lambda row: row[2])
    if delegating_count == 0: return None
    is_frozen_slotted = len(fields) == 2 and any((isinstance(dec, ast.Call) and _annotation_simple_name(dec.func) == 'dataclass' and (kw := {k.arg: isinstance(k.value, ast.Constant) and k.value.value is True for k in dec.keywords if k.arg is not None}).get('frozen') and kw.get('slots') for dec in stmt.decorator_list))
    mutates_other = any((isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == 'self' and t.attr != owner_field for m in non_dunder_methods for node in ast.walk(m) for t in (node.targets if isinstance(node, ast.Assign) else (node.target,) if isinstance(node, (ast.AugAssign, ast.AnnAssign)) else ())))
    return FacadeCandidateRecord(class_symbol=class_symbol, simple_name=stmt.name, location=SourceLocation(file_path, stmt.lineno, stmt.name), owner_field_name=owner_field, owner_type_name=owner_type, field_count=len(fields), is_frozen_slotted_two_field=is_frozen_slotted, non_dunder_method_count=len(non_dunder_methods), delegating_method_count=delegating_count, has_independent_mutable_state=mutates_other, is_excluded_hierarchy=False, other_state_fields=tuple((name for name in fields if name != owner_field)))

def _trivial_literal(node: ast.expr | None) -> str | None:
    if node is None: return 'None'
    if isinstance(node, ast.Constant): return 'None' if node.value is None else 'False' if node.value is False else '0' if node.value == 0 and not isinstance(node.value, bool) else '""' if node.value == '' else None
    return '()' if isinstance(node, ast.Tuple) and not node.elts else '[]' if isinstance(node, ast.List) and not node.elts else '{}' if isinstance(node, ast.Dict) and not node.keys else None

def _is_noop_method_body(body: Sequence[ast.stmt]) -> bool:
    if not (stmts := statements_without_docstring(body)): return True
    if len(stmts) != 1: return False
    only = stmts[0]
    return isinstance(only, ast.Pass) or (isinstance(only, ast.Expr) and isinstance(only.value, ast.Constant) and only.value.value is Ellipsis) or (isinstance(only, ast.Return) and only.value is None)

def _silent_handler_fallback_kind(body: Sequence[ast.stmt]) -> str | None:
    if any((isinstance(n, ast.Raise) or (isinstance(n, ast.Call) and (name := _annotation_simple_name(n.func)) and name.lower() in _LOGGING_CALL_TOKENS) for stmt in body for n in ast.walk(stmt))): return None
    if not (stmts := statements_without_docstring(body)) or len(stmts) > 2: return None
    if isinstance((last := stmts[-1]), ast.Pass): return 'pass'
    if isinstance(last, ast.Continue): return 'continue'
    if isinstance(last, ast.Break): return 'break'
    if isinstance(last, ast.Return): return f'return {lit}' if (lit := _trivial_literal(last.value)) is not None else None
    return f'assign {lit}' if len(stmts) == 1 and isinstance(last, ast.Assign) and (lit := _trivial_literal(last.value)) is not None else None

def _is_branch_compare_op(op: ast.cmpop) -> bool:
    return bool(as_ast(op, ast.Eq) or as_ast(op, ast.NotEq)) or bool(as_ast(op, ast.In) or as_ast(op, ast.NotIn))


def _compared_attribute_name(expr: ast.expr) -> str:
    attr = as_ast(expr, ast.Attribute)
    if attr:
        return attr.attr
    call = as_ast(expr, ast.Call)
    if call and not call.keywords:
        if len(call.args) == 1:
            fn_nm = as_ast(call.func, ast.Name)
            if fn_nm and fn_nm.id == 'str':
                inner_attr = as_ast(call.args[0], ast.Attribute)
                if inner_attr:
                    return inner_attr.attr
    return ''


def _dict_subscript_escape_records(
    nodes: Sequence[ast.AST],
    var_types: dict[str, str],
    file_path: str,
    symbol_name: str,
    skip_lines: frozenset[int],
) -> list[ReflectionEscapeSiteRecord]:
    found: list[ReflectionEscapeSiteRecord] = []
    for node in nodes:
        sub = as_ast(node, ast.Subscript)
        if not sub or not is_load_context(sub.ctx):
            continue
        if sub.lineno in skip_lines:
            continue
        attr = as_ast(sub.value, ast.Attribute)
        if not attr or attr.attr != '__dict__':
            continue
        key_repr = ast.unparse(sub.slice)
        unq = key_repr.strip('\'"')
        if unq.startswith('__') and unq.endswith('__'):
            continue
        recv_nm = as_ast(attr.value, ast.Name)
        target_t = var_types[recv_nm.id] if (recv_nm and recv_nm.id in var_types) else _DYNAMIC_NAMESPACE_TARGET
        found.append(ReflectionEscapeSiteRecord('__dict__[...]', target_t, key_repr, SourceLocation(file_path, sub.lineno, symbol_name)))
    return found


def _collect_fn_seals(fn: ast.FunctionDef | ast.AsyncFunctionDef, fn_nodes: Sequence[ast.AST], *, enclosing_class_name: str | None, file_path: str, has_reflection: bool, has_except: bool, reflections: list[ReflectionEscapeSiteRecord], silent_excepts: list[SilentExceptSiteRecord]) -> None:
    if has_reflection and fn.name not in _REFLECTION_HOOK_METHODS:
        var_types: dict[str, str] = {'self': enclosing_class_name} if enclosing_class_name is not None else {}
        var_types.update({arg.arg: tname for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs) if (tname := _annotation_simple_name(arg.annotation)) and tname[0].isupper()})
        raw_calls: list[tuple[str, str, str, int]] = []
        for node in fn_nodes:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and (tname := _annotation_simple_name(node.annotation)) and tname[0].isupper(): var_types[node.target.id] = tname
            elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and (cname := _annotation_simple_name(node.value.func)) and cname[0].isupper():
                for target in node.targets:
                    if isinstance(target, ast.Name): var_types[target.id] = cname
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _REFLECTION_BUILTINS and len(node.args) >= 2 and isinstance(node.args[0], ast.Name) and isinstance(node.args[1], ast.Constant) and isinstance(node.args[1].value, str) and not (node.args[1].value.startswith('__') and node.args[1].value.endswith('__')):
                raw_calls.append((node.func.id, node.args[0].id, node.args[1].value, node.lineno))
        reflections.extend((ReflectionEscapeSiteRecord(b, ttype, alit, SourceLocation(file_path, ln, fn.name)) for b, tid, alit, ln in raw_calls if (ttype := var_types.get(tid))))
        reflections.extend(_dict_subscript_escape_records(fn_nodes, var_types, file_path, fn.name, frozenset()))
    if has_except and fn.name not in _TEARDOWN_METHOD_NAMES:
        for node in fn_nodes:
            if not isinstance(node, ast.Try): continue
            body_calls = [name for s in node.body for n in ast.walk(s) if isinstance(n, ast.Call) and (name := _annotation_simple_name(n.func))]
            if any((name.lower() in _CLEANUP_CALL_TOKENS for name in body_calls)): continue
            wraps_decoder = any((name.startswith(_DECODER_CALL_PREFIXES) for name in body_calls))
            for handler in node.handlers:
                caught = ('BaseException',) if handler.type is None else tuple((n for elt in handler.type.elts if (n := _annotation_simple_name(elt)))) if isinstance(handler.type, ast.Tuple) else ((name,) if (name := _annotation_simple_name(handler.type)) else ())
                if not caught: continue
                caught_set = set(caught)
                if (caught_set & _BROAD_EXCEPT_NAMES or (wraps_decoder and (caught_set & _LOOKUP_EXCEPT_NAMES) and not (caught_set & _IO_DESER_EXCEPT_NAMES))) and (fallback_kind := _silent_handler_fallback_kind(handler.body)) is not None:
                    silent_excepts.append(SilentExceptSiteRecord(caught, fallback_kind, wraps_decoder, SourceLocation(file_path, handler.lineno, fn.name)))


class _EmptyDictProbe(MroDispatch):
    def __init__(self) -> None:
        self.is_empty_dict = False

    @handles(ast.Dict)
    def dict_node(self, node: ast.Dict) -> None:
        self.is_empty_dict = len(node.keys) == 0

    @handles(object)
    def other(self, node: object) -> None:
        del node

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.dispatch_sync(node)
        return probe.is_empty_dict


class _StringValueCollector(MroDispatch):
    def __init__(self) -> None:
        self.texts: list[str] = []

    @handles(str)
    def str_val(self, val: str) -> None:
        self.texts.append(val)

    @handles(object)
    def other(self, val: object) -> None:
        del val


class _StringConstantProbe(MroDispatch):
    def __init__(self) -> None:
        self.texts: list[str] = []

    @handles(ast.Constant)
    def constant_node(self, node: ast.Constant) -> None:
        val_probe = _StringValueCollector()
        val_probe.dispatch_sync(node.value)
        self.texts.extend(val_probe.texts)

    @handles(object)
    def other(self, node: object) -> None:
        del node

    @classmethod
    def values_of(cls, node: ast.AST) -> list[str]:
        probe = cls()
        probe.dispatch_sync(node)
        return probe.texts


class _StarredCarrierTupleProbe(MroDispatch):
    def __init__(self) -> None:
        self.has_starred = False
        self.has_anchor = False

    @handles(ast.Starred)
    def starred_elt(self, node: ast.Starred) -> None:
        del node
        self.has_starred = True

    @handles(ast.Tuple)
    def tuple_node(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.dispatch_sync(elt)

    @handles(object)
    def anchor_elt(self, node: object) -> None:
        del node
        self.has_anchor = True

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        unparsed = ast.unparse(node)
        if unparsed.startswith("(") or "," in unparsed:
            probe.dispatch_sync(node)
        return probe.has_starred and probe.has_anchor


class _DunderNewReceiver(MroDispatch):
    def __init__(self) -> None:
        self.kinds: list[str] = []

    @handles(ast.Attribute)
    def attr_node(self, node: ast.Attribute) -> None:
        if node.attr != "__new__":
            return
        target = ast.unparse(node.value)
        if target == "type":
            self.kinds.append("type.__new__")
        elif target.startswith("super("):
            self.kinds.append("super.__new__")

    @handles(object)
    def other(self, node: object) -> None:
        del node

    @classmethod
    def kinds_of(cls, node: ast.AST) -> list[str]:
        probe = cls()
        probe.dispatch_sync(node)
        return probe.kinds


class _NewCallProbe(MroDispatch):
    def __init__(self, *, in_metaclass: bool, file_path: str) -> None:
        self.in_metaclass = in_metaclass
        self.file_path = file_path
        self.found: list[DynamicClassFactorySiteRecord] = []

    def _is_authenticated_mro_projection(
        self,
        receiver: str,
        const_names: list[str],
        bases_arg: ast.AST,
        ns_arg: ast.AST,
    ) -> bool:
        if receiver != "super.__new__" or not self.in_metaclass:
            return False
        if const_names or not _EmptyDictProbe.matches(ns_arg):
            return False
        return _StarredCarrierTupleProbe.matches(bases_arg)

    @handles(ast.Call)
    def call_node(self, node: ast.Call) -> None:
        if len(node.args) != 4 or node.keywords:
            return
        for receiver in _DunderNewReceiver.kinds_of(node.func):
            _, name_arg, bases_arg, ns_arg = node.args
            const_names = _StringConstantProbe.values_of(name_arg)
            if self._is_authenticated_mro_projection(receiver, const_names, bases_arg, ns_arg):
                return
            synth_name = const_names[0] if const_names else receiver
            self.found.append(
                DynamicClassFactorySiteRecord(
                    receiver,
                    synth_name,
                    SourceLocation(self.file_path, node.lineno, synth_name),
                )
            )

    @handles(object)
    def other(self, node: object) -> None:
        del node


class _MetaclassNewCallExtractor(MroDispatch):
    """Audits 4-arg ``type.__new__`` and metaclass ``super().__new__`` calls outside ``def __new__``."""

    _METACLASS_BASES = frozenset({"type", "ABCMeta"})

    def __init__(self, *, file_path: str) -> None:
        self.file_path = file_path
        self.in_metaclass = False
        self.in_dunder_new = False
        self.records: list[DynamicClassFactorySiteRecord] = []

    @handles(ast.Module)
    def visit_module(self, node: ast.Module) -> None:
        for stmt in node.body:
            self.dispatch_sync(stmt)

    @handles(ast.ClassDef)
    def visit_class(self, node: ast.ClassDef) -> None:
        prev_meta = self.in_metaclass
        self.in_metaclass = any(
            _annotation_simple_name(base) in self._METACLASS_BASES for base in node.bases
        )
        for item in node.body:
            self.dispatch_sync(item)
        self.in_metaclass = prev_meta

    @handles(ast.FunctionDef, ast.AsyncFunctionDef)
    def visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        prev_new = self.in_dunder_new
        self.in_dunder_new = prev_new or (self.in_metaclass and node.name == "__new__")
        if not self.in_dunder_new:
            for sub in fast_ast_nodes(node):
                if sub is not node:
                    probe = _NewCallProbe(in_metaclass=self.in_metaclass, file_path=self.file_path)
                    probe.dispatch_sync(sub)
                    self.records.extend(probe.found)
        self.in_dunder_new = prev_new

    @handles(object)
    def visit_other(self, node: object) -> None:
        del node

def _anti_cheat_seals_module_family_collect(parsed_module: ParsedModule) -> list[AntiCheatSealsModuleProjection]:
    if is_test_module_path(parsed_module.file_path):
        return []
    file_path, module_name, source = (parsed_module.file_path, parsed_module.module_name, parsed_module.source)
    has_reflection, has_except = ('__dict__' in source or any((token in source for token in _REFLECTION_BUILTINS)), 'except' in source)
    needs_fn_nodes = has_reflection or has_except
    facades: list[FacadeCandidateRecord] = []
    free_funcs: list[PrivateAttrFreeFuncRecord] = []
    reflections: list[ReflectionEscapeSiteRecord] = []
    silent_excepts: list[SilentExceptSiteRecord] = []
    classvar_tags: list[ClassVarTagRecord] = []
    class_methods: list[ClassMethodBodyRecord] = []
    attr_branches: list[AttrBranchSiteRecord] = []
    dyn_factories: list[DynamicClassFactorySiteRecord] = []
    _STDLIB_ENUM_FACTORIES = frozenset({'Enum', 'IntEnum', 'StrEnum'})
    _NESTED_DYN_FACTORIES = frozenset({'__build_class__', 'new_class', 'make_dataclass', 'declare_record', 'declare_records', 'declare_member', 'declare_members', 'declare_dataclass_member'})
    seen_dyn_lines: set[int] = set()
    for stmt in parsed_module.module.body:
        if (synths := _synthetic_dynamic_class_defs(stmt)):
            call_node = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.Expr)) and isinstance(stmt.value, ast.Call) else None
            callee = _annotation_simple_name(call_node.func) if call_node is not None else 'register_member'
            if callee in _STDLIB_ENUM_FACTORIES: continue
            seen_dyn_lines.add(stmt.lineno)
            for syn in synths:
                dyn_factories.append(DynamicClassFactorySiteRecord(callee or 'dynamic_factory', syn.name, SourceLocation(file_path, stmt.lineno, syn.name)))
    for node in fast_ast_nodes(parsed_module.module):
        if isinstance(node, ast.Call) and node.lineno not in seen_dyn_lines:
            callee = _annotation_simple_name(node.func)
            if (callee == 'type' and len(node.args) == 3 and not node.keywords) or callee in _NESTED_DYN_FACTORIES:
                seen_dyn_lines.add(node.lineno)
                synth_name = arg.value if len(node.args) > (idx := int(callee == '__build_class__')) and isinstance((arg := node.args[idx]), ast.Constant) and isinstance(arg.value, str) else (callee or 'dynamic_factory')
                dyn_factories.append(DynamicClassFactorySiteRecord(callee, synth_name, SourceLocation(file_path, node.lineno, synth_name)))
        cmp_node = as_ast(node, ast.Compare)
        if cmp_node and any((_is_branch_compare_op(op) for op in cmp_node.ops)):
            attr_name = _compared_attribute_name(cmp_node.left)
            if attr_name and attr_name not in _METADATA_CLASSVAR_NAMES:
                if not (attr_name.startswith('__') and attr_name.endswith('__')):
                    cmp_vals: list[str] = []
                    for comp in cmp_node.comparators:
                        vr = _non_bool_constant_repr(comp)
                        if vr:
                            cmp_vals.append(vr)
                            continue
                        seq_node = as_ast(comp, ast.Tuple) or as_ast(comp, ast.List) or as_ast(comp, ast.Set)
                        if seq_node:
                            for elt in seq_node.elts:
                                evr = _non_bool_constant_repr(elt)
                                if evr:
                                    cmp_vals.append(evr)
                    if cmp_vals:
                        attr_branches.append(AttrBranchSiteRecord(attr_name, tuple(cmp_vals), SourceLocation(file_path, cmp_node.lineno, attr_name)))

    def visit_body(statements: Sequence[ast.stmt], class_stack: tuple[str, ...]) -> None:
        for stmt in statements:
            if isinstance(stmt, ast.ClassDef):
                next_stack = (*class_stack, stmt.name)
                class_symbol = f"{module_name}.{'.'.join(next_stack)}"
                is_proto_or_abc = any((_annotation_simple_name(base) in _EXCLUDED_BASE_MARKERS for base in stmt.bases))
                if (facade := _extract_facade_candidate(stmt, class_symbol=class_symbol, file_path=file_path)) is not None:
                    facades.append(facade)
                nested_classes: list[ast.stmt] = []
                for item in stmt.body:
                    if isinstance(item, ast.ClassDef):
                        nested_classes.append(item)
                    elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                        attr_name = item.target.id
                        is_bool_ann = _annotation_simple_name(item.annotation.slice if isinstance(item.annotation, ast.Subscript) and _annotation_simple_name(item.annotation.value) == 'ClassVar' else item.annotation) == 'bool'
                        if _is_classvar_annotation(item.annotation) and (not is_bool_ann) and (attr_name not in _METADATA_CLASSVAR_NAMES) and (not attr_name.startswith('__')) and ((val_repr := _non_bool_constant_repr(item.value)) is not None):
                            classvar_tags.append(ClassVarTagRecord(class_symbol, attr_name, val_repr, True, SourceLocation(file_path, item.lineno, f'{stmt.name}.{attr_name}')))
                    elif isinstance(item, ast.Assign) and len(item.targets) == 1 and isinstance((target := item.targets[0]), ast.Name) and (target.id not in _METADATA_CLASSVAR_NAMES) and (not target.id.startswith('__')) and ((val_repr := _non_bool_constant_repr(item.value)) is not None):
                        classvar_tags.append(ClassVarTagRecord(class_symbol, target.id, val_repr, False, SourceLocation(file_path, item.lineno, f'{stmt.name}.{target.id}')))
                    elif isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if needs_fn_nodes:
                            _collect_fn_seals(item, fast_ast_nodes(item), enclosing_class_name=stmt.name, file_path=file_path, has_reflection=has_reflection, has_except=has_except, reflections=reflections, silent_excepts=silent_excepts)
                        if not (item.name.startswith('__') and item.name.endswith('__')):
                            class_methods.append(ClassMethodBodyRecord(class_symbol, item.name, _is_noop_method_body(item.body), is_proto_or_abc or any((_annotation_simple_name(dec) in {'abstractmethod', 'overload'} for dec in item.decorator_list)), SourceLocation(file_path, item.lineno, f'{stmt.name}.{item.name}')))
                if nested_classes:
                    visit_body(nested_classes, next_stack)
            elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                p0_arg, tname = ('', None)
                if not class_stack and (not (stmt.name.startswith('__') and stmt.name.endswith('__'))) and (all_pos := (*stmt.args.posonlyargs, *stmt.args.args)) and (cand := _annotation_simple_name(all_pos[0].annotation)) and cand[0].isupper():
                    p0_arg, tname = (all_pos[0].arg, cand)
                if needs_fn_nodes or p0_arg:
                    stmt_nodes = fast_ast_nodes(stmt)
                    if needs_fn_nodes:
                        _collect_fn_seals(stmt, stmt_nodes, enclosing_class_name=None, file_path=file_path, has_reflection=has_reflection, has_except=has_except, reflections=reflections, silent_excepts=silent_excepts)
                    if p0_arg and tname and (priv_attrs := sorted({n.attr for n in stmt_nodes if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and (n.value.id == p0_arg) and n.attr.startswith('_') and (not (n.attr.startswith('__') and n.attr.endswith('__')))})):
                        free_funcs.append(PrivateAttrFreeFuncRecord(stmt.name, SourceLocation(file_path, stmt.lineno, stmt.name), tname, tuple(priv_attrs)))
    meta_new_extractor = _MetaclassNewCallExtractor(file_path=file_path)
    meta_new_extractor.dispatch_sync(parsed_module.module)
    for rec in meta_new_extractor.records:
        if rec.location.line not in seen_dyn_lines:
            seen_dyn_lines.add(rec.location.line)
            dyn_factories.append(rec)
    visit_body(parsed_module.module.body, ())
    if '__dict__' in source:
        hook_lines: set[int] = set()
        for n_hook in fast_ast_nodes(parsed_module.module):
            fn_hook = as_ast(n_hook, ast.FunctionDef) or as_ast(n_hook, ast.AsyncFunctionDef)
            if fn_hook and fn_hook.name in _REFLECTION_HOOK_METHODS:
                end_ln = fn_hook.end_lineno or fn_hook.lineno
                hook_lines.update(range(fn_hook.lineno, end_ln + 1))
        covered_ref_lines = frozenset((r.location.line for r in reflections)) | frozenset(hook_lines)
        reflections.extend(_dict_subscript_escape_records(fast_ast_nodes(parsed_module.module), {}, file_path, module_name, covered_ref_lines))
    dedup_excepts = tuple({(e.location.file_path, e.location.line): e for e in reversed(silent_excepts)}.values())[::-1]
    dedup_refs = tuple({(r.location.file_path, r.location.line, r.attr_literal): r for r in reversed(reflections)}.values())[::-1]
    return [AntiCheatSealsModuleProjection(file_path, module_name, tuple(facades), tuple(free_funcs), dedup_refs, dedup_excepts, tuple(classvar_tags), tuple(class_methods), tuple(attr_branches), tuple(dyn_factories))]
AntiCheatSealsModuleFamily = collected_family('AntiCheatSealsModuleFamily', _anti_cheat_seals_module_family_collect, item_type=AntiCheatSealsModuleProjection, focused_report_local_only=False)

def _is_repo_nominal_class(simple_name: str, class_index: CompactClassFamilyIndex) -> CompactIndexedClass | None:
    return next((cls for sym in class_index.symbols_by_simple_name.get(simple_name, ()) if (cls := class_index.classes_by_symbol.get(sym)) is not None and Protocol.__name__ not in {b.rsplit('.', 1)[-1] for b in cls.declared_base_names}), None)

def _has_base_marker(cls: CompactIndexedClass, class_index: CompactClassFamilyIndex, markers: frozenset[str]) -> bool:
    return any(({b.rsplit('.', 1)[-1] for b in c.declared_base_names} & markers for sym in (cls.symbol, *class_index.ancestor_symbols(cls.symbol)) if (c := class_index.classes_by_symbol.get(sym)) is not None))

class _AntiCheatSealDetector(SingleProjectionSpecDetector[AntiCheatSealsModuleProjection]):
    primary_projection_family = AntiCheatSealsModuleFamily
    extra_projection_families = (SlopFactoryModuleFamily,)
    @abstractmethod
    def _match_specs(self, class_index: CompactClassFamilyIndex, seal_mods: Sequence[AntiCheatSealsModuleProjection], slop_mods: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]: raise NotImplementedError

class SingleOwnerPassthroughFacadeDetector(_AntiCheatSealDetector, ClassTargetFindingRecipeSynthesizer):
    detector_id = 'single_owner_passthrough_facade'
    recipe_reason = 'Fold single-owner pass-through facade onto its sole owner.'
    collapse_operation_type = CollapseSingleCallerWrapperOperation
    finding_spec = finding_spec_template(PatternId.SINGLE_OWNER_PASSTHROUGH_FACADE, 'Single-owner pass-through facade substitutes for a mixin or owner method', 'A delegating facade class wrapping a repo owner with no independent state and <= 2 call sites replaces horizontal mixin slicing with pass-through ceremony; fold the methods onto the owner or extract a stateful collaborator.', 'methods owned by the domain class or a cohesive collaborator with independent state', 'a single-owner pass-through facade class delegating to an owner reference', (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY, ObservationTag.INTERFACE_IDENTITY))
    def _match_specs(self, class_index: CompactClassFamilyIndex, seal_mods: Sequence[AntiCheatSealsModuleProjection], slop_mods: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        inst_by_name: dict[str, list[SourceLocation]] = defaultdict(list)
        for sm in slop_mods:
            for inst in sm.instantiations: inst_by_name[inst.called_name].append(inst.location)
        eligible: list[tuple[FacadeCandidateRecord, CompactIndexedClass, float, tuple[str, ...]]] = []
        facade_owner_by_symbol: dict[str, tuple[str, str]] = {}
        for mod in seal_mods:
            for cand in mod.facade_candidates:
                if cand.is_frozen_slotted_two_field or cand.has_independent_mutable_state or cand.non_dunder_method_count < 2 or cand.delegating_method_count < 2 or (ratio := cand.delegating_method_count / cand.non_dunder_method_count) < _MIN_FACADE_DELEGATION_RATIO or (cls_info := class_index.classes_by_symbol.get(cand.class_symbol)) is None or _has_base_marker(cls_info, class_index, _EXCLUDED_BASE_MARKERS) or class_index.descendant_symbols(cand.class_symbol) or (owner_cls := _is_repo_nominal_class(cand.owner_type_name, class_index)) is None:
                    continue
                extra_fields = list(cand.other_state_fields)
                if (dc_fields := class_index.standard_dataclass_fields(cand.class_symbol)) is not None:
                    extra_fields.extend((fname for fname, _owner_sym, _decl in dc_fields if fname != cand.owner_field_name and fname not in extra_fields))
                if 1 + len(extra_fields) > _MAX_FACADE_FIELDS: continue
                facade_owner_by_symbol[cand.class_symbol] = (cand.simple_name, owner_cls.symbol)
                eligible.append((cand, owner_cls, ratio, tuple(extra_fields)))
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for cand, owner_cls, ratio, extra_state_fields in eligible:
            hop_chain, seen_syms, cur_sym = ([cand.simple_name, owner_cls.simple_name], {cand.class_symbol, owner_cls.symbol}, owner_cls.symbol)
            while cur_sym in facade_owner_by_symbol:
                _, next_sym = facade_owner_by_symbol[cur_sym]
                if next_sym in seen_syms or (next_cls := class_index.classes_by_symbol.get(next_sym)) is None: break
                seen_syms.add(next_sym)
                hop_chain.append(next_cls.simple_name)
                cur_sym = next_sym
            is_multi_hop = len(hop_chain) >= 3
            is_high_forwarder_host = cand.delegating_method_count >= _HIGH_FORWARDER_HOST_MIN_METHODS and ratio >= _HIGH_FORWARDER_HOST_MIN_RATIO
            call_sites = inst_by_name.get(cand.simple_name, [])
            if (not (is_multi_hop or is_high_forwarder_host) and len(call_sites) > _MAX_FACADE_CALL_SITES) or _path_outside_scope((cand.location.file_path, *(loc.file_path for loc in call_sites)), in_scope_paths): continue
            state_clause = f"alongside independent state field(s) ({', '.join((f'`{name}`' for name in extra_state_fields))})" if extra_state_fields else 'with no independent state'
            matches.append((f"Multi-hop pass-through chain `{' -> '.join(hop_chain)}`: `{cand.simple_name}` holds `{cand.owner_field_name}: {cand.owner_type_name}` {state_clause} ({cand.delegating_method_count}/{cand.non_dunder_method_count} methods delegate, {len(call_sites)} call site(s)): collapse intermediate pass-through hop(s) directly onto the underlying authority." if is_multi_hop else f'High-forwarder-ratio pass-through host `{cand.simple_name}` holds `{cand.owner_field_name}: {cand.owner_type_name}` {state_clause} ({cand.delegating_method_count}/{cand.non_dunder_method_count} methods delegate, {len(call_sites)} call site(s)): fold forwarding methods onto the owner or expose the owner directly.' if is_high_forwarder_host and len(call_sites) > _MAX_FACADE_CALL_SITES else f'Pass-through facade `{cand.simple_name}` holds `{cand.owner_field_name}: {cand.owner_type_name}` {state_clause} ({cand.delegating_method_count}/{cand.non_dunder_method_count} methods delegate, {len(call_sites)} call site(s)): fold these methods onto the owner or extract a real stateful collaborator.', (cand.location, *call_sites[:2])))
        return matches

class PrivateAttrFreeFunctionDumpDetector(_AntiCheatSealDetector):
    detector_id = 'private_attr_free_function_dump'
    finding_spec = finding_spec_template(PatternId.PRIVATE_ATTR_FREE_FUNCTION_DUMP, "Free-function cluster reaches into a repo class's private `_` attributes", 'Multiple top-level free functions in one module taking the same repo class as argument 1 and reaching into its private `_` attributes horizontally slice the class without ownership; move them onto the owner or a cohesive collaborator.', 'methods encapsulated on the owning class or an explicit composed collaborator', "a module cluster of free functions reaching into another class's private attributes", (CapabilityTag.TYPE_LINEAGE, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.INTERFACE_IDENTITY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, seal_mods: Sequence[AntiCheatSealsModuleProjection], slop_mods: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for mod in seal_mods:
            if in_scope_paths and mod.file_path not in in_scope_paths: continue
            by_owner: dict[str, list[PrivateAttrFreeFuncRecord]] = defaultdict(list)
            for rec in mod.private_attr_free_funcs:
                if _is_repo_nominal_class(rec.first_param_type, class_index) is not None: by_owner[rec.first_param_type].append(rec)
            for owner_type, recs in sorted(by_owner.items()):
                if len(recs) >= _MIN_FREE_FUNC_PRIVATE_CLUSTER:
                    attr_str = ', '.join((f'`{a}`' for a in sorted({attr for r in recs for attr in r.private_attrs})[:4]))
                    matches.append((f'{len(recs)} top-level free functions in `{mod.module_name}` take `{owner_type}` as arg 1 and reach into private attributes ({attr_str}): move this behavior onto the owning class or an explicit composed collaborator.', tuple((r.location for r in recs[:4]))))
        return matches

class NominalReflectionEscapeDetector(_AntiCheatSealDetector):
    detector_id = 'nominal_reflection_escape'
    finding_spec = finding_spec_template(PatternId.NOMINAL_REFLECTION_ESCAPE, 'Literal-attribute reflection bypasses a repo nominal type', 'Literal-string `getattr`/`hasattr`/`setattr` on a repo-owned nominal type bypasses static typing and silently hides missing attributes; use direct attribute access, a `Protocol`, or subtype dispatch.', 'direct typed attribute access or explicit Protocol/subtype dispatch', 'literal-string getattr/hasattr/setattr on a statically typed repo nominal class', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.INTERFACE_IDENTITY,))
    def _match_specs(self, class_index, seal_mods, slop_mods, in_scope_paths):
        out: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for mod in seal_mods:
            if _path_outside_scope((mod.file_path,), in_scope_paths):
                continue
            for site in mod.reflection_sites:
                if site.target_type_name == _DYNAMIC_NAMESPACE_TARGET:
                    out.append((f'Dynamic namespace lookup `{site.builtin_name}` (`{site.attr_literal}`) bypasses static symbol and attribute resolution: replace `.__dict__[...]` reflection with explicit nominal imports, typed registries, or direct attribute access.', (site.location,)))
                elif _is_repo_nominal_class(site.target_type_name, class_index):
                    out.append((f'`{site.builtin_name}(..., {site.attr_literal!r})` on repo nominal type `{site.target_type_name}` bypasses static typing: replace with direct typed attribute access, a `Protocol`, or explicit subtype dispatch.', (site.location,)))
        return out
class SilentExceptFallbackSwallowDetector(_AntiCheatSealDetector):
    detector_id = 'silent_except_fallback_swallow'
    finding_spec = finding_spec_template(PatternId.SILENT_EXCEPT_FALLBACK_SWALLOW, 'Silent `except` handler swallows failures into a trivial fallback', 'A silent `except` handler catching broad `Exception` or nominal-decoder failures and returning `None`/empty defaults recreates silent opt-out bugs; propagate the error, log/surface it, or return a typed error union.', 'explicit error propagation or typed error/result handling without silent swallowing', 'broad or nominal-decoder `except` handler silently falling back to a trivial literal', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.ENUMERATION), (ObservationTag.PARTIAL_VIEW,))
    def _match_specs(self, class_index, seal_mods, slop_mods, in_scope_paths): return [(f"Silent `except ({', '.join(site.caught_names)})`{(' around a nominal lookup/decoder' if site.wraps_nominal_decoder else '')} swallows failure via `{site.fallback_kind}` without logging or re-raising: propagate the error or return an explicit typed error/result.", (site.location,)) for mod in seal_mods if not (in_scope_paths and mod.file_path not in in_scope_paths) for site in mod.silent_except_sites]

class BaseClassVarDiscriminantOrNoopOptOutDetector(_AntiCheatSealDetector):
    detector_id = 'base_classvar_discriminant_or_noop_optout'
    finding_spec = finding_spec_template(PatternId.BASE_CLASSVAR_DISCRIMINANT_OR_NOOP_OPTOUT, 'Base `ClassVar` discriminant tag or silent no-op subclass override', 'Base hierarchies must not bypass subtype contracts with non-boolean `ClassVar` discriminant tags branched on by consumers or concrete subclass no-op method overrides; remove the unused hook from the base or collapse the family — do NOT add a new intermediate base/mixin class solely to delete a 1-2 line no-op (negative MDL).', 'distinct nominal subtypes or capability protocols without tag opt-outs or no-op overrides', 'base ClassVar discriminant tag branched on by consumers or silent no-op subclass override', (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLOSED_FAMILY_DISPATCH), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, seal_mods: Sequence[AntiCheatSealsModuleProjection], slop_mods: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        tags_by_class: dict[str, dict[str, ClassVarTagRecord]] = defaultdict(dict)
        methods_by_class: dict[str, dict[str, ClassMethodBodyRecord]] = defaultdict(dict)
        noop_methods_by_class: dict[str, dict[str, ClassMethodBodyRecord]] = defaultdict(dict)
        branches_by_attr: dict[str, list[AttrBranchSiteRecord]] = defaultdict(list)
        for mod in seal_mods:
            for tag in mod.classvar_tags: tags_by_class[tag.class_symbol][tag.attr_name] = tag
            for meth in mod.class_methods:
                methods_by_class[meth.class_symbol][meth.method_name] = meth
                if meth.is_noop and not meth.is_abstract_or_protocol: noop_methods_by_class[meth.class_symbol][meth.method_name] = meth
            for br in mod.attr_branch_sites: branches_by_attr[br.attr_name].append(br)
        excluded_cache: dict[str, bool] = {}
        def _is_excluded(sym: str) -> bool:
            if (cached := excluded_cache.get(sym)) is not None: return cached
            cls_decl = class_index.classes_by_symbol.get(sym)
            val = cls_decl is None or _has_base_marker(cls_decl, class_index, _EXCLUDED_BASE_MARKERS)
            excluded_cache[sym] = val
            return val
        matches: list[tuple[str, tuple[SourceLocation, ...]]] = []
        for base_sym, base_tags in sorted(tags_by_class.items()):
            if _is_excluded(base_sym) or not (descendants := class_index.descendant_symbols(base_sym)): continue
            base_cls = class_index.classes_by_symbol[base_sym]
            for attr_name, base_tag in sorted(base_tags.items()):
                if not base_tag.is_explicit_classvar or not (flipped := [tags_by_class[d][attr_name] for d in sorted(descendants) if attr_name in tags_by_class.get(d, {}) and tags_by_class[d][attr_name].value_repr != base_tag.value_repr]): continue
                declared_vals = {base_tag.value_repr, *(f.value_repr for f in flipped)}
                if not (branch_locs := [br.location for br in branches_by_attr.get(attr_name, ()) if declared_vals.intersection(br.compared_values)]) or _path_outside_scope((base_tag.location.file_path, *(f.location.file_path for f in flipped), *(loc.file_path for loc in branch_locs[:2])), in_scope_paths): continue
                matches.append((f'Base `{base_cls.simple_name}` declares non-boolean `ClassVar` discriminant `{attr_name}` (default {base_tag.value_repr}, overridden in {len(flipped)} subclass(es) and branched on at {len(branch_locs)} site(s)): split into distinct nominal subtypes or a capability protocol.', (base_tag.location, flipped[0].location, branch_locs[0])))
        emitted_branch_locs = {ev_loc for _msg, ev_tuple in matches for ev_loc in ev_tuple}
        for br in branches_by_attr.get('declared_name', ()):
            if br.location in emitted_branch_locs:
                continue
            if _path_outside_scope((br.location.file_path,), in_scope_paths):
                continue
            vals_preview = ', '.join(br.compared_values[:3])
            matches.append((f'String comparison against nominal family discriminant `.declared_name` ({vals_preview}) bypasses Rung-5 subtype dispatch: replace `.declared_name` branching with a polymorphic method on the `DeclaredFamily` root.', (br.location,)))
        if not (leaf_noop_classes := {desc_sym: noop_map for desc_sym, noop_map in noop_methods_by_class.items() if not _is_excluded(desc_sym) and not class_index.descendant_symbols(desc_sym)}): return matches
        for base_sym, base_methods in sorted(methods_by_class.items()):
            if _is_excluded(base_sym) or not (descendants := class_index.descendant_symbols(base_sym)) or not (noop_descendants := sorted((d for d in descendants if d in leaf_noop_classes))): continue
            base_cls = class_index.classes_by_symbol[base_sym]
            if in_scope_paths and base_cls.file_path not in in_scope_paths and not (noop_descendants := [d for d in noop_descendants if class_index.classes_by_symbol[d].file_path in in_scope_paths]): continue
            for mname, base_m in sorted(base_methods.items()):
                if base_m.is_noop or base_m.is_abstract_or_protocol or mname in _NOOP_LIFECYCLE_METHODS or (mname.startswith('visit_') and _has_base_marker(base_cls, class_index, _AST_VISITOR_BASE_MARKERS)): continue
                for desc_sym in noop_descendants:
                    if (desc_m := leaf_noop_classes[desc_sym].get(mname)) is None or _path_outside_scope((base_m.location.file_path, desc_m.location.file_path), in_scope_paths): continue
                    matches.append((f'Concrete subclass `{class_index.classes_by_symbol[desc_sym].simple_name}.{mname}` overrides non-empty base method `{base_cls.simple_name}.{mname}` with a silent no-op: remove the unused hook from the base or collapse the family — do NOT add a new intermediate base/mixin class solely to delete a 1-2 line no-op (negative MDL).', (desc_m.location, base_m.location)))
        return matches

class DynamicClassFactoryDetector(_AntiCheatSealDetector, PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer):
    detector_id = 'dynamic_class_factory'
    finding_spec = finding_spec_template(PatternId.DYNAMIC_CLASS_FACTORY, 'Dynamic class factory launders nominal class inflation', 'Synthesizing nominal classes via 3-arg `type(...)`, `types.new_class(...)`, `dataclasses.make_dataclass(...)`, or `declare_*` / `@register_member` factories hides classitis from static analysis and readers; declare variants as explicit Python `class` statements in the multiple-inheritance lattice or nominal `Enum` / `AttributedStrEnum` / `RegisteredEnumMeta` members — never non-nominal instance tables, `_variant` tags, or `partial` aliases.', 'parameterized instances/tables for data variants or real Python `class` declarations for genuine authorities', 'dynamic class creation via type(name, bases, ns), types.new_class, make_dataclass, or declare_*/register_member', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.TYPE_LINEAGE), (ObservationTag.CLASS_FAMILY,))
    def _match_specs(self, class_index: CompactClassFamilyIndex, seal_mods: Sequence[AntiCheatSealsModuleProjection], slop_mods: Sequence[SlopFactoryModuleProjection], in_scope_paths: frozenset[str]) -> list[tuple[str, tuple[SourceLocation, ...]]]:
        return [(f'Dynamic class factory `{site.factory_name}` synthesizes nominal class `{site.synthesized_name}`: collapse data-only variants into parameterized instances/tables or declare a real Python `class` statement.', (site.location,)) for mod in seal_mods if not (in_scope_paths and mod.file_path not in in_scope_paths) for site in mod.dynamic_class_factories]

    def evaluate_recipe_for_finding(self, finding, context=None):
        if context is None or not finding.evidence:
            return self.rejected_evaluation('materializing a dynamic class factory requires source context', (NeededInput.PROOF,))
        loc = finding.evidence[0]
        if not loc.file_path or not loc.symbol:
            return self.rejected_evaluation('dynamic class factory finding lacks file_path or symbol', (NeededInput.PROOF,))

        def _prove_file_batch():
            file_op = materialize_dynamic_factory_operation(loc.file_path)
            return self.prove_operation_for_finding(
                finding,
                context,
                file_op,
                f'Materialize dynamic class factory declarations in `{loc.file_path}` into explicit Python `class` statements.',
                recipe_id=f'materialize-dynamic-factory-{file_op.operation_key()}',
            )

        ev = context.execution_snapshot().derived(('_dynamic_factory_file_recipe', loc.file_path), _prove_file_batch)
        if ev.recipe:
            return ev
        return self.prove_operation_for_finding(
            finding,
            context,
            materialize_dynamic_factory_operation(loc.file_path, loc.symbol),
            f'Materialize dynamic class factory `{loc.symbol}` into an explicit Python `class` declaration.',
        )

__all__ = ('AntiCheatSealsModuleFamily', 'AntiCheatSealsModuleProjection', 'AttrBranchSiteRecord', 'BaseClassVarDiscriminantOrNoopOptOutDetector', 'ClassMethodBodyRecord', 'ClassVarTagRecord', 'DynamicClassFactoryDetector', 'DynamicClassFactorySiteRecord', 'FacadeCandidateRecord', 'NominalReflectionEscapeDetector', 'PrivateAttrFreeFunctionDumpDetector', 'PrivateAttrFreeFuncRecord', 'ReflectionEscapeSiteRecord', 'SilentExceptFallbackSwallowDetector', 'SilentExceptSiteRecord', 'SingleOwnerPassthroughFacadeDetector')
class InlineDelegatingWrapperFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer):
    @classmethod
    def target_detector_types(cls): return (CeremonyBoundWrapperDetector, SingleOwnerPassthroughFacadeDetector)
    def evaluate_recipe_for_finding(self, finding, context=None): return self.rejected_evaluation('inlining a delegating wrapper requires source context', (NeededInput.PROOF,)) if context is None else evaluate_inline_delegating_wrapper_finding(self, finding, context)

class PrivateAttrFreeFunctionDumpFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, FindingRecipeSynthesizer):
    @classmethod
    def target_detector_types(cls): return (PrivateAttrFreeFunctionDumpDetector, FreeFunctionReceiverClusterDetector)
    def evaluate_recipe_for_finding(self, finding, context=None): return self.rejected_evaluation('moving free functions onto their owner class requires source context', (NeededInput.PROOF,)) if context is None else evaluate_move_free_functions_finding(self, finding, context)
