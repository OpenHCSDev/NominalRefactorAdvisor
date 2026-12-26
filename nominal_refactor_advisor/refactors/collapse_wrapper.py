from __future__ import annotations
from abc import ABC
import ast
import builtins
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
import re
from nominal_refactor_advisor.ast_field_decoders import PositionedAstNode, alias_names, declared_annotations, end_column_offsets, end_line_numbers, kwarg_parameters, optional_values, statement_start_line, vararg_parameters, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, visit_children
from nominal_refactor_advisor.class_index import PROPERTY_DECORATOR
from nominal_refactor_advisor.codemod_module_declarations import is_script_guard
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.compound_classitis import find_wrapper_tower_candidates
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _KNOWN_EMPTY_BASE_NAMES,
    _KNOWN_EMPTY_EXTERNAL_SYMBOLS,
    _TopLevelBindingsCollector,
    _ancestor_closure_for_symbols,
    _append_folded_member_edits,
    _apply_cross_file_import_edits,
    _base_simple_name,
    _class_declared_member_names_from_facts,
    _class_line_bounds,
    _collect_cross_file_imports,
    _dataclass_restricts_instance_writes,
    _declared_member_names,
    _format_from_import_lines,
    _is_dataclass_decorator,
    _is_docstring_or_pass,
    _is_empty_slots_stmt,
    _non_direct_import_refusal_reason,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
    _statement_name,
    _string_import_refusal_reason,
    _wrap_overlong_span_edits,
    reindent_source_lines,
)
from nominal_refactor_advisor.refactors.own_state_branch_answer import _DefaultFactoryFieldKeyword, _DefaultFieldKeyword, _InitFieldKeyword, _KwOnlyFieldKeyword
from nominal_refactor_advisor.refactors.sibling_override_block import NON_INSTANCE_METHOD_DECORATORS, _ClassMethodBinding, _StaticMethodBinding
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.semantic_match import as_ast, constant_bool, constant_str, decorator_leaf_name, is_ast, is_classvar_annotation as _is_classvar_annotation, is_load_context, is_store_context, is_write_context, iter_ast_nodes, name_id, tuple_or_list_elts

_TRIVIAL_WRAPPER_BASES: frozenset[str] = frozenset({'object', 'Generic', 'FastSlottedState', 'SemanticRecord', 'DataclassJsonReport'})
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_OBJECT_MEMBER_NAMES: frozenset[str] = frozenset(dir(object))
_MAX_EPHEMERAL_METHOD_FIELDS = 5
_INIT_METHOD_NAME = '__init__'
_POST_INIT_METHOD_NAME = '__post_init__'
_INIT_LIFECYCLE_METHODS: frozenset[str] = frozenset({_INIT_METHOD_NAME, _POST_INIT_METHOD_NAME})
_SLOTS_ATTR_NAME = '__slots__'
_PROPERTY_DECORATOR_NAME = PROPERTY_DECORATOR.rsplit('.', 1)[-1]
_EPHEMERAL_METHOD_DECORATORS: frozenset[str] = NON_INSTANCE_METHOD_DECORATORS | frozenset({_PROPERTY_DECORATOR_NAME})
_STATIC_DECORATOR_NAME = _StaticMethodBinding.decorator_name
_CLASSMETHOD_DECORATOR_NAME = _ClassMethodBinding.decorator_name
_FORBIDDEN_WRAPPER_DUNDERS: frozenset[str] = frozenset({'__init_subclass__', '__new__', '__del__', '__enter__', '__exit__', '__aenter__', '__aexit__', '__call__', '__getitem__', '__setitem__', '__delitem__', '__iter__', '__aiter__', '__next__', '__anext__', '__len__', '__bool__', '__contains__', '__eq__', '__ne__', '__lt__', '__le__', '__gt__', '__ge__', '__hash__', '__repr__', '__str__', '__format__', '__getattr__', '__setattr__', '__delattr__', '__getattribute__', '__copy__', '__deepcopy__', '__reduce__', '__reduce_ex__', '__getstate__', '__setstate__', '__add__', '__sub__', '__mul__', '__truediv__', '__floordiv__', '__mod__', '__or__', '__and__', '__xor__', '__invert__', '__class_getitem__'})
_SUPPORTED_FIELD_CALL_KEYWORDS: frozenset[str] = frozenset({_DefaultFieldKeyword.family_name, _DefaultFactoryFieldKeyword.family_name, _InitFieldKeyword.family_name, _KwOnlyFieldKeyword.family_name, 'repr', 'compare', 'hash', 'metadata'})
_MUTATING_CONTAINER_METHODS: frozenset[str] = frozenset({'add', 'append', 'appendleft', 'clear', 'difference_update', 'discard', 'extend', 'extendleft', 'insert', 'intersection_update', 'pop', 'popitem', 'popleft', 'remove', 'reverse', 'rotate', 'setdefault', 'sort', 'symmetric_difference_update', 'update'})
_CAMEL_BOUNDARY_1 = re.compile('([A-Z]+)([A-Z][a-z])')
_CAMEL_BOUNDARY_2 = re.compile('([a-z0-9])([A-Z])')

@dataclass(frozen=True, kw_only=True)
class WrapperCollapseMode(ABC):
    mode_name: str | None = None
    _state: tuple[object, ...] = ()
    _fn_confidence_bonus: object = None
    _fn_external_attr_needle: object = None
    _fn_summary_label: object = None
    def confidence_bonus(self, *, same_file): return self._fn_confidence_bonus(same_file=same_file)
    def external_attr_needle(self): return self._fn_external_attr_needle(self)
    def summary_label(self, caller_scope): return self._fn_summary_label(self, caller_scope)
def _ownerdelegatecollapsemode_external_attr_needle(self): return self._state[0]
def _ownerdelegatecollapsemode_summary_label(self, caller_scope): return f'owner delegate `self.{self._state[0]}` in `{caller_scope}`'
def OwnerDelegateCollapseMode(attr_name: str) -> WrapperCollapseMode: return WrapperCollapseMode(_state=(attr_name,), mode_name='owner_delegate', _fn_confidence_bonus=lambda *, same_file: (10 if same_file else 4) + 4, _fn_external_attr_needle=_ownerdelegatecollapsemode_external_attr_needle, _fn_summary_label=_ownerdelegatecollapsemode_summary_label)
def _ephemeralhelpercollapsemode_summary_label(self, caller_scope): return f'ephemeral helper `{self._state[0]}` in `{caller_scope}`'
def EphemeralHelperCollapseMode(binding_label: str) -> WrapperCollapseMode: return WrapperCollapseMode(_state=(binding_label,), mode_name='ephemeral_helper', _fn_confidence_bonus=lambda *, same_file: 10 if same_file else 4, _fn_external_attr_needle=lambda self: '', _fn_summary_label=_ephemeralhelpercollapsemode_summary_label)

@dataclass(frozen=True)
class _SpanReplacement:
    start_line: int
    start_col: int
    end_line: int
    end_col: int
    text: str
    @classmethod
    def for_node(cls, node, text): return cls(start_line=node.lineno, start_col=node.col_offset, end_line=_node_end_line(node), end_col=_node_end_col(node), text=text)
@dataclass(frozen=True)
class _WrapperMemberCatalog:
    methods: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef]
    property_names: frozenset[str]
    static_names: frozenset[str]
    classmethod_names: frozenset[str]
    classvar_names: frozenset[str]
    def is_callable_method(self, member_name): return member_name in self.methods and member_name not in self.property_names
@dataclass(frozen=True)
class _WrapperBodyFacts:
    has_blocking: bool
    init_self_writes: frozenset[str]
    method_self_writes: frozenset[str]
    mutable_default_factory_fields: frozenset[str]
    all_self_attrs: frozenset[str]
    def has_ephemeral_blocking_state(self): return bool(self.method_self_writes or self.mutable_default_factory_fields)
@dataclass(frozen=True)
class _LocalBindings:
    param_names: frozenset[str]
    written_names: Mapping[str, int]
    nonlocal_or_global: frozenset[str]
    all_names: frozenset[str]
    def is_unsafe_single_binding(self, var_name): return var_name in self.param_names or var_name in self.nonlocal_or_global or self.written_names.get(var_name, 0) != 1

def _node_end_line(node: PositionedAstNode) -> int: return ends[0] if (ends := end_line_numbers(node)) else node.lineno
def _node_end_col(node: PositionedAstNode) -> int: return ends[0] if (ends := end_column_offsets(node)) else node.col_offset
def _wrapper_simple_attr(node: ast.AST) -> tuple[str, str] | None: return (base_id, attr.attr) if (attr := as_ast(node, ast.Attribute)) is not None and (base_id := name_id(attr.value)) else None
def _owner_passthrough_target(expr: ast.expr) -> str | None: return 'self' if (name_id(expr) or '') == 'self' else f'self.{pair[1]}' if (pair := _wrapper_simple_attr(expr)) is not None and pair[0] == 'self' else None
def _class_is_dataclass(cls_node: ast.ClassDef) -> bool: return any(_is_dataclass_decorator(dec) for dec in cls_node.decorator_list)
def _is_name_mangled(name: str) -> bool: return name.startswith('__') and not name.endswith('__')
def _byte_col_to_char_col(line: str, byte_col: int) -> int: return len((raw := line.encode('utf-8'))[:max(0, min(byte_col, len(raw)))].decode('utf-8'))
def _find_parent_map(root: ast.AST) -> dict[ast.AST, ast.AST]: return {child: parent for parent in ast.walk(root) for child in ast.iter_child_nodes(parent)}
def _node_is_inside(child: ast.AST, ancestor: ast.AST) -> bool: return any(n is child for n in ast.walk(ancestor))
def _parent_call(parents: Mapping[ast.AST, ast.AST], target: ast.AST) -> ast.Call | None: return c if (c := as_ast(parents.get(target), ast.Call)) is not None and c.func is target else None
def _parent_attr(parents: Mapping[ast.AST, ast.AST], target: ast.AST) -> ast.Attribute | None: return a if (a := as_ast(parents.get(target), ast.Attribute)) is not None and a.value is target else None

def _module_bindings(parsed) -> _TopLevelBindingsCollector:
    bindings = _TopLevelBindingsCollector(parsed.module_name)
    bindings.collect_module(parsed.module)
    return bindings

def _wrapper_annotation_tag(annotation: ast.expr) -> str:
    cur: ast.expr = annotation
    while (sub := as_ast(cur, ast.Subscript)) is not None:
        cur = sub.value
    return bare if (bare := name_id(cur)) is not None else attr.attr if (attr := as_ast(cur, ast.Attribute)) is not None else raw.split('[', 1)[0].strip() if (raw := constant_str(cur)) is not None else ''

def _wrapper_stmt_blocks(node: ast.AST) -> tuple[list[ast.stmt], ...]:
    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.With() | ast.AsyncWith() | ast.ExceptHandler() | ast.match_case(): return (node.body,)
        case ast.If() | ast.For() | ast.AsyncFor() | ast.While(): return (node.body, node.orelse)
        case ast.Try() | ast.TryStar(): return (node.body, node.orelse, node.finalbody)
    return ()

def _wrapper_is_runtime_executable_stmt(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Import() | ast.ImportFrom() | ast.TypeAlias() | ast.Pass() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): return False
        case ast.Expr(value=val): return not is_ast(val, ast.Constant)
        case ast.If(test=test): return (decorator_leaf_name(test) or '') != 'TYPE_CHECKING'
        case ast.Assign(value=val): return any(as_ast(n, ast.Call) is not None for n in ast.walk(val))
        case ast.AnnAssign(value=val): return bool(val and any(as_ast(n, ast.Call) is not None for n in ast.walk(val)))
    return True

def _apply_span_replacements_to_block(lines: Sequence[str], base_lineno: int, replacements: Sequence[_SpanReplacement]) -> list[str]:
    normalized = [line if line.endswith('\n') else f'{line}\n' for line in lines]
    if not replacements: return normalized
    line_offsets: list[int] = []
    pos = 0
    for line in normalized:
        line_offsets.append(pos)
        pos += len(line)
    full_text = ''.join(normalized)
    char_edits: list[tuple[int, int, str]] = []
    for rep in replacements:
        if 0 <= (start_idx := rep.start_line - base_lineno) and (end_idx := rep.end_line - base_lineno) < len(normalized):
            char_edits.append((line_offsets[start_idx] + _byte_col_to_char_col(normalized[start_idx], rep.start_col), line_offsets[end_idx] + _byte_col_to_char_col(normalized[end_idx], rep.end_col), rep.text))
    char_edits.sort(key=lambda item: (item[0], item[1]))
    for prev, nxt in zip(char_edits, char_edits[1:]):
        NeedsInput.fail_if(prev[1] > nxt[0], 'overlapping source rewrite spans while collapsing single-caller wrapper.', NeededInput.OPERATION)
    for c_start, c_end, text in reversed(char_edits):
        full_text = f'{full_text[:c_start]}{text}{full_text[c_end:]}'
    return full_text.splitlines(keepends=True)

def _node_source_text(source_lines: Sequence[str], node: PositionedAstNode) -> str:
    start_line, start_col, end_line, end_col = node.lineno, node.col_offset, _node_end_line(node), _node_end_col(node)
    if start_line == end_line:
        line = source_lines[start_line - 1]
        return line[_byte_col_to_char_col(line, start_col):_byte_col_to_char_col(line, end_col)]
    first, last = source_lines[start_line - 1], source_lines[end_line - 1]
    return ''.join([first[_byte_col_to_char_col(first, start_col):], *(source_lines[ln - 1] for ln in range(start_line + 1, end_line)), last[:_byte_col_to_char_col(last, end_col)]])

def _single_var_assign(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    if (assign := as_ast(stmt, ast.Assign)) is not None and len(assign.targets) == 1 and (var_name := name_id(assign.targets[0])): return (var_name, assign.value)
    if (ann := as_ast(stmt, ast.AnnAssign)) is not None and (var_name := name_id(ann.target)) and (vals := optional_values(ann)): return (var_name, vals[0])
    return None

def _single_self_attr_assign(stmt: ast.stmt, recv_name: str) -> tuple[str, ast.expr, ast.expr | None] | None:
    if (assign := as_ast(stmt, ast.Assign)) is not None and len(assign.targets) == 1 and (pair := _wrapper_simple_attr(assign.targets[0])) is not None and pair[0] == recv_name: return (pair[1], assign.value, None)
    if (ann := as_ast(stmt, ast.AnnAssign)) is not None and (pair := _wrapper_simple_attr(ann.target)) is not None and pair[0] == recv_name and (vals := optional_values(ann)): return (pair[1], vals[0], ann.annotation)
    return None

def _root_self_attr_name(expr: ast.expr, self_name: str) -> str | None:
    cur: ast.expr = expr
    while True:
        if (attr := as_ast(cur, ast.Attribute)) is not None:
            if (name_id(attr.value) or '') == self_name: return attr.attr
            cur = attr.value
        elif isinstance(cur, ast.Subscript): cur = cur.value
        else: return None

def _inspect_wrapper_body(cls_node: ast.ClassDef, wrapper_name: str) -> _WrapperBodyFacts:
    has_blocking = False
    init_writes: set[str] = set()
    method_writes: set[str] = set()
    mutable_df: set[str] = set()
    all_self_attrs: set[str] = set()
    def _scan(node: ast.AST, *, in_init: bool, self_name: str, cls_name: str) -> None:
        nonlocal has_blocking
        in_non_init = bool(self_name) and not in_init
        for sub in ast.walk(node):
            match sub:
                case ast.Call():
                    callee = name_id(sub.func) or ''
                    if callee == builtins.super.__name__ or callee == wrapper_name or (cls_name and callee == cls_name) or callee == builtins.type.__name__ and self_name and len(sub.args) == 1 and (name_id(sub.args[0]) or '') == self_name: has_blocking = True
                    if in_non_init and (fa := as_ast(sub.func, ast.Attribute)) is not None and fa.attr in _MUTATING_CONTAINER_METHODS and (root_a := _root_self_attr_name(fa.value, self_name)) is not None:
                        method_writes.add(root_a)
                case ast.Subscript():
                    if in_non_init and is_write_context(sub.ctx) and (root_a := _root_self_attr_name(sub.value, self_name)) is not None: method_writes.add(root_a)
                case ast.Attribute():
                    if _is_name_mangled(sub.attr): has_blocking = True
                    if self_name and (name_id(sub.value) or '') == self_name:
                        if sub.attr in ('__class__', '__dict__'): has_blocking = True
                        all_self_attrs.add(sub.attr)
                        if is_write_context(sub.ctx): (init_writes if in_init else method_writes).add(sub.attr)
                    elif in_non_init and is_write_context(sub.ctx) and (root_a := _root_self_attr_name(sub.value, self_name)) is not None:
                        method_writes.add(root_a)
    for stmt in cls_node.body:
        if (fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None:
            if _is_name_mangled(fn.name): has_blocking = True
            decs = {decorator_leaf_name(d) or '' for d in fn.decorator_list}
            all_pos = [*fn.args.posonlyargs, *fn.args.args]
            first = all_pos[0].arg if all_pos else ''
            s_name, c_name = ('', '') if _STATIC_DECORATOR_NAME in decs else ('', first) if _CLASSMETHOD_DECORATOR_NAME in decs else (first, '')
            for st in fn.body: _scan(st, in_init=fn.name in _INIT_LIFECYCLE_METHODS, self_name=s_name, cls_name=c_name)
        else:
            if (ann := as_ast(stmt, ast.AnnAssign)) is not None:
                if (tname := name_id(ann.target) or '') and _is_name_mangled(tname): has_blocking = True
                if tname and ann.value and (fc := as_ast(ann.value, ast.Call)) is not None and (decorator_leaf_name(fc.func) or '') == dataclass_field.__name__ and 'default_factory' in CallKeywords.of(fc.keywords).by_name:
                    mutable_df.add(tname)
            elif (assign := as_ast(stmt, ast.Assign)) is not None:
                if any((tname := name_id(t) or '') and _is_name_mangled(tname) for t in assign.targets): has_blocking = True
            _scan(stmt, in_init=False, self_name='self', cls_name='')
    return _WrapperBodyFacts(has_blocking=has_blocking, init_self_writes=frozenset(init_writes), method_self_writes=frozenset(method_writes), mutable_default_factory_fields=frozenset(mutable_df), all_self_attrs=frozenset(all_self_attrs))

def _collect_local_bindings(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> _LocalBindings:
    params = frozenset(a.arg for a in (*fn_node.args.posonlyargs, *fn_node.args.args, *fn_node.args.kwonlyargs, *variadic_parameters(fn_node.args)))
    written: dict[str, int] = {}
    nonlocal_or_global: set[str] = set()
    all_names: set[str] = set(params)
    def _record(n: str) -> None:
        written[n] = written.get(n, 0) + 1
        all_names.add(n)
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Name():
                all_names.add(node.id)
                if is_write_context(node.ctx): _record(node.id)
            case ast.Nonlocal() | ast.Global(): nonlocal_or_global.update(node.names)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                _record(node.name)
                for st in node.body: _visit(st)
            case ast.ClassDef(): _record(node.name)
            case _: visit_children(node, _visit)
    for st in fn_node.body: _visit(st)
    return _LocalBindings(param_names=params, written_names=written, nonlocal_or_global=frozenset(nonlocal_or_global), all_names=frozenset(all_names))

def _collect_scoped_name_refs(tree: ast.AST, target_name: str, imported_aliases: frozenset[str], wrapper_node: ast.ClassDef | None) -> list[tuple[PositionedAstNode, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None, ast.AST | None]]:
    occurrences: list[tuple[PositionedAstNode, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef | None, ast.AST | None]] = []
    cls_stack: list[ast.ClassDef] = []
    fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    def _visit(node: ast.AST, parent: ast.AST | None) -> None:
        match node:
            case ast.Import() | ast.ImportFrom(): return
            case ast.ClassDef():
                if wrapper_node is not None and node is wrapper_node: return
                cls_stack.append(node)
                for child in ast.iter_child_nodes(node): _visit(child, node)
                cls_stack.pop()
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                fn_stack.append(node)
                for child in ast.iter_child_nodes(node): _visit(child, node)
                fn_stack.pop()
            case ast.Name():
                if node.id == target_name:
                    occurrences.append((node, cls_stack[-1] if cls_stack else None, fn_stack[-1] if fn_stack else None, parent))
            case ast.Attribute():
                if node.attr == target_name and (alias := name_id(node.value)) and alias in imported_aliases:
                    occurrences.append((node, cls_stack[-1] if cls_stack else None, fn_stack[-1] if fn_stack else None, parent))
                    return
                for child in ast.iter_child_nodes(node): _visit(child, node)
            case _:
                for child in ast.iter_child_nodes(node): _visit(child, node)
    _visit(tree, None)
    return occurrences

@dataclass(frozen=True)
class _WrapperFieldSpec:
    name: str
    annotation_text: str
    default_expr: ast.expr | None = None
    default_factory_expr: ast.expr | None = None
    kw_only: bool = False
    init_param: bool = True
    def bind_default(self, wrapper_source_lines: Sequence[str], wrapper_name: str) -> _BoundFieldValue:
        if self.default_factory_expr is not None: return _BoundFieldValue(spec=self, expr=None, expr_text=f'{_node_source_text(wrapper_source_lines, self.default_factory_expr)}()', from_factory=True)
        if self.default_expr is not None: return _BoundFieldValue(spec=self, expr=self.default_expr, expr_text=_node_source_text(wrapper_source_lines, self.default_expr))
        raise NeedsInput(f'`{wrapper_name}(...)` is missing required field `{self.name}`.', NeededInput.PROOF)

@dataclass(frozen=True)
class _BoundFieldValue:
    spec: _WrapperFieldSpec
    expr: ast.expr | None
    expr_text: str
    from_factory: bool = False
    def owner_passthrough_target(self): return _owner_passthrough_target(self.expr) if self.expr is not None else None
    def can_inline_direct(self, local_info): return False if self.from_factory or self.expr is None else True if is_ast(self.expr, ast.Constant) else False if not (nid := name_id(self.expr)) else local_info.written_names.get(nid, 0) <= 1 and nid not in local_info.nonlocal_or_global

def _extract_dataclass_fields(cls_node: ast.ClassDef, source_lines: Sequence[str]) -> tuple[_WrapperFieldSpec, ...]:
    kw_only_mode = any(kw.name == _KwOnlyFieldKeyword.family_name and constant_bool(kw.value) is True for dec in cls_node.decorator_list if _is_dataclass_decorator(dec) and (call := as_ast(dec, ast.Call)) is not None for kw in CallKeywords.of(call.keywords).named)
    fields: list[_WrapperFieldSpec] = []
    for stmt in cls_node.body:
        if (ann_stmt := as_ast(stmt, ast.AnnAssign)) is None or not (fname := name_id(ann_stmt.target)): continue
        tag = _wrapper_annotation_tag((ann := ann_stmt.annotation))
        if tag == 'KW_ONLY':
            kw_only_mode = True
            continue
        if _is_classvar_annotation(ann): continue
        NeedsInput.fail_if(tag == 'InitVar', f'`{cls_node.name}` declares `InitVar` field `{fname}`.', NeededInput.PROOF)
        ann_text = _node_source_text(source_lines, ann)
        val = vals[0] if (vals := optional_values(ann_stmt)) else None
        if (fcall := as_ast(val, ast.Call) if val is not None else None) is not None and (decorator_leaf_name(fcall.func) or '') == dataclass_field.__name__:
            NeedsInput.fail_if(fcall.args, f'dataclass field `{fname}` uses positional arguments to `field(...)`.', NeededInput.PROOF)
            NeedsInput.fail_if((kw_split := CallKeywords.of(fcall.keywords)).splats, f'dataclass field `{fname}` uses `**kwargs` in `field(...)`.', NeededInput.PROOF)
            default_expr, df_expr, kw_only, init_param = None, None, kw_only_mode, True
            for kw in kw_split.named:
                NeedsInput.fail_if(kw.name not in _SUPPORTED_FIELD_CALL_KEYWORDS, f'dataclass field `{fname}` uses unsupported `field(...)` keyword `{kw.name}`.', NeededInput.PROOF)
                if kw.name == _DefaultFieldKeyword.family_name: default_expr = kw.value
                elif kw.name == _DefaultFactoryFieldKeyword.family_name: df_expr = kw.value
                elif kw.name == _KwOnlyFieldKeyword.family_name:
                    NeedsInput.fail_if((flag := constant_bool(kw.value)) is None, f'dataclass field `{fname}` has non-constant `{_KwOnlyFieldKeyword.family_name}`.', NeededInput.PROOF)
                    kw_only = flag
                elif kw.name == _InitFieldKeyword.family_name:
                    NeedsInput.fail_if((flag := constant_bool(kw.value)) is None, f'dataclass field `{fname}` has non-constant `{_InitFieldKeyword.family_name}`.', NeededInput.PROOF)
                    init_param = flag
            fields.append(_WrapperFieldSpec(name=fname, annotation_text=ann_text, default_expr=default_expr, default_factory_expr=df_expr, kw_only=kw_only, init_param=init_param))
        else:
            fields.append(_WrapperFieldSpec(name=fname, annotation_text=ann_text, default_expr=val, kw_only=kw_only_mode))
    return tuple(fields)

def _reject_call_unpacking(call: ast.Call, wrapper_name: str) -> CallKeywords:
    for arg in call.args: NeedsInput.fail_if(is_ast(arg, ast.Starred), f'`{wrapper_name}(...)` uses `*args` unpacking at line {call.lineno}.', NeededInput.PROOF)
    NeedsInput.fail_if((kw_split := CallKeywords.of(call.keywords)).splats, f'`{wrapper_name}(...)` uses `**kwargs` unpacking at line {call.lineno}.', NeededInput.PROOF)
    return kw_split

def _bind_dataclass_call(fields: Sequence[_WrapperFieldSpec], call: ast.Call, caller_lines: Sequence[str], wrapper_lines: Sequence[str], wrapper_name: str) -> tuple[_BoundFieldValue, ...]:
    kw_split = _reject_call_unpacking(call, wrapper_name)
    init_fields = [f for f in fields if f.init_param]
    pos_fields = [f for f in init_fields if not f.kw_only]
    NeedsInput.fail_if(len(call.args) > len(pos_fields), f'`{wrapper_name}(...)` passes more positional arguments than dataclass fields.', NeededInput.PROOF)
    bound_exprs: dict[str, tuple[ast.expr, str]] = {f.name: (arg, _node_source_text(caller_lines, arg)) for f, arg in zip(pos_fields, call.args)}
    init_by_name = {f.name: f for f in init_fields}
    for kw in kw_split.named:
        NeedsInput.fail_if(kw.name not in init_by_name or kw.name in bound_exprs, f'`{wrapper_name}(...)` keyword `{kw.name}` does not match dataclass fields.', NeededInput.PROOF)
        bound_exprs[kw.name] = (kw.value, _node_source_text(caller_lines, kw.value))
    return tuple(_BoundFieldValue(spec=f, expr=bound_exprs[f.name][0], expr_text=bound_exprs[f.name][1]) if f.name in bound_exprs else f.bind_default(wrapper_lines, wrapper_name) for f in fields)

def _bind_init_call(init_fn: ast.FunctionDef, call: ast.Call, caller_lines: Sequence[str], wrapper_lines: Sequence[str], wrapper_name: str) -> tuple[str, dict[str, tuple[ast.expr, str, str]]]:
    args = init_fn.args
    NeedsInput.fail_if(variadic_parameters(args), f'`{wrapper_name}.__init__` uses `*args`/`**kwargs`.', NeededInput.PROOF)
    NeedsInput.fail_if(not (all_pos := [*args.posonlyargs, *args.args]), f'`{wrapper_name}.__init__` lacks a `self` parameter.', NeededInput.PROOF)
    params_pos, posonly_names = all_pos[1:], {a.arg for a in args.posonlyargs[1:]}
    kw_split = _reject_call_unpacking(call, wrapper_name)
    NeedsInput.fail_if(len(call.args) > len(params_pos), f'`{wrapper_name}(...)` passes more positional args than `__init__` accepts.', NeededInput.PROOF)
    defaults = {p.arg: d for p, d in zip(params_pos[-len(args.defaults):], args.defaults)} if args.defaults else {}
    defaults.update({p.arg: d for p, d in zip(args.kwonlyargs, args.kw_defaults) if d is not None})
    all_params = [*params_pos, *args.kwonlyargs]
    ann_by_param = {p.arg: (_node_source_text(wrapper_lines, anns[0]) if (anns := declared_annotations(p)) else '') for p in all_params}
    bound: dict[str, tuple[ast.expr, str, str]] = {p.arg: (arg, _node_source_text(caller_lines, arg), ann_by_param[p.arg]) for p, arg in zip(params_pos, call.args)}
    kw_allowed = {p.arg for p in all_params if p.arg not in posonly_names}
    for kw in kw_split.named:
        NeedsInput.fail_if(kw.name not in kw_allowed or kw.name in bound, f'`{wrapper_name}(...)` keyword `{kw.name}` does not match `__init__` parameters.', NeededInput.PROOF)
        bound[kw.name] = (kw.value, _node_source_text(caller_lines, kw.value), ann_by_param[kw.name])
    for p in all_params:
        if p.arg not in bound:
            d_node = NeedsInput.require_some(defaults.get(p.arg), f'`{wrapper_name}(...)` is missing required `__init__` argument `{p.arg}`.', NeededInput.PROOF)
            bound[p.arg] = (d_node, _node_source_text(wrapper_lines, d_node), ann_by_param[p.arg])
    return (all_pos[0].arg, bound)

def _lifted_insertion_line_before_top_level_exec(caller_mod: ast.Module, caller_edit_end_line: int) -> int | None:
    caller_top_end, caller_exec_start = caller_edit_end_line, None
    for stmt in caller_mod.body:
        s_ln, e_ln = statement_start_line(stmt), _node_end_line(stmt)
        if s_ln <= caller_edit_end_line <= e_ln:
            caller_top_end = e_ln
            if is_script_guard(stmt) or _wrapper_is_runtime_executable_stmt(stmt): caller_exec_start = s_ln
            break
    for stmt in caller_mod.body:
        s_ln = statement_start_line(stmt)
        if is_script_guard(stmt) or s_ln == caller_exec_start: return s_ln
        if s_ln > caller_top_end and _wrapper_is_runtime_executable_stmt(stmt): return s_ln
    return None

def _module_declares_all_export(tree: ast.Module, symbol_name: str) -> bool:
    return any(_string_constant(elt) == symbol_name for stmt in tree.body if (pair := _single_var_assign(stmt)) is not None and pair[0] == '__all__' for elt in (tuple_or_list_elts(pair[1]) or ()))

def _statement_enclosing_node(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, target_node: ast.AST) -> ast.stmt | None:
    best: ast.stmt | None = None
    def _scan(stmts: Sequence[ast.stmt]) -> None:
        nonlocal best
        for st in stmts:
            if not _node_is_inside(target_node, st): continue
            if not is_ast(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and (best is None or st.lineno >= best.lineno): best = st
            for sub in _wrapper_stmt_blocks(st): _scan(sub)
    _scan(fn_node.body)
    return best

def _receiver_usage_collector(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, receiver_name: str) -> tuple[bool, list[ast.Attribute], dict[ast.AST, ast.AST]]:
    parents = _find_parent_map(fn_node)
    attr_nodes: list[ast.Attribute] = []
    bare_escape = False
    def _visit(node: ast.AST) -> None:
        nonlocal bare_escape
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                if receiver_name not in {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}: visit_children(node, _visit)
            case ast.Name():
                if node.id == receiver_name:
                    if (a := _parent_attr(parents, node)) is not None: attr_nodes.append(a)
                    else: bare_escape = True
            case _: visit_children(node, _visit)
    for stmt in fn_node.body: _visit(stmt)
    return (bare_escape, attr_nodes, parents)

def _validate_init_body(stmts: Iterable[ast.AST], wrapper_qualname: str, method_label: str, caller_locals: frozenset[str], caller_fn_name: str) -> None:
    local_writes: set[str] = set()
    for root in stmts:
        for node in ast.walk(root):
            match node:
                case ast.Return() | ast.Nonlocal() | ast.Global(): raise NeedsInput(f'`{wrapper_qualname}.{method_label}` uses return/nonlocal/global.', NeededInput.PROOF)
                case ast.FunctionDef() | ast.AsyncFunctionDef(): local_writes.add(node.name)
                case ast.Name() if is_write_context(node.ctx): local_writes.add(node.id)
    NeedsInput.fail_if(local_writes & caller_locals, f'`{wrapper_qualname}.{method_label}` local variables collide with `{caller_fn_name}`.', NeededInput.PROOF)

def _owner_family_attrs_and_members(snapshot: CodemodSourceSnapshot, owner: OverlapClass) -> tuple[frozenset[str], frozenset[str], tuple[str, ...]]:
    index, verdicts = snapshot.overlap_class_index, snapshot.class_overlap_verdicts
    taken_members, taken_attrs = set(_OBJECT_MEMBER_NAMES), set()
    unresolved_bases: list[str] = []
    seen_unresolved: set[str] = set()
    def _record_unresolved(label: str) -> None:
        if label and label not in seen_unresolved and label not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS and label.rsplit('.', 1)[-1] not in _KNOWN_EMPTY_BASE_NAMES:
            seen_unresolved.add(label)
            unresolved_bases.append(label)
    family_symbols = (owner.symbol, *index.descendant_symbols(owner.symbol))
    for sym in sorted((set(family_symbols) | set(index.ancestor_symbols(owner.symbol)) | set(_ancestor_closure_for_symbols(snapshot, family_symbols)))):
        if (cls_info := index.classes_by_symbol.get(sym)) is not None:
            taken_members.update(cls_info.direct_declared_member_names)
            taken_attrs.update(cls_info.direct_declared_member_names)
            try: rel_cls = OverlapClass.for_symbol(snapshot, sym)
            except NeedsInput: continue
            taken_members.update(_declared_member_names(rel_cls.node))
            taken_attrs.update(_inspect_wrapper_body(rel_cls.node, rel_cls.facts.simple_name).all_self_attrs)
            ignored = _KNOWN_EMPTY_BASE_NAMES | {b.rsplit('.', 1)[-1] for b in cls_info.resolved_base_symbols if b and (b in index.classes_by_symbol or verdicts.ancestor(b) is not None or b in _KNOWN_EMPTY_EXTERNAL_SYMBOLS)}
            for base_expr in rel_cls.node.bases:
                if (leaf := _base_simple_name(base_expr)) and leaf not in ignored: _record_unresolved(leaf)
        elif sym not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS:
            if (ext_facts := verdicts.ancestor(sym)) is not None:
                ext_members = _class_declared_member_names_from_facts(ext_facts)
                taken_members.update(ext_members)
                taken_attrs.update(ext_members)
            else: _record_unresolved(sym)
    return (frozenset(taken_members), frozenset(taken_attrs), tuple(unresolved_bases))

def _external_attribute_access_exists(snapshot: CodemodSourceSnapshot, attr_name: str, owner_ranges: Mapping[str, tuple[tuple[int, int], ...]]) -> str:
    for parsed in snapshot.parsed_modules:
        if f'.{attr_name}' not in snapshot.sources_by_file_path.get(parsed.file_path, ''): continue
        ranges = owner_ranges.get(parsed.file_path, ())
        for node in iter_ast_nodes(parsed.module, ast.Attribute):
            if node.attr == attr_name and not any(lo <= node.lineno <= hi for lo, hi in ranges) and not (attr_name.startswith('_') and (name_id(node.value) or '') == 'self'):
                return f'{parsed.file_path}:{node.lineno}'
    return ''

def _wrapper_member_catalog(cls_node: ast.ClassDef) -> _WrapperMemberCatalog:
    methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    props, statics, classmethods, classvars = set(), set(), set(), set()
    is_dc = _class_is_dataclass(cls_node)
    for idx, stmt in enumerate(cls_node.body):
        if _is_docstring_or_pass(stmt, idx) or _is_empty_slots_stmt(stmt): continue
        if (fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None:
            NeedsInput.fail_if(fn.name in _FORBIDDEN_WRAPPER_DUNDERS, f'`{cls_node.name}` defines special method `{fn.name}`; refusing automatic wrapper collapse.', NeededInput.PROOF)
            if fn.name in _INIT_LIFECYCLE_METHODS: continue
            decs = {decorator_leaf_name(d) or '' for d in fn.decorator_list}
            methods[fn.name] = fn
            if _PROPERTY_DECORATOR_NAME in decs: props.add(fn.name)
            if _STATIC_DECORATOR_NAME in decs: statics.add(fn.name)
            if _CLASSMETHOD_DECORATOR_NAME in decs: classmethods.add(fn.name)
        elif (ann_stmt := as_ast(stmt, ast.AnnAssign)) is not None:
            if (target_name := name_id(ann_stmt.target)) and _wrapper_annotation_tag(ann_stmt.annotation) != 'KW_ONLY' and (_is_classvar_annotation(ann_stmt.annotation) or (not is_dc and bool(optional_values(ann_stmt)))):
                classvars.add(target_name)
        elif (assign_stmt := as_ast(stmt, ast.Assign)) is not None and len(assign_stmt.targets) == 1 and (target_name := name_id(assign_stmt.targets[0])) and target_name != _SLOTS_ATTR_NAME:
            classvars.add(target_name)
    return _WrapperMemberCatalog(methods=methods, property_names=frozenset(props), static_names=frozenset(statics), classmethod_names=frozenset(classmethods), classvar_names=frozenset(classvars))

def _collect_folded_rewrites(root: ast.AST, *, self_name: str, wrapper_simple: str, owner_simple: str, owner_passthrough_map: Mapping[str, str], member_rename_map: Mapping[str, str], param_subst: Mapping[str, str] = (), include_decl_rename: bool = False) -> list[_SpanReplacement]:
    reps: list[_SpanReplacement] = []
    if include_decl_rename:
        def _renamed(n: str) -> str: return m if n and (m := member_rename_map.get(n, n)) != n else ''
        if (fn := as_ast(root, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None:
            if (new_name := _renamed(fn.name)):
                ns = fn.col_offset + (len('async def ') if is_ast(fn, ast.AsyncFunctionDef) else len('def '))
                reps.append(_SpanReplacement(start_line=fn.lineno, start_col=ns, end_line=fn.lineno, end_col=ns + len(fn.name.encode('utf-8')), text=new_name))
            reps.extend(_SpanReplacement.for_node(da.value, rn) for dec in fn.decorator_list if (da := as_ast(dec, ast.Attribute)) is not None and (rn := _renamed(name_id(da.value) or '')))
        elif (ann_stmt := as_ast(root, ast.AnnAssign)) is not None and (rn := _renamed(name_id(ann_stmt.target) or '')):
            reps.append(_SpanReplacement.for_node(ann_stmt.target, rn))
        elif (assign_stmt := as_ast(root, ast.Assign)) is not None and len(assign_stmt.targets) == 1 and (rn := _renamed(name_id(assign_stmt.targets[0]) or '')):
            reps.append(_SpanReplacement.for_node(assign_stmt.targets[0], rn))
    def _visit(node: ast.AST) -> None:
        match node:
            case ast.Attribute():
                if (base_id := (name_id(node.value) or '')) == self_name:
                    if node.attr in owner_passthrough_map:
                        reps.append(_SpanReplacement.for_node(node, owner_passthrough_map[node.attr]))
                        return
                    if (mapped := member_rename_map.get(node.attr, node.attr)) != node.attr:
                        reps.append(_SpanReplacement.for_node(node, f'self.{mapped}'))
                        return
                elif wrapper_simple and base_id == wrapper_simple:
                    reps.append(_SpanReplacement.for_node(node, f'{owner_simple}.{member_rename_map.get(node.attr, node.attr)}'))
                    return
                visit_children(node, _visit)
            case ast.Name() if param_subst or self_name != 'self':
                if param_subst and node.id in param_subst and is_load_context(node.ctx): reps.append(_SpanReplacement.for_node(node, param_subst[node.id]))
                elif node.id == self_name and self_name != 'self': reps.append(_SpanReplacement.for_node(node, 'self'))
            case _: visit_children(node, _visit)
    _visit(root)
    return reps

@dataclass(frozen=True)
class _EphemeralUse:
    attr_node: ast.Attribute
    member_name: str
    call_node: ast.Call | None = None
    def build_replacement(self, *, caller_lines: Sequence[str], fn_name_map: Mapping[str, str], const_name_map: Mapping[str, str], needed_fields_by_method: Mapping[str, tuple[str, ...]], property_names: frozenset[str], caller_field_expr: Mapping[str, str]) -> tuple[_SpanReplacement, str]:
        if self.member_name in fn_name_map:
            fn_name = fn_name_map[self.member_name]
            lead = [caller_field_expr[f] for f in needed_fields_by_method[self.member_name]]
            if self.member_name in property_names: return (_SpanReplacement.for_node(self.attr_node, f"{fn_name}({', '.join(lead)})"), fn_name)
            NeedsInput.fail_if(self.call_node is None, f'bound method reference to `{self.member_name}` without call at line {self.attr_node.lineno}.', NeededInput.PROOF)
            return (_build_call_prefix_replacement(fn_name, lead, self.attr_node, self.call_node, caller_lines), fn_name)
        if self.member_name in const_name_map: return (_SpanReplacement.for_node(self.attr_node, (cname := const_name_map[self.member_name])), cname)
        if self.member_name in caller_field_expr: return (_SpanReplacement.for_node(self.attr_node, caller_field_expr[self.member_name]), '')
        raise NeedsInput(f'unrecognized wrapper member `{self.member_name}` at line {self.attr_node.lineno}.', NeededInput.PROOF)

def _build_call_prefix_replacement(fn_name: str, leading_args: Sequence[str], attr_node: ast.Attribute, call_node: ast.Call, source_lines: Sequence[str]) -> _SpanReplacement:
    if not leading_args: return _SpanReplacement.for_node(attr_node, fn_name)
    cur_line, cur_col, end_bound = _node_end_line(attr_node), _node_end_col(attr_node), _node_end_line(call_node)
    for ln in range(cur_line, end_bound + 1):
        if (idx := source_lines[ln - 1].encode('utf-8').find(b'(', cur_col if ln == cur_line else 0)) != -1:
            args_str = ', '.join(leading_args)
            return _SpanReplacement(start_line=attr_node.lineno, start_col=attr_node.col_offset, end_line=ln, end_col=idx + 1, text=f'{fn_name}({args_str}, ' if (call_node.args or call_node.keywords) else f'{fn_name}({args_str}')
    raise NeedsInput(f'cannot locate opening parenthesis for call at line {call_node.lineno}.', NeededInput.OPERATION)

def _render_lifted_classvar_stmt(const_stmt: ast.stmt, *, orig_const: str, new_const: str, wrapper_lines: Sequence[str]) -> list[str]:
    s_ln = statement_start_line(const_stmt)
    raw_slice = list(wrapper_lines[s_ln - 1:_node_end_line(const_stmt)])
    if (ann_stmt := as_ast(const_stmt, ast.AnnAssign)) is not None and _is_classvar_annotation(ann_stmt.annotation):
        sub = as_ast(ann_stmt.annotation, ast.Subscript)
        rep = _SpanReplacement.for_node(ann_stmt.annotation, _node_source_text(wrapper_lines, sub.slice)) if sub is not None else _SpanReplacement(start_line=_node_end_line(ann_stmt.target), start_col=_node_end_col(ann_stmt.target), end_line=_node_end_line(ann_stmt.annotation), end_col=_node_end_col(ann_stmt.annotation), text='')
        raw_slice = _apply_span_replacements_to_block(raw_slice, s_ln, (rep,))
    reindented = reindent_source_lines(raw_slice, '')
    if new_const != orig_const: reindented[0] = reindented[0].replace(orig_const, new_const, 1)
    return reindented

def _render_remaining_method_params(args: ast.arguments, source_lines: Sequence[str], *, drop_first: bool) -> list[str]:
    posonly, regular = list(args.posonlyargs), list(args.args)
    if drop_first:
        if posonly: posonly = posonly[1:]
        elif regular: regular = regular[1:]
    all_pos = [*posonly, *regular]
    defaults_map = {len(all_pos) - len(args.defaults) + i: d for i, d in enumerate(args.defaults)}
    def _fmt(arg: ast.arg, default_expr: ast.expr | None = None, prefix: str = '') -> str:
        anns = declared_annotations(arg)
        base = f'{prefix}{arg.arg}: {_node_source_text(source_lines, anns[0])}' if anns else f'{prefix}{arg.arg}'
        return f'{base} = {_node_source_text(source_lines, default_expr)}' if default_expr is not None else base
    parts: list[str] = []
    for idx, arg in enumerate(all_pos):
        parts.append(_fmt(arg, defaults_map.get(idx)))
        if posonly and idx == len(posonly) - 1: parts.append('/')
    if (varargs := vararg_parameters(args)): parts.append(_fmt(varargs[0], prefix='*'))
    elif args.kwonlyargs: parts.append('*')
    parts.extend(_fmt(kw_arg, kw_def) for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults))
    if (kwargs := kwarg_parameters(args)): parts.append(_fmt(kwargs[0], prefix='**'))
    return parts

def _render_lifted_ephemeral_function(method: ast.FunctionDef | ast.AsyncFunctionDef, *, wrapper_lines: Sequence[str], wrapper_simple: str, field_specs: Mapping[str, _WrapperFieldSpec], needed_fields: tuple[str, ...], fn_name_map: Mapping[str, str], const_name_map: Mapping[str, str], needed_fields_by_method: Mapping[str, tuple[str, ...]], catalog: _WrapperMemberCatalog) -> list[str]:
    is_static, is_classmethod = method.name in catalog.static_names, method.name in catalog.classmethod_names
    all_pos = [*method.args.posonlyargs, *method.args.args]
    recv_name = '' if is_static else all_pos[0].arg if all_pos else 'self'
    taken_in_fn = set(_collect_local_bindings(method).all_names) - ({recv_name} if recv_name else set())
    field_param_name: dict[str, str] = {}
    for fname in needed_fields:
        NeedsInput.fail_if((cand := fname) in taken_in_fn and (cand := f'_wrapper_{fname}') in taken_in_fn, f'field parameter `{fname}` collides with local names in `{wrapper_simple}.{method.name}`.', NeededInput.PROOF)
        field_param_name[fname] = cand
        taken_in_fn.add(cand)
    field_param_strs = [f'{field_param_name[f]}: {field_specs[f].annotation_text}' if field_specs[f].annotation_text else field_param_name[f] for f in needed_fields]
    body_start_line, method_end_line = statement_start_line(method.body[0]), _node_end_line(method)
    parents = _find_parent_map(method)
    reps: list[_SpanReplacement] = []
    def _visit(node: ast.AST) -> None:
        if isinstance(node, ast.Attribute) and node.lineno >= body_start_line:
            base_id, attr_name = name_id(node.value) or '', node.attr
            if recv_name and base_id == recv_name:
                if not is_classmethod and attr_name in field_param_name:
                    reps.append(_SpanReplacement.for_node(node, field_param_name[attr_name])); return
                if attr_name in const_name_map:
                    reps.append(_SpanReplacement.for_node(node, const_name_map[attr_name])); return
                if not is_classmethod and attr_name in catalog.property_names:
                    reps.append(_SpanReplacement.for_node(node, f"{fn_name_map[attr_name]}({', '.join(field_param_name[f] for f in needed_fields_by_method[attr_name])})")); return
                if attr_name in fn_name_map:
                    call_node = NeedsInput.require_some(_parent_call(parents, node), f'bound method reference `{recv_name}.{attr_name}` in `{wrapper_simple}.{method.name}`.', NeededInput.PROOF)
                    reps.append(_build_call_prefix_replacement(fn_name_map[attr_name], [field_param_name[f] for f in needed_fields_by_method[attr_name]], node, call_node, wrapper_lines)); return
            elif base_id == wrapper_simple:
                if attr_name in const_name_map:
                    reps.append(_SpanReplacement.for_node(node, const_name_map[attr_name])); return
                if attr_name in catalog.static_names or attr_name in catalog.classmethod_names:
                    reps.append(_SpanReplacement.for_node(node, fn_name_map[attr_name])); return
        visit_children(node, _visit)
    _visit(method)
    header_prefix = 'async def' if is_ast(method, ast.AsyncFunctionDef) else 'def'
    all_params = [*field_param_strs, *_render_remaining_method_params(method.args, wrapper_lines, drop_first=not is_static)]
    ret_anns = declared_annotations(method)
    return [f"{header_prefix} {fn_name_map[method.name]}({', '.join(all_params)}){(f' -> {_node_source_text(wrapper_lines, ret_anns[0])}' if ret_anns else '')}:\n", *reindent_source_lines(_apply_span_replacements_to_block(wrapper_lines[body_start_line - 1:method_end_line], body_start_line, reps), '    ')]

def _find_init_lifecycle_methods(cls_node: ast.ClassDef, wrapper_qualname: str) -> tuple[ast.FunctionDef | None, ast.FunctionDef | None]:
    init_fn = post_init_fn = None
    for stmt in cls_node.body:
        if (fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is None or fn.name not in _INIT_LIFECYCLE_METHODS: continue
        if (sync_fn := NeedsInput.require_some(as_ast(fn, ast.FunctionDef), f'`{wrapper_qualname}` defines async `{fn.name}`.', NeededInput.PROOF)).name == _INIT_METHOD_NAME: init_fn = sync_fn
        else: post_init_fn = sync_fn
    return (init_fn, post_init_fn)

def _removing_stmt_empties_block(parent_fn: ast.FunctionDef | ast.AsyncFunctionDef, target_stmt: ast.stmt) -> bool:
    return any(len(stmts) == 1 for node in ast.walk(parent_fn) for stmts in _wrapper_stmt_blocks(node) if target_stmt in stmts)

def _compute_needed_fields_by_method(wrapper_simple: str, catalog: _WrapperMemberCatalog, field_order: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    field_set = frozenset(field_order)
    direct_fields: dict[str, set[str]] = {m: set() for m in catalog.methods}
    direct_calls: dict[str, set[str]] = {m: set() for m in catalog.methods}
    valid_instance = field_set | set(catalog.methods) | set(catalog.classvar_names)
    valid_class = set(catalog.static_names) | set(catalog.classmethod_names) | set(catalog.classvar_names)
    for mname, fn_node in catalog.methods.items():
        if mname in catalog.static_names: continue
        is_cls = mname in catalog.classmethod_names
        NeedsInput.fail_if(not (all_pos := [*fn_node.args.posonlyargs, *fn_node.args.args]), f'`{wrapper_simple}.{mname}` has no receiver parameter.', NeededInput.PROOF)
        recv_name = all_pos[0].arg
        bare_escape, attr_nodes, parents = _receiver_usage_collector(fn_node, recv_name)
        NeedsInput.fail_if(bare_escape, f'`{wrapper_simple}.{mname}` passes or returns bare `{recv_name}`.', NeededInput.PROOF)
        allowed = valid_class if is_cls else valid_instance
        for attr_node in attr_nodes:
            if (aname := attr_node.attr) not in allowed: raise NeedsInput(f'`{wrapper_simple}.{mname}` accesses unsupported `{recv_name}.{aname}` at line {attr_node.lineno}.', NeededInput.PROOF)
            if not is_cls and aname in field_set: direct_fields[mname].add(aname)
            elif aname in catalog.methods:
                direct_calls[mname].add(aname)
                NeedsInput.fail_if(aname not in catalog.property_names and _parent_call(parents, attr_node) is None, f'`{wrapper_simple}.{mname}` references bound method `{recv_name}.{aname}` without calling it.', NeededInput.PROOF)
    needed: dict[str, set[str]] = {m: set(direct_fields[m]) for m in catalog.methods}
    changed = True
    while changed:
        changed = False
        for mname, deps in direct_calls.items():
            for dep in deps:
                before = len(needed[mname])
                needed[mname].update(needed[dep])
                if len(needed[mname]) > before: changed = True
    result: dict[str, tuple[str, ...]] = {}
    for mname, fset in needed.items():
        ordered = tuple(f for f in field_order if f in fset)
        NeedsInput.fail_if(len(ordered) > _MAX_EPHEMERAL_METHOD_FIELDS, f'`{wrapper_simple}.{mname}` depends on {len(ordered)} fields (cap {_MAX_EPHEMERAL_METHOD_FIELDS}); keep structured state record instead of wide parameter lists.', NeededInput.PROOF)
        result[mname] = ordered
    return result

def _collect_local_var_uses(fn_node: ast.FunctionDef | ast.AsyncFunctionDef, *, var_name: str, ctor_stmt: ast.stmt, fn_parents: Mapping[ast.AST, ast.AST], valid_wrapper_attrs: frozenset[str], catalog: _WrapperMemberCatalog, needed_fields_by_method: Mapping[str, tuple[str, ...]], field_names: frozenset[str]) -> tuple[list[_EphemeralUse], set[str]]:
    uses: list[_EphemeralUse] = []
    used_fields: set[str] = set()
    for node in iter_ast_nodes(fn_node, ast.Name):
        if node.id != var_name or (_node_is_inside(node, ctor_stmt) and is_store_context(node.ctx)): continue
        NeedsInput.fail_if(is_write_context(node.ctx), f'wrapper local `{var_name}` is mutated at line {node.lineno}.', NeededInput.PROOF)
        attr_node = NeedsInput.require_some(_parent_attr(fn_parents, node), f'wrapper local `{var_name}` escapes as a bare value at line {node.lineno}.', NeededInput.PROOF)
        NeedsInput.fail_if(is_write_context(attr_node.ctx), f'`{var_name}.{attr_node.attr}` is mutated at line {attr_node.lineno}.', NeededInput.PROOF)
        member_name = attr_node.attr
        NeedsInput.fail_if(member_name not in valid_wrapper_attrs, f'`{var_name}.{member_name}` at line {attr_node.lineno} is not a declared wrapper member.', NeededInput.PROOF)
        call_node = _parent_call(fn_parents, attr_node)
        NeedsInput.fail_if(catalog.is_callable_method(member_name) and call_node is None, f'bound method `{var_name}.{member_name}` escapes without call at line {attr_node.lineno}.', NeededInput.PROOF)
        uses.append(_EphemeralUse(attr_node=attr_node, member_name=member_name, call_node=call_node))
        if member_name in needed_fields_by_method: used_fields.update(needed_fields_by_method[member_name])
        elif member_name in field_names: used_fields.add(member_name)
    return (uses, used_fields)

def _build_owner_delegate_edits(snapshot: CodemodSourceSnapshot, wrapper: OverlapClass, owner: OverlapClass, attr_name: str, ctor_stmt: ast.stmt, ctor_call: ast.Call, caller_fn: ast.FunctionDef | ast.AsyncFunctionDef, facts: _WrapperBodyFacts, rationale: str) -> tuple[NominalSourceEdit, ...]:
    wrapper_lines = snapshot.sources_by_file_path[wrapper.file_path].splitlines(keepends=True)
    owner_source = snapshot.sources_by_file_path[owner.file_path]
    owner_lines = owner_source.splitlines(keepends=True)
    wrapper_simple, owner_simple = wrapper.facts.simple_name, owner.facts.simple_name
    family_syms = (owner.symbol, *snapshot.overlap_class_index.descendant_symbols(owner.symbol))
    family_ranges: dict[str, list[tuple[int, int]]] = {}
    family_objs: list[tuple[str, OverlapClass]] = []
    for sym in family_syms:
        try: cls_obj = OverlapClass.for_symbol(snapshot, sym)
        except NeedsInput: continue
        family_objs.append((sym, cls_obj))
        family_ranges.setdefault(cls_obj.file_path, []).append((cls_obj.node.lineno, _node_end_line(cls_obj.node)))
    NeedsInput.fail_if((ext_hit := _external_attribute_access_exists(snapshot, attr_name, {k: tuple(v) for k, v in family_ranges.items()})), f'attribute `.{attr_name}` of `{owner.qualname}` is accessed outside its class family at {ext_hit}.', NeededInput.PROOF)
    NeedsInput.fail_if(not (catalog := _wrapper_member_catalog(wrapper.node)).methods, f'`{wrapper.qualname}` declares no non-init methods to fold onto `{owner.qualname}`.', NeededInput.SOURCE_CHANGE)
    taken_members, taken_attrs, unresolved_ext = _owner_family_attrs_and_members(snapshot, owner)
    member_rename_map: dict[str, str] = {}
    all_wrapper_members = set(catalog.methods) | set(catalog.classvar_names)
    reserved = set(taken_members) | all_wrapper_members
    attr_prefix = f"_{attr_name.lstrip('_')}_"
    for mname in sorted(all_wrapper_members):
        if mname not in taken_members and not (unresolved_ext and not mname.startswith(attr_prefix)): member_rename_map[mname] = mname
        elif attr_name.startswith('_') and not mname.startswith('__'):
            NeedsInput.fail_if((prefixed := f"{attr_prefix}{mname.lstrip('_')}") in reserved, f'folded member `{mname}` from `{wrapper.qualname}` collides on `{owner.qualname}` (even after prefixing to `{prefixed}`).', NeededInput.PROOF)
            reserved.add(prefixed)
            member_rename_map[mname] = prefixed
        elif unresolved_ext and mname not in taken_members:
            raise NeedsInput(f"folding `{wrapper.qualname}`'s `{mname}` onto `{owner.qualname}` could shadow an inherited member of unresolved external base(s) {', '.join(unresolved_ext)}.", NeededInput.PROOF)
        else: raise NeedsInput(f'folding `{wrapper.qualname}` into `{owner.qualname}` collides on member `{mname}`.', NeededInput.PROOF)
    is_dc = _class_is_dataclass(wrapper.node)
    init_fn, post_init_fn = _find_init_lifecycle_methods(wrapper.node, wrapper.qualname)
    stmt_indent = ' ' * ctor_stmt.col_offset
    owner_passthrough_map: dict[str, str] = {}
    new_instance_attrs: set[str] = set()
    init_replacement_lines: list[str] = []
    caller_locals = _collect_local_bindings(caller_fn).all_names
    if is_dc and init_fn is None:
        for bf in _bind_dataclass_call(_extract_dataclass_fields(wrapper.node, wrapper_lines), ctor_call, owner_lines, wrapper_lines, wrapper_simple):
            if (pt := bf.owner_passthrough_target()) is not None and bf.spec.name not in facts.method_self_writes:
                owner_passthrough_map[bf.spec.name] = pt
                continue
            new_instance_attrs.add(bf.spec.name)
            ann_text = bf.spec.annotation_text if owner.file_path == wrapper.file_path else ''
            init_replacement_lines.append(f"{stmt_indent}self.{bf.spec.name}{(f': {ann_text}' if ann_text else '')} = {bf.expr_text}\n")
        if post_init_fn is not None:
            NeedsInput.fail_if(len([*post_init_fn.args.posonlyargs, *post_init_fn.args.args]) != 1, f'`{wrapper.qualname}.__post_init__` takes extra arguments.', NeededInput.PROOF)
            _validate_init_body(post_init_fn.body, wrapper.qualname, '__post_init__', caller_locals, caller_fn.name)
            for p_stmt in post_init_fn.body:
                if _is_docstring_or_pass(p_stmt, 0): continue
                s_ln, e_ln = statement_start_line(p_stmt), _node_end_line(p_stmt)
                init_replacement_lines.extend(reindent_source_lines(_apply_span_replacements_to_block(wrapper_lines[s_ln - 1:e_ln], s_ln, _collect_folded_rewrites(p_stmt, self_name='self', wrapper_simple=wrapper_simple, owner_simple=owner_simple, owner_passthrough_map=owner_passthrough_map, member_rename_map=member_rename_map, include_decl_rename=True)), stmt_indent))
            new_instance_attrs.update(facts.init_self_writes - set(owner_passthrough_map))
    elif init_fn is not None:
        init_self_name, bound_params = _bind_init_call(init_fn, ctor_call, owner_lines, wrapper_lines, wrapper_simple)
        _validate_init_body(init_fn.body, wrapper.qualname, '__init__', caller_locals, caller_fn.name)
        pt_params = {pname: pt for pname, (pexpr, _ptext, _pann) in bound_params.items() if (pt := _owner_passthrough_target(pexpr)) is not None}
        skipped: set[int] = set()
        for idx_s, i_stmt in enumerate(init_fn.body):
            if (assigned := _single_self_attr_assign(i_stmt, init_self_name)) is not None and (rhs_name := name_id(assigned[1])) in pt_params and assigned[0] not in facts.method_self_writes:
                owner_passthrough_map[assigned[0]] = pt_params[rhs_name]
                skipped.add(idx_s)
        load_counts = Counter(n.id for idx_s, st in enumerate(init_fn.body) if idx_s not in skipped for n in iter_ast_nodes(st, ast.Name) if n.id in bound_params and is_load_context(n.ctx))
        param_subst: dict[str, str] = {}
        for pname, (pexpr, ptext, _pann) in bound_params.items():
            if load_counts[pname] <= 1 or is_ast(pexpr, (ast.Name, ast.Constant)) or _owner_passthrough_target(pexpr) is not None: param_subst[pname] = ptext
            else:
                NeedsInput.fail_if((tmp_var := f"_{attr_name.lstrip('_')}_{pname}") in caller_locals, f'temp binding `{tmp_var}` collides with local in `{caller_fn.name}`.', NeededInput.PROOF)
                init_replacement_lines.append(f'{stmt_indent}{tmp_var} = {ptext}\n')
                param_subst[pname] = tmp_var
        for idx_s, i_stmt in enumerate(init_fn.body):
            if idx_s in skipped or _is_docstring_or_pass(i_stmt, idx_s): continue
            s_ln, e_ln = statement_start_line(i_stmt), _node_end_line(i_stmt)
            init_replacement_lines.extend(reindent_source_lines(_apply_span_replacements_to_block(wrapper_lines[s_ln - 1:e_ln], s_ln, _collect_folded_rewrites(i_stmt, self_name=init_self_name, wrapper_simple=wrapper_simple, owner_simple=owner_simple, owner_passthrough_map=owner_passthrough_map, member_rename_map=member_rename_map, param_subst=param_subst)), stmt_indent))
        new_instance_attrs.update(facts.init_self_writes - set(owner_passthrough_map))
    else:
        NeedsInput.fail_if(ctor_call.args or ctor_call.keywords, f'`{wrapper.qualname}` has no `__init__` or `@dataclass` fields yet receives constructor args.', NeededInput.PROOF)
    new_instance_attrs.update(facts.method_self_writes - set(owner_passthrough_map))
    owner_frozen_or_slots = any(_is_dataclass_decorator(d) and _dataclass_restricts_instance_writes(d) for d in owner.node.decorator_list) or _SLOTS_ATTR_NAME in _declared_member_names(owner.node)
    NeedsInput.fail_if(new_instance_attrs and owner_frozen_or_slots, f'`{owner.qualname}` uses frozen/slots semantics; cannot add delegate instance attributes {sorted(new_instance_attrs)}.', NeededInput.PROOF)
    NeedsInput.fail_if((attr_collisions := sorted(new_instance_attrs & taken_attrs)), f"folding `{wrapper.qualname}` into `{owner.qualname}` collides on instance attribute(s) {', '.join(attr_collisions)}.", NeededInput.PROOF)
    if unresolved_ext and (pub_new := sorted(a for a in new_instance_attrs if not a.startswith('_'))):
        raise NeedsInput(f"folding `{wrapper.qualname}` into `{owner.qualname}` adds public instance attribute(s) {', '.join(pub_new)} which could collide with unresolved external base(s) {', '.join(unresolved_ext)}.", NeededInput.PROOF)
    folded_stmts = [stmt for idx_b, stmt in enumerate(wrapper.node.body) if not (_is_docstring_or_pass(stmt, idx_b) or _is_empty_slots_stmt(stmt) or ((fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None and fn.name in _INIT_LIFECYCLE_METHODS) or ((ann_s := as_ast(stmt, ast.AnnAssign)) is not None and (_wrapper_annotation_tag(ann_s.annotation) == 'KW_ONLY' or (is_dc and not _is_classvar_annotation(ann_s.annotation)))))]
    if _class_is_dataclass(owner.node):
        for fstmt in folded_stmts:
            NeedsInput.fail_if((ann_s := as_ast(fstmt, ast.AnnAssign)) is not None and not _is_classvar_annotation(ann_s.annotation), f'`{wrapper.qualname}` declares non-ClassVar annotated attribute that would become a dataclass field on `{owner.qualname}`.', NeededInput.PROOF)
    valid_wrapper_attrs = frozenset(all_wrapper_members | new_instance_attrs | set(owner_passthrough_map))
    rewrites_by_file: dict[str, list[tuple[ast.Attribute, str]]] = {}
    for sym, cls_obj in family_objs:
        parents = _find_parent_map(cls_obj.node)
        is_owner = sym == owner.symbol
        for node in iter_ast_nodes(cls_obj.node, ast.Attribute):
            if node.attr != attr_name or (name_id(node.value) or '') != 'self': continue
            if is_owner and is_store_context(node.ctx) and _node_is_inside(node, ctor_stmt): continue
            NeedsInput.fail_if(is_write_context(node.ctx), f'`self.{attr_name}` is reassigned or deleted at {cls_obj.file_path}:{node.lineno}.', NeededInput.PROOF)
            outer = NeedsInput.require_some(_parent_attr(parents, node), f'`self.{attr_name}` escapes as a bare object reference at {cls_obj.file_path}:{node.lineno}.', NeededInput.PROOF)
            NeedsInput.fail_if(outer.attr not in valid_wrapper_attrs, f'`self.{attr_name}.{outer.attr}` at {cls_obj.file_path}:{outer.lineno} accesses an unknown wrapper attribute.', NeededInput.PROOF)
            rewrites_by_file.setdefault(cls_obj.file_path, []).append((outer, outer.attr))
    owner_body_indent = ' ' * (owner.node.col_offset + 4)
    folded_rendered: list[str] = []
    for stmt in folded_stmts:
        s_ln = statement_start_line(stmt)
        if folded_rendered: folded_rendered.append('\n')
        folded_rendered.extend(reindent_source_lines(_apply_span_replacements_to_block(wrapper_lines[s_ln - 1:_node_end_line(stmt)], s_ln, _collect_folded_rewrites(stmt, self_name='self', wrapper_simple=wrapper_simple, owner_simple=owner_simple, owner_passthrough_map=owner_passthrough_map, member_rename_map=member_rename_map, include_decl_rename=True)), owner_body_indent))
    edits: list[NominalSourceEdit] = []
    ctor_start, ctor_end = statement_start_line(ctor_stmt), _node_end_line(ctor_stmt)
    owner_updated_lines: dict[int, str] = {}
    for file_path, attr_nodes in rewrites_by_file.items():
        file_lines = snapshot.sources_by_file_path[file_path].splitlines(keepends=True)
        by_line: dict[int, list[_SpanReplacement]] = {}
        for outer_node, mname in attr_nodes:
            NeedsInput.fail_if(outer_node.lineno != _node_end_line(outer_node), f'multiline attribute chain `self.{attr_name}.{mname}` at {file_path}:{outer_node.lineno}.', NeededInput.OPERATION)
            by_line.setdefault(outer_node.lineno, []).append(_SpanReplacement.for_node(outer_node, owner_passthrough_map[mname] if mname in owner_passthrough_map else f'self.{member_rename_map.get(mname, mname)}'))
        for lineno, line_reps in sorted(by_line.items()):
            NeedsInput.fail_if(file_path == owner.file_path and ctor_start <= lineno <= ctor_end, f'`self.{attr_name}` is both initialized and accessed on line {lineno}.', NeededInput.PROOF)
            updated = _apply_span_replacements_to_block([file_lines[lineno - 1]], lineno, line_reps)[0]
            if file_path == owner.file_path: owner_updated_lines[lineno] = updated
            else: edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=lineno, end_line=lineno, replacement_lines=(updated,), rationale=rationale))
    replacement_for_ctor = tuple(init_replacement_lines) or ((f"{' ' * ctor_stmt.col_offset}pass\n",) if _removing_stmt_empties_block(caller_fn, ctor_stmt) else ())
    if ctor_end == _node_end_line(owner.node):
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ctor_start, end_line=ctor_end, replacement_lines=(*replacement_for_ctor, '\n', *folded_rendered) if folded_rendered else replacement_for_ctor, rationale=rationale))
    else:
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ctor_start, end_line=ctor_end, replacement_lines=replacement_for_ctor, rationale=rationale))
        _append_folded_member_edits(edits, owner, owner_source, [], folded_rendered, rationale, owner_updated_lines=owner_updated_lines)
    edits.extend(SourceSpanEdit.from_replacement_lines(file_path=owner.file_path, start_line=ln, end_line=ln, replacement_lines=(u,), rationale=rationale) for ln, u in sorted(owner_updated_lines.items()))
    del_start, del_end = _class_line_bounds(wrapper.node)
    edits.append(SourceSpanEdit.from_replacement_lines(file_path=wrapper.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
    if owner.file_path != wrapper.file_path:
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        wrapper_parsed, owner_parsed = parsed_by_path[wrapper.file_path], parsed_by_path[owner.file_path]
        if (owner_mod := as_ast(owner_parsed.module, ast.Module)) is not None:
            wrapper_bindings, owner_bindings = _module_bindings(wrapper_parsed), _module_bindings(owner_parsed)
            imports_to_add = _collect_cross_file_imports(mixin_node=wrapper.node, mixin_module_name=wrapper_parsed.module_name, mixin_bindings=wrapper_bindings, owner_module_name=owner_parsed.module_name, owner_bindings=owner_bindings, mixin_name=wrapper_simple, owner_name=owner_simple, include_decorators=False)
            _apply_cross_file_import_edits(edits=edits, mixin_module_name=wrapper_parsed.module_name, owner_file_path=owner.file_path, owner_source=owner_source, owner_mod=owner_mod, owner_bindings=owner_bindings, mixin_name=wrapper_simple, imports_to_add=imports_to_add, rationale=rationale)
    return tuple(edits)

def _build_ephemeral_helper_edits(snapshot: CodemodSourceSnapshot, wrapper: OverlapClass, caller_file_path: str, caller_module_name: str, caller_fn: ast.FunctionDef | ast.AsyncFunctionDef, raw_sites: Sequence[tuple[ast.stmt, ast.Call]], class_attr_uses: Sequence[_EphemeralUse], facts: _WrapperBodyFacts, rationale: str) -> tuple[NominalSourceEdit, ...]:
    wrapper_simple = wrapper.facts.simple_name
    wrapper_lines = snapshot.sources_by_file_path[wrapper.file_path].splitlines(keepends=True)
    caller_source = snapshot.sources_by_file_path[caller_file_path]
    caller_lines = caller_source.splitlines(keepends=True)
    NeedsInput.fail_if(facts.method_self_writes, f'`{wrapper.qualname}` mutates `self` attributes {sorted(facts.method_self_writes)} outside `__init__`; ephemeral wrapper lift requires read-only state.', NeededInput.PROOF)
    NeedsInput.fail_if(facts.mutable_default_factory_fields, f'`{wrapper.qualname}` owns per-instance default_factory fields {sorted(facts.mutable_default_factory_fields)}; stateful owners are not ephemeral wrappers.', NeededInput.PROOF)
    NeedsInput.fail_if(not (catalog := _wrapper_member_catalog(wrapper.node)).methods, f'`{wrapper.qualname}` declares no non-init methods to lift.', NeededInput.SOURCE_CHANGE)
    for mname, fn_node in catalog.methods.items():
        for dec in fn_node.decorator_list:
            NeedsInput.fail_if((dname := decorator_leaf_name(dec) or '') not in _EPHEMERAL_METHOD_DECORATORS, f'`{wrapper.qualname}.{mname}` carries decorator `@{dname}`; ephemeral wrapper lift supports plain methods, `@property`, `@staticmethod`, and `@classmethod`.', NeededInput.PROOF)
    init_fn, post_init_fn = _find_init_lifecycle_methods(wrapper.node, wrapper.qualname)
    NeedsInput.fail_if(post_init_fn is not None, f'`{wrapper.qualname}` defines `__post_init__`; refusing ephemeral lift.', NeededInput.PROOF)
    uses_dc_init = _class_is_dataclass(wrapper.node) and init_fn is None
    dc_fields = _extract_dataclass_fields(wrapper.node, wrapper_lines) if uses_dc_init else ()
    class_anns = {} if uses_dc_init else {fname: _node_source_text(wrapper_lines, st.annotation) for st in wrapper.node.body if (ann_s := as_ast(st, ast.AnnAssign)) is not None and not (_is_classvar_annotation(ann_s.annotation) or _wrapper_annotation_tag(ann_s.annotation) in ('InitVar', 'KW_ONLY')) and (fname := name_id(ann_s.target))}
    def _bind_site(ctor_call: ast.Call) -> tuple[_BoundFieldValue, ...]:
        if uses_dc_init: return _bind_dataclass_call(dc_fields, ctor_call, caller_lines, wrapper_lines, wrapper_simple)
        if init_fn is None:
            NeedsInput.fail_if(ctor_call.args or ctor_call.keywords, f'`{wrapper.qualname}` has no `__init__` yet receives constructor arguments.', NeededInput.PROOF)
            return ()
        init_self, bound_params = _bind_init_call(init_fn, ctor_call, caller_lines, wrapper_lines, wrapper_simple)
        fields, seen_fields = [], set()
        for idx_s, stmt in enumerate(init_fn.body):
            if _is_docstring_or_pass(stmt, idx_s): continue
            assigned = NeedsInput.require_some(_single_self_attr_assign(stmt, init_self), f'`{wrapper_simple}.__init__` contains non-assignment statement at line {stmt.lineno}.', NeededInput.PROOF)
            fname, rhs, st_ann = assigned
            NeedsInput.fail_if(fname in seen_fields, f'`{wrapper_simple}.__init__` assigns `self.{fname}` more than once.', NeededInput.PROOF)
            seen_fields.add(fname)
            rhs_reps: list[_SpanReplacement] = []
            for n in iter_ast_nodes(rhs, ast.Name):
                if not is_load_context(n.ctx): continue
                NeedsInput.fail_if(n.id == init_self, f'`{wrapper_simple}.__init__` reads `self` while computing `self.{fname}`.', NeededInput.PROOF)
                if n.id in bound_params: rhs_reps.append(_SpanReplacement.for_node(n, bound_params[n.id][1]))
            ann_text = _node_source_text(wrapper_lines, st_ann) if st_ann is not None else class_anns.get(fname, '')
            if (rhs_name := name_id(rhs)) and rhs_name in bound_params:
                pexpr, ptext, pann = bound_params[rhs_name]
                fields.append(_BoundFieldValue(spec=_WrapperFieldSpec(name=fname, annotation_text=ann_text or pann), expr=pexpr, expr_text=ptext))
            else:
                s_ln, e_ln = statement_start_line(stmt), _node_end_line(stmt)
                rewritten = ''.join(_apply_span_replacements_to_block(wrapper_lines[s_ln - 1:e_ln], s_ln, rhs_reps)).strip()
                NeedsInput.fail_if((eq_idx := rewritten.find('=')) == -1, f'cannot extract RHS expression for `self.{fname}` in `{wrapper_simple}.__init__`.', NeededInput.OPERATION)
                fields.append(_BoundFieldValue(spec=_WrapperFieldSpec(name=fname, annotation_text=ann_text), expr=None, expr_text=rewritten[eq_idx + 1:].strip()))
        return tuple(fields)
    first_bound = _bind_site(raw_sites[0][1])
    field_specs = {bf.spec.name: bf.spec for bf in first_bound}
    field_order = tuple(bf.spec.name for bf in first_bound)
    needed_fields_by_method = _compute_needed_fields_by_method(wrapper_simple=wrapper_simple, catalog=catalog, field_order=field_order)
    valid_wrapper_attrs = frozenset(field_order) | frozenset(catalog.methods) | catalog.classvar_names
    valid_class_attrs = catalog.static_names | catalog.classmethod_names | catalog.classvar_names
    for use in class_attr_uses:
        NeedsInput.fail_if(use.member_name not in valid_class_attrs, f'`{wrapper_simple}.{use.member_name}` at {caller_file_path}:{use.attr_node.lineno} is not a staticmethod, classmethod, or class constant.', NeededInput.PROOF)
    caller_local_info = _collect_local_bindings(caller_fn)
    fn_parents = _find_parent_map(caller_fn)
    used_local_names = set(caller_local_info.all_names)
    local_sites: list[tuple[ast.stmt, list[_EphemeralUse], list[tuple[str, str, str]], dict[str, str]]] = []
    chained_sites: list[tuple[_EphemeralUse, dict[str, str]]] = []
    for ctor_stmt, ctor_call in raw_sites:
        bound_fields = _bind_site(ctor_call)
        if (var_assign := _single_var_assign(ctor_stmt)) is not None and var_assign[1] is ctor_call:
            var_name = var_assign[0]
            NeedsInput.fail_if(caller_local_info.is_unsafe_single_binding(var_name), f'wrapper local `{var_name}` is a parameter, nonlocal/global, or reassigned in `{caller_fn.name}`.', NeededInput.PROOF)
            uses, used_fields = _collect_local_var_uses(caller_fn, var_name=var_name, ctor_stmt=ctor_stmt, fn_parents=fn_parents, valid_wrapper_attrs=valid_wrapper_attrs, catalog=catalog, needed_fields_by_method=needed_fields_by_method, field_names=frozenset(field_specs))
            NeedsInput.fail_if(not uses, f'wrapper local `{var_name}` has no attribute/method uses in `{caller_fn.name}`.', NeededInput.PROOF)
            temp_bindings: list[tuple[str, str, str]] = []
            caller_field_expr: dict[str, str] = {}
            for bf in bound_fields:
                if bf.spec.name not in used_fields: continue
                if bf.can_inline_direct(caller_local_info): caller_field_expr[bf.spec.name] = bf.expr_text
                else:
                    NeedsInput.fail_if((tmp_name := f"_{var_name.lstrip('_')}_{bf.spec.name}") in used_local_names, f'temp binding `{tmp_name}` collides with local in `{caller_fn.name}`.', NeededInput.PROOF)
                    used_local_names.add(tmp_name)
                    temp_bindings.append((bf.spec.name, tmp_name, bf.expr_text))
                    caller_field_expr[bf.spec.name] = tmp_name
            local_sites.append((ctor_stmt, uses, temp_bindings, caller_field_expr))
        else:
            outer_attr = NeedsInput.require_some(_parent_attr(fn_parents, ctor_call), f'`{wrapper.qualname}(...)` at {caller_file_path}:{ctor_call.lineno} escapes as a bare object.', NeededInput.PROOF)
            NeedsInput.fail_if((mname := outer_attr.attr) not in valid_wrapper_attrs, f'chained wrapper access `.{mname}` is not a declared member of `{wrapper.qualname}`.', NeededInput.PROOF)
            outer_call = _parent_call(fn_parents, outer_attr)
            NeedsInput.fail_if(catalog.is_callable_method(mname) and outer_call is None, f'chained bound method `{wrapper_simple}(...).{mname}` escapes without call.', NeededInput.PROOF)
            chained_sites.append((_EphemeralUse(attr_node=outer_attr, member_name=mname, call_node=outer_call), {bf.spec.name: bf.expr_text for bf in bound_fields}))
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    wrapper_parsed, caller_parsed = parsed_by_path[wrapper.file_path], parsed_by_path[caller_file_path]
    dest_file_path, dest_module_name = caller_file_path, caller_module_name
    if caller_file_path != wrapper.file_path:
        try: _collect_cross_file_imports(mixin_node=wrapper.node, mixin_module_name=wrapper_parsed.module_name, mixin_bindings=_module_bindings(wrapper_parsed), owner_module_name=caller_parsed.module_name, owner_bindings=_module_bindings(caller_parsed), mixin_name=wrapper_simple, owner_name='', include_decorators=False)
        except NeedsInput: dest_file_path, dest_module_name = wrapper.file_path, wrapper_parsed.module_name
    dest_taken = set(_module_bindings(parsed_by_path[dest_file_path]).all_bound) | _BUILTIN_NAMES
    if dest_file_path == wrapper.file_path: dest_taken.discard(wrapper_simple)
    leading = len(wrapper_simple) - len(wrapper_simple.lstrip('_'))
    prefix = f"{'_' * leading}{_CAMEL_BOUNDARY_2.sub('\\1_\\2', _CAMEL_BOUNDARY_1.sub('\\1_\\2', core)).lower()}" if (core := wrapper_simple[leading:]) else wrapper_simple
    fn_name_map, const_name_map, used_dest_names = {}, {}, set(dest_taken)
    for mname in catalog.methods:
        cand = f"{('_' if (mname.startswith('_') or prefix.startswith('_')) else '')}{prefix.lstrip('_')}_{mname.lstrip('_')}"
        NeedsInput.fail_if(cand in used_dest_names, f'lifted function name `{cand}` collides with existing symbol in `{dest_module_name}`.', NeededInput.PROOF)
        used_dest_names.add(cand)
        fn_name_map[mname] = cand
    classvar_stmts: list[tuple[str, ast.stmt]] = []
    for idx_b, stmt in enumerate(wrapper.node.body):
        if not (_is_docstring_or_pass(stmt, idx_b) or _is_empty_slots_stmt(stmt)) and (cname := _statement_name(stmt)) and cname in catalog.classvar_names:
            cand = f"_{prefix.lstrip('_').upper()}_{cname.lstrip('_')}" if cname in dest_taken else cname
            NeedsInput.fail_if(cand in used_dest_names, f'lifted constant `{cand}` collides with existing symbol in `{dest_module_name}`.', NeededInput.PROOF)
            used_dest_names.add(cand)
            const_name_map[cname] = cand
            classvar_stmts.append((cname, stmt))
    rendered_blocks = [_render_lifted_classvar_stmt(cs, orig_const=oc, new_const=const_name_map[oc], wrapper_lines=wrapper_lines) for oc, cs in classvar_stmts]
    rendered_blocks.extend(_render_lifted_ephemeral_function(m, wrapper_lines=wrapper_lines, wrapper_simple=wrapper_simple, field_specs=field_specs, needed_fields=needed_fields_by_method[m.name], fn_name_map=fn_name_map, const_name_map=const_name_map, needed_fields_by_method=needed_fields_by_method, catalog=catalog) for m in catalog.methods.values())
    combined_lifted: list[str] = []
    for idx, block in enumerate(rendered_blocks):
        if idx > 0: combined_lifted.extend(['\n', '\n'])
        combined_lifted.extend(block)
    edits: list[SourceSpanEdit] = []
    del_start, del_end = _class_line_bounds(wrapper.node)
    edits.append(SourceSpanEdit.from_replacement_lines(file_path=wrapper.file_path, start_line=del_start, end_line=del_end, replacement_lines=tuple(combined_lifted) if dest_file_path == wrapper.file_path else (), rationale=rationale))
    caller_span_reps: list[_SpanReplacement] = []
    called_top_names: set[str] = set()
    def _record_use(use: _EphemeralUse, fexpr: Mapping[str, str]) -> None:
        rep, top_name = use.build_replacement(caller_lines=caller_lines, fn_name_map=fn_name_map, const_name_map=const_name_map, needed_fields_by_method=needed_fields_by_method, property_names=catalog.property_names, caller_field_expr=fexpr)
        if top_name: called_top_names.add(top_name)
        caller_span_reps.append(rep)
    same_file_caller = caller_file_path == wrapper.file_path
    for ctor_stmt, uses, temp_bindings, fexpr in local_sites:
        stmt_indent = ' ' * ctor_stmt.col_offset
        ctor_reps = [f"{stmt_indent}{lv}{(f': {field_specs[fn].annotation_text}' if same_file_caller and field_specs[fn].annotation_text else '')} = {ex}\n" for fn, lv, ex in temp_bindings]
        if not ctor_reps and _removing_stmt_empties_block(caller_fn, ctor_stmt): ctor_reps = [f'{stmt_indent}pass\n']
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=caller_file_path, start_line=statement_start_line(ctor_stmt), end_line=_node_end_line(ctor_stmt), replacement_lines=tuple(ctor_reps), rationale=rationale))
        for use in uses: _record_use(use, fexpr)
    for use, fexpr in chained_sites: _record_use(use, fexpr)
    for use in class_attr_uses: _record_use(use, {})
    merged_ranges: list[tuple[int, int, list[_SpanReplacement]]] = []
    for rep in sorted(caller_span_reps, key=lambda r: (r.start_line, r.end_line)):
        if merged_ranges and rep.start_line <= merged_ranges[-1][1]:
            ps, pe, pr = merged_ranges[-1]
            merged_ranges[-1] = (ps, max(pe, rep.end_line), [*pr, rep])
        else: merged_ranges.append((rep.start_line, rep.end_line, [rep]))
    insert_into_caller = dest_file_path != wrapper.file_path and dest_file_path == caller_file_path
    pending_insert_line = _lifted_insertion_line_before_top_level_exec(caller_parsed.module, max((e for _, e, _ in merged_ranges), default=0)) if insert_into_caller else None
    append_at_eof, eof_line, eof_handled = insert_into_caller and pending_insert_line is None, len(caller_lines), False
    lifted_prefix: tuple[str, ...] = ()
    if pending_insert_line is not None:
        leading_sep = ('\n', '\n') if pending_insert_line > 1 and caller_lines[pending_insert_line - 2].strip() else ()
        if (lb := list(combined_lifted)) and (not lb[-1].endswith('\n')): lb[-1] = f'{lb[-1]}\n'
        lifted_prefix = (*leading_sep, *lb, '\n', '\n')
    for s_ln, e_ln, reps in merged_ranges:
        updated = _apply_span_replacements_to_block(caller_lines[s_ln - 1:e_ln], s_ln, reps)
        if pending_insert_line is not None and s_ln <= pending_insert_line <= e_ln:
            off = pending_insert_line - s_ln
            updated = [*updated[:off], *lifted_prefix, *updated[off:]]
            pending_insert_line = None
        elif append_at_eof and e_ln == eof_line:
            updated = [*updated, '\n', '\n', *combined_lifted]
            eof_handled = True
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=caller_file_path, start_line=s_ln, end_line=e_ln, replacement_lines=tuple(updated), rationale=rationale))
    if pending_insert_line is not None:
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=caller_file_path, start_line=pending_insert_line, end_line=pending_insert_line, replacement_lines=(*lifted_prefix, caller_lines[pending_insert_line - 1]), rationale=rationale))
    elif append_at_eof and not eof_handled:
        if (tail := (caller_lines[-1] if caller_lines else '')) and (not tail.endswith('\n')): tail = f'{tail}\n'
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=caller_file_path, start_line=eof_line, end_line=eof_line, replacement_lines=(tail, '\n', '\n', *combined_lifted), rationale=rationale))
    cross_import_edits: list[NominalSourceEdit] = []
    if caller_file_path != wrapper.file_path and (caller_mod := as_ast(caller_parsed.module, ast.Module)) is not None:
        caller_bindings = _module_bindings(caller_parsed)
        imports_to_add = (
            _collect_cross_file_imports(
                mixin_node=wrapper.node,
                mixin_module_name=wrapper_parsed.module_name,
                mixin_bindings=_module_bindings(wrapper_parsed),
                owner_module_name=caller_parsed.module_name,
                owner_bindings=caller_bindings,
                mixin_name=wrapper_simple,
                owner_name='',
                include_decorators=False,
            )
            if dest_file_path == caller_file_path
            else tuple(
                line.rstrip('\n')
                for line in _format_from_import_lines(
                    '',
                    wrapper_parsed.module_name,
                    [ast.alias(name=nm, asname=None) for nm in sorted(called_top_names)],
                )
            )
            if called_top_names
            else ()
        )
        _apply_cross_file_import_edits(
            edits=cross_import_edits,
            mixin_module_name=wrapper_parsed.module_name,
            owner_file_path=caller_file_path,
            owner_source=caller_source,
            owner_mod=caller_mod,
            owner_bindings=caller_bindings,
            mixin_name=wrapper_simple,
            imports_to_add=imports_to_add,
            rationale=rationale,
        )
    return (*_wrap_overlong_span_edits(edits), *cross_import_edits)

def _discover_single_caller_edits(snapshot: CodemodSourceSnapshot, wrapper: OverlapClass, rationale: str) -> tuple[NominalSourceEdit, ...]:
    NeedsInput.fail_if((r := _registered_family_refusal_reason(snapshot, wrapper)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _open_extension_ancestor_refusal_reason(snapshot, wrapper)), r, NeededInput.PROOF)
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    wrapper_parsed, wrapper_simple = parsed_by_path[wrapper.file_path], wrapper.facts.simple_name
    NeedsInput.fail_if((r := _string_import_refusal_reason(snapshot, wrapper_parsed.module_name, wrapper_simple)), r, NeededInput.PROOF)
    NeedsInput.fail_if((r := _non_direct_import_refusal_reason(snapshot, {wrapper_parsed.module_name: frozenset({wrapper_simple})}, {wrapper_simple: wrapper.file_path})), r, NeededInput.PROOF)
    NeedsInput.fail_if(_module_declares_all_export(wrapper_parsed.module, wrapper_simple), f'`{wrapper.qualname}` is publicly exported via `__all__` in `{wrapper_parsed.module_name}`.', NeededInput.PROOF)
    NeedsInput.fail_if(snapshot.overlap_class_index.descendant_symbols(wrapper.symbol), f'`{wrapper.qualname}` has subclass(es); use `collapse-mixin` instead.', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(wrapper.node.keywords, f'`{wrapper.qualname}` declares class header keywords (`metaclass=...` / family kwargs).', NeededInput.PROOF)
    for base in wrapper.node.bases:
        NeedsInput.fail_if(_base_simple_name(base) not in _TRIVIAL_WRAPPER_BASES, f'`{wrapper.qualname}` inherits non-trivial base `{ast.unparse(base)}`; collapse-single-caller-wrapper requires a plain leaf wrapper.', NeededInput.PROOF)
    for dec in wrapper.node.decorator_list:
        NeedsInput.fail_if(not _is_dataclass_decorator(dec), f'`{wrapper.qualname}` carries non-dataclass decorator `@{ast.unparse(dec)}`.', NeededInput.PROOF)
    facts = _inspect_wrapper_body(wrapper.node, wrapper_simple)
    NeedsInput.fail_if(facts.has_blocking, f'`{wrapper.qualname}` uses `super()`, name-mangled attributes, class introspection, or self-construction.', NeededInput.PROOF)
    ctor_sites: list[tuple[str, str, ast.ClassDef | None, ast.FunctionDef | ast.AsyncFunctionDef, ast.stmt, ast.Call]] = []
    other_refs: list[tuple[str, PositionedAstNode, ast.AST | None]] = []
    importing_files: list[str] = []
    for parsed in snapshot.parsed_modules:
        if parsed.file_path == wrapper.file_path:
            imports_by_name, mod_aliases = True, frozenset()
        else:
            bindings = _module_bindings(parsed)
            imports_by_name = imports_any = False
            aliases: set[str] = set()
            for imp in bindings.import_nodes:
                if (imp_from := as_ast(imp, ast.ImportFrom)) is not None:
                    if (resolved := bindings._resolve_import_from_module(imp_from)) == wrapper_parsed.module_name or resolved.endswith(f'.{wrapper_parsed.module_name}'):
                        for alias in imp_from.names:
                            if alias.name == wrapper_simple:
                                imports_any = True
                                if not alias_names(alias): imports_by_name = True
                    elif wrapper_parsed.module_name.startswith(f'{resolved}.'):
                        tail = wrapper_parsed.module_name[len(resolved) + 1:]
                        for alias in imp_from.names:
                            if alias.name == tail:
                                exp = alias_names(alias)
                                aliases.add(exp[0] if exp else alias.name)
                elif (imp_node := as_ast(imp, ast.Import)) is not None:
                    for alias in imp_node.names:
                        if alias.name == wrapper_parsed.module_name or alias.name.endswith(f'.{wrapper_parsed.module_name}'):
                            exp = alias_names(alias)
                            aliases.add(exp[0] if exp else alias.name.split('.')[0])
            mod_aliases = frozenset(aliases)
            if imports_any: importing_files.append(parsed.file_path)
            if not imports_by_name and not mod_aliases: continue
        for ref_node, enc_cls, enc_fn, parent in _collect_scoped_name_refs(parsed.module, wrapper_simple, mod_aliases, wrapper.node if parsed.file_path == wrapper.file_path else None):
            if not imports_by_name and is_ast(ref_node, ast.Name): continue
            if (call_node := as_ast(parent, ast.Call)) is not None and call_node.func is ref_node:
                NeedsInput.fail_if(enc_fn is None, f'`{wrapper.qualname}` is constructed at module/class scope at {parsed.file_path}:{call_node.lineno}.', NeededInput.PROOF)
                stmt_node = NeedsInput.require_some(_statement_enclosing_node(enc_fn, call_node), f'cannot resolve enclosing statement for `{wrapper.qualname}(...)` at {parsed.file_path}:{call_node.lineno}.', NeededInput.PROOF)
                ctor_sites.append((parsed.file_path, parsed.module_name, enc_cls, enc_fn, stmt_node, call_node))
            else: other_refs.append((parsed.file_path, ref_node, parent))
    NeedsInput.fail_if(not ctor_sites, f'`{wrapper.qualname}` has 0 construction sites.', NeededInput.SOURCE_CHANGE)
    caller_identities = {(cf, fn) for cf, _cm, _ec, fn, _st, _call in ctor_sites}
    NeedsInput.fail_if(len(caller_identities) != 1, f'`{wrapper.qualname}` is constructed from {len(caller_identities)} distinct functions/methods; collapse-single-caller-wrapper requires exactly 1 calling function/method.', NeededInput.SOURCE_CHANGE)
    caller_file, caller_mod, enc_cls, caller_fn, first_stmt, first_call = ctor_sites[0]
    if (extra_importers := [fp for fp in importing_files if fp != caller_file]):
        raise NeedsInput(f'`{wrapper.qualname}` is imported by non-caller module `{extra_importers[0]}` (barrel re-export or secondary importer).', NeededInput.PROOF)
    assigned = _single_self_attr_assign(first_stmt, 'self') if len(ctor_sites) == 1 and enc_cls is not None else None
    is_mode1 = assigned is not None and assigned[1] is first_call
    ctor_stmts = [st for _cf, _cm, _ec, _fn, st, _c in ctor_sites]
    caller_parents = _find_parent_map(parsed_by_path[caller_file].module)
    class_attr_uses: list[_EphemeralUse] = []
    for ref_file, ref_node, parent in other_refs:
        if ref_file == caller_file:
            if any((ann_st := as_ast(st, ast.AnnAssign)) is not None and _node_is_inside(ref_node, ann_st.annotation) for st in ctor_stmts): continue
            if not is_mode1 and (attr_node := as_ast(parent, ast.Attribute)) is not None and attr_node.value is ref_node:
                class_attr_uses.append(_EphemeralUse(attr_node=attr_node, member_name=attr_node.attr, call_node=_parent_call(caller_parents, attr_node)))
                continue
        raise NeedsInput(f'`{wrapper.qualname}` is referenced outside its sole construction at {ref_file}:{ref_node.lineno}.', NeededInput.SOURCE_CHANGE)
    if is_mode1 and enc_cls is not None and assigned is not None:
        return _build_owner_delegate_edits(snapshot, wrapper, OverlapClass.for_symbol(snapshot, f'{caller_mod}.{enc_cls.name}'), assigned[0], first_stmt, first_call, caller_fn, facts, rationale)
    return _build_ephemeral_helper_edits(snapshot, wrapper, caller_file, caller_mod, caller_fn, tuple((st, c) for _cf, _cm, _ec, _fn, st, c in ctor_sites), tuple(class_attr_uses), facts, rationale)

def screen_single_caller_wrapper_candidate(wrapper_node: ast.ClassDef, wrapper_module_tree: ast.Module, caller_tree: ast.Module, caller_lines_of_calls: Sequence[int], wrapper_simple: str) -> WrapperCollapseMode | None:
    if not caller_lines_of_calls or wrapper_node.keywords or any(_base_simple_name(b) not in _TRIVIAL_WRAPPER_BASES for b in wrapper_node.bases) or any(not _is_dataclass_decorator(d) for d in wrapper_node.decorator_list) or _module_declares_all_export(wrapper_module_tree, wrapper_simple):
        return None
    if (facts := _inspect_wrapper_body(wrapper_node, wrapper_simple)).has_blocking: return None
    try: catalog = _wrapper_member_catalog(wrapper_node)
    except NeedsInput: return None
    if not catalog.methods: return None
    target_line = caller_lines_of_calls[0]
    enclosing_fn = enclosing_cls = None
    for node in ast.walk(caller_tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= target_line <= _node_end_line(node):
            if enclosing_fn is None or node.lineno > enclosing_fn.lineno: enclosing_fn = node
        elif isinstance(node, ast.ClassDef) and node.lineno <= target_line <= _node_end_line(node):
            if enclosing_cls is None or node.lineno > enclosing_cls.lineno: enclosing_cls = node
    if enclosing_fn is None or any(not enclosing_fn.lineno <= ln <= _node_end_line(enclosing_fn) for ln in caller_lines_of_calls): return None
    ctor_calls = [n for n in iter_ast_nodes(enclosing_fn, ast.Call) if (name_id(n.func) or '') == wrapper_simple or ((a := as_ast(n.func, ast.Attribute)) is not None and a.attr == wrapper_simple)]
    if not ctor_calls or any(any(is_ast(a, ast.Starred) for a in c.args) or CallKeywords.of(c.keywords).splats for c in ctor_calls): return None
    if len(ctor_calls) == 1 and enclosing_cls is not None and (stmt := _statement_enclosing_node(enclosing_fn, ctor_calls[0])) is not None and (assigned := _single_self_attr_assign(stmt, 'self')) is not None and assigned[1] is ctor_calls[0]:
        attr_name, cls_parents = assigned[0], _find_parent_map(enclosing_cls)
        if all((_node_is_inside(n, stmt) and is_store_context(n.ctx)) or (not is_write_context(n.ctx) and _parent_attr(cls_parents, n) is not None) for n in iter_ast_nodes(enclosing_cls, ast.Attribute) if n.attr == attr_name and (name_id(n.value) or '') == 'self'):
            return OwnerDelegateCollapseMode(attr_name=attr_name)
    if facts.has_ephemeral_blocking_state() or any(isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef)) and st.name == _POST_INIT_METHOD_NAME for st in wrapper_node.body): return None
    if any((decorator_leaf_name(d) or '') not in _EPHEMERAL_METHOD_DECORATORS for fn in catalog.methods.values() for d in fn.decorator_list): return None
    if _class_is_dataclass(wrapper_node):
        field_order: tuple[str, ...] | None = tuple(fname for st in wrapper_node.body if (ann_s := as_ast(st, ast.AnnAssign)) is not None and (fname := name_id(ann_s.target)) and not _is_classvar_annotation(ann_s.annotation) and _wrapper_annotation_tag(ann_s.annotation) != 'KW_ONLY')
    else:
        field_order = tuple(sorted(facts.init_self_writes))
        for st in wrapper_node.body:
            if (init_node := as_ast(st, ast.FunctionDef)) is not None and init_node.name == _INIT_METHOD_NAME:
                if variadic_parameters(init_node.args): return None
                all_pos = [*init_node.args.posonlyargs, *init_node.args.args]
                init_self = all_pos[0].arg if all_pos else 'self'
                for idx_is, i_st in enumerate(init_node.body):
                    if not _is_docstring_or_pass(i_st, idx_is) and ((asgn := _single_self_attr_assign(i_st, init_self)) is None or any(n.id == init_self for n in iter_ast_nodes(asgn[1], ast.Name))): return None
    try: needed = _compute_needed_fields_by_method(wrapper_simple=wrapper_simple, catalog=catalog, field_order=field_order)
    except NeedsInput: return None
    fn_parents, local_info = _find_parent_map(enclosing_fn), _collect_local_bindings(enclosing_fn)
    allowed_chained = set(catalog.methods) | set(field_order) | set(catalog.classvar_names)
    label = ''
    for c_call in ctor_calls:
        if (stmt := _statement_enclosing_node(enclosing_fn, c_call)) is None: return None
        if (var_assign := _single_var_assign(stmt)) is not None and var_assign[1] is c_call:
            if local_info.is_unsafe_single_binding((var_name := var_assign[0])): return None
            try: uses, _uf = _collect_local_var_uses(enclosing_fn, var_name=var_name, ctor_stmt=stmt, fn_parents=fn_parents, valid_wrapper_attrs=frozenset(allowed_chained), catalog=catalog, needed_fields_by_method=needed, field_names=frozenset(field_order))
            except NeedsInput: return None
            if not uses: return None
            label = label or var_name
        else:
            if (oattr := _parent_attr(fn_parents, c_call)) is None or oattr.attr not in allowed_chained or (catalog.is_callable_method(oattr.attr) and _parent_call(fn_parents, oattr) is None): return None
            label = label or oattr.attr
    return EphemeralHelperCollapseMode(binding_label=label or wrapper_simple)

@dataclass(frozen=True, kw_only=True)
class CollapseSingleCallerWrapperOperation(DynamicTargetLoweringOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        wrapper = OverlapClass.require(snapshot, self.target)
        return _discover_single_caller_edits(snapshot, wrapper, self.rationale_text(f'Collapses single-caller wrapper `{wrapper.qualname}` onto its sole owner / module functions and deletes `{wrapper.qualname}` (Paper 1 Thm 4.6).'))

def _strip_leading_docstring(owner: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]:
    return owner.body[1:] if ast.get_docstring(owner, clean=False) is not None else list(owner.body)

def _forwarded_attr_if_pure_forwarder(node: ast.FunctionDef | ast.AsyncFunctionDef, provider_methods: frozenset[str]) -> str | None:
    if node.name not in provider_methods or node.decorator_list or len((body := _strip_leading_docstring(node))) != 1: return None
    if (call := as_ast((body[0].value if isinstance(body[0], (ast.Return, ast.Expr)) else None), ast.Call)) is None or (fa := as_ast(call.func, ast.Attribute)) is None or fa.attr != node.name: return None
    return pair[1] if (pair := _wrapper_simple_attr(fa.value)) is not None and pair[0] == 'self' else None

def _is_zero_arg_provider_init(node: ast.FunctionDef | ast.AsyncFunctionDef, provider_names: frozenset[str], forwarded_attrs: frozenset[str]) -> bool:
    if node.name != '__init__' or node.decorator_list or len(node.args.posonlyargs) + len(node.args.args) != 1 or any((node.args.vararg, node.args.kwonlyargs, node.args.kwarg)) or not (body := _strip_leading_docstring(node)):
        return False
    saw_assign = False
    for stmt in body:
        if isinstance(stmt, ast.Expr) and (c := as_ast(stmt.value, ast.Call)) is not None and not c.args and not c.keywords and (fa := as_ast(c.func, ast.Attribute)) is not None and fa.attr == '__init__' and (recv := as_ast(fa.value, ast.Call)) is not None and name_id(recv.func) == 'super' and not recv.args and not recv.keywords:
            continue
        if (asgn := as_ast(stmt, ast.Assign)) is not None and len(asgn.targets) == 1 and (pair := _wrapper_simple_attr(asgn.targets[0])) is not None and pair[0] == 'self' and pair[1] in forwarded_attrs and (c := as_ast(asgn.value, ast.Call)) is not None and name_id(c.func) in provider_names and not c.args and not c.keywords:
            saw_assign = True
            continue
        return False
    return saw_assign

@dataclass(frozen=True, kw_only=True)
class CollapseWrapperTowerOperation(DynamicTargetLoweringOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        leaf_cls = OverlapClass.require(snapshot, self.target)
        verdicts = snapshot.class_overlap_verdicts
        matched = NeedsInput.require_some(next((c for c in find_wrapper_tower_candidates(verdicts.class_index, class_uses=verdicts.uses, declared_c3=verdicts) if c.leaf.symbol == leaf_cls.symbol), None), f'Class `{leaf_cls.qualname}` is not the leaf of a proven compound wrapper tower.')
        flat_records = (matched.base, *matched.matched_providers)
        flat_base_names = tuple(rec.simple_name for rec in flat_records)
        provider_names = frozenset(rec.simple_name for rec in matched.matched_providers)
        provider_methods = frozenset(m for prov in matched.matched_providers for m in prov.method_names if not (m.startswith('__') and m.endswith('__')))
        deleted_inter_names = frozenset(inter.simple_name for inter in matched.intermediate_wrappers)
        rationale = self.rationale_text(f"Collapses wrapper tower `{matched.base.simple_name} -> {', '.join(i.simple_name for i in matched.intermediate_wrappers)} -> {matched.leaf.simple_name}` into flat MI `class {matched.leaf.simple_name}({', '.join(flat_base_names)})` and deletes {len(matched.intermediate_wrappers)} intermediate wrapper(s) (Paper 1 Fig. 10, Thm 4.6).")
        leaf_path = Path(matched.leaf.file_path)
        def _find_cls(tree: ast.Module, line: int, name: str) -> ast.ClassDef | None:
            return next((n for n in iter_ast_nodes(tree, ast.ClassDef) if n.name == name and n.lineno == line), None)
        by_file_removals: dict[Path, list[tuple[int, int]]] = {}
        for inter in matched.intermediate_wrappers:
            inter_path = Path(inter.file_path)
            inter_node = _find_cls(ast.parse(snapshot.sources_by_file_path[str(inter_path)]), inter.line, inter.simple_name)
            NeedsInput.fail_if(inter_node is None or not (inter_end := inter_node.end_lineno or 0), f'Could not locate AST span for intermediate wrapper `{inter.qualname}`.')
            by_file_removals.setdefault(inter_path, []).append((min((d.lineno for d in inter_node.decorator_list), default=inter_node.lineno) - 1, inter_end))
        leaf_tree = ast.parse(snapshot.sources_by_file_path[str(leaf_path)])
        leaf_node = _find_cls(leaf_tree, matched.leaf.line, matched.leaf.simple_name)
        NeedsInput.fail_if(leaf_node is None or not (leaf_node.end_lineno or 0), f'Could not locate AST span for leaf class `{matched.leaf.qualname}`.')
        forwarded_attrs: set[str] = set()
        kept_body: list[ast.stmt] = []
        leaf_removals = by_file_removals.setdefault(leaf_path, [])
        for stmt in leaf_node.body:
            if (fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None and (attr := _forwarded_attr_if_pure_forwarder(fn, provider_methods)) is not None:
                forwarded_attrs.add(attr)
                if (stmt_end := stmt.end_lineno or 0): leaf_removals.append((stmt.lineno - 1, stmt_end))
            else: kept_body.append(stmt)
        forwarded_attr_set = frozenset(forwarded_attrs)
        final_kept: list[ast.stmt] = []
        for stmt in kept_body:
            if forwarded_attr_set and (fn := as_ast(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))) is not None and _is_zero_arg_provider_init(fn, provider_names, forwarded_attr_set):
                if (stmt_end := stmt.end_lineno or 0): leaf_removals.append((stmt.lineno - 1, stmt_end))
            else: final_kept.append(stmt)
        existing_imported = {a.asname or a.name for st in leaf_tree.body if isinstance(st, (ast.Import, ast.ImportFrom)) for a in st.names}
        missing_imports: list[str] = []
        for rec in flat_records:
            if rec.file_path != matched.leaf.file_path and rec.simple_name not in existing_imported:
                missing_imports.append(f'from {rec.module_name} import {rec.simple_name}\n')
                existing_imported.add(rec.simple_name)
        edits: list[SourceSpanEdit] = []
        for fpath in sorted(set(by_file_removals) | {leaf_path}):
            lines = snapshot.sources_by_file_path[str(fpath)].splitlines(keepends=True)
            replacements: list[tuple[int, int, str]] = [(s, e, '') for s, e in by_file_removals.get(fpath, [])]
            if fpath == leaf_path:
                for st in leaf_tree.body:
                    if isinstance(st, ast.ImportFrom) and (end_ln := st.end_lineno or 0) and len((kept := [a for a in st.names if (a.asname or a.name) not in deleted_inter_names])) < len(st.names):
                        replacements.append((st.lineno - 1, end_ln, f"from {'.' * st.level}{st.module or ''} import {', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in kept)}\n" if kept else ''))
                start_idx = end_idx = leaf_node.lineno - 1
                header_chunk = ''
                while end_idx < len(lines):
                    header_chunk += lines[end_idx]
                    end_idx += 1
                    if header_chunk.rstrip().endswith(':'): break
                indent = header_chunk[:len(header_chunk) - len(header_chunk.lstrip())]
                replacements.append((start_idx, end_idx, (f"{indent}class {leaf_node.name}({', '.join(flat_base_names)}):\n{f'{indent}    pass\n' if not final_kept else ''}")))
                if missing_imports:
                    has_doc = ast.get_docstring(leaf_tree, clean=False) is not None
                    ins = 0
                    for idx, st in enumerate(leaf_tree.body):
                        if not ((idx == 0 and has_doc) or isinstance(st, (ast.Import, ast.ImportFrom))): break
                        ins = max(ins, st.end_lineno or 0)
                    replacements.append((ins, ins, ''.join(missing_imports)))
            new_lines = list(lines)
            for s, e, text in sorted(replacements, key=lambda r: (r[0], r[1]), reverse=True):
                new_lines[s:e] = [text] if text else []
            if (new_src := re.sub(r'\n{3,}', '\n\n', ''.join(new_lines)).lstrip('\n')) and not new_src.endswith('\n'): new_src += '\n'
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=str(fpath), start_line=1, end_line=max(len(lines), 1), replacement_lines=tuple(new_src.splitlines(keepends=True)), rationale=rationale))
        return tuple(edits)
