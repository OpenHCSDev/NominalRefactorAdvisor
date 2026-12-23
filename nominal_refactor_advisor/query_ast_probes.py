from __future__ import annotations
import ast
import re
from bisect import bisect_left
from dataclasses import dataclass
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import ClassVar, Self
from nominal_refactor_advisor.ast_field_decoders import optional_values, statement_start_line
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.builtin_calls import BuiltinCall
from nominal_refactor_advisor.query_records import ForeignValueAdapter
from nominal_refactor_advisor.semantic_match import as_ast, is_ast
_PASSTHROUGH_ITER_FUNCS: frozenset[str] = frozenset({'enumerate', 'reversed', 'sorted', 'iter', 'tuple', 'list', 'set', 'frozenset'})
_ARGPARSE_DECL_CALL_NAMES: frozenset[str] = frozenset({'ArgumentParser', 'add_argument', 'add_parser', 'add_mutually_exclusive_group'})
_COMMIT_PIN = re.compile('^[0-9a-f]{40}$')

@dataclass(frozen=True)
class _ConstantValueAdapter(ForeignValueAdapter):
    __registry__: ClassVar[dict[type, type[_ConstantValueAdapter]]]
    __registry_key__: ClassVar[str] = 'adapts'
    @classmethod
    def decode(cls, value: object) -> _ConstantValueAdapter: return cls.decode_with_fallback(value, cls.__registry__, _FallbackConstantAdapter)
    def as_str_tuple(self) -> tuple[str, ...]: return ()
    def record_true_keyword(self, arg_name: str, target: set[str]) -> None: del arg_name, target
    def is_revision_literal(self) -> bool: return False
@dataclass(frozen=True)
class _FallbackConstantAdapter(_ConstantValueAdapter):
    adapts = object
@dataclass(frozen=True)
class _IntConstantAdapter(_ConstantValueAdapter):
    value: int
    adapts = int
    def is_revision_literal(self) -> bool: return True
@dataclass(frozen=True)
class _StrConstantAdapter(_ConstantValueAdapter):
    adapts = str
    value: str
    def as_str_tuple(self) -> tuple[str, ...]: return (self.value,)
    def is_revision_literal(self) -> bool: return not _COMMIT_PIN.match(self.value)
@dataclass(frozen=True)
class _BoolConstantAdapter(_ConstantValueAdapter):
    adapts = bool
    value: bool
    def record_true_keyword(self, arg_name: str, target: set[str]) -> None:
        if self.value: target.add(arg_name)

def _constant_str_probe(node: ast.AST) -> list[str]:
    if (node := as_ast(node, ast.Constant)) is None: return []
    _result: list[str] = []
    _result.extend(_ConstantValueAdapter.decode(node.value).as_str_tuple())
    return _result

def _constant_str_values(node: ast.AST) -> tuple[str, ...]: return tuple(_constant_str_probe(node))

def _bare_name_id(node: ast.AST) -> str: return ExpressionReference.decoded(node).identifier or ''

def _name_or_attr_tail(node: ast.expr) -> str: return ExpressionReference.decoded(node).terminal_name or ''

def argparse_dest(call: ast.Call) -> str:
    for keyword in call.keywords:
        if keyword.arg == 'dest': return next(iter(_constant_str_values(keyword.value)), '')
    options = [text for argument in call.args for text in _constant_str_values(argument)]
    return next((text for text in options if text.startswith('--')), next(iter(options), '')).lstrip('-').replace('-', '_')

def _dotted_name(expr: ast.expr) -> str:
    parts: list[str] = []
    cur: ast.expr = expr
    while True:
        match cur:
            case ast.Name(id=nm): parts.append(nm); return '.'.join(reversed(parts))
            case ast.Attribute(attr=a, value=v): parts.append(a); cur = v
            case ast.Subscript(value=v): cur = v
            case _: return ''

def _compact_expr_label_probe(node: ast.AST, max_len: int) -> str:
    match node:
        case ast.Name(id=nm): return nm
        case ast.Attribute(value=v, attr=a): return f'{_compact_expr_label(v, max_len=max_len)}.{a}'
        case ast.Call(func=f): return f'{_compact_expr_label(f, max_len=max_len)}()'
        case ast.Subscript(value=v): return f'{_compact_expr_label(v, max_len=max_len)}[...]'
        case _: return ' '.join(ast.unparse(node).split())

def _compact_expr_label(expr: ast.expr, *, max_len: int=48) -> str: return label if len((label := _compact_expr_label_probe(expr, max_len))) <= max_len else f'{label[:max_len - 3]}...'

def _is_property_decorator(decorator: ast.expr) -> bool:
    return decorator.id in {'property', 'cached_property'} if isinstance(decorator, ast.Name) else isinstance(decorator, ast.Attribute) and decorator.attr in {'property', 'cached_property', 'setter', 'deleter'}

def _collect_bound_targets(target: ast.expr, bound: set[str]) -> None:
    if isinstance(target, ast.Name): bound.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts: _collect_bound_targets(elt, bound)
    elif isinstance(target, ast.Starred): _collect_bound_targets(target.value, bound)

def _is_enumerate_call(node: ast.expr) -> bool: return isinstance(node, ast.Call) and _bare_name_id(node.func) == 'enumerate'

def _is_items_call(node: ast.expr) -> bool: return isinstance(node, ast.Call) and not node.args and _name_or_attr_tail(node.func) == 'items' and (_bare_name_id(node.func) != 'items')

def _leading_positional_args(call: ast.Call) -> tuple[ast.expr, ...]:
    leading: list[ast.expr] = []
    for arg in call.args:
        if isinstance(arg, ast.Starred): break
        leading.append(arg)
    return tuple(leading)

def _nested_blocks_probe(_node: ast.AST) -> list[Sequence[ast.stmt]]:
    match _node:
        case ast.Match(): return [case.body for case in _node.cases]
        case ast.If() | ast.For() | ast.AsyncFor() | ast.While(): return [_node.body, _node.orelse]
        case ast.With() | ast.AsyncWith(): return [_node.body]
        case ast.Try() | ast.TryStar(): return [_node.body, *(h.body for h in _node.handlers), _node.orelse, _node.finalbody]
    return []

def _statement_blocks(body: Sequence[ast.stmt]) -> Iterator[Sequence[ast.stmt]]:
    yield body
    for stmt in body:
        for block in _nested_blocks_probe(stmt): yield from _statement_blocks(block)

def _method_call(node: ast.expr) -> tuple[ast.Call, ast.expr, str] | None:
    return (node, node.func.value, node.func.attr) if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else None

def _statement_call_probe(node: ast.AST) -> ast.Call | None:
    return node if isinstance(node, ast.Call) else node.value if isinstance(node, ast.Await) and isinstance(node.value, ast.Call) else None

_FN_SCOPE_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)
_LOOP_SCOPE_TYPES = (ast.For, ast.AsyncFor, ast.While, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)

class _FirstUseIndex:
    def __init__(self, tree: ast.Module, *, collect_runtime_bases: bool=False) -> None:
        self._tree = tree
        self._collect_runtime_bases = collect_runtime_bases
        self._wanted: dict[type[ast.expr], dict[int, set[str]]] = {}
        self._weights: dict[ast.AST, int] = {}
        self._labels: dict[ast.expr, str] = {}
        self._uses: dict[str, dict[tuple[int, int], tuple[int, str, bool, int, int]]] = {}
        self._stmt_depths: dict[tuple[int, int], tuple[int, int]] = {}
        self._bases: list[ast.expr] = []
    @classmethod
    def of(cls, tree: ast.Module, *, collect_runtime_bases: bool=False) -> Self: return cls(tree, collect_runtime_bases=collect_runtime_bases)
    @cached_property
    def collected(self) -> None:
        collect_bases = self._collect_runtime_bases
        def walk(node: ast.AST, fn_depth: int, loop_depth: int) -> None:
            if isinstance(node, _FN_SCOPE_TYPES):
                for ch in ast.iter_child_nodes(node): walk(ch, fn_depth + 1, loop_depth)
                return
            if isinstance(node, _LOOP_SCOPE_TYPES):
                for ch in ast.iter_child_nodes(node): walk(ch, fn_depth, loop_depth + 1)
                return
            if isinstance(node, (ast.Assign, ast.AnnAssign)): self._stmt_depths[node.lineno, node.col_offset] = (fn_depth, loop_depth)
            elif isinstance(node, ast.Expr):
                if (call := _statement_call_probe(node.value)) is not None and (method := _method_call(call)) is not None: self._note(method[1], 3, fn_depth, loop_depth, method[2], call)
            elif isinstance(node, ast.Call):
                if (method := _method_call(node)) is not None: self._note(method[1], 2, fn_depth, loop_depth, method[2], node)
                if collect_bases: self._bases.extend(BuiltinCall.decoded(node).created_class_bases)
            elif isinstance(node, ast.Attribute):
                self._note(node.value, 1, fn_depth, loop_depth); self._note(node, 0, fn_depth, loop_depth)
            elif isinstance(node, ast.Name):
                self._note(node, 0, fn_depth, loop_depth); return
            for ch in ast.iter_child_nodes(node): walk(ch, fn_depth, loop_depth)
        walk(self._tree, 0, 0)
    @property
    def bases(self) -> list[ast.expr]:
        _ = self.collected
        return self._bases
    @cached_property
    def _positions(self) -> dict[str, tuple[tuple[int, int], ...]]:
        _ = self.collected
        return {bound: tuple(sorted(uses)) for bound, uses in self._uses.items()}
    def label(self, node: ast.expr) -> str:
        if node not in self._labels: self._labels[node] = _bare_name_id(node) or ast.unparse(node)
        return self._labels[node]
    def _syntax_weight(self, node: ast.AST) -> int:
        pending = [(node, False)]
        while pending:
            current, expanded = pending.pop()
            if current in self._weights: continue
            if expanded: self._weights[current] = 1 + sum((self._weights[child] for child in ast.iter_child_nodes(current)))
            else:
                pending.append((current, True))
                pending.extend(((child, False) for child in ast.iter_child_nodes(current) if child not in self._weights))
        return self._weights[node]
    def include_target(self, target: ast.expr) -> None: self._wanted.setdefault(type(target), {}).setdefault(self._syntax_weight(target), set()).add(self.label(target))
    def _note(self, node: ast.expr, rank: int, fn_depth: int, loop_depth: int, member: str='', call: ast.Call | None=None) -> None:
        if (wanted := self._wanted.get(type(node))) is None: return
        if (labels := (next(iter(wanted.values())) if _bare_name_id(node) else wanted.get(self._syntax_weight(node)))) is None or (bound := self.label(node)) not in labels: return
        if rank > (uses := self._uses.setdefault(bound, {})).get((position := (node.lineno, node.col_offset)), (-1, '', False, 0, 0))[0]:
            uses[position] = (rank, member, call is not None and any((is_ast(arg, ast.Constant) for arg in (*call.args, *(keyword.value for keyword in call.keywords)))), fn_depth, loop_depth)
    def for_suffix(self, block: Sequence[ast.stmt], position: int, target: ast.expr) -> tuple[str, bool, bool]:
        bound = self.label(target)
        positions = self._positions.get(bound, ())
        if position + 1 < len(block) and positions:
            ctor = block[position]
            ctor_fn, ctor_loop = self._stmt_depths.get((ctor.lineno, ctor.col_offset), (0, 0))
            first, last = (block[position + 1], block[-1])
            if last.end_lineno is None or last.end_col_offset is None: raise ValueError('First-use indexing requires positioned parsed statements')
            if (offset := bisect_left(positions, (statement_start_line(first), first.col_offset))) < len(positions) and positions[offset] < (last.end_lineno, last.end_col_offset):
                rank, member, literal, use_fn, use_loop = self._uses[bound][positions[offset]]
                deferred = use_fn > ctor_fn or use_loop > ctor_loop
                return (member, literal, deferred) if rank == 3 else (member, literal, True) if rank == 2 else ('', False, deferred) if rank == 1 else ('', False, True)
        return ('', False, not _bare_name_id(target))

def _self_call(node: ast.expr, leading: str) -> str:
    if (method := _method_call(node)) is None: return ''
    call, receiver, member = method
    return member if _bare_name_id(receiver) in {'self', 'cls'} and (_bare_name_id(call.args[0]) if call.args else '') == leading else ''

def _answered_value_probe(node: ast.AST, leading: str) -> tuple[str, str]:
    match node:
        case ast.BoolOp():
            _result: tuple[str, str] = ('', '')
            if is_ast(node.op, ast.Or) and len(node.values) == 2: _result = (_self_call(node.values[0], leading), '`or` default')
            return _result
        case ast.IfExp(): return (_self_call(node.body, leading) or _self_call(node.orelse, leading), 'conditional default')
        case ast.Call():
            _result: tuple[str, str] = ('', '')
            sibling = _self_call(node, leading)
            convert = _bare_name_id(node.func)
            if sibling and (not sibling.startswith('_')): _result = (sibling, 'no fallback (an alias)')
            elif convert and (len(node.args) == 1 and (not node.keywords)):
                inner = _self_call(node.args[0], leading)
                _result = (inner, f'its result converted by `{convert}`') if inner else ('', '')
            return _result
        case _: return ('', '')

def _answering_statement_probe(node: ast.AST, leading: str) -> tuple[str, str]:
    match node:
        case ast.Return():
            _result: tuple[str, str] = ('', '')
            for value in optional_values(node): _result = _answered_value_probe(value, leading)
            return _result
        case ast.Try():
            _result: tuple[str, str] = ('', '')
            if len(node.body) == 1 and isinstance(node.body[0], ast.Return) and (returned := node.body[0].value) is not None and [len(h.body) == 1 and isinstance(h.body[0], ast.Return) for h in node.handlers] == [True]:
                _result = (_self_call(returned, leading), 'default on exception')
            return _result
        case _: return ('', '')

def _answered_from(body: Sequence[ast.stmt], leading: str) -> tuple[str, str]:
    return ('', '') if len((statements := (body[1:] if bool(body and isinstance(body[0], ast.Expr) and _constant_str_values(body[0].value)) else body))) != 1 else _answering_statement_probe(statements[0], leading)
