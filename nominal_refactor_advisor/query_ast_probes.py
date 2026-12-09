"""Leaf AST probes and constant/expression decoders for `nra query`."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.query_records import ForeignValueAdapter

_PASSTHROUGH_ITER_FUNCS: frozenset[str] = frozenset(
    {"enumerate", "reversed", "sorted", "iter", "tuple", "list", "set", "frozenset"}
)


_ARGPARSE_DECL_CALL_NAMES: frozenset[str] = frozenset(
    {"ArgumentParser", "add_argument", "add_parser", "add_mutually_exclusive_group"}
)


@dataclass(frozen=True)
class _ConstantValueAdapter(ForeignValueAdapter):
    """Single-boundary MRO adapter for Python `ast.Constant.value` builtins."""

    __registry__: ClassVar[dict[type, type[_ConstantValueAdapter]]]
    __registry_key__: ClassVar[str] = "adapts"

    @classmethod
    def decode(cls, value: object) -> _ConstantValueAdapter:
        return cls.decode_with_fallback(value, cls.__registry__, _FallbackConstantAdapter)

    def as_str_tuple(self) -> tuple[str, ...]:
        return ()

    def record_true_keyword(self, arg_name: str, target: set[str]) -> None:
        del arg_name, target

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        del probe


@dataclass(frozen=True)
class _FallbackConstantAdapter(_ConstantValueAdapter):
    adapts = object


@dataclass(frozen=True)
class _StrConstantAdapter(_ConstantValueAdapter):
    adapts = str
    value: str

    def as_str_tuple(self) -> tuple[str, ...]:
        return (self.value,)

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        probe.explicit_name = self.value


@dataclass(frozen=True)
class _BoolConstantAdapter(_ConstantValueAdapter):
    adapts = bool
    value: bool

    def record_true_keyword(self, arg_name: str, target: set[str]) -> None:
        if self.value:
            target.add(arg_name)


@dataclass(frozen=True)
class _NoneConstantAdapter(_ConstantValueAdapter):
    adapts = type(None)
    value: None

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        probe.is_unnamed = True


class _ConstantStrProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.values: list[str] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        self.values.extend(_ConstantValueAdapter.decode(node.value).as_str_tuple())


def _constant_str_values(node: ast.expr) -> tuple[str, ...]:
    probe = _ConstantStrProbe()
    probe.visit(node)
    return tuple(probe.values)


def _bare_name_id(node: ast.AST) -> str:
    return ExpressionReference.decoded(node).identifier or ""


def _name_or_attr_tail(node: ast.expr) -> str:
    return ExpressionReference.decoded(node).terminal_name or ""


class _DottedNameStepProbe(ShallowAstNodeProbe):
    def __init__(self, parts: list[str]) -> None:
        self._parts = parts
        self.next_expr: list[ast.expr] = []
        self.done = False

    def visit_Name(self, node: ast.Name) -> None:
        self._parts.append(node.id)
        self.done = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._parts.append(node.attr)
        self.next_expr.append(node.value)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.next_expr.append(node.value)


def _dotted_name(expr: ast.expr) -> str:
    """Extract a dotted identifier chain (`a.b.c`) in O(depth) without `ast.unparse`."""

    parts: list[str] = []
    cur = expr
    while True:
        step = _DottedNameStepProbe(parts)
        step.visit(cur)
        if step.done:
            parts.reverse()
            return ".".join(parts)
        if not step.next_expr:
            return ""
        cur = step.next_expr[0]


class _CompactExprLabelProbe(ShallowAstNodeProbe):
    def __init__(self, max_len: int) -> None:
        self._max_len = max_len
        self.label = ""

    def visit_Name(self, node: ast.Name) -> None:
        self.label = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        prefix = _compact_expr_label(node.value, max_len=self._max_len)
        self.label = f"{prefix}.{node.attr}"

    def visit_Call(self, node: ast.Call) -> None:
        prefix = _compact_expr_label(node.func, max_len=self._max_len)
        self.label = f"{prefix}()"

    def visit_Subscript(self, node: ast.Subscript) -> None:
        prefix = _compact_expr_label(node.value, max_len=self._max_len)
        self.label = f"{prefix}[...]"

    def generic_visit(self, node: ast.AST) -> None:
        self.label = " ".join(ast.unparse(node).split())


def _compact_expr_label(expr: ast.expr, *, max_len: int = 48) -> str:
    """Compact single-line receiver label for arbitrary expressions (calls, subscripts, ops)."""

    probe = _CompactExprLabelProbe(max_len)
    probe.visit(expr)
    label = probe.label
    if len(label) <= max_len:
        return label
    return f"{label[: max_len - 3]}..."


class _CallFuncUnwrapProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.funcs: list[ast.expr] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.funcs.append(node.func)


class _PropertyDecoratorProbe(ShallowAstNodeProbe):
    _NAME_TARGETS: ClassVar[frozenset[str]] = frozenset({"property", "cached_property"})
    _ATTR_TARGETS: ClassVar[frozenset[str]] = frozenset(
        {"property", "cached_property", "setter", "deleter"}
    )

    def __init__(self) -> None:
        self.is_property = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_property = node.id in self._NAME_TARGETS

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_property = node.attr in self._ATTR_TARGETS


def _is_property_decorator(decorator: ast.expr) -> bool:
    probe = _PropertyDecoratorProbe()
    probe.visit(decorator)
    return probe.is_property


class _DeclaredNameKwProbe(ShallowAstNodeProbe):
    """Extract `declared_name=None` vs `declared_name='...'` without AST `match`."""

    def __init__(self) -> None:
        self.explicit_name = ""
        self.is_unnamed = False

    def visit_Constant(self, node: ast.Constant) -> None:
        _ConstantValueAdapter.decode(node.value).record_declared_name(self)


class _TupleDescentProbe(ShallowAstNodeProbe):
    """Shared shallow-probe mixin descending into each element of an `ast.Tuple`."""

    def visit_Tuple(self, node: ast.Tuple) -> None:
        ast.NodeVisitor.generic_visit(self, node)


class _BoundTargetCollector(_TupleDescentProbe):
    def __init__(self, bound: set[str]) -> None:
        self._bound = bound

    def visit_Name(self, node: ast.Name) -> None:
        self._bound.add(node.id)

    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Starred(self, node: ast.Starred) -> None:
        self.visit(node.value)


def _collect_bound_targets(target: ast.expr, bound: set[str]) -> None:
    _BoundTargetCollector(bound).visit(target)


class _CtxModeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_load = False
        self.is_write = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True

    def visit_Store(self, node: ast.Store) -> None:
        del node
        self.is_write = True

    def visit_Del(self, node: ast.Del) -> None:
        del node
        self.is_write = True


class _SequenceEltsProbe(ShallowAstNodeProbe):
    """Read `.elts` of `Tuple`/`List`/`Set` literals without AST `match`."""

    def __init__(self) -> None:
        self.elts: tuple[ast.expr, ...] = ()
        self.is_sequence = False

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True

    def visit_List(self, node: ast.List) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True

    def visit_Set(self, node: ast.Set) -> None:
        self.elts = tuple(node.elts)
        self.is_sequence = True


class _BitOrOpProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_bitor = False

    def visit_BitOr(self, node: ast.BitOr) -> None:
        del node
        self.is_bitor = True


class _AttrAccessProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.matches: list[tuple[ast.expr, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.matches.append((node.value, node.attr))


class _EnumerateCallProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_enumerate = False

    def visit_Call(self, node: ast.Call) -> None:
        self.is_enumerate = _bare_name_id(node.func) == "enumerate"


class _LambdaNodeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.lambdas: list[ast.Lambda] = []

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.lambdas.append(node)


class _DottedOwnerProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_dotted_owner = False

    def visit_Name(self, node: ast.Name) -> None:
        del node
        self.is_dotted_owner = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        del node
        self.is_dotted_owner = True


def _is_enumerate_call(node: ast.expr) -> bool:
    probe = _EnumerateCallProbe()
    probe.visit(node)
    return probe.is_enumerate


class _ItemsCallProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_items = False

    def visit_Call(self, node: ast.Call) -> None:
        self.is_items = not node.args and _name_or_attr_tail(node.func) == "items" and (
            _bare_name_id(node.func) != "items"
        )


def _is_items_call(node: ast.expr) -> bool:
    """`mapping.items()`: iteration yields `(key, value)` pairs."""
    probe = _ItemsCallProbe()
    probe.visit(node)
    return probe.is_items


class _StarredProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_starred = False

    def visit_Starred(self, node: ast.Starred) -> None:
        self.is_starred = True


def _leading_positional_args(call: ast.Call) -> tuple[ast.expr, ...]:
    """Positional arguments before the first `*args`: their positions are known."""
    leading: list[ast.expr] = []
    for arg in call.args:
        probe = _StarredProbe()
        probe.visit(arg)
        if probe.is_starred:
            break
        leading.append(arg)
    return tuple(leading)


class _DocstringConstantIdProbe(ShallowAstNodeProbe):
    """Record the `id()` of a leading docstring `Expr(Constant)` node."""

    def __init__(self, target_ids: set[int]) -> None:
        self._target_ids = target_ids

    def visit_Expr(self, node: ast.Expr) -> None:
        if _constant_str_values(node.value):
            self._target_ids.add(id(node.value))
