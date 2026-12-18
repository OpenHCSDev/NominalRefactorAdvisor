"""Leaf AST probes and constant/expression decoders for `nra query`."""

from __future__ import annotations

import ast
import re
from bisect import bisect_left
from dataclasses import dataclass
from collections.abc import Iterator, Sequence
from functools import cached_property
from typing import ClassVar, Self

from nominal_refactor_advisor.ast_field_decoders import optional_values, statement_start_line
from nominal_refactor_advisor.ast_projection import (
    AstNodeVisitor,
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


_COMMIT_PIN = re.compile(r"^[0-9a-f]{40}$")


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

    def is_revision_literal(self) -> bool:
        """Whether this literal can be a revision someone bumps by hand (pattern 132)."""
        return False


@dataclass(frozen=True)
class _FallbackConstantAdapter(_ConstantValueAdapter):
    adapts = object


@dataclass(frozen=True)
class _IntConstantAdapter(_ConstantValueAdapter):
    adapts = int
    value: int

    def is_revision_literal(self) -> bool:
        return True


@dataclass(frozen=True)
class _StrConstantAdapter(_ConstantValueAdapter):
    adapts = str
    value: str

    def as_str_tuple(self) -> tuple[str, ...]:
        return (self.value,)

    def record_declared_name(self, probe: _DeclaredNameKwProbe) -> None:
        probe.explicit_name = self.value

    def is_revision_literal(self) -> bool:
        """A full commit hash pins an external revision; it is not a revision of this code."""
        return not _COMMIT_PIN.match(self.value)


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


def _constant_str_values(node: ast.AST) -> tuple[str, ...]:
    probe = _ConstantStrProbe()
    probe.visit(node)
    return tuple(probe.values)


def _bare_name_id(node: ast.AST) -> str:
    return ExpressionReference.decoded(node).identifier or ""


def _name_or_attr_tail(node: ast.expr) -> str:
    return ExpressionReference.decoded(node).terminal_name or ""


def argparse_dest(call: ast.Call) -> str:
    """The `argparse.Namespace` attribute an `add_argument(...)` call declares, as argparse
    derives it: `dest=`, else the first long option (`--a-b` is `a_b`), else the first short
    option, else the positional name; "" when no option is a literal string."""

    for keyword in call.keywords:
        if keyword.arg == "dest":
            return next(iter(_constant_str_values(keyword.value)), "")
    options = [text for argument in call.args for text in _constant_str_values(argument)]
    chosen = next(
        (text for text in options if text.startswith("--")),
        next(iter(options), ""),
    )
    return chosen.lstrip("-").replace("-", "_")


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


class _NestedBlocksProbe(ShallowAstNodeProbe):
    """The statement lists one compound statement runs in its own scope's frame; a nested
    function or class runs in another scope and contributes none."""

    def __init__(self) -> None:
        self.blocks: list[Sequence[ast.stmt]] = []

    def _body_and_else(self, node: ast.If | ast.For | ast.AsyncFor | ast.While) -> None:
        self.blocks += [node.body, node.orelse]

    visit_If = _body_and_else
    visit_For = _body_and_else
    visit_AsyncFor = _body_and_else
    visit_While = _body_and_else

    def _body(self, node: ast.With | ast.AsyncWith) -> None:
        self.blocks.append(node.body)

    visit_With = _body
    visit_AsyncWith = _body

    def _try(self, node: ast.Try | ast.TryStar) -> None:
        self.blocks += [node.body, *(handler.body for handler in node.handlers)]
        self.blocks += [node.orelse, node.finalbody]

    visit_Try = _try
    visit_TryStar = _try

    def visit_Match(self, node: ast.Match) -> None:
        self.blocks += [case.body for case in node.cases]


def _statement_blocks(body: Sequence[ast.stmt]) -> Iterator[Sequence[ast.stmt]]:
    """`body` and every statement list nested in its compound statements, not entering nested
    functions or classes, whose statements run in another scope."""

    yield body
    for stmt in body:
        probe = _NestedBlocksProbe()
        probe.visit(stmt)
        for block in probe.blocks:
            yield from _statement_blocks(block)


class _LiteralProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_literal = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_literal = True


def _passes_literal(call: ast.Call) -> bool:
    """Whether any argument the call passes is a literal constant (`step=0`, `None`, `True`)."""
    for arg in (*call.args, *(keyword.value for keyword in call.keywords)):
        probe = _LiteralProbe()
        probe.visit(arg)
        if probe.is_literal:
            return True
    return False


def _method_call(node: ast.expr) -> tuple[ast.Call, ast.expr, str] | None:
    """(the call, its receiver, the method) when `node` calls a method on a receiver."""
    call = _CallNodeProbe.of(node)
    if call is None:
        return None
    probe = _AttrAccessProbe()
    probe.visit(call.func)
    return (call, *probe.matches[0]) if probe.matches else None


class _ConstructionAssignProbe(ShallowAstNodeProbe):
    """`target = callee(...)` with one target: the bound expression and the call."""

    def __init__(self) -> None:
        self.bound: tuple[ast.expr, ast.Call] | None = None

    def visit_Assign(self, node: ast.Assign) -> None:
        call = _CallNodeProbe.of(node.value)
        if len(node.targets) == 1 and call is not None:
            self.bound = (node.targets[0], call)

    @classmethod
    def of(cls, stmt: ast.stmt) -> tuple[ast.expr, ast.Call] | None:
        probe = cls()
        probe.visit(stmt)
        return probe.bound


class _CallNodeProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.call: ast.Call | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self.call = node

    @classmethod
    def of(cls, node: ast.AST) -> ast.Call | None:
        probe = cls()
        probe.visit(node)
        return probe.call


class _StatementCallProbe(ShallowAstNodeProbe):
    """Extract a bare statement's call (`obj.setup(...)` or `await obj.setup(...)`)."""

    def __init__(self) -> None:
        self.call: ast.Call | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self.call = node

    def visit_Await(self, node: ast.Await) -> None:
        self.call = _CallNodeProbe.of(node.value)

    @classmethod
    def of(cls, node: ast.AST) -> ast.Call | None:
        probe = cls()
        probe.visit(node)
        return probe.call


class _ModuleSyntaxProbe(AstNodeVisitor):
    """Cooperative syntax visitors share one complete, demand-driven module walk."""

    def __init__(self, tree: ast.Module) -> None:
        super().__init__()
        self._tree = tree

    @classmethod
    def of(cls, tree: ast.Module) -> Self:
        return cls(tree)

    @cached_property
    def collected(self) -> None:
        self.visit(self._tree)

    def visit_Call(self, node: ast.Call) -> None:
        self.generic_visit(node)


class _FirstUseIndex(_ModuleSyntaxProbe):
    """First-use facts for every construction's bound target, across the whole module.

    Only expressions whose syntax shape and weight match a registered construction's
    assignment targets, collected once per module.

    Uses retain ranking: bare statement method call (3), value-consuming method call (2),
    attribute receiver (1), bare occurrence (0), together with the enclosing function and
    loop nesting depth so calls deferred into nested callbacks or loops are distinguished
    from straight-line post-construction calls.
    """

    def __init__(self, tree: ast.Module) -> None:
        super().__init__(tree)
        self._wanted: dict[type[ast.expr], dict[int, set[str]]] = {}
        self._weights: dict[ast.AST, int] = {}
        self._labels: dict[ast.expr, str] = {}
        self._uses: dict[str, dict[tuple[int, int], tuple[int, str, bool, int, int]]] = {}
        self._stmt_depths: dict[tuple[int, int], tuple[int, int]] = {}
        self._fn_depth = 0
        self._loop_depth = 0

    @cached_property
    def _positions(self) -> dict[str, tuple[tuple[int, int], ...]]:
        _ = self.collected
        return {bound: tuple(sorted(uses)) for bound, uses in self._uses.items()}

    def label(self, node: ast.expr) -> str:
        if node not in self._labels:
            self._labels[node] = _bare_name_id(node) or ast.unparse(node)
        return self._labels[node]

    def _syntax_weight(self, node: ast.AST) -> int:
        pending = [(node, False)]
        while pending:
            current, expanded = pending.pop()
            if current in self._weights:
                continue
            if expanded:
                self._weights[current] = 1 + sum(
                    self._weights[child] for child in ast.iter_child_nodes(current)
                )
            else:
                pending.append((current, True))
                pending.extend(
                    (child, False)
                    for child in ast.iter_child_nodes(current)
                    if child not in self._weights
                )
        return self._weights[node]

    def include_target(self, target: ast.expr) -> None:
        """Register an inferred construction before the shared syntax walk starts."""
        self._wanted.setdefault(type(target), {}).setdefault(
            self._syntax_weight(target), set()
        ).add(self.label(target))

    def _note(
        self, node: ast.expr, rank: int, member: str = "", call: ast.Call | None = None
    ) -> None:
        # Equal unparsed expressions from parsed source have the same shape.
        # Weight each original subtree once: formatting every growing attribute
        # prefix would otherwise make an unrelated long chain quadratic again.
        wanted = self._wanted.get(type(node))
        if wanted is None:
            return
        labels: set[str] | None
        if _bare_name_id(node):
            # Parsed names differ in spelling/context, never in subtree size.
            labels = next(iter(wanted.values()))
        else:
            labels = wanted.get(self._syntax_weight(node))
        if labels is None:
            return
        bound = self.label(node)
        if bound not in labels:
            return
        uses = self._uses.setdefault(bound, {})
        position = (node.lineno, node.col_offset)
        if rank > uses.get(position, (-1, "", False, 0, 0))[0]:
            uses[position] = (
                rank,
                member,
                call is not None and _passes_literal(call),
                self._fn_depth,
                self._loop_depth,
            )

    def _visit_fn_scope(self, node: ast.AST) -> None:
        self._fn_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._fn_depth -= 1

    def _visit_loop_scope(self, node: ast.AST) -> None:
        self._loop_depth += 1
        try:
            self.generic_visit(node)
        finally:
            self._loop_depth -= 1

    visit_FunctionDef = _visit_fn_scope
    visit_AsyncFunctionDef = _visit_fn_scope
    visit_Lambda = _visit_fn_scope
    visit_ClassDef = _visit_fn_scope

    visit_For = _visit_loop_scope
    visit_AsyncFor = _visit_loop_scope
    visit_While = _visit_loop_scope
    visit_ListComp = _visit_loop_scope
    visit_SetComp = _visit_loop_scope
    visit_DictComp = _visit_loop_scope
    visit_GeneratorExp = _visit_loop_scope

    def visit_Assign(self, node: ast.Assign) -> None:
        self._stmt_depths[(node.lineno, node.col_offset)] = (self._fn_depth, self._loop_depth)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._stmt_depths[(node.lineno, node.col_offset)] = (self._fn_depth, self._loop_depth)
        self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        call = _StatementCallProbe.of(node.value)
        if call is not None:
            method = _method_call(call)
            if method is not None:
                self._note(method[1], 3, method[2], call)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        method = _method_call(node)
        if method is not None:
            self._note(method[1], 2, method[2], node)
        super().visit_Call(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._note(node.value, 1)
        self._note(node, 0)
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        self._note(node, 0)

    def for_suffix(
        self, block: Sequence[ast.stmt], position: int, target: ast.expr
    ) -> tuple[str, bool, bool]:
        """First use strictly in the subsequent sibling statements, not the assignment."""
        bound = self.label(target)
        positions = self._positions.get(bound, ())
        if position + 1 < len(block) and positions:
            ctor = block[position]
            ctor_fn, ctor_loop = self._stmt_depths.get((ctor.lineno, ctor.col_offset), (0, 0))
            first, last = block[position + 1], block[-1]
            if last.end_lineno is None or last.end_col_offset is None:
                raise ValueError("First-use indexing requires positioned parsed statements")
            start = (statement_start_line(first), first.col_offset)
            end = (last.end_lineno, last.end_col_offset)
            offset = bisect_left(positions, start)
            if offset < len(positions) and positions[offset] < end:
                rank, member, literal, use_fn, use_loop = self._uses[bound][positions[offset]]
                deferred = use_fn > ctor_fn or use_loop > ctor_loop
                if rank == 3:
                    return member, literal, deferred
                if rank == 2:
                    return member, literal, True
                if rank == 1:
                    return "", False, deferred
                return "", False, True
        return "", False, not _bare_name_id(target)

def _self_call(node: ast.expr, leading: str) -> str:
    """The method `node` calls on `self`/`cls` with `leading` as its first argument, or ""."""

    method = _method_call(node)
    if method is None:
        return ""
    call, receiver, member = method
    first = _bare_name_id(call.args[0]) if call.args else ""
    return member if _bare_name_id(receiver) in {"self", "cls"} and first == leading else ""


class _OrProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.is_or = False

    def visit_Or(self, node: ast.Or) -> None:
        self.is_or = True


class _AnsweredValueProbe(ShallowAstNodeProbe):
    """How a returned expression answers from a sibling call on `leading`."""

    def __init__(self, leading: str) -> None:
        self.leading = leading
        self.answer: tuple[str, str] = ("", "")

    def visit_BoolOp(self, node: ast.BoolOp) -> None:
        op = _OrProbe()
        op.visit(node.op)
        if op.is_or and len(node.values) == 2:
            self.answer = (_self_call(node.values[0], self.leading), "`or` default")

    def visit_IfExp(self, node: ast.IfExp) -> None:
        sibling = _self_call(node.body, self.leading) or _self_call(node.orelse, self.leading)
        self.answer = (sibling, "conditional default")

    def visit_Call(self, node: ast.Call) -> None:
        sibling = _self_call(node, self.leading)
        convert = _bare_name_id(node.func)
        if sibling and not sibling.startswith("_"):
            self.answer = (sibling, "no fallback (an alias)")
        elif convert and _passes_one_value(node):
            inner = _self_call(node.args[0], self.leading)
            self.answer = (inner, f"its result converted by `{convert}`") if inner else ("", "")


def _passes_one_value(call: ast.Call) -> bool:
    """A call taking exactly one positional argument and nothing else, as a converter does."""
    return len(call.args) == 1 and not call.keywords


class _AnsweringStatementProbe(ShallowAstNodeProbe):
    """How a function's only statement answers from a sibling call on `leading`."""

    def __init__(self, leading: str) -> None:
        self.leading = leading
        self.answer: tuple[str, str] = ("", "")

    def visit_Return(self, node: ast.Return) -> None:
        for value in optional_values(node):
            probe = _AnsweredValueProbe(self.leading)
            probe.visit(value)
            self.answer = probe.answer

    def visit_Try(self, node: ast.Try) -> None:
        returned = _ReturnedValueProbe.of(node.body)
        handled = [_ReturnedValueProbe.returns(handler.body) for handler in node.handlers]
        if returned is not None and handled == [True]:
            self.answer = (_self_call(returned, self.leading), "default on exception")


class _ReturnedValueProbe(ShallowAstNodeProbe):
    def __init__(self) -> None:
        self.returns_value = False
        self.value: ast.expr | None = None

    def visit_Return(self, node: ast.Return) -> None:
        self.returns_value = True
        self.value = next(iter(optional_values(node)), None)

    @classmethod
    def of(cls, body: Sequence[ast.stmt]) -> ast.expr | None:
        """The value of a body that is one `return value` statement."""
        if len(body) != 1:
            return None
        probe = cls()
        probe.visit(body[0])
        return probe.value

    @classmethod
    def returns(cls, body: Sequence[ast.stmt]) -> bool:
        """Whether a body is one `return` statement."""
        if len(body) != 1:
            return False
        probe = cls()
        probe.visit(body[0])
        return probe.returns_value


def _answered_from(body: Sequence[ast.stmt], leading: str) -> tuple[str, str]:
    """(the sibling method a function body answers from, how it falls back) when the whole body,
    docstring aside, returns that method's result on the function's own leading argument. A bare
    forward to a private helper is implementation sharing, not a second name for one fact."""

    docstring: set[int] = set()
    if body:
        _DocstringConstantIdProbe(docstring).visit(body[0])
    leading_docstring = bool(docstring)
    statements = body[1:] if leading_docstring else body
    if len(statements) != 1:
        return "", ""
    probe = _AnsweringStatementProbe(leading)
    probe.visit(statements[0])
    return probe.answer
