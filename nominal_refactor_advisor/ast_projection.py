"""Pure nominal projections over Python AST expressions."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, Generic, Self, TypeVar, cast

from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.value_expression import (
    CompactValueExpression,
    UnassignedValueExpression,
)


class FunctionDefVisitorMixin(ast.NodeVisitor):
    """Route `visit_AsyncFunctionDef` to `visit_FunctionDef` once on the base."""

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)


class ForLoopVisitor(ast.NodeVisitor, ABC):
    """Visit loop nodes in the order supplied by their scope owner."""

    @abstractmethod
    def _loop_nodes(self, node: ast.For | ast.AsyncFor, /) -> Iterable[ast.AST]: ...

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        for child in self._loop_nodes(node):
            self.visit(child)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self.visit_For(node)


class ComprehensionVisitor(ABC):
    """Dispatch all standard comprehension forms to their scope owner."""

    @abstractmethod
    def _visit_comprehension(
        self, generators: Sequence[ast.comprehension], payloads: Sequence[ast.expr], /
    ) -> None: ...

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, (node.elt,))

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, (node.key, node.value))


EXIT_STATEMENT_NODES: Final = (ast.Return, ast.Raise)
YIELD_EXPRESSION_NODES: Final = (ast.Yield, ast.YieldFrom)
SCOPE_DECLARATION_NODES: Final = (ast.Global, ast.Nonlocal)
CONDITIONAL_BRANCH_NODES: Final = (ast.If, ast.IfExp)
ATOM_EXPRESSION_NODES: Final = (
    ast.Name,
    ast.Attribute,
    ast.Subscript,
    ast.Call,
    ast.Constant,
)
RECEIVER_EXPRESSION_NODES: Final = (ast.Name, ast.Attribute, ast.Call, ast.Subscript)
EFFECTFUL_EXPRESSION_NODES: Final = (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)
LOOP_STATEMENT_NODES: Final = (ast.For, ast.AsyncFor, ast.While)
LOOP_CONTROL_NODES: Final = (ast.Break, ast.Continue)
LOOP_CONTROL_BOUNDARY_NODES: Final = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
)


_LocatedAstType = (
    ast.stmt
    | ast.expr
    | ast.excepthandler
    | ast.arg
    | ast.keyword
    | ast.alias
    | ast.type_param
)



class LocatedAstNode(ForeignAdapter):
    """Any AST node carrying source line bounds."""

    __registry_key__ = "adapts"

    @property
    def line_span(self) -> tuple[int, int]:
        node = cast(_LocatedAstType, self.node)
        return (node.lineno, node.end_lineno or node.lineno)


class LocatedStmtNode(LocatedAstNode):
    adapts = ast.stmt


class LocatedExprNode(LocatedAstNode):
    adapts = ast.expr


class LocatedExceptHandlerNode(LocatedAstNode):
    adapts = ast.excepthandler


class LocatedArgNode(LocatedAstNode):
    adapts = ast.arg


class LocatedKeywordNode(LocatedAstNode):
    adapts = ast.keyword


class LocatedAliasNode(LocatedAstNode):
    adapts = ast.alias


class LocatedTypeParamNode(LocatedAstNode):
    adapts = ast.type_param


def ast_line_span(node: ast.AST) -> tuple[int, int] | None:
    """Return `(start_line, end_line)` for any located AST node, or `None`."""

    adapted = LocatedAstNode.decoded(node)
    return None if adapted is None else adapted.line_span


def ast_node_covers_line(node: ast.AST, line: int) -> bool:
    """Return whether a located AST node's line span covers `line`."""

    span = ast_line_span(node)
    return span is not None and span[0] <= line <= span[1]


class AstNodeVisitor(ast.NodeVisitor):
    """Resolve each node handler once per visitor class, not once per visited node."""

    _node_handlers: ClassVar[dict[type[ast.AST], Callable[..., object]]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._node_handlers = {}

    def visit(self, node: ast.AST) -> object:
        node_type = type(node)
        handler = self._node_handlers.get(node_type)
        if handler is None:
            handler = getattr(type(self), "visit_" + node_type.__name__, type(self).generic_visit)
            self._node_handlers[node_type] = handler
        return handler(self, node)


class ShallowAstNodeProbe(AstNodeVisitor):
    """Single-node AST visitor that never descends into child nodes."""

    def generic_visit(self, node: ast.AST) -> None:
        del node


class CallNodeCollector(ast.NodeVisitor):
    """Collects every `ast.Call` node under the visited nodes, in source order."""

    def __init__(self) -> None:
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)


class LoadContextProbe(ShallowAstNodeProbe):
    """Whether an `ast.expr_context` node is `ast.Load`."""

    def __init__(self) -> None:
        self.is_load = False

    def visit_Load(self, node: ast.Load) -> None:
        del node
        self.is_load = True

    @classmethod
    def is_load_context(cls, ctx: ast.expr_context) -> bool:
        probe = cls()
        probe.visit(ctx)
        return probe.is_load


class StatementBodyProbe(ShallowAstNodeProbe):
    """Primary `body` statement suite of one AST node, or empty when none exists."""

    def __init__(self) -> None:
        self.statements: tuple[ast.stmt, ...] = ()

    def _record_body(
        self,
        node: (
            ast.Module
            | ast.FunctionDef
            | ast.AsyncFunctionDef
            | ast.ClassDef
            | ast.For
            | ast.AsyncFor
            | ast.While
            | ast.If
            | ast.With
            | ast.AsyncWith
            | ast.Try
            | ast.TryStar
            | ast.ExceptHandler
            | ast.match_case
        ),
    ) -> None:
        self.statements = tuple(node.body)

    visit_Module = _record_body
    visit_FunctionDef = _record_body
    visit_AsyncFunctionDef = _record_body
    visit_ClassDef = _record_body
    visit_For = _record_body
    visit_AsyncFor = _record_body
    visit_While = _record_body
    visit_If = _record_body
    visit_With = _record_body
    visit_AsyncWith = _record_body
    visit_Try = _record_body
    visit_TryStar = _record_body
    visit_ExceptHandler = _record_body
    visit_match_case = _record_body

    @classmethod
    def body_of(cls, node: ast.AST) -> tuple[ast.stmt, ...]:
        probe = cls()
        probe.visit(node)
        return probe.statements


def ast_body_statements(node: ast.AST) -> tuple[ast.stmt, ...]:
    """Return the primary `body` suite of `node`, or empty when `node` carries none."""

    return StatementBodyProbe.body_of(node)


class ExpressionReference(ForeignAdapter):
    """An expression read as a source-level name reference."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> Self:
        """The reference for ``node``; total, because ``OpaqueReference`` adapts ``object``.

        This only narrows ``ForeignAdapter.decoded``'s optional result.
        """

        return cast(Self, super().decoded(node))

    @property
    def identifier(self) -> str | None:
        """A bare-name identifier; attribute access does not answer."""

        return None

    @property
    def name_nodes(self) -> tuple[ast.Name, ...]:
        """The bare-name source node, when this reference is one."""

        return ()

    @property
    def calls(self) -> tuple[ast.Call, ...]:
        """The direct call source node, when this reference is one."""

        return ()

    @property
    def argumentless_calls(self) -> tuple[ast.Call, ...]:
        """The direct call only when no positional or keyword arguments are supplied."""

        return ()

    @property
    def attribute_owners(self) -> tuple[ast.expr, ...]:
        """The owner expression of a direct attribute access."""

        return ()

    @property
    def method_receivers(self) -> tuple[ast.expr, ...]:
        """The receiver of a direct attribute call, without unwrapping factories."""

        return ()

    def binds_in_local_scope(self, external_names: frozenset[str]) -> bool:
        """Whether this target writes a name owned by the supplied local scope."""
        return False

    @property
    def selected_values(self) -> tuple[ast.expr, ...]:
        """Values a selecting expression can return without changing their type."""
        return ()

    @property
    def qualified_name(self) -> str | None:
        """The complete spelling of a name or attribute expression."""

        return None

    @property
    def terminal_name(self) -> str | None:
        """The terminal name, unwrapping subscription expressions."""

        return None

    @property
    def referenced(self) -> ast.expr:
        """The expression with any subscription removed: `Box[int]` reads `Box`."""

        return cast(ast.expr, self.node)

    @property
    def attribute_chain(self) -> tuple[str, ...] | None:
        """Every component of a name or attribute expression."""

        return None

    @property
    def attribute_projection(self) -> tuple[str, str] | None:
        """An attribute's owner source and terminal field name."""

        return None

    @property
    def callee(self) -> ExpressionReference:
        """The reference a call invokes, through any nesting; a non-call is its own callee."""

        return self

    @property
    def called_name(self) -> str:
        """The name the callee ends in: `@a.b.dataclass(slots=True)` reads `dataclass`."""

        return self.callee.terminal_name or ""

    @property
    def keywords(self) -> CallKeywords:
        """The keywords a call passes; a non-call passes none."""

        return CallKeywords.of(())

    @property
    def arguments(self) -> tuple[ast.expr, ...]:
        """The positional arguments a call passes; a non-call passes none."""

        return ()

    @property
    def mapping_items(self) -> tuple[ast.expr, ...] | None:
        """The component expressions of a dictionary display, if this is one."""
        return None


class MappingReference(ExpressionReference):
    adapts = ast.Dict
    node: ast.Dict

    @property
    def mapping_items(self) -> tuple[ast.expr, ...]:
        return tuple(item for item in (*self.node.keys, *self.node.values) if item is not None)


class BooleanSelectionReference(ExpressionReference):
    adapts = ast.BoolOp
    node: ast.BoolOp

    @property
    def selected_values(self) -> tuple[ast.expr, ...]:
        return tuple(self.node.values)


class AssignedValueReference(ExpressionReference):
    adapts = ast.NamedExpr
    node: ast.NamedExpr

    @property
    def selected_values(self) -> tuple[ast.expr, ...]:
        return (self.node.value,)


class SpelledReference(ExpressionReference):
    """A reference whose whole spelling is its source text."""

    @property
    def qualified_name(self) -> str | None:
        return ast.unparse(self.node)


class NameReference(SpelledReference):
    """A bare name."""

    adapts = ast.Name
    node: ast.Name

    @property
    def identifier(self) -> str | None:
        return self.node.id

    @property
    def name_nodes(self) -> tuple[ast.Name, ...]:
        return (self.node,)

    def binds_in_local_scope(self, external_names: frozenset[str]) -> bool:
        return self.node.id not in external_names

    @property
    def terminal_name(self) -> str | None:
        return self.node.id

    @property
    def attribute_chain(self) -> tuple[str, ...] | None:
        return (self.node.id,)


class AttributeReference(SpelledReference):
    """An attribute access on an owner expression."""

    adapts = ast.Attribute
    node: ast.Attribute

    @property
    def attribute_owners(self) -> tuple[ast.expr, ...]:
        return (self.node.value,)

    @property
    def terminal_name(self) -> str | None:
        return self.node.attr

    @property
    def attribute_chain(self) -> tuple[str, ...] | None:
        parent = ExpressionReference.decoded(self.node.value).attribute_chain
        return None if parent is None else (*parent, self.node.attr)

    @property
    def attribute_projection(self) -> tuple[str, str] | None:
        return ast.unparse(self.node.value), self.node.attr


class SubscriptReference(ExpressionReference):
    """A subscription, read as the reference it subscripts."""

    adapts = ast.Subscript

    @property
    def subscripted(self) -> ExpressionReference:
        return ExpressionReference.decoded(self.node.value)

    @property
    def referenced(self) -> ast.expr:
        return self.subscripted.referenced

    @property
    def terminal_name(self) -> str | None:
        return self.subscripted.terminal_name

    @property
    def attribute_chain(self) -> tuple[str, ...] | None:
        return self.subscripted.attribute_chain


class CallReference(ExpressionReference):
    """A call, read through its callee: it answers no name question itself."""

    adapts = ast.Call
    node: ast.Call

    @property
    def calls(self) -> tuple[ast.Call, ...]:
        return (self.node,)

    @property
    def argumentless_calls(self) -> tuple[ast.Call, ...]:
        return () if self.node.args or self.node.keywords else self.calls

    @property
    def method_receivers(self) -> tuple[ast.expr, ...]:
        return ExpressionReference.decoded(self.node.func).attribute_owners

    @property
    def callee(self) -> ExpressionReference:
        return ExpressionReference.decoded(self.node.func).callee

    @property
    def keywords(self) -> CallKeywords:
        return CallKeywords.of(self.node.keywords)

    @property
    def arguments(self) -> tuple[ast.expr, ...]:
        return tuple(self.node.args)


class OpaqueReference(ExpressionReference):
    """Anything else, including no expression: it answers no question."""

    adapts = object


def explicit_metaclass(node: ast.ClassDef) -> ast.expr | None:
    """Return the original direct operand, or its unambiguous syntax absence.

    Expanded keywords can supply or conflict with a metaclass, including
    alongside a direct keyword. Other direct keywords remain separate
    construction obligations; this projection does not prove full binding.
    """
    if CallKeywords.of(node.keywords).splats:
        raise ValueError(
            "Expanded class keywords leave metaclass selection unproved"
        )
    operands = tuple(
        keyword.value for keyword in node.keywords if keyword.arg == "metaclass"
    )
    if len(operands) > 1:
        raise ValueError("Class header has multiple explicit metaclass operands")
    return next(iter(operands), None)

def require_explicit_metaclass(node: ast.ClassDef) -> ast.expr:
    """Require one actual operand while preserving its source-node identity."""
    operand = explicit_metaclass(node)
    if operand is None:
        raise ValueError("Class requires one actual metaclass operand")
    return operand


@dataclass(frozen=True)
class AstNameFamily:
    """Closed set of AST terminal names with declaration-owned matching."""

    names: frozenset[str]

    @classmethod
    def from_names(cls, names: set[str] | frozenset[str]) -> AstNameFamily:
        return cls(frozenset(names))

    def matching_name(self, node: ast.AST) -> str | None:
        """Return the matched terminal name after unwrapping calls/subscripts."""

        terminal_name = ExpressionReference.decoded(node).callee.terminal_name
        return terminal_name if terminal_name in self.names else None

    def matches(self, node: ast.AST) -> bool:
        return self.matching_name(node) is not None


class CallKeyword(ABC):
    """One keyword of a call or class header: `name=value` or a `**mapping` splat."""

    node: ast.keyword

    @staticmethod
    def decoded(keyword: ast.keyword) -> CallKeyword:
        """The ast boundary: `arg` absent means a `**` mapping splat."""

        if keyword.arg is None:
            return KeywordSplat(keyword)
        return NamedKeyword(keyword, keyword.arg)

    @property
    def value(self) -> ast.expr:
        return self.node.value

    @property
    @abstractmethod
    def spelled_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def names(self) -> tuple[str, ...]:
        """The keyword names this entry spells: one for `name=value`, none for `**`."""
        raise NotImplementedError

    @abstractmethod
    def source(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def sort_into(
        self, named: list[NamedKeyword], splats: list[KeywordSplat]
    ) -> None:
        raise NotImplementedError


@dataclass(frozen=True)
class NamedKeyword(CallKeyword):
    node: ast.keyword
    name: str

    @property
    def spelled_name(self) -> str:
        return self.name

    @property
    def names(self) -> tuple[str, ...]:
        return (self.name,)

    def source(self) -> str:
        return f"{self.name}={ast.unparse(self.value)}"

    def sort_into(
        self, named: list[NamedKeyword], splats: list[KeywordSplat]
    ) -> None:
        named.append(self)


@dataclass(frozen=True)
class KeywordSplat(CallKeyword):
    node: ast.keyword

    @property
    def spelled_name(self) -> str:
        return "**"

    @property
    def names(self) -> tuple[str, ...]:
        return ()

    def source(self) -> str:
        return f"**{ast.unparse(self.value)}"

    def sort_into(
        self, named: list[NamedKeyword], splats: list[KeywordSplat]
    ) -> None:
        splats.append(self)


@dataclass(frozen=True)
class CallKeywords:
    """A keyword list split into explicit `name=value` keywords and `**` splats."""

    entries: tuple[CallKeyword, ...]
    named: tuple[NamedKeyword, ...]
    splats: tuple[KeywordSplat, ...]

    @classmethod
    def of(cls, keywords: Iterable[ast.keyword]) -> CallKeywords:
        entries = tuple(CallKeyword.decoded(keyword) for keyword in keywords)
        named: list[NamedKeyword] = []
        splats: list[KeywordSplat] = []
        for entry in entries:
            entry.sort_into(named, splats)
        return cls(entries, tuple(named), tuple(splats))

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(keyword.name for keyword in self.named)

    @property
    def by_name(self) -> Mapping[str, ast.expr]:
        return {keyword.name: keyword.value for keyword in self.named}

    def sets_true(self, name: str) -> bool:
        """Whether `name=True` is spelled literally; `True` cannot be rebound."""

        return name in self.by_name and ast.unparse(self.by_name[name]) == "True"


ValuedStatement = ast.Assign | ast.AnnAssign | ast.Return


def single_name_targets(statement: ast.Assign | ast.AnnAssign) -> tuple[ast.Name, ...]:
    """The name a single-target assignment binds: none for tuples, attributes or chains."""

    match statement:
        case ast.Assign(targets=[ast.Name() as target]) | ast.AnnAssign(
            target=ast.Name() as target
        ):
            return (target,)
    return ()
KeyT = TypeVar("KeyT")
AnswerT = TypeVar("AnswerT")


class StatementValueQuestion(ABC, Generic[AnswerT]):
    """A consumer's question about one statement's value, answered once per state.

    The consumer declares both arms as overrides; the value's own subtype picks
    the arm, so no caller tests for a missing value.
    """

    __slots__ = ()

    @abstractmethod
    def supplied(self, value: SuppliedValue) -> AnswerT:
        raise NotImplementedError

    @abstractmethod
    def bare(self, value: NoStatementValue) -> AnswerT:
        raise NotImplementedError


class StatementValue(ABC):
    """The value an assignment, annotation or `return` supplies, or its absence."""

    statement: ValuedStatement

    @staticmethod
    def of(statement: ValuedStatement) -> StatementValue:
        """The ast boundary: a bare annotation or bare `return` has no value."""

        if statement.value is None:
            return NoStatementValue(statement)
        return SuppliedValue(statement, statement.value)

    @abstractmethod
    def answer(self, question: StatementValueQuestion[AnswerT]) -> AnswerT:
        raise NotImplementedError

    @abstractmethod
    def sort_into(
        self,
        key: KeyT,
        supplied: list[tuple[KeyT, SuppliedValue]],
        bare: list[tuple[KeyT, NoStatementValue]],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def visit_with(self, visitor: ast.NodeVisitor) -> None:
        raise NotImplementedError

    @abstractmethod
    def walk(self) -> Iterable[ast.AST]:
        """Every node inside the supplied value; nothing without one."""
        raise NotImplementedError

    @property
    @abstractmethod
    def value_kind_name(self) -> str:
        raise NotImplementedError

    @abstractmethod
    def compact_value(self) -> CompactValueExpression:
        raise NotImplementedError


@dataclass(frozen=True)
class SuppliedValue(StatementValue):
    statement: ValuedStatement
    value: ast.expr

    def sort_into(
        self,
        key: KeyT,
        supplied: list[tuple[KeyT, SuppliedValue]],
        bare: list[tuple[KeyT, NoStatementValue]],
    ) -> None:
        supplied.append((key, self))

    def answer(self, question: StatementValueQuestion[AnswerT]) -> AnswerT:
        return question.supplied(self)

    def visit_with(self, visitor: ast.NodeVisitor) -> None:
        visitor.visit(self.value)

    def walk(self) -> Iterable[ast.AST]:
        return ast.walk(self.value)

    @property
    def value_kind_name(self) -> str:
        return type(self.value).__name__

    def compact_value(self) -> CompactValueExpression:
        return CompactValueExpression.project(self.value)


@dataclass(frozen=True)
class NoStatementValue(StatementValue):
    statement: ValuedStatement

    def sort_into(
        self,
        key: KeyT,
        supplied: list[tuple[KeyT, SuppliedValue]],
        bare: list[tuple[KeyT, NoStatementValue]],
    ) -> None:
        bare.append((key, self))

    def answer(self, question: StatementValueQuestion[AnswerT]) -> AnswerT:
        return question.bare(self)

    def visit_with(self, visitor: ast.NodeVisitor) -> None:
        return None

    def walk(self) -> Iterable[ast.AST]:
        return ()

    @property
    def value_kind_name(self) -> str:
        return "None"

    def compact_value(self) -> CompactValueExpression:
        return UnassignedValueExpression()


@dataclass(frozen=True)
class StatementValues(Generic[KeyT]):
    """Keyed statements split into those that supply a value and the bare ones."""

    supplied: tuple[tuple[KeyT, SuppliedValue], ...]
    bare: tuple[tuple[KeyT, NoStatementValue], ...]

    @classmethod
    def keyed(
        cls, pairs: Iterable[tuple[KeyT, ValuedStatement]]
    ) -> StatementValues[KeyT]:
        supplied: list[tuple[KeyT, SuppliedValue]] = []
        bare: list[tuple[KeyT, NoStatementValue]] = []
        for key, statement in pairs:
            StatementValue.of(statement).sort_into(key, supplied, bare)
        return cls(tuple(supplied), tuple(bare))

    @staticmethod
    def of(
        statements: Iterable[ValuedStatement],
    ) -> StatementValues[ValuedStatement]:
        return StatementValues.keyed((statement, statement) for statement in statements)

    @property
    def values(self) -> tuple[ast.expr, ...]:
        return tuple(supplied.value for _, supplied in self.supplied)
