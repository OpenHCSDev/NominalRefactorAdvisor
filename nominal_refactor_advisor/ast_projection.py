"""Pure nominal projections over Python AST expressions."""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, Final, Generic, Self, TypeVar, cast
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.value_expression import CompactValueExpression, UnassignedValueExpression
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

def iter_ast_preorder(root: ast.AST) -> Iterator[ast.AST]:
    """Depth-first pre-order AST traversal matching `ast.NodeVisitor` order."""
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        yield node
        if (children := list(ast.iter_child_nodes(node))): stack.extend(reversed(children))

def visit_children(node: ast.AST, visitor: Callable[[ast.AST], object]) -> None:
    """Invoke `visitor` on each direct child AST node of `node`."""
    for child in ast.iter_child_nodes(node): visitor(child)

def iter_ast_non_nested(root: ast.AST) -> Iterator[ast.AST]:
    """Depth-first pre-order AST traversal stopping at nested def/class definitions."""
    stack: list[ast.AST] = [root]
    while stack:
        match (node := stack.pop()):
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                continue
        yield node
        if (children := list(ast.iter_child_nodes(node))): stack.extend(reversed(children))

FunctionDefVisitorMixin = declare_member('FunctionDefVisitorMixin', (ast.NodeVisitor,), visit_FunctionDef=lambda self, node: (self.generic_visit(node), None)[1], visit_AsyncFunctionDef=lambda self, node: (self.visit_FunctionDef(node), None)[1])

class ForLoopVisitor(ast.NodeVisitor, ABC):
    """Visit loop nodes in the order supplied by their scope owner."""
    @abstractmethod
    def _loop_nodes(self, node: ast.For | ast.AsyncFor, /) -> Iterable[ast.AST]: ...
    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        for child in self._loop_nodes(node): self.visit(child)
    def visit_AsyncFor(self, node: ast.AsyncFor) -> None: self.visit_For(node)

class ComprehensionVisitor(ABC):
    """Dispatch all standard comprehension forms to their scope owner."""
    @abstractmethod
    def _visit_comprehension(self, generators: Sequence[ast.comprehension], payloads: Sequence[ast.expr], /) -> None: ...
    def visit_ListComp(self, node: ast.ListComp) -> None: self._visit_comprehension(node.generators, (node.elt,))
    def visit_SetComp(self, node: ast.SetComp) -> None: self._visit_comprehension(node.generators, (node.elt,))
    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None: self._visit_comprehension(node.generators, (node.elt,))
    def visit_DictComp(self, node: ast.DictComp) -> None: self._visit_comprehension(node.generators, (node.key, node.value))

EXIT_STATEMENT_NODES: Final = (ast.Return, ast.Raise)
YIELD_EXPRESSION_NODES: Final = (ast.Yield, ast.YieldFrom)
SCOPE_DECLARATION_NODES: Final = (ast.Global, ast.Nonlocal)
CONDITIONAL_BRANCH_NODES: Final = (ast.If, ast.IfExp)
ATOM_EXPRESSION_NODES: Final = (ast.Name, ast.Attribute, ast.Subscript, ast.Call, ast.Constant)
RECEIVER_EXPRESSION_NODES: Final = (ast.Name, ast.Attribute, ast.Call, ast.Subscript)
EFFECTFUL_EXPRESSION_NODES: Final = (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)
LOOP_STATEMENT_NODES: Final = (ast.For, ast.AsyncFor, ast.While)
LOOP_CONTROL_NODES: Final = (ast.Break, ast.Continue)
LOOP_CONTROL_BOUNDARY_NODES: Final = (ast.For, ast.AsyncFor, ast.While, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_LocatedAstType = ast.stmt | ast.expr | ast.excepthandler | ast.arg | ast.keyword | ast.alias | ast.type_param

class LocatedAstNode(ForeignAdapter):
    """Any AST node carrying source line bounds."""
    __registry_key__ = 'adapts'
    @property
    def line_span(self) -> tuple[int, int]: return ((node := cast(_LocatedAstType, self.node)).lineno, node.end_lineno or node.lineno)

LocatedStmtNode = declare_member('LocatedStmtNode', (LocatedAstNode,), adapts=ast.stmt)
LocatedExprNode = declare_member('LocatedExprNode', (LocatedAstNode,), adapts=ast.expr)
LocatedExceptHandlerNode = declare_member('LocatedExceptHandlerNode', (LocatedAstNode,), adapts=ast.excepthandler)
LocatedArgNode = declare_member('LocatedArgNode', (LocatedAstNode,), adapts=ast.arg)
LocatedKeywordNode = declare_member('LocatedKeywordNode', (LocatedAstNode,), adapts=ast.keyword)
LocatedAliasNode = declare_member('LocatedAliasNode', (LocatedAstNode,), adapts=ast.alias)
LocatedTypeParamNode = declare_member('LocatedTypeParamNode', (LocatedAstNode,), adapts=ast.type_param)

def ast_line_span(node: ast.AST) -> tuple[int, int] | None:
    """Return `(start_line, end_line)` for any located AST node, or `None`."""
    return None if (adapted := LocatedAstNode.decoded(node)) is None else adapted.line_span

def ast_node_covers_line(node: ast.AST, line: int) -> bool:
    """Return whether a located AST node's line span covers `line`."""
    return (span := ast_line_span(node)) is not None and span[0] <= line <= span[1]

class AstNodeVisitor(ast.NodeVisitor):
    """Resolve each node handler once per visitor class, not once per visited node."""
    _node_handlers: ClassVar[dict[type[ast.AST], Callable[..., object]]] = {}
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._node_handlers = {}
    def visit(self, node: ast.AST) -> object:
        node_type = type(node)
        if (handler := self._node_handlers.get(node_type)) is None:
            handler = getattr(type(self), 'visit_' + node_type.__name__, type(self).generic_visit)
            self._node_handlers[node_type] = handler
        return handler(self, node)

class ShallowAstNodeProbe(AstNodeVisitor):
    """Single-node AST visitor that never descends into child nodes."""
    def generic_visit(self, node: ast.AST) -> None: del node

class CallNodeCollector(ast.NodeVisitor):
    """Collects every `ast.Call` node under the visited nodes, in source order."""
    def __init__(self) -> None: self.calls: list[ast.Call] = []
    def visit_Call(self, node: ast.Call) -> None:
        self.calls.append(node)
        self.generic_visit(node)

class LoadContextProbe(ShallowAstNodeProbe):
    """Whether an `ast.expr_context` node is `ast.Load`."""
    def __init__(self) -> None: self.is_load = False
    def visit_Load(self, node: ast.Load) -> None: self.is_load = True
    @classmethod
    def is_load_context(cls, ctx: ast.expr_context) -> bool:
        probe = cls()
        probe.visit(ctx)
        return probe.is_load

def statement_body_probe(node: ast.AST) -> tuple[ast.stmt, ...]:
    statements: tuple[ast.stmt, ...] = ()
    def _record_body(node: ast.Module | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.For | ast.AsyncFor | ast.While | ast.If | ast.With | ast.AsyncWith | ast.Try | ast.TryStar | ast.ExceptHandler | ast.match_case) -> None:
        nonlocal statements
        statements = tuple(node.body)
    match node:
        case ast.Module() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.For() | ast.AsyncFor() | ast.While() | ast.If() | ast.With() | ast.AsyncWith() | ast.Try() | ast.TryStar() | ast.ExceptHandler() | ast.match_case():
            _record_body(node)
    return statements

def ast_body_statements(node: ast.AST) -> tuple[ast.stmt, ...]:
    """Return the primary `body` suite of `node`, or empty when `node` carries none."""
    return statement_body_probe(node)

class ExpressionReference(ForeignAdapter):
    """An expression read as a source-level name reference."""
    __registry_key__ = 'adapts'
    @classmethod
    def decoded(cls, node: object) -> Self:
        """The reference for ``node``; total, because ``OpaqueReference`` adapts ``object``.

            This only narrows ``ForeignAdapter.decoded``'s optional result.
            """
        return cast(Self, super().decoded(node))
    identifier = ConstantProperty[str | None](None)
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
    qualified_name = ConstantProperty[str | None](None)
    terminal_name = ConstantProperty[str | None](None)
    @property
    def referenced(self) -> ast.expr:
        """The expression with any subscription removed: `Box[int]` reads `Box`."""
        return cast(ast.expr, self.node)
    attribute_chain = ConstantProperty[tuple[str, ...] | None](None)
    attribute_projection = ConstantProperty[tuple[str, str] | None](None)
    @property
    def callee(self) -> ExpressionReference:
        """The reference a call invokes, through any nesting; a non-call is its own callee."""
        return self
    @property
    def called_name(self) -> str:
        """The name the callee ends in: `@a.b.dataclass(slots=True)` reads `dataclass`."""
        return self.callee.terminal_name or ''
    @property
    def keywords(self) -> CallKeywords:
        """The keywords a call passes; a non-call passes none."""
        return CallKeywords.of(())
    @property
    def arguments(self) -> tuple[ast.expr, ...]:
        """The positional arguments a call passes; a non-call passes none."""
        return ()
    mapping_items = ConstantProperty[tuple[ast.expr, ...] | None](None)

MappingReference = declare_member('MappingReference', (ExpressionReference,), _annotations={'node': 'ast.Dict'}, adapts=ast.Dict, mapping_items=property(lambda self: tuple((item for item in (*self.node.keys, *self.node.values) if item is not None))))
BooleanSelectionReference = declare_member('BooleanSelectionReference', (ExpressionReference,), _annotations={'node': 'ast.BoolOp'}, adapts=ast.BoolOp, selected_values=property(lambda self: tuple(self.node.values)))
AssignedValueReference = declare_member('AssignedValueReference', (ExpressionReference,), _annotations={'node': 'ast.NamedExpr'}, adapts=ast.NamedExpr, selected_values=property(lambda self: (self.node.value,)))
SpelledReference = declare_member('SpelledReference', (ExpressionReference,), qualified_name=property(lambda self: ast.unparse(self.node)))
NameReference = declare_member('NameReference', (SpelledReference,), _annotations={'node': 'ast.Name'}, adapts=ast.Name, identifier=AliasProperty[str | None]('node.id'), name_nodes=property(lambda self: (self.node,)), binds_in_local_scope=lambda self, external_names: self.node.id not in external_names, terminal_name=AliasProperty[str | None]('node.id'), attribute_chain=property(lambda self: (self.node.id,)))
AttributeReference = declare_member('AttributeReference', (SpelledReference,), _annotations={'node': 'ast.Attribute'}, adapts=ast.Attribute, attribute_owners=property(lambda self: (self.node.value,)), terminal_name=AliasProperty[str | None]('node.attr'), attribute_chain=property(lambda self: None if (parent := ExpressionReference.decoded(self.node.value).attribute_chain) is None else (*parent, self.node.attr)), attribute_projection=property(lambda self: (ast.unparse(self.node.value), self.node.attr)))
SubscriptReference = declare_member('SubscriptReference', (ExpressionReference,), adapts=ast.Subscript, subscripted=property(lambda self: ExpressionReference.decoded(self.node.value)), referenced=AliasProperty[ast.expr]('subscripted.referenced'), terminal_name=AliasProperty[str | None]('subscripted.terminal_name'), attribute_chain=AliasProperty[tuple[str, ...] | None]('subscripted.attribute_chain'))
CallReference = declare_member('CallReference', (ExpressionReference,), _annotations={'node': 'ast.Call'}, adapts=ast.Call, calls=property(lambda self: (self.node,)), argumentless_calls=property(lambda self: () if self.node.args or self.node.keywords else self.calls), method_receivers=property(lambda self: ExpressionReference.decoded(self.node.func).attribute_owners), callee=property(lambda self: ExpressionReference.decoded(self.node.func).callee), keywords=property(lambda self: CallKeywords.of(self.node.keywords)), arguments=property(lambda self: tuple(self.node.args)))
OpaqueReference = declare_member('OpaqueReference', (ExpressionReference,), adapts=object)

def explicit_metaclass(node: ast.ClassDef) -> ast.expr | None:
    """Return the original direct operand, or its unambiguous syntax absence.

    Expanded keywords can supply or conflict with a metaclass, including
    alongside a direct keyword. Other direct keywords remain separate
    construction obligations; this projection does not prove full binding.
    """
    if CallKeywords.of(node.keywords).splats: raise ValueError('Expanded class keywords leave metaclass selection unproved')
    if len((operands := tuple((keyword.value for keyword in node.keywords if keyword.arg == 'metaclass')))) > 1:
        raise ValueError('Class header has multiple explicit metaclass operands')
    return next(iter(operands), None)

def require_explicit_metaclass(node: ast.ClassDef) -> ast.expr:
    """Require one actual operand while preserving its source-node identity."""
    if (operand := explicit_metaclass(node)) is None: raise ValueError('Class requires one actual metaclass operand')
    return operand

AstNameFamily = declare_record('AstNameFamily', [('names', 'frozenset[str]')], namespace={'from_names': classmethod(lambda cls, names: cls(frozenset(names))), 'matching_name': lambda self, node: terminal_name if (terminal_name := ExpressionReference.decoded(node).callee.terminal_name) in self.names else None, 'matches': lambda self, node: self.matching_name(node) is not None})

class CallKeyword(ABC):
    """One keyword of a call or class header: `name=value` or a `**mapping` splat."""
    node: ast.keyword
    @staticmethod
    def decoded(keyword: ast.keyword) -> CallKeyword:
        """The ast boundary: `arg` absent means a `**` mapping splat."""
        return KeywordSplat(keyword) if keyword.arg is None else NamedKeyword(keyword, keyword.arg)
    value = AliasProperty[ast.expr]('node.value')
    @property
    @abstractmethod
    def spelled_name(self) -> str: raise NotImplementedError
    @property
    @abstractmethod
    def names(self) -> tuple[str, ...]:
        """The keyword names this entry spells: one for `name=value`, none for `**`."""
        raise NotImplementedError
    @abstractmethod
    def source(self) -> str: raise NotImplementedError
    @abstractmethod
    def sort_into(self, named: list[NamedKeyword], splats: list[KeywordSplat]) -> None: raise NotImplementedError

NamedKeyword = declare_record('NamedKeyword', [('node', 'ast.keyword'), ('name', 'str')], _bases=(CallKeyword,), namespace={'spelled_name': AliasProperty[str]('name'), 'names': property(lambda self: (self.name,)), 'source': lambda self: f'{self.name}={ast.unparse(self.value)}', 'sort_into': lambda self, named, splats: (named.append(self), None)[1]})
KeywordSplat = declare_record('KeywordSplat', [('node', 'ast.keyword')], _bases=(CallKeyword,), namespace={'spelled_name': ConstantProperty[str]('**'), 'names': property(lambda self: ()), 'source': lambda self: f'**{ast.unparse(self.value)}', 'sort_into': lambda self, named, splats: (splats.append(self), None)[1]})

@dataclass(frozen=True)
class CallKeywords:
    """A keyword list split into explicit `name=value` keywords and `**` splats."""
    entries: tuple[CallKeyword, ...]
    named: tuple[NamedKeyword, ...]
    splats: tuple[KeywordSplat, ...]
    @classmethod
    def of(cls, keywords: Iterable[ast.keyword]) -> CallKeywords:
        entries = tuple((CallKeyword.decoded(keyword) for keyword in keywords))
        named: list[NamedKeyword] = []
        splats: list[KeywordSplat] = []
        for entry in entries: entry.sort_into(named, splats)
        return cls(entries, tuple(named), tuple(splats))
    @property
    def names(self) -> tuple[str, ...]: return tuple((keyword.name for keyword in self.named))
    @property
    def by_name(self) -> Mapping[str, ast.expr]: return {keyword.name: keyword.value for keyword in self.named}
    def sets_true(self, name: str) -> bool:
        """Whether `name=True` is spelled literally; `True` cannot be rebound."""
        return name in self.by_name and ast.unparse(self.by_name[name]) == 'True'

ValuedStatement = ast.Assign | ast.AnnAssign | ast.Return

def single_name_targets(statement: ast.Assign | ast.AnnAssign) -> tuple[ast.Name, ...]:
    """The name a single-target assignment binds: none for tuples, attributes or chains."""
    match statement:
        case ast.Assign(targets=[ast.Name() as target]) | ast.AnnAssign(target=ast.Name() as target):
            return (target,)
    return ()

KeyT = TypeVar('KeyT')
AnswerT = TypeVar('AnswerT')

class StatementValueQuestion(ABC, Generic[AnswerT]):
    """A consumer's question about one statement's value, answered once per state.

    The consumer declares both arms as overrides; the value's own subtype picks
    the arm, so no caller tests for a missing value.
    """
    __slots__ = ()
    @abstractmethod
    def supplied(self, value: SuppliedValue) -> AnswerT: raise NotImplementedError
    @abstractmethod
    def bare(self, value: NoStatementValue) -> AnswerT: raise NotImplementedError

class StatementValue(ABC):
    """The value an assignment, annotation or `return` supplies, or its absence."""
    statement: ValuedStatement
    @staticmethod
    def of(statement: ValuedStatement) -> StatementValue:
        """The ast boundary: a bare annotation or bare `return` has no value."""
        return NoStatementValue(statement) if statement.value is None else SuppliedValue(statement, statement.value)
    @abstractmethod
    def answer(self, question: StatementValueQuestion[AnswerT]) -> AnswerT: raise NotImplementedError
    @abstractmethod
    def sort_into(self, key: KeyT, supplied: list[tuple[KeyT, SuppliedValue]], bare: list[tuple[KeyT, NoStatementValue]]) -> None: raise NotImplementedError
    @abstractmethod
    def visit_with(self, visitor: ast.NodeVisitor) -> None: raise NotImplementedError
    @abstractmethod
    def walk(self) -> Iterable[ast.AST]:
        """Every node inside the supplied value; nothing without one."""
        raise NotImplementedError
    @property
    @abstractmethod
    def value_kind_name(self) -> str: raise NotImplementedError
    @abstractmethod
    def compact_value(self) -> CompactValueExpression: raise NotImplementedError

SuppliedValue = declare_record('SuppliedValue', [('statement', 'ValuedStatement'), ('value', 'ast.expr')], _bases=(StatementValue,), namespace={'sort_into': lambda self, key, supplied, bare: (supplied.append((key, self)), None)[1], 'answer': lambda self, question: question.supplied(self), 'visit_with': lambda self, visitor: (visitor.visit(self.value), None)[1], 'walk': lambda self: ast.walk(self.value), 'value_kind_name': property(lambda self: type(self.value).__name__), 'compact_value': lambda self: CompactValueExpression.project(self.value)})
NoStatementValue = declare_record('NoStatementValue', [('statement', 'ValuedStatement')], _bases=(StatementValue,), namespace={'sort_into': lambda self, key, supplied, bare: (bare.append((key, self)), None)[1], 'answer': lambda self, question: question.bare(self), 'visit_with': lambda self, visitor: None, 'walk': lambda self: (), 'value_kind_name': ConstantProperty[str]('None'), 'compact_value': lambda self: UnassignedValueExpression()})

@dataclass(frozen=True)
class StatementValues(Generic[KeyT]):
    """Keyed statements split into those that supply a value and the bare ones."""
    supplied: tuple[tuple[KeyT, SuppliedValue], ...]
    bare: tuple[tuple[KeyT, NoStatementValue], ...]
    @classmethod
    def keyed(cls, pairs: Iterable[tuple[KeyT, ValuedStatement]]) -> StatementValues[KeyT]:
        supplied: list[tuple[KeyT, SuppliedValue]] = []
        bare: list[tuple[KeyT, NoStatementValue]] = []
        for key, statement in pairs: StatementValue.of(statement).sort_into(key, supplied, bare)
        return cls(tuple(supplied), tuple(bare))
    @staticmethod
    def of(statements: Iterable[ValuedStatement]) -> StatementValues[ValuedStatement]: return StatementValues.keyed(((statement, statement) for statement in statements))
    @property
    def values(self) -> tuple[ast.expr, ...]: return tuple((supplied.value for _, supplied in self.supplied))
