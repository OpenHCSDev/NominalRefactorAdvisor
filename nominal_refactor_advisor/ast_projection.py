from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import Final, Generic, Self, TypeVar, cast
from nominal_refactor_advisor.declared_family import ForeignAdapter
from nominal_refactor_advisor.value_expression import CompactValueExpression, UnassignedValueExpression
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection, ConstantProperty

def iter_ast_preorder(root: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        yield node
        if (children := list(ast.iter_child_nodes(node))): stack.extend(reversed(children))

def visit_children(node: ast.AST, visitor: Callable[[ast.AST], object]) -> None:
    for child in ast.iter_child_nodes(node): visitor(child)

def iter_ast_non_nested(root: ast.AST) -> Iterator[ast.AST]:
    stack: list[ast.AST] = [root]
    while stack:
        match (node := stack.pop()):
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): continue
        yield node
        if (children := list(ast.iter_child_nodes(node))): stack.extend(reversed(children))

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
_LOCATED_AST_TYPES = (ast.stmt, ast.expr, ast.excepthandler, ast.arg, ast.keyword, ast.alias, ast.type_param)

def ast_line_span(node: ast.AST) -> tuple[int, int] | None:
    return (node.lineno, node.end_lineno or node.lineno) if isinstance(node, _LOCATED_AST_TYPES) else None

def ast_node_covers_line(node: ast.AST, line: int) -> bool: return (span := ast_line_span(node)) is not None and span[0] <= line <= span[1]

_BODY_AST_TYPES = (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.For, ast.AsyncFor, ast.While, ast.If, ast.With, ast.AsyncWith, ast.Try, ast.TryStar, ast.ExceptHandler, ast.match_case)

def ast_body_statements(node: ast.AST) -> tuple[ast.stmt, ...]: return tuple(node.body) if isinstance(node, _BODY_AST_TYPES) else ()
statement_body_probe = ast_body_statements

class ExpressionReference(ForeignAdapter):
    __registry_key__ = 'adapts'
    @classmethod
    def decoded(cls, node: object) -> Self: return cast(Self, super().decoded(node))
    identifier = ConstantProperty[str | None](None)
    name_nodes = ConstantProperty(())
    calls = ConstantProperty(())
    argumentless_calls = ConstantProperty(())
    attribute_owners = ConstantProperty(())
    method_receivers = ConstantProperty(())
    def binds_in_local_scope(self, external_names: frozenset[str]) -> bool: return False
    selected_values = ConstantProperty(())
    qualified_name = ConstantProperty[str | None](None)
    terminal_name = ConstantProperty[str | None](None)
    @property
    def referenced(self) -> ast.expr: return cast(ast.expr, self.node)
    attribute_chain = ConstantProperty[tuple[str, ...] | None](None)
    attribute_projection = ConstantProperty[tuple[str, str] | None](None)
    @property
    def callee(self) -> ExpressionReference: return self
    @property
    def called_name(self) -> str: return self.callee.terminal_name or ''
    @property
    def keywords(self) -> CallKeywords: return CallKeywords.of(())
    arguments = ConstantProperty(())
    mapping_items = ConstantProperty[tuple[ast.expr, ...] | None](None)
class MappingReference(ExpressionReference):
    node: ast.Dict
    adapts = ast.Dict
    @property
    def mapping_items(self): return tuple((item for item in (*self.node.keys, *self.node.values) if item is not None))
class BooleanSelectionReference(ExpressionReference):
    node: ast.BoolOp
    adapts = ast.BoolOp
    @property
    def selected_values(self): return tuple(self.node.values)
class AssignedValueReference(ExpressionReference):
    node: ast.NamedExpr
    adapts = ast.NamedExpr
    @property
    def selected_values(self): return (self.node.value,)
class SpelledReference(ExpressionReference):
    @property
    def qualified_name(self): return ast.unparse(self.node)
class NameReference(SpelledReference):
    node: ast.Name
    adapts = ast.Name
    identifier = AliasProperty[str | None]('node.id')
    @property
    def name_nodes(self): return (self.node,)
    def binds_in_local_scope(self, external_names): return self.node.id not in external_names
    terminal_name = AliasProperty[str | None]('node.id')
    @property
    def attribute_chain(self): return (self.node.id,)
class AttributeReference(SpelledReference):
    node: ast.Attribute
    adapts = ast.Attribute
    @property
    def attribute_owners(self): return (self.node.value,)
    terminal_name = AliasProperty[str | None]('node.attr')
    @property
    def attribute_chain(self): return None if (parent := ExpressionReference.decoded(self.node.value).attribute_chain) is None else (*parent, self.node.attr)
    @property
    def attribute_projection(self): return (ast.unparse(self.node.value), self.node.attr)
class SubscriptReference(ExpressionReference):
    adapts = ast.Subscript
    @property
    def subscripted(self): return ExpressionReference.decoded(self.node.value)
    referenced = AliasProperty[ast.expr]('subscripted.referenced')
    terminal_name = AliasProperty[str | None]('subscripted.terminal_name')
    attribute_chain = AliasProperty[tuple[str, ...] | None]('subscripted.attribute_chain')
class CallReference(ExpressionReference):
    node: ast.Call
    adapts = ast.Call
    @property
    def calls(self): return (self.node,)
    @property
    def argumentless_calls(self): return () if self.node.args or self.node.keywords else self.calls
    @property
    def method_receivers(self): return ExpressionReference.decoded(self.node.func).attribute_owners
    @property
    def callee(self): return ExpressionReference.decoded(self.node.func).callee
    @property
    def keywords(self): return CallKeywords.of(self.node.keywords)
    @property
    def arguments(self): return tuple(self.node.args)
class OpaqueReference(ExpressionReference):
    adapts = object

def explicit_metaclass(node: ast.ClassDef) -> ast.expr | None:
    if CallKeywords.of(node.keywords).splats: raise ValueError('Expanded class keywords leave metaclass selection unproved')
    if len((operands := tuple((keyword.value for keyword in node.keywords if keyword.arg == 'metaclass')))) > 1: raise ValueError('Class header has multiple explicit metaclass operands')
    return next(iter(operands), None)

def require_explicit_metaclass(node: ast.ClassDef) -> ast.expr:
    if (operand := explicit_metaclass(node)) is None: raise ValueError('Class requires one actual metaclass operand')
    return operand
@dataclass(frozen=True)
class AstNameFamily:
    names: frozenset[str]
    @classmethod
    def from_names(cls, names): return cls(frozenset(names))
    def matching_name(self, node): return terminal_name if (terminal_name := ExpressionReference.decoded(node).callee.terminal_name) in self.names else None
    def matches(self, node): return self.matching_name(node) is not None

class CallKeyword(ABC):
    node: ast.keyword
    @staticmethod
    def decoded(keyword: ast.keyword) -> CallKeyword: return KeywordSplat(keyword) if keyword.arg is None else NamedKeyword(keyword, keyword.arg)
    value = AliasProperty[ast.expr]('node.value')
    @property
    @abstractmethod
    def spelled_name(self) -> str: raise NotImplementedError
    @property
    @abstractmethod
    def names(self) -> tuple[str, ...]: raise NotImplementedError
    @abstractmethod
    def source(self) -> str: raise NotImplementedError
    @abstractmethod
    def sort_into(self, named: list[NamedKeyword], splats: list[KeywordSplat]) -> None: raise NotImplementedError
@dataclass(frozen=True)
class NamedKeyword(CallKeyword):
    node: ast.keyword
    name: str
    spelled_name = AliasProperty[str]('name')
    @property
    def names(self): return (self.name,)
    def source(self): return f'{self.name}={ast.unparse(self.value)}'
    def sort_into(self, named, splats): return (named.append(self), None)[1]
@dataclass(frozen=True)
class KeywordSplat(CallKeyword):
    node: ast.keyword
    spelled_name = ConstantProperty[str]('**')
    @property
    def names(self): return ()
    def source(self): return f'**{ast.unparse(self.value)}'
    def sort_into(self, named, splats): return (splats.append(self), None)[1]

@dataclass(frozen=True)
class CallKeywords:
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
    names = CollectionAttributeProjection('named', 'name')
    @property
    def by_name(self) -> Mapping[str, ast.expr]: return {keyword.name: keyword.value for keyword in self.named}
ValuedStatement = ast.Assign | ast.AnnAssign | ast.Return

def single_name_targets(statement: ast.Assign | ast.AnnAssign) -> tuple[ast.Name, ...]:
    match statement:
        case ast.Assign(targets=[ast.Name() as target]) | ast.AnnAssign(target=ast.Name() as target): return (target,)
    return ()
KeyT = TypeVar('KeyT')
AnswerT = TypeVar('AnswerT')

@dataclass(frozen=True, kw_only=True)
class StatementValueQuestion(ABC, Generic[AnswerT]):
    _state: tuple[object, ...] = ()
    _fn_supplied: object = None
    _fn_bare: object = None
    _fn_supplied: object = None
    _fn_bare: object = None
    def supplied(self, value: SuppliedValue) -> AnswerT:
        if self._fn_supplied is not None: return self._fn_supplied(self, value)
        if self._fn_supplied is not None: return self._fn_supplied(self, value)
        raise NotImplementedError
    def bare(self, value: NoStatementValue) -> AnswerT:
        if self._fn_bare is not None: return self._fn_bare(self, value)
        if self._fn_bare is not None: return self._fn_bare(self, value)
        raise NotImplementedError
    def __call__(self): return self

class StatementValue(ABC):
    statement: ValuedStatement
    @staticmethod
    def of(statement: ValuedStatement) -> StatementValue: return NoStatementValue(statement) if statement.value is None else SuppliedValue(statement, statement.value)
    @abstractmethod
    def answer(self, question: StatementValueQuestion[AnswerT]) -> AnswerT: raise NotImplementedError
    @abstractmethod
    def sort_into(self, key: KeyT, supplied: list[tuple[KeyT, SuppliedValue]], bare: list[tuple[KeyT, NoStatementValue]]) -> None: raise NotImplementedError
    @abstractmethod
    def walk(self) -> Iterable[ast.AST]: raise NotImplementedError
    @property
    @abstractmethod
    def value_kind_name(self) -> str: raise NotImplementedError
    @abstractmethod
    def compact_value(self) -> CompactValueExpression: raise NotImplementedError
@dataclass(frozen=True)
class SuppliedValue(StatementValue):
    statement: ValuedStatement
    value: ast.expr
    def sort_into(self, key, supplied, bare): return (supplied.append((key, self)), None)[1]
    def answer(self, question): return question.supplied(self)
    def walk(self): return ast.walk(self.value)
    @property
    def value_kind_name(self): return type(self.value).__name__
    def compact_value(self): return CompactValueExpression.project(self.value)
@dataclass(frozen=True)
class NoStatementValue(StatementValue):
    statement: ValuedStatement
    def sort_into(self, key, supplied, bare): return (bare.append((key, self)), None)[1]
    def answer(self, question): return question.bare(self)
    def walk(self): return ()
    value_kind_name = ConstantProperty[str]('None')
    def compact_value(self): return UnassignedValueExpression()

@dataclass(frozen=True)
class StatementValues(Generic[KeyT]):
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
