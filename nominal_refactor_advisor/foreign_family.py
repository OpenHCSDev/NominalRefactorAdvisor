from __future__ import annotations
import ast
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import ClassVar, Self, cast
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.declared_family import DeclaredFamily, ForeignAdapter
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

class LiteralSequence(ForeignAdapter):
    __registry_key__ = 'adapts'
    @classmethod
    def decoded(cls, node: object) -> LiteralSequence: return cast(LiteralSequence, super().decoded(node))
    elements = ConstantProperty[tuple[ast.expr, ...] | None](None)
    tuple_elements = ConstantProperty[tuple[ast.expr, ...] | None](None)
    def holds(self, element: object) -> bool: return False
    @property
    def literals(self) -> tuple[ast.Constant, ...] | None:
        if (elements := self.elements) is None: return None
        literals: list[ast.Constant] = []
        for node in elements:
            match node:
                case ast.Constant(value=str()): literals.append(node)
                case _: return None
        return tuple(literals)

class _SequenceDisplay(LiteralSequence):
    node: ast.Tuple | ast.List | ast.Set
    @property
    def elements(self) -> tuple[ast.expr, ...]: return tuple(self.node.elts)
    def holds(self, element: object) -> bool: return any((own is element for own in self.node.elts))

class _TupleSequence(_SequenceDisplay):
    adapts = ast.Tuple
    tuple_elements = AliasProperty[tuple[ast.expr, ...]]('elements')

class _ListSequence(_SequenceDisplay):
    adapts = ast.List

class _SetSequence(_SequenceDisplay):
    adapts = ast.Set

class _OpaqueSequence(LiteralSequence):
    adapts = object

class ForeignFamilyMeta(ABCMeta):
    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object]):
        super().__init__(name, bases, namespace)
        for member in namespace.get('members', ()): cls.register(member)

class ForeignFamily(DeclaredFamily, metaclass=ForeignFamilyMeta):
    declaration_marker = 'members'
    members: ClassVar[tuple[type, ...]]
    @classmethod
    def member_names(cls) -> frozenset[str]: return frozenset((f'{member.__module__}.{member.__qualname__}' for member in cls.members))
    @classmethod
    def within(cls, nodes: Iterable[object]) -> Iterator[Self]: return (node for node in nodes if isinstance(node, cls))

class _LocatedFields:
    lineno: int
    col_offset: int
    end_lineno: int | None

class _BlockFields(_LocatedFields):
    body: list[ast.stmt]

class _NamedBlockFields(_BlockFields):
    name: str

class FunctionDefinition(ForeignFamily, ast.AST, _NamedBlockFields):
    members = (ast.FunctionDef, ast.AsyncFunctionDef)
    args: ast.arguments
    decorator_list: list[ast.expr]

class StatementBlock(ForeignFamily, _BlockFields):
    members = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)

class CallExpression(ForeignFamily):
    members = (ast.Call,)
    func: ast.expr
    args: list[ast.expr]
    keywords: list[ast.keyword]
    lineno: int

class ElementComprehension(ForeignFamily):
    members = (ast.ListComp, ast.SetComp, ast.GeneratorExp)
    elt: ast.expr
    generators: list[ast.comprehension]

class EagerComprehension(ForeignFamily):
    members = (ast.ListComp, ast.SetComp, ast.DictComp)

class DeleteStatement(ForeignFamily, _LocatedFields):
    members = (ast.Delete,)
    targets: list[ast.expr]

class ClassDefinition(ForeignFamily, _NamedBlockFields):
    members = (ast.ClassDef,)
    bases: list[ast.expr]
    keywords: list[ast.keyword]
    decorator_list: list[ast.expr]

class ElementDisplay(ForeignFamily):
    members: ClassVar[tuple[type[ast.expr], ...]] = (ast.List, ast.Tuple, ast.Set)
    elts: list[ast.expr]

class IfStatement(ForeignFamily, _BlockFields):
    members = (ast.If,)
    test: ast.expr
    orelse: list[ast.stmt]

class ConditionalBlock(ForeignFamily, _BlockFields):
    members = (ast.If, ast.While)
    test: ast.expr
    orelse: list[ast.stmt]

class ConditionalExpression(ForeignFamily):
    members = (ast.IfExp,)
    test: ast.expr
    body: ast.expr
    orelse: ast.expr

class MatchCase(ForeignFamily):
    members = (ast.match_case,)
    body: list[ast.stmt]

class ImportStatement(ForeignFamily, _LocatedFields):
    members = (ast.Import,)
    names: list[ast.alias]

class Expression(ForeignFamily):
    members = (ast.expr,)

class NameExpression(ForeignFamily, _LocatedFields):
    members = (ast.Name,)
    id: str

class NestedScope(ForeignFamily):
    members = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)

class ReturnStatement(ForeignFamily):
    members = (ast.Return,)
    value: ast.expr | None

class BooleanOperation(ForeignFamily):
    members = (ast.BoolOp,)
    op: ast.boolop
    values: list[ast.expr]

class StarredArgument(ForeignFamily):
    members = (ast.Starred,)

class AttributeAccess(ForeignFamily):
    members = (ast.Attribute,)
    value: ast.expr
    attr: str

class ImportFromStatement(ForeignFamily):
    members = (ast.ImportFrom,)
    module: str | None
    names: list[ast.alias]
    level: int
    lineno: int

class Statement(ForeignFamily, _LocatedFields):
    members = (ast.stmt,)

class NonlocalStatement(ForeignFamily, _LocatedFields):
    members = (ast.Nonlocal,)
    names: list[str]

class NameRead(ForeignFamily):
    members = (ast.Load,)

class AnnotatedAssignment(ForeignFamily, _LocatedFields):
    members = (ast.AnnAssign,)
    target: ast.expr
    annotation: ast.expr
    value: ast.expr | None

class AssignmentStatement(ForeignAdapter):
    __registry_key__ = 'adapts'
    @property
    @abstractmethod
    def targets(self) -> tuple[ast.expr, ...]: pass
    value = AliasProperty[ast.expr | None]('node.value')
    @property
    def values(self) -> tuple[ast.expr, ...]: return tuple((child for child in (self.value,) if child is not None))
    annotation = ConstantProperty[ast.expr | None](None)
    @property
    def annotations(self) -> tuple[ast.expr, ...]: return tuple((value for value in (self.annotation,) if value is not None))
    @property
    def single_name(self) -> str | None:
        match self.targets:
            case [target]: return ExpressionReference.decoded(target).identifier
            case _: return None
    def bind_target_name(self): return None if self.annotation is not None or self.single_name is None else (self.single_name, self.value)

class AssignStatement(AssignmentStatement):
    adapts = ast.Assign
    @property
    def targets(self) -> tuple[ast.expr, ...]: return tuple(self.node.targets)

class AnnAssignStatement(AssignmentStatement):
    adapts = ast.AnnAssign
    @property
    def targets(self) -> tuple[ast.expr, ...]: return (self.node.target,)
    annotation = AliasProperty[ast.expr | None]('node.annotation')

class LoopIteration(ForeignAdapter):
    __registry_key__ = 'adapts'
    target = AliasProperty[ast.expr]('node.target')
    iterable = AliasProperty[ast.expr]('node.iter')
    @abstractmethod
    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]: pass

class StatementLoop(LoopIteration):
    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]: return (*self.node.body, *self.node.orelse)

class ForLoop(StatementLoop):
    adapts = ast.For

class AsyncForLoop(StatementLoop):
    adapts = ast.AsyncFor

class ComprehensionGenerator(LoopIteration):
    adapts = ast.comprehension
    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]: return (parents[self.node],)
