from __future__ import annotations
import ast
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, ClassVar, Self
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.declared_family import DeclaredFamily, ForeignAdapter
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty

class _SequenceDisplay:
    __slots__ = ('node',)
    def __init__(self, node: object) -> None: self.node = node
    @classmethod
    def decoded(cls, node: object) -> _SequenceDisplay: return cls(node)
    @property
    def elements(self) -> tuple[ast.expr, ...] | None: return tuple(self.node.elts) if isinstance(self.node, (ast.Tuple, ast.List, ast.Set)) else None
    @property
    def tuple_elements(self) -> tuple[ast.expr, ...] | None: return tuple(self.node.elts) if isinstance(self.node, ast.Tuple) else None
    def holds(self, element: object) -> bool: return isinstance(self.node, (ast.Tuple, ast.List, ast.Set)) and any((own is element for own in self.node.elts))
    @property
    def literals(self) -> tuple[ast.Constant, ...] | None:
        if (elements := self.elements) is None: return None
        literals: list[ast.Constant] = []
        for node in elements:
            match node:
                case ast.Constant(value=str()): literals.append(node)
                case _: return None
        return tuple(literals)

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

def ast_within(nodes: Iterable[object], kinds: type[ast.AST] | tuple[type[ast.AST], ...] | object) -> Iterator[Any]:
    return (node for node in nodes if isinstance(node, kinds))  # type: ignore[arg-type]

FunctionDefinition = ast.FunctionDef | ast.AsyncFunctionDef
StatementBlock = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef
ElementComprehension = ast.ListComp | ast.SetComp | ast.GeneratorExp
EagerComprehension = ast.ListComp | ast.SetComp | ast.DictComp
ElementDisplay = ast.List | ast.Tuple | ast.Set
ConditionalBlock = ast.If | ast.While
NestedScope = ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda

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
