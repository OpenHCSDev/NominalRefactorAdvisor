"""Declared families of foreign classes that are tested together."""

from __future__ import annotations

import ast
from abc import ABCMeta, abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import ClassVar, Self, cast

from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.declared_family import DeclaredFamily, ForeignAdapter


class LiteralSequence(ForeignAdapter):
    """An expression read as a tuple, list or set literal: its elements, and whether
    every one is a string; any other expression has neither."""

    __registry_key__ = "adapts"

    @classmethod
    def decoded(cls, node: object) -> LiteralSequence:
        """Total: `_OpaqueSequence` adapts `object`."""

        return cast(LiteralSequence, super().decoded(node))

    @property
    def elements(self) -> tuple[ast.expr, ...] | None:
        """The literal's elements; any other expression has none."""

        return None

    @property
    def tuple_elements(self) -> tuple[ast.expr, ...] | None:
        """The elements only when this literal constructs a tuple."""

        return None

    def holds(self, element: object) -> bool:
        """Whether `element` is one of the literal's own elements."""

        return False

    @property
    def literals(self) -> tuple[ast.Constant, ...] | None:
        """Every element when all are string constants, else None."""

        elements = self.elements
        if elements is None:
            return None
        literals: list[ast.Constant] = []
        for node in elements:
            match node:
                case ast.Constant(value=str()):
                    literals.append(node)
                case _:
                    return None
        return tuple(literals)


class _SequenceDisplay(LiteralSequence):
    """A tuple, list or set written out element by element."""

    node: ast.Tuple | ast.List | ast.Set

    @property
    def elements(self) -> tuple[ast.expr, ...]:
        return tuple(self.node.elts)

    def holds(self, element: object) -> bool:
        return any(own is element for own in self.node.elts)


class _TupleSequence(_SequenceDisplay):
    adapts = ast.Tuple

    @property
    def tuple_elements(self) -> tuple[ast.expr, ...]:
        return self.elements


class _ListSequence(_SequenceDisplay):
    adapts = ast.List


class _SetSequence(_SequenceDisplay):
    adapts = ast.Set


class _OpaqueSequence(LiteralSequence):
    adapts = object


class ForeignFamilyMeta(ABCMeta):
    """Registers declared members once the ABC machinery exists for the family.

    `__init_subclass__` runs before `ABCMeta` creates the family's registry, so
    a registration made there lands on the parent family's registry instead.
    """

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object]):
        super().__init__(name, bases, namespace)
        for member in namespace.get("members", ()):
            cls.register(member)


class ForeignFamily(DeclaredFamily, metaclass=ForeignFamilyMeta):
    """Foreign classes that answer one question together, tested once.

    Members declared in a family's own body become virtual subclasses, so ``isinstance`` on the family is the
    single type test and every other site derives from it through ``within``.
    There is deliberately no ``holds`` or ``is_member`` predicate: a predicate
    would turn each if-chain site into a rename; sites are folded later instead.
    """

    declaration_marker = "members"
    members: ClassVar[tuple[type, ...]]

    @classmethod
    def member_names(cls) -> frozenset[str]:
        """Qualified names of the classes this family answers for."""

        return frozenset(
            f"{member.__module__}.{member.__qualname__}" for member in cls.members
        )

    @classmethod
    def within(cls, nodes: Iterable[object]) -> Iterator[Self]:
        """Lazily keep the members of this family, in order; the one `isinstance`."""

        return (node for node in nodes if isinstance(node, cls))


class _LocatedFields:
    """Where a statement starts and ends."""

    lineno: int
    col_offset: int
    end_lineno: int | None


class _BlockFields(_LocatedFields):
    """A statement holding a block of statements."""

    body: list[ast.stmt]


class _NamedBlockFields(_BlockFields):
    """A statement that names what its block declares."""

    name: str


class FunctionDefinition(ForeignFamily, ast.AST, _NamedBlockFields):
    """A def or async def statement.

    Both members store these fields; the family declares the ones its sites read.
    """

    members = (ast.FunctionDef, ast.AsyncFunctionDef)

    args: ast.arguments
    decorator_list: list[ast.expr]



class StatementBlock(ForeignFamily, _BlockFields):
    """A module, class or function: a block whose first string statement is its
    docstring."""

    members = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


class CallExpression(ForeignFamily):
    """A call."""

    members = (ast.Call,)

    func: ast.expr
    args: list[ast.expr]
    keywords: list[ast.keyword]
    lineno: int


class ElementComprehension(ForeignFamily):
    """A comprehension yielding one element per item: list, set or generator."""

    members = (ast.ListComp, ast.SetComp, ast.GeneratorExp)

    elt: ast.expr
    generators: list[ast.comprehension]


class EagerComprehension(ForeignFamily):
    """A list, set or dict comprehension: a scope of its own that runs where it is
    written, so the names it reads hold the values they have there."""

    members = (ast.ListComp, ast.SetComp, ast.DictComp)


class DeleteStatement(ForeignFamily, _LocatedFields):
    """`del target, ...`."""

    members = (ast.Delete,)

    targets: list[ast.expr]


class ClassDefinition(ForeignFamily, _NamedBlockFields):
    """A class statement."""

    members = (ast.ClassDef,)

    bases: list[ast.expr]
    keywords: list[ast.keyword]
    decorator_list: list[ast.expr]


class ElementDisplay(ForeignFamily):
    """A list, tuple or set display: its elements, in order."""

    members: ClassVar[tuple[type[ast.expr], ...]] = (ast.List, ast.Tuple, ast.Set)

    elts: list[ast.expr]


class IfStatement(ForeignFamily, _BlockFields):
    """An `if` statement: its test, its body and its else branch."""

    members = (ast.If,)

    test: ast.expr
    orelse: list[ast.stmt]


class ConditionalBlock(ForeignFamily, _BlockFields):
    """An `if` or `while`: a test choosing between its body and its else branch."""

    members = (ast.If, ast.While)

    test: ast.expr
    orelse: list[ast.stmt]


class ConditionalExpression(ForeignFamily):
    """`body if test else orelse`."""

    members = (ast.IfExp,)

    test: ast.expr
    body: ast.expr
    orelse: ast.expr


class MatchCase(ForeignFamily):
    """One `case` of a `match`: its pattern, guard and body."""

    members = (ast.match_case,)

    body: list[ast.stmt]


class ImportStatement(ForeignFamily, _LocatedFields):
    """`import a.b as c`."""

    members = (ast.Import,)

    names: list[ast.alias]


class Expression(ForeignFamily):
    """An expression node: what an optional child slot (`return`'s value, an annotation)
    holds when it holds anything."""

    members = (ast.expr,)


class NameExpression(ForeignFamily, _LocatedFields):
    """A bare name, read or bound."""

    members = (ast.Name,)

    id: str


class NestedScope(ForeignFamily):
    """A function, class or lambda: a scope of its own, whose names and `return`s are not
    its enclosing block's."""

    members = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)


class ReturnStatement(ForeignFamily):
    """`return value`, or a bare `return`."""

    members = (ast.Return,)

    value: ast.expr | None


class BooleanOperation(ForeignFamily):
    """`a and b`, `a or b`: one operator over two or more operands."""

    members = (ast.BoolOp,)

    op: ast.boolop
    values: list[ast.expr]


class StarredArgument(ForeignFamily):
    """A `*args` splat among positional arguments."""

    members = (ast.Starred,)


class AttributeAccess(ForeignFamily):
    """`owner.attribute`."""

    members = (ast.Attribute,)

    value: ast.expr
    attr: str


class ImportFromStatement(ForeignFamily):
    """`from module import names`."""

    members = (ast.ImportFrom,)

    module: str | None
    names: list[ast.alias]
    level: int
    lineno: int


class Statement(ForeignFamily, _LocatedFields):
    """Any statement node."""

    members = (ast.stmt,)


class NonlocalStatement(ForeignFamily, _LocatedFields):
    """`nonlocal names`: locals of an enclosing function this one rebinds."""

    members = (ast.Nonlocal,)

    names: list[str]


class NameRead(ForeignFamily):
    """The context of a name that is read, rather than bound or deleted."""

    members = (ast.Load,)


class AnnotatedAssignment(ForeignFamily, _LocatedFields):
    """`target: annotation` with or without a value."""

    members = (ast.AnnAssign,)

    target: ast.expr
    annotation: ast.expr
    value: ast.expr | None

class AssignmentStatement(ForeignAdapter):
    """An assignment statement: what it binds, to which value, under which annotation."""

    __registry_key__ = "adapts"

    @property
    @abstractmethod
    def targets(self) -> tuple[ast.expr, ...]:
        """Every expression the statement binds."""

    @property
    def value(self) -> ast.expr | None:
        """The assigned expression, absent for a bare annotation."""

        return self.node.value

    @property
    def values(self) -> tuple[ast.expr, ...]:
        """The assigned expression, or none for a bare annotation."""

        return tuple(child for child in (self.value,) if child is not None)

    @property
    def annotation(self) -> ast.expr | None:
        """The declared annotation, absent unless the statement carries one."""

        return None

    @property
    def annotations(self) -> tuple[ast.expr, ...]:
        """Declared annotations, without making consumers inspect an optional field."""

        return tuple(value for value in (self.annotation,) if value is not None)

    @property
    def single_name(self) -> str | None:
        """The identifier when exactly one target is a bare name."""

        match self.targets:
            case (target,):
                return ExpressionReference.decoded(target).identifier
            case _:
                return None

    def bind_target_name(self):
        """Resolve the target name when the statement is an unannotated single-name assignment."""
        if self.annotation is not None or self.single_name is None:
            return None
        return (self.single_name, self.value)


class AssignStatement(AssignmentStatement):
    """``a = b = value``."""

    adapts = ast.Assign

    @property
    def targets(self) -> tuple[ast.expr, ...]:
        return tuple(self.node.targets)


class AnnAssignStatement(AssignmentStatement):
    """``target: annotation`` with or without a value."""

    adapts = ast.AnnAssign

    @property
    def targets(self) -> tuple[ast.expr, ...]:
        return (self.node.target,)

    @property
    def annotation(self) -> ast.expr | None:
        return self.node.annotation


class LoopIteration(ForeignAdapter):
    """A loop that binds a target to each item of an iterable: `for` (sync or async), or
    one generator of a comprehension."""

    __registry_key__ = "adapts"

    @property
    def target(self) -> ast.expr:
        return self.node.target

    @property
    def iterable(self) -> ast.expr:
        return self.node.iter

    @abstractmethod
    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
        """The nodes in which the target holds an item of the iterable."""


class StatementLoop(LoopIteration):
    """A `for` statement: the target holds in its body and its `else` branch."""

    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
        return (*self.node.body, *self.node.orelse)


class ForLoop(StatementLoop):
    """`for target in iterable:`."""

    adapts = ast.For


class AsyncForLoop(StatementLoop):
    """`async for target in iterable:`."""

    adapts = ast.AsyncFor


class ComprehensionGenerator(LoopIteration):
    """One `for target in iterable` clause of a comprehension: the target holds in the
    whole comprehension that owns it."""

    adapts = ast.comprehension

    def region(self, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
        return (parents[self.node],)
