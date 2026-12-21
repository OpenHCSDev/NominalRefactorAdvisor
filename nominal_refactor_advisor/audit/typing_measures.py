"""Measures read through the module's own typing bindings: raw string subscripts, written
``typing.Any`` and names imported only for the type checker."""
from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import typing
import types
from dataclasses import dataclass
from typing import Annotated

import typing_extensions
from metaclass_registry.mro_dispatch import MroDispatch, handles

from nominal_refactor_advisor.audit.measures import Headline, WholeModule
from nominal_refactor_advisor.audit.project import Project
from nominal_refactor_advisor.audit.gate import (
    LocatedSource,
    OccurrenceMeasure,
    PerFileMeasure,
)

class Untyped:
    """What a name stands for when it is bound to no typing declaration; TypingImports.declares
    answers no for it, as for every other value the typing modules do not declare."""


class TypingImports(MroDispatch):
    """Resolve unshadowed module imports from the actual stdlib declarations.

    This bounded syntactic measure never executes inspected source. Nested
    bindings conservatively disqualify a name rather than inferring its flow.
    """

    typing_modules: typing.ClassVar[dict[str, types.ModuleType]] = {
        module.__name__: module for module in (typing, typing_extensions)
    }

    def __init__(self, declarations: set[ast.AST]) -> None:
        self.declarations = declarations
        self.values: dict[str, object] = {}
        self.shadowed: set[str] = set()

    def bind(self, node: ast.AST, name: str, value: object) -> None:
        if node not in self.declarations or name in self.values:
            self.shadowed.add(name)
        self.values[name] = value

    @handles(ast.Import)
    def modules(self, node: ast.Import) -> None:
        for item in node.names:
            self.bind(
                node,
                item.asname or item.name.split(".")[0],
                self.typing_modules.get(item.name, Untyped),
            )

    @handles(ast.ImportFrom)
    def members(self, node: ast.ImportFrom) -> None:
        match node:
            case ast.ImportFrom(level=0, module=str(name)) if name in self.typing_modules:
                namespace = vars(self.typing_modules[name])
            case _:
                namespace = {}
        for item in node.names:
            self.bind(node, item.asname or item.name, namespace.get(item.name, Untyped))

    @handles(ast.Name)
    def assignment(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.shadowed.add(node.id)

    @handles(ast.Attribute)
    def mutation(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            for descendant in ast.walk(node.value):
                if isinstance(descendant, ast.Name):
                    self.shadowed.add(descendant.id)

    @handles(ast.arg)
    def parameter(self, node: ast.arg) -> None:
        self.shadowed.add(node.arg)

    @handles(ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    def named_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.shadowed.add(node.name)

    @handles(ast.ExceptHandler)
    def exception_binding(self, node: ast.ExceptHandler) -> None:
        match node:
            case ast.ExceptHandler(name=str(name)):
                self.shadowed.add(name)

    @handles(ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)
    def type_parameter(self, node: ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple) -> None:
        self.shadowed.add(node.name)

    @classmethod
    def declares(cls, value: object) -> bool:
        """Whether a bound value is one of the typing modules or a member they declare."""
        return any(
            value is module or any(value is member for member in vars(module).values())
            for module in cls.typing_modules.values()
        )

    @classmethod
    def of(cls, tree: ast.Module) -> dict[str, object]:
        imports = cls(set(tree.body))
        for node in ast.walk(tree):
            imports.dispatch_sync(node)
        if "*" in imports.values:
            return {}  # A star import can replace any otherwise known binding.
        return {
            name: value for name, value in imports.values.items() if name not in imports.shadowed
        }

    @classmethod
    def at_any_depth(cls, tree: ast.Module) -> dict[str, object]:
        """Every name an import binds to ``typing``, wherever the import is written.

        For a measure that counts uses of a typing name: skipping an import inside
        ``if TYPE_CHECKING:`` or a function body would hide the uses it enables.
        """
        imports = cls(set(ast.walk(tree)))
        for node in ast.walk(tree):
            imports.dispatch_sync(node)
        return {name: value for name, value in imports.values.items() if cls.declares(value)}


class TypingReference(MroDispatch):
    """One AST expression's resolved imported declaration, never evaluated code."""

    def __init__(self, imports: dict[str, object]) -> None:
        self.imports = imports
        self.value: object = Untyped

    @property
    def is_type_checking(self) -> bool:
        """``typing.TYPE_CHECKING`` is the one typing declaration whose value is False."""
        return self.value is typing.TYPE_CHECKING

    @handles(ast.Name)
    def name(self, node: ast.Name) -> None:
        self.value = self.imports.get(node.id, Untyped)

    @handles(ast.Attribute)
    def member(self, node: ast.Attribute) -> None:
        parent = TypingReference(self.imports)
        parent.dispatch_sync(node.value)
        for module in TypingImports.typing_modules.values():
            if parent.value is module:
                self.value = vars(module).get(node.attr, Untyped)

    def raw_access_count(self) -> int:
        """Typing declarations contribute no raw-record operation; unknowns do."""
        return int(not TypingImports.declares(self.value))


type Enclosing = tuple[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, ...]


class StringSubscript(WholeModule, OccurrenceMeasure, Headline):
    """A container read by a literal string key, ``x["key"]``. A subscript of a typing form,
    such as ``Literal["a"]``, is a type, not a read: the module's typing bindings decide which,
    so the census reads the whole module too."""

    weight = 1

    @classmethod
    def module_lines(cls, tree: ast.Module) -> list[int]:
        imports = TypingImports.of(tree)
        found = []
        for node in ast.walk(tree):
            match node:
                case ast.Subscript(value=container, slice=ast.Constant(value=str())):
                    reference = TypingReference(imports)
                    reference.dispatch_sync(container)
                    found.extend([cls.position.lines(node).start] * reference.raw_access_count())
        return found

    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]:
        return cls.module_lines(cls.tree(source, filename))

    @classmethod
    def module_occurrences(cls, module: ast.Module) -> int:
        return len(cls.module_lines(module))


class AnyReference(TypingReference):
    """A reference AnyName asks one question of: does it resolve to ``typing.Any``."""

    @property
    def is_any(self) -> bool:
        return self.value is typing.Any


class AnyInTypeExpression(MroDispatch):
    """Count ``typing.Any`` in one type expression without evaluating it.

    Only type-forming syntax is followed: a subscript, a union, a member list
    and, in an annotation, a quoted forward reference. A call or a comparison
    is a runtime value, so ``annotation is Any`` in introspection code is not a use.
    """

    def __init__(self, imports: dict[str, object], quoted: bool) -> None:
        self.imports = imports
        self.quoted = quoted
        self.references: list[ast.expr] = []

    @property
    def found(self) -> int:
        return len(self.references)

    def resolved(self, node: ast.AST) -> object:
        reference = TypingReference(self.imports)
        reference.dispatch_sync(node)
        return reference.value

    @handles(ast.Name, ast.Attribute)
    def reference(self, node: ast.expr) -> None:
        reference = AnyReference(self.imports)
        reference.dispatch_sync(node)
        if reference.is_any:
            self.references.append(node)

    @handles(ast.Subscript)
    def parameterised(self, node: ast.Subscript) -> None:
        origin = self.resolved(node.value)
        members = [node.slice]
        if origin is typing.Literal:
            members = []  # Literal members are values, not types.
        if origin is Annotated:
            match node.slice:  # The rest is metadata.
                case ast.Tuple(elts=[declared, *_]):
                    members = [declared]
        for member in members:
            self.dispatch_sync(member)

    @handles(ast.Tuple, ast.List)
    def members(self, node: ast.Tuple | ast.List) -> None:
        for member in node.elts:
            self.dispatch_sync(member)

    @handles(ast.BinOp)
    def union(self, node: ast.BinOp) -> None:
        self.dispatch_sync(node.left)
        self.dispatch_sync(node.right)

    @handles(ast.Constant)
    def forward_reference(self, node: ast.Constant) -> None:
        if not self.quoted or not isinstance(node.value, str):
            return
        try:
            quoted = ast.parse(node.value.strip(), mode="eval")
        except (SyntaxError, ValueError):
            return
        self.dispatch_sync(quoted.body)


AnyUse = declare_record('AnyUse', [('line', 'int'), ('site', 'str'), ('owner', 'str')])


class DeclaredTypeSites(MroDispatch):
    """Written Any references, with declaration-owned quoted type parsing."""

    def __init__(self, imports: dict[str, object]) -> None:
        self.imports = imports
        self.uses: list[AnyUse] = []
        self.counted: set[ast.AST] = set()

    def read(self, tree: ast.Module) -> None:
        pending: list[tuple[ast.AST, Enclosing]] = [(tree, ())]
        while pending:
            node, scope = pending.pop()
            self.dispatch_sync(node, scope)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                scope = (*scope, node)
            pending.extend((child, scope) for child in ast.iter_child_nodes(node))

    def declare(self, site: str, expression: ast.expr | None, scope: Enclosing,
                quoted: bool = True) -> None:
        if expression is None:
            return
        counted = AnyInTypeExpression(self.imports, quoted)
        counted.dispatch_sync(expression)
        owner = ".".join(enclosing.name for enclosing in scope)
        self.counted.update(counted.references)
        self.uses.extend([AnyUse(expression.lineno, site, owner)] * counted.found)

    @handles(ast.Name, ast.Attribute)
    def reference(self, node: ast.Name | ast.Attribute, scope: Enclosing) -> None:
        if not isinstance(node.ctx, ast.Load) or node in self.counted:
            return
        reference = AnyReference(self.imports)
        reference.dispatch_sync(node)
        if reference.is_any:
            self.counted.add(node)
            owner = ".".join(enclosing.name for enclosing in scope)
            self.uses.append(AnyUse(node.lineno, "reference", owner))

    @staticmethod
    def record_class(owner: ast.ClassDef) -> bool:
        """Whether the class's annotations are its fields."""
        def last_name(expression: ast.AST) -> str:
            match expression:
                case ast.Call(func=called):
                    expression = called
            return ast.unparse(expression).rpartition(".")[2]
        decorators = {last_name(decorator) for decorator in owner.decorator_list}
        bases = {last_name(base) for base in owner.bases}
        return "dataclass" in decorators or bool(bases & {"NamedTuple", "TypedDict"})

    def assignment_site(self, scope: Enclosing) -> str:
        match scope:
            case (*_, ast.ClassDef() as owner):
                return "dataclass field" if self.record_class(owner) else "class attribute"
        return "variable"

    @handles(ast.arg)
    def parameter(self, node: ast.arg, scope: Enclosing) -> None:
        self.declare("parameter", node.annotation, scope)

    @handles(ast.FunctionDef, ast.AsyncFunctionDef)
    def result(self, node, scope: Enclosing) -> None:
        self.declare("return", node.returns, (*scope, node))

    @handles(ast.AnnAssign)
    def annotated(self, node: ast.AnnAssign, scope: Enclosing) -> None:
        self.declare(self.assignment_site(scope), node.annotation, scope)
        alias = AnyInTypeExpression(self.imports, quoted=True).resolved(node.annotation)
        if alias is typing.TypeAlias:
            self.declare("alias", node.value, scope)

    @handles(ast.Assign)
    def alias(self, node: ast.Assign, scope: Enclosing) -> None:
        # ``Payload = dict[str, Any]`` names a type. A bare member list such as
        # ``(Any, object)`` is a runtime collection, and runtime strings are not
        # forward references.
        if not isinstance(node.value, (ast.Tuple, ast.List)):
            self.declare("alias", node.value, scope, quoted=False)

    @handles(ast.TypeAlias)
    def alias_statement(self, node: ast.TypeAlias, scope: Enclosing) -> None:
        self.declare("alias", node.value, scope)


class AnyName(PerFileMeasure, LocatedSource):
    """Every written Any, including quoted declarations and loaded runtime references."""

    @classmethod
    def uses(cls, source: bytes, filename: str) -> tuple[AnyUse, ...]:
        tree = cls.tree(source, filename)
        sites = DeclaredTypeSites(TypingImports.at_any_depth(tree))
        sites.read(tree)
        return tuple(sorted(sites.uses, key=lambda use: (use.line, use.site, use.owner)))

    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]:
        return [use.line for use in cls.uses(source, filename)]


class TypeCheckingImport(PerFileMeasure, LocatedSource):
    """Names imported only while a type checker reads the module: under ``if TYPE_CHECKING:``,
    or in the ``else`` of ``if not TYPE_CHECKING:``. Such a name exists for the checker and not
    at runtime, so the module's real dependency is hidden from every reader that runs it; the
    usual cause is an import cycle the module structure should remove.

    The guard is resolved through the module's own typing bindings (``TYPE_CHECKING``,
    ``typing.TYPE_CHECKING`` and any alias of either), never by spelling. Every guarded name
    counts, a stub-only module such as typeshed's ``_typeshed`` included: the count is the
    source's alone, never the installed packages', and a name that needs the guard is still a
    dependency hidden from the running module. Each guarded name counts once at its import's
    line; growth is refused per file, and the existing guarded imports are measured, not
    remediated."""

    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]:
        tree = cls.tree(source, filename)
        imports = TypingImports.at_any_depth(tree)
        guarded: dict[int, ast.Import | ast.ImportFrom] = {}
        for node in ast.walk(tree):
            match node:
                case ast.If(test=test, body=body, orelse=orelse):
                    for statement in cls.checker_branch(test, body, orelse, imports):
                        guarded.update((id(inner), inner) for inner in ast.walk(statement)
                                       if isinstance(inner, (ast.Import, ast.ImportFrom)))
        return sorted(statement.lineno for statement in guarded.values()
                      for _ in statement.names)

    @classmethod
    def checker_branch(cls, test: ast.expr, body: list[ast.stmt], orelse: list[ast.stmt],
                       imports: dict[str, object]) -> list[ast.stmt]:
        """The statements of an ``if`` that only a type checker reads."""
        match test:
            case ast.UnaryOp(op=ast.Not(), operand=operand) if cls.type_checking(operand, imports):
                return orelse
        return body if cls.type_checking(test, imports) else []

    @staticmethod
    def type_checking(test: ast.expr, imports: dict[str, object]) -> bool:
        match test:
            case ast.Name() | ast.Attribute():
                reference = TypingReference(imports)
                reference.dispatch_sync(test)
                return reference.is_type_checking
        return False
