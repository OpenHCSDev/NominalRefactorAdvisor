from __future__ import annotations
from dataclasses import dataclass
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import typing
import types
from typing import Annotated
import typing_extensions
from metaclass_registry.mro_dispatch import MroDispatch, handles
from nominal_refactor_advisor.audit.measures import Headline, WholeModule
from nominal_refactor_advisor.audit.project import Project
from nominal_refactor_advisor.audit.gate import LocatedSource, OccurrenceMeasure, PerFileMeasure

class Untyped: """What a name stands for when it is bound to no typing declaration; TypingImports.declares answers no for it, as for every other value the typing modules do not declare."""

class TypingImports(MroDispatch):
    typing_modules: typing.ClassVar[dict[str, types.ModuleType]] = {module.__name__: module for module in (typing, typing_extensions)}
    def __init__(self, declarations: set[ast.AST]) -> None:
        self.declarations = declarations
        self.values: dict[str, object] = {}
        self.shadowed: set[str] = set()
    def bind(self, node: ast.AST, name: str, value: object) -> None:
        if node not in self.declarations or name in self.values: self.shadowed.add(name)
        self.values[name] = value
    @handles(ast.Import)
    def modules(self, node: ast.Import) -> None:
        for item in node.names: self.bind(node, item.asname or item.name.split('.')[0], self.typing_modules.get(item.name, Untyped))
    @handles(ast.ImportFrom)
    def members(self, node: ast.ImportFrom) -> None:
        match node:
            case ast.ImportFrom(level=0, module=str(name)) if name in self.typing_modules: namespace = vars(self.typing_modules[name])
            case _: namespace = {}
        for item in node.names: self.bind(node, item.asname or item.name, namespace.get(item.name, Untyped))
    @handles(ast.Name)
    def assignment(self, node: ast.Name) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)): self.shadowed.add(node.id)
    @handles(ast.Attribute)
    def mutation(self, node: ast.Attribute) -> None:
        if isinstance(node.ctx, (ast.Store, ast.Del)): self.shadowed.update((descendant.id for descendant in ast.walk(node.value) if isinstance(descendant, ast.Name)))
    @handles(ast.arg)
    def parameter(self, node: ast.arg) -> None: self.shadowed.add(node.arg)
    @handles(ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    def named_binding(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None: self.shadowed.add(node.name)
    @handles(ast.ExceptHandler)
    def exception_binding(self, node: ast.ExceptHandler) -> None:
        match node:
            case ast.ExceptHandler(name=str(name)): self.shadowed.add(name)
    @handles(ast.TypeVar, ast.ParamSpec, ast.TypeVarTuple)
    def type_parameter(self, node: ast.TypeVar | ast.ParamSpec | ast.TypeVarTuple) -> None: self.shadowed.add(node.name)
    @classmethod
    def declares(cls, value: object) -> bool: return any((value is module or any((value is member for member in vars(module).values())) for module in cls.typing_modules.values()))
    @classmethod
    def of(cls, tree: ast.Module) -> dict[str, object]:
        imports = cls(set(tree.body))
        for node in ast.walk(tree): imports.dispatch_sync(node)
        return {} if '*' in imports.values else {name: value for name, value in imports.values.items() if name not in imports.shadowed}
    @classmethod
    def at_any_depth(cls, tree: ast.Module) -> dict[str, object]:
        imports = cls(set(ast.walk(tree)))
        for node in ast.walk(tree): imports.dispatch_sync(node)
        return {name: value for name, value in imports.values.items() if cls.declares(value)}

class TypingReference(MroDispatch):
    def __init__(self, imports: dict[str, object]) -> None:
        self.imports = imports
        self.value: object = Untyped
    @property
    def is_type_checking(self) -> bool: return self.value is typing.TYPE_CHECKING
    @handles(ast.Name)
    def name(self, node: ast.Name) -> None: self.value = self.imports.get(node.id, Untyped)
    @handles(ast.Attribute)
    def member(self, node: ast.Attribute) -> None:
        parent = TypingReference(self.imports)
        parent.dispatch_sync(node.value)
        for module in TypingImports.typing_modules.values():
            if parent.value is module: self.value = vars(module).get(node.attr, Untyped)
    def raw_access_count(self) -> int: return int(not TypingImports.declares(self.value))

type Enclosing = tuple[ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef, ...]

class StringSubscript(WholeModule, OccurrenceMeasure, Headline):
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
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]: return cls.module_lines(cls.tree(source, filename))
    @classmethod
    def module_occurrences(cls, module: ast.Module) -> int: return len(cls.module_lines(module))

AnyReference = declare_member('AnyReference', (TypingReference,), is_any=property(lambda self: self.value is typing.Any))

class AnyInTypeExpression(MroDispatch):
    def __init__(self, imports: dict[str, object], quoted: bool) -> None:
        self.imports = imports
        self.quoted = quoted
        self.references: list[ast.expr] = []
    @property
    def found(self) -> int: return len(self.references)
    def resolved(self, node: ast.AST) -> object:
        reference = TypingReference(self.imports)
        reference.dispatch_sync(node)
        return reference.value
    @handles(ast.Name, ast.Attribute)
    def reference(self, node: ast.expr) -> None:
        reference = AnyReference(self.imports)
        reference.dispatch_sync(node)
        if reference.is_any: self.references.append(node)
    @handles(ast.Subscript)
    def parameterised(self, node: ast.Subscript) -> None:
        origin = self.resolved(node.value)
        members = [] if origin is typing.Literal else [node.slice]
        if origin is Annotated:
            match node.slice:
                case ast.Tuple(elts=[declared, *_]): members = [declared]
        for member in members: self.dispatch_sync(member)
    @handles(ast.Tuple, ast.List)
    def members(self, node: ast.Tuple | ast.List) -> None:
        for member in node.elts: self.dispatch_sync(member)
    @handles(ast.BinOp)
    def union(self, node: ast.BinOp) -> None:
        self.dispatch_sync(node.left)
        self.dispatch_sync(node.right)
    @handles(ast.Constant)
    def forward_reference(self, node: ast.Constant) -> None:
        if not self.quoted or not isinstance(node.value, str): return
        try: quoted = ast.parse(node.value.strip(), mode='eval')
        except (SyntaxError, ValueError): return
        self.dispatch_sync(quoted.body)

AnyUse = declare_record('AnyUse', [('line', 'int'), ('site', 'str'), ('owner', 'str')])

class DeclaredTypeSites(MroDispatch):
    def __init__(self, imports: dict[str, object]) -> None:
        self.imports = imports
        self.uses: list[AnyUse] = []
        self.counted: set[ast.AST] = set()
    def read(self, tree: ast.Module) -> None:
        pending: list[tuple[ast.AST, Enclosing]] = [(tree, ())]
        while pending:
            node, scope = pending.pop()
            self.dispatch_sync(node, scope)
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)): scope = (*scope, node)
            pending.extend((child, scope) for child in ast.iter_child_nodes(node))
    def declare(self, site: str, expression: ast.expr | None, scope: Enclosing, quoted: bool=True) -> None:
        if expression is None: return
        counted = AnyInTypeExpression(self.imports, quoted)
        counted.dispatch_sync(expression)
        owner = '.'.join((enclosing.name for enclosing in scope))
        self.counted.update(counted.references)
        self.uses.extend([AnyUse(expression.lineno, site, owner)] * counted.found)
    @handles(ast.Name, ast.Attribute)
    def reference(self, node: ast.Name | ast.Attribute, scope: Enclosing) -> None:
        if not isinstance(node.ctx, ast.Load) or node in self.counted: return
        reference = AnyReference(self.imports)
        reference.dispatch_sync(node)
        if reference.is_any:
            self.counted.add(node)
            owner = ".".join(enclosing.name for enclosing in scope)
            self.uses.append(AnyUse(node.lineno, "reference", owner))
    @staticmethod
    def record_class(owner: ast.ClassDef) -> bool:
        def last_name(expression: ast.AST) -> str:
            match expression:
                case ast.Call(func=called): expression = called
            return ast.unparse(expression).rpartition('.')[2]
        return 'dataclass' in {last_name(decorator) for decorator in owner.decorator_list} or bool({last_name(base) for base in owner.bases} & {'NamedTuple', 'TypedDict'})
    def assignment_site(self, scope: Enclosing) -> str:
        match scope:
            case (*_, ast.ClassDef() as owner): return "dataclass field" if self.record_class(owner) else "class attribute"
        return "variable"
    @handles(ast.arg)
    def parameter(self, node: ast.arg, scope: Enclosing) -> None: self.declare("parameter", node.annotation, scope)
    @handles(ast.FunctionDef, ast.AsyncFunctionDef)
    def result(self, node, scope: Enclosing) -> None: self.declare("return", node.returns, (*scope, node))
    @handles(ast.AnnAssign)
    def annotated(self, node: ast.AnnAssign, scope: Enclosing) -> None:
        self.declare(self.assignment_site(scope), node.annotation, scope)
        if AnyInTypeExpression(self.imports, quoted=True).resolved(node.annotation) is typing.TypeAlias: self.declare('alias', node.value, scope)
    @handles(ast.Assign)
    def alias(self, node: ast.Assign, scope: Enclosing) -> None:
        # ``Payload = dict[str, Any]`` names a type. A bare member list such as
        # ``(Any, object)`` is a runtime collection, and runtime strings are not
        # forward references.
        if not isinstance(node.value, (ast.Tuple, ast.List)): self.declare("alias", node.value, scope, quoted=False)
    @handles(ast.TypeAlias)
    def alias_statement(self, node: ast.TypeAlias, scope: Enclosing) -> None: self.declare("alias", node.value, scope)

class AnyName(PerFileMeasure, LocatedSource):
    @classmethod
    def uses(cls, source: bytes, filename: str) -> tuple[AnyUse, ...]:
        tree = cls.tree(source, filename)
        sites = DeclaredTypeSites(TypingImports.at_any_depth(tree))
        sites.read(tree)
        return tuple(sorted(sites.uses, key=lambda use: (use.line, use.site, use.owner)))
    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]: return [use.line for use in cls.uses(source, filename)]

class TypeCheckingImport(PerFileMeasure, LocatedSource):
    @classmethod
    def lines(cls, repo: Project, source: bytes, filename: str) -> list[int]:
        tree = cls.tree(source, filename)
        imports = TypingImports.at_any_depth(tree)
        guarded: dict[int, ast.Import | ast.ImportFrom] = {}
        for node in ast.walk(tree):
            match node:
                case ast.If(test=test, body=body, orelse=orelse):
                    for statement in cls.checker_branch(test, body, orelse, imports): guarded.update(((id(inner), inner) for inner in ast.walk(statement) if isinstance(inner, (ast.Import, ast.ImportFrom))))
        return sorted((statement.lineno for statement in guarded.values() for _ in statement.names))
    @classmethod
    def checker_branch(cls, test: ast.expr, body: list[ast.stmt], orelse: list[ast.stmt], imports: dict[str, object]) -> list[ast.stmt]:
        match test:
            case ast.UnaryOp(op=ast.Not(), operand=operand) if cls.type_checking(operand, imports): return orelse
        return body if cls.type_checking(test, imports) else []
    @staticmethod
    def type_checking(test: ast.expr, imports: dict[str, object]) -> bool:
        match test:
            case ast.Name() | ast.Attribute():
                reference = TypingReference(imports)
                reference.dispatch_sync(test)
                return reference.is_type_checking
        return False
