from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import builtins
import copy
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
type Scope = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef

class ScopeNames(FunctionDefVisitorMixin, ast.NodeVisitor):
    def __init__(self) -> None:
        self.found: dict[ast.AST, str] = {}
        self.opens: dict[ast.AST, str] = {}
        self.scope = ''
        self.binds: dict[ast.AST, tuple[str, ...]] = {}
        self.declares: set[ast.AST] = set()
        self.lambdas = 0
    @classmethod
    def of(cls, tree: ast.AST) -> ScopeNames:
        names = cls()
        names.opens[tree] = ''
        names.visit(tree)
        return names
    @cached_property
    def scoped(self) -> dict[str, dict[str, list[ast.AST]]]:
        found: dict[str, dict[str, list[ast.AST]]] = {}
        for node, names in self.binds.items():
            for name in names: found.setdefault(self.found[node], {}).setdefault(name, []).append(node)
        return found
    def bindings(self, scope: str) -> dict[str, list[ast.AST]]: return self.scoped.get(scope, {})
    def generic_visit(self, node: ast.AST) -> None:
        self.found[node] = self.scope
        super().generic_visit(node)
    def visit_named(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> None:
        self.found[node] = outer = self.scope
        self.binds[node] = (node.name,)
        self.declares.add(node)
        self.scope = self.opens[node] = f'{outer}.{node.name}'
        super().generic_visit(node)
        self.scope = outer
    def visit_alias(self, node: ast.alias) -> None:
        self.binds[node] = (node.asname or node.name.split('.')[0],)
        self.declares.add(node)
        self.generic_visit(node)
    def visit_Name(self, node: ast.Name) -> None:
        match node.ctx:
            case ast.Store() | ast.Del(): self.binds[node] = (node.id,)
        self.generic_visit(node)
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        match node.target:
            case ast.Name(): self.declares.add(node.target)
        self.generic_visit(node)
    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self.binds[node] = (node.name,) if node.name else ()
        self.generic_visit(node)
    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self.binds[node] = (node.name,) if node.name else ()
        self.generic_visit(node)
    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self.binds[node] = (node.name,) if node.name else ()
        self.generic_visit(node)
    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self.binds[node] = (node.rest,) if node.rest else ()
        self.generic_visit(node)
    def visit_TypeVar(self, node: ast.TypeVar) -> None:
        self.binds[node] = (node.name,)
        self.generic_visit(node)
    def visit_ParamSpec(self, node: ast.ParamSpec) -> None:
        self.binds[node] = (node.name,)
        self.generic_visit(node)
    def visit_TypeVarTuple(self, node: ast.TypeVarTuple) -> None:
        self.binds[node] = (node.name,)
        self.generic_visit(node)
    def visit_Global(self, node: ast.Global) -> None:
        self.binds[node] = tuple(node.names)
        self.generic_visit(node)
    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.binds[node] = tuple(node.names)
        self.generic_visit(node)
    def visit_arg(self, node: ast.arg) -> None:
        self.binds[node] = () if self.lambdas else (node.arg,)
        self.generic_visit(node)
    def visit_Lambda(self, node: ast.Lambda) -> None:
        self.lambdas += 1
        self.generic_visit(node)
        self.lambdas -= 1
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None: self.visit_named(node)
    def visit_ClassDef(self, node: ast.ClassDef) -> None: self.visit_named(node)

NominalProof = declare_member('NominalProof', (ABC,), same=abstractmethod(lambda self, other: None), matches=abstractmethod(lambda self, key: None), keys=abstractmethod(lambda self: None))
UnprovedIdentity = declare_member('UnprovedIdentity', (NominalProof,), same=lambda self, other: False, matches=lambda self, key: False, keys=lambda self: ())
ProvedIdentity = declare_record('ProvedIdentity', [('key', 'str')], _bases=(NominalProof,), namespace={'same': lambda self, other: other.matches(self.key), 'matches': lambda self, key: key == self.key, 'keys': lambda self: (self.key,)})

@dataclass(frozen=True, eq=False)
class ModuleScope:
    tree: ast.Module
    path: str
    @cached_property
    def names(self) -> ScopeNames: return ScopeNames.of(self.tree)
    @cached_property
    def module(self) -> tuple[str, ...]: return parts[1:] if (parts := Path(self.path).with_suffix('').parts)[:1] == ('src',) else parts
    def scope(self, node: Scope) -> str: return self.names.opens[node]
    def bindings(self, scope: Scope) -> dict[str, list[ast.AST]]: return self.names.bindings(self.scope(scope))
    def declarations(self, scope: ast.Module | ast.ClassDef, excluding: frozenset[ast.AST]=frozenset()) -> dict[str, tuple[ast.AST, ast.stmt]]:
        bindings = {name: kept for name, nodes in self.bindings(scope).items() if (kept := [node for node in nodes if node not in excluding])}
        if '*' in bindings: return {}
        owners = {child: statement for statement in scope.body for child in (statement, *ast.iter_child_nodes(statement))}
        return {name: (node, owners[node]) for name, (node, *others) in bindings.items() if not others and node in self.names.declares and (node in owners)}
    @cached_property
    def declared(self) -> dict[str, tuple[ast.AST, ast.stmt]]: return self.declarations(self.tree)
    def identity(self, scope: Scope, expression: ast.expr) -> NominalProof:
        package = self.module[:-1]
        bound = self.bindings(self.tree)
        enclosing = self.bindings(scope)
        unresolved: list[str] = []
        def owner(name: str) -> str:
            match self.declared.get(name) if name not in enclosing else ():
                case [ast.alias(name=imported, asname=alias), ast.Import()]: return imported if alias else imported.split('.')[0]
                case [ast.alias(name=imported), ast.ImportFrom(module=source, level=level)]: return '.'.join((*(package[:len(package) - level + 1] if level else ()), *(source.split('.') if source else ()), imported))
                case [_, ast.ClassDef()]: return '.'.join((*self.module, name))
            if name not in bound and name not in enclosing and (name in vars(builtins)): return f'builtins.{name}'
            unresolved.append(name)
            return name
        class Owned(ast.NodeTransformer):
            def visit_Name(self, node: ast.Name) -> ast.Name: return ast.Name(id=owner(node.id))
            def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
                match ast.unparse(node).split('.'):
                    case [root, *attributes] if root.isidentifier() and all(map(str.isidentifier, attributes)): return ast.Name(id='.'.join((owner(root), *attributes)))
                return self.generic_visit(node)
        return UnprovedIdentity() if unresolved else ProvedIdentity(ast.dump(Owned().visit(copy.deepcopy(expression))))

@dataclass(frozen=True)
class DecoratorBinding:
    names: frozenset[str]
    @classmethod
    def of(cls, decorator: typing.Callable[..., object], module: ModuleScope, excluding: frozenset[ast.AST]=frozenset()) -> DecoratorBinding: return cls.named(decorator.__module__, decorator.__name__, module, excluding)
    @classmethod
    def named(cls, owner: str, name: str, module: ModuleScope, excluding: frozenset[ast.AST]=frozenset()) -> DecoratorBinding:
        package = module.module[:-1]
        names: set[str] = set()
        for bound, (declaration, statement) in (module.declarations(module.tree, excluding) if excluding else module.declared).items():
            match (statement, declaration):
                case [ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef(), _] if '.'.join(module.module) == owner and bound == name: names.add(name)
                case [ast.Import(), ast.alias(name=imported, asname=alias)] if imported == owner: names.add(f'{alias or imported}.{name}')
                case [ast.ImportFrom(module=source, level=level), ast.alias(name=imported)]:
                    base = package[:len(package) - level + 1] if level else ()
                    resolved = '.'.join((*base, source) if source else base)
                    if f'{resolved}.{imported}' == owner: names.add(f'{bound}.{name}')
                    if resolved == owner and imported == name: names.add(bound)
        return cls(frozenset(names))
    def seen_from(self, module: ModuleScope, scope: Scope, excluding: frozenset[ast.AST]=frozenset()) -> DecoratorBinding:
        hidden = {name for name, nodes in module.bindings(scope).items() if any((node not in excluding for node in nodes))}
        return DecoratorBinding(frozenset((spelling for spelling in self.names if spelling.split('.')[0] not in hidden)))
    def marks(self, decorator: ast.expr) -> bool: return ast.unparse(decorator) in self.names
