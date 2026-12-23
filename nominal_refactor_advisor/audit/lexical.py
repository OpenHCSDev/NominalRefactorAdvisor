from __future__ import annotations
import ast
import builtins
import copy
import typing
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from functools import partial

type Scope = ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef

class ScopeNames:
    def __init__(self) -> None:
        self.found: dict[ast.AST, str] = {}
        self.opens: dict[ast.AST, str] = {}
        self.binds: dict[ast.AST, tuple[str, ...]] = {}
        self.declares: set[ast.AST] = set()

    @classmethod
    def of(cls, tree: ast.AST) -> ScopeNames:
        names = cls()
        names.opens[tree] = ''
        def scan(node: ast.AST, scope: str, lambdas: int) -> None:
            names.found[node] = scope
            match node:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    names.binds[node] = (node.name,)
                    names.declares.add(node)
                    inner = names.opens[node] = f'{scope}.{node.name}'
                    for child in ast.iter_child_nodes(node): scan(child, inner, lambdas)
                    return
                case ast.alias():
                    names.binds[node] = (node.asname or node.name.split('.')[0],)
                    names.declares.add(node)
                case ast.Name(ctx=ast.Store() | ast.Del()):
                    names.binds[node] = (node.id,)
                case ast.AnnAssign(target=ast.Name() as tgt):
                    names.declares.add(tgt)
                case ast.ExceptHandler() | ast.MatchAs() | ast.MatchStar():
                    names.binds[node] = (node.name,) if node.name else ()
                case ast.MatchMapping():
                    names.binds[node] = (node.rest,) if node.rest else ()
                case ast.TypeVar() | ast.ParamSpec() | ast.TypeVarTuple():
                    names.binds[node] = (node.name,)
                case ast.Global() | ast.Nonlocal():
                    names.binds[node] = tuple(node.names)
                case ast.arg():
                    names.binds[node] = () if lambdas else (node.arg,)
                case ast.Lambda():
                    lambdas += 1
            for child in ast.iter_child_nodes(node): scan(child, scope, lambdas)
        scan(tree, '', 0)
        return names

    @cached_property
    def scoped(self) -> dict[str, dict[str, list[ast.AST]]]:
        found: dict[str, dict[str, list[ast.AST]]] = {}
        for node, bound_names in self.binds.items():
            for name in bound_names: found.setdefault(self.found[node], {}).setdefault(name, []).append(node)
        return found

    def bindings(self, scope: str) -> dict[str, list[ast.AST]]: return self.scoped.get(scope, {})

@dataclass(frozen=True, kw_only=True)
class NominalProof(ABC):
    def same(self, other): return self._fn_same(self, other)
    _state: tuple[object, ...] = ()
    _fn_same: object = None
    _fn_matches: object = None
    _fn_keys: object = None
    def matches(self, key): return self._fn_matches(self, key)
    def keys(self): return self._fn_keys(self)
UnprovedIdentity = partial(NominalProof, _fn_same=lambda self, other: False, _fn_matches=lambda self, key: False, _fn_keys=lambda self: ())
def _provedidentity_same(self, other): return other.matches(self._state[0])
def _provedidentity_matches(self, key): return key == self._state[0]
def _provedidentity_keys(self): return (self._state[0],)
def ProvedIdentity(key: str) -> NominalProof: return NominalProof(_state=(key,), _fn_same=_provedidentity_same, _fn_matches=_provedidentity_matches, _fn_keys=_provedidentity_keys)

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

    def declarations(self, scope: ast.Module | ast.ClassDef, excluding: frozenset[ast.AST] = frozenset()) -> dict[str, tuple[ast.AST, ast.stmt]]:
        bindings = {name: kept for name, nodes in self.bindings(scope).items() if (kept := [node for node in nodes if node not in excluding])}
        if '*' in bindings: return {}
        owners = {child: statement for statement in scope.body for child in (statement, *ast.iter_child_nodes(statement))}
        return {name: (node, owners[node]) for name, (node, *others) in bindings.items() if not others and node in self.names.declares and node in owners}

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
            if name not in bound and name not in enclosing and name in vars(builtins): return f'builtins.{name}'
            unresolved.append(name)
            return name
        def rewrite(node: ast.AST) -> ast.AST:
            if isinstance(node, ast.Name): return ast.Name(id=owner(node.id))
            if isinstance(node, ast.Attribute):
                match ast.unparse(node).split('.'):
                    case [root, *attrs] if root.isidentifier() and all(map(str.isidentifier, attrs)): return ast.Name(id='.'.join((owner(root), *attrs)))
            for fname, val in ast.iter_fields(node):
                if isinstance(val, list): setattr(node, fname, [rewrite(x) if isinstance(x, ast.AST) else x for x in val])
                elif isinstance(val, ast.AST): setattr(node, fname, rewrite(val))
            return node
        rewritten = rewrite(copy.deepcopy(expression))
        return UnprovedIdentity() if unresolved else ProvedIdentity(ast.dump(rewritten))

@dataclass(frozen=True)
class DecoratorBinding:
    names: frozenset[str]

    @classmethod
    def of(cls, decorator: typing.Callable[..., object], module: ModuleScope, excluding: frozenset[ast.AST] = frozenset()) -> DecoratorBinding:
        return cls.named(decorator.__module__, decorator.__name__, module, excluding)

    @classmethod
    def named(cls, owner: str, name: str, module: ModuleScope, excluding: frozenset[ast.AST] = frozenset()) -> DecoratorBinding:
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

    def seen_from(self, module: ModuleScope, scope: Scope, excluding: frozenset[ast.AST] = frozenset()) -> DecoratorBinding:
        hidden = {name for name, nodes in module.bindings(scope).items() if any(node not in excluding for node in nodes)}
        return DecoratorBinding(frozenset(spelling for spelling in self.names if spelling.split('.')[0] not in hidden))

    def marks(self, decorator: ast.expr) -> bool: return ast.unparse(decorator) in self.names
