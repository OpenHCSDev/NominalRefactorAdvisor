from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import cached_property
from typing import ClassVar, Self
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY, ScopeBindingCollector
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.taxonomy import AttributedStrEnum

class LexicalNameResolution(AttributedStrEnum):
    INTERNAL = ('internal', True)
    EXTERNAL = ('external', False)
    UNPROVED = ('unproved', None)
    _is_internal: bool | None
    @property
    def is_external_candidate(self) -> bool: return self._is_internal is not True
    def require_known(self, name: str) -> None:
        if self._is_internal is None: raise ValueError(f'Unproved class namespace binding for {name!r}')
    @classmethod
    def join(cls, resolutions: Iterable[LexicalNameResolution]) -> LexicalNameResolution: return next(iter(alternatives)) if len((alternatives := frozenset(resolutions))) == 1 else cls.UNPROVED

class LexicalScopeABC(ABC):
    node: ast.AST
    declarations: FunctionBindingProjection
    requires_class_namespace_visibility: ClassVar[bool] = False
    hides_enclosing_class_namespace: ClassVar[bool] = True
    records_variable_annotations: ClassVar[bool] = False
    def resolve_name(self, name: str, *, class_namespace_visible: bool) -> LexicalNameResolution | None: return LexicalNameResolution.EXTERNAL if name in self.declarations.global_names else self.local_resolution_for(name)
    @abstractmethod
    def local_resolution_for(self, name: str) -> LexicalNameResolution | None: raise NotImplementedError
    def augmented_read_resolution(self, resolution: LexicalNameResolution) -> LexicalNameResolution: return resolution
    execution_namespace = ConstantProperty(None)
    class_declaration = ConstantProperty[ast.ClassDef | None](None)

@dataclass(frozen=True)
class FunctionBindingProjection(LexicalScopeABC):
    node: ast.AST
    local_names: frozenset[str]
    global_names: frozenset[str]
    nonlocal_names: frozenset[str]
    @property
    def declarations(self): return self
    def local_resolution_for(self, name): return LexicalNameResolution.INTERNAL if name in self.local_names else None
    @classmethod
    def from_function(cls, node): return cls.from_nodes((node.body,) if isinstance(node, ast.Lambda) else node.body, LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node), node=node)
    @classmethod
    def from_comprehension(cls, node): return cls.from_nodes((generator.target for generator in node.generators), node=node)
    @classmethod
    def from_nodes(cls, nodes: Iterable[ast.AST], argument_names: Iterable[str]=(), *, node: ast.AST) -> Self:
        collector = ScopeBindingCollector()
        for statement in nodes: collector.visit(statement)
        return cls(node=node, local_names=frozenset(collector.bound_names.union(argument_names) - collector.global_names - collector.nonlocal_names), global_names=frozenset(collector.global_names), nonlocal_names=frozenset(collector.nonlocal_names))
class TypeParameterScope(FunctionBindingProjection):
    hides_enclosing_class_namespace = False
@dataclass(frozen=True)
class ModuleNamespaceScope(LexicalScopeABC):
    node: ast.Module
    records_variable_annotations = True
    @cached_property
    def declarations(self): return FunctionBindingProjection.from_nodes(self.node.body, node=self.node)
    def local_resolution_for(self, name): return None

@dataclass
class ClassNamespaceScope(LexicalScopeABC):
    node: ast.ClassDef
    bindings: dict[str, LexicalNameResolution] = field(default_factory=lambda: dict.fromkeys(('__module__', '__qualname__'), LexicalNameResolution.INTERNAL))
    unproved_execution_names: frozenset[str] = frozenset()
    requires_class_namespace_visibility = True
    records_variable_annotations = True
    @cached_property
    def declarations(self) -> FunctionBindingProjection: return FunctionBindingProjection.from_nodes(self.node.body, node=self.node)
    class_declaration = AliasProperty[ast.ClassDef]('node')
    @property
    def execution_namespace(self) -> ClassNamespaceScope: return self
    def augmented_read_resolution(self, resolution: LexicalNameResolution) -> LexicalNameResolution: return LexicalNameResolution.UNPROVED if resolution.is_external_candidate else resolution
    def local_resolution_for(self, name: str) -> LexicalNameResolution | None: return None if (resolution := self.resolution_for(name)) is LexicalNameResolution.EXTERNAL and name not in self.declarations.local_names else resolution
    def resolution_for(self, name: str) -> LexicalNameResolution: return LexicalNameResolution.UNPROVED if name in self.unproved_execution_names else self.bindings.get(name, LexicalNameResolution.EXTERNAL)
    def unproved_execution(self, names: Iterable[str]) -> _UnprovedExecutionGuard: return _UnprovedExecutionGuard(self, frozenset(names).intersection(self.declarations.local_names))
    def record(self, names: Iterable[str], resolution: LexicalNameResolution) -> None:
        for name in names:
            if name in self.declarations.local_names: self.bindings[name] = resolution
    def join(self, alternatives: Iterable[dict[str, LexicalNameResolution]]) -> None:
        snapshots = tuple(alternatives)
        self.bindings = {name: LexicalNameResolution.join((snapshot.get(name, LexicalNameResolution.EXTERNAL) for snapshot in snapshots)) for name in set().union(*snapshots)}
    def resolve_name(self, name: str, *, class_namespace_visible: bool) -> LexicalNameResolution | None: return None if not class_namespace_visible else LexicalNameResolution.EXTERNAL if name in self.declarations.global_names else self.local_resolution_for(name)

@dataclass(eq=False)
class LexicalScopeContext:
    scopes: list[LexicalScopeABC] = field(default_factory=list)
    def _resolve_name_binding(self, name: str) -> tuple[LexicalNameResolution, ast.AST | None]:
        class_namespace_visible = True
        for scope in reversed(self.scopes):
            if (resolution := scope.resolve_name(name, class_namespace_visible=class_namespace_visible)) is not None: return (resolution, scope.node if resolution is LexicalNameResolution.INTERNAL else None)
            class_namespace_visible &= not scope.hides_enclosing_class_namespace
        return (LexicalNameResolution.EXTERNAL, None)
    @property
    def _active_class_scope(self) -> ClassNamespaceScope | None: return self.scopes[-1].execution_namespace if self.scopes else None
    @property
    def owner_classes(self) -> tuple[ast.ClassDef, ...]: return tuple((node for scope in self.scopes if (node := scope.class_declaration) is not None))
    def _scope(self, scope: LexicalScopeABC) -> _LexicalScopeGuard: return _LexicalScopeGuard(self.scopes, scope)

class _UnprovedExecutionGuard:
    __slots__ = ('_scope', '_affected', '_previous')
    def __init__(self, scope: ClassNamespaceScope, affected: frozenset[str]) -> None:
        self._scope = scope
        self._affected = affected
        self._previous = scope.unproved_execution_names
    def __enter__(self) -> None: self._scope.unproved_execution_names = self._previous | self._affected
    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: object) -> None:
        self._scope.unproved_execution_names = self._previous
        self._scope.record(self._affected, LexicalNameResolution.UNPROVED)

class _LexicalScopeGuard:
    __slots__ = ('_scopes', '_scope')
    def __init__(self, scopes: list[LexicalScopeABC], scope: LexicalScopeABC) -> None:
        self._scopes = scopes
        self._scope = scope
    def __enter__(self) -> None: self._scopes.append(self._scope)
    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: object) -> None: self._scopes.pop()
