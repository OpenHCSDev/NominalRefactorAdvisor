"""Nominal lexical lookup and ordered class namespace control-flow state."""

from __future__ import annotations

import ast

from abc import ABC, abstractmethod
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from functools import cached_property
from typing import ClassVar, Self

from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ScopeBindingCollector,
)


class LexicalNameResolution(StrEnum):
    """Whether a read is owned locally, externally, or remains path-dependent."""

    INTERNAL = ("internal", True)
    EXTERNAL = ("external", False)
    UNPROVED = ("unproved", None)

    def __new__(
        cls,
        value: str,
        is_internal: bool | None,
    ) -> LexicalNameResolution:
        member = str.__new__(cls, value)
        member._value_ = value
        member._is_internal = is_internal
        return member

    @property
    def is_external_candidate(self) -> bool:
        return self._is_internal is not True

    def require_known(self, name: str) -> None:
        if self._is_internal is None:
            raise ValueError(f"Unproved class namespace binding for {name!r}")

    @classmethod
    def join(
        cls, resolutions: Iterable[LexicalNameResolution]
    ) -> LexicalNameResolution:
        alternatives = frozenset(resolutions)
        if len(alternatives) == 1:
            return next(iter(alternatives))
        return cls.UNPROVED


class LexicalScopeABC(ABC):
    """A scope owns whether and how it participates in lexical lookup."""

    node: ast.AST
    declarations: ScopeBindingProjection
    requires_class_namespace_visibility: ClassVar[bool] = False
    hides_enclosing_class_namespace: ClassVar[bool] = True
    records_variable_annotations: ClassVar[bool] = False

    def resolve_name(
        self,
        name: str,
        *,
        class_namespace_visible: bool,
    ) -> LexicalNameResolution | None:
        if name in self.declarations.global_names:
            return LexicalNameResolution.EXTERNAL
        return self.local_resolution_for(name)

    @abstractmethod
    def local_resolution_for(self, name: str) -> LexicalNameResolution | None:
        """Return an owned resolution, or continue through the enclosing scopes."""

        raise NotImplementedError

    def augmented_read_resolution(
        self, resolution: LexicalNameResolution
    ) -> LexicalNameResolution:
        """Resolve the read half of `name op= value`; its write targets the same owner."""

        return resolution

    @property
    def execution_namespace(self) -> ClassNamespaceScope | None:
        """Only class scopes change lookup ownership as statements execute."""

        return None

    @property
    def class_declaration(self) -> ast.ClassDef | None:
        """Return the class source owned by this frame, if it is a class scope."""

        return None


@dataclass(frozen=True)
class ScopeBindingProjection:
    """Compile-time name ownership shared by function and class scopes."""

    node: ast.AST
    local_names: frozenset[str]
    global_names: frozenset[str]
    nonlocal_names: frozenset[str]

    @classmethod
    def from_nodes(
        cls,
        nodes: Iterable[ast.AST],
        argument_names: Iterable[str] = (),
        *,
        node: ast.AST,
    ) -> Self:
        collector = ScopeBindingCollector()
        for statement in nodes:
            collector.visit(statement)
        local_names = collector.bound_names.union(argument_names)
        return cls(
            node=node,
            local_names=frozenset(
                local_names - collector.global_names - collector.nonlocal_names
            ),
            global_names=frozenset(collector.global_names),
            nonlocal_names=frozenset(collector.nonlocal_names),
        )


@dataclass(frozen=True)
class FunctionBindingProjection(ScopeBindingProjection, LexicalScopeABC):
    """Function lookup is governed by compile-time name ownership."""

    @property
    def declarations(self) -> ScopeBindingProjection:
        return self

    def local_resolution_for(self, name: str) -> LexicalNameResolution | None:
        return LexicalNameResolution.INTERNAL if name in self.local_names else None

    @classmethod
    def from_function(
        cls,
        node: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    ) -> FunctionBindingProjection:
        nodes = (node.body,) if isinstance(node, ast.Lambda) else node.body
        return cls.from_nodes(
            nodes, (LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(node)), node=node
        )

    @classmethod
    def from_comprehension(
        cls, node: ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp
    ) -> FunctionBindingProjection:
        """All generator targets belong to the comprehension's local frame."""
        return cls.from_nodes(
            (generator.target for generator in node.generators), node=node
        )


class TypeParameterScope(FunctionBindingProjection):
    """PEP 695 annotation scopes retain access to their enclosing class namespace."""

    hides_enclosing_class_namespace = False


@dataclass(frozen=True)
class ModuleNamespaceScope(LexicalScopeABC):
    """The actual module source frame; module binding proof stays external."""

    node: ast.Module
    records_variable_annotations = True

    @cached_property
    def declarations(self) -> ScopeBindingProjection:
        return ScopeBindingProjection.from_nodes(self.node.body, node=self.node)

    def local_resolution_for(self, name: str) -> LexicalNameResolution | None:
        return None


@dataclass
class ClassNamespaceScope(LexicalScopeABC):
    """One ordered class namespace; alternatives join without choosing a path."""

    node: ast.ClassDef
    bindings: dict[str, LexicalNameResolution] = field(
        default_factory=lambda: dict.fromkeys(
            ("__module__", "__qualname__"), LexicalNameResolution.INTERNAL
        )
    )
    unproved_execution_names: frozenset[str] = frozenset()
    requires_class_namespace_visibility = True
    records_variable_annotations = True

    @cached_property
    def declarations(self) -> ScopeBindingProjection:
        return ScopeBindingProjection.from_nodes(self.node.body, node=self.node)

    @property
    def class_declaration(self) -> ast.ClassDef:
        return self.node

    @property
    def execution_namespace(self) -> ClassNamespaceScope:
        return self

    def augmented_read_resolution(
        self, resolution: LexicalNameResolution
    ) -> LexicalNameResolution:
        # One token both reads the module and writes the class. A name
        # replacement cannot independently preserve those two owners.
        if resolution.is_external_candidate:
            return LexicalNameResolution.UNPROVED
        return resolution

    def local_resolution_for(self, name: str) -> LexicalNameResolution | None:
        resolution = self.resolution_for(name)
        if (
            resolution is LexicalNameResolution.EXTERNAL
            and name not in self.declarations.local_names
        ):
            return None
        return resolution

    def resolution_for(self, name: str) -> LexicalNameResolution:
        if name in self.unproved_execution_names:
            return LexicalNameResolution.UNPROVED
        return self.bindings.get(name, LexicalNameResolution.EXTERNAL)

    def unproved_execution(self, names: Iterable[str]) -> _UnprovedExecutionGuard:
        """Keep affected reads open while traversing an unproved execution region."""

        return _UnprovedExecutionGuard(
            self,
            frozenset(names).intersection(self.declarations.local_names),
        )

    def record(self, names: Iterable[str], resolution: LexicalNameResolution) -> None:
        for name in names:
            if name in self.declarations.local_names:
                self.bindings[name] = resolution

    def join(self, alternatives: Iterable[dict[str, LexicalNameResolution]]) -> None:
        snapshots = tuple(alternatives)
        self.bindings = {
            name: LexicalNameResolution.join(
                snapshot.get(name, LexicalNameResolution.EXTERNAL)
                for snapshot in snapshots
            )
            for name in set().union(*snapshots)
        }

    def resolve_name(
        self,
        name: str,
        *,
        class_namespace_visible: bool,
    ) -> LexicalNameResolution | None:
        if not class_namespace_visible:
            return None
        if name in self.declarations.global_names:
            return LexicalNameResolution.EXTERNAL
        return self.local_resolution_for(name)


@dataclass(eq=False)
class LexicalScopeContext:
    """Own lexical frames and derive class provenance from those same frames."""

    scopes: list[LexicalScopeABC] = field(default_factory=list)

    def _resolve_name(self, name: str) -> LexicalNameResolution:
        return self._resolve_name_binding(name)[0]

    def _resolve_name_binding(
        self, name: str,
    ) -> tuple[LexicalNameResolution, ast.AST | None]:
        """Return the decision and its determining frame from the same lookup."""
        class_namespace_visible = True
        for scope in reversed(self.scopes):
            resolution = scope.resolve_name(
                name, class_namespace_visible=class_namespace_visible
            )
            if resolution is not None:
                owner = scope.node if resolution is LexicalNameResolution.INTERNAL else None
                return resolution, owner
            class_namespace_visible &= not scope.hides_enclosing_class_namespace
        return LexicalNameResolution.EXTERNAL, None

    @property
    def _active_class_scope(self) -> ClassNamespaceScope | None:
        return self.scopes[-1].execution_namespace if self.scopes else None

    @property
    def owner_classes(self) -> tuple[ast.ClassDef, ...]:
        return tuple(
            node
            for scope in self.scopes
            if (node := scope.class_declaration) is not None
        )

    def _scope(self, scope: LexicalScopeABC) -> _LexicalScopeGuard:
        return _LexicalScopeGuard(self.scopes, scope)


class _UnprovedExecutionGuard:
    """Lightweight context manager avoiding generator allocation on scope entry."""

    __slots__ = ("_scope", "_affected", "_previous")

    def __init__(
        self,
        scope: ClassNamespaceScope,
        affected: frozenset[str],
    ) -> None:
        self._scope = scope
        self._affected = affected
        self._previous = scope.unproved_execution_names

    def __enter__(self) -> None:
        self._scope.unproved_execution_names = self._previous | self._affected

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self._scope.unproved_execution_names = self._previous
        self._scope.record(self._affected, LexicalNameResolution.UNPROVED)


class _LexicalScopeGuard:
    """Lightweight scope stack push/pop guard avoiding generator allocation."""

    __slots__ = ("_scopes", "_scope")

    def __init__(
        self,
        scopes: list[LexicalScopeABC],
        scope: LexicalScopeABC,
    ) -> None:
        self._scopes = scopes
        self._scope = scope

    def __enter__(self) -> None:
        self._scopes.append(self._scope)

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object,
    ) -> None:
        self._scopes.pop()
