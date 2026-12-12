"""Keep compiler addresses separate from original files and module identities."""

from __future__ import annotations

from collections.abc import Container, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from types import MappingProxyType
from typing import TypeVar

StateT = TypeVar("StateT")
ValueT = TypeVar("ValueT")


@dataclass(frozen=True)
class CompilerNamespacePath:
    """One nominal module, its original file, and its compiler-only address."""

    module: str
    original: str
    address: str


class CompilerNamespaceDirectory(CompilerNamespacePath):
    """An original native namespace-package directory, never a source file."""


@dataclass(frozen=True)
class CompilerSourcePaths:
    """One path authority for canonical receiver queries and imported aliases.

    Canonical names come from the source model, not the available-provider set.
    Imported aliases retain their own names and addresses; they do not become
    additional canonical receiver states merely because their file is shared.
    """

    canonical_names: tuple[str, ...]
    namespaces: tuple[CompilerNamespacePath, ...]
    namespace_directories: tuple[CompilerNamespaceDirectory, ...] = ()

    def __post_init__(self) -> None:
        if len(self.by_module) != len(self.namespaces):
            raise ValueError("A compiler namespace has more than one path declaration")
        if len(self.original_by_address) != len(self.namespaces) + len(self.namespace_directories):
            raise ValueError("Distinct compiler namespaces share one compiler address")
        for name in self.canonical_names:
            if name not in self.by_module:
                raise ValueError(f"Canonical compiler namespace has no path: {name}")

    @cached_property
    def by_module(self) -> Mapping[str, CompilerNamespacePath]:
        return MappingProxyType({source.module: source for source in self.namespaces})

    @cached_property
    def original_by_address(self) -> Mapping[str, str]:
        return MappingProxyType(
            {source.address: source.original
             for source in (*self.namespaces, *self.namespace_directories)}
        )

    @cached_property
    def by_original(self) -> Mapping[str, tuple[CompilerNamespacePath, ...]]:
        grouped: dict[str, list[CompilerNamespacePath]] = {}
        for source in self.namespaces:
            grouped.setdefault(source.original, []).append(source)
        return MappingProxyType(
            {path: tuple(sources) for path, sources in grouped.items()}
        )

    @cached_property
    def native_originals(self) -> Mapping[str, str]:
        """Names granted by original native lookup, independent of view addresses."""
        return MappingProxyType(
            {source.module: source.original
             for source in (*self.namespaces, *self.namespace_directories)}
        )

    @cached_property
    def canonical_paths(self) -> Mapping[str, str]:
        return MappingProxyType(
            {name: self.by_module[name].original for name in self.canonical_names}
        )

    def reselected(self, canonical: Mapping[str, str]) -> CompilerSourcePaths | None:
        """Select existing bindings; a new binding needs native source preparation."""
        for name, original in canonical.items():
            source = self.by_module.get(name)
            if source is None or source.original != original:
                return None
        return CompilerSourcePaths(tuple(canonical), self.namespaces, self.namespace_directories)

    def original_path(self, address: str) -> str:
        """Unprojected external provider paths keep their original identity."""
        return self.original_by_address.get(address, address)

    def original_files(
        self, values: Mapping[str, tuple[ValueT, ...]],
    ) -> dict[str, tuple[ValueT, ...]]:
        """Restore file keys without overwriting another namespace's values."""
        grouped: dict[str, list[ValueT]] = {}
        for address, items in values.items():
            grouped.setdefault(self.original_path(address), []).extend(items)
        return {path: tuple(items) for path, items in grouped.items()}

    def canonical_states(
        self, graph: Mapping[str, StateT], names: Iterable[str] | None = None,
    ) -> dict[str, StateT]:
        """Select canonical states; a delta visits only its named modules."""
        selected: dict[str, StateT] = {}
        owners: dict[str, str] = {}
        for name in self.canonical_names if names is None else names:
            original = self.canonical_paths.get(name)
            if original is None or name not in graph:
                continue
            if original in owners:
                raise ValueError(
                    f"Receiver file {original} has two canonical namespaces: "
                    f"{owners[original]} and {name}"
                )
            owners[original] = name
            selected[original] = graph[name]
        return selected

    def changed_views(
        self,
        changed: Iterable[tuple[str, str, str]],
        active_names: Container[str],
    ) -> tuple[tuple[str, str, str], ...]:
        """Expand caller-selected canonical edits across active alias instances."""
        selected: dict[str, tuple[str, set[str]]] = {}
        for name, original, text in changed:
            if name not in self.canonical_paths:
                raise ValueError(f"An imported alias is not a canonical source edit: {name}")
            source = self.by_module[name]
            if source.original != original:
                raise ValueError(
                    f"Compiler source origin changed without rebinding: {name}"
                )
            if original not in selected:
                selected[original] = (text, {name})
            else:
                previous_text, names = selected[original]
                if previous_text != text:
                    raise ValueError(f"One original file has conflicting edits: {original}")
                names.add(name)
        return tuple(
            (view.module, view.address, text)
            for original, (text, names) in selected.items()
            for view in self.by_original[original]
            if view.module in names or view.module in active_names
        )
