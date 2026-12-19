"""The declared-family bases: a marker in the family's own body names it."""

from __future__ import annotations

import ast
from abc import ABC
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from inspect import isclass
from typing import ClassVar, Self, cast

from metaclass_registry import AutoRegisterMeta

DECLARED_NAME = "declared_name"
"""The class keyword and class attribute through which a scanned repository's
declared families (agent-comms ``DeclaredFamily``) spell each member: the
header writes ``declared_name="text"`` and readers ask ``Member.declared_name``."""


class DeclaredFamily:
    """A family declared by a marker in its own body, named by its import path."""

    declaration_marker: ClassVar[str]

    @classmethod
    def concrete_families(cls) -> tuple[type[Self], ...]:
        """Every loaded family below this one that declares its own marker."""

        descendants = tuple(
            descendant
            for child in cls.__subclasses__()
            for descendant in (child, *child.concrete_families())
        )
        return tuple(
            family for family in descendants if cls.declaration_marker in vars(family)
        )

    @classmethod
    def import_path(cls) -> str:
        """The qualified path a recipe names this family by."""

        return f"{cls.__module__}.{cls.__qualname__}"


class ForeignTypeRegistration:
    """A foreign adapter registers under one class, never a group of classes."""

    adapts: ClassVar[type | None] = None

    def __init_subclass__(cls, **kwargs: object) -> None:
        # None leaves family roots and intermediates unregistered.
        # This registration boundary validates the key before it is published.
        foreign_type = cls.adapts
        if foreign_type is not None and not isclass(foreign_type):
            raise TypeError(
                f"{cls.__module__}.{cls.__qualname__}.adapts must name one foreign class; "
                f"got {foreign_type!r}. Declare one adapter per foreign class."
            )
        super().__init_subclass__(**kwargs)


@dataclass(frozen=True)
class ForeignAdapter(DeclaredFamily, ForeignTypeRegistration, ABC, metaclass=AutoRegisterMeta):
    """A foreign node decoded once into the family that answers questions about it.

    A family root declares ``__registry_key__ = "adapts"`` and so owns exactly
    one registry; each concrete adapter below it is registered under the
    foreign class named by its ``adapts`` attribute.
    """

    declaration_marker = "__registry_key__"
    __registry__: ClassVar[Mapping[type, type[ForeignAdapter]]]
    node: ast.AST
    _adapter_cache: ClassVar[dict[type, type[ForeignAdapter] | None]] = {}

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._adapter_cache = {}
        for base in cls.__mro__[1:]:
            if issubclass(base, ForeignAdapter) and "_adapter_cache" in vars(base):
                base._adapter_cache.clear()

    @classmethod
    def adapters(cls) -> tuple[type[Self], ...]:
        """The concrete adapters of this family, in registration order."""

        return cast(tuple[type[Self], ...], tuple(cls.__registry__.values()))

    @classmethod
    def member_names(cls) -> frozenset[str]:
        """Qualified names of the foreign classes this family adapts."""

        return frozenset(
            f"{foreign.__module__}.{foreign.__qualname__}"
            for foreign in cls.__registry__
        )

    @classmethod
    def decoded(cls, node: object) -> Self | None:
        """The adapter of this family for ``node``; the family's one type test.

        The most specific registered class on the node's MRO wins, so an
        adapter for a subclass overrides an adapter for its base.
        """

        node_type = type(node)
        cache = cls._adapter_cache
        if node_type in cache:
            adapter = cache[node_type]
        else:
            registry = cls.__registry__
            adapter = None
            for foreign in node_type.__mro__:
                found = registry.get(foreign)
                if found is not None:
                    adapter = found
                    break
            cache[node_type] = adapter
        return None if adapter is None else cast(Self, adapter(cast(ast.AST, node)))

    @classmethod
    def within(cls, nodes: Iterable[object]) -> Iterator[Self]:
        """Lazily decode ``nodes`` in order, skipping those this family lacks."""

        return (adapter for adapter in map(cls.decoded, nodes) if adapter is not None)
