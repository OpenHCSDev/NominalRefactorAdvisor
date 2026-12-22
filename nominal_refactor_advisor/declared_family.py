from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
import ast
from abc import ABC
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from inspect import isclass
from typing import ClassVar, Self, cast
from metaclass_registry import AutoRegisterMeta
DECLARED_NAME = 'declared_name'
'The class keyword and class attribute through which a scanned repository\'s\ndeclared families (agent-comms ``DeclaredFamily``) spell each member: the\nheader writes ``declared_name="text"`` and readers ask ``Member.declared_name``.'

DeclaredFamily = declare_member('DeclaredFamily', _annotations={'declaration_marker': 'ClassVar[str]'}, concrete_families=classmethod(lambda cls: tuple((family for family in tuple((descendant for child in cls.__subclasses__() for descendant in (child, *child.concrete_families()))) if cls.declaration_marker in vars(family)))), import_path=classmethod(lambda cls: f'{cls.__module__}.{cls.__qualname__}'))

class ForeignTypeRegistration:
    adapts: ClassVar[type | None] = None
    def __init_subclass__(cls, **kwargs: object) -> None:
        if (foreign_type := cls.adapts) is not None and (not isclass(foreign_type)):
            raise TypeError(f'{cls.__module__}.{cls.__qualname__}.adapts must name one foreign class; got {foreign_type!r}. Declare one adapter per foreign class.')
        super().__init_subclass__(**kwargs)

@dataclass(frozen=True)
class ForeignAdapter(DeclaredFamily, ForeignTypeRegistration, ABC, metaclass=AutoRegisterMeta):
    declaration_marker = '__registry_key__'
    __registry__: ClassVar[Mapping[type, type[ForeignAdapter]]]
    node: ast.AST
    _adapter_cache: ClassVar[dict[type, type[ForeignAdapter] | None]] = {}
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._adapter_cache = {}
        for base in cls.__mro__[1:]:
            if issubclass(base, ForeignAdapter) and '_adapter_cache' in vars(base): base._adapter_cache.clear()
    @classmethod
    def adapters(cls) -> tuple[type[Self], ...]: return cast(tuple[type[Self], ...], tuple(cls.__registry__.values()))
    @classmethod
    def member_names(cls) -> frozenset[str]: return frozenset((f'{foreign.__module__}.{foreign.__qualname__}' for foreign in cls.__registry__))
    @classmethod
    def decoded(cls, node: object) -> Self | None:
        if (node_type := type(node)) in (cache := cls._adapter_cache): adapter = cache[node_type]
        else:
            registry = cls.__registry__
            adapter = None
            for foreign in node_type.__mro__:
                if (found := registry.get(foreign)) is not None:
                    adapter = found
                    break
            cache[node_type] = adapter
        return None if adapter is None else cast(Self, adapter(cast(ast.AST, node)))
    @classmethod
    def within(cls, nodes: Iterable[object]) -> Iterator[Self]: return (adapter for adapter in map(cls.decoded, nodes) if adapter is not None)
