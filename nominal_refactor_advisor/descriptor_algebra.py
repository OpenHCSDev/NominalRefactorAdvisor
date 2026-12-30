from __future__ import annotations
from dataclasses import dataclass
from operator import attrgetter
from collections.abc import Mapping
from typing import Callable, Generic, TypeVar, overload
ValueT = TypeVar('ValueT')
MemberValueT = TypeVar('MemberValueT')

@dataclass(frozen=True)
class AliasProperty(Generic[ValueT]):
    source_name: str
    @overload
    def __get__(self, instance: None, owner: type[object] | None=None) -> AliasProperty[ValueT]: ...
    @overload
    def __get__(self, instance: object, owner: type[object] | None=None) -> ValueT: ...
    def __get__(self, instance: object | None, owner: type[object] | None=None) -> ValueT | AliasProperty[ValueT]: return self if instance is None else attrgetter(self.source_name)(instance)

@dataclass(frozen=True)
class ClassAliasProperty(AliasProperty[ValueT]):
    def __get__(self, instance: object | None, owner: type[object] | None=None) -> ValueT:
        if owner is None: raise TypeError('Class alias access requires an owner')
        return super().__get__(owner)

@dataclass(frozen=True)
class ConstantProperty(Generic[ValueT]):
    value: ValueT
    @overload
    def __get__(self, instance: None, owner: type[object] | None=None) -> ConstantProperty[ValueT]: ...
    @overload
    def __get__(self, instance: object, owner: type[object] | None=None) -> ValueT: ...
    def __get__(self, instance: object | None, owner: type[object] | None=None) -> ValueT | ConstantProperty[ValueT]: return self if instance is None else self.value

@dataclass(frozen=True)
class CollectionAttributeProjection(Generic[MemberValueT]):
    collection_name: str
    member_attribute_name: str
    @overload
    def __get__(self, instance: None, owner: type[object] | None=None) -> CollectionAttributeProjection[MemberValueT]: ...
    @overload
    def __get__(self, instance: object, owner: type[object] | None=None) -> tuple[MemberValueT, ...]: ...
    def __get__(self, instance: object | None, owner: type[object] | None=None) -> tuple[MemberValueT, ...] | CollectionAttributeProjection[MemberValueT]:
        if instance is None: return self
        collection = attrgetter(self.collection_name)
        member_attribute: Callable[[object], MemberValueT] = attrgetter(self.member_attribute_name)
        return tuple((member_attribute(member) for member in collection(instance)))


class DualMethod:
    def __init__(self, fn):
        self._fn = fn

    def __get__(self, obj, owner=None):
        return self._fn.__get__(owner if obj is None else obj)


def normalize_toml_options(raw_body: Mapping[str, object]) -> dict[str, object]:
    return {str(k).strip().replace('-', '_'): v for k, v in raw_body.items()}


def decode_toml_bool(raw: object) -> bool:
    return raw is True


class MappingOptionProperty(Generic[ValueT]):
    __slots__ = ('_decode', '_default', '_key', '_source_getter')

    def __init__(self, decode: Callable[[object], ValueT], default: ValueT, source_name: str = 'raw_options') -> None:
        self._decode = decode
        self._default = default
        self._key = ''
        self._source_getter: Callable[[object], Mapping[str, object]] = attrgetter(source_name)

    def __set_name__(self, _owner: type[object], name: str) -> None:
        self._key = name

    @overload
    def __get__(self, instance: None, _owner: type[object] | None = None) -> MappingOptionProperty[ValueT]: ...

    @overload
    def __get__(self, instance: object, _owner: type[object] | None = None) -> ValueT: ...

    def __get__(
        self,
        instance: object | None,
        _owner: type[object] | None = None,
    ) -> ValueT | MappingOptionProperty[ValueT]:
        if not instance:
            return self
        opts = self._source_getter(instance)
        return self._decode(opts[self._key]) if self._key in opts else self._default
