from __future__ import annotations
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
from typing import Hashable, TypeVar
from nominal_refactor_advisor.collection_algebra import sorted_tuple
KeyT = TypeVar('KeyT', bound=Hashable)
RowT = TypeVar('RowT')
ValueT = TypeVar('ValueT')
EnumT = TypeVar('EnumT', bound=Enum)

@dataclass(frozen=True)
class InjectiveTypeRegistryProof:
    key_axis_name: str
    registered_type_names: tuple[str, ...]
    key_names: tuple[str, ...]
    duplicate_key_names: tuple[str, ...]
    duplicate_type_names: tuple[str, ...]
    missing_type_names: tuple[str, ...]
    reverse_lookup_names: tuple[str, ...]
    consumer_symbols: tuple[str, ...]
    @property
    def is_injective(self) -> bool: return not (self.duplicate_key_names or self.duplicate_type_names or self.missing_type_names)
    @classmethod
    def from_key_entries(cls, *, key_axis_name: str, key_entries: Iterable[tuple[Hashable, str, tuple[str, ...]]], registered_type_names: Iterable[str], reverse_lookup_names: Iterable[str]=(), consumer_symbols: Iterable[str]=()) -> InjectiveTypeRegistryProof:
        groups: dict[Hashable, list[tuple[str, tuple[str, ...]]]] = {}
        for key, label, type_names in key_entries: groups.setdefault(key, []).append((label, type_names))
        registered = frozenset(registered_type_names)
        key_names: set[str] = set()
        duplicate_keys: set[str] = set()
        key_counts_by_type: Counter[str] = Counter()
        for entries in groups.values():
            labels = {label for label, _ in entries}
            group_types = {name for _, names in entries for name in names}
            key_names.update(labels)
            if len(group_types) > 1: duplicate_keys.update(labels)
            key_counts_by_type.update(group_types)
        return cls(key_axis_name=key_axis_name, registered_type_names=sorted_tuple(registered), key_names=sorted_tuple(key_names), duplicate_key_names=sorted_tuple(duplicate_keys), duplicate_type_names=sorted_tuple({name for name, key_count in key_counts_by_type.items() if key_count > 1}), missing_type_names=sorted_tuple(registered - key_counts_by_type.keys()), reverse_lookup_names=sorted_tuple(set(reverse_lookup_names)), consumer_symbols=sorted_tuple(set(consumer_symbols)))
    @classmethod
    def from_partially_resolved_key_entries(cls, *, key_axis_name: str, key_entries: Iterable[tuple[Hashable, str, tuple[str, ...]]], registered_type_names: Iterable[str], unresolved_type_names: Iterable[str], reverse_lookup_names: Iterable[str]=(), consumer_symbols: Iterable[str]=()) -> InjectiveTypeRegistryProof | None:
        if not (unresolved := frozenset(unresolved_type_names)) <= (registered := frozenset(registered_type_names)): raise ValueError('Unresolved registry types must belong to the family')
        proof = cls.from_key_entries(key_axis_name=key_axis_name, key_entries=key_entries, registered_type_names=registered - unresolved, reverse_lookup_names=reverse_lookup_names, consumer_symbols=consumer_symbols)
        return None if unresolved and proof.is_injective else proof

