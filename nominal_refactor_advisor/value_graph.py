"""Declaration-owned graph traversal and immutable value comparison."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import Field, fields
from functools import cached_property, lru_cache, partial
from operator import attrgetter
from typing import Any


@lru_cache(maxsize=None)
def _dataclass_field_names(cls: type) -> tuple[str, ...]:
    return tuple(declaration.name for declaration in fields(cls))


@lru_cache(maxsize=None)
def _dataclass_repr_field_names(cls: type) -> tuple[str, ...]:
    return tuple(declaration.name for declaration in fields(cls) if declaration.repr)


@lru_cache(maxsize=None)
def _dataclass_values_getter(cls: type) -> Callable[[object], tuple[object, ...]]:
    names = _dataclass_field_names(cls)
    if not names:
        return lambda _value: ()
    if len(names) == 1:
        single = attrgetter(names[0])
        return lambda value: (single(value),)
    return attrgetter(*names)


def _children(
    value: object,
    include_field: Callable[[Field[Any]], bool],
    inherits_operation: Callable[[type], bool],
    root: object,
) -> tuple[object, ...] | None:
    if type(value) is tuple:
        return value
    if isinstance(value, DataclassGraphValue) and (
        value is root or inherits_operation(type(value))
    ):
        return tuple(
            (
                getattr(value, declaration.name)
                for declaration in fields(value)
                if include_field(declaration)
            )
        )
    return None


class _HashValue:
    """Feed an already derived child hash into native tuple hashing."""

    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value

    def __hash__(self) -> int:
        return self.value


class DeclaredPickleState:
    """Marker base for dataclasses whose pickle state matches their declared fields."""

    __slots__ = ()

    @classmethod
    @abstractmethod
    def _bind_pickle_state(cls) -> None:
        raise NotImplementedError

    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._bind_pickle_state()


class StoredDataclassState(DeclaredPickleState):
    """Opt in only when declared field getters expose ordinary stored values.

    Graph traversal alone does not establish this transport contract: descriptor
    projections may differ from raw storage. Nonparticipating graph nodes keep
    their existing native pickle behavior.
    """

    __slots__ = ()

    @classmethod
    def _bind_pickle_state(cls) -> None:
        return None

    def __getstate__(self) -> dict[str, object]:
        names = _dataclass_field_names(type(self))
        return dict(zip(names, _dataclass_values_getter(type(self))(self), strict=True))

    def __setstate__(self, state: dict[str, object]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)


def _fast_slotted_getstate(self: object) -> tuple[object, ...]:
    return _dataclass_values_getter(type(self))(self)


def _fast_slotted_setstate(self: object, state: tuple[object, ...]) -> None:
    for name, value in zip(_dataclass_field_names(type(self)), state, strict=True):
        object.__setattr__(self, name, value)


class FastSlottedState(DeclaredPickleState):
    """Fast tuple-state pickle protocol for slotted frozen dataclasses.

    Binds `__getstate__`/`__setstate__` onto each leaf class dict before
    `@dataclass(slots=True)` runs so CPython does not overwrite them with
    slow per-instance `dataclasses.fields(self)` `_dataclass_getstate`.
    """

    __slots__ = ()

    @classmethod
    def _bind_pickle_state(cls) -> None:
        if "__getstate__" not in cls.__dict__:
            cls.__getstate__ = _fast_slotted_getstate  # type: ignore[method-assign]
        if "__setstate__" not in cls.__dict__:
            cls.__setstate__ = _fast_slotted_setstate  # type: ignore[method-assign]

    __getstate__ = _fast_slotted_getstate
    __setstate__ = _fast_slotted_setstate


class CachedDataclassRepresentation(StoredDataclassState):
    """Opt-in representation for acyclic, transitively immutable stored records.

    Declare participants with ``frozen=True, repr=False``. Field values must have
    stable representations throughout the record lifetime. Declared fields and
    their repr flags remain the authority; the derived text is not transported.
    """

    @cached_property
    def _representation(self) -> str:
        members = ", ".join(
            f"{name}={getattr(self, name)!r}"
            for name in _dataclass_repr_field_names(type(self))
        )
        return f"{type(self).__qualname__}({members})"

    def __repr__(self) -> str:
        return self._representation


class DataclassGraphNode(FastSlottedState, ABC):
    """Declared record ownership, independent of comparison and hash behavior.

    Only opted-in dataclass nodes and exact tuple containers are traversed.
    Runtime objects, classes and nonparticipating records remain opaque.
    Shared identities and cycles are visited once, without invoking equality.
    """

    __slots__ = ()

    @property
    def graph_children(self) -> tuple[object, ...]:
        """Declared edges; dataclass fields supply the default projection."""
        return _dataclass_values_getter(type(self))(self)

    def graph_nodes(self) -> Iterator[DataclassGraphNode]:
        pending: list[object] = [self]
        seen: set[int] = set()
        while pending:
            value = pending.pop()
            if id(value) in seen:
                continue
            seen.add(id(value))
            if type(value) is tuple:
                pending.extend(reversed(value))
            elif issubclass(type(value), DataclassGraphNode):
                yield value
                pending.extend(reversed(value.graph_children))


class DataclassGraphValue(DataclassGraphNode):
    """Opt-in field equality and hashing with traversal-local DAG memoization.

    Participants are immutable dataclasses declared with eq=False. Inherited
    fields and their compare/hash flags remain the authority. Exact tuples
    are traversed structurally; other values keep native leaf semantics.
    Custom comparison/hash overrides form opaque boundaries. Cycles reached
    during traversal raise ValueError; cyclic values are outside this contract.
    No derived hashes or traversal state are retained on values.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        pending = [(self, other, False)]
        complete: dict[tuple[int, int], tuple[object, object]] = {}
        active: set[tuple[int, int]] = set()
        children_for = partial(
            _children,
            include_field=lambda declaration: declaration.compare,
            inherits_operation=lambda cls: cls.__eq__ is DataclassGraphValue.__eq__,
        )
        while pending:
            left, right, finishing = pending.pop()
            pair = (id(left), id(right))
            if finishing:
                active.remove(pair)
                complete[pair] = (left, right)
                continue
            if left is right or pair in complete:
                continue
            if pair in active:
                raise ValueError("DataclassGraphValue requires an acyclic value graph")
            children = children_for(left, root=self)
            if children is None or type(left) is not type(right):
                if not left == right:
                    return False
                complete[pair] = (left, right)
                continue
            other_children = children_for(right, root=other)
            assert other_children is not None
            if len(children) != len(other_children):
                return False
            active.add(pair)
            pending.append((left, right, True))
            pending.extend(
                (
                    (left_child, right_child, False)
                    for left_child, right_child in reversed(
                        tuple(zip(children, other_children))
                    )
                )
            )
        return True

    def __hash__(self) -> int:
        pending: list[tuple[object, tuple[object, ...] | None]] = [(self, None)]
        derived: dict[int, tuple[object, int]] = {}
        active: set[int] = set()
        children_for = partial(
            _children,
            include_field=lambda declaration: (
                declaration.compare if declaration.hash is None else declaration.hash
            ),
            inherits_operation=lambda cls: cls.__hash__ is DataclassGraphValue.__hash__,
            root=self,
        )
        while pending:
            value, finishing_children = pending.pop()
            identity = id(value)
            if finishing_children is not None:
                derived[identity] = (
                    value,
                    hash(
                        tuple(
                            (
                                _HashValue(derived[id(child)][1])
                                for child in finishing_children
                            )
                        )
                    ),
                )
                active.remove(identity)
                continue
            if identity in derived:
                continue
            if identity in active:
                raise ValueError("DataclassGraphValue requires an acyclic value graph")
            children = children_for(value)
            if children is None:
                derived[identity] = (value, hash(value))
                continue
            active.add(identity)
            pending.append((value, children))
            pending.extend(((child, None) for child in reversed(children)))
        return derived[id(self)][1]
