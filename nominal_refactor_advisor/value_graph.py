"""Declaration-owned graph traversal and immutable value comparison."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import Field, fields
from functools import lru_cache, partial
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
        if "__getstate__" not in cls.__dict__:
            cls.__getstate__ = cls.__getstate__  # type: ignore[method-assign]
        if "__setstate__" not in cls.__dict__:
            cls.__setstate__ = cls.__setstate__  # type: ignore[method-assign]

    def __getstate__(self) -> dict[str, object]:
        names = _dataclass_field_names(type(self))
        return dict(zip(names, _dataclass_values_getter(type(self))(self), strict=True))

    def __setstate__(self, state: dict[str, object]) -> None:
        for name, value in state.items():
            object.__setattr__(self, name, value)


@lru_cache(maxsize=None)
def _dataclass_slot_setter(
    cls: type,
) -> Callable[[object, tuple[object, ...]], None]:
    names = _dataclass_field_names(cls)
    descriptors = []
    for name in names:
        found = None
        for owner in cls.__mro__:
            desc = owner.__dict__.get(name)
            if desc is not None and hasattr(desc, "__set__"):
                found = desc.__set__
                break
        if found is None:
            has_instance_dict = any("__dict__" in owner.__dict__ for owner in cls.__mro__)
            if has_instance_dict:
                if len(names) == 1:
                    k0 = names[0]
                    def _dict_set1(obj: object, state: tuple[object, ...]) -> None:
                        (v0,) = state
                        obj.__dict__[k0] = v0
                    return _dict_set1
                if len(names) == 2:
                    k0, k1 = names
                    def _dict_set2(obj: object, state: tuple[object, ...]) -> None:
                        v0, v1 = state
                        d = obj.__dict__
                        d[k0] = v0
                        d[k1] = v1
                    return _dict_set2
                if len(names) == 3:
                    k0, k1, k2 = names
                    def _dict_set3(obj: object, state: tuple[object, ...]) -> None:
                        v0, v1, v2 = state
                        d = obj.__dict__
                        d[k0] = v0
                        d[k1] = v1
                        d[k2] = v2
                    return _dict_set3
                if len(names) == 4:
                    k0, k1, k2, k3 = names
                    def _dict_set4(obj: object, state: tuple[object, ...]) -> None:
                        v0, v1, v2, v3 = state
                        d = obj.__dict__
                        d[k0] = v0
                        d[k1] = v1
                        d[k2] = v2
                        d[k3] = v3
                    return _dict_set4
                if len(names) == 6:
                    k0, k1, k2, k3, k4, k5 = names
                    def _dict_set6(obj: object, state: tuple[object, ...]) -> None:
                        v0, v1, v2, v3, v4, v5 = state
                        d = obj.__dict__
                        d[k0] = v0
                        d[k1] = v1
                        d[k2] = v2
                        d[k3] = v3
                        d[k4] = v4
                        d[k5] = v5
                    return _dict_set6
                if len(names) == 11:
                    k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10 = names
                    def _dict_set11(obj: object, state: tuple[object, ...]) -> None:
                        v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10 = state
                        d = obj.__dict__
                        d[k0] = v0
                        d[k1] = v1
                        d[k2] = v2
                        d[k3] = v3
                        d[k4] = v4
                        d[k5] = v5
                        d[k6] = v6
                        d[k7] = v7
                        d[k8] = v8
                        d[k9] = v9
                        d[k10] = v10
                    return _dict_set11
                def _dict_setn(
                    obj: object, state: tuple[object, ...], _names: tuple[str, ...] = names
                ) -> None:
                    obj.__dict__.update(zip(_names, state, strict=True))
                return _dict_setn

            def _fallback_setstate(
                obj: object, state: tuple[object, ...], _names: tuple[str, ...] = names
            ) -> None:
                for field_name, value in zip(_names, state, strict=True):
                    object.__setattr__(obj, field_name, value)

            return _fallback_setstate
        descriptors.append(found)
    n = len(descriptors)
    if n == 0:
        def _set0(obj: object, state: tuple[object, ...]) -> None:
            del obj
            if state:
                raise ValueError(f"Expected 0 slot values, got {len(state)}")
        return _set0
    if n == 1:
        s0 = descriptors[0]
        def _set1(obj: object, state: tuple[object, ...]) -> None:
            (v0,) = state
            s0(obj, v0)
        return _set1
    if n == 2:
        s0, s1 = descriptors
        def _set2(obj: object, state: tuple[object, ...]) -> None:
            v0, v1 = state
            s0(obj, v0)
            s1(obj, v1)
        return _set2
    if n == 3:
        s0, s1, s2 = descriptors
        def _set3(obj: object, state: tuple[object, ...]) -> None:
            v0, v1, v2 = state
            s0(obj, v0)
            s1(obj, v1)
            s2(obj, v2)
        return _set3
    if n == 4:
        s0, s1, s2, s3 = descriptors
        def _set4(obj: object, state: tuple[object, ...]) -> None:
            v0, v1, v2, v3 = state
            s0(obj, v0)
            s1(obj, v1)
            s2(obj, v2)
            s3(obj, v3)
        return _set4
    if n == 5:
        s0, s1, s2, s3, s4 = descriptors
        def _set5(obj: object, state: tuple[object, ...]) -> None:
            v0, v1, v2, v3, v4 = state
            s0(obj, v0)
            s1(obj, v1)
            s2(obj, v2)
            s3(obj, v3)
            s4(obj, v4)
        return _set5
    if n == 6:
        s0, s1, s2, s3, s4, s5 = descriptors
        def _set6(obj: object, state: tuple[object, ...]) -> None:
            v0, v1, v2, v3, v4, v5 = state
            s0(obj, v0)
            s1(obj, v1)
            s2(obj, v2)
            s3(obj, v3)
            s4(obj, v4)
            s5(obj, v5)
        return _set6
    setters = tuple(descriptors)
    def _setn(obj: object, state: tuple[object, ...]) -> None:
        for setter, value in zip(setters, state, strict=True):
            setter(obj, value)
    return _setn


def _fast_slotted_getstate(self: object) -> tuple[object, ...]:
    cls: type = type(self)
    getter = _dataclass_values_getter(cls)

    def _bound_getstate(
        obj: object,
        _getter: Callable[[object], tuple[object, ...]] = getter,
    ) -> tuple[object, ...]:
        return _getter(obj)

    setattr(cls, "__getstate__", _bound_getstate)
    return getter(self)


def _fast_slotted_setstate(self: object, state: tuple[object, ...]) -> None:
    cls: type = type(self)
    setter = _dataclass_slot_setter(cls)
    setattr(cls, "__setstate__", setter)
    setter(self, state)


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
