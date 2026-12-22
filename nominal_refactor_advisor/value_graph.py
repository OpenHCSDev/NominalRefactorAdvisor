from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import Field, fields
from functools import lru_cache, partial
from operator import attrgetter
from typing import Any

@lru_cache(maxsize=None)
def _dataclass_field_names(cls: type) -> tuple[str, ...]: return tuple((declaration.name for declaration in fields(cls)))

@lru_cache(maxsize=None)
def _dataclass_repr_field_names(cls: type) -> tuple[str, ...]: return tuple((declaration.name for declaration in fields(cls) if declaration.repr))

@lru_cache(maxsize=None)
def _dataclass_values_getter(cls: type) -> Callable[[object], tuple[object, ...]]:
    if not (names := _dataclass_field_names(cls)): return lambda _value: ()
    if len(names) == 1:
        single = attrgetter(names[0])
        return lambda value: (single(value),)
    return attrgetter(*names)

def _children(value: object, include_field: Callable[[Field[Any]], bool], inherits_operation: Callable[[type], bool], root: object) -> tuple[object, ...] | None:
    return value if type(value) is tuple else tuple((getattr(value, declaration.name) for declaration in fields(value) if include_field(declaration))) if isinstance(value, DataclassGraphValue) and (value is root or inherits_operation(type(value))) else None

class _HashValue:
    __slots__ = ('value',)
    def __init__(self, value: int) -> None: self.value = value
    def __hash__(self) -> int: return self.value

class DeclaredPickleState:
    __slots__ = ()
    @classmethod
    @abstractmethod
    def _bind_pickle_state(cls) -> None: raise NotImplementedError
    def __init_subclass__(cls, **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)
        cls._bind_pickle_state()

class StoredDataclassState(DeclaredPickleState):
    __slots__ = ()
    @classmethod
    def _bind_pickle_state(cls) -> None:
        if "__getstate__" not in cls.__dict__:
            cls.__getstate__ = cls.__getstate__  # type: ignore[method-assign]
        if "__setstate__" not in cls.__dict__:
            cls.__setstate__ = cls.__setstate__  # type: ignore[method-assign]
    def __getstate__(self) -> dict[str, object]: return dict(zip(_dataclass_field_names(type(self)), _dataclass_values_getter(type(self))(self), strict=True))
    def __setstate__(self, state: dict[str, object]) -> None:
        for name, value in state.items(): object.__setattr__(self, name, value)

@lru_cache(maxsize=None)
def _dataclass_slot_setter(cls: type) -> Callable[[object, tuple[object, ...]], None]:
    names = _dataclass_field_names(cls)
    descriptors = []
    has_missing_descriptor = False
    for name in names:
        found = None
        for owner in cls.__mro__:
            if (desc := owner.__dict__.get(name)) is not None and hasattr(desc, '__set__'):
                found = desc.__set__
                break
        if found is None: has_missing_descriptor = True
        else: descriptors.append(found)
    if has_missing_descriptor:
        if any(('__dict__' in owner.__dict__ for owner in cls.__mro__)) and (not descriptors):
            n = len(names)
            if n == 0:
                return lambda obj, state: None
            ns: dict[str, object] = {f'k{i}': k for i, k in enumerate(names)}
            body = '; '.join(f'd[k{i}] = state[{i}]' for i in range(n))
            exec(f'def _dict_set(obj, state): d = obj.__dict__; {body}', ns)
            return ns['_dict_set']  # type: ignore[return-value]
        def _fallback_setstate(obj: object, state: tuple[object, ...], _names: tuple[str, ...]=names) -> None:
            for field_name, value in zip(_names, state, strict=True): object.__setattr__(obj, field_name, value)
        return _fallback_setstate
    n = len(descriptors)
    if n == 0:
        def _set0(obj: object, state: tuple[object, ...]) -> None:
            if state: raise ValueError(f'Expected 0 slot values, got {len(state)}')
        return _set0
    ns = {f's{i}': fn for i, fn in enumerate(descriptors)}
    body = '; '.join(f's{i}(obj, state[{i}])' for i in range(n))
    exec(f'def _set(obj, state): {body}', ns)
    return ns['_set']  # type: ignore[return-value]

def _fast_slotted_getstate(self: object) -> tuple[object, ...]:
    cls: type = type(self)
    getter = _dataclass_values_getter(cls)
    def _bound_getstate(obj: object, _getter: Callable[[object], tuple[object, ...]]=getter) -> tuple[object, ...]: return _getter(obj)
    setattr(cls, '__getstate__', _bound_getstate)
    return getter(self)

def _fast_slotted_setstate(self: object, state: tuple[object, ...]) -> None:
    cls: type = type(self)
    setter = _dataclass_slot_setter(cls)
    setattr(cls, '__setstate__', setter)
    setter(self, state)

class FastSlottedState(DeclaredPickleState):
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
    __slots__ = ()
    @property
    def graph_children(self) -> tuple[object, ...]: return _dataclass_values_getter(type(self))(self)
    def graph_nodes(self) -> Iterator[DataclassGraphNode]:
        pending: list[object] = [self]
        seen: set[int] = set()
        while pending:
            if id((value := pending.pop())) in seen: continue
            seen.add(id(value))
            if type(value) is tuple: pending.extend(reversed(value))
            elif issubclass(type(value), DataclassGraphNode):
                yield value
                pending.extend(reversed(value.graph_children))

class DataclassGraphValue(DataclassGraphNode):
    __slots__ = ()
    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other): return NotImplemented
        pending = [(self, other, False)]
        complete: dict[tuple[int, int], tuple[object, object]] = {}
        active: set[tuple[int, int]] = set()
        children_for = partial(_children, include_field=lambda declaration: declaration.compare, inherits_operation=lambda cls: cls.__eq__ is DataclassGraphValue.__eq__)
        while pending:
            left, right, finishing = pending.pop()
            pair = (id(left), id(right))
            if finishing:
                active.remove(pair)
                complete[pair] = (left, right)
                continue
            if left is right or pair in complete: continue
            if pair in active: raise ValueError('DataclassGraphValue requires an acyclic value graph')
            if (children := children_for(left, root=self)) is None or type(left) is not type(right):
                if not left == right: return False
                complete[pair] = (left, right)
                continue
            other_children = children_for(right, root=other)
            assert other_children is not None
            if len(children) != len(other_children): return False
            active.add(pair)
            pending.append((left, right, True))
            pending.extend(((left_child, right_child, False) for left_child, right_child in reversed(tuple(zip(children, other_children)))))
        return True
    def __hash__(self) -> int:
        pending: list[tuple[object, tuple[object, ...] | None]] = [(self, None)]
        derived: dict[int, tuple[object, int]] = {}
        active: set[int] = set()
        children_for = partial(_children, include_field=lambda declaration: declaration.compare if declaration.hash is None else declaration.hash, inherits_operation=lambda cls: cls.__hash__ is DataclassGraphValue.__hash__, root=self)
        while pending:
            value, finishing_children = pending.pop()
            identity = id(value)
            if finishing_children is not None:
                derived[identity] = (value, hash(tuple((_HashValue(derived[id(child)][1]) for child in finishing_children))))
                active.remove(identity)
                continue
            if identity in derived: continue
            if identity in active: raise ValueError('DataclassGraphValue requires an acyclic value graph')
            if (children := children_for(value)) is None:
                derived[identity] = (value, hash(value))
                continue
            active.add(identity)
            pending.append((value, children))
            pending.extend(((child, None) for child in reversed(children)))
        return derived[id(self)][1]
