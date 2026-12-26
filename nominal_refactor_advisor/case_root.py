from __future__ import annotations
from abc import ABC, ABCMeta
from collections.abc import Callable, Mapping
from dataclasses import MISSING, field
from typing import ClassVar, Concatenate, Generic, ParamSpec, Self, TypeVar, cast

_OwnerT = TypeVar('_OwnerT')
_ParamsP = ParamSpec('_ParamsP')
_ResultR = TypeVar('_ResultR')
DataclassFieldValueT = TypeVar('DataclassFieldValueT')


class SemanticRecord(ABC):
    __slots__ = ()


def declared_dataclass_field(
    metadata: Mapping[object, object],
    *,
    default: DataclassFieldValueT | object = MISSING,
    default_factory: Callable[[], DataclassFieldValueT] | object = MISSING,
    compare: bool = True,
    repr: bool = True,
) -> DataclassFieldValueT:
    if default is not MISSING and default_factory is not MISSING:
        raise TypeError('declared dataclass fields cannot declare two defaults')
    if default is not MISSING:
        return cast(DataclassFieldValueT, field(default=default, metadata=metadata, compare=compare, repr=repr))
    if default_factory is not MISSING:
        return cast(
            DataclassFieldValueT,
            field(default_factory=cast(Callable[[], DataclassFieldValueT], default_factory), metadata=metadata, compare=compare, repr=repr),
        )
    return cast(DataclassFieldValueT, field(metadata=metadata, compare=compare, repr=repr))


class _CaseDualMethod(Generic[_OwnerT, _ParamsP, _ResultR]):
    def __init__(self, fn: Callable[Concatenate[_OwnerT, _ParamsP], _ResultR]) -> None:
        self._fn = fn

    def __get__(self, obj: object, owner: type | None = None) -> Callable[_ParamsP, _ResultR]:
        target = cast(_OwnerT, owner if obj is None else obj)
        fn = self._fn

        def _bound(*args: _ParamsP.args, **kwargs: _ParamsP.kwargs) -> _ResultR:
            return fn(target, *args, **kwargs)

        return _bound


class CaseMeta(ABCMeta):
    value: str
    _cases_by_value: dict[object, type[Case]]

    def __init__(cls, name: str, bases: tuple[type, ...], namespace: dict[str, object], /, **kwargs: object) -> None:
        super().__init__(name, bases, namespace, **kwargs)
        cls._cases_by_value = {}
        if (declared_value := namespace.get('value')) is None:
            return
        for ancestor in cls.__mro__[1:]:
            if ancestor.__dict__.get('_is_case_root'):
                break
            if (cases_by_value := ancestor.__dict__.get('_cases_by_value')) is None:
                continue
            if (existing := cases_by_value.get(declared_value)) is not None and existing is not cls:
                raise TypeError(f'{cls.__qualname__} and {existing.__qualname__} both claim case value {declared_value!r} on {ancestor.__qualname__}')
            cases_by_value[declared_value] = cast('type[Case]', cls)
            cases_by_value[cls] = cast('type[Case]', cls)


class Case(ABC, metaclass=CaseMeta):
    _is_case_root: ClassVar[bool] = True
    _cases_by_value: ClassVar[dict[object, type[Case]]]
    value: object

    @classmethod
    def of(cls, value: object) -> type[Self]:
        try:
            found = cls._cases_by_value.get(value)
        except TypeError:
            found = None
        if found is not None:
            return cast('type[Self]', found)
        raise ValueError(f'{value!r} is not a {cls.__name__} value')
