from __future__ import annotations
from nominal_refactor_advisor.case_root import declared_dataclass_field
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, dataclass, fields as dataclass_fields, is_dataclass
from enum import StrEnum
from functools import lru_cache
from nominal_refactor_advisor.case_root import Case
from types import NoneType, UnionType
from typing import Any, ClassVar, Generic, Self, TypeVar, Union, cast, get_args, get_origin, get_type_hints
from nominal_refactor_advisor.registry_identity import RegistryProtocolMixin, suffix_trimmed_class_name_registry_key
from nominal_refactor_advisor.source_location import SourceLineReference
from enum import Enum

PayloadScalar = str | int | float | bool | None
PayloadValue = PayloadScalar | tuple['PayloadValue', ...] | list['PayloadValue'] | Mapping[str, 'PayloadValue']


class PayloadObject(dict[str, PayloadValue]):
    pass


class ClassNamedDiscriminatorMixin(RegistryProtocolMixin):
    __key_extractor__ = suffix_trimmed_class_name_registry_key
    registry_key: ClassVar[str]

    @classmethod
    def discriminator_key(cls) -> str:
        return cls.registry_key
PayloadOwnerT = TypeVar('PayloadOwnerT')
PayloadValueT = TypeVar('PayloadValueT')
ResolveInputT = TypeVar('ResolveInputT', contravariant=True)
ResolveOutputT = TypeVar('ResolveOutputT', covariant=True)
StrEnumT = TypeVar('StrEnumT', bound=StrEnum)
StringPayloadValueT = TypeVar('StringPayloadValueT', bound=str | None)
IntegerPayloadValueT = TypeVar('IntegerPayloadValueT', bound=int | None)

class DataclassPayloadProjection:
    __slots__ = ()
    omit_none_payload_values: ClassVar[bool] = False

    def to_payload(self) -> PayloadObject:
        return cast(Any, self.payload_bindings()).payload(self, omit_none=self.omit_none_payload_values)

    def records_of_type(self, record_type: type[PayloadProjectionT]) -> tuple[PayloadProjectionT, ...]:
        return ((self,) if isinstance(self, record_type) else ()) + tuple((record for binding in self.payload_bindings() for child in binding.nested_records(self) for record in child.records_of_type(record_type)))

    @classmethod
    @lru_cache(maxsize=None)
    def payload_bindings(cls) -> PayloadBindingSet[Self, object]:
        return PayloadBindingSet.from_dataclass(cls).require_complete_dataclass_fields(cls)

    @classmethod
    def from_payload_fields(cls, payload: Mapping[str, PayloadValue]) -> Self:
        return cls(**cls.payload_bindings().constructor_kwargs(payload))

class CodemodPayloadRecord(DataclassPayloadProjection):
    __slots__ = ()

    @classmethod
    def payload_fields(cls, value: PayloadValue) -> Mapping[str, PayloadValue]:
        if not isinstance(value, Mapping):
            raise ValueError(f'{cls.__name__} payload must be an object')
        return cast(Mapping[str, PayloadValue], value)

    @classmethod
    def accepted_payload_field_names(cls) -> tuple[str, ...]:
        return cls.payload_bindings().payload_field_names

    @classmethod
    def require_supported_payload_fields(cls, payload: Mapping[str, PayloadValue]) -> None:
        if (unsupported_fields := tuple(sorted(set(payload) - set(cls.accepted_payload_field_names())))):
            raise ValueError(f"Unsupported {cls.__name__} payload field(s): {', '.join((repr(field) for field in unsupported_fields))}")

    @classmethod
    def from_json_value(cls, value: PayloadValue) -> Self:
        payload = cls.payload_fields(value)
        cls.require_supported_payload_fields(payload)
        return cls.from_payload_fields(payload)


@dataclass(frozen=True, kw_only=True)
class PayloadValueCodec(Generic[PayloadValueT], ABC):

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> PayloadValueT:
        if self._fn_read is not None:
            return self._fn_read(self, payload, field_name)
        raise NotImplementedError
    _fn_serialize: object = None
    _fn_read: object = None

    def serialize(self, value: object) -> PayloadValue:
        if self._fn_serialize is not None:
            return self._fn_serialize(self, value)
        raise NotImplementedError

    def payload_field_names(self, field_name: str) -> tuple[str, ...]:
        return (field_name,)

    def nested_records(self, value: object) -> tuple[DataclassPayloadProjection, ...]:
        return ()

    def payload_items(self, value: object, field_name: str, *, omit_none: bool=False) -> tuple[tuple[str, PayloadValue], ...]:
        serialized = self.serialize(value)
        return () if omit_none and serialized is None else ((field_name, serialized),)

    def __call__(self):
        return self
PayloadProjectionT = TypeVar('PayloadProjectionT', bound=DataclassPayloadProjection)

class SinglePayloadRecordValueCodecABCKind(Enum):
    FLATTENED_PAYLOAD_RECORD_VALUE_CODEC = ('flattened_payload_record_value_codec', lambda self, payload, field_name: self.record_type.from_payload_fields(payload), lambda self, field_name: self.record_type.payload_bindings().payload_field_names)
    PAYLOAD_RECORD_VALUE_CODEC = ('payload_record_value_codec', lambda self, payload, field_name: self.record_type.from_json_value(cast(PayloadValue, globals()['ObjectPayloadValueCodec']().read(payload, field_name))), lambda self, field_name: (field_name,))
    def __init__(self, _key: str, _m_read, _m_payload_field_names) -> None:
        self._m_read, self._m_payload_field_names = _m_read, _m_payload_field_names
@dataclass(frozen=True)
class SinglePayloadRecordValueCodecABC(PayloadValueCodec[PayloadProjectionT], Generic[PayloadProjectionT]):
    record_type: type[PayloadProjectionT]
    kind: SinglePayloadRecordValueCodecABCKind
    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> PayloadProjectionT: return self.kind._m_read(self, payload, field_name)
    def payload_field_names(self, field_name: str) -> tuple[str, ...]: return self.kind._m_payload_field_names(self, field_name)
    def payload_items(self, value: object, field_name: str, *, omit_none: bool = False) -> tuple[tuple[str, PayloadValue], ...]:
        match self.kind:
            case SinglePayloadRecordValueCodecABCKind.FLATTENED_PAYLOAD_RECORD_VALUE_CODEC:
                value = self.required_record(value)
                return tuple(self.record_type.payload_bindings().payload(value, omit_none=omit_none).items())
            case _:
                return super().payload_items(value, field_name, omit_none=omit_none)
    def required_record(self, value: object) -> PayloadProjectionT:
        if not isinstance(value, self.record_type):
            raise TypeError(f'record payload codec requires {self.record_type.__name__}')
        return value
    def serialize(self, value: object) -> PayloadValue:
        return native_payload_object(self.required_record(value))
    def nested_records(self, value: object) -> tuple[PayloadProjectionT, ...]:
        return (self.required_record(value),)

class StringPayloadValueCodec(PayloadValueCodec[StringPayloadValueT], Generic[StringPayloadValueT]):

    @abstractmethod
    def value_when_missing(self, field_name: str) -> StringPayloadValueT:
        raise NotImplementedError

    def validate_present_value(self, value: str, field_name: str | None) -> None:
        if not value:
            if field_name is None:
                raise ValueError('string payload codec does not permit an empty value')
            raise ValueError(f'Expected non-empty string field {field_name!r}')

    def serialize_missing(self) -> PayloadValue:
        raise TypeError('string payload codec requires a string value')

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> StringPayloadValueT:
        if (value := payload.get(field_name)) is None:
            return self.value_when_missing(field_name)
        if not isinstance(value, str):
            raise ValueError(f'Expected string field {field_name!r}')
        self.validate_present_value(value, field_name)
        return cast(StringPayloadValueT, value)

    def serialize(self, value: object) -> PayloadValue:
        if value is None:
            return self.serialize_missing()
        if not isinstance(value, str):
            raise TypeError('string payload codec requires a string value')
        self.validate_present_value(value, None)
        return value

@dataclass(frozen=True)
class RequiredStringPayloadValueCodec(StringPayloadValueCodec[str]):

    def value_when_missing(self, field_name: str) -> str:
        raise ValueError(f'Expected non-empty string field {field_name!r}')

class DiscriminatedPayloadRecord(CodemodPayloadRecord):
    __registry__: ClassVar[Mapping[str, type[DiscriminatedPayloadRecord]]]
    discriminator_field_name: ClassVar[str]
    discriminator_label: ClassVar[str]

    @classmethod
    def record_type_for_discriminator(cls, discriminator: str) -> type[Self]:
        if (record_type := cls.__registry__.get(discriminator)) is None or not issubclass(record_type, cls):
            raise ValueError(f'Unsupported {cls.discriminator_label}: {discriminator}')
        return cast(type[Self], record_type)

    @classmethod
    @abstractmethod
    def discriminator_key(cls) -> str:
        raise NotImplementedError

    def to_payload(self) -> PayloadObject:
        return PayloadObject({self.discriminator_field_name: self.discriminator_key(), **super().to_payload()})

    @classmethod
    def accepted_payload_field_names(cls) -> tuple[str, ...]:
        return (cls.discriminator_field_name, *super().accepted_payload_field_names())

    @classmethod
    def from_json_value(cls, value: PayloadValue) -> Self:
        payload = cls.payload_fields(value)
        record_type = cls.record_type_for_discriminator(RequiredStringPayloadValueCodec().read(payload, cls.discriminator_field_name))
        record_type.require_supported_payload_fields(payload)
        return record_type.from_payload_fields(payload)


@dataclass(frozen=True)
class DefaultedStringPayloadValueCodec(StringPayloadValueCodec[StringPayloadValueT]):
    missing_value: str

    def value_when_missing(self, field_name):
        return self.missing_value

    def serialize_missing(self):
        return None


@dataclass(frozen=True)
class EmptyDefaultStringPayloadValueCodec(StringPayloadValueCodec[StringPayloadValueT]):
    missing_value: str = ''

    def validate_present_value(self, value, field_name):
        return None

    def value_when_missing(self, field_name):
        return self.missing_value

    def serialize_missing(self):
        return None

@dataclass(frozen=True)
class OptionalStringPayloadValueCodec(StringPayloadValueCodec[StringPayloadValueT]):
    missing_value: str | None = None

    def validate_present_value(self, value, field_name):
        return None

    def value_when_missing(self, field_name):
        return self.missing_value

    def serialize_missing(self):
        return None

class _StrEnumPayloadValueCodec(PayloadValueCodec[PayloadValueT], Generic[StrEnumT, PayloadValueT]):
    enum_type: type[StrEnumT]

    @abstractmethod
    def value_when_missing(self) -> PayloadValueT:
        raise NotImplementedError

    def serialize_missing(self) -> PayloadValue:
        raise TypeError(f'string-enum payload codec requires {self.enum_type.__name__}')

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> PayloadValueT:
        if (value := payload.get(field_name)) is None:
            return self.value_when_missing()
        if not isinstance(value, str):
            raise ValueError(f'Expected string enum field {field_name!r}')
        try:
            return cast(PayloadValueT, self.enum_type(value))
        except ValueError as error:
            raise ValueError(f'Unsupported {field_name!r} value: {value!r}') from error

    def serialize(self, value: object) -> PayloadValue:
        if value is None:
            return self.serialize_missing()
        if not isinstance(value, self.enum_type):
            raise TypeError(f'string-enum payload codec requires {self.enum_type.__name__}')
        return value.value

@dataclass(frozen=True)
class CasePayloadValueCodec(PayloadValueCodec[type[Case]]):
    case_root: type[Case]
    declared_default: type[Case]

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> type[Case]:
        if (value := payload.get(field_name)) is None:
            return self.declared_default
        try:
            return self.case_root.of(value)
        except ValueError as error:
            raise ValueError(f'Unsupported {field_name!r} value: {value!r}') from error

    def serialize(self, value: object) -> PayloadValue:
        if not (isinstance(value, type) and issubclass(value, self.case_root)):
            raise TypeError(f'case payload codec requires a {self.case_root.__name__} case')
        return value.value

@dataclass(frozen=True)
class RequiredStrEnumPayloadValueCodec(_StrEnumPayloadValueCodec[StrEnumT, StrEnumT], Generic[StrEnumT]):
    enum_type: type[StrEnumT]

    def value_when_missing(self) -> StrEnumT:
        raise ValueError(f'Expected string enum field for {self.enum_type.__name__}')

@dataclass(frozen=True)
class StrEnumPayloadValueCodec(_StrEnumPayloadValueCodec[StrEnumT, StrEnumT], Generic[StrEnumT]):
    enum_type: type[StrEnumT]
    declared_default: StrEnumT

    def value_when_missing(self) -> StrEnumT:
        return self.declared_default

@dataclass(frozen=True)
class OptionalStrEnumPayloadValueCodec(_StrEnumPayloadValueCodec[StrEnumT, StrEnumT | None], Generic[StrEnumT]):
    enum_type: type[StrEnumT]

    def value_when_missing(self) -> None:
        return None

    def serialize_missing(self) -> None:
        return None

@dataclass(frozen=True)
class StringArrayPayloadValueCodec(PayloadValueCodec[tuple[str, ...]]):

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> tuple[str, ...]:
        if field_name not in payload or payload[field_name] is None:
            raise ValueError(f'Expected string array field {field_name!r}')
        if not isinstance((value := payload[field_name]), (list, tuple)) or not all((isinstance(item, str) for item in value)):
            raise ValueError(f'Expected string array field {field_name!r}')
        return tuple(cast(Iterable[str], value))

    def serialize(self, value: object) -> PayloadValue:
        if not isinstance(value, (list, tuple)) or not all((isinstance(item, str) for item in value)):
            raise TypeError('string-array payload codec requires string values')
        return tuple(value)

@dataclass(frozen=True)
class OptionalStringArrayPayloadValueCodec(StringArrayPayloadValueCodec):

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> tuple[str, ...]:
        return () if field_name not in payload or payload[field_name] is None else super().read(payload, field_name)

@dataclass(frozen=True)
class BooleanPayloadValueCodec(PayloadValueCodec[bool]):
    declared_default: bool = False

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> bool:
        if field_name not in payload:
            return self.declared_default
        if not isinstance((value := payload[field_name]), bool):
            raise ValueError(f'Expected boolean field {field_name!r}')
        return value

    def serialize(self, value: object) -> PayloadValue:
        if not isinstance(value, bool):
            raise TypeError('boolean payload codec requires a boolean value')
        return value

@dataclass(frozen=True)
class NonNegativeIntegerPayloadValueCodec(PayloadValueCodec[IntegerPayloadValueT], Generic[IntegerPayloadValueT]):

    def value_when_missing(self, field_name: str) -> IntegerPayloadValueT:
        return self._fn_value_when_missing(self, field_name)
    _fn_serialize_missing: object = None
    _fn_value_when_missing: object = None

    def serialize_missing(self) -> PayloadValue:
        if self._fn_serialize_missing is not None:
            return self._fn_serialize_missing()
        raise TypeError('integer payload codec requires a non-negative integer')

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> IntegerPayloadValueT:
        if (value := payload.get(field_name)) is None:
            return self.value_when_missing(field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f'Expected non-negative integer field {field_name!r}')
        return cast(IntegerPayloadValueT, value)

    def serialize(self, value: object) -> PayloadValue:
        if value is None:
            return self.serialize_missing()
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError('integer payload codec requires a non-negative integer')
        return value
IntegerPayloadValueCodec = NonNegativeIntegerPayloadValueCodec(_fn_serialize_missing=lambda: None, _fn_value_when_missing=lambda self, field_name: None)

def _requiredintegerpayloadvaluecodec_value_when_missing(self, field_name: str) -> int:
    raise ValueError(f'Expected non-negative integer field {field_name!r}')
RequiredIntegerPayloadValueCodec = NonNegativeIntegerPayloadValueCodec(_fn_value_when_missing=_requiredintegerpayloadvaluecodec_value_when_missing)

def _objectpayloadvaluecodec_serialize(self, value: object) -> PayloadValue:
    if not isinstance(value, Mapping):
        raise TypeError('object payload codec requires a mapping value')
    return PayloadObject(value)

def _objectpayloadvaluecodec_read(self, payload: Mapping[str, PayloadValue], field_name: str) -> Mapping[str, PayloadValue]:
    if not isinstance((value := payload.get(field_name)), Mapping):
        raise ValueError(f'Expected object field {field_name!r}')
    return value
ObjectPayloadValueCodec = PayloadValueCodec(_fn_serialize=_objectpayloadvaluecodec_serialize, _fn_read=_objectpayloadvaluecodec_read)

def _linearraypayloadvaluecodec_read(self, payload: Mapping[str, PayloadValue], field_name: str) -> tuple[int, ...]:
    if not (lines := tuple((RequiredIntegerPayloadValueCodec().read({field_name: line}, field_name) for line in cast(tuple[PayloadValue, ...], payload.get(field_name) or ())))):
        raise ValueError(f'Expected non-empty line array field {field_name!r}')
    return lines
LineArrayPayloadValueCodec = PayloadValueCodec(_fn_serialize=lambda self, value: tuple((RequiredIntegerPayloadValueCodec().serialize(line) for line in cast(tuple[int, ...], value))), _fn_read=_linearraypayloadvaluecodec_read)

def _sourcelinepayloadvaluecodec_serialize(self, value: object) -> PayloadValue:
    if not isinstance(value, SourceLineReference):
        raise TypeError('source line payload codec requires a SourceLineReference')
    return PayloadObject({'file_path': value.file_path, 'line': value.line})

def _sourcelinepayloadvaluecodec_read(self, payload: Mapping[str, PayloadValue], field_name: str) -> SourceLineReference:
    value = ObjectPayloadValueCodec().read(payload, field_name)
    return SourceLineReference(file_path=RequiredStringPayloadValueCodec().read(value, 'file_path'), line=RequiredIntegerPayloadValueCodec().read(value, 'line'))
SourceLinePayloadValueCodec = PayloadValueCodec(_fn_serialize=_sourcelinepayloadvaluecodec_serialize, _fn_read=_sourcelinepayloadvaluecodec_read)
PayloadRecordT = TypeVar('PayloadRecordT', bound=CodemodPayloadRecord)

@dataclass(frozen=True)
class PayloadRecordArrayValueCodec(PayloadValueCodec[tuple[PayloadRecordT, ...]], Generic[PayloadRecordT]):
    record_type: type[PayloadRecordT]

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> tuple[PayloadRecordT, ...]:
        if (value := payload.get(field_name)) is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError(f'Expected record array field {field_name!r}')
        return tuple((self.record_type.from_json_value(item) for item in value))

    def nested_records(self, value: object) -> tuple[PayloadRecordT, ...]:
        if not isinstance(value, (list, tuple)) or not all((isinstance(item, self.record_type) for item in value)):
            raise TypeError(f'record-array payload codec requires {self.record_type.__name__} values')
        return tuple(value)

    def serialize(self, value: object) -> PayloadValue:
        serialized: list[PayloadValue] = []
        for index, item in enumerate(self.nested_records(value)):
            try:
                serialized.append(native_payload_object(item))
            except (ValueError, TypeError) as exc:
                raise type(exc)(f'[{index}] {exc}') from exc
        return tuple(serialized)


def native_payload_value(value: object, *, skip_root_to_payload: bool = False) -> PayloadValue:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Enum):
        return cast(PayloadValue, value.value)
    if not skip_root_to_payload and isinstance(value, DataclassPayloadProjection):
        return value.to_payload()
    if not skip_root_to_payload and hasattr(value, 'to_payload') and callable(getattr(value, 'to_payload')):
        return cast(PayloadValue, value.to_payload())
    if isinstance(value, Mapping):
        return PayloadObject({str(k): native_payload_value(v) for k, v in value.items()})
    if isinstance(value, (tuple, list, set, frozenset)):
        return tuple(native_payload_value(item) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        return PayloadObject({f.name: native_payload_value(getattr(value, f.name)) for f in dataclass_fields(value)})
    return str(value)


def native_payload_object(value: object, *, skip_root_to_payload: bool = False) -> PayloadObject:
    projected = native_payload_value(value, skip_root_to_payload=skip_root_to_payload)
    if not isinstance(projected, Mapping):
        raise TypeError(f'Expected mapping payload from {type(value).__name__}, got {type(projected).__name__}')
    return PayloadObject(projected)

@dataclass(frozen=True)
class PayloadFieldDeclaration(Generic[PayloadValueT]):
    codec: PayloadValueCodec[PayloadValueT]
    field_name: str | None = None
_PAYLOAD_FIELD_DECLARATION = object()

def codemod_payload_field(codec: PayloadValueCodec[PayloadValueT], *, field_name: str | None=None, default: PayloadValueT | object=MISSING, default_factory: Callable[[], PayloadValueT] | object=MISSING) -> PayloadValueT:
    return declared_dataclass_field({_PAYLOAD_FIELD_DECLARATION: PayloadFieldDeclaration(codec=codec, field_name=field_name)}, default=default, default_factory=default_factory)

@dataclass(frozen=True)
class PayloadBinding(Generic[PayloadOwnerT, PayloadValueT]):
    field_name: str
    constructor_argument_name: str
    codec: PayloadValueCodec[PayloadValueT]
    declares_default: bool = False

    def nested_records(self, owner: PayloadOwnerT) -> tuple[DataclassPayloadProjection, ...]:
        return self.codec.nested_records(getattr(owner, self.constructor_argument_name))

    def constructor_kwargs(self, payload: Mapping[str, PayloadValue]) -> dict[str, PayloadValueT]:
        return {} if self.declares_default and (not any((name in payload for name in self.payload_field_names))) else {self.constructor_argument_name: self.codec.read(payload, self.field_name)}

    def payload_items(self, owner: PayloadOwnerT, *, omit_none: bool=False) -> tuple[tuple[str, PayloadValue], ...]:
        value = getattr(owner, self.constructor_argument_name)
        try:
            return self.codec.payload_items(value, self.field_name, omit_none=omit_none)
        except (ValueError, TypeError) as exc:
            if str(exc).startswith((prefix := f'{type(owner).__name__}.{self.field_name}: ')):
                raise
            raise type(exc)(f'{prefix}{exc}') from exc

    @property
    def payload_field_names(self) -> tuple[str, ...]:
        return self.codec.payload_field_names(self.field_name)

@dataclass(frozen=True)
class OptionalPayloadRecordValueCodec(PayloadValueCodec[PayloadRecordT | None], Generic[PayloadRecordT]):
    record_type: type[PayloadRecordT]

    def read(self, payload: Mapping[str, PayloadValue], field_name: str) -> PayloadRecordT | None:
        if payload.get(field_name) is None:
            return None
        return self.record_type.from_json_value(cast(PayloadValue, ObjectPayloadValueCodec().read(payload, field_name)))

    def serialize(self, value: object) -> PayloadValue:
        if value is None:
            return None
        if not isinstance(value, self.record_type):
            raise TypeError(f'optional record payload codec requires {self.record_type.__name__} or None')
        return value.to_payload()

    def nested_records(self, value: object) -> tuple[CodemodPayloadRecord, ...]:
        return (value,) if isinstance(value, self.record_type) else ()


def _derive_codec_for_annotation(annotation: object, default: object) -> PayloadValueCodec[object] | None:
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        if len((non_none := tuple((arg for arg in args if arg is not NoneType)))) == 1 and len(non_none) < len(args):
            if (inner := non_none[0]) is str:
                return OptionalStringPayloadValueCodec()
            if inner is int:
                return IntegerPayloadValueCodec()
            if isinstance(inner, type) and issubclass(inner, StrEnum):
                return cast(PayloadValueCodec[object], OptionalStrEnumPayloadValueCodec(inner))
            if isinstance(inner, type) and issubclass(inner, CodemodPayloadRecord):
                return cast(PayloadValueCodec[object], OptionalPayloadRecordValueCodec(inner))
        return None
    if origin is tuple and len(args) == 2 and (args[1] is Ellipsis):
        return (OptionalStringArrayPayloadValueCodec() if default == () else StringArrayPayloadValueCodec()) if (elem := args[0]) is str else LineArrayPayloadValueCodec() if elem is int else PayloadRecordArrayValueCodec(elem) if isinstance(elem, type) and issubclass(elem, CodemodPayloadRecord) else None
    res: Any = (RequiredStringPayloadValueCodec() if default is MISSING else EmptyDefaultStringPayloadValueCodec() if default == '' else DefaultedStringPayloadValueCodec(default) if isinstance(default, str) else None) if annotation is str else BooleanPayloadValueCodec(declared_default=default if isinstance(default, bool) else False) if annotation is bool else RequiredIntegerPayloadValueCodec() if annotation is int else SourceLinePayloadValueCodec() if annotation is SourceLineReference else (StrEnumPayloadValueCodec(annotation, default) if default is not MISSING and isinstance(default, annotation) else RequiredStrEnumPayloadValueCodec(annotation)) if isinstance(annotation, type) and issubclass(annotation, StrEnum) else SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=annotation) if isinstance(annotation, type) and issubclass(annotation, CodemodPayloadRecord) else CasePayloadValueCodec(inner_case, default) if origin is type and len(args) == 1 and isinstance((inner_case := args[0]), type) and issubclass(inner_case, Case) and isinstance(default, type) and issubclass(default, Case) else None
    return res

class PayloadBindingSet(tuple[PayloadBinding[PayloadOwnerT, PayloadValueT], ...], Generic[PayloadOwnerT, PayloadValueT]):

    def __new__(cls, bindings: Iterable[PayloadBinding[PayloadOwnerT, PayloadValueT]]=()) -> Self:
        binding_tuple = tuple(bindings)
        cls.require_unique_binding_names(binding_tuple)
        return super().__new__(cls, binding_tuple)

    @classmethod
    def from_dataclass(cls, owner_type: type[PayloadOwnerT]) -> Self:
        resolved_hints: dict[str, object] | None = None
        bindings = []
        for record_field in dataclass_fields(owner_type):
            if (declaration := record_field.metadata.get(_PAYLOAD_FIELD_DECLARATION)) is None:
                if resolved_hints is None:
                    resolved_hints = get_type_hints(owner_type)
                if (derived_codec := _derive_codec_for_annotation(resolved_hints.get(record_field.name), record_field.default)) is None:
                    continue
                declaration = PayloadFieldDeclaration(codec=derived_codec)
            if not isinstance(declaration, PayloadFieldDeclaration):
                raise TypeError(f'Invalid payload field declaration on {owner_type.__name__}.{record_field.name}')
            bindings.append(PayloadBinding(field_name=declaration.field_name or record_field.name, constructor_argument_name=record_field.name, codec=declaration.codec, declares_default=record_field.default is not MISSING or record_field.default_factory is not MISSING))
        return cls(bindings)

    def require_complete_dataclass_fields(self, owner_type: type[PayloadOwnerT]) -> Self:
        expected_field_names = frozenset((record_field.name for record_field in dataclass_fields(owner_type)))
        bound_field_names = frozenset((binding.constructor_argument_name for binding in self))
        missing_field_names = tuple(sorted(expected_field_names - bound_field_names))
        unexpected_field_names = tuple(sorted(bound_field_names - expected_field_names))
        if missing_field_names or unexpected_field_names:
            raise TypeError(f'Incomplete payload field declarations on {owner_type.__name__}: missing={missing_field_names!r}, unexpected={unexpected_field_names!r}')
        return self

    def constructor_kwargs(self, payload: Mapping[str, PayloadValue]) -> dict[str, PayloadValueT]:
        constructor_kwargs: dict[str, PayloadValueT] = {}
        for binding in self:
            constructor_kwargs.update(binding.constructor_kwargs(payload))
        return constructor_kwargs

    def payload(self, owner: PayloadOwnerT, *, omit_none: bool=False) -> PayloadObject:
        return PayloadObject({key: value for binding in self for key, value in binding.payload_items(owner, omit_none=omit_none)})

    def has_field_in(self, payload: Mapping[str, PayloadValue]) -> bool:
        return any((field_name in payload for binding in self for field_name in binding.payload_field_names))

    @property
    def payload_field_names(self) -> tuple[str, ...]:
        return tuple((field_name for binding in self for field_name in binding.payload_field_names))

    @staticmethod
    def require_unique_binding_names(bindings: tuple[PayloadBinding[PayloadOwnerT, PayloadValueT], ...]) -> None:
        for name_kind, names in (('payload field', tuple((field_name for binding in bindings for field_name in binding.payload_field_names))), ('constructor argument', tuple((binding.constructor_argument_name for binding in bindings)))):
            if (duplicate_names := tuple((name for name, count in Counter(names).items() if count > 1))):
                raise ValueError(f"Duplicate {name_kind} binding name(s): {', '.join((repr(name) for name in duplicate_names))}")
