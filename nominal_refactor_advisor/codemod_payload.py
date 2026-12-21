"""Declaration-owned JSON payload semantics for the codemod DSL."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, dataclass
from dataclasses import fields as dataclass_fields
from enum import StrEnum
from functools import lru_cache
from nominal_refactor_advisor.case_root import Case
from types import NoneType, UnionType
from typing import (
    ClassVar,
    Generic,
    Self,
    TypeVar,
    Union,
    cast,
    get_args,
    get_origin,
    get_type_hints,
)

from nominal_refactor_advisor.json_reports import (
    DataclassJsonReport,
    JsonObject,
    JsonValue,
    declared_dataclass_field,
    json_report_object,
)
from nominal_refactor_advisor.registry_identity import (
    RegistryProtocolMixin,
    suffix_trimmed_class_name_registry_key,
)
from nominal_refactor_advisor.source_location import SourceLineReference


class ClassNamedDiscriminatorMixin(RegistryProtocolMixin):
    """Class-name registry keys used as payload discriminators."""

    __key_extractor__ = suffix_trimmed_class_name_registry_key
    registry_key: ClassVar[str]

    @classmethod
    def discriminator_key(cls) -> str:
        return cls.registry_key


PayloadOwnerT = TypeVar("PayloadOwnerT")
PayloadValueT = TypeVar("PayloadValueT")
ResolveInputT = TypeVar("ResolveInputT", contravariant=True)
ResolveOutputT = TypeVar("ResolveOutputT", covariant=True)
StrEnumT = TypeVar("StrEnumT", bound=StrEnum)
StringPayloadValueT = TypeVar("StringPayloadValueT", bound=str | None)
IntegerPayloadValueT = TypeVar("IntegerPayloadValueT", bound=int | None)


class DataclassPayloadProjection(DataclassJsonReport):
    """JSON projection derived completely from nominal dataclass fields."""

    __slots__ = ()

    omit_none_payload_values: ClassVar[bool] = False

    def records_of_type(
        self, record_type: type[PayloadProjectionT],
    ) -> tuple[PayloadProjectionT, ...]:
        """Traverse nominal records through their declared payload codecs."""

        matches = (self,) if isinstance(self, record_type) else ()
        return matches + tuple(
            record
            for binding in self.payload_bindings()
            for child in binding.nested_records(self)
            for record in child.records_of_type(record_type)
        )

    @classmethod
    @lru_cache(maxsize=None)
    def payload_bindings(cls) -> PayloadBindingSet[Self, object]:
        return PayloadBindingSet.from_dataclass(cls).require_complete_dataclass_fields(
            cls
        )

    @classmethod
    def from_payload_fields(cls, payload: Mapping[str, JsonValue]) -> Self:
        """Construct this projection through its declaration-owned bindings."""

        return cls(**cls.payload_bindings().constructor_kwargs(payload))

    @classmethod
    def project_json_object(cls, record: Self) -> JsonObject:
        return cls.payload_bindings().payload(
            record,
            omit_none=cls.omit_none_payload_values,
        )


class CodemodPayloadRecord(DataclassPayloadProjection):
    """Nominal JSON record that owns both decoding and encoding semantics."""

    __slots__ = ()

    @classmethod
    def payload_fields(cls, value: JsonValue) -> Mapping[str, JsonValue]:
        """Read this nominal record's object payload."""

        if not isinstance(value, Mapping):
            raise ValueError(f"{cls.__name__} payload must be an object")
        return cast(Mapping[str, JsonValue], value)

    @classmethod
    def accepted_payload_field_names(cls) -> tuple[str, ...]:
        """Return the complete input schema derived from this declaration."""

        return cls.payload_bindings().payload_field_names

    @classmethod
    def require_supported_payload_fields(
        cls,
        payload: Mapping[str, JsonValue],
    ) -> None:
        """Reject fields absent from this record's declaration-owned schema."""

        unsupported_fields = tuple(
            sorted(set(payload) - set(cls.accepted_payload_field_names()))
        )
        if unsupported_fields:
            raise ValueError(
                f"Unsupported {cls.__name__} payload field(s): "
                f"{', '.join(repr(field) for field in unsupported_fields)}"
            )

    @classmethod
    def from_json_value(cls, value: JsonValue) -> Self:
        """Decode one record through its declaration-owned field bindings."""

        payload = cls.payload_fields(value)
        cls.require_supported_payload_fields(payload)
        return cls.from_payload_fields(payload)


class ResolvableCodemodPayloadRecord(
    CodemodPayloadRecord, Generic[ResolveInputT, ResolveOutputT], ABC
):
    """Nominal payload record that resolves against a typed source context."""

    @abstractmethod
    def resolve(self, target: ResolveInputT) -> ResolveOutputT:
        raise NotImplementedError


class PayloadValueCodec(Generic[PayloadValueT], ABC):
    """Nominal owner of one payload value's wire semantics."""

    @abstractmethod
    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> PayloadValueT:
        raise NotImplementedError

    @abstractmethod
    def serialize(self, value: object) -> JsonValue:
        raise NotImplementedError

    def payload_field_names(self, field_name: str) -> tuple[str, ...]:
        """Return the wire fields projected by this codec."""

        return (field_name,)

    def nested_records(self, value: object) -> tuple[DataclassPayloadProjection, ...]:
        """Scalar codecs expose no child records."""

        return ()

    def payload_items(
        self,
        value: object,
        field_name: str,
        *,
        omit_none: bool = False,
    ) -> tuple[tuple[str, JsonValue], ...]:
        """Project one runtime value into its wire fields."""

        serialized = self.serialize(value)
        if omit_none and serialized is None:
            return ()
        return ((field_name, serialized),)


PayloadProjectionT = TypeVar("PayloadProjectionT", bound=DataclassPayloadProjection)


@dataclass(frozen=True)
class SinglePayloadRecordValueCodecABC(
    PayloadValueCodec[PayloadProjectionT],
    Generic[PayloadProjectionT],
):
    """Own validation and traversal for one declared nominal record."""

    record_type: type[PayloadProjectionT]

    def required_record(self, value: object) -> PayloadProjectionT:
        if not isinstance(value, self.record_type):
            raise TypeError(f"record payload codec requires {self.record_type.__name__}")
        return value

    def serialize(self, value: object) -> JsonValue:
        return json_report_object(self.required_record(value))

    def nested_records(self, value: object) -> tuple[PayloadProjectionT, ...]:
        return (self.required_record(value),)


@dataclass(frozen=True)
class FlattenedPayloadRecordValueCodec(SinglePayloadRecordValueCodecABC[PayloadProjectionT]):
    """Flatten one nested nominal record into its enclosing object payload."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> PayloadProjectionT:
        del field_name
        return self.record_type.from_payload_fields(payload)

    def payload_field_names(self, field_name: str) -> tuple[str, ...]:
        del field_name
        return self.record_type.payload_bindings().payload_field_names

    def payload_items(
        self,
        value: object,
        field_name: str,
        *,
        omit_none: bool = False,
    ) -> tuple[tuple[str, JsonValue], ...]:
        del field_name
        value = self.required_record(value)
        return tuple(
            self.record_type.payload_bindings()
            .payload(value, omit_none=omit_none)
            .items()
        )


class StringPayloadValueCodec(
    PayloadValueCodec[StringPayloadValueT],
    Generic[StringPayloadValueT],
):
    """Shared wire mechanics for the supported nominal string policies."""

    @abstractmethod
    def value_when_missing(self, field_name: str) -> StringPayloadValueT:
        """Return the declared missing-field value or reject its absence."""
        raise NotImplementedError

    def validate_present_value(
        self,
        value: str,
        field_name: str | None,
    ) -> None:
        """Validate one present value under the non-empty string policy."""
        if not value:
            if field_name is None:
                raise ValueError("string payload codec does not permit an empty value")
            raise ValueError(f"Expected non-empty string field {field_name!r}")

    def serialize_missing(self) -> JsonValue:
        """Reject missing values unless a nominal leaf declares them valid."""
        raise TypeError("string payload codec requires a string value")

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> StringPayloadValueT:
        value = payload.get(field_name)
        if value is None:
            return self.value_when_missing(field_name)
        if not isinstance(value, str):
            raise ValueError(f"Expected string field {field_name!r}")
        self.validate_present_value(value, field_name)
        return cast(StringPayloadValueT, value)

    def serialize(self, value: object) -> JsonValue:
        if value is None:
            return self.serialize_missing()
        if not isinstance(value, str):
            raise TypeError("string payload codec requires a string value")
        self.validate_present_value(value, None)
        return value


@dataclass(frozen=True)
class RequiredStringPayloadValueCodec(StringPayloadValueCodec[str]):
    """Require a present, non-empty string payload value."""

    def value_when_missing(self, field_name: str) -> str:
        raise ValueError(f"Expected non-empty string field {field_name!r}")


class DiscriminatedPayloadRecord(CodemodPayloadRecord):
    """Nominal record family selected by one declaration-owned wire key."""

    __registry__: ClassVar[Mapping[str, type[DiscriminatedPayloadRecord]]]
    discriminator_field_name: ClassVar[str]
    discriminator_label: ClassVar[str]

    @classmethod
    def payload_value_codec(cls) -> PayloadRecordValueCodec[Self]:
        """Decode this family through its discriminator, including abstract roots."""
        return PayloadRecordValueCodec(cls)

    @classmethod
    def record_type_for_discriminator(cls, discriminator: str) -> type[Self]:
        """Resolve a registered nominal descendant for one wire key."""

        record_type = cls.__registry__.get(discriminator)
        if record_type is None or not issubclass(record_type, cls):
            raise ValueError(f"Unsupported {cls.discriminator_label}: {discriminator}")
        return cast(type[Self], record_type)

    @classmethod
    @abstractmethod
    def discriminator_key(cls) -> str:
        """Return this concrete declaration's wire key."""

        raise NotImplementedError

    @classmethod
    def accepted_payload_field_names(cls) -> tuple[str, ...]:
        return (
            cls.discriminator_field_name,
            *super().accepted_payload_field_names(),
        )

    @classmethod
    def from_json_value(cls, value: JsonValue) -> Self:
        payload = cls.payload_fields(value)
        discriminator = RequiredStringPayloadValueCodec().read(
            payload,
            cls.discriminator_field_name,
        )
        record_type = cls.record_type_for_discriminator(discriminator)
        record_type.require_supported_payload_fields(payload)
        return record_type.from_payload_fields(payload)

    @classmethod
    def project_json_object(cls, record: Self) -> JsonObject:
        return JsonObject(
            {
                cls.discriminator_field_name: cls.discriminator_key(),
                **cls.payload_bindings().payload(
                    record,
                    omit_none=cls.omit_none_payload_values,
                ),
            }
        )


@dataclass(frozen=True)
class _MissingDefaultStringPayloadValueCodec(
    StringPayloadValueCodec[StringPayloadValueT],
    Generic[StringPayloadValueT],
):
    """Shared missing-value mechanics for declared string policy leaves."""

    missing_value: StringPayloadValueT

    def value_when_missing(self, field_name: str) -> StringPayloadValueT:
        del field_name
        return self.missing_value

    def serialize_missing(self) -> JsonValue:
        return None


@dataclass(frozen=True)
class DefaultedStringPayloadValueCodec(_MissingDefaultStringPayloadValueCodec[str]):
    """Use a declared default when a non-empty string field is absent."""


@dataclass(frozen=True)
class _AllowEmptyDefaultStringPayloadValueCodec(
    _MissingDefaultStringPayloadValueCodec[StringPayloadValueT]
):
    """Accept empty strings and supply a declared default when the field is absent."""

    def validate_present_value(
        self,
        value: str,
        field_name: str | None,
    ) -> None:
        del value, field_name


@dataclass(frozen=True)
class EmptyDefaultStringPayloadValueCodec(
    _AllowEmptyDefaultStringPayloadValueCodec[str]
):
    """Accept empty strings and default an absent field to the empty string."""

    missing_value: str = ""


@dataclass(frozen=True)
class OptionalStringPayloadValueCodec(
    _AllowEmptyDefaultStringPayloadValueCodec[str | None]
):
    """Accept empty strings and optionally default an absent field."""

    missing_value: str | None = None


class _StrEnumPayloadValueCodec(
    PayloadValueCodec[PayloadValueT],
    Generic[StrEnumT, PayloadValueT],
):
    """Shared wire mechanics for typed string-enum payload policies."""

    enum_type: type[StrEnumT]

    @abstractmethod
    def value_when_missing(self) -> PayloadValueT:
        raise NotImplementedError

    def serialize_missing(self) -> JsonValue:
        raise TypeError(f"string-enum payload codec requires {self.enum_type.__name__}")

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> PayloadValueT:
        value = payload.get(field_name)
        if value is None:
            return self.value_when_missing()
        if not isinstance(value, str):
            raise ValueError(f"Expected string enum field {field_name!r}")
        try:
            return cast(PayloadValueT, self.enum_type(value))
        except ValueError as error:
            raise ValueError(f"Unsupported {field_name!r} value: {value!r}") from error

    def serialize(self, value: object) -> JsonValue:
        if value is None:
            return self.serialize_missing()
        if not isinstance(value, self.enum_type):
            raise TypeError(
                f"string-enum payload codec requires {self.enum_type.__name__}"
            )
        return value.value


@dataclass(frozen=True)
class CasePayloadValueCodec(PayloadValueCodec[type[Case]]):
    """One case of a folded family, read from its value and written back as it."""

    case_root: type[Case]
    declared_default: type[Case]

    def read(self, payload: Mapping[str, JsonValue], field_name: str) -> type[Case]:
        value = payload.get(field_name)
        if value is None:
            return self.declared_default
        try:
            return self.case_root.of(value)
        except ValueError as error:
            raise ValueError(f"Unsupported {field_name!r} value: {value!r}") from error

    def serialize(self, value: object) -> JsonValue:
        if not (isinstance(value, type) and issubclass(value, self.case_root)):
            raise TypeError(f"case payload codec requires a {self.case_root.__name__} case")
        return value.value


@dataclass(frozen=True)
class RequiredStrEnumPayloadValueCodec(
    _StrEnumPayloadValueCodec[StrEnumT, StrEnumT],
    Generic[StrEnumT],
):
    """Require one present member of a declared string-enum authority."""

    enum_type: type[StrEnumT]

    def value_when_missing(self) -> StrEnumT:
        raise ValueError(
            f"Expected string enum field for {self.enum_type.__name__}"
        )


@dataclass(frozen=True)
class StrEnumPayloadValueCodec(
    _StrEnumPayloadValueCodec[StrEnumT, StrEnumT],
    Generic[StrEnumT],
):
    """Typed string-enum payload semantics with a declared default."""

    enum_type: type[StrEnumT]
    declared_default: StrEnumT

    def value_when_missing(self) -> StrEnumT:
        return self.declared_default


@dataclass(frozen=True)
class OptionalStrEnumPayloadValueCodec(
    _StrEnumPayloadValueCodec[StrEnumT, StrEnumT | None],
    Generic[StrEnumT],
):
    """Optional typed string-enum payload semantics."""

    enum_type: type[StrEnumT]

    def value_when_missing(self) -> None:
        return None

    def serialize_missing(self) -> None:
        return None


@dataclass(frozen=True)
class StringArrayPayloadValueCodec(PayloadValueCodec[tuple[str, ...]]):
    """Required array-of-string payload semantics."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> tuple[str, ...]:
        if field_name not in payload or payload[field_name] is None:
            raise ValueError(f"Expected string array field {field_name!r}")
        value = payload[field_name]
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, str) for item in value
        ):
            raise ValueError(f"Expected string array field {field_name!r}")
        return tuple(value)

    def serialize(self, value: object) -> JsonValue:
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, str) for item in value
        ):
            raise TypeError("string-array payload codec requires string values")
        return tuple(value)


@dataclass(frozen=True)
class OptionalStringArrayPayloadValueCodec(StringArrayPayloadValueCodec):
    """Array-of-string payload semantics with an empty missing-field value."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> tuple[str, ...]:
        if field_name not in payload or payload[field_name] is None:
            return ()
        return super().read(payload, field_name)


@dataclass(frozen=True)
class BooleanPayloadValueCodec(PayloadValueCodec[bool]):
    """Optional boolean payload semantics with one declared default."""

    declared_default: bool = False

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> bool:
        if field_name not in payload:
            return self.declared_default
        value = payload[field_name]
        if not isinstance(value, bool):
            raise ValueError(f"Expected boolean field {field_name!r}")
        return value

    def serialize(self, value: object) -> JsonValue:
        if not isinstance(value, bool):
            raise TypeError("boolean payload codec requires a boolean value")
        return value


@dataclass(frozen=True)
class NonNegativeIntegerPayloadValueCodec(
    PayloadValueCodec[IntegerPayloadValueT],
    Generic[IntegerPayloadValueT],
):
    """Shared wire mechanics for non-negative integer payload values."""

    @abstractmethod
    def value_when_missing(self, field_name: str) -> IntegerPayloadValueT:
        """Return the declared missing-field value or reject its absence."""
        raise NotImplementedError

    def serialize_missing(self) -> JsonValue:
        """Reject a missing value unless a leaf declares it valid."""
        raise TypeError("integer payload codec requires a non-negative integer")

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> IntegerPayloadValueT:
        value = payload.get(field_name)
        if value is None:
            return self.value_when_missing(field_name)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Expected non-negative integer field {field_name!r}")
        return cast(IntegerPayloadValueT, value)

    def serialize(self, value: object) -> JsonValue:
        if value is None:
            return self.serialize_missing()
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise TypeError("integer payload codec requires a non-negative integer")
        return value


@dataclass(frozen=True)
class IntegerPayloadValueCodec(NonNegativeIntegerPayloadValueCodec[int | None]):
    """Optional non-negative integer payload semantics."""

    def value_when_missing(self, field_name: str) -> int | None:
        del field_name
        return None

    def serialize_missing(self) -> JsonValue:
        return None


@dataclass(frozen=True)
class RequiredIntegerPayloadValueCodec(NonNegativeIntegerPayloadValueCodec[int]):
    """Require a present non-negative integer payload value."""

    def value_when_missing(self, field_name: str) -> int:
        raise ValueError(f"Expected non-negative integer field {field_name!r}")


@dataclass(frozen=True)
class ObjectPayloadValueCodec(PayloadValueCodec[Mapping[str, JsonValue]]):
    """Required JSON-object payload semantics."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> Mapping[str, JsonValue]:
        value = payload.get(field_name)
        if not isinstance(value, Mapping):
            raise ValueError(f"Expected object field {field_name!r}")
        return value

    def serialize(self, value: object) -> JsonValue:
        if not isinstance(value, Mapping):
            raise TypeError("object payload codec requires a mapping value")
        return JsonObject(value)


@dataclass(frozen=True)
class LineArrayPayloadValueCodec(PayloadValueCodec[tuple[int, ...]]):
    """A non-empty array of source line numbers, each a positive integer."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> tuple[int, ...]:
        lines = tuple(
            RequiredIntegerPayloadValueCodec().read({field_name: line}, field_name)
            for line in cast(tuple[JsonValue, ...], payload.get(field_name) or ())
        )
        if not lines:
            raise ValueError(f"Expected non-empty line array field {field_name!r}")
        return lines

    def serialize(self, value: object) -> JsonValue:
        return tuple(
            RequiredIntegerPayloadValueCodec().serialize(line)
            for line in cast(tuple[int, ...], value)
        )


@dataclass(frozen=True)
class SourceLinePayloadValueCodec(PayloadValueCodec[SourceLineReference]):
    """One source file and line, carried as `{"file_path": ..., "line": ...}`."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> SourceLineReference:
        value = ObjectPayloadValueCodec().read(payload, field_name)
        return SourceLineReference(
            file_path=RequiredStringPayloadValueCodec().read(value, "file_path"),
            line=RequiredIntegerPayloadValueCodec().read(value, "line"),
        )

    def serialize(self, value: object) -> JsonValue:
        if not isinstance(value, SourceLineReference):
            raise TypeError("source line payload codec requires a SourceLineReference")
        return JsonObject({"file_path": value.file_path, "line": value.line})


PayloadRecordT = TypeVar("PayloadRecordT", bound=CodemodPayloadRecord)


@dataclass(frozen=True)
class PayloadRecordValueCodec(
    SinglePayloadRecordValueCodecABC[PayloadRecordT],
):
    """Required object payload decoded by its nominal record declaration."""

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> PayloadRecordT:
        value = ObjectPayloadValueCodec().read(payload, field_name)
        return self.record_type.from_json_value(cast(JsonValue, value))


@dataclass(frozen=True)
class PayloadRecordArrayValueCodec(
    PayloadValueCodec[tuple[PayloadRecordT, ...]],
    Generic[PayloadRecordT],
):
    """Optional array whose nominal record type owns each JSON object."""

    record_type: type[PayloadRecordT]

    def read(
        self,
        payload: Mapping[str, JsonValue],
        field_name: str,
    ) -> tuple[PayloadRecordT, ...]:
        value = payload.get(field_name)
        if value is None:
            return ()
        if not isinstance(value, (list, tuple)):
            raise ValueError(f"Expected record array field {field_name!r}")
        return tuple(self.record_type.from_json_value(item) for item in value)

    def nested_records(self, value: object) -> tuple[PayloadRecordT, ...]:
        if not isinstance(value, (list, tuple)) or not all(
            isinstance(item, self.record_type) for item in value
        ):
            raise TypeError(
                f"record-array payload codec requires {self.record_type.__name__} "
                "values"
            )
        return tuple(value)

    def serialize(self, value: object) -> JsonValue:
        serialized: list[JsonValue] = []
        for index, item in enumerate(self.nested_records(value)):
            try:
                serialized.append(json_report_object(item))
            except (ValueError, TypeError) as exc:
                raise type(exc)(f"[{index}] {exc}") from exc
        return tuple(serialized)


@dataclass(frozen=True)
class PayloadFieldDeclaration(Generic[PayloadValueT]):
    """Wire semantics owned by one dataclass constructor field."""

    codec: PayloadValueCodec[PayloadValueT]
    field_name: str | None = None


_PAYLOAD_FIELD_DECLARATION = object()


def codemod_payload_field(
    codec: PayloadValueCodec[PayloadValueT],
    *,
    field_name: str | None = None,
    default: PayloadValueT | object = MISSING,
    default_factory: Callable[[], PayloadValueT] | object = MISSING,
) -> PayloadValueT:
    """Declare a constructor field and its derived codemod wire projection."""

    return declared_dataclass_field(
        {
            _PAYLOAD_FIELD_DECLARATION: PayloadFieldDeclaration(
                codec=codec,
                field_name=field_name,
            )
        },
        default=default,
        default_factory=default_factory,
    )


@dataclass(frozen=True)
class PayloadBinding(Generic[PayloadOwnerT, PayloadValueT]):
    """Derived JSON-to-constructor binding for one DSL payload field."""

    field_name: str
    constructor_argument_name: str
    codec: PayloadValueCodec[PayloadValueT]
    declares_default: bool = False

    def nested_records(self, owner: PayloadOwnerT) -> tuple[DataclassPayloadProjection, ...]:
        return self.codec.nested_records(getattr(owner, self.constructor_argument_name))

    def constructor_kwargs(
        self,
        payload: Mapping[str, JsonValue],
    ) -> dict[str, PayloadValueT]:
        """The field read from the payload; a field the payload omits and the
        dataclass declares a default for is left to that default."""

        if self.declares_default and not any(
            name in payload for name in self.payload_field_names
        ):
            return {}
        return {
            self.constructor_argument_name: self.codec.read(payload, self.field_name)
        }

    def payload_items(
        self,
        owner: PayloadOwnerT,
        *,
        omit_none: bool = False,
    ) -> tuple[tuple[str, JsonValue], ...]:
        value = getattr(owner, self.constructor_argument_name)
        try:
            return self.codec.payload_items(
                value,
                self.field_name,
                omit_none=omit_none,
            )
        except (ValueError, TypeError) as exc:
            prefix = f"{type(owner).__name__}.{self.field_name}: "
            if str(exc).startswith(prefix):
                raise
            raise type(exc)(f"{prefix}{exc}") from exc

    @property
    def payload_field_names(self) -> tuple[str, ...]:
        return self.codec.payload_field_names(self.field_name)


def _derive_codec_for_annotation(
    annotation: object,
    default: object,
) -> PayloadValueCodec[object] | None:
    """Derive the canonical payload codec directly from a dataclass field annotation."""

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin in (Union, UnionType):
        non_none = tuple(arg for arg in args if arg is not NoneType)
        if len(non_none) == 1 and len(non_none) < len(args):
            inner = non_none[0]
            if inner is str:
                return OptionalStringPayloadValueCodec()
            if inner is int:
                return IntegerPayloadValueCodec()
            if isinstance(inner, type) and issubclass(inner, StrEnum):
                return OptionalStrEnumPayloadValueCodec(inner)
        return None
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis:
        elem = args[0]
        if elem is str:
            return (
                OptionalStringArrayPayloadValueCodec()
                if default == ()
                else StringArrayPayloadValueCodec()
            )
        if elem is int:
            return LineArrayPayloadValueCodec()
        if isinstance(elem, type) and issubclass(elem, CodemodPayloadRecord):
            return PayloadRecordArrayValueCodec(elem)
        return None
    if annotation is str:
        if default is MISSING:
            return RequiredStringPayloadValueCodec()
        if default == "":
            return EmptyDefaultStringPayloadValueCodec()
        if isinstance(default, str):
            return DefaultedStringPayloadValueCodec(default)
        return None
    if annotation is bool:
        return BooleanPayloadValueCodec(
            declared_default=default if isinstance(default, bool) else False
        )
    if annotation is int:
        return RequiredIntegerPayloadValueCodec()
    if annotation is SourceLineReference:
        return SourceLinePayloadValueCodec()
    if isinstance(annotation, type) and issubclass(annotation, StrEnum):
        if default is not MISSING and isinstance(default, annotation):
            return StrEnumPayloadValueCodec(annotation, default)
        return RequiredStrEnumPayloadValueCodec(annotation)
    if isinstance(annotation, type) and issubclass(annotation, CodemodPayloadRecord):
        return PayloadRecordValueCodec(annotation)
    if origin is type and len(args) == 1:
        inner_case = args[0]
        if (
            isinstance(inner_case, type)
            and issubclass(inner_case, Case)
            and isinstance(default, type)
            and issubclass(default, Case)
        ):
            return CasePayloadValueCodec(inner_case, default)
    return None


class PayloadBindingSet(
    tuple[PayloadBinding[PayloadOwnerT, PayloadValueT], ...],
    Generic[PayloadOwnerT, PayloadValueT],
):
    """Validated projection of declaration-owned payload fields."""

    def __new__(
        cls,
        bindings: Iterable[PayloadBinding[PayloadOwnerT, PayloadValueT]] = (),
    ) -> Self:
        binding_tuple = tuple(bindings)
        cls.require_unique_binding_names(binding_tuple)
        return super().__new__(cls, binding_tuple)

    @classmethod
    def from_dataclass(
        cls,
        owner_type: type[PayloadOwnerT],
    ) -> Self:
        """Derive wire bindings from the owner's declared dataclass fields."""

        resolved_hints: dict[str, object] | None = None
        bindings = []
        for record_field in dataclass_fields(owner_type):
            declaration = record_field.metadata.get(_PAYLOAD_FIELD_DECLARATION)
            if declaration is None:
                if resolved_hints is None:
                    resolved_hints = get_type_hints(owner_type)
                derived_codec = _derive_codec_for_annotation(
                    resolved_hints.get(record_field.name),
                    record_field.default,
                )
                if derived_codec is None:
                    continue
                declaration = PayloadFieldDeclaration(codec=derived_codec)
            if not isinstance(declaration, PayloadFieldDeclaration):
                raise TypeError(
                    f"Invalid payload field declaration on {owner_type.__name__}."
                    f"{record_field.name}"
                )
            bindings.append(
                PayloadBinding(
                    field_name=declaration.field_name or record_field.name,
                    constructor_argument_name=record_field.name,
                    codec=declaration.codec,
                    declares_default=record_field.default is not MISSING
                    or record_field.default_factory is not MISSING,
                )
            )
        return cls(bindings)

    def require_complete_dataclass_fields(
        self,
        owner_type: type[PayloadOwnerT],
    ) -> Self:
        """Fail when a constructor field has no payload declaration."""

        expected_field_names = frozenset(
            record_field.name for record_field in dataclass_fields(owner_type)
        )
        bound_field_names = frozenset(
            binding.constructor_argument_name for binding in self
        )
        missing_field_names = tuple(sorted(expected_field_names - bound_field_names))
        unexpected_field_names = tuple(sorted(bound_field_names - expected_field_names))
        if missing_field_names or unexpected_field_names:
            raise TypeError(
                f"Incomplete payload field declarations on {owner_type.__name__}: "
                f"missing={missing_field_names!r}, unexpected={unexpected_field_names!r}"
            )
        return self

    def constructor_kwargs(
        self,
        payload: Mapping[str, JsonValue],
    ) -> dict[str, PayloadValueT]:
        constructor_kwargs: dict[str, PayloadValueT] = {}
        for binding in self:
            constructor_kwargs.update(binding.constructor_kwargs(payload))
        return constructor_kwargs

    def payload(
        self,
        owner: PayloadOwnerT,
        *,
        omit_none: bool = False,
    ) -> JsonObject:
        payload = {
            key: value
            for binding in self
            for key, value in binding.payload_items(owner, omit_none=omit_none)
        }
        return JsonObject(payload)

    def has_field_in(self, payload: Mapping[str, JsonValue]) -> bool:
        return any(
            field_name in payload
            for binding in self
            for field_name in binding.payload_field_names
        )

    @property
    def payload_field_names(self) -> tuple[str, ...]:
        """Return every wire field projected by the binding set."""

        return tuple(
            field_name for binding in self for field_name in binding.payload_field_names
        )

    @staticmethod
    def require_unique_binding_names(
        bindings: tuple[
            PayloadBinding[PayloadOwnerT, PayloadValueT],
            ...,
        ],
    ) -> None:
        for name_kind, names in (
            (
                "payload field",
                tuple(
                    field_name
                    for binding in bindings
                    for field_name in binding.payload_field_names
                ),
            ),
            (
                "constructor argument",
                tuple(binding.constructor_argument_name for binding in bindings),
            ),
        ):
            duplicate_names = tuple(
                name for name, count in Counter(names).items() if count > 1
            )
            if duplicate_names:
                raise ValueError(
                    f"Duplicate {name_kind} binding name(s): "
                    f"{', '.join(repr(name) for name in duplicate_names)}"
                )
