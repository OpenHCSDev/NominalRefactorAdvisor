"""Declaration-owned JSON report projection."""

from __future__ import annotations

from abc import (
    ABC,
    abstractmethod,
)
from collections import Counter
from collections.abc import (
    Callable,
    Iterable,
    Mapping,
)
from dataclasses import (
    MISSING,
    dataclass,
    field,
)
from dataclasses import (
    fields as dataclass_fields,
)
from enum import StrEnum
from functools import (
    cached_property,
    lru_cache,
    singledispatchmethod,
)
from typing import (
    Self,
    TypeAlias,
    TypeVar,
    cast,
)

from nominal_refactor_advisor.descriptor_algebra import AliasProperty

JsonScalar: TypeAlias = str | int | float | bool | None


class JsonObject(dict[str, "JsonValue"]):
    """Nominal JSON object payload at codemod and CLI boundaries."""


JsonArray: TypeAlias = tuple["JsonValue", ...] | list["JsonValue"]


JsonValue: TypeAlias = JsonScalar | JsonArray | JsonObject


DataclassFieldValueT = TypeVar("DataclassFieldValueT")


ReportOwnerT = TypeVar("ReportOwnerT")


ReportValueT = TypeVar("ReportValueT")


class JsonProjectable:
    """Nominal boundary for owned types that project themselves into JSON values."""

    __slots__ = ()

    def project_json_value(
        self, projection: JsonReportValueProjection
    ) -> JsonValue:
        raise NotImplementedError


class JsonMappingKey(JsonProjectable):
    """Nominal boundary for owned values that project themselves as JSON mapping keys."""

    __slots__ = ()

    def project_json_key(self) -> str:
        raise NotImplementedError


class JsonReport(JsonProjectable, ABC):
    """Nominal boundary for declarations that project to JSON objects."""

    __slots__ = ()

    @classmethod
    @abstractmethod
    def project_json_object(cls, report: Self) -> JsonObject:
        """Project one instance through its nominal declaration's JSON policy."""

        raise NotImplementedError

    def project_json_value(
        self, projection: JsonReportValueProjection
    ) -> JsonObject:
        del projection
        return json_report_object(self)


class JsonText(JsonMappingKey, ABC):
    """A value whose JSON form is the text it declares, as a mapping key or a value."""

    @property
    @abstractmethod
    def text(self) -> str:
        raise NotImplementedError

    def project_json_value(self, projection: JsonReportValueProjection) -> str:
        del projection
        return self.text

    def project_json_key(self) -> str:
        return self.text


class DataclassJsonRow(JsonProjectable, ABC):
    """A record whose JSON form is the array of its field values, in declaration order."""

    def project_json_value(
        self, projection: JsonReportValueProjection
    ) -> tuple[JsonValue, ...]:
        return tuple(
            projection.project(getattr(self, record_field.name))
            for record_field in dataclass_fields(self)
        )


class JsonReportValueProjection:
    """Project the closed JSON value algebra through nominal runtime types."""

    def project(self, value: object) -> JsonValue:
        value_type = type(value)
        if (
            value_type is str
            or value_type is int
            or value_type is bool
            or value_type is float
            or value is None
        ):
            return cast(JsonScalar, value)
        if value_type is tuple:
            return tuple(self.project(item) for item in cast(tuple[object, ...], value))
        if value_type is list:
            return [self.project(item) for item in cast(list[object], value)]
        if value_type is dict:
            return JsonObject(
                {
                    (
                        key
                        if type(key) is str
                        else self.mapping_key(key)
                    ): self.project(item)
                    for key, item in cast(dict[object, object], value).items()
                }
            )
        if isinstance(value, JsonProjectable):
            return value.project_json_value(self)
        if isinstance(value, StrEnum):
            return value.value
        return self._project_dispatch(value)

    @singledispatchmethod
    def _project_dispatch(self, value: object) -> JsonValue:
        raise TypeError(
            f"No JSON report projection is declared for {type(value).__name__}"
        )

    @_project_dispatch.register
    def _project_scalar(self, value: JsonScalar) -> JsonScalar:
        return value

    @_project_dispatch.register
    def _project_enum(self, value: StrEnum) -> str:
        return value.value

    @_project_dispatch.register
    def _project_tuple(self, value: tuple) -> tuple[JsonValue, ...]:
        return tuple(self.project(item) for item in value)

    @_project_dispatch.register
    def _project_list(self, value: list) -> list[JsonValue]:
        return [self.project(item) for item in value]

    @_project_dispatch.register
    def _project_frozenset(self, value: frozenset) -> tuple[JsonValue, ...]:
        """JSON has no set: a set's members travel in sorted order."""

        return tuple(sorted(self.project(item) for item in value))

    @_project_dispatch.register
    def _project_mapping(self, value: Mapping) -> JsonObject:
        return JsonObject(
            {
                self.mapping_key(key): self.project(item)
                for key, item in value.items()
            }
        )

    def mapping_key(self, key: object) -> str:
        if type(key) is str:
            return cast(str, key)
        if isinstance(key, JsonMappingKey):
            return key.project_json_key()
        return self._mapping_key_dispatch(key)

    @singledispatchmethod
    def _mapping_key_dispatch(self, key: object) -> str:
        raise TypeError(
            "JSON report mappings require string, StrEnum, case class or JsonText keys"
        )

    @_mapping_key_dispatch.register
    def _string_key(self, key: str) -> str:
        return key

    @_mapping_key_dispatch.register
    def _enum_key(self, key: StrEnum) -> str:
        return key.value


JSON_REPORT_VALUE_PROJECTION = JsonReportValueProjection()


@dataclass(frozen=True)
class JsonReportFieldDeclaration:
    """Output projection semantics attached to one dataclass field."""

    field_name: str | None = None
    included: bool = True
    flattened: bool = False
    omit_none: bool = False


_JSON_REPORT_FIELD_DECLARATION = object()


class JsonReportProperty(property):
    """Property whose output projection is derived through its MRO declaration."""

    def __init__(
        self,
        getter: Callable[[ReportOwnerT], ReportValueT],
        *,
        field_name: str | None = None,
        flattened: bool = False,
        omit_none: bool = False,
    ) -> None:
        super().__init__(getter)
        self.field_name = field_name
        self.flattened = flattened
        self.omit_none = omit_none


class JsonReportCachedProperty(cached_property):
    """Cached property carrying its declaration-owned output projection."""

    def __init__(
        self,
        getter: Callable[[ReportOwnerT], ReportValueT],
        *,
        field_name: str | None = None,
        flattened: bool = False,
        omit_none: bool = False,
    ) -> None:
        super().__init__(getter)
        self.field_name = field_name
        self.flattened = flattened
        self.omit_none = omit_none


@dataclass(frozen=True)
class JsonReportAliasProperty(AliasProperty[ReportValueT]):
    """Report binding that derives its value from another owned attribute."""

    field_name: str | None = None
    flattened: bool = False
    omit_none: bool = False


def json_report_property(
    *,
    field_name: str | None = None,
    flattened: bool = False,
    omit_none: bool = False,
) -> Callable[[Callable[[ReportOwnerT], ReportValueT]], JsonReportProperty]:
    """Declare a computed JSON field on its typed report owner."""

    def declare(
        getter: Callable[[ReportOwnerT], ReportValueT],
    ) -> JsonReportProperty:
        return JsonReportProperty(
            getter,
            field_name=field_name,
            flattened=flattened,
            omit_none=omit_none,
        )

    return declare


def json_report_cached_property(
    *,
    field_name: str | None = None,
    flattened: bool = False,
    omit_none: bool = False,
) -> Callable[[Callable[[ReportOwnerT], ReportValueT]], JsonReportCachedProperty]:
    """Declare a computed JSON field whose runtime value is cached once."""

    def declare(
        getter: Callable[[ReportOwnerT], ReportValueT],
    ) -> JsonReportCachedProperty:
        return JsonReportCachedProperty(
            getter,
            field_name=field_name,
            flattened=flattened,
            omit_none=omit_none,
        )

    return declare


def json_report_alias(
    source_name: str,
    *,
    field_name: str | None = None,
    flattened: bool = False,
    omit_none: bool = False,
) -> JsonReportAliasProperty[ReportValueT]:
    """Declare a JSON field as a derived alias of an owned attribute."""

    return JsonReportAliasProperty(
        source_name=source_name,
        field_name=field_name,
        flattened=flattened,
        omit_none=omit_none,
    )


class DataclassJsonReport(JsonReport, ABC):
    """JSON projection derived from nominal fields and report properties."""

    __slots__ = ()

    @classmethod
    @lru_cache(maxsize=None)
    def report_bindings(cls) -> JsonReportBindingSet:
        return JsonReportBindingSet.from_dataclass(cls)

    @classmethod
    def project_json_object(cls, report: Self) -> JsonObject:
        return cls.report_bindings().payload(report)


class SemanticRecord(DataclassJsonReport, ABC):
    """Semantic record whose JSON projection is derived from its declaration."""


def json_report_object(report: JsonReport) -> JsonObject:
    """Erase one typed report only at an explicit JSON-object boundary."""

    return type(report).project_json_object(report)


def declared_dataclass_field(
    metadata: Mapping[object, object],
    *,
    default: DataclassFieldValueT | object = MISSING,
    default_factory: Callable[[], DataclassFieldValueT] | object = MISSING,
    compare: bool = True,
    repr: bool = True,
) -> DataclassFieldValueT:
    if default is not MISSING and default_factory is not MISSING:
        raise TypeError("declared dataclass fields cannot declare two defaults")
    if default is not MISSING:
        return cast(
            DataclassFieldValueT,
            field(
                default=default,
                metadata=metadata,
                compare=compare,
                repr=repr,
            ),
        )
    if default_factory is not MISSING:
        return cast(
            DataclassFieldValueT,
            field(
                default_factory=cast(
                    Callable[[], DataclassFieldValueT],
                    default_factory,
                ),
                metadata=metadata,
                compare=compare,
                repr=repr,
            ),
        )
    return cast(
        DataclassFieldValueT,
        field(metadata=metadata, compare=compare, repr=repr),
    )


def json_report_field_metadata(
    *,
    field_name: str | None = None,
    included: bool = True,
    flattened: bool = False,
    omit_none: bool = False,
) -> Mapping[object, object]:
    """Build dataclass field metadata declaring output-only JSON semantics."""

    return {
        _JSON_REPORT_FIELD_DECLARATION: JsonReportFieldDeclaration(
            field_name=field_name,
            included=included,
            flattened=flattened,
            omit_none=omit_none,
        )
    }


def json_report_field(
    *,
    field_name: str | None = None,
    included: bool = True,
    flattened: bool = False,
    omit_none: bool = False,
    default: DataclassFieldValueT | object = MISSING,
    default_factory: Callable[[], DataclassFieldValueT] | object = MISSING,
    compare: bool = True,
    repr: bool = True,
) -> DataclassFieldValueT:
    """Declare output-only JSON semantics on one dataclass field."""

    return declared_dataclass_field(
        json_report_field_metadata(
            field_name=field_name,
            included=included,
            flattened=flattened,
            omit_none=omit_none,
        ),
        default=default,
        default_factory=default_factory,
        compare=compare,
        repr=repr,
    )


@dataclass(frozen=True)
class JsonReportBinding:
    """One declaration-derived runtime value to JSON field projection."""

    source_name: str
    field_name: str
    flattened: bool = False
    omit_none: bool = False

    def payload_items(self, owner: object) -> tuple[tuple[str, JsonValue], ...]:
        source_value = getattr(owner, self.source_name)
        if self.omit_none and source_value is None:
            return ()
        value = JSON_REPORT_VALUE_PROJECTION.project(source_value)
        if not self.flattened:
            return ((self.field_name, value),)
        if not isinstance(value, Mapping):
            raise TypeError(
                f"Flattened JSON report field {self.source_name!r} must project "
                "to an object"
            )
        return tuple((str(key), item) for key, item in value.items())


class JsonReportBindingSet(tuple[JsonReportBinding, ...]):
    """MRO-derived JSON field bindings for one output-only report."""

    def __new__(
        cls,
        bindings: Iterable[JsonReportBinding] = (),
    ) -> Self:
        binding_tuple = tuple(bindings)
        explicit_names = tuple(
            binding.field_name for binding in binding_tuple if not binding.flattened
        )
        duplicate_names = tuple(
            sorted(name for name, count in Counter(explicit_names).items() if count > 1)
        )
        if duplicate_names:
            raise TypeError(
                f"Duplicate JSON report field declaration(s): {duplicate_names!r}"
            )
        return super().__new__(cls, binding_tuple)

    @classmethod
    def from_dataclass(cls, owner_type: type[object]) -> Self:
        bindings: list[JsonReportBinding] = []
        for record_field in dataclass_fields(owner_type):
            declaration = record_field.metadata.get(_JSON_REPORT_FIELD_DECLARATION)
            if declaration is not None and not isinstance(
                declaration,
                JsonReportFieldDeclaration,
            ):
                raise TypeError(
                    f"Invalid JSON report field declaration on "
                    f"{owner_type.__name__}.{record_field.name}"
                )
            if isinstance(declaration, JsonReportFieldDeclaration):
                if not declaration.included:
                    continue
                field_name = declaration.field_name or record_field.name
                flattened = declaration.flattened
                omit_none = declaration.omit_none
            else:
                field_name = record_field.name
                flattened = False
                omit_none = False
            bindings.append(
                JsonReportBinding(
                    source_name=record_field.name,
                    field_name=field_name,
                    flattened=flattened,
                    omit_none=omit_none,
                )
            )
        declared_property_names: set[str] = set()
        for owner in owner_type.__mro__:
            for member_name, member in owner.__dict__.items():
                if member_name in declared_property_names or not isinstance(
                    member,
                    (
                        JsonReportProperty,
                        JsonReportCachedProperty,
                        JsonReportAliasProperty,
                    ),
                ):
                    continue
                declared_property_names.add(member_name)
                bindings.append(
                    JsonReportBinding(
                        source_name=member_name,
                        field_name=member.field_name or member_name,
                        flattened=member.flattened,
                        omit_none=member.omit_none,
                    )
                )
        return cls(bindings)

    def payload(self, owner: object) -> JsonObject:
        payload = JsonObject()
        project = JSON_REPORT_VALUE_PROJECTION.project
        for binding in self:
            source_value = getattr(owner, binding.source_name)
            if binding.omit_none and source_value is None:
                continue
            value = project(source_value)
            if not binding.flattened:
                field_name = binding.field_name
                if field_name in payload:
                    raise TypeError(
                        f"Duplicate projected JSON report field {field_name!r}"
                    )
                payload[field_name] = value
                continue
            if not isinstance(value, Mapping):
                raise TypeError(
                    f"Flattened JSON report field {binding.source_name!r} must project "
                    "to an object"
                )
            for key, item in value.items():
                field_name = str(key)
                if field_name in payload:
                    raise TypeError(
                        f"Duplicate projected JSON report field {field_name!r}"
                    )
                payload[field_name] = item
        return payload
