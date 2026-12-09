"""The one decoder of every boundary record NRA's mapping-read decode declares.

NRA copies this module, unchanged, into a package the first time it declares a record there,
and every later record inherits the copy. A record is a frozen dataclass inheriting
`MappingRecord` and declaring only its fields: a field with no default is a key every read
requires, and a field defaulting to `MappingRecord.MISSING_KEY` is a key only some reads
require, through `required`.
"""

from __future__ import annotations

import keyword
from collections.abc import Mapping
from dataclasses import MISSING, Field, fields
from typing import Any, ClassVar, Self


class MappingRecord:
    """Frozen-dataclass mixin decoding one raw mapping by the record's own declared fields."""

    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    MISSING_KEY: ClassVar[object] = object()

    @staticmethod
    def mapping_key(field_name: str) -> str:
        """The raw key a field reads: a keyword key is declared with a trailing underscore."""

        stem = field_name.removesuffix("_")
        return stem if stem != field_name and keyword.iskeyword(stem) else field_name

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> Self:
        """Decode `raw` once: an absent key takes its field's default, or raises `KeyError`
        when the field declares none."""

        values: dict[str, object] = {}
        for record_field in fields(cls):
            key = cls.mapping_key(record_field.name)
            if key in raw:
                values[record_field.name] = raw[key]
            elif record_field.default is MISSING and record_field.default_factory is MISSING:
                raise KeyError(key)
        return cls(**values)

    def required(self, field_name: str) -> object:
        """The field's value; `KeyError` when the raw mapping lacked its key."""

        value: object = getattr(self, field_name)
        if value is self.MISSING_KEY:
            raise KeyError(self.mapping_key(field_name))
        return value
