from __future__ import annotations
import keyword
from collections.abc import Mapping
from dataclasses import MISSING, Field, fields
from typing import Any, ClassVar, Self

class MappingRecord:
    __dataclass_fields__: ClassVar[dict[str, Field[Any]]]
    MISSING_KEY: ClassVar[object] = object()
    @staticmethod
    def mapping_key(field_name: str) -> str: return stem if (stem := field_name.removesuffix('_')) != field_name and keyword.iskeyword(stem) else field_name
    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> Self:
        values: dict[str, object] = {}
        for record_field in fields(cls):
            if (key := cls.mapping_key(record_field.name)) in raw: values[record_field.name] = raw[key]
            elif record_field.default is MISSING and record_field.default_factory is MISSING: raise KeyError(key)
        return cls(**values)
    def required(self, field_name: str) -> object:
        if (value := getattr(self, field_name)) is self.MISSING_KEY: raise KeyError(self.mapping_key(field_name))
        return value
