"""Source coordinates and evidence symbols, independent of analysis execution."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import hashlib
from dataclasses import dataclass
from types import FrameType
from typing import Self

from nominal_refactor_advisor.cache_checkout import checkout_identity_text
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.source_identity import source_path_text


@dataclass(frozen=True, slots=True)
class SourceLineReference:
    """One source file and line reference shared by source evidence records."""

    file_path: str
    line: int

    def __post_init__(self) -> None:
        object.__setattr__(self, "file_path", source_path_text(self.file_path))

    @property
    def line_reference(self) -> SourceLineReference:
        """This file and line alone, apart from whatever else a subclass records."""

        return SourceLineReference(file_path=self.file_path, line=self.line)

    @classmethod
    def of_frame(cls, frame: FrameType) -> Self:
        """Where `frame` is executing: its code's file and its current line."""
        return cls(frame.f_code.co_filename, frame.f_lineno)


EvidenceSymbol = declare_record('EvidenceSymbol', [('value', 'str')], _bases=(SemanticRecord,), slots=True, namespace={'subject': property(lambda self: self.value.split(':', 1)[0])})


SourceLocation = declare_record('SourceLocation', [('symbol', 'str')], _bases=(SourceLineReference, SemanticRecord), slots=True, namespace={'subject_symbol': property(lambda self: EvidenceSymbol(self.symbol).subject), 'subject_key': property(lambda self: f'{checkout_identity_text(self.file_path)}::{self.symbol}')})


@sheddable_lru_cache(maxsize=16_384)
def stable_source_location_id(source_location: SourceLocation) -> str:
    """Return a compact, repeatable id for one source evidence coordinate."""

    payload = (
        f"{checkout_identity_text(source_location.file_path)}:"
        f"{source_location.line}:{source_location.symbol}"
    )
    return hashlib.blake2s(payload.encode("utf-8"), digest_size=5).hexdigest()
