from __future__ import annotations
from nominal_refactor_advisor.case_root import SemanticRecord
import hashlib
from dataclasses import dataclass
from types import FrameType
from typing import Self
from nominal_refactor_advisor.cache_checkout import checkout_identity_text
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.source_identity import source_path_text

@dataclass(frozen=True, slots=True)
class SourceLineReference:
    file_path: str
    line: int

    def __post_init__(self) -> None:
        object.__setattr__(self, 'file_path', source_path_text(self.file_path))

    @property
    def line_reference(self) -> SourceLineReference:
        return SourceLineReference(file_path=self.file_path, line=self.line)

    @classmethod
    def of_frame(cls, frame: FrameType) -> Self:
        return cls(frame.f_code.co_filename, frame.f_lineno)

@dataclass(frozen=True, slots=True)
class EvidenceSymbol(SemanticRecord):
    value: str

    @property
    def subject(self):
        return self.value.split(':', 1)[0]

@dataclass(frozen=True, slots=True)
class SourceLocation(SourceLineReference, SemanticRecord):
    symbol: str

    @property
    def subject_symbol(self):
        return EvidenceSymbol(self.symbol).subject

    @property
    def subject_key(self):
        return f'{checkout_identity_text(self.file_path)}::{self.symbol}'

@sheddable_lru_cache(maxsize=16384)
def stable_source_location_id(source_location: SourceLocation) -> str:
    return hashlib.blake2s(f'{checkout_identity_text(source_location.file_path)}:{source_location.line}:{source_location.symbol}'.encode('utf-8'), digest_size=5).hexdigest()
