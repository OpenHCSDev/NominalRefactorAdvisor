"""Authenticated disk syntax stamps and the source decoding/parser policy they certify."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
import hashlib
import pickle
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path


@dataclass(frozen=True)
class QuerySourceText:
    """The exact decoded text admitted alongside one query compilation."""

    text: str

    @classmethod
    def read(cls, path: Path) -> QuerySourceText:
        """Capture disk text once under the query decoding policy."""
        return cls(path.read_text(encoding="utf-8", errors="replace"))

    @classmethod
    def digest_only(cls, digest: str) -> QuerySourceText:
        """Retain only the content digest without keeping full source text in memory."""
        carrier = cls("")
        carrier.__dict__["digest"] = digest
        return carrier

    def parse(self, source_path: str) -> ast.Module:
        """Prepare positioned syntax from captured text, never by reopening its file."""
        return ast.parse(self.text, filename=source_path)

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()

    @cached_property
    def lines(self) -> tuple[str, ...]:
        return tuple(self.text.splitlines())

    def numbered_lines(self, start_line: int, end_line: int) -> tuple[str, ...]:
        start = max(start_line - 1, 0)
        stop = min(end_line, len(self.lines))
        return tuple(f"{line:5d} | {self.lines[line - 1]}" for line in range(start + 1, stop + 1))


def decode_pickle_record[Record](
    raw_bytes: bytes, record_type: type[Record], source_label: object
) -> Record:
    """Decode one pickled cache payload and verify its declared runtime type once."""
    raw: object = pickle.loads(raw_bytes)
    if not isinstance(raw, record_type):
        raise TypeError(f"Invalid {record_type.__name__} at {source_label}")
    return raw


class QuerySyntaxInput(ABC):
    """An authenticated location for one original positioned syntax payload."""

    @property
    @abstractmethod
    def cache_key(self) -> str: ...

    @abstractmethod
    def recover_tree(
        self,
        source_text: QuerySourceText,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
    ) -> ast.Module:
        """Recover the positioned AST admitted with this input."""

    def decode_tree(self, syntax: bytes) -> ast.Module:
        """Decode one positioned syntax certificate without retaining its AST."""
        return decode_pickle_record(syntax, ast.Module, self.cache_key)


class QuerySourceSnapshot(ABC):
    """Captured text and the syntax certificate admitted with its module facts."""

    source_text: QuerySourceText

    @property
    @abstractmethod
    def syntax_input(self) -> QuerySyntaxInput: ...

    def recover_snapshot_tree(
        self, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes]
    ) -> ast.Module:
        return self.syntax_input.recover_tree(self.source_text, syntax_bytes_for)


@dataclass(frozen=True)
class _SourceSyntaxStamp:
    mtime_ns: int
    byte_size: int
    source_digest: str

    def matches(self, mtime_ns: int, byte_size: int) -> bool:
        return self.mtime_ns == mtime_ns and self.byte_size == byte_size


_RootSyntaxStamps = declare_record('_RootSyntaxStamps', [('sources', 'dict[str, _SourceSyntaxStamp]')], frozen=False)
