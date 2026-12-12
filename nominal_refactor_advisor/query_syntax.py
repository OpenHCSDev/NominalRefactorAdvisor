"""Authenticated disk syntax stamps and the source decoding/parser policy they certify."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class _SourceSyntaxStamp:
    mtime_ns: int
    byte_size: int
    syntax_digest: str

    def matches(self, mtime_ns: int, byte_size: int) -> bool:
        return self.mtime_ns == mtime_ns and self.byte_size == byte_size

    @staticmethod
    def read_tree(path: Path, source_path: str) -> ast.Module:
        """The decoding and positioned syntax policy authenticated by disk stamps."""
        text = path.read_text(encoding="utf-8", errors="replace")
        return ast.parse(text, filename=source_path)


@dataclass
class _RootSyntaxStamps:
    """Only checked disk syntax identities; never another copy of module facts."""

    sources: dict[str, _SourceSyntaxStamp]
