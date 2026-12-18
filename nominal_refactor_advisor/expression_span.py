from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)


@dataclass(frozen=True)
class ReceiverSpan(CodemodPayloadRecord):
    """Where a probe's receiver expression is, as the type checker addresses it."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    column: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    end_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    end_column: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def contains(self, other: ReceiverSpan) -> bool:
        """Whether the other expression lies completely within this one."""
        return (
            self.file_path == other.file_path
            and (self.line, self.column) <= (other.line, other.column)
            and (other.end_line, other.end_column) <= (self.end_line, self.end_column)
        )

    @classmethod
    def of(cls, file_path: str, node: ast.expr) -> ReceiverSpan:
        return cls(
            file_path,
            node.lineno,
            node.col_offset,
            node.end_lineno or node.lineno,
            node.end_col_offset or node.col_offset,
        )

    @property
    def location(self) -> str:
        """`file:line:column:end_line:end_column`, one-based columns, end inclusive."""

        return (
            f"{self.file_path}:{self.line}:{self.column + 1}:"
            f"{self.end_line}:{self.end_column}"
        )
