from __future__ import annotations
from dataclasses import dataclass
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
@dataclass(frozen=True)
class ReceiverSpan(CodemodPayloadRecord):
    file_path: str
    line: int
    column: int
    end_line: int
    end_column: int
    def contains(self, other): return self.file_path == other.file_path and (self.line, self.column) <= (other.line, other.column) and ((other.end_line, other.end_column) <= (self.end_line, self.end_column))
    @classmethod
    def of(cls, file_path, node): return cls(file_path, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or node.col_offset)
    @property
    def location(self): return f'{self.file_path}:{self.line}:{self.column + 1}:{self.end_line}:{self.end_column}'
