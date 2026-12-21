from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
)


ReceiverSpan = declare_record('ReceiverSpan', [('file_path', 'str'), ('line', 'int'), ('column', 'int'), ('end_line', 'int'), ('end_column', 'int')], _bases=(CodemodPayloadRecord,), namespace={'contains': lambda self, other: self.file_path == other.file_path and (self.line, self.column) <= (other.line, other.column) and ((other.end_line, other.end_column) <= (self.end_line, self.end_column)), 'of': classmethod(lambda cls, file_path, node: cls(file_path, node.lineno, node.col_offset, node.end_lineno or node.lineno, node.end_col_offset or node.col_offset)), 'location': property(lambda self: f'{self.file_path}:{self.line}:{self.column + 1}:{self.end_line}:{self.end_column}')})
