from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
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
    text: str
    @classmethod
    def read(cls, path: Path) -> QuerySourceText: return cls(path.read_text(encoding='utf-8', errors='replace'))
    @classmethod
    def digest_only(cls, digest: str) -> QuerySourceText:
        carrier = cls('')
        carrier.__dict__['digest'] = digest
        return carrier
    def parse(self, source_path: str) -> ast.Module: return ast.parse(self.text, filename=source_path)
    @cached_property
    def digest(self) -> str: return hashlib.sha256(self.text.encode('utf-8')).hexdigest()
    @cached_property
    def lines(self) -> tuple[str, ...]: return tuple(self.text.splitlines())
    def numbered_lines(self, start_line: int, end_line: int) -> tuple[str, ...]: return tuple((f'{line:5d} | {self.lines[line - 1]}' for line in range(max(start_line - 1, 0) + 1, min(end_line, len(self.lines)) + 1)))

def decode_pickle_record[Record](raw_bytes: bytes, record_type: type[Record], source_label: object) -> Record:
    if not isinstance((raw := pickle.loads(raw_bytes)), record_type): raise TypeError(f'Invalid {record_type.__name__} at {source_label}')
    return raw

QuerySyntaxInput = declare_member('QuerySyntaxInput', (ABC,), cache_key=property(abstractmethod(lambda self: None)), recover_tree=abstractmethod(lambda self, source_text, syntax_bytes_for: None), decode_tree=lambda self, syntax: decode_pickle_record(syntax, ast.Module, self.cache_key))

QuerySourceSnapshot = declare_member('QuerySourceSnapshot', (ABC,), _annotations={'source_text': 'QuerySourceText'}, syntax_input=property(abstractmethod(lambda self: None)), recover_snapshot_tree=lambda self, syntax_bytes_for: self.syntax_input.recover_tree(self.source_text, syntax_bytes_for))
_SourceSyntaxStamp = declare_record('_SourceSyntaxStamp', [('mtime_ns', 'int'), ('byte_size', 'int'), ('source_digest', 'str')], namespace={'matches': lambda self, mtime_ns, byte_size: self.mtime_ns == mtime_ns and self.byte_size == byte_size})
_RootSyntaxStamps = declare_record('_RootSyntaxStamps', [('sources', 'dict[str, _SourceSyntaxStamp]')], frozen=False)
