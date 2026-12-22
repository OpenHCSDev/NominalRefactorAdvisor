from __future__ import annotations
import ast
import io
import tokenize
from bisect import bisect_left
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from operator import attrgetter
from pathlib import Path
from typing import ClassVar
from weakref import WeakValueDictionary
from nominal_refactor_advisor.ast_field_decoders import PositionedAstNode, statement_start_line, end_column_offsets, end_line_numbers
from nominal_refactor_advisor.value_graph import FastSlottedState
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@dataclass(frozen=True)
class ClassHeaderSourceSpan:
    node: ast.ClassDef
    source_lines: tuple[str, ...]
    @classmethod
    def from_source(cls, node: ast.ClassDef, source: str) -> ClassHeaderSourceSpan: return cls(node=node, source_lines=tuple(source.splitlines(keepends=True)))
    start_line = AliasProperty[int]('node.lineno')
    @property
    def end_line(self) -> int: return self.end_position[0]
    @cached_property
    def candidate_source(self) -> str: return ''.join(self.source_lines[self.start_line - 1:min((statement_start_line(statement) for statement in self.node.body))])
    @cached_property
    def outer_tokens(self) -> tuple[tokenize.TokenInfo, ...]:
        tokens = []
        for token in unenclosed_python_tokens(tokenize.generate_tokens(io.StringIO(self.candidate_source).readline)):
            tokens.append(token)
            if token.type == tokenize.OP and token.string == ':': return tuple(tokens)
        raise ValueError(f'Cannot resolve class header colon for {self.node.name!r}')
    @property
    def end_position(self) -> tuple[int, int]:
        line, column = self.outer_tokens[-1].end
        return (self.start_line + line - 1, column)
    @cached_property
    def declaration_prefix(self) -> str:
        line, column = next((token for token in self.outer_tokens if token.type == tokenize.OP and token.string in {'(', ':'})).start
        return (''.join(self.source_lines[self.start_line - 1:self.start_line + line - 2]) + self.source_lines[self.start_line + line - 2][:column]).strip()
    @property
    def source(self) -> str:
        line, column = self.end_position
        return ''.join(self.source_lines[self.start_line - 1:line - 1]) + self.source_lines[line - 1][:column]
    @cached_property
    def contains_comment(self) -> bool:
        if '#' not in self.candidate_source: return False
        try: return any((token.type == tokenize.COMMENT for token in tokenize.generate_tokens(io.StringIO(self.source).readline)))
        except tokenize.TokenError: return True
    @cached_property
    def is_class_statement(self) -> bool:
        if self.start_line < 1 or self.start_line > len(self.source_lines): return False
        return (stripped := self.source_lines[self.start_line - 1].lstrip()).startswith('class') and (len(stripped) == 5 or not (stripped[5].isalnum() or stripped[5] == '_'))
    @property
    def is_reconstructible(self) -> bool: return self.is_class_statement and (not self.contains_comment)

def read_source_text(path: Path, *, encoding: str='utf-8') -> str: return path.read_bytes().decode(encoding)

def unenclosed_python_tokens(tokens: Iterable[tokenize.TokenInfo]) -> Iterator[tokenize.TokenInfo]:
    depth = 0
    for token in tokens:
        if depth == 0: yield token
        if token.type == tokenize.OP:
            if token.string in '([{': depth += 1
            elif token.string in ')]}': depth -= 1

@dataclass(frozen=True, slots=True)
class SourceByteSpan(FastSlottedState, CodemodPayloadRecord):
    start_line_index: int
    end_line_index: int
    start_byte: int
    end_byte: int
    @property
    def end_line(self) -> int: return self.end_line_index + 1
    @property
    def start_line(self) -> int: return self.start_line_index + 1
    @classmethod
    def from_node(cls, node: ast.AST) -> SourceByteSpan | None:
        if isinstance(node, (ast.expr, ast.stmt)):
            end_line = node.end_lineno
            end_column = node.end_col_offset
            return cls(start_line_index=node.lineno - 1, end_line_index=end_line - 1, start_byte=node.col_offset, end_byte=end_column) if end_line is not None and end_column is not None else None
        return None if not isinstance(node, PositionedAstNode) else next((cls(start_line_index=node.lineno - 1, end_line_index=end_line - 1, start_byte=node.col_offset, end_byte=end_column) for end_line in end_line_numbers(node) for end_column in end_column_offsets(node)), None)
    @classmethod
    def require_node(cls, node: ast.AST) -> SourceByteSpan:
        if (span := cls.from_node(node)) is None: raise ValueError('AST node has no complete UTF-8 source span')
        return span
    def fits_lines(self, lines: tuple[str, ...]) -> bool: return self.start_line_index >= 0 and self.end_line_index >= self.start_line_index and (self.end_line_index < len(lines))
    @property
    def single_line(self) -> bool: return self.start_line_index == self.end_line_index
    def segment(self, lines: tuple[str, ...]) -> str:
        return self.line_segment(lines[self.start_line_index], start_byte=self.start_byte, end_byte=self.end_byte) if self.single_line else ''.join((self.line_segment(lines[self.start_line_index], start_byte=self.start_byte, end_byte=None), *lines[self.start_line_index + 1:self.end_line_index], self.line_segment(lines[self.end_line_index], start_byte=0, end_byte=self.end_byte)))
    def character_offsets(self, lines: tuple[str, ...], line_offsets: tuple[int, ...]) -> tuple[int, int]: return (line_offsets[self.start_line_index] + self.character_column(lines[self.start_line_index], self.start_byte), line_offsets[self.end_line_index] + self.character_column(lines[self.end_line_index], self.end_byte))
    @staticmethod
    def line_segment(line: str, *, start_byte: int, end_byte: int | None) -> str: return line.encode('utf-8')[start_byte:end_byte].decode('utf-8')
    @staticmethod
    def character_column(line: str, byte_offset: int) -> int: return len(line.encode('utf-8')[:byte_offset].decode('utf-8'))

@dataclass(frozen=True, eq=False)
class SourceTextLayout:
    source: str
    _interned: ClassVar[WeakValueDictionary[str, SourceTextLayout]] = WeakValueDictionary()
    @classmethod
    def of(cls, source: str) -> SourceTextLayout:
        if (layout := cls._interned.get(source)) is None: layout = cls._interned[source] = cls(source)
        return layout
    @cached_property
    def tokens(self) -> tuple[tokenize.TokenInfo, ...]: return tuple(tokenize.generate_tokens(io.StringIO(self.source).readline))
    @cached_property
    def lines(self) -> tuple[str, ...]: return tuple(self.source.splitlines(keepends=True))
    @cached_property
    def line_offsets(self) -> tuple[int, ...]:
        offsets = []
        offset = 0
        for line in self.lines or ('',):
            offsets.append(offset)
            offset += len(line)
        return tuple(offsets)
    @cached_property
    def end_offset(self) -> int: return sum((len(line) for line in self.lines))
    def token_position_offset(self, position: tuple[int, int]) -> int:
        line, column = position
        if line == len(self.line_offsets) + 1 and column == 0: return self.end_offset
        if not 1 <= line <= len(self.line_offsets): raise ValueError(f'Token position is outside source geometry: {position!r}')
        return self.line_offsets[line - 1] + column
    @cached_property
    def token_start_offsets(self) -> tuple[int, ...]: return tuple((self.token_position_offset(token.start) for token in self.tokens))

@dataclass(frozen=True)
class SourceLineSegmentAuthority:
    source: str
    def decorated_node_start_line(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) -> int:
        if not node.decorator_list: return node.lineno
        first = node.decorator_list[0]
        for index in range(bisect_left(self.tokens, (first.lineno, SourceByteSpan.character_column(self.lines[first.lineno - 1], first.col_offset)), key=attrgetter('start')) - 1, -1, -1):
            if (token := self.tokens[index]).exact_type == tokenize.AT: return token.start[0]
        raise ValueError('Decorated declaration has no source decorator marker')
    @cached_property
    def layout(self) -> SourceTextLayout: return SourceTextLayout.of(self.source)
    tokens = AliasProperty[tuple[tokenize.TokenInfo, ...]]('layout.tokens')
    def iter_tokens(self) -> Iterator[tokenize.TokenInfo]: return tokenize.generate_tokens(io.StringIO(self.source).readline)
    lines = AliasProperty[tuple[str, ...]]('layout.lines')
    @cached_property
    def line_ending(self) -> str:
        for line in self.lines:
            if (ending := line[len(line.rstrip('\r\n')):]): return ending
        return '\n'
    def generated_lines(self, source: str) -> tuple[str, ...]: return tuple((line.rstrip('\r\n') + self.line_ending for line in source.splitlines(keepends=True)))
    def segment_for_node(self, node: ast.AST) -> str | None: return None if (span := SourceByteSpan.from_node(node)) is None or not span.fits_lines(self.lines) else span.segment(self.lines)

@dataclass(frozen=True)
class SourceCommentLineIndex:
    comment_lines: frozenset[int]
    is_complete: bool
    @classmethod
    def from_source(cls, source: str) -> SourceCommentLineIndex:
        try: return cls(comment_lines=frozenset((token.start[0] for token in tokenize.generate_tokens(io.StringIO(source).readline) if token.type == tokenize.COMMENT)), is_complete=True)
        except (IndentationError, tokenize.TokenError): return cls(frozenset(), is_complete=False)
    def intersects(self, node: ast.expr | ast.stmt) -> bool:
        end_line = node.end_lineno or node.lineno
        return not self.is_complete or any((node.lineno <= line <= end_line for line in self.comment_lines))
