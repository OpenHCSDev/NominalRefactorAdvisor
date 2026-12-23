from __future__ import annotations
import ast
import io
import textwrap
import tokenize
import unicodedata
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import Self, cast
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleFact
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.source_geometry import SourceByteSpan, SourceTextLayout
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from dataclasses import KW_ONLY

@dataclass(frozen=True)
class ReadSource(ABC):
    file_path: str
    parsed_module: ParsedModule
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_line_at: object = None
    _fn_line_of: object = None
    _fn_holder_line: object = None
    _fn_file_offset: object = None
    @cached_property
    def layout(self) -> SourceTextLayout: return SourceTextLayout.of(self.parsed_module.source)
    def offsets_in_parse(self, node: ast.AST) -> tuple[int, int]: return SourceByteSpan.require_node(node).character_offsets(self.layout.lines, self.layout.line_offsets)
    def file_offset(self, offset: int) -> int: return self._fn_file_offset(self, offset)
    def line_of(self, node: ast.AST) -> int: return self._fn_line_of(self, node)
    def node_offsets(self, node: ast.AST) -> tuple[int, int]:
        start, end = self.offsets_in_parse(node)
        return (self.file_offset(start), self.file_offset(end))
    def line_at(self, offset: int) -> int:
        if self._fn_line_at is not None: return self._fn_line_at(self, offset)
        raise AttributeError('line_at')
    def holder_line(self, line: int) -> int:
        if self._fn_holder_line is not None: return self._fn_holder_line(self, line)
        raise AttributeError('holder_line')

def ModuleSource(parsed_module: ParsedModule) -> ReadSource: return ReadSource(parsed_module=parsed_module, file_path=AliasProperty[str]('parsed_module.file_path'), _fn_line_of=lambda self, node: node.lineno, _fn_file_offset=lambda self, offset: offset)
def _embeddedsource_file_offset(self, offset: int) -> int:
    NeedsInput.fail_if(not self._state[2], f'{self.file_path}:{self._state[1].lineno} holds Python source whose characters NRA cannot place back in the file', NeededInput.OPERATION)
    return self._state[2][offset]
def EmbeddedSource(holder: ParsedModule, parsed_module: ParsedModule, literal: ast.Constant, positions: tuple[int, ...]) -> ReadSource: return ReadSource(parsed_module=parsed_module, _state=(holder, literal, positions), file_path=AliasProperty[str]('holder.file_path'), _fn_line_at=lambda self, offset: self._state[1].lineno if not self._state[2] else self._state[0].source.count('\n', 0, self._state[2][offset]) + 1, _fn_line_of=lambda self, node: self.line_at(self.offsets_in_parse(node)[0]), _fn_holder_line=lambda self, line: self.line_at(self.layout.line_offsets[line - 1]), _fn_file_offset=_embeddedsource_file_offset)
@dataclass(frozen=True)
class EmbeddedSources(ParsedModuleFact):
    sources: tuple[ReadSource, ...]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        index = parsed_module.syntax_index
        nodes, parents = index.depth_first_nodes, index.parent_indices
        literals = (
            node
            for position in index.node_indices_by_type.get(ast.Constant, ())
            for node in (nodes[position],)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and "import" in node.value
            # A part of an f-string is a fragment of text the program assembles.
            and not (parents[position] >= 0 and isinstance(nodes[parents[position]], ast.JoinedStr))
        )
        return cls(tuple(source for literal in literals for source in cls.parsed(parsed_module, literal)))
    @staticmethod
    def parsed(holder: ParsedModule, literal: ast.Constant) -> Iterator[ReadSource]:
        value = cast(str, literal.value)
        for text in dict.fromkeys((value, textwrap.dedent(value))):
            try: module = ast.parse(text)
            except SyntaxError: continue
            if not any((isinstance(node, (ast.Import, ast.ImportFrom)) for node in ast.walk(module))): return
            layout = SourceTextLayout.of(holder.source)
            characters = _literal_positions(holder.source, SourceByteSpan.require_node(literal).character_offsets(layout.lines, layout.line_offsets), value)
            yield EmbeddedSource(holder=holder, parsed_module=ParsedModule(path=holder.path, module_name=f'{holder.module_name}:script@{literal.lineno}:{literal.col_offset}', module=module, source=text), literal=literal, positions=_aligned(text, value, characters) if characters else ())
            return

_SIMPLE_ESCAPES = {'\\': '\\', "'": "'", '"': '"', 'a': '\x07', 'b': '\x08', 'f': '\x0c', 'n': '\n', 'r': '\r', 't': '\t', 'v': '\x0b'}

def _literal_positions(source: str, span: tuple[int, int], value: str) -> tuple[int, ...]:
    start, end = span
    decoded: list[str] = []
    positions: list[int] = []
    segment = source[start:end]
    line_starts = [0, *(index + 1 for index, character in enumerate(segment) if character == '\n')]
    try: tokens = tuple(tokenize.generate_tokens(io.StringIO(segment).readline))
    except (tokenize.TokenError, SyntaxError): return ()
    body_end = start
    for token in tokens:
        if token.type != tokenize.STRING: continue
        if 'b' in (prefix := (text := token.string)[:len(text) - len(text.lstrip('rRuUbBfF'))].lower()) or 'f' in prefix: return ()
        opening = text[len(prefix):len(prefix) + 3]
        quote = opening if opening in ('"""', "'''") else text[len(prefix)]
        body = text[len(prefix) + len(quote):len(text) - len(quote)]
        body_start = start + line_starts[token.start[0] - 1] + token.start[1] + len(prefix) + len(quote)
        body_end = body_start + len(body)
        index = 0
        while index < len(body):
            character = body[index]
            following = body[index + 1] if index + 1 < len(body) else ''
            if character != '\\' or 'r' in prefix:
                decoded.append(character)
                positions.append(body_start + index)
                index += 1
            elif following == '\n': index += 2
            elif following in _SIMPLE_ESCAPES:
                decoded.append(_SIMPLE_ESCAPES[following])
                positions.append(body_start + index)
                index += 2
            elif following and following in '01234567':
                window = body[index + 1:index + 4]
                digits = len(window) - len(window.lstrip('01234567'))
                decoded.append(chr(int(body[index + 1:index + 1 + digits], 8)))
                positions.append(body_start + index)
                index += 1 + digits
            elif following and following in 'xuU':
                width = {'x': 2, 'u': 4, 'U': 8}[following]
                decoded.append(chr(int(body[index + 2:index + 2 + width], 16)))
                positions.append(body_start + index)
                index += 2 + width
            elif following == 'N':
                close = body.index('}', index)
                decoded.append(unicodedata.lookup(body[index + 3:close]))
                positions.append(body_start + index)
                index = close + 1
            else:
                decoded.append(character)
                positions.append(body_start + index)
                index += 1
    return () if ''.join(decoded) != value else (*positions, body_end)

def _aligned(text: str, value: str, positions: tuple[int, ...]) -> tuple[int, ...]:
    aligned: list[int] = []
    index = 0
    for character in text:
        while value[index] != character:
            index += 1
        aligned.append(positions[index])
        index += 1
    return (*aligned, positions[-1] if index == len(value) else positions[index])
