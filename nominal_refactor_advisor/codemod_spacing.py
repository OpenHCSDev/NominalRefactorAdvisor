from collections.abc import Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.taxonomy import AttributedStrEnum

class SourceInsertionLayer(AttributedStrEnum):
    IMPORTS = ('imports', False)
    CLASS_MEMBER = ('class_member', True)
    MODULE_CONSTANT = ('module_constant', True)
    BODY = ('body', True)
    _overlaps_class_definitions: bool
    @property
    def rank(self) -> int: return tuple(type(self)).index(self)
    def sort_bucket(self, *, indentation: int, attaches_to_following: bool) -> tuple[int, int, int, int]: return (0 if not self._overlaps_class_definitions else 1, -indentation, 1 if attaches_to_following else 0, self.rank)
    @property
    def commutes_within_layer(self) -> bool: return self in {SourceInsertionLayer.MODULE_CONSTANT, SourceInsertionLayer.CLASS_MEMBER}
    def collect_overlapping_class_symbols(self, start_line: int, end_line: int, class_spans: Sequence[tuple[int, int, str]], touched_classes: set[str]) -> None:
        if not self._overlaps_class_definitions: return
        for cs, ce, csym in class_spans:
            if cs - 2 <= end_line and start_line <= ce + 1: touched_classes.add(csym)

class SourceInsertionBoundary(AttributedStrEnum):
    PRESERVE = ('preserve', None)
    ONE_BLANK_LINE = ('one_blank_line', 1)
    TWO_BLANK_LINES = ('two_blank_lines', 2)
    _blank_line_count: int | None
    @property
    def required_blank_line_count(self) -> int:
        if self._blank_line_count is None: raise ValueError('Preserved insertion boundaries have no required spacing')
        return self._blank_line_count
    @classmethod
    def from_declaration_line(cls, source_line: str) -> 'SourceInsertionBoundary': return cls.ONE_BLANK_LINE if source_line[:len(source_line) - len(source_line.lstrip())] else cls.TWO_BLANK_LINES
    def coalesce_lines(self, preceding_lines: tuple[str, ...], inserted_lines: tuple[str, ...]) -> tuple[str, ...]:
        if self is SourceInsertionBoundary.PRESERVE: return (*preceding_lines, *inserted_lines)
        preceding_content = preceding_lines if (trailing_blank_line_count := next((_index for _index, _line in enumerate(reversed(preceding_lines)) if _line.strip()), len(preceding_lines))) == 0 else preceding_lines[:-trailing_blank_line_count]
        inserted_content = inserted_lines[next((index for index, line in enumerate(inserted_lines) if line.strip()), len(inserted_lines)):]
        return (*preceding_content, *inserted_content) if not preceding_content or not inserted_content else (*preceding_content, *('\n' for _ in range(self.required_blank_line_count)), *inserted_content)

@dataclass(frozen=True)
class DestinationInsertionSpacing:
    has_preceding_content: bool
    preceding_blank_line_count: int
    has_following_content: bool
    following_blank_line_count: int
    following_content_is_definition: bool
    inserted_source_is_import_block: bool
    boundary: SourceInsertionBoundary
    @classmethod
    def from_source(cls, source: str, insertion_line: int, *, inserted_source_is_import_block: bool, boundary: SourceInsertionBoundary=SourceInsertionBoundary.TWO_BLANK_LINES) -> 'DestinationInsertionSpacing':
        lines = source.splitlines(keepends=True)
        preceding_lines = lines[:insertion_line - 1]
        following_lines = lines[insertion_line - 1:]
        return cls(following_content_is_definition=next((line.lstrip() for line in following_lines if line.strip()), '').startswith(('def ', 'async def ', 'class ', '@')), has_preceding_content=any((line.strip() for line in preceding_lines)), preceding_blank_line_count=next((index for index, line in enumerate(reversed(preceding_lines)) if line.strip()), len(preceding_lines)), has_following_content=any((line.strip() for line in following_lines)), following_blank_line_count=next((index for index, line in enumerate(following_lines) if line.strip()), len(following_lines)), inserted_source_is_import_block=inserted_source_is_import_block, boundary=boundary)
    @property
    def leading_separator(self) -> str: return '' if not self.has_preceding_content else '\n' * max(0, self.boundary.required_blank_line_count - self.preceding_blank_line_count)
    @property
    def trailing_separator(self) -> str:
        return ('' if not self.has_following_content else '\n' * max(0, (2 if self.following_content_is_definition else 1) - self.following_blank_line_count)) if self.inserted_source_is_import_block else '\n' if not self.has_following_content else '\n' * (1 + max(0, self.boundary.required_blank_line_count - self.following_blank_line_count))
