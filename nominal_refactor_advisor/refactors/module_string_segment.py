"""Original document segments carried through module-identity rewriting."""

from __future__ import annotations

import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry


class ModuleStringSegment(ABC):
    """One document span; retaining it supplies no runtime path proof."""

    file_path: str

    @property
    @abstractmethod
    def source(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def offsets(self) -> tuple[int, int]:
        raise NotImplementedError

    @property
    def start(self) -> int:
        return self.offsets[0]

    @property
    def end(self) -> int:
        return self.offsets[1]

    @property
    def segment(self) -> str:
        return self.source[self.start:self.end]

    @property
    def where(self) -> str:
        return f"{self.file_path!r}:{self.source.count(chr(10), 0, self.start) + 1}"


@dataclass(frozen=True)
class TextModuleStringSegment(ModuleStringSegment):
    """A manifest or script span without a Python expression/activation."""

    file_path: str
    document: str
    span: tuple[int, int]

    @property
    def source(self) -> str:
        return self.document

    @property
    def offsets(self) -> tuple[int, int]:
        return self.span


@dataclass(frozen=True)
class PythonModuleStringSegment(ModuleStringSegment):
    """The original Python literal survives token/path matching intact."""

    file_path: str
    parsed: ParsedModule
    node: ast.Constant
    geometry: SourceTextGeometry

    @property
    def source(self) -> str:
        return self.parsed.source

    @cached_property
    def offsets(self) -> tuple[int, int]:
        offsets = self.geometry.node_offsets(self.node)
        if offsets is None:
            raise ValueError("Original Python literal has no source-text span")
        return offsets

    @property
    def where(self) -> str:
        return f"{self.file_path!r}:{self.node.lineno}"
