"""Observed source operands belong to their input, not a callee-name roster."""

from __future__ import annotations

import ast
import dis
import hashlib
import inspect
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from types import CodeType
from typing import Annotated, ClassVar, get_args, get_origin, get_type_hints
from weakref import WeakValueDictionary

from nominal_refactor_advisor.codemod_payload import (
    CodemodPayloadRecord,
    RequiredIntegerPayloadValueCodec,
    RequiredStringPayloadValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.generated_binding_probe import BindingProbe
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput


@dataclass(frozen=True)
class SnapshotSourceOperand:
    """This parameter names the original input, not a post-edit runtime reader."""


@dataclass(frozen=True)
class SourceOperandOrigin(CodemodPayloadRecord):
    """One argument of an actual owned invocation, pinned to its source text."""

    file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    source_sha256: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    factory_file: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    factory_sha256: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    factory_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    parameter: str = codemod_payload_field(RequiredStringPayloadValueCodec())
    line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    column: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    end_line: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())
    end_column: int = codemod_payload_field(RequiredIntegerPayloadValueCodec())

    def require_literal_provenance(self, related: Callable[[str], bool]) -> None:
        """An unscanned wrapper cannot hide an unresolved source dependency."""
        document = _OriginalSourceDocument.current(Path(self.file_path))
        argument = document.arguments.get((self.line, self.end_line, self.column, self.end_column))
        if argument is None:
            raise NeedsInput("Source operand needs its original argument expression", NeededInput.PROOF)
        literals = tuple(
            node for node in ast.walk(argument)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and related(node.value)
        )
        if not literals:
            raise NeedsInput("Source operand needs def-use provenance before rewriting related literals", NeededInput.PROOF)
        self.retained_nodes(self.file_path, document.source.decode("utf-8"), literals)

    def retained_nodes(
        self,
        file_path: str,
        source: str,
        candidates: tuple[ast.Constant, ...],
    ) -> frozenset[int]:
        if Path(file_path).resolve().as_posix() != self.file_path:
            return frozenset()
        if _OriginalSourceDocument.current(Path(self.factory_file)).digest != self.factory_sha256:
            raise NeedsInput("Source operand evidence needs the original factory source", NeededInput.PROOF)
        if hashlib.sha256(source.encode()).hexdigest() != self.source_sha256:
            raise NeedsInput("Original source-operand evidence needs the unchanged recipe text", NeededInput.PROOF)
        nodes = frozenset(
            id(node) for node in candidates
            if node.end_lineno is not None and node.end_col_offset is not None
            and (self.line, self.column) <= (node.lineno, node.col_offset)
            and (node.end_lineno, node.end_col_offset) <= (self.end_line, self.end_column)
        )
        if candidates and not nodes:
            raise NeedsInput("Source operand needs def-use provenance before rewriting related literals", NeededInput.PROOF)
        return nodes


@dataclass
class _OriginalSourceDocument:
    """One current file version; repeated factory calls do not rescan its text."""

    path: Path
    revision: tuple[int, int, int, int]
    source: bytes
    accepted: WeakValueDictionary[int, CodeType] = field(default_factory=WeakValueDictionary)
    _by_path: ClassVar[dict[Path, _OriginalSourceDocument]] = {}

    @classmethod
    def current(cls, path: Path) -> _OriginalSourceDocument:
        stat = path.stat()
        revision = (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        previous = cls._by_path.get(path)
        if previous is None or previous.revision != revision:
            previous = cls(path, revision, path.read_bytes())
            cls._by_path[path] = previous
        return previous

    @cached_property
    def digest(self) -> str:
        return hashlib.sha256(self.source).hexdigest()

    @cached_property
    def tree(self) -> ast.Module:
        return ast.parse(self.source, filename=str(self.path))

    @staticmethod
    def scope_key(code: CodeType) -> tuple[str, int, bytes]:
        return code.co_qualname, code.co_firstlineno, code.co_linetable

    @cached_property
    def scopes(self) -> dict[tuple[str, int, bytes], CodeType]:
        result: dict[tuple[str, int, bytes], CodeType] = {}
        for code in BindingProbe.code_scopes(compile(self.source, str(self.path), "exec", dont_inherit=True)):
            key = self.scope_key(code)
            if key in result:
                raise NeedsInput("Original caller has an ambiguous code scope", NeededInput.PROOF)
            result[key] = code
        return result

    @cached_property
    def calls(self) -> dict[tuple[int, int | None, int, int | None], ast.Call]:
        result: dict[tuple[int, int | None, int, int | None], ast.Call] = {}
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call):
                key = (node.lineno, node.end_lineno, node.col_offset, node.end_col_offset)
                if key in result:
                    raise NeedsInput("Original source has an ambiguous call span", NeededInput.PROOF)
                result[key] = node
        return result

    @cached_property
    def arguments(self) -> dict[tuple[int, int | None, int, int | None], ast.expr]:
        return {
            (argument.lineno, argument.end_lineno, argument.col_offset, argument.end_col_offset): argument
            for call in self.calls.values()
            for argument in (*call.args, *(keyword.value for keyword in call.keywords))
        }

    @cached_property
    def positions(self) -> dict[tuple[str, int, bytes], dict[int, dis.Positions | None]]:
        return {
            key: {item.offset: item.positions for item in dis.get_instructions(code, show_caches=True)}
            for key, code in self.scopes.items()
        }

    def require_code(self, code: CodeType) -> None:
        if self.accepted.get(id(code)) is code:
            return
        if code != self.scopes.get(self.scope_key(code)):
            raise NeedsInput("Source operand capture needs the caller's original compilation", NeededInput.PROOF)
        self.accepted[id(code)] = code


def source_operand_origins(function: object) -> tuple[SourceOperandOrigin, ...]:
    """Capture a real factory's marked arguments without claiming static closure.

    The factory invokes this at its own input boundary. Its code and globals
    authenticate the invocation; the caller's compiled source authenticates the
    argument spans. Aliases are immaterial. Unpacking and stale code stay open.
    """
    if not inspect.isfunction(function):
        raise TypeError("Source operand capture needs an actual Python function")
    activation = sys._getframe(1)
    if activation.f_code is not function.__code__ or activation.f_globals is not function.__globals__:
        raise NeedsInput("Source operand capture needs its actual factory activation", NeededInput.PROOF)
    caller = activation.f_back
    if caller is None:
        raise NeedsInput("Source operand capture needs the original caller", NeededInput.PROOF)
    path = Path(caller.f_code.co_filename)
    if not path.is_file():
        raise NeedsInput("Source operand capture needs the original physical caller source", NeededInput.PROOF)
    path = path.resolve()
    document = _OriginalSourceDocument.current(path)
    document.require_code(caller.f_code)
    factory_document = _OriginalSourceDocument.current(Path(function.__code__.co_filename).resolve())
    factory_document.require_code(function.__code__)
    position = document.positions[document.scope_key(caller.f_code)].get(caller.f_lasti)
    if position is None or position.lineno is None or position.col_offset is None:
        raise NeedsInput("Source operand capture needs the original call instruction", NeededInput.PROOF)
    call = document.calls.get((position.lineno, position.end_lineno, position.col_offset, position.end_col_offset))
    if call is None:
        raise NeedsInput("Source operand capture needs one original invocation", NeededInput.PROOF)
    if any(isinstance(node, ast.Starred) for node in call.args) or any(keyword.arg is None for keyword in call.keywords):
        raise NeedsInput("Source operand capture needs unpacked-argument provenance", NeededInput.PROOF)
    binding = inspect.signature(function).bind(
        *call.args, **{keyword.arg: keyword.value for keyword in call.keywords if keyword.arg is not None}
    )
    annotations = get_type_hints(function, include_extras=True)
    result: list[SourceOperandOrigin] = []
    for name, annotation in annotations.items():
        if get_origin(annotation) is not Annotated or not any(isinstance(item, SnapshotSourceOperand) for item in get_args(annotation)[1:]):
            continue
        argument = binding.arguments.get(name)
        if not isinstance(argument, ast.expr) or argument.end_lineno is None or argument.end_col_offset is None:
            raise NeedsInput("Source operand capture needs an explicit source argument", NeededInput.PROOF)
        result.append(SourceOperandOrigin(
            file_path=str(path), source_sha256=document.digest,
            factory_file=str(factory_document.path), factory_sha256=factory_document.digest,
            factory_qualname=function.__qualname__, parameter=name,
            line=argument.lineno, column=argument.col_offset,
            end_line=argument.end_lineno, end_column=argument.end_col_offset,
        ))
    return tuple(result)
