"""One mypy build per scan, whose exported types answer every receiver it is asked about.

mypy is an optional extra (`nominal-refactor-advisor[types]`). Without it, or
when the build fails, every receiver gets a `FailedReceiverType` naming why,
so the report says the owner is unresolved and why; nothing is skipped
silently. The build runs in process once; each receiver is then a lookup in
its type map, keyed by the receiver's exact source span.
"""

from __future__ import annotations

import logging
from functools import singledispatchmethod, cached_property

_MYPY_INCREMENTAL_ICE_LOGGER = logging.getLogger(__name__)
_MYPY_INCREMENTAL_ICE_ERRORS = (RuntimeError, AssertionError, KeyError, TypeError, AttributeError)

import ast
from bisect import bisect_left, bisect_right
import fcntl
import gc
import hashlib
import importlib
import json
import importlib.util
import io
import os
import pickle
import re
import shutil
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import weakref
import threading
import tokenize
import traceback
from abc import ABC, abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager, redirect_stderr, redirect_stdout
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from time import perf_counter
from types import MappingProxyType, ModuleType
from typing import TYPE_CHECKING, ClassVar, TypeVar, cast
from uuid import uuid4

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.codemod_progress import CodemodProgress
from nominal_refactor_advisor.ast_annotation_types import (
    AstAnnotationResolver,
    build_ast_resolver_for_files,
    is_unresolved_any_type,
)
from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    statement_start_line,
)
from nominal_refactor_advisor.ast_tools import (
    FileStat,
    ParsedModule,
    ParsedModuleFact,
    suspend_cyclic_gc,
    PythonModuleInputs,
    SourceModule,
)
from nominal_refactor_advisor.audit.checkers import CheckerSite
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.heavy_run_reservations import HostMemory
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.module_node_index import (
    ModuleImportFromTargets,
    ModuleImportStatements,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.resident_store import ExecutionCancelToken, ResidentRepoStore
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_algebra import DirectedGraph
from nominal_refactor_advisor.submission_inputs import SubmittedModule, SubmittedSourceCorpus
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.probe_owner import (
    FailedReceiverType,
    InferredReceiverType,
    ReceiverType,
)

if TYPE_CHECKING:
    from mypy.build import BuildResult, State
    from mypy.fscache import FileSystemCache
    from mypy.modulefinder import BuildSource
    from mypy.nodes import Expression, MypyFile
    from mypy.options import Options
    from mypy.plugin import Plugin
    from mypy.build import BuildManager
    from mypy.plugin import ChainedPlugin
    from mypy.server.update import FineGrainedBuildManager

    from mypy.types import Type

StateT = TypeVar("StateT")


ValueT = TypeVar("ValueT")


@dataclass(frozen=True)
class CompilerNamespacePath:
    """One nominal module, its original file, and its compiler-only address."""

    module: str
    original: str
    address: str


class CompilerNamespaceDirectory(CompilerNamespacePath):
    """An original native namespace-package directory, never a source file."""


@dataclass(frozen=True)
class CompilerSourcePaths:
    """One path authority for canonical receiver queries and imported aliases.

    Canonical names come from the source model, not the available-provider set.
    Imported aliases retain their own names and addresses; they do not become
    additional canonical receiver states merely because their file is shared.
    """

    canonical_names: tuple[str, ...]
    namespaces: tuple[CompilerNamespacePath, ...]
    namespace_directories: tuple[CompilerNamespaceDirectory, ...] = ()

    def __post_init__(self) -> None:
        if len(self.by_module) != len(self.namespaces):
            raise ValueError("A compiler namespace has more than one path declaration")
        if len(self.original_by_address) != len(self.namespaces) + len(self.namespace_directories):
            raise ValueError("Distinct compiler namespaces share one compiler address")
        for name in self.canonical_names:
            if name not in self.by_module:
                raise ValueError(f"Canonical compiler namespace has no path: {name}")

    @cached_property
    def by_module(self) -> Mapping[str, CompilerNamespacePath]:
        return MappingProxyType({source.module: source for source in self.namespaces})

    @cached_property
    def original_by_address(self) -> Mapping[str, str]:
        return MappingProxyType(
            {source.address: source.original
             for source in (*self.namespaces, *self.namespace_directories)}
        )

    @cached_property
    def by_original(self) -> Mapping[str, tuple[CompilerNamespacePath, ...]]:
        grouped: dict[str, list[CompilerNamespacePath]] = {}
        for source in self.namespaces:
            grouped.setdefault(source.original, []).append(source)
        return MappingProxyType(
            {path: tuple(sources) for path, sources in grouped.items()}
        )

    @cached_property
    def native_originals(self) -> Mapping[str, str]:
        """Names granted by original native lookup, independent of view addresses."""
        return MappingProxyType(
            {source.module: source.original
             for source in (*self.namespaces, *self.namespace_directories)}
        )

    @cached_property
    def canonical_paths(self) -> Mapping[str, str]:
        return MappingProxyType(
            {name: self.by_module[name].original for name in self.canonical_names}
        )

    def reselected(self, canonical: Mapping[str, str]) -> CompilerSourcePaths | None:
        """Select existing bindings; a new binding needs native source preparation."""
        for name, original in canonical.items():
            source = self.by_module.get(name)
            if source is None or source.original != original:
                return None
        return CompilerSourcePaths(tuple(canonical), self.namespaces, self.namespace_directories)

    def original_path(self, address: str) -> str:
        """Unprojected external provider paths keep their original identity."""
        return self.original_by_address.get(address, address)

    def original_files(
        self, values: Mapping[str, tuple[ValueT, ...]],
    ) -> dict[str, tuple[ValueT, ...]]:
        """Restore file keys without overwriting another namespace's values."""
        grouped: dict[str, list[ValueT]] = {}
        for address, items in values.items():
            grouped.setdefault(self.original_path(address), []).extend(items)
        return {path: tuple(items) for path, items in grouped.items()}

    def canonical_states(
        self, graph: Mapping[str, StateT], names: Iterable[str] | None = None,
    ) -> dict[str, StateT]:
        """Select canonical states; a delta visits only its named modules."""
        selected: dict[str, StateT] = {}
        owners: dict[str, str] = {}
        for name in self.canonical_names if names is None else names:
            original = self.canonical_paths.get(name)
            if original is None or name not in graph:
                continue
            if original in owners:
                raise ValueError(
                    f"Receiver file {original} has two canonical namespaces: "
                    f"{owners[original]} and {name}"
                )
            owners[original] = name
            selected[original] = graph[name]
        return selected

    def changed_views(
        self,
        changed: Iterable[tuple[str, str, str]],
        active_names: Container[str],
    ) -> tuple[tuple[str, str, str], ...]:
        """Expand caller-selected canonical edits across active alias instances."""
        selected: dict[str, tuple[str, set[str]]] = {}
        for name, original, text in changed:
            if name not in self.canonical_paths:
                raise ValueError(f"An imported alias is not a canonical source edit: {name}")
            source = self.by_module[name]
            if source.original != original:
                raise ValueError(
                    f"Compiler source origin changed without rebinding: {name}"
                )
            if original not in selected:
                selected[original] = (text, {name})
            else:
                previous_text, names = selected[original]
                if previous_text != text:
                    raise ValueError(f"One original file has conflicting edits: {original}")
                names.add(name)
        return tuple(
            (view.module, view.address, text)
            for original, (text, names) in selected.items()
            for view in self.by_original[original]
            if view.module in names or view.module in active_names
        )


TYPES_EXTRA = "pip install 'nominal-refactor-advisor[types]'"


@dataclass(frozen=True)
class TypeCheckerTiming(DataclassJsonReport):
    """Where a scan's type-checker time went."""

    build_seconds: float = 0.0
    lookup_seconds: float = 0.0
    lookups: int = 0


class TypeCheckerTimingLedger:
    """Collects the type-checker timing of the scan that opened it."""

    _active: ClassVar[ContextVar[TypeCheckerTimingLedger]]

    def __init__(self) -> None:
        self.timing = TypeCheckerTiming()

    def record(self, timing: TypeCheckerTiming) -> None:
        self.timing = TypeCheckerTiming(
            build_seconds=round(self.timing.build_seconds + timing.build_seconds, 3),
            lookup_seconds=round(self.timing.lookup_seconds + timing.lookup_seconds, 3),
            lookups=self.timing.lookups + timing.lookups,
        )

    @classmethod
    def active(cls) -> TypeCheckerTimingLedger:
        return cls._active.get()

    @classmethod
    @contextmanager
    def scope(cls) -> Iterator[TypeCheckerTimingLedger]:
        ledger = cls()
        token = cls._active.set(ledger)
        try:
            yield ledger
        finally:
            cls._active.reset(token)


# Outside a scan's scope the timing is recorded into a ledger nobody reads.
TypeCheckerTimingLedger._active = ContextVar(
    "type_checker_timing_ledger", default=TypeCheckerTimingLedger()
)


class ScannedBuildRequest(ABC):
    """Which scanned modules an in-memory receiver build starts from."""

    @abstractmethod
    def settled(
        self,
        sources: SourceTexts,
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> ScannedBuild:
        raise NotImplementedError


@dataclass(frozen=True)
class WholeScanRequest(ScannedBuildRequest):
    """Every scanned module: the build of a caller that names no file it will ask about."""

    def settled(
        self,
        sources: SourceTexts,
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> ScannedBuild:
        del sources, path_by_module, text_by_module
        return WholeScanBuild()


@dataclass(frozen=True)
class AskedFilesRequest(ScannedBuildRequest):
    """The import closure of the files whose receivers are asked about first."""

    paths: frozenset[str]

    def settled(
        self,
        sources: SourceTexts,
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> ScannedBuild:
        closure = ImportClosureBuild(
            {module.module_name: module for module in sources.modules}
        )
        module_by_path = {path: module for module, path in path_by_module.items()}
        closure.grow(
            (module_by_path[path] for path in self.paths if path in module_by_path),
            path_by_module,
            text_by_module,
        )
        return closure.settled(len(path_by_module))


class TypeCheckerSources(ABC):
    """What one build reads: files on disk, or parsed modules' own text."""

    @abstractmethod
    def build_sources(self, options: Options) -> list[BuildSource]:
        raise NotImplementedError

    def parsed_trees(self) -> Mapping[str, ast.Module]:
        """Already-parsed ASTs keyed by file path when the source holds them."""

        return {}

    @abstractmethod
    def ast_resolver(self) -> AstAnnotationResolver:
        """Build a PEP 484 AST annotation resolver over these sources."""
        raise NotImplementedError

    def pathed(self, options: Options) -> tuple[tuple[str, BuildSource], ...]:
        """Every source with the file it reads; mypy's optional path is refused here, once."""

        pathed = []
        for source in self.build_sources(options):
            if source.path is None:
                raise ValueError(f"mypy source `{source.module}` names no file")
            pathed.append((source.path, source))
        return tuple(pathed)

    def resolve_answers(self, asked) -> Mapping[ReceiverSpan, ReceiverType]:
        """Resolve requested receiver-type answers from this source snapshot."""
        session = TypeCheckerSession._built(self, RequestedSpanExpressions.of(asked))
        try:
            return session.receiver_types(asked)
        finally:
            session.stop()

    def started(
        self, request: ScannedBuildRequest = WholeScanRequest()
    ) -> TypeCheckerSession:
        """Build these sources once with exported types, or name why that failed:
    a session for receivers asked about later, so it keeps every file's types."""
        del request
        return TypeCheckerSession._built(self, AllBuiltExpressions())

    @contextmanager
    def scoped_session(
        self, spans: Iterable[ReceiverSpan]
    ) -> Iterator[TypeCheckerSession]:
        """Build these sources once, formatting and exporting only `spans`."""
        session = TypeCheckerSession._built(self, RequestedSpanExpressions.of(spans))
        try:
            yield session
        finally:
            session.stop()


@dataclass(frozen=True)
class SourceFiles(TypeCheckerSources):
    """Files as they are on disk; mypy names their modules from the package layout."""

    paths: frozenset[str]

    def build_sources(self, options: Options) -> list[BuildSource]:
        return importlib.import_module("mypy.find_sources").create_source_list(
            sorted(self.paths), options
        )

    def ast_resolver(self) -> AstAnnotationResolver:
        return build_ast_resolver_for_files(self.paths)


class SourceState(TypeCheckerSources):
    """Every file one build reads, with its module name and text."""

    @property
    @abstractmethod
    def state(self) -> tuple[tuple[str, str, str], ...]: ...

    def build_sources(self, options: Options) -> list[BuildSource]:
        build_source = importlib.import_module("mypy.modulefinder").BuildSource
        return [build_source(path, name, text=text) for path, name, text in self.state]

    def content_digest(self) -> str:
        """Exact content fingerprint of every (path, module_name, text) in this build."""
        digest = hashlib.blake2b(digest_size=16)
        for path, name, text in sorted(self.state):
            digest.update(path.encode("utf-8"))
            digest.update(b"\0")
            digest.update(name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(text.encode("utf-8"))
            digest.update(b"\0")
        return digest.hexdigest()


@dataclass(frozen=True)
class TextState(SourceState):
    """A state as plain text, for a child process: no parsed trees cross the process boundary."""

    texts: tuple[tuple[str, str, str], ...]

    @property
    def state(self) -> tuple[tuple[str, str, str], ...]:
        return self.texts

    def ast_resolver(self) -> AstAnnotationResolver:
        return AstAnnotationResolver(
            path_by_module={name: path for path, name, _text in self.texts},
            text_by_module={name: text for _path, name, text in self.texts},
        )


@dataclass(frozen=True)
class SourceTexts(SourceState):
    """Parsed modules' own text under their own names: a search state that exists
    only in memory types the same as one written to disk."""

    modules: tuple[ParsedModule, ...]

    def parsed_trees(self) -> Mapping[str, ast.Module]:
        return {module.file_path: module.module for module in self.modules}

    def ast_resolver(self) -> AstAnnotationResolver:
        return AstAnnotationResolver(
            path_by_module={m.module_name: m.file_path for m in self.modules},
            text_by_module={m.module_name: m.source for m in self.modules},
            parsed_by_path={
                m.file_path: (m.module_name, m.module) for m in self.modules
            },
        )

    @property
    def state(self) -> tuple[tuple[str, str, str], ...]:
        """Everything a build of these modules reads: each one's file, name and text."""

        return tuple((module.file_path, module.module_name, module.source) for module in self.modules)

    def content_digest(self) -> str:
        """Exact content fingerprint using already-computed per-module source signatures."""
        digest = hashlib.blake2b(digest_size=16)
        for module in sorted(self.modules, key=lambda m: (m.file_path, m.module_name)):
            digest.update(module.file_path.encode("utf-8"))
            digest.update(b"\0")
            digest.update(module.module_name.encode("utf-8"))
            digest.update(b"\0")
            digest.update(module.source_signature.encode("ascii"))
            digest.update(b"\0")
        return digest.hexdigest()

    def resolve_answers(self, asked) -> Mapping[ReceiverSpan, ReceiverType]:
        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            synced = existing.sync_overlay(self)
            if synced is not None:
                return synced.receiver_types(asked)
            if existing._failed:
                _incremental_type_checker_slot()[0] = None
        asked_spans = tuple(asked)
        if not asked_spans:
            return {}
        if len(self.modules) >= 16:
            seeded = FineGrainedTypeChecker.seeded(
                self,
                AskedFilesRequest(frozenset(span.file_path for span in asked_spans)),
            ).fine_grained_or_none()
            if seeded is not None:
                if ScanCache.active() is not None:
                    _incremental_type_checker_slot()[0] = seeded
                    return seeded.receiver_types(asked_spans)
                try:
                    return seeded.receiver_types(asked_spans)
                finally:
                    seeded.stop()
        return super().resolve_answers(asked_spans)

    def started(
        self, request: ScannedBuildRequest = WholeScanRequest()
    ) -> TypeCheckerSession:
        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            synced = existing.sync_corpus(self)
            if synced is not None:
                return synced
            if existing._failed:
                _incremental_type_checker_slot()[0] = None
        if len(self.modules) >= 16:
            seeded = FineGrainedTypeChecker.seeded(self, request).fine_grained_or_none()
            if seeded is not None:
                if ScanCache.active() is not None:
                    _incremental_type_checker_slot()[0] = seeded
                return seeded
        return super().started()

    @contextmanager
    def scoped_session(
        self, spans: Iterable[ReceiverSpan]
    ) -> Iterator[TypeCheckerSession]:
        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            synced = existing.sync_corpus(self)
            if synced is not None:
                yield synced
                return
        asked_spans = tuple(spans)
        if len(self.modules) >= 16 and asked_spans:
            seeded = FineGrainedTypeChecker.seeded(
                self,
                AskedFilesRequest(
                    frozenset(span.file_path for span in asked_spans)
                ),
            ).fine_grained_or_none()
            if seeded is not None:
                if ScanCache.active() is not None:
                    _incremental_type_checker_slot()[0] = seeded
                    yield seeded
                    return
                try:
                    yield seeded
                finally:
                    seeded.stop()
                return
        with super().scoped_session(asked_spans) as session:
            yield session


def _writes_receiver_attribute(node: ast.AST, receiver_names: frozenset[str]) -> bool:
    match node:
        case ast.Attribute(
            value=ast.Name(id=root),
            ctx=ast.Store() | ast.Del(),
        ) if root in receiver_names:
            return True
    return False


def _has_exported_body_effect(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    receiver_names: frozenset[str],
) -> bool:
    """Whether a function body can affect types outside itself (receiver attribute
    definitions, globals, nested classes, or `yield` making an `async def` an async
    generator)."""

    is_async = isinstance(fn, ast.AsyncFunctionDef)
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Global | ast.ClassDef):
            return True
        if is_async and isinstance(node, ast.Yield | ast.YieldFrom):
            return True
        if receiver_names and _writes_receiver_attribute(node, receiver_names):
            return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _is_ellipsis_body(body: list[ast.stmt]) -> bool:
    return (
        len(body) == 1
        and isinstance(body[0], ast.Expr)
        and isinstance(body[0].value, ast.Constant)
        and body[0].value.value is Ellipsis
    )


def _elide_unrequested_annotated_bodies(
    text: str,
    requested_ranges: tuple[tuple[int, int], ...],
    tree: ast.Module | None = None,
) -> str:
    """Replace annotated function bodies that hold no requested span and have no
    exported body effect with `...`, preserving line numbers when spans exist in the
    file. Mypy reads the declared signature without type-checking unrequested bodies."""

    if tree is None:
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return text
    lines = text.splitlines(keepends=True)
    replacements: list[tuple[int, int, str]] = []
    # Merge sorted requested_ranges into disjoint intervals for O(log R) overlap lookup.
    merged_starts: list[int] = []
    merged_ends: list[int] = []
    for start, end in sorted(requested_ranges):
        if merged_ends and start <= merged_ends[-1]:
            if end > merged_ends[-1]:
                merged_ends[-1] = end
        else:
            merged_starts.append(start)
            merged_ends.append(end)

    def _overlaps_requested(fn_start: int, fn_end: int) -> bool:
        if not merged_starts:
            return False
        idx = bisect_right(merged_starts, fn_end) - 1
        return idx >= 0 and merged_ends[idx] >= fn_start

    def visit_block(stmts: list[ast.stmt], in_class: bool) -> None:
        for stmt in stmts:
            if isinstance(stmt, ast.ClassDef):
                visit_block(stmt.body, True)
                continue
            if not isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            if not declared_annotations(stmt) or not stmt.body or _is_ellipsis_body(stmt.body):
                continue
            fn_start = statement_start_line(stmt)
            fn_end = stmt.end_lineno or stmt.body[-1].end_lineno or stmt.body[-1].lineno
            if _overlaps_requested(fn_start, fn_end):
                continue
            receiver_names: frozenset[str] = frozenset()
            if in_class:
                positional = (*stmt.args.posonlyargs, *stmt.args.args)
                if positional:
                    receiver_names = frozenset((positional[0].arg,))
            if _has_exported_body_effect(stmt, receiver_names):
                continue
            first = stmt.body[0]
            first_anchor: ast.stmt | ast.expr = (
                first.decorator_list[0]
                if isinstance(
                    first, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
                )
                and first.decorator_list
                else first
            )
            start_idx = first_anchor.lineno - 1
            if start_idx <= stmt.lineno - 1:
                continue
            first_line = lines[start_idx]
            leading = first_line[: first_anchor.col_offset]
            if leading.strip() not in ("", "@"):
                continue
            indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]
            last = stmt.body[-1]
            end_idx = last.end_lineno or last.lineno
            pad = "\n" * max(0, end_idx - start_idx - 1) if requested_ranges else ""
            replacements.append((start_idx, end_idx, f"{indent}...\n{pad}"))

    visit_block(tree.body, False)
    if not replacements:
        return text
    output: list[str] = []
    cursor = 0
    for start_idx, end_idx, replacement in sorted(replacements):
        if start_idx < cursor:
            continue
        output.extend(lines[cursor:start_idx])
        output.append(replacement)
        cursor = end_idx
    output.extend(lines[cursor:])
    return "".join(output)


class ExpressionExtractionScope(ABC):
    """Which built expressions a mypy run checks in untyped defs and exports."""

    @abstractmethod
    def configure_options(
        self,
        options: Options,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def prepare_sources(
        self,
        unique: Sequence[tuple[str, BuildSource]],
        parsed_trees: Mapping[str, ast.Module] | None = None,
    ) -> list[BuildSource]:
        raise NotImplementedError

    def cache_policy(
        self,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> SourceBuildCachePolicy:
        del unique
        return _DEFAULT_SOURCE_BUILD_POLICY

    @abstractmethod
    def extract(
        self,
        result: BuildResult,
        options: Options,
        unique_paths: frozenset[str],
        compiler_sources: CompilerNamespaceSources,
    ) -> Mapping[ReceiverSpan, InferredReceiverType]:
        raise NotImplementedError

    @staticmethod
    def _inferred_type(
        found: Type,
        options: Options,
        format_type_bare: object,
        mypy_types: ModuleType | None = None,
    ) -> InferredReceiverType:
        types = (
            importlib.import_module("mypy.types")
            if mypy_types is None
            else mypy_types
        )
        return InferredReceiverType(
            format_type_bare(found, options, verbosity=2),  # type: ignore[operator]
            _classes_of(found, types),
            _instances_only(found, types),
            _families_of(found, types),
            _conjunctions_of(found, types),
        )


class LazyInferredTypes(Mapping[ReceiverSpan, InferredReceiverType]):
    """Format mypy types on first lookup so unqueried spans cost zero formatting."""

    def __init__(
        self,
        raw: dict[ReceiverSpan, Type],
        options: Options,
        format_type_bare: object,
        mypy_types: ModuleType,
    ) -> None:
        self._raw = raw
        self._options = options
        self._format_type_bare = format_type_bare
        self._mypy_types = mypy_types
        self._formatted: dict[ReceiverSpan, InferredReceiverType] = {}

    def __getitem__(self, span: ReceiverSpan) -> InferredReceiverType:
        cached = self._formatted.get(span)
        if cached is None:
            raw_type = self._raw[span]
            cached = ExpressionExtractionScope._inferred_type(
                raw_type,
                self._options,
                self._format_type_bare,
                self._mypy_types,
            )
            self._formatted[span] = cached
        return cached

    def __contains__(self, key: object) -> bool:
        return key in self._raw

    def __iter__(self) -> Iterator[ReceiverSpan]:
        return iter(self._raw)

    def __len__(self) -> int:
        return len(self._raw)


@dataclass(frozen=True)
class AllBuiltExpressions(ExpressionExtractionScope):
    """Check untyped defs and export every typed expression across all built files."""

    def configure_options(
        self,
        options: Options,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> None:
        return None

    def prepare_sources(
        self,
        unique: Sequence[tuple[str, BuildSource]],
        parsed_trees: Mapping[str, ast.Module] | None = None,
    ) -> list[BuildSource]:
        del parsed_trees
        return [source for _path, source in unique]

    def extract(
        self,
        result: BuildResult,
        options: Options,
        unique_paths: frozenset[str],
        compiler_sources: CompilerNamespaceSources,
    ) -> Mapping[ReceiverSpan, InferredReceiverType]:
        format_type_bare = importlib.import_module("mypy.messages").format_type_bare
        mypy_types = importlib.import_module("mypy.types")
        subexpressions = importlib.import_module("mypy.server.subexpr").get_subexpressions
        raw: dict[ReceiverSpan, Type] = {}
        for original, state in compiler_sources.canonical_states(result.graph).items():
            if original not in unique_paths or state.tree is None:
                continue
            for expression in subexpressions(state.tree):
                found = result.types.get(expression)
                if found is not None:
                    span = ReceiverSpan(
                        original,
                        expression.line,
                        expression.column,
                        expression.end_line,
                        expression.end_column,
                    )
                    raw[span] = found
        return LazyInferredTypes(raw, options, format_type_bare, mypy_types)


@dataclass(frozen=True)
class RequestedSpanExpressions(ExpressionExtractionScope):
    """Check untyped defs only in files holding requested spans, elide unrequested
    annotated function bodies so mypy skips checking them, and export only those spans."""

    file_paths: frozenset[str]
    coords_by_file: Mapping[str, frozenset[tuple[int, int, int, int]]]
    line_ranges_by_file: Mapping[str, tuple[tuple[int, int], ...]]

    @classmethod
    def of(cls, spans: Iterable[ReceiverSpan]) -> RequestedSpanExpressions:
        grouped: defaultdict[str, set[tuple[int, int, int, int]]] = defaultdict(set)
        ranges: defaultdict[str, set[tuple[int, int]]] = defaultdict(set)
        for span in spans:
            grouped[span.file_path].add(
                (span.line, span.column, span.end_line, span.end_column)
            )
            ranges[span.file_path].add((span.line, span.end_line))
        return cls(
            frozenset(grouped),
            {path: frozenset(coords) for path, coords in grouped.items()},
            {path: tuple(sorted(line_ranges)) for path, line_ranges in ranges.items()},
        )

    @staticmethod
    def _cache_root_key(unique: Sequence[tuple[str, BuildSource]]) -> str:
        try:
            common = os.path.commonpath([str(Path(path).parent) for path, _ in unique])
        except ValueError:
            common = str(Path(unique[0][0]).parent)
        mypy_version = getattr(
            importlib.import_module("mypy.version"), "__version__", "unknown"
        )
        return hashlib.blake2s(
            f"{common}|{sys.version_info[0]}.{sys.version_info[1]}|{mypy_version}".encode(
                "utf-8"
            ),
            digest_size=8,
        ).hexdigest()

    def configure_options(
        self,
        options: Options,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> None:
        options.check_untyped_defs = False
        options.ignore_errors = True
        for path, source in unique:
            if path in self.file_paths:
                options.per_module_options[source.module] = {"check_untyped_defs": True}
        if unique:
            root_key = self._cache_root_key(unique)
            span_cache_dir = (
                advisor_cache_layout.type_baseline_cache_dir()
                / "span-cache-v1"
                / root_key
            )
            try:
                span_cache_dir.mkdir(parents=True, exist_ok=True)
            except OSError:
                return
            options.incremental = True
            options.sqlite_cache = True
            options.sqlite_num_shards = 1
            options.fixed_format_cache = True
            options.cache_dir = str(span_cache_dir)

    def cache_policy(
        self,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> SourceBuildCachePolicy:
        if not unique:
            return _DEFAULT_SOURCE_BUILD_POLICY
        return SpanIncrementalCacheBuildPolicy(
            namespace_scope=f"span-{self._cache_root_key(unique)}",
            inline_paths=self.file_paths,
        )

    def prepare_sources(
        self,
        unique: Sequence[tuple[str, BuildSource]],
        parsed_trees: Mapping[str, ast.Module] | None = None,
    ) -> list[BuildSource]:
        build_source = importlib.import_module("mypy.modulefinder").BuildSource
        trees = parsed_trees or {}
        prepared: list[BuildSource] = []
        for path, source in unique:
            if path not in self.file_paths:
                # Non-span dependency modules keep their unmodified text so mypy
                # loads them directly from the incremental SQLite cache with zero
                # per-file AST re-parsing.
                prepared.append(source)
                continue
            raw = source.text
            if raw is None:
                try:
                    raw = Path(path).read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    prepared.append(source)
                    continue
            elided = _elide_unrequested_annotated_bodies(
                raw, self.line_ranges_by_file.get(path, ()), trees.get(path)
            )
            # Passing `text=elided` inline via `SpanIncrementalCacheBuildPolicy`
            # makes mypy type-check span files and populate `result.types` without
            # mutating non-span cache entries or needing a random nonce comment.
            prepared.append(build_source(source.path, source.module, text=elided))
        return prepared

    def extract(
        self,
        result: BuildResult,
        options: Options,
        unique_paths: frozenset[str],
        compiler_sources: CompilerNamespaceSources,
    ) -> Mapping[ReceiverSpan, InferredReceiverType]:
        format_type_bare = importlib.import_module("mypy.messages").format_type_bare
        mypy_types = importlib.import_module("mypy.types")
        subexpressions = importlib.import_module("mypy.server.subexpr").get_subexpressions
        raw: dict[ReceiverSpan, Type] = {}
        for original, state in compiler_sources.canonical_states(result.graph).items():
            if original not in unique_paths or state.tree is None:
                continue
            needed = self.coords_by_file.get(original)
            if not needed:
                continue
            for expression in subexpressions(state.tree):
                coords = (
                    expression.line,
                    expression.column,
                    expression.end_line,
                    expression.end_column,
                )
                if coords not in needed:
                    continue
                found = result.types.get(expression)
                if found is not None:
                    span = ReceiverSpan(original, *coords)
                    raw[span] = found
        return LazyInferredTypes(raw, options, format_type_bare, mypy_types)


@contextmanager
def _quiet_mypy() -> Iterator[None]:
    """Keep successful builds quiet; retain compiler output on a failed build."""

    stdout, stderr = io.StringIO(), io.StringIO()
    try:
        with redirect_stderr(stderr), redirect_stdout(stdout):
            yield
    except (Exception, SystemExit) as error:
        for stream, output in (("stdout", stdout), ("stderr", stderr)):
            if text := output.getvalue():
                error.add_note(f"mypy {stream}:\n{text}")
        raise


def _put_memory_file_with_mtime(
    fscache: FileSystemCache,
    hash_digest: Callable[[bytes], str],
    path: str,
    text: str,
    mtime: int,
    register_in_dir: bool,
) -> None:
    """Register `text` at `path` in `fscache` and always stamp its stat with `mtime`.

    Unlike `FineGrainedTypeChecker._put_memory_file`, matching retained bytes still
    updates `stat_or_none_cache[path]` so incremental `validate_meta` sees the exact
    virtual mtime instead of a live workspace timestamp.
    """
    retained = fscache.read_cache.get(path)
    if retained is not None:
        decoded = importlib.import_module("mypy.util").decode_python_encoding(retained)
        if text == decoded or text == decoded.replace("\r\n", "\n").replace("\r", "\n"):
            fscache.stat_or_none_cache[path] = os.stat_result(
                (stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(retained), mtime, mtime, mtime)
            )
            return
    FineGrainedTypeChecker._put_memory_file(
        fscache, hash_digest, path, text, mtime, register_in_dir=register_in_dir,
    )


def _mark_memory_file_absent(fscache: FileSystemCache, path: str) -> None:
    """Hide a deleted baseline file from mypy's filesystem cache even if still on disk."""
    fscache.read_cache.pop(path, None)
    fscache.hash_cache.pop(path, None)
    fscache.read_error_cache.pop(path, None)
    fscache.stat_or_none_cache[path] = None
    fscache.isfile_case_cache[path] = False
    fscache.exists_case_cache[path] = False
    parent = os.path.normpath(os.path.dirname(path))
    if parent in fscache.listdir_cache:
        name = os.path.basename(path)
        entries = fscache.listdir_cache[parent]
        if name in entries:
            entries.remove(name)


@dataclass(frozen=True)
class SourceBuildCachePolicy:
    """How `CompilerNamespaceSources.prepared` materializes source entries for mypy."""

    def scope(self) -> str:
        return uuid4().hex

    def virtual_namespace_root(self) -> Path | None:
        """Deterministic virtual root for repo modules, or None to use original paths when unique."""
        return None

    def seed_filesystem(
        self,
        filesystem: FileSystemCache,
        hash_digest: Callable[[bytes], str],
        canonical: Sequence[tuple[str, BuildSource]],
        mtime: int,
    ) -> int:
        for original, source in canonical:
            if source.text is not None:
                mtime += 1
                FineGrainedTypeChecker._put_memory_file(
                    filesystem, hash_digest, original, source.text, mtime,
                    register_in_dir=not os.path.exists(original),
                )
        return mtime

    def entry_text(self, source: BuildSource) -> str | None:
        return source.text


@dataclass(frozen=True)
class IncrementalCacheBuildPolicy(SourceBuildCachePolicy):
    """Deterministic virtual scope, per-file mtimes, and text-free BuildSource entries
    so mypy reads bytes from `fscache` and validates serialized SQLite cache entries."""

    namespace_scope: str
    mtimes: Mapping[str, int] = field(default_factory=dict)
    default_mtime: int = 1
    absent_paths: frozenset[str] = frozenset()

    def scope(self) -> str:
        return self.namespace_scope

    def virtual_namespace_root(self) -> Path | None:
        return advisor_cache_layout.type_baseline_cache_dir() / "ns" / self.namespace_scope

    def seed_filesystem(
        self,
        filesystem: FileSystemCache,
        hash_digest: Callable[[bytes], str],
        canonical: Sequence[tuple[str, BuildSource]],
        mtime: int,
    ) -> int:
        del mtime
        for path in self.absent_paths:
            _mark_memory_file_absent(filesystem, path)
        for original, source in canonical:
            file_mtime = self.mtimes.get(original, self.default_mtime)
            if source.text is not None:
                _put_memory_file_with_mtime(
                    filesystem, hash_digest, original, source.text, file_mtime,
                    register_in_dir=not os.path.exists(original),
                )
        return self.default_mtime

    def entry_text(self, source: BuildSource) -> str | None:
        del source
        return None


@dataclass(frozen=True)
class SpanIncrementalCacheBuildPolicy(IncrementalCacheBuildPolicy):
    """Validate unmodified non-span dependencies against `span-cache-v1` while
    passing elided span files inline so mypy always populates `result.types` for them."""

    inline_paths: frozenset[str] = frozenset()

    def entry_text(self, source: BuildSource) -> str | None:
        if source.path is not None and source.path in self.inline_paths:
            return source.text
        return None


_DEFAULT_SOURCE_BUILD_POLICY = SourceBuildCachePolicy()


@dataclass
class CompilerNamespaceSources:
    """Native compiler views of retained providers, never new source births.

    Only original entries and original native lookup grant importable names.
    Canonical source names remain a separate receiver-query selection. Virtual
    addresses stay inside the original native package/typeshed policy roots.
    """

    paths: CompilerSourcePaths
    entries: list[BuildSource]
    filesystem: FileSystemCache
    mtime: int

    @classmethod
    def prepared(
        cls,
        canonical: Sequence[tuple[str, BuildSource]],
        entries: Sequence[BuildSource],
        filesystem: FileSystemCache,
        options: Options,
        mtime: int = 1,
        cache_policy: SourceBuildCachePolicy = _DEFAULT_SOURCE_BUILD_POLICY,
    ) -> CompilerNamespaceSources:
        build = importlib.import_module("mypy.build")
        modulefinder = importlib.import_module("mypy.modulefinder")
        hash_digest = importlib.import_module("mypy.util").hash_digest
        mtime = cache_policy.seed_filesystem(filesystem, hash_digest, canonical, mtime)
        search = modulefinder.compute_search_paths(
            list(entries), options, build.default_data_dir(),
        )
        finder = modulefinder.FindModuleCache(
            search, filesystem, options,
            source_set=build.BuildSourceSet(list(entries)),
        )
        roots = frozenset(
            Path(path)
            for group in (
                search.python_path, search.mypy_path,
                search.package_path, search.typeshed_path,
            )
            for path in group
        )
        providers = {
            path for path, _content, _observed
            in PythonModuleInputs.current().compiler_sources()
        }
        providers.update(Path(path) for path, _source in canonical)
        granted: dict[str, Path] = {}
        for source in entries:
            if source.path is None:
                raise ValueError(f"Compiler entry has no original path: {source.module}")
            granted[source.module] = Path(source.path)
        for provider in providers:
            for parent in provider.parents:
                if parent not in roots:
                    continue
                relative = provider.relative_to(parent)
                parts = (
                    relative.parts[:-1]
                    if provider.stem == "__init__"
                    else (*relative.parts[:-1], provider.stem)
                )
                if not parts:
                    continue
                name = ".".join(parts)
                found = finder.find_module(name)
                if isinstance(found, str) and os.path.abspath(found) == str(provider):
                    granted.setdefault(name, provider)
        originals = dict(granted)
        for original, source in canonical:
            path = Path(original)
            if source.module in originals and originals[source.module] != path:
                raise ValueError(
                    f"Canonical namespace resolves to another provider: {source.module}"
                )
            originals[source.module] = path
        fixed_ns_root = cache_policy.virtual_namespace_root()
        project = fixed_ns_root is not None or len(set(originals.values())) != len(originals)
        policy_roots = frozenset(
            Path(path) for path in (*search.package_path, *search.typeshed_path)
        )
        scope = cache_policy.scope()
        if project:
            common = Path(os.path.commonpath([
                str(path.parent) for path in originals.values()
            ]))
        view_roots: dict[Path, Path] = {}
        namespaces: list[CompilerNamespacePath] = []
        directories: dict[str, CompilerNamespaceDirectory] = {}
        for name, provider in originals.items():
            address = provider
            if project:
                policy_root = next(
                    (parent for parent in provider.parents if parent in policy_roots),
                    None,
                )
                if policy_root is not None:
                    root = view_roots.setdefault(
                        policy_root, policy_root / ".nra-compiler-namespaces" / scope,
                    )
                elif fixed_ns_root is not None:
                    root = view_roots.setdefault(fixed_ns_root, fixed_ns_root)
                else:
                    root = view_roots.setdefault(
                        common, common / ".nra-compiler-namespaces" / scope,
                    )
                parts = tuple(name.split("."))
                address = (
                    root.joinpath(*parts, provider.name)
                    if provider.stem == "__init__"
                    else root.joinpath(*parts[:-1], parts[-1] + provider.suffix)
                )
                for depth in range(1, len(parts)):
                    parent_name = ".".join(parts[:depth])
                    found_parent = finder.find_module(parent_name)
                    if isinstance(found_parent, str) and filesystem.isdir(found_parent):
                        directory_address = str(root.joinpath(*parts[:depth]))
                        directories[directory_address] = CompilerNamespaceDirectory(
                            parent_name, os.path.abspath(found_parent), directory_address,
                        )
            namespaces.append(CompilerNamespacePath(name, str(provider), str(address)))
        paths = CompilerSourcePaths(
            tuple(source.module for _path, source in canonical), tuple(namespaces),
            tuple(directories.values()),
        )
        if project:
            options.mypy_path = [
                *(str(root) for root in view_roots.values()),
                *options.mypy_path, *search.python_path,
            ]
        projected = [
            modulefinder.BuildSource(
                paths.by_module[source.module].address,
                source.module, cache_policy.entry_text(source),
                source.base_dir, source.followed,
            )
            for source in entries
        ]
        prepared = cls(paths, projected, filesystem, mtime)
        if project:
            prepared.materialize(granted, mtime)
        return prepared

    def materialize(self, names: Iterable[str], mtime: int) -> None:
        """Project granted views from their one original byte/stat observation."""
        filesystem = self.filesystem
        for name in names:
            path = self.paths.by_module[name]
            content = filesystem.read(path.original)
            observed = filesystem.stat_or_none(path.original)
            if observed is None:
                raise ValueError(f"Compiler provider has no stat: {path.original}")
            entered = path.address not in filesystem.read_cache
            filesystem.read_cache[path.address] = content
            filesystem.hash_cache[path.address] = filesystem.hash_cache[path.original]
            filesystem.read_error_cache.pop(path.address, None)
            filesystem.stat_or_none_cache[path.address] = observed
            filesystem.isfile_case_cache[path.address] = True
            filesystem.exists_case_cache[path.address] = True
            if entered:
                parent = os.path.dirname(path.address)
                FineGrainedTypeChecker._ensure_virtual_dir(filesystem, parent, mtime)
                filesystem.listdir_cache[parent].append(os.path.basename(path.address))

    def refresh_original(self, original: str, mtime: int) -> None:
        """Refresh available views without granting an unselected namespace."""
        self.materialize(
            (
                view.module for view in self.paths.by_original[original]
                if view.address in self.filesystem.read_cache
            ),
            mtime,
        )

    def canonical_states(
        self, graph: Mapping[str, State], names: Iterable[str] | None = None,
    ) -> dict[str, State]:
        selected_names = self.paths.canonical_names if names is None else tuple(names)
        for name in selected_names:
            if name not in self.paths.canonical_paths:
                continue
            state = graph.get(name)
            if state is not None and os.path.abspath(state.xpath) != os.path.abspath(
                self.paths.by_module[name].address
            ):
                raise ValueError(f"Canonical namespace loaded another provider: {name}")
        return self.paths.canonical_states(graph, selected_names)


class TypeCheckerSession(ABC):
    """The scan's type checker: one finished build, or the reason there is none."""

    @abstractmethod
    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        raise NotImplementedError

    def prewarm_files(self, paths: Iterable[str]) -> None:
        """Ensure receiver types are ready for `paths` before parallel synthesis forks."""
        del paths

    def stop(self) -> None:
        """Release any process-global mypy caches no longer owned by a live session."""
        release_mypy_process_global_caches()

    @property
    @abstractmethod
    def status(self) -> str:
        """What the type checker could answer: how much it typed, or why nothing."""
        raise NotImplementedError

    def file_version(self, file_path: str) -> int | None:
        """Per-file monotonic version for incremental sessions, or None when unversioned."""
        del file_path
        return None

    @staticmethod
    def _active_incremental() -> FineGrainedTypeChecker | None:
        if ScanCache.active() is None:
            return None
        return _incremental_type_checker_slot()[0]

    @staticmethod
    def has_active_incremental() -> bool:
        """Whether an in-memory incremental type checker is active in this scope."""
        return TypeCheckerSession._active_incremental() is not None

    @staticmethod
    def start_active_speculative_sync(sources: SourceTexts) -> None:
        """Start an asynchronous copy-on-write mypy delta sync in a child process
        so subsequent ``started(sources)`` can merge its results if unchanged."""

        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            existing.start_speculative_sync(sources)

    @staticmethod
    def send_active_speculative_followup(sources: SourceTexts) -> None:
        """Send a follow-up stage delta to an already-running speculative mypy sync
        so it finishes syncing and extracting before settlement arrives."""

        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            existing.send_speculative_followup(sources)

    @staticmethod
    def cancel_active_speculative_sync() -> None:
        """Abort and reap any in-flight speculative mypy sync owned by this process."""

        existing = TypeCheckerSession._active_incremental()
        if existing is not None:
            existing.cancel_speculative_sync()

    @staticmethod
    def seed_incremental(sources: SourceTexts) -> TypeCheckerSession:
        """Seed or sync an in-memory fine-grained mypy engine inside the active
        ``ScanCache.scope()`` so subsequent queries and forked workers share it COW."""

        if ScanCache.active() is None:
            return TypeCheckerSession.started(sources)
        slot = _incremental_type_checker_slot()
        existing = slot[0]
        if existing is not None:
            synced = existing.sync_corpus(sources)
            if synced is not None:
                return synced
        built = FineGrainedTypeChecker.seeded(sources)
        slot[0] = built.fine_grained_or_none()
        return built

    @staticmethod
    def started(
        sources: TypeCheckerSources, request: ScannedBuildRequest = WholeScanRequest()
    ) -> TypeCheckerSession:
        """Build these sources once with exported types, or name why that failed:
        a session for receivers asked about later, so it keeps every file's types
        (an in-memory build may hold only what `request` asks about, grown on demand)."""

        return sources.started(request)

    @staticmethod
    def answers(
        sources: TypeCheckerSources, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        """Build these sources once and answer `spans`. Only the files that hold one
        check untyped defs and only the requested spans are formatted and exported."""

        asked = tuple(spans)
        return sources.resolve_answers(asked)

    @staticmethod
    def _built(
        sources: TypeCheckerSources,
        scope: ExpressionExtractionScope,
    ) -> TypeCheckerSession:
        """One build of `sources`, configured and exported according to `scope`."""

        if importlib.util.find_spec("mypy") is None:
            return AstAnnotationTypeChecker(
                sources.ast_resolver(),
                f"mypy is not installed ({TYPES_EXTRA})",
            )
        build = importlib.import_module("mypy.build")
        errors = importlib.import_module("mypy.errors")
        options = TypeCheckerSession.options()
        options.export_types = True
        options.preserve_asts = True
        unique, shared = TypeCheckerSession.unique_sources(sources, options)
        scope.configure_options(options, unique)
        build_sources = scope.prepare_sources(unique, sources.parsed_trees())
        compiler_sources = CompilerNamespaceSources.prepared(
            unique,
            build_sources,
            TypeCheckerSession.compiler_filesystem(),
            options,
            cache_policy=scope.cache_policy(unique),
        )
        CodemodProgress.phase(f"typing receivers: mypy over {len(build_sources)} files")
        started = perf_counter()
        try:
            with _quiet_mypy():
                try:
                    result = build.build(
                        compiler_sources.entries, options,
                        fscache=compiler_sources.filesystem,
                    )
                except sqlite3.OperationalError:
                    if not options.incremental:
                        raise
                    options.incremental = False
                    options.cache_dir = os.devnull
                    result = build.build(
                        compiler_sources.entries, options,
                        fscache=compiler_sources.filesystem,
                    )
        except errors.CompileError as error:
            return UnavailableTypeChecker(
                "the mypy build failed: " + "\n".join(error.messages)[-500:]
            )
        except (Exception, SystemExit) as error:  # noqa: BLE001 - mypy ICE
            return UnavailableTypeChecker(
                f"the mypy build hit an internal error: {type(error).__name__}: {error}"
            )
        session = BuiltTypeChecker.of(
            result,
            options,
            frozenset(path for path, _source in unique),
            shared,
            compiler_sources,
            scope,
            ast_fallback=sources.ast_resolver(),
        )
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(build_seconds=perf_counter() - started)
        )
        return session

    @staticmethod
    def capture_compiler_providers(
        corpus: SubmittedSourceCorpus,
        graph: Mapping[str, State],
        compiler_sources: CompilerNamespaceSources,
    ) -> SubmittedSourceCorpus:
        """Capture a successor corpus from actual, still-current compiler reads.

        This does not mutate a submitted receipt or certify fresh resolution.
        Unseen providers, negative lookups and generative readers stay OPEN.
        """
        files = {source.identity.resolved_path: source for source in corpus.files}
        filesystem = compiler_sources.filesystem
        hash_digest = importlib.import_module('mypy.util').hash_digest
        for module_name, state in graph.items():
            if state.path is None or filesystem.isdir(state.path):
                continue
            path = Path(compiler_sources.paths.original_path(state.path))
            if path.suffix not in ('.py', '.pyi'):
                raise ValueError(f'Compiler provider is not retained Python source: {path}')
            if state.path not in filesystem.read_cache:
                raise ValueError(f'Compiler provider has no original byte observation: {path}')
            observed = filesystem.read_cache[state.path]
            if (
                filesystem.hash_cache.get(state.path) != state.source_hash
                or hash_digest(observed) != state.source_hash
            ):
                raise ValueError(f'Compiler provider hash differs from its graph state: {path}')
            identity = PythonModulePathIdentity.from_compiler_path(path, module_name)
            resolved = identity.resolved_path
            _ = identity.declared_import_root
            _ = identity.declared_resolved_path
            if resolved in files:
                if files[resolved].content != observed:
                    raise ValueError(f'Compiler provider differs from retained source: {path}')
                continue
            # This is a NEW capture, not retroactive evidence about an old import.
            # Revalidate newly added live providers against the compiler observation.
            status = path.stat()
            content = path.read_bytes()
            after = path.stat()
            before_signature = (
                status.st_dev, status.st_ino, status.st_mode,
                status.st_size, status.st_mtime_ns, status.st_ctime_ns,
            )
            after_signature = (
                after.st_dev, after.st_ino, after.st_mode,
                after.st_size, after.st_mtime_ns, after.st_ctime_ns,
            )
            if (
                before_signature != after_signature
                or content != observed
                or len(content) != status.st_size
            ):
                raise ValueError(f'Compiler provider changed since its observed read: {path}')
            if path.resolve() != resolved:
                raise ValueError(f'Compiler provider association changed during capture: {path}')
            files[resolved] = SubmittedModule(
                identity, content,
                FileStat(path=str(path), mtime_ns=status.st_mtime_ns, size=status.st_size),
            )
        return SubmittedSourceCorpus(corpus.root_sources, tuple(files.values()))

    @staticmethod
    def compiler_filesystem() -> FileSystemCache:
        """Seed mypy's byte/hash owner from retained inputs, not live providers.

        Uncaptured resolution stays live and unsupported for precise admission.
        Positive provider bytes are not a fresh import-closure certificate.
        """
        filesystem = importlib.import_module('mypy.fscache').FileSystemCache()
        hash_digest = importlib.import_module('mypy.util').hash_digest
        directory_leaves: dict[str, list[str]] = defaultdict(list)
        for path, content, observed in PythonModuleInputs.current().compiler_sources():
            name = str(path)
            filesystem.read_cache[name] = content
            filesystem.hash_cache[name] = hash_digest(content)
            filesystem.stat_or_none_cache[name] = os.stat_result((
                stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(content),
                observed.mtime_ns / 1_000_000_000,
                observed.mtime_ns / 1_000_000_000,
                observed.mtime_ns / 1_000_000_000,
            ), {"st_mtime_ns": observed.mtime_ns})
            filesystem.isfile_case_cache[name] = True
            filesystem.exists_case_cache[name] = True
            directory_leaves[os.path.dirname(name)].append(os.path.basename(name))
        for parent, leaves in directory_leaves.items():
            FineGrainedTypeChecker._ensure_virtual_dir(filesystem, parent, 1)
            filesystem.listdir_cache[parent] = list(dict.fromkeys((
                *filesystem.listdir_cache[parent], *leaves,
            )))
        return filesystem

    @staticmethod
    def options() -> Options:
        """The build every scan's type check shares."""

        options = importlib.import_module("mypy.options").Options()
        options.incremental = False
        options.strict_equality = True
        # Unannotated functions are most of the receivers a scan asks about.
        options.check_untyped_defs = True
        # Keep imported declarations: skipping an external factory erases its
        # result before the scanned receiver's generic bounds can be used.
        options.follow_imports = "silent"
        options.ignore_missing_imports = True
        options.python_version = sys.version_info[:2]
        # Raise mypy internal errors as Python exceptions instead of calling
        # sys.exit(2) and aborting an entire scan or plan synthesis run.
        options.raise_exceptions = True
        # Cold rendered diagnostics and fine-grained ErrorInfo must name the same file.
        options.show_absolute_path = True
        # The native parser opens disk files instead of the supplied source state.
        options.native_parser = False
        return options

    @staticmethod
    def unique_sources(
        sources: TypeCheckerSources, options: Options
    ) -> tuple[list[tuple[str, BuildSource]], dict[str, str]]:
        """The sources mypy can build together, and why each other one is left out:
        mypy refuses the whole build when two files claim one module name."""

        sources_by_module: defaultdict[str, list[tuple[str, BuildSource]]] = defaultdict(list)
        for path, source in sources.pathed(options):
            sources_by_module[source.module].append((path, source))
        shared = {
            path: f"module `{module}` is shared by {len(found)} scanned files"
            for module, found in sources_by_module.items()
            if len(found) > 1
            for path, _source in found
        }
        return [only for only, *rest in sources_by_module.values() if not rest], shared

    @staticmethod
    @contextmanager
    def session(sources: TypeCheckerSources) -> Iterator[TypeCheckerSession]:
        session = TypeCheckerSession.started(sources)
        try:
            yield session
        finally:
            session.stop()

    @staticmethod
    @contextmanager
    def scoped_session(
        sources: TypeCheckerSources, spans: Iterable[ReceiverSpan]
    ) -> Iterator[TypeCheckerSession]:
        """Build these sources once, formatting and exporting only `spans`."""

        with sources.scoped_session(spans) as session:
            yield session

    def fine_grained_or_none(self):
        """Return this session when fine-grained, else None."""
        return None


@dataclass(frozen=True)
class AstAnnotationTypeChecker(TypeCheckerSession):
    """PEP 484 AST annotation type checker used when mypy is unavailable."""

    resolver: AstAnnotationResolver
    fallback_reason: str

    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        answers: dict[ReceiverSpan, ReceiverType] = {}
        for span in spans:
            resolved = self.resolver.resolve_span(span)
            answers[span] = (
                resolved
                if resolved is not None
                else FailedReceiverType(self.fallback_reason)
            )
        return answers

    @property
    def status(self) -> str:
        return f"PEP 484 AST annotation fallback ({self.fallback_reason})"


@dataclass(frozen=True)
class UnavailableTypeChecker(TypeCheckerSession):
    """No build: every receiver's type is this failure."""

    reason: str

    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        return {span: FailedReceiverType(self.reason) for span in spans}

    @property
    def status(self) -> str:
        return f"no type checker: {self.reason}"


@dataclass
class DeferredTypeChecker(TypeCheckerSession):
    """One build of these sources, started by the first question asked of it, so a caller
    with several checks pays for the build once and only when a receiver needs it."""

    sources: TypeCheckerSources
    _started: TypeCheckerSession | None = None

    def prewarm(self, request: ScannedBuildRequest = WholeScanRequest()) -> TypeCheckerSession:
        """Start and bind this session once so forked workers share it copy-on-write;
        an in-memory build may hold only what `request` asks about, grown as more is."""
        if self._started is None:
            self._started = TypeCheckerSession.started(self.sources, request)
        return self._started

    def prewarm_files(self, paths: Iterable[str]) -> None:
        asked = frozenset(paths)
        if not asked:
            return
        self.prewarm(AskedFilesRequest(asked)).prewarm_files(asked)

    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        spans = tuple(spans)
        return self.prewarm(
            AskedFilesRequest(frozenset(span.file_path for span in spans))
        ).receiver_types(spans)

    def stop(self) -> None:
        if self._started is not None:
            self._started.stop()
            self._started = None
        else:
            super().stop()

    @property
    def status(self) -> str:
        return "not started" if self._started is None else self._started.status


def _type_info_conjunction(info: object, types: ModuleType) -> tuple[str, ...]:
    """Class fullnames a mypy `TypeInfo` satisfies simultaneously (one for a plain class,
    every base class for a synthetic mypy `<subclass of A and B>` intersection)."""

    if getattr(info, "is_intersection", False):
        return tuple(
            chain.from_iterable(_classes_of(base, types) for base in info.bases)  # type: ignore[attr-defined]
        )
    return (info.fullname,)  # type: ignore[attr-defined]


def _type_info_families(info: object) -> tuple[str, ...]:
    """Non-protocol family roots a class-object `TypeInfo` denotes."""

    if getattr(info, "is_intersection", False):
        return tuple(
            base.type.fullname
            for base in info.bases  # type: ignore[attr-defined]
            if not base.type.is_protocol
            and base.type.fullname != "builtins.object"
        )
    if not getattr(info, "is_protocol", False):
        return (info.fullname,)  # type: ignore[attr-defined]
    return ()


def _instance_conjunction(
    proper: Type, types: ModuleType
) -> tuple[str, ...]:
    """Class fullnames an `Instance` satisfies simultaneously (one for a plain class,
    every base class for a synthetic mypy `<subclass of A and B>` intersection)."""

    return _type_info_conjunction(proper.type, types)  # type: ignore[attr-defined]


def _conjunctions_of(
    found: Type, mypy_types: ModuleType | None = None
) -> tuple[tuple[str, ...], ...]:
    """Union branches of conjunctive class fullnames a mypy type inhabits."""

    types = importlib.import_module("mypy.types") if mypy_types is None else mypy_types
    proper = types.get_proper_type(found)
    match proper:
        case types.Instance():
            conj = _instance_conjunction(proper, types)
            return (conj,) if conj else ()
        case types.TupleType():
            conj = _instance_conjunction(proper.partial_fallback, types)
            return (conj,) if conj else ()
        case types.TypeType():
            return _conjunctions_of(proper.item, types)
        case types.CallableType() | types.Overloaded() if proper.is_type_obj():
            conj = _type_info_conjunction(proper.type_object(), types)
            return (conj,) if conj else ()
        case types.TypeVarType():
            return _conjunctions_of(proper.upper_bound, types)
        case types.UnionType():
            return tuple(
                chain.from_iterable(
                    _conjunctions_of(item, types)
                    for item in proper.items
                    if not isinstance(types.get_proper_type(item), types.NoneType)
                )
            )
    return ()


def _classes_of(found: Type, mypy_types: ModuleType | None = None) -> tuple[str, ...]:
    """The classes a mypy type is: the decoder at the type checker's boundary."""

    types = importlib.import_module("mypy.types") if mypy_types is None else mypy_types
    proper = types.get_proper_type(found)
    match proper:
        case types.Instance():
            return _instance_conjunction(proper, types)
        case types.TupleType():
            return _instance_conjunction(proper.partial_fallback, types)
        case types.TypeType():
            return _classes_of(proper.item, types)
        case types.CallableType() | types.Overloaded() if proper.is_type_obj():
            return _type_info_conjunction(proper.type_object(), types)
        case types.TypeVarType():
            return _classes_of(proper.upper_bound, types)
        case types.UnionType():
            return tuple(
                chain.from_iterable(
                    _classes_of(item, types)
                    for item in proper.items
                    if not isinstance(types.get_proper_type(item), types.NoneType)
                )
            )
    return ()


def _instances_only(found: Type, mypy_types: ModuleType | None = None) -> bool:
    """Whether every value of a mypy type is an instance that is not a class. A
    class is itself an instance of `type`, `object`, its metaclass and any
    protocol it satisfies, so none of those, nor an unknown type, proves it."""

    types = importlib.import_module("mypy.types") if mypy_types is None else mypy_types
    proper = types.get_proper_type(found)
    match proper:
        case types.Instance():
            info = proper.type
            if getattr(info, "is_intersection", False):
                return any(_instances_only(base, types) for base in info.bases)
            return not (
                info.is_protocol
                or info.fullname == "builtins.object"
                or info.has_base("builtins.type")
            )
        case types.TupleType() | types.TypedDictType() | types.LiteralType() | types.NoneType():
            return True
        case types.TypeVarType():
            return _instances_only(proper.upper_bound, types)
        case types.UnionType():
            return all(_instances_only(item, types) for item in proper.items)
    return False


def _families_of(found: Type, mypy_types: ModuleType | None = None) -> tuple[str, ...]:
    """The classes `C` when every value of a mypy type is a class `C` or a subclass:
    `type[C]` for a class that is no protocol, or a union of them; otherwise none."""

    types = importlib.import_module("mypy.types") if mypy_types is None else mypy_types
    proper = types.get_proper_type(found)
    match proper:
        case types.TypeType():
            item = types.get_proper_type(proper.item)
            if isinstance(item, types.TypeVarType):
                item = types.get_proper_type(item.upper_bound)
            if isinstance(item, types.Instance):
                return _type_info_families(item.type)
        case types.CallableType() | types.Overloaded() if proper.is_type_obj():
            return _type_info_families(proper.type_object())
        case types.UnionType():
            families = tuple(_families_of(item, types) for item in proper.items)
            if all(families):
                return tuple(chain.from_iterable(families))
    return ()


@dataclass(frozen=True)
class BuiltTypeChecker(TypeCheckerSession):
    """A finished build's types for the scanned files, keyed by expression span."""

    inferred: Mapping[ReceiverSpan, InferredReceiverType]
    shared: Mapping[str, str]
    ast_fallback: AstAnnotationResolver | None = None

    @classmethod
    def of(
        cls,
        result: BuildResult,
        options: Options,
        paths: frozenset[str],
        shared: Mapping[str, str],
        compiler_sources: CompilerNamespaceSources,
        scope: ExpressionExtractionScope = AllBuiltExpressions(),
        ast_fallback: AstAnnotationResolver | None = None,
    ) -> BuiltTypeChecker:
        """The selected typed expressions of the scanned files, with the classes each is."""

        return cls(
            scope.extract(result, options, paths, compiler_sources), shared, ast_fallback,
        )

    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        started = perf_counter()
        answers = {span: self.answer(span) for span in spans}
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(lookup_seconds=perf_counter() - started, lookups=len(answers))
        )
        return answers

    def answer(self, span: ReceiverSpan) -> ReceiverType:
        if span in self.inferred:
            inferred = self.inferred[span]
            if self.ast_fallback is not None and is_unresolved_any_type(inferred):
                refined = self.ast_fallback.resolve_span(span)
                if refined is not None:
                    return refined
            return inferred
        if span.file_path in self.shared:
            return FailedReceiverType(self.shared[span.file_path])
        if self.ast_fallback is not None:
            refined = self.ast_fallback.resolve_span(span)
            if refined is not None:
                return refined
        return FailedReceiverType(f"the build exported no type at {span.location}")

    @property
    def status(self) -> str:
        return (
            f"mypy typed {len(self.inferred)} expression(s); "
            f"{len(self.shared)} file(s) left out for a module name another file shares"
        )


def _fine_grained_update_fits(delta_size: int, corpus: Mapping[str, object]) -> bool:
    """Whether a delta of `delta_size` modules is one fine-grained update of `corpus`,
    rather than a different corpus that a fresh build serves better."""

    return delta_size <= max(32, len(corpus) // 2)


ExpressionCoords = tuple[int, int, int | None, int | None]
"""Where mypy places an expression: line, column, end line, end column. A node mypy
made rather than parsed may carry no end, so it matches no receiver span."""


def _expression_coords(expression: Expression) -> ExpressionCoords:
    return (expression.line, expression.column, expression.end_line, expression.end_column)


_DOTTED_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+\b")
_LARGE_REPO_SEED_MODULE_THRESHOLD = 200
_LARGE_REPO_SEED_MIN_AVAILABLE_KIB = 2_621_440  # 2.5 GiB


def _host_has_seed_headroom(unique_module_count: int) -> bool:
    """Skip whole-repo cold disk-cache seeding when host RAM is already tight for a large repo."""
    if unique_module_count < _LARGE_REPO_SEED_MODULE_THRESHOLD:
        return True
    try:
        memory = HostMemory.read()
    except OSError:
        return True
    floor = max(memory.critical_floor_kib(), _LARGE_REPO_SEED_MIN_AVAILABLE_KIB)
    return memory.available_kib >= floor


def _ancestor_modules(module_name: str) -> tuple[str, ...]:
    parts = module_name.split(".")
    return tuple(".".join(parts[:end]) for end in range(1, len(parts)))


class _ImportedReachVisitor(ast.NodeVisitor):
    """Single-pass AST visitor collecting imported attribute chains, bare module loads,
    and dotted string constants without materializing ``ModuleNodeIndex``."""

    def __init__(
        self,
        bound_targets: Mapping[str, set[str]],
        modules: set[str],
        packages: set[str],
    ) -> None:
        self._bound_targets = bound_targets
        self._modules = modules
        self._packages = packages
        self._load_probe = _LoadContextProbe()
        self._chain_probe = _AttrRootProbe()

    def visit_Attribute(self, node: ast.Attribute) -> None:
        attrs: list[str] = [node.attr]
        cur: ast.expr = node.value
        while True:
            nested = self._chain_probe.peel(cur)
            if nested is None:
                break
            cur, attr = nested
            attrs.append(attr)
        root_name = self._chain_probe.load_name(cur, self._load_probe)
        if root_name is not None:
            prefixes = self._bound_targets.get(root_name)
            if prefixes:
                attrs.reverse()
                for prefix in prefixes:
                    acc = prefix
                    for attr in attrs:
                        acc = f"{acc}.{attr}"
                        self._modules.add(acc)
                return
        self.visit(cur)

    def visit_Name(self, node: ast.Name) -> None:
        prefixes = self._bound_targets.get(node.id)
        if prefixes and self._load_probe.is_load(node.ctx):
            self._packages.update(prefixes)

    def visit_Constant(self, node: ast.Constant) -> None:
        self._scan_constant(node.value)

    @singledispatchmethod
    def _scan_constant(self, _value: object) -> None:
        return

    @_scan_constant.register
    def _(self, value: str) -> None:
        if "." not in value:
            return
        for token in _DOTTED_IDENT_RE.findall(value):
            head, _, tail = token.partition(".")
            matched_prefixes = self._bound_targets.get(head)
            if not matched_prefixes:
                continue
            for prefix in matched_prefixes:
                acc = prefix
                for attr in tail.split("."):
                    acc = f"{acc}.{attr}"
                    self._modules.add(acc)


class _LoadContextProbe(ast.NodeVisitor):
    """Check whether an ``ast.expr_context`` is ``ast.Load`` via visitor dispatch."""

    def __init__(self) -> None:
        self._matched = False

    def is_load(self, ctx: ast.expr_context) -> bool:
        self._matched = False
        self.visit(ctx)
        return self._matched

    def visit_Load(self, _node: ast.Load) -> None:
        self._matched = True

    def generic_visit(self, _node: ast.AST) -> None:
        return


class _AttrRootProbe(ast.NodeVisitor):
    """Peel nested ``ast.Attribute`` nodes and identify root ``ast.Name`` loads."""

    def __init__(self) -> None:
        self._nested: tuple[ast.expr, str] | None = None
        self._name: ast.Name | None = None

    def peel(self, node: ast.expr) -> tuple[ast.expr, str] | None:
        self._nested = None
        self.visit(node)
        return self._nested

    def load_name(self, node: ast.expr, load_probe: _LoadContextProbe) -> str | None:
        self._name = None
        self.visit(node)
        name_node = self._name
        if name_node is None or not load_probe.is_load(name_node.ctx):
            return None
        return name_node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._nested = (node.value, node.attr)

    def visit_Name(self, node: ast.Name) -> None:
        self._name = node

    def generic_visit(self, _node: ast.AST) -> None:
        return


@dataclass(frozen=True)
class MypyImportReach(ParsedModuleFact):
    """The other modules a mypy build of one module reads.

    A partial build holds every scanned module its selected modules read,
    transitively, keeping package exports and in-memory source overlays aligned
    with a whole-scan build. A module reads its ancestor packages; each module an import names,
    with that module's ancestors; each name a ``from`` import takes, when it is a
    submodule; and every submodule under a module object an import binds, since mypy
    resolves ``pkg.sub`` to any ``pkg.sub`` its build holds, imported here or not.
    Every import statement counts, reachable or not: holding a module nothing reads
    changes no type."""

    modules: frozenset[str]
    packages: frozenset[str]
    """The module objects an import binds: every scanned module under one is read too."""

    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> MypyImportReach:
        modules = set(_ancestor_modules(parsed_module.module_name))
        packages: set[str] = set()
        bound_targets: dict[str, set[str]] = {}
        statements = parsed_module.fact(ModuleImportStatements)
        from_statements = frozenset(statements.import_froms)
        for statement in statements.imports:
            if statement in from_statements:
                continue
            for alias in statement.names:
                modules.add(alias.name)
                modules.update(_ancestor_modules(alias.name))
                local = alias.asname if alias.asname else alias.name.partition(".")[0]
                target = alias.name if alias.asname else alias.name.partition(".")[0]
                bound_targets.setdefault(local, set()).add(target)
        for statement, base in parsed_module.fact(ModuleImportFromTargets).entries:
            modules.add(base)
            modules.update(_ancestor_modules(base))
            for alias in statement.names:
                if alias.name == "*":
                    packages.add(base)
                    continue
                fq = f"{base}.{alias.name}"
                modules.add(fq)
                local = alias.asname or alias.name
                bound_targets.setdefault(local, set()).add(fq)

        if bound_targets:
            with parsed_module.transient_ast() as module_ast:
                _ImportedReachVisitor(bound_targets, modules, packages).visit(
                    module_ast
                )
        return cls(frozenset(modules), frozenset(packages))


class ScannedBuild(ABC):
    """Which scanned modules a live receiver build holds, and what a delta grows it by."""

    def covers_whole_scan(self) -> bool:
        return False

    @abstractmethod
    def holds(self, module_name: str) -> bool:
        raise NotImplementedError

    @abstractmethod
    def delta(
        self,
        changed: list[tuple[str, str]],
        removed: list[tuple[str, str]],
        asked: Sequence[str],
        entered: Sequence[str],
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
        """For one source delta whose `entered` modules are new to the scan: the changed
        and removed modules mypy updates, and the modules the build grows by to hold
        what they and the `asked` modules read."""
        raise NotImplementedError

    @abstractmethod
    def unbuilt(self, module_names: Iterable[str]) -> list[str]:
        """Those of `module_names` the build does not hold yet."""
        raise NotImplementedError

    @abstractmethod
    def describe(self, scanned: int) -> str:
        raise NotImplementedError


class WholeScanBuild(ScannedBuild):
    """Every scanned module is built, and every one a delta brings."""

    def covers_whole_scan(self) -> bool:
        return True

    def holds(self, module_name: str) -> bool:
        del module_name
        return True

    def delta(
        self,
        changed: list[tuple[str, str]],
        removed: list[tuple[str, str]],
        asked: Sequence[str],
        entered: Sequence[str],
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
        del asked, entered, path_by_module, text_by_module
        return changed, removed, []

    def unbuilt(self, module_names: Iterable[str]) -> list[str]:
        del module_names
        return []

    def describe(self, scanned: int) -> str:
        return f"{scanned} module(s)"


@dataclass
class ImportClosureBuild(ScannedBuild):
    """The scanned modules some asked-about files read, transitively (their
    ``MypyImportReach`` within the scan), grown as questions and edits reach more."""

    parsed_by_module: dict[str, ParsedModule]
    built: set[str] = field(default_factory=set)

    def _reach(self, module_name: str, path: str, text: str) -> MypyImportReach:
        parsed = self.parsed_by_module.get(module_name)
        if parsed is None or (parsed.file_path, parsed.source) != (path, text):
            try:
                parsed = SourceModule.from_path_identity(
                    PythonModulePathIdentity(Path(path), module_name), text
                ).parse()
            except SyntaxError:
                # mypy reports the file's syntax error once it builds it; it reads nothing.
                return MypyImportReach(frozenset(), frozenset())
            self.parsed_by_module[module_name] = parsed
        return parsed.fact(MypyImportReach)

    def grow(
        self,
        roots: Iterable[str],
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> list[str]:
        """Add the scanned modules `roots` read, `roots` among them, that the build
        lacks, and return them. The build is closed already, so the walk stops at each
        built module but a root."""

        names = sorted(path_by_module)
        pending = [root for root in roots if root in path_by_module]
        seen = set(pending)
        grown = [root for root in pending if root not in self.built]
        while pending:
            module_name = pending.pop()
            reach = self._reach(
                module_name, path_by_module[module_name], text_by_module[module_name]
            )
            reads = {name for name in reach.modules if name in path_by_module}
            for package in reach.packages:
                prefix = package + "."
                for name in names[bisect_left(names, prefix) :]:
                    if not name.startswith(prefix):
                        break
                    reads.add(name)
            for name in reads:
                if name not in seen and name not in self.built:
                    seen.add(name)
                    grown.append(name)
                    pending.append(name)
        self.built.update(grown)
        return sorted(grown)

    def _read_by_built(
        self,
        entered: Sequence[str],
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> list[str]:
        """Those of the `entered` modules, new to the scan, that a built module reads."""

        new = set(entered)
        read: set[str] = set()
        for module_name in self.built if new else ():
            reach = self._reach(
                module_name, path_by_module[module_name], text_by_module[module_name]
            )
            read.update(new & reach.modules)
            read.update(
                name
                for name in new
                for package in reach.packages
                if name.startswith(package + ".")
            )
        return sorted(read)

    def settled(self, scanned: int) -> ScannedBuild:
        """This closure, or the whole scan when it holds nothing or everything."""

        return self if 0 < len(self.built) < scanned else WholeScanBuild()

    def holds(self, module_name: str) -> bool:
        return module_name in self.built

    def delta(
        self,
        changed: list[tuple[str, str]],
        removed: list[tuple[str, str]],
        asked: Sequence[str],
        entered: Sequence[str],
        path_by_module: Mapping[str, str],
        text_by_module: Mapping[str, str],
    ) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
        built_removed = [
            (module_name, path) for module_name, path in removed if module_name in self.built
        ]
        self.built.difference_update(module_name for module_name, _path in removed)
        built_changed = [
            (module_name, path) for module_name, path in changed if module_name in self.built
        ]
        grown = self.grow(
            (
                *(module_name for module_name, _path in built_changed),
                *asked,
                *self._read_by_built(entered, path_by_module, text_by_module),
            ),
            path_by_module,
            text_by_module,
        )
        built_changed += [(module_name, path_by_module[module_name]) for module_name in grown]
        return built_changed, built_removed, grown

    def unbuilt(self, module_names: Iterable[str]) -> list[str]:
        return sorted(set(module_names) - self.built)

    def describe(self, scanned: int) -> str:
        return (
            f"{len(self.built)} built, the import closure of those asked about, "
            f"of {scanned} module(s)"
        )


@ScanCache.cached
def _incremental_type_checker_slot() -> list[FineGrainedTypeChecker | None]:
    """The active fine-grained mypy engine for this ``ScanCache.scope()``, if seeded."""

    return [None]


def _has_active_incremental_type_checker() -> bool:
    return ScanCache.active() is not None and _incremental_type_checker_slot()[0] is not None


def release_mypy_process_global_caches(*, force: bool = False) -> int:
    """Release mypy's process-global AST and subtype-cache singletons when no
    incremental `FineGrainedTypeChecker` is live in the active `ScanCache`."""
    if not force and _has_active_incremental_type_checker():
        return 0
    released = 0
    if "mypy.modules_state" in sys.modules:
        import mypy.modules_state

        modules_state = mypy.modules_state.modules_state
        released += len(modules_state.modules)
        modules_state.modules.clear()
        if modules_state.node_fixer is not None:
            modules_state.node_fixer = None
            released += 1
    if "mypy.typestate" in sys.modules:
        import mypy.typestate

        type_state = mypy.typestate.type_state
        released += (
            len(type_state._subtype_caches)
            + len(type_state._negative_subtype_caches)
            + len(type_state.bind_self_cache)
            + len(type_state._rechecked_types)
            + len(type_state._attempted_protocols)
            + len(type_state._checked_against_members)
            + (len(type_state.proto_deps) if type_state.proto_deps is not None else 0)
            + len(type_state._assuming)
            + len(type_state._assuming_proper)
            + len(type_state.inferring)
        )
        type_state.reset_all_subtype_caches()
        type_state.reset_protocol_deps()
        type_state.bind_self_cache.clear()
        type_state._rechecked_types.clear()
        type_state._attempted_protocols.clear()
        type_state._checked_against_members.clear()
        type_state._assuming.clear()
        type_state._assuming_proper.clear()
        type_state.inferring.clear()
    return released


ResidentRepoStore.register_clearable(release_mypy_process_global_caches)



def _type_checker_temp_dir() -> str:
    """Scratch directory on the persistent cache filesystem (avoids small /tmp tmpfs
    quotas and keeps SQLite temp files on the same filesystem as cached baselines)."""
    temp_dir = advisor_cache_layout.type_baseline_cache_dir() / "tmp"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return str(temp_dir)


def _cleanup_owned_tempdir(
    temp_dir: tempfile.TemporaryDirectory[str],
    owner_pid: int,
) -> None:
    if os.getpid() != owner_pid:
        return
    try:
        temp_dir.cleanup()
    except OSError:
        return


@dataclass(frozen=True)
class _ExportedTypeDiskCache:
    """Per-seed SQLite cache of formatted expression types for untouched seeded files."""

    db_path: Path
    sources_digest: str

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute(
            "CREATE TABLE IF NOT EXISTS exported_types ("
            "sources_digest TEXT NOT NULL, "
            "file_path TEXT NOT NULL, "
            "payload BLOB NOT NULL, "
            "PRIMARY KEY (sources_digest, file_path))"
        )
        return conn

    def _reset_corrupt_files(self) -> None:
        for path in (
            self.db_path,
            Path(f"{self.db_path}-wal"),
            Path(f"{self.db_path}-shm"),
        ):
            path.unlink(missing_ok=True)

    def load_many(
        self,
        file_paths: Sequence[str],
    ) -> dict[str, dict[ExpressionCoords, InferredReceiverType]]:
        if not file_paths or not self.db_path.is_file():
            return {}
        loaded: dict[str, dict[ExpressionCoords, InferredReceiverType]] = {}
        try:
            with closing(self._connect()) as conn:
                for start in range(0, len(file_paths), 400):
                    chunk = file_paths[start : start + 400]
                    placeholders = ",".join("?" for _ in chunk)
                    rows = conn.execute(
                        "SELECT file_path, payload FROM exported_types "
                        f"WHERE sources_digest = ? AND file_path IN ({placeholders})",
                        (self.sources_digest, *chunk),
                    ).fetchall()
                    for file_path, payload in rows:
                        loaded[file_path] = pickle.loads(payload)
        except (OSError, sqlite3.Error, pickle.UnpicklingError, EOFError):
            self._reset_corrupt_files()
            return {}
        return loaded

    def store_many(
        self,
        entries: Mapping[str, dict[ExpressionCoords, InferredReceiverType]],
    ) -> None:
        if not entries:
            return
        rows = [
            (
                self.sources_digest,
                file_path,
                pickle.dumps(inferred_map, protocol=pickle.HIGHEST_PROTOCOL),
            )
            for file_path, inferred_map in entries.items()
        ]
        try:
            with closing(self._connect()) as conn:
                with conn:
                    conn.executemany(
                        "INSERT OR REPLACE INTO exported_types "
                        "(sources_digest, file_path, payload) VALUES (?, ?, ?)",
                        rows,
                    )
        except (OSError, sqlite3.Error):
            self._reset_corrupt_files()


@dataclass(frozen=True)
class _FineGrainedSessionDiskCache:
    """Persistent fine-grained SQLite cache for `FineGrainedTypeChecker.seeded`."""

    cache_root: Path

    @classmethod
    def default(cls) -> _FineGrainedSessionDiskCache:
        return cls(
            cache_root=advisor_cache_layout.type_baseline_cache_dir() / "fg_sessions"
        )

    @staticmethod
    def _lineage_digest(
        unique: Sequence[tuple[str, BuildSource]],
        options: Options,
    ) -> str:
        version_mod = importlib.import_module("mypy.version")
        top_packages = sorted({source.module.split(".", 1)[0] for _path, source in unique})
        payload = json.dumps(
            {
                "v": 2,
                "mypy": str(getattr(version_mod, "__version__", "")),
                "py": [sys.version_info.major, sys.version_info.minor],
                "opt_py": list(options.python_version),
                "untyped": bool(options.check_untyped_defs),
                "packages": top_packages,
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def db_path(self, digest: str) -> Path:
        return self.cache_root / digest[:2] / f"{digest}.db"

    def exported_types_db_path(self, digest: str) -> Path:
        return self.cache_root / digest[:2] / f"{digest}.exported_types.sqlite"

    def meta_path(self, digest: str) -> Path:
        return self.cache_root / digest[:2] / f"{digest}.meta.json"

    @staticmethod
    def _source_hashes(unique: Sequence[tuple[str, BuildSource]]) -> dict[str, str]:
        return {
            source.module: hashlib.sha256((source.text or "").encode("utf-8")).hexdigest()
            for _path, source in unique
        }

    @staticmethod
    def _disk_cache_policy(
        namespace_scope: str,
        *,
        mtimes: Mapping[str, int],
        absent_paths: frozenset[str] = frozenset(),
    ) -> IncrementalCacheBuildPolicy:
        return IncrementalCacheBuildPolicy(namespace_scope, mtimes, 1, absent_paths)

    @staticmethod
    def _read_meta(meta_file: Path) -> tuple[str, dict[str, str]] | None:
        try:
            lines = meta_file.read_text(encoding="utf-8").splitlines()
        except OSError:
            return None
        if not lines or not lines[0]:
            return None
        namespace_scope = lines[0]
        saved_hashes: dict[str, str] = {}
        for entry in lines[1:]:
            digest_val, sep, path = entry.partition("\t")
            if not sep or not path:
                return None
            saved_hashes[path] = digest_val
        return namespace_scope, saved_hashes

    @staticmethod
    def _format_meta(namespace_scope: str, hashes: Mapping[str, str]) -> str:
        lines = [namespace_scope]
        lines.extend(f"{hashes[path]}\t{path}" for path in sorted(hashes))
        return "\n".join(lines) + "\n"

    def _load_from_db(
        self,
        digest: str,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> tuple[
        FineGrainedBuildManager,
        CompilerNamespaceSources,
        Options,
        tempfile.TemporaryDirectory[str],
    ] | None:
        db_file = self.db_path(digest)
        meta_file = self.meta_path(digest)
        if not db_file.is_file() or not meta_file.is_file():
            return None
        parsed_meta = self._read_meta(meta_file)
        if parsed_meta is None:
            return None
        namespace_scope, saved_hashes = parsed_meta

        current_hashes = self._source_hashes(unique)
        mtimes: dict[str, int] = {}
        changed_count = 0
        for path, source in unique:
            mod = source.module
            if saved_hashes.get(mod) == current_hashes[mod]:
                mtimes[path] = 1
            else:
                mtimes[path] = 2
                changed_count += 1
        ns_root = advisor_cache_layout.type_baseline_cache_dir() / "ns" / namespace_scope
        absent_modules = frozenset(
            mod for mod in saved_hashes if mod not in current_hashes
        )
        absent_paths = frozenset(
            candidate
            for mod in absent_modules
            for candidate in (
                str(ns_root / f"{mod.replace('.', '/')}.py"),
                str(ns_root / mod.replace(".", "/") / "__init__.py"),
            )
        )
        changed_count += len(absent_modules)
        if changed_count * 4 > max(1, len(current_hashes)):
            return None

        build = importlib.import_module("mypy.build")
        update_mod = importlib.import_module("mypy.server.update")
        scratch_dir = self.cache_root / "tmp"
        scratch_dir.mkdir(parents=True, exist_ok=True)
        temp_dir = tempfile.TemporaryDirectory(
            prefix="nra-fg-session-", dir=str(scratch_dir)
        )
        try:
            options = FineGrainedTypeChecker.options()
            options.cache_dir = temp_dir.name
            options.fine_grained_incremental = True
            options.use_fine_grained_cache = True
            options.cache_fine_grained = False
            options.sqlite_cache = True
            options.sqlite_num_shards = 1
            options.fixed_format_cache = True
            options.export_types = False
            options.preserve_asts = False

            target_db = Path(temp_dir.name) / _mypy_cache_db_relative_path(options)
            target_db.parent.mkdir(parents=True, exist_ok=True)
            linked = False
            if changed_count == 0:
                try:
                    if not os.access(db_file, os.W_OK):
                        os.chmod(db_file, 0o644)
                    os.symlink(db_file, target_db)
                    linked = True
                except OSError:
                    shutil.copyfile(db_file, target_db)
                    os.chmod(target_db, 0o644)
            else:
                shutil.copyfile(db_file, target_db)
                os.chmod(target_db, 0o644)

            policy = self._disk_cache_policy(
                namespace_scope,
                mtimes=mtimes,
                absent_paths=absent_paths,
            )
            fscache = TypeCheckerSession.compiler_filesystem()
            compiler_sources = CompilerNamespaceSources.prepared(
                unique,
                [source for _path, source in unique],
                fscache,
                options,
                cache_policy=policy,
            )
            try:
                with suspend_cyclic_gc(), _quiet_mypy():
                    result = build.build(
                        compiler_sources.entries,
                        options,
                        fscache=compiler_sources.filesystem,
                        extra_plugins=list(_deserialized_builtins_plugins(options)),
                    )
            except sqlite3.OperationalError:
                if not linked:
                    raise
                target_db.unlink(missing_ok=True)
                shutil.copyfile(db_file, target_db)
                os.chmod(target_db, 0o644)
                with suspend_cyclic_gc(), _quiet_mypy():
                    result = build.build(
                        compiler_sources.entries,
                        options,
                        fscache=compiler_sources.filesystem,
                        extra_plugins=list(_deserialized_builtins_plugins(options)),
                    )
            _finalize_deserialized_builtins_repair(result.manager)
            manager: FineGrainedBuildManager = update_mod.FineGrainedBuildManager(result)
            return manager, compiler_sources, options, temp_dir
        except (OSError, sqlite3.Error, *_MYPY_INCREMENTAL_ICE_ERRORS) as exc:
            _MYPY_INCREMENTAL_ICE_LOGGER.debug(
                "mypy fine-grained disk cache load fallback: %s", exc
            )
            temp_dir.cleanup()
            return None

    def _seed_db(
        self,
        digest: str,
        unique: Sequence[tuple[str, BuildSource]],
    ) -> bool:
        build = importlib.import_module("mypy.build")
        db_file = self.db_path(digest)
        meta_file = self.meta_path(digest)
        namespace_scope = f"fg-{digest[:16]}"
        try:
            db_file.parent.mkdir(parents=True, exist_ok=True)
            scratch_dir = self.cache_root / "tmp"
            scratch_dir.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(
                prefix="nra-fg-seed-", dir=str(scratch_dir)
            ) as staging_dir:
                options = FineGrainedTypeChecker.options()
                options.cache_dir = staging_dir
                options.fine_grained_incremental = False
                options.cache_fine_grained = True
                options.use_fine_grained_cache = False
                options.sqlite_cache = True
                options.sqlite_num_shards = 1
                options.fixed_format_cache = True
                options.export_types = False
                options.preserve_asts = False

                policy = self._disk_cache_policy(
                    namespace_scope,
                    mtimes={},
                )
                fscache = TypeCheckerSession.compiler_filesystem()
                compiler_sources = CompilerNamespaceSources.prepared(
                    unique,
                    [source for _path, source in unique],
                    fscache,
                    options,
                    cache_policy=policy,
                )
                with suspend_cyclic_gc(), _quiet_mypy():
                    build.build(
                        compiler_sources.entries,
                        options,
                        fscache=compiler_sources.filesystem,
                    )
                del compiler_sources, fscache
                gc.collect()
                staged_db = Path(staging_dir) / _mypy_cache_db_relative_path(options)
                if not staged_db.is_file():
                    return False
                tmp_db = db_file.with_suffix(f".db.tmp.{os.getpid()}.{uuid4().hex[:8]}")
                shutil.copyfile(staged_db, tmp_db)
                os.chmod(tmp_db, 0o644)
                os.replace(tmp_db, db_file)

                meta_payload = self._format_meta(namespace_scope, self._source_hashes(unique))
                tmp_meta = meta_file.with_suffix(f".json.tmp.{os.getpid()}.{uuid4().hex[:8]}")
                tmp_meta.write_text(meta_payload, encoding="utf-8")
                os.replace(tmp_meta, meta_file)
            return True
        except (OSError, sqlite3.Error, *_MYPY_INCREMENTAL_ICE_ERRORS) as exc:
            _MYPY_INCREMENTAL_ICE_LOGGER.debug(
                "mypy fine-grained disk cache seed fallback: %s", exc
            )
            db_file.unlink(missing_ok=True)
            meta_file.unlink(missing_ok=True)
            return False

    def load_or_seed(
        self,
        unique: Sequence[tuple[str, BuildSource]],
        options: Options,
        *,
        allow_seed: bool,
    ) -> tuple[
        FineGrainedBuildManager,
        CompilerNamespaceSources,
        Options,
        tempfile.TemporaryDirectory[str],
        _ExportedTypeDiskCache,
    ] | None:
        if len(unique) < 16:
            return None
        digest = self._lineage_digest(unique, options)
        loaded = self._load_from_db(digest, unique)
        if loaded is None:
            if not allow_seed or not self._seed_db(digest, unique):
                return None
            loaded = self._load_from_db(digest, unique)
        if loaded is None:
            return None
        sources_digest = hashlib.sha256(
            json.dumps(self._source_hashes(unique), sort_keys=True).encode("utf-8")
        ).hexdigest()
        exported_cache = _ExportedTypeDiskCache(
            db_path=self.exported_types_db_path(digest),
            sources_digest=sources_digest,
        )
        return (*loaded, exported_cache)


class FineGrainedTypeChecker(TypeCheckerSession):
    """One live in-memory mypy ``FineGrainedBuildManager`` updated on source deltas.

    Seeded once before ``RefactorSearch`` forks so every worker inherits the built
    module graph copy-on-write and updates only the files a candidate move changed,
    without touching disk or rebuilding untouched modules.
    """

    def __init__(
        self,
        manager: FineGrainedBuildManager,
        compiler_sources: CompilerNamespaceSources,
        options: Options,
        format_type_bare: object,
        mypy_types: ModuleType,
        subexpressions: Callable[[MypyFile], list[Expression]],
        module_prefix: Callable[[dict[str, State], str], str | None],
        hash_digest: Callable[[bytes], str],
        text_by_module: dict[str, str],
        path_by_module: dict[str, str],
        shared: dict[str, str],
        build_scope: ScannedBuild,
        cache_tempdir: tempfile.TemporaryDirectory[str] | None = None,
        lazy_export: bool = False,
        exported_types_cache: _ExportedTypeDiskCache | None = None,
    ) -> None:
        self._manager = manager
        self._compiler_sources = compiler_sources
        self._fscache = compiler_sources.filesystem
        self._options = options
        self._format_type_bare = format_type_bare
        self._mypy_types = mypy_types
        self._subexpressions = subexpressions
        self._module_prefix = module_prefix
        self._hash_digest = hash_digest
        self._text_by_module = text_by_module
        self._path_by_module = path_by_module
        self._state_by_path = compiler_sources.canonical_states(manager.graph)
        self._shared = shared
        self._raw_by_file: dict[str, dict[ExpressionCoords, Type]] = {}
        self._formatted_by_file: dict[str, dict[ReceiverSpan, InferredReceiverType]] = {}
        self._file_versions: dict[str, int] = {}
        self._mtime = compiler_sources.mtime
        self._deferred_split_delta: list[tuple[str, str, str]] = []
        self._split_touched_modules: set[str] = set()
        self._split_typed_coords_by_file: dict[
            str, frozenset[tuple[int, int, int, int]]
        ] = {}
        self._pending_presync: (
            tuple[
                int,
                int | None,
                int,
                int,
                dict[str, tuple[str, str]],
                dict[str, tuple[str, str]] | None,
            ]
            | None
        ) = None
        self._member_expr_cls = importlib.import_module("mypy.nodes").MemberExpr
        self._failed: bool = False
        self._ast_fallback = AstAnnotationResolver(
            path_by_module=self._path_by_module,
            text_by_module=self._text_by_module,
        )
        self._build_scope = build_scope
        self._exported_files: set[str] = (
            set() if lazy_export else set(self._state_by_path)
        )
        self._exported_types_cache = exported_types_cache
        self._cached_inferred_by_file: dict[
            str, dict[ExpressionCoords, InferredReceiverType]
        ] = {}
        self._has_applied_delta: bool = False
        self._cache_tempdir = cache_tempdir
        if cache_tempdir is not None:
            weakref.finalize(self, _cleanup_owned_tempdir, cache_tempdir, os.getpid())

    @staticmethod
    def options() -> Options:
        """The native receiver-update mode, before namespace roots are projected."""
        options = TypeCheckerSession.options()
        options.incremental = True
        options.fine_grained_incremental = True
        options.use_fine_grained_cache = False
        options.local_partial_types = True
        options.cache_dir = os.devnull
        options.export_types = True
        options.preserve_asts = True
        options.ignore_errors = False
        return options

    def _rebuild_whole_scan(self) -> bool:
        """Replace a small closure build in place with a whole-scan build, freeing the closure
        graph first so memory never holds two mypy builds at once."""
        build = importlib.import_module("mypy.build")
        errors = importlib.import_module("mypy.errors")
        modulefinder = importlib.import_module("mypy.modulefinder")
        update_mod = importlib.import_module("mypy.server.update")

        canonical = [
            (path, modulefinder.BuildSource(path, module_name, None))
            for module_name, path in self._path_by_module.items()
        ]
        self._state_by_path.clear()
        self._raw_by_file.clear()
        self._formatted_by_file.clear()
        self._split_typed_coords_by_file.clear()
        self._failed = True
        del self._manager
        gc.collect()
        started = perf_counter()
        self._options = self.options()
        self._compiler_sources = CompilerNamespaceSources.prepared(
            canonical, [source for _path, source in canonical],
            self._fscache, self._options, self._mtime,
        )
        self._mtime = self._compiler_sources.mtime
        try:
            with _quiet_mypy():
                result = build.build(
                    self._compiler_sources.entries, self._options, fscache=self._fscache,
                )
                self._manager = update_mod.FineGrainedBuildManager(result)
        except errors.CompileError:
            return False
        self._failed = False
        self._state_by_path = self._compiler_sources.canonical_states(self._manager.graph)
        self._build_scope = WholeScanBuild()
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(build_seconds=perf_counter() - started)
        )
        return True

    def _grow_to_whole_scan(self) -> bool:
        if self._failed or not self._flush_deferred_split_delta():
            return False
        unbuilt = self._build_scope.unbuilt(self._path_by_module)
        if not unbuilt:
            self._build_scope = WholeScanBuild()
            return not self._failed
        if not _fine_grained_update_fits(len(unbuilt), self._path_by_module):
            return self._rebuild_whole_scan()
        if self._apply_delta_and_touched([], [], self._shared, unbuilt) is None:
            return False
        self._build_scope = WholeScanBuild()
        return not self._failed

    def file_version(self, file_path: str) -> int | None:
        return self._file_versions.get(file_path, 0)

    @staticmethod
    def _ensure_virtual_dir(fscache: FileSystemCache, directory: str, mtime: int) -> None:
        norm = os.path.normpath(directory)
        if norm in fscache.listdir_cache:
            return
        pending: list[str] = []
        cursor = norm
        while cursor not in fscache.listdir_cache:
            if os.path.isdir(cursor):
                try:
                    fscache.listdir_cache[cursor] = list(os.listdir(cursor))
                except OSError:
                    fscache.listdir_cache[cursor] = []
                break
            pending.append(cursor)
            parent = os.path.normpath(os.path.dirname(cursor))
            if parent == cursor:
                fscache.listdir_cache[cursor] = []
                break
            cursor = parent
        dir_stat = os.stat_result(
            (stat.S_IFDIR | 0o755, 0, 0, 2, 0, 0, 0, mtime, mtime, mtime)
        )
        for virtual_dir in reversed(pending):
            fscache.stat_or_none_cache[virtual_dir] = dir_stat
            fscache.exists_case_cache[virtual_dir] = True
            fscache.listdir_error_cache.pop(virtual_dir, None)
            fscache.listdir_cache.setdefault(virtual_dir, [])
            parent = os.path.normpath(os.path.dirname(virtual_dir))
            child = os.path.basename(virtual_dir)
            if parent != virtual_dir and parent in fscache.listdir_cache:
                entries = fscache.listdir_cache[parent]
                if child and child not in entries:
                    entries.append(child)

    @classmethod
    def _put_memory_file(
        cls,
        fscache: FileSystemCache,
        hash_digest: Callable[[bytes], str],
        path: str,
        text: str,
        mtime: int,
        register_in_dir: bool,
    ) -> None:
        retained = fscache.read_cache.get(path)
        if retained is not None:
            decoded = importlib.import_module("mypy.util").decode_python_encoding(retained)
            if text == decoded or text == decoded.replace("\r\n", "\n").replace("\r", "\n"):
                return
        encoding, _lines = tokenize.detect_encoding(io.BytesIO(text.encode("utf-8")).readline)
        data = text.encode(encoding)
        fscache.read_cache[path] = data
        fscache.hash_cache[path] = hash_digest(data)
        fscache.read_error_cache.pop(path, None)
        fscache.stat_or_none_cache[path] = os.stat_result(
            (stat.S_IFREG | 0o644, 0, 0, 1, 0, 0, len(data), mtime, mtime, mtime)
        )
        fscache.isfile_case_cache[path] = True
        fscache.exists_case_cache[path] = True
        parent = os.path.normpath(os.path.dirname(path))
        if register_in_dir or parent in fscache.listdir_cache:
            cls._ensure_virtual_dir(fscache, parent, mtime)
            name = os.path.basename(path)
            entries = fscache.listdir_cache[parent]
            if name and name not in entries:
                entries.append(name)

    @staticmethod
    def _remove_memory_file(
        fscache: FileSystemCache,
        manager: FineGrainedBuildManager,
        module_name: str,
        path: str,
    ) -> None:
        fscache.read_cache.pop(path, None)
        fscache.hash_cache.pop(path, None)
        fscache.read_error_cache.pop(path, None)
        fscache.stat_or_none_cache[path] = None
        fscache.isfile_case_cache[path] = False
        fscache.exists_case_cache[path] = False
        parent = os.path.normpath(os.path.dirname(path))
        if parent in fscache.listdir_cache:
            name = os.path.basename(path)
            entries = fscache.listdir_cache[parent]
            if name in entries:
                entries.remove(name)
        manager.manager.ast_cache.pop(module_name, None)

    def _delete_memory_file(self, module_name: str, path: str) -> None:
        self._remove_memory_file(self._fscache, self._manager, module_name, path)

    @classmethod
    def seeded(
        cls, sources: SourceTexts, request: ScannedBuildRequest = WholeScanRequest()
    ) -> TypeCheckerSession:
        """Seed one live ``FineGrainedBuildManager`` over ``sources`` in memory: over
        every one, or over what `request` asks about, grown as later questions and
        edits reach more."""

        if importlib.util.find_spec("mypy") is None:
            return AstAnnotationTypeChecker(
                sources.ast_resolver(),
                f"mypy is not installed ({TYPES_EXTRA})",
            )
        build = importlib.import_module("mypy.build")
        errors = importlib.import_module("mypy.errors")
        modulefinder = importlib.import_module("mypy.modulefinder")
        update_mod = importlib.import_module("mypy.server.update")
        subexpr_mod = importlib.import_module("mypy.server.subexpr")
        util_mod = importlib.import_module("mypy.util")
        messages_mod = importlib.import_module("mypy.messages")
        mypy_types = importlib.import_module("mypy.types")

        options = cls.options()

        unique, shared = TypeCheckerSession.unique_sources(sources, options)
        fscache: FileSystemCache = TypeCheckerSession.compiler_filesystem()
        hash_digest: Callable[[bytes], str] = util_mod.hash_digest
        build_source = modulefinder.BuildSource
        text_by_module: dict[str, str] = {}
        path_by_module: dict[str, str] = {}
        build_sources: list[BuildSource] = []
        for path, source in unique:
            text_by_module[source.module] = source.text or ""
            path_by_module[source.module] = path
        started = perf_counter()
        disk_cache = _FineGrainedSessionDiskCache.default()
        disk_loaded = disk_cache.load_or_seed(
            unique,
            options,
            allow_seed=False,
        )
        if disk_loaded is None:
            build_scope = request.settled(sources, path_by_module, text_by_module)
            for path, source in unique:
                if build_scope.holds(source.module):
                    build_sources.append(build_source(path, source.module, None))
            CodemodProgress.phase(
                f"typing receivers: mypy over {len(build_sources)} of {len(sources.modules)} files"
            )
            if (
                build_scope.covers_whole_scan()
                or len(build_sources) * 4 >= len(unique) * 3
                or len(build_sources) >= 64
            ) and _host_has_seed_headroom(len(unique)):
                disk_loaded = disk_cache.load_or_seed(
                    unique,
                    options,
                    allow_seed=True,
                )
        if disk_loaded is not None:
            (
                manager,
                compiler_sources,
                options,
                cache_tempdir,
                exported_types_cache,
            ) = disk_loaded
            build_scope = WholeScanBuild()
            lazy_export = True
        else:
            cache_tempdir = None
            lazy_export = False
            exported_types_cache = None
            compiler_sources = CompilerNamespaceSources.prepared(
                unique, build_sources, fscache, options,
            )
            try:
                with _quiet_mypy():
                    result = build.build(compiler_sources.entries, options, fscache=fscache)
                    manager = update_mod.FineGrainedBuildManager(result)
            except errors.CompileError as error:
                return UnavailableTypeChecker(
                    "the mypy build failed: " + "\n".join(error.messages)[-500:]
                )
            except (Exception, SystemExit) as error:  # noqa: BLE001 - mypy ICE
                return UnavailableTypeChecker(
                    f"the mypy build hit an internal error: {type(error).__name__}: {error}"
                )
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(build_seconds=perf_counter() - started)
        )
        checker = cls(
            manager=manager,
            compiler_sources=compiler_sources,
            options=options,
            format_type_bare=messages_mod.format_type_bare,
            mypy_types=mypy_types,
            subexpressions=subexpr_mod.get_subexpressions,
            module_prefix=update_mod.module_prefix,
            hash_digest=hash_digest,
            text_by_module=text_by_module,
            path_by_module=path_by_module,
            shared=shared,
            build_scope=build_scope,
            cache_tempdir=cache_tempdir,
            lazy_export=lazy_export,
            exported_types_cache=exported_types_cache,
        )
        return checker

    def _retire_unreachable_instances(self) -> tuple[str, ...]:
        """Retire native graph instances, leaving available source views intact."""
        graph = self._manager.graph
        neighbors: dict[str | None, tuple[str | None, ...]] = {
            None: tuple(
                name for name in self._path_by_module if self._build_scope.holds(name)
            ),
            **{
                name: tuple(
                    dependency
                    for dependency in chain(state.ancestors or (), state.dependencies)
                    if dependency in graph
                )
                for name, state in graph.items()
            },
        }
        reachable = frozenset(DirectedGraph(neighbors).reachable_from(None))
        retired = [
            (name, state.xpath) for name, state in graph.items()
            if name not in reachable
        ]
        if retired:
            self._manager.update([], retired)
        return tuple(name for name, _path in retired)

    def _path_has_exported_types(self, path: str) -> bool:
        if not self._options.export_types:
            return False
        state = self._state_by_path.get(path)
        return state is not None and state.tree is not None

    def _apply_delta_and_touched(
        self,
        changed: list[tuple[str, str, str]],
        removed: list[tuple[str, str]],
        shared: dict[str, str],
        asked: Iterable[str] = (),
    ) -> set[str] | None:
        """Apply one source delta; a closure build also grows by the scanned modules
        the changed built modules and the `asked` modules newly read."""

        asked = tuple(asked)
        if not any((changed, removed, asked)):
            self._shared = shared
            return set()
        if changed or removed:
            self._has_applied_delta = True
            self._cached_inferred_by_file.clear()
        started = perf_counter()
        entered = [
            module_name
            for module_name, _path, _text in changed
            if module_name not in self._path_by_module
        ]
        if removed or entered or any(
            self._path_by_module[module_name] != path
            for module_name, path, _text in changed
        ):
            next_canonical = dict(self._path_by_module)
            for module_name, _path in removed:
                next_canonical.pop(module_name)
            next_canonical.update(
                (module_name, path) for module_name, path, _text in changed
            )
            next_paths = self._compiler_sources.paths.reselected(next_canonical)
            if next_paths is None:
                return None
            next_texts = dict(self._text_by_module)
            for module_name, _path in removed:
                next_texts.pop(module_name)
            next_texts.update(
                (module_name, text) for module_name, _path, text in changed
            )
            source_type = importlib.import_module("mypy.modulefinder").BuildSource
            canonical = [
                (path, source_type(path, name, next_texts[name]))
                for name, path in next_canonical.items()
            ]
            planned = CompilerNamespaceSources.prepared(
                canonical,
                [source for _path, source in canonical
                 if self._build_scope.holds(source.module) or source.module in entered],
                TypeCheckerSession.compiler_filesystem(), self.options(),
            )
            if planned.paths.native_originals != next_paths.native_originals:
                return None
            self._compiler_sources.paths = next_paths
        for module_name, path in removed:
            self._text_by_module.pop(module_name, None)
            self._path_by_module.pop(module_name, None)
            self._state_by_path.pop(path, None)
            self._raw_by_file.pop(path, None)
            self._formatted_by_file.pop(path, None)
            self._split_typed_coords_by_file.pop(path, None)
            self._file_versions[path] = self._file_versions.get(path, 0) + 1
        for module_name, path, text in changed:
            old_path = self._path_by_module.get(module_name)
            if old_path is not None and old_path != path:
                self._delete_memory_file(module_name, old_path)
                self._state_by_path.pop(old_path, None)
                self._raw_by_file.pop(old_path, None)
                self._formatted_by_file.pop(old_path, None)
                self._split_typed_coords_by_file.pop(old_path, None)
                self._file_versions[old_path] = self._file_versions.get(old_path, 0) + 1
            self._mtime += 1
            is_new = module_name not in self._path_by_module or old_path != path
            self._put_memory_file(
                self._fscache,
                self._hash_digest,
                path,
                text,
                self._mtime,
                register_in_dir=is_new or not os.path.exists(path),
            )
            self._compiler_sources.refresh_original(path, self._mtime)
            for view in self._compiler_sources.paths.by_original[path]:
                self._manager.manager.ast_cache.pop(view.module, None)
            self._text_by_module[module_name] = text
            self._path_by_module[module_name] = path
        self._ast_fallback.invalidate_paths(
            (
                *(path for _m, path in removed),
                *(path for _m, path, _t in changed),
            )
        )
        self._ast_fallback._module_by_path.update(
            {
                os.path.normpath(path): module_name
                for module_name, path, _text in changed
            }
        )
        self._ast_fallback._module_by_path.update(
            {path: module_name for module_name, path, _text in changed}
        )
        built_changed, _removed_entries, grown = self._build_scope.delta(
            [(module_name, path) for module_name, path, _text in changed],
            removed,
            asked,
            entered,
            self._path_by_module,
            self._text_by_module,
        )
        built_names = frozenset(name for name, _path in built_changed)
        self._compiler_sources.materialize(built_names, self._mtime)
        native_changed = {
            name: self._compiler_sources.paths.by_module[name].address
            for name in built_names
        }
        for name, address, _text in self._compiler_sources.paths.changed_views(
            changed, self._manager.graph,
        ):
            if name in built_names or name in self._manager.graph:
                native_changed[name] = address
        built_changed = list(native_changed.items())
        self._manager.previous_targets_with_errors = set()
        updated_modules: list[str] = []
        processed_targets: list[str] = []
        retired: tuple[str, ...] = ()
        if built_changed or removed:
            try:
                with _quiet_mypy():
                    self._manager.update(built_changed, [])
                    if self._manager.blocking_error is None and not self._manager.stale:
                        updated_modules = list(self._manager.updated_modules)
                        processed_targets = list(self._manager.processed_targets)
                        retired = self._retire_unreachable_instances()
                        if retired:
                            updated_modules.extend(self._manager.updated_modules)
                            processed_targets.extend(self._manager.processed_targets)
            except (Exception, SystemExit):  # noqa: BLE001 - mypy fine-grained ICE
                self._failed = True
                return None
            if self._manager.blocking_error is not None or self._manager.stale:
                self._failed = True
                return None
        touched_modules: set[str] = (
            {module_name for module_name, _path, _text in changed}
            | {module_name for module_name, _path in removed}
            | set(grown)
            | set(updated_modules)
            | set(retired)
            | {parent for name in retired for parent in _ancestor_modules(name)}
        )
        for target in processed_targets:
            prefix = self._module_prefix(self._manager.graph, target)
            if prefix is not None:
                touched_modules.add(prefix)
        touched_paths = {
            touched_view.original
            for module_name in touched_modules
            if (touched_view := self._compiler_sources.paths.by_module.get(module_name)) is not None
        }
        canonical_names: set[str] = set()
        for touched_path in touched_paths:
            self._raw_by_file.pop(touched_path, None)
            self._formatted_by_file.pop(touched_path, None)
            self._split_typed_coords_by_file.pop(touched_path, None)
            self._state_by_path.pop(touched_path, None)
            self._file_versions[touched_path] = self._file_versions.get(touched_path, 0) + 1
            canonical_names.update(
                view.module
                for view in self._compiler_sources.paths.by_original[touched_path]
                if view.module in self._compiler_sources.paths.canonical_paths
            )
        self._state_by_path.update(self._compiler_sources.canonical_states(
            self._manager.graph, canonical_names,
        ))
        for touched_path in touched_paths:
            if self._path_has_exported_types(touched_path):
                self._exported_files.add(touched_path)
            else:
                self._exported_files.discard(touched_path)
        self._shared = shared
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(build_seconds=perf_counter() - started)
        )
        return touched_modules

    def _apply_delta(
        self,
        changed: list[tuple[str, str, str]],
        removed: list[tuple[str, str]],
        shared: dict[str, str],
    ) -> bool:
        return self._apply_delta_and_touched(changed, removed, shared) is not None

    def _flush_deferred_split_delta(self) -> bool:
        if not self._deferred_split_delta:
            return True
        pending = self._deferred_split_delta
        self._deferred_split_delta = []
        self._split_touched_modules.clear()
        self._split_typed_coords_by_file.clear()
        return self._apply_delta(pending, [], self._shared)

    def _extract_split_file_answers(
        self,
        touched_modules: set[str],
    ) -> tuple[
        dict[str, dict[ReceiverSpan, InferredReceiverType]],
        dict[str, frozenset[tuple[int, int, int, int]]],
    ]:
        formatted_by_file: dict[str, dict[ReceiverSpan, InferredReceiverType]] = {}
        typed_coords_by_file: dict[str, frozenset[tuple[int, int, int, int]]] = {}
        all_types = self._manager.manager.all_types
        member_expr_cls = self._member_expr_cls
        format_type_bare = self._format_type_bare
        mypy_types = self._mypy_types
        options = self._options
        for path, state in self._compiler_sources.canonical_states(
            self._manager.graph, touched_modules,
        ).items():
            if state.tree is None:
                continue
            exprs = self._subexpressions(state.tree)
            member_receivers = {
                expr.expr for expr in exprs if isinstance(expr, member_expr_cls)
            }
            member_receiver_coords: set[tuple[int, int, int, int]] = set()
            last_by_coords: dict[tuple[int, int, int, int], Type] = {}
            for expression in exprs:
                found = all_types.get(expression)
                if (
                    found is None
                    or expression.end_line is None
                    or expression.end_column is None
                ):
                    continue
                coords = (
                    expression.line,
                    expression.column,
                    expression.end_line,
                    expression.end_column,
                )
                last_by_coords[coords] = found
                if expression in member_receivers:
                    member_receiver_coords.add(coords)
            formatted: dict[ReceiverSpan, InferredReceiverType] = {}
            for coords in member_receiver_coords:
                formatted[ReceiverSpan(path, *coords)] = (
                    ExpressionExtractionScope._inferred_type(
                        last_by_coords[coords],
                        options,
                        format_type_bare,
                        mypy_types,
                    )
                )
            formatted_by_file[path] = formatted
            typed_coords_by_file[path] = frozenset(last_by_coords)
        return formatted_by_file, typed_coords_by_file

    @staticmethod
    def _changed_top_level_symbols(
        old_text: str, new_text: str
    ) -> tuple[frozenset[str], frozenset[str], frozenset[str]]:
        """Return `(changed_declared_symbols, added_referenced_names, added_import_modules)`
        via AST comparison of top-level statements."""
        try:
            old_mod = ast.parse(old_text)
            new_mod = ast.parse(new_text)
        except SyntaxError:
            return frozenset(), frozenset(), frozenset()

        def _stmt_names(stmt: ast.stmt) -> tuple[str, ...]:
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                return (stmt.name,)
            if isinstance(stmt, ast.Assign):
                return tuple(
                    t.id for t in stmt.targets if isinstance(t, ast.Name)
                )
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                return (stmt.target.id,)
            return ()

        old_by_name: dict[str, list[str]] = defaultdict(list)
        old_imports: set[tuple[str | None, tuple[str, ...]]] = set()
        for stmt in old_mod.body:
            if isinstance(stmt, ast.ImportFrom):
                old_imports.add(
                    (stmt.module, tuple(alias.name for alias in stmt.names))
                )
                continue
            if isinstance(stmt, ast.Import):
                old_imports.add((None, tuple(alias.name for alias in stmt.names)))
                continue
            dumped = ast.dump(stmt)
            for name in _stmt_names(stmt):
                old_by_name[name].append(dumped)

        new_by_name: dict[str, list[str]] = defaultdict(list)
        new_nodes_by_name: dict[str, list[ast.stmt]] = defaultdict(list)
        added_refs: set[str] = set()
        added_import_mods: set[str] = set()
        for stmt in new_mod.body:
            if isinstance(stmt, ast.ImportFrom):
                key = (stmt.module, tuple(alias.name for alias in stmt.names))
                if key not in old_imports:
                    if stmt.module:
                        added_import_mods.add(stmt.module)
                    for alias in stmt.names:
                        added_refs.add(alias.name)
                continue
            if isinstance(stmt, ast.Import):
                key = (None, tuple(alias.name for alias in stmt.names))
                if key not in old_imports:
                    for alias in stmt.names:
                        added_import_mods.add(alias.name)
                continue
            dumped = ast.dump(stmt)
            for name in _stmt_names(stmt):
                new_by_name[name].append(dumped)
                new_nodes_by_name[name].append(stmt)

        changed_symbols: set[str] = set()
        for name in set(old_by_name) | set(new_by_name):
            if old_by_name.get(name) != new_by_name.get(name):
                changed_symbols.add(name)
                for stmt in new_nodes_by_name.get(name, ()):
                    for node in ast.walk(stmt):
                        if isinstance(node, ast.Name):
                            added_refs.add(node.id)
                        elif isinstance(node, ast.Attribute):
                            added_refs.add(node.attr)
        # Subtract identifiers already present in the old version of those changed statements.
        old_nodes_by_name: dict[str, list[ast.stmt]] = defaultdict(list)
        for stmt in old_mod.body:
            for name in _stmt_names(stmt):
                if name in changed_symbols:
                    old_nodes_by_name[name].append(stmt)
        old_refs: set[str] = set()
        for stmts in old_nodes_by_name.values():
            for stmt in stmts:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Name):
                        old_refs.add(node.id)
                    elif isinstance(node, ast.Attribute):
                        old_refs.add(node.attr)
        return (
            frozenset(changed_symbols),
            frozenset(added_refs - old_refs),
            frozenset(added_import_mods),
        )

    def _partition_independent_delta(
        self,
        changed: list[tuple[str, str, str]],
    ) -> tuple[
        list[tuple[str, str, str]],
        list[tuple[str, str, str]],
        dict[str, frozenset[str]],
        dict[str, frozenset[str]],
    ] | None:
        """Partition ``changed`` into two balanced groups weighted by fine-grained
        mypy trigger fanout and module size, keeping coupled modules together."""
        if len(changed) < 4:
            return None
        deps_map = self._manager.deps
        graph = self._manager.graph
        changed_by_mod = {mod: (mod, path, text) for mod, path, text in changed}
        changed_names = set(changed_by_mod)
        changed_syms_by_mod: dict[str, frozenset[str]] = {}
        added_refs_by_mod: dict[str, frozenset[str]] = {}
        added_imports_by_mod: dict[str, frozenset[str]] = {}
        fanout_by_mod: dict[str, int] = {}

        parent = {mod: mod for mod in changed_names}

        def find(name: str) -> str:
            while parent[name] != name:
                parent[name] = parent[parent[name]]
                name = parent[name]
            return name

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        mods_by_changed_sym: dict[str, list[str]] = defaultdict(list)
        for mod, _path, new_text in changed:
            old_text = self._text_by_module.get(mod, "")
            changed_syms, added_refs, added_imports = self._changed_top_level_symbols(
                old_text, new_text
            )
            changed_syms_by_mod[mod] = changed_syms
            added_refs_by_mod[mod] = added_refs
            added_imports_by_mod[mod] = added_imports
            for sym in changed_syms:
                mods_by_changed_sym[sym].append(mod)
            hit_modules: set[str] = set()
            target_work = 0
            for sym in changed_syms:
                targets = deps_map.get(f"<{mod}.{sym}>")
                if not targets:
                    continue
                target_work += len(targets)
                for target in targets:
                    target_work += len(deps_map.get(f"<{target}>", ()))
                    prefix = self._module_prefix(graph, target)
                    if prefix is not None:
                        hit_modules.add(prefix)
            # Weight by 1-hop + 2-hop fine-grained mypy target fanout so heavy
            # hubs (e.g. a widely imported wire module) sit in their own bin.
            fanout_by_mod[mod] = max(
                1, target_work * 4 + len(hit_modules) * 8 + len(new_text) // 20000
            )
            for hit in hit_modules:
                if hit in changed_names and hit != mod:
                    union(mod, hit)

        # Union modules that co-edit the same symbol (e.g. class moves/extractions),
        # or add imports/references to another changed module's edited symbols.
        for mods in mods_by_changed_sym.values():
            first = mods[0]
            for other in mods[1:]:
                union(first, other)
        for mod in changed_names:
            for imp_mod in added_imports_by_mod[mod]:
                if imp_mod in changed_names and imp_mod != mod:
                    union(mod, imp_mod)
            refs = added_refs_by_mod[mod]
            if refs:
                for ref in refs:
                    for other in mods_by_changed_sym.get(ref, ()):
                        if other != mod:
                            union(mod, other)

        comps: dict[str, list[tuple[str, str, str]]] = {}
        for mod, item in changed_by_mod.items():
            comps.setdefault(find(mod), []).append(item)
        if len(comps) < 2:
            return None
        weighted_comps = sorted(
            (
                (sum(fanout_by_mod[item[0]] for item in comp), comp)
                for comp in comps.values()
            ),
            key=lambda pair: -pair[0],
        )
        group_a: list[tuple[str, str, str]] = []
        group_b: list[tuple[str, str, str]] = []
        weight_a = 0
        weight_b = 0
        for comp_weight, comp in weighted_comps:
            if weight_a <= weight_b:
                group_a.extend(comp)
                weight_a += comp_weight
            else:
                group_b.extend(comp)
                weight_b += comp_weight
        if not group_a or not group_b:
            return None
        # Keep the larger-module-count group in group_a (the main speculative
        # child where stage-1 follow-ups run) and isolate the compact heavy hub
        # in group_b so follow-ups rarely collide with group_b.
        if len(group_a) < len(group_b):
            group_a, group_b = group_b, group_a
        return group_a, group_b, changed_syms_by_mod, added_refs_by_mod

    def _run_speculative_child_body(
        self,
        changed: list[tuple[str, str, str]],
        shared: dict[str, str],
        req_r: int,
        res_w: int,
    ) -> tuple[bool, object]:
        """Execute stage-0 (optionally 2-way split-parallel when independent)
        and optional stage-1 follow-up inside the speculative child."""
        split = self._partition_independent_delta(changed)
        split_b_result: tuple[
            set[str],
            set[str],
            frozenset[str],
            dict[str, dict[ReceiverSpan, InferredReceiverType]],
            dict[str, frozenset[tuple[int, int, int, int]]],
        ] | None = None
        group_b: list[tuple[str, str, str]] = []
        changed_syms_by_mod: dict[str, frozenset[str]] = {}
        added_refs_by_mod: dict[str, frozenset[str]] = {}
        pre_deps_by_mod: dict[str, frozenset[str]] = {}

        if split is not None:
            group_a, group_b, changed_syms_by_mod, added_refs_by_mod = split
            for mod, _p, _t in changed:
                st = self._manager.graph.get(mod)
                pre_deps_by_mod[mod] = (
                    frozenset(st.dependencies) if st is not None else frozenset()
                )
            sub_r, sub_w = os.pipe()
            try:
                fcntl.fcntl(sub_w, 1031, 1 << 20)  # F_SETPIPE_SZ
            except OSError:
                pass
            sub_pid = os.fork()
            if sub_pid == 0:
                os.close(sub_r)
                os.close(req_r)
                os.close(res_w)
                gc.disable()
                try:
                    try:
                        touched_b = self._apply_delta_and_touched(group_b, [], shared)
                        if touched_b is None:
                            sub_payload = pickle.dumps((False, traceback.format_exc()))
                        else:
                            new_deps_b: set[str] = set()
                            for mod, _p, _t in group_b:
                                st = self._manager.graph.get(mod)
                                if st is not None:
                                    new_deps_b.update(
                                        set(st.dependencies) - pre_deps_by_mod[mod]
                                    )
                            fmt_b, coords_b = self._extract_split_file_answers(
                                touched_b
                            )
                            sub_payload = pickle.dumps(
                                (True, (touched_b, new_deps_b, fmt_b, coords_b))
                            )
                    except BaseException:  # noqa: BLE001
                        sub_payload = pickle.dumps((False, None))
                    with os.fdopen(sub_w, "wb") as out:
                        out.write(sub_payload)
                finally:
                    os._exit(0)
            os.close(sub_w)
            touched_a = self._apply_delta_and_touched(group_a, [], shared)
            sub_chunks: list[bytes] = []
            while chunk := os.read(sub_r, 1 << 20):
                sub_chunks.append(chunk)
            os.close(sub_r)
            os.waitpid(sub_pid, 0)
            sub_raw = b"".join(sub_chunks)
            if sub_raw and touched_a is not None:
                sub_ok, sub_val = pickle.loads(sub_raw)
                if sub_ok and sub_val is not None:
                    touched_b, new_deps_b, fmt_b, coords_b = sub_val
                    new_deps_a: set[str] = set()
                    for mod, _p, _t in group_a:
                        st = self._manager.graph.get(mod)
                        if st is not None:
                            new_deps_a.update(
                                set(st.dependencies) - pre_deps_by_mod[mod]
                            )
                    all_b_syms = frozenset().union(
                        *(changed_syms_by_mod[mod] for mod, _p, _t in group_b)
                    )
                    all_a_syms = frozenset().union(
                        *(changed_syms_by_mod[mod] for mod, _p, _t in group_a)
                    )

                    def _edits_cross_reference(
                        edited_group: list[tuple[str, str, str]],
                        other_touched: set[str],
                        other_syms: frozenset[str],
                    ) -> bool:
                        if not other_syms:
                            return False
                        for mod, _p, _t in edited_group:
                            added = added_refs_by_mod.get(mod, frozenset())
                            if not added or added.isdisjoint(other_syms):
                                continue
                            if not pre_deps_by_mod.get(mod, frozenset()).isdisjoint(
                                other_touched
                            ):
                                return True
                        return False

                    if (
                        touched_a.isdisjoint(touched_b)
                        and new_deps_a.isdisjoint(touched_b)
                        and new_deps_b.isdisjoint(touched_a)
                        and not _edits_cross_reference(group_a, touched_b, all_b_syms)
                        and not _edits_cross_reference(group_b, touched_a, all_a_syms)
                    ):
                        stage0_touched: set[str] | None = touched_a
                        split_b_result = (
                            touched_b,
                            new_deps_b,
                            all_b_syms,
                            fmt_b,
                            coords_b,
                        )
                    else:
                        # Sound fallback: apply group_b sequentially on top of group_a.
                        more = self._apply_delta_and_touched(group_b, [], shared)
                        stage0_touched = (
                            None if more is None else (touched_a | more)
                        )
                else:
                    more = self._apply_delta_and_touched(group_b, [], shared)
                    stage0_touched = None if more is None else (touched_a | more)
            else:
                stage0_touched = None
        else:
            stage0_touched = self._apply_delta_and_touched(changed, [], shared)

        hdr = bytearray()
        while len(hdr) < 4:
            chunk = os.read(req_r, 4 - len(hdr))
            if not chunk:
                break
            hdr += chunk
        if len(hdr) < 4:
            os.close(req_r)
            return (False, None)
        (req_len,) = struct.unpack("!I", hdr)
        req_buf = bytearray()
        while len(req_buf) < req_len:
            chunk = os.read(req_r, min(1 << 20, req_len - len(req_buf)))
            if not chunk:
                break
            req_buf += chunk
        os.close(req_r)
        if len(req_buf) < req_len:
            return (False, None)
        followup_changed, followup_removed = pickle.loads(bytes(req_buf))
        if stage0_touched is None:
            return (False, None)

        if split_b_result is not None:
            touched_b, new_deps_b, all_b_syms, fmt_b, coords_b = split_b_result
            if not followup_changed and not followup_removed:
                fmt_a, coords_a = self._extract_split_file_answers(stage0_touched)
                return (
                    True,
                    (
                        stage0_touched | touched_b,
                        {**fmt_b, **fmt_a},
                        {**coords_b, **coords_a},
                    ),
                )
            if (
                not followup_removed
                and {m for m, _p, _t in followup_changed}.isdisjoint(touched_b)
            ):
                followup_pre_deps = {
                    mod: (
                        frozenset(st.dependencies)
                        if (st := self._manager.graph.get(mod)) is not None
                        else frozenset()
                    )
                    for mod, _p, _t in followup_changed
                }
                followup_added = {
                    mod: self._changed_top_level_symbols(
                        self._text_by_module.get(mod, ""), new_text
                    )[1]
                    for mod, _p, new_text in followup_changed
                }
                followup_shared = dict(shared)
                for _mod, ch_path, ch_text in followup_changed:
                    followup_shared[ch_path] = ch_text
                stage1_touched = self._apply_delta_and_touched(
                    followup_changed, [], followup_shared
                )
                if stage1_touched is not None:
                    followup_new_deps: set[str] = set()
                    followup_cross = False
                    for mod, _p, _t in followup_changed:
                        st = self._manager.graph.get(mod)
                        pre = followup_pre_deps[mod]
                        if st is not None:
                            followup_new_deps.update(set(st.dependencies) - pre)
                        added = followup_added[mod]
                        if (
                            added
                            and not added.isdisjoint(all_b_syms)
                            and not pre.isdisjoint(touched_b)
                        ):
                            followup_cross = True
                    if (
                        stage1_touched.isdisjoint(touched_b)
                        and followup_new_deps.isdisjoint(touched_b)
                        and new_deps_b.isdisjoint(stage1_touched)
                        and not followup_cross
                    ):
                        all_a = stage0_touched | stage1_touched
                        fmt_a, coords_a = self._extract_split_file_answers(all_a)
                        return (
                            True,
                            (
                                all_a | touched_b,
                                {**fmt_b, **fmt_a},
                                {**coords_b, **coords_a},
                            ),
                        )
            # Follow-up interacted with group_b: finish sequentially from group_a + group_b + followup.
            followup_shared = dict(shared)
            for _mod, rem_path in followup_removed:
                followup_shared.pop(rem_path, None)
            for _mod, ch_path, ch_text in followup_changed:
                followup_shared[ch_path] = ch_text
            merged_by_mod = {mod: (mod, path, text) for mod, path, text in group_b}
            for mod, ch_path, ch_text in followup_changed:
                merged_by_mod[mod] = (mod, ch_path, ch_text)
            for mod, _rem_path in followup_removed:
                merged_by_mod.pop(mod, None)
            stage1_touched = self._apply_delta_and_touched(
                list(merged_by_mod.values()), followup_removed, followup_shared
            )
            if stage1_touched is None:
                return (False, None)
            all_touched = stage0_touched | stage1_touched
            formatted_by_file, typed_coords_by_file = (
                self._extract_split_file_answers(all_touched)
            )
            return (True, (all_touched, formatted_by_file, typed_coords_by_file))

        if followup_changed or followup_removed:
            followup_shared = dict(shared)
            for _mod, rem_path in followup_removed:
                followup_shared.pop(rem_path, None)
            for _mod, ch_path, ch_text in followup_changed:
                followup_shared[ch_path] = ch_text
            stage1_touched = self._apply_delta_and_touched(
                followup_changed, followup_removed, followup_shared
            )
        else:
            stage1_touched = set()
        if stage1_touched is None:
            return (False, None)
        all_touched = stage0_touched | stage1_touched
        formatted_by_file, typed_coords_by_file = self._extract_split_file_answers(
            all_touched
        )
        return (True, (all_touched, formatted_by_file, typed_coords_by_file))

    def _speculative_sync_pays(
        self,
        changed: list[tuple[str, str, str]],
        removed: list[tuple[str, str]],
    ) -> bool:
        """A background child pays for an edit-only delta of three or more modules
        that is still one fine-grained update."""

        return (
            not removed
            and len(changed) >= 3
            and all(
                self._path_by_module.get(name) == path
                for name, path, _text in changed
            )
            and _fine_grained_update_fits(len(changed), self._path_by_module)
        )

    def start_speculative_sync(self, sources: SourceTexts) -> None:
        """Fork one child to typecheck ``sources`` delta against this live engine
        in the background and wait for any follow-up delta on a second pipe, so
        subsequent ``sync_corpus`` transitions ``stage0 -> final`` sequentially
        inside the already-warm child."""

        if (
            not sys.platform.startswith("linux")
            or self._deferred_split_delta
            or self._pending_presync is not None
        ):
            return
        unique, shared = TypeCheckerSession.unique_sources(sources, self._options)
        next_by_module = {
            source.module: (path, source.text or "") for path, source in unique
        }
        changed = [
            (module_name, path, text)
            for module_name, (path, text) in next_by_module.items()
            if self._path_by_module.get(module_name) != path
            or self._text_by_module.get(module_name) != text
        ]
        removed = [
            (module_name, path)
            for module_name, path in self._path_by_module.items()
            if module_name not in next_by_module
        ]
        if not self._speculative_sync_pays(changed, removed):
            return
        gc_was_enabled = gc.isenabled()
        if gc_was_enabled:
            gc.disable()
        req_r, req_w = os.pipe()
        res_r, res_w = os.pipe()
        for pipe_fd in (req_w, res_w):
            try:
                fcntl.fcntl(pipe_fd, 1031, 1 << 20)  # F_SETPIPE_SZ
            except OSError:
                pass
        sys.stdout.flush()
        sys.stderr.flush()
        pid = os.fork()
        if pid == 0:
            os.close(req_w)
            os.close(res_r)
            gc.disable()
            try:
                os.setpgrp()
            except OSError:
                pass
            try:
                try:
                    ok_val = self._run_speculative_child_body(
                        changed, shared, req_r, res_w
                    )
                    payload = pickle.dumps(ok_val)
                except BaseException:  # noqa: BLE001
                    payload = pickle.dumps((False, traceback.format_exc()))
                with os.fdopen(res_w, "wb") as out:
                    out.write(payload)
                sys.stdout.flush()
                sys.stderr.flush()
            finally:
                os._exit(0)
        os.close(req_r)
        os.close(res_w)
        if gc_was_enabled:
            gc.enable()
        self._pending_presync = (
            os.getpid(),
            req_w,
            res_r,
            pid,
            next_by_module,
            None,
        )

    def send_speculative_followup(self, sources: SourceTexts) -> None:
        pending = self._pending_presync
        if pending is None:
            return
        owner_pid, req_w, res_r, pid, stage0_by_mod, sent_final_by_mod = pending
        if owner_pid != os.getpid():
            return
        # The child's request pipe is closed, or it was sent its final delta already.
        if req_w is None or sent_final_by_mod is not None:
            return
        unique, shared = TypeCheckerSession.unique_sources(sources, self._options)
        final_by_mod = {
            source.module: (path, source.text or "") for path, source in unique
        }
        followup_changed = [
            (module_name, path, text)
            for module_name, (path, text) in final_by_mod.items()
            if stage0_by_mod.get(module_name) != (path, text)
        ]
        followup_removed = [
            (module_name, path)
            for module_name, (path, _text) in stage0_by_mod.items()
            if module_name not in final_by_mod
        ]
        if followup_removed:
            return
        req_payload = pickle.dumps((followup_changed, followup_removed))
        framed = struct.pack("!I", len(req_payload)) + req_payload
        if len(framed) > (1 << 19):
            return
        try:
            with os.fdopen(req_w, "wb") as out:
                out.write(framed)
        except OSError:
            self.cancel_speculative_sync()
            return
        self._pending_presync = (
            owner_pid,
            None,
            res_r,
            pid,
            stage0_by_mod,
            final_by_mod,
        )

    @staticmethod
    def _terminate_presync_pid(pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        except PermissionError:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass

    def cancel_speculative_sync(self) -> None:
        pending = self._pending_presync
        if pending is None:
            return
        self._pending_presync = None
        owner_pid, req_w, res_r, pid, _stage0_by_mod, _sent_final = pending
        if owner_pid != os.getpid():
            return
        for fd in (req_w, res_r):
            if fd is None:
                continue
            try:
                os.close(fd)
            except OSError:
                pass
        self._terminate_presync_pid(pid)

    def _try_consume_speculative_sync(
        self,
        changed: list[tuple[str, str, str]],
        removed: list[tuple[str, str]],
        next_by_module: dict[str, tuple[str, str]],
        shared: dict[str, str],
    ) -> TypeCheckerSession | None:
        pending = self._pending_presync
        if pending is None:
            return None
        self._pending_presync = None
        owner_pid, req_w, res_r, pid, stage0_by_mod, sent_final_by_mod = pending
        if owner_pid != os.getpid():
            return None
        if removed or (
            sent_final_by_mod is not None and sent_final_by_mod != next_by_module
        ):
            for fd in (req_w, res_r):
                if fd is None:
                    continue
                try:
                    os.close(fd)
                except OSError:
                    pass
            self._terminate_presync_pid(pid)
            return None
        try:
            if sent_final_by_mod is None:
                assert req_w is not None
                followup_changed = [
                    (module_name, path, text)
                    for module_name, (path, text) in next_by_module.items()
                    if stage0_by_mod.get(module_name) != (path, text)
                ]
                followup_removed = [
                    (module_name, path)
                    for module_name, (path, _text) in stage0_by_mod.items()
                    if module_name not in next_by_module
                ]
                req_payload = pickle.dumps((followup_changed, followup_removed))
                framed = struct.pack("!I", len(req_payload)) + req_payload
                with os.fdopen(req_w, "wb") as out:
                    out.write(framed)
            chunks: list[bytes] = []
            while chunk := os.read(res_r, 1 << 20):
                chunks.append(chunk)
        except BaseException:
            try:
                os.close(res_r)
            except OSError:
                pass
            self._terminate_presync_pid(pid)
            raise
        os.close(res_r)
        ScanCache.defer_child_reap(pid)
        raw = b"".join(chunks)
        if raw:
            ok, value = pickle.loads(raw)
            if ok and value is not None:
                all_touched, child_formatted, child_typed_coords = value
                for path, formatted_map in child_formatted.items():
                    self._formatted_by_file[path] = formatted_map
                    self._raw_by_file.pop(path, None)
                    self._file_versions[path] = (
                        self._file_versions.get(path, 0) + 1
                    )
                for path, coords in child_typed_coords.items():
                    self._split_typed_coords_by_file[path] = coords
                for module_name, path, text in changed:
                    self._text_by_module[module_name] = text
                    self._path_by_module[module_name] = path
                self._deferred_split_delta = list(changed)
                self._split_touched_modules = set(all_touched)
                self._shared = shared
                return self
        return None

    def _lone_edit_beside_split(
        self,
        changed: list[tuple[str, str, str]],
        removed: list[tuple[str, str]],
    ) -> bool:
        """One edited module the deferred split delta did not touch: it can be
        applied on top of the split without flushing it first."""

        return (
            not removed
            and len(changed) == 1
            and changed[0][0] not in self._split_touched_modules
        )

    def sync_corpus(self, sources: SourceTexts) -> TypeCheckerSession | None:
        """Update this live engine to match a full corpus ``sources``.

        Returns ``None`` if too many modules changed (different corpus) or mypy
        encountered a blocking error so the caller falls back to a fresh build.
        """

        unique, shared = TypeCheckerSession.unique_sources(sources, self._options)
        next_by_module = {
            source.module: (path, source.text or "") for path, source in unique
        }
        changed = [
            (module_name, path, text)
            for module_name, (path, text) in next_by_module.items()
            if self._path_by_module.get(module_name) != path
            or self._text_by_module.get(module_name) != text
        ]
        removed = [
            (module_name, path)
            for module_name, path in self._path_by_module.items()
            if module_name not in next_by_module
        ]
        if not changed and not removed:
            self._shared = shared
            return self
        if self._pending_presync is not None and not self._deferred_split_delta:
            consumed = self._try_consume_speculative_sync(
                changed, removed, next_by_module, shared
            )
            if consumed is not None:
                return consumed
        if self._deferred_split_delta:
            if self._lone_edit_beside_split(changed, removed):
                touched = self._apply_delta_and_touched(changed, [], shared)
                if touched is None:
                    return None
                if touched.isdisjoint(self._split_touched_modules):
                    return self
                if not self._flush_deferred_split_delta():
                    return None
                if not self._apply_delta(changed, [], shared):
                    return None
                return self
            if not self._flush_deferred_split_delta():
                return None
        if not _fine_grained_update_fits(len(changed) + len(removed), self._path_by_module):
            return None
        if not self._apply_delta(changed, removed, shared):
            return None
        return self

    def sync_overlay(self, sources: SourceTexts) -> TypeCheckerSession | None:
        """Update only files present in a subset ``sources`` without removing
        untouched modules from the live corpus."""

        unique, shared = TypeCheckerSession.unique_sources(sources, self._options)
        changed: list[tuple[str, str, str]] = []
        for path, source in unique:
            if path in self._shared:
                continue
            text = source.text or ""
            if (
                self._path_by_module.get(source.module) != path
                or self._text_by_module.get(source.module) != text
            ):
                changed.append((source.module, path, text))
        merged_shared = {**self._shared, **shared} if shared else self._shared
        if not changed:
            self._shared = merged_shared
            return self
        if self._deferred_split_delta and not self._flush_deferred_split_delta():
            return None
        if not self._apply_delta(changed, [], merged_shared):
            return None
        return self

    def _file_raw_types(self, file_path: str) -> dict[ExpressionCoords, Type]:
        cached = self._raw_by_file.get(file_path)
        if cached is not None:
            return cached
        state = self._state_by_path.get(file_path)
        if state is None or state.tree is None:
            empty: dict[ExpressionCoords, Type] = {}
            self._raw_by_file[file_path] = empty
            return empty
        all_types = self._manager.manager.all_types
        raw = {
            _expression_coords(expression): all_types[expression]
            for expression in self._subexpressions(state.tree)
            if expression in all_types
        }
        self._raw_by_file[file_path] = raw
        return raw

    def _ensure_exported_files(self, paths: Iterable[str]) -> None:
        """Populate expression types and ASTs on demand for cached files."""
        if self._failed:
            return
        to_export: list[tuple[str, str]] = []
        export_paths: list[str] = []
        seen_paths: set[str] = set()
        for path in paths:
            if path in seen_paths or path in self._exported_files:
                continue
            seen_paths.add(path)
            state = self._state_by_path.get(path)
            if state is None:
                continue
            views = self._compiler_sources.paths.by_original.get(path, ())
            canonical_view = next(
                (
                    view
                    for view in views
                    if view.module in self._compiler_sources.paths.canonical_paths
                ),
                None,
            )
            if canonical_view is None:
                continue
            to_export.append((canonical_view.module, canonical_view.address))
            export_paths.append(path)
        if not to_export:
            return
        if self._exported_types_cache is not None and not self._has_applied_delta:
            cached_hits = self._exported_types_cache.load_many(export_paths)
            if cached_hits:
                remaining_export: list[tuple[str, str]] = []
                remaining_paths: list[str] = []
                for mod_pair, path in zip(to_export, export_paths, strict=True):
                    hit = cached_hits.get(path)
                    if hit is not None:
                        self._cached_inferred_by_file[path] = hit
                        self._formatted_by_file.pop(path, None)
                        self._exported_files.add(path)
                    else:
                        remaining_export.append(mod_pair)
                        remaining_paths.append(path)
                to_export = remaining_export
                export_paths = remaining_paths
                if not to_export:
                    return
        started = perf_counter()
        manager_options = self._manager.manager.options
        self._options.export_types = True
        self._options.preserve_asts = True
        manager_options.export_types = True
        manager_options.preserve_asts = True
        previous_fine_grained = manager_options.fine_grained_incremental
        previous_cache_fine_grained = manager_options.cache_fine_grained
        # Re-exporting unchanged cached modules only needs ASTs and manager.all_types;
        # recomputing fine-grained deps here is redundant and triggers mypy's
        # deps.py PartialType assertion on modules with unresolved partial types.
        manager_options.fine_grained_incremental = False
        manager_options.cache_fine_grained = False
        update_mod = importlib.import_module("mypy.server.update")
        exported_modules: set[str] = set()
        exported_paths: list[str] = []
        try:
            with _quiet_mypy():
                for (mod_name, mod_addr), path in zip(to_export, export_paths, strict=True):
                    try:
                        update_mod.update_module_isolated(
                            mod_name,
                            mod_addr,
                            self._manager.manager,
                            self._manager.previous_modules,
                            self._manager.graph,
                            False,
                            False,
                        )
                    except _MYPY_INCREMENTAL_ICE_ERRORS as exc:
                        _MYPY_INCREMENTAL_ICE_LOGGER.debug(
                            "mypy isolated export ICE on %s: %s", mod_name, exc
                        )
                        continue
                    exported_modules.add(mod_name)
                    exported_paths.append(path)
        finally:
            manager_options.fine_grained_incremental = previous_fine_grained
            manager_options.cache_fine_grained = previous_cache_fine_grained
        self._state_by_path.update(
            self._compiler_sources.canonical_states(self._manager.graph, exported_modules)
        )
        for path in export_paths:
            self._raw_by_file.pop(path, None)
            self._formatted_by_file.pop(path, None)
            self._exported_files.add(path)
        if exported_paths and self._exported_types_cache is not None:
            if not self._has_applied_delta:
                to_store: dict[str, dict[ExpressionCoords, InferredReceiverType]] = {}
                for path in exported_paths:
                    raw_types = self._file_raw_types(path)
                    inferred_map = {
                        coords: ExpressionExtractionScope._inferred_type(
                            found,
                            self._options,
                            self._format_type_bare,
                            self._mypy_types,
                        )
                        for coords, found in raw_types.items()
                    }
                    self._cached_inferred_by_file[path] = inferred_map
                    to_store[path] = inferred_map
                self._exported_types_cache.store_many(to_store)
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(build_seconds=perf_counter() - started)
        )

    def prewarm_files(self, paths: Iterable[str]) -> None:
        asked = tuple(paths)
        self._build_asked(asked)
        self._ensure_exported_files(asked)

    def answer(self, span: ReceiverSpan) -> ReceiverType:
        if span.file_path not in self._exported_files and span.file_path in self._state_by_path:
            self._ensure_exported_files((span.file_path,))
        formatted = self._formatted_by_file.get(span.file_path)
        if formatted is not None:
            hit = formatted.get(span)
            if hit is not None:
                return hit
        split_coords = self._split_typed_coords_by_file.get(span.file_path)
        if split_coords is not None:
            coords = (span.line, span.column, span.end_line, span.end_column)
            if coords not in split_coords:
                if span.file_path in self._shared:
                    return FailedReceiverType(self._shared[span.file_path])
                return FailedReceiverType(
                    f"the build exported no type at {span.location}"
                )
            self._flush_deferred_split_delta()
        coords = (span.line, span.column, span.end_line, span.end_column)
        cached_inferred = self._cached_inferred_by_file.get(span.file_path)
        if cached_inferred is not None:
            inferred = cached_inferred.get(coords)
            if inferred is not None:
                if is_unresolved_any_type(inferred):
                    refined = self._ast_fallback.resolve_span(span)
                    if refined is not None:
                        inferred = refined
                self._formatted_by_file.setdefault(span.file_path, {})[span] = inferred
                return inferred
        else:
            raw = self._file_raw_types(span.file_path)
            found = raw.get(coords)
            if found is not None:
                inferred = ExpressionExtractionScope._inferred_type(
                    found,
                    self._options,
                    self._format_type_bare,
                    self._mypy_types,
                )
                if is_unresolved_any_type(inferred):
                    refined = self._ast_fallback.resolve_span(span)
                    if refined is not None:
                        inferred = refined
                self._formatted_by_file.setdefault(span.file_path, {})[span] = inferred
                return inferred
        if span.file_path in self._shared:
            return FailedReceiverType(self._shared[span.file_path])
        refined = self._ast_fallback.resolve_span(span)
        if refined is not None:
            self._formatted_by_file.setdefault(span.file_path, {})[span] = refined
            return refined
        return FailedReceiverType(f"the build exported no type at {span.location}")

    def _build_asked(self, paths: Iterable[str]) -> None:
        """Grow a closure build by the import closure of each scanned file asked about."""

        if self._failed:
            return
        unbuilt = set(paths).difference(self._state_by_path)
        if not unbuilt:
            return
        module_by_path = {path: module for module, path in self._path_by_module.items()}
        asked = self._build_scope.unbuilt(
            module_by_path[path] for path in unbuilt if path in module_by_path
        )
        if not asked:
            return
        if self._deferred_split_delta and not self._flush_deferred_split_delta():
            return
        CodemodProgress.phase(
            f"typing receivers: expanding mypy over +{len(asked)} module(s) "
            f"({len(self._state_by_path)} built)"
        )
        self._apply_delta_and_touched([], [], self._shared, asked)

    def receiver_types(
        self, spans: Iterable[ReceiverSpan]
    ) -> Mapping[ReceiverSpan, ReceiverType]:
        spans = tuple(spans)
        self._build_asked(span.file_path for span in spans)
        self._ensure_exported_files(span.file_path for span in spans)
        started = perf_counter()
        answers = {span: self.answer(span) for span in spans}
        TypeCheckerTimingLedger.active().record(
            TypeCheckerTiming(lookup_seconds=perf_counter() - started, lookups=len(answers))
        )
        return answers

    def stop(self) -> None:
        """Keep a ScanCache-owned engine alive; release standalone tempdirs and mypy globals."""
        if ScanCache.active() is not None and _incremental_type_checker_slot()[0] is self:
            return
        if self._cache_tempdir is not None:
            _cleanup_owned_tempdir(self._cache_tempdir, os.getpid())
            self._cache_tempdir = None
        super().stop()

    @property
    def status(self) -> str:
        return (
            f"mypy fine-grained ({self._build_scope.describe(len(self._path_by_module))}; "
            f"{len(self._shared)} file(s) left out for a module name another file shares)"
        )

    def fine_grained_or_none(self):
        return self


__all__ = (
    "BuiltTypeChecker",
    "FineGrainedTypeChecker",
    "SourceFiles",
    "SourceTexts",
    "TypeCheckerSession",
    "TypeCheckerSources",
    "TypeCheckerTiming",
    "TypeCheckerTimingLedger",
    "UnavailableTypeChecker",
)


@ScanCache.cached
def _type_errors_by_state() -> dict[tuple[tuple[str, str, str], ...], TypeErrors]:
    """The scan's whole-tree type errors, by the source state they were built from."""

    return {}


_LINE_IN_MESSAGE = re.compile(r"\bline \d+")


@dataclass
class _DeserializedBuiltinsRepair:
    """Restore `__builtins__` on deserialized stdlib function types.

    Upstream mypy's `SymbolTable.write()`/`serialize()` skips every entry named
    `__builtins__` (assuming module-level builtins), which silently drops the
    `__builtins__` property from deserialized `types.FunctionType` and
    `builtins.function` stubs. Copying its return type from `__globals__` keeps
    incremental diagnostics byte-for-byte identical to cold builds.
    """

    _TARGETS: ClassVar[tuple[tuple[str, str], ...]] = (
        ("types", "FunctionType"),
        ("builtins", "function"),
    )

    modules: dict[str, MypyFile] | None = None
    repaired: set[tuple[str, str]] = field(default_factory=set)
    done: bool = False

    def repair(self) -> None:
        if self.done or self.modules is None:
            return
        nodes_mod = importlib.import_module("mypy.nodes")
        types_mod = importlib.import_module("mypy.types")
        for target in self._TARGETS:
            if target in self.repaired:
                continue
            mod_name, cls_name = target
            mod = self.modules.get(mod_name)
            if mod is None:
                continue
            sym = mod.names.get(cls_name)
            if sym is None or not isinstance(sym.node, nodes_mod.TypeInfo):
                continue
            info = sym.node
            self.repaired.add(target)
            if "__builtins__" in info.names:
                continue
            globs = info.names.get("__globals__")
            if globs is None:
                continue
            gvar = (
                globs.node.var
                if isinstance(globs.node, nodes_mod.Decorator)
                else globs.node
            )
            if not isinstance(gvar, nodes_mod.Var):
                continue
            prop_type = (
                gvar.type.ret_type
                if isinstance(gvar.type, types_mod.CallableType)
                else gvar.type
            )
            var = nodes_mod.Var("__builtins__", prop_type)
            var.info = info
            var._fullname = f"{info.fullname}.__builtins__"
            var.is_property = True
            var.is_initialized_in_class = True
            info.names["__builtins__"] = nodes_mod.SymbolTableNode(globs.kind, var)
        if len(self.repaired) == len(self._TARGETS):
            self.done = True


def _deserialized_builtins_plugins(options: Options) -> list[Plugin]:
    """Build one mypy `Plugin` instance per build without a top-level `mypy` import."""
    plugin_base: type[Plugin] = importlib.import_module("mypy.plugin").Plugin
    repair = _DeserializedBuiltinsRepair()

    def set_modules(self: Plugin, modules: dict[str, MypyFile]) -> None:
        plugin_base.set_modules(self, modules)
        repair.modules = modules

    def repair_hook(self: Plugin, fullname: str) -> None:
        del self, fullname
        if not repair.done:
            repair.repair()
        return None

    plugin_cls = type(
        "_DeserializedBuiltinsPropertyPlugin",
        (plugin_base,),
        {
            "set_modules": set_modules,
            "get_type_analyze_hook": repair_hook,
            "get_attribute_hook": repair_hook,
        },
    )
    return [plugin_cls(options)]


def _finalize_deserialized_builtins_repair(manager: BuildManager) -> None:
    """Run the builtins repair once after `build.build` and detach the temporary
    Python hook plugin so subsequent isolated type exports stay in compiled mypyc."""
    _DeserializedBuiltinsRepair(modules=manager.modules).repair()
    plugins = cast("ChainedPlugin", manager.plugin)._plugins
    plugins[:] = [
        entry
        for entry in plugins
        if type(entry).__name__ != "_DeserializedBuiltinsPropertyPlugin"
    ]


def _mypy_cache_db_relative_path(options: Options) -> Path:
    major, minor = options.python_version
    return Path(f"{major}.{minor}") / "cache.db"


def _checkpoint_sqlite_cache(db_path: Path) -> None:
    """Fold WAL frames into a single self-contained immutable SQLite cache file."""
    connection = sqlite3.connect(str(db_path))
    try:
        connection.execute("PRAGMA journal_mode=DELETE")
    finally:
        connection.close()


def child_type_errors(
    states: tuple[tuple[tuple[str, str, str], ...], ...], inputs: PythonModuleInputs,
) -> tuple[dict[str, tuple[str, ...]], ...]:
    """Build each state in one scan under its caller's retained input authority."""

    with inputs.activated(), ScanCache.isolated_scope():
        return tuple(dict(TypeErrors.of(TextState(texts)).by_file) for texts in states)


def child_type_errors_incremental(
    head_state: tuple[tuple[str, str, str], ...],
    base_state: tuple[tuple[str, str, str], ...],
    baseline_db: str,
    namespace_scope: str,
    base_errors_by_file: dict[str, tuple[str, ...]] | None,
    inputs: PythonModuleInputs,
) -> dict[str, tuple[str, ...]]:
    """Build `head_state` incrementally from an immutable baseline SQLite cache."""

    with inputs.activated(), ScanCache.isolated_scope():
        errors = TypeErrors.incremental_from_baseline(
            TextState(head_state),
            TextState(base_state),
            Path(baseline_db),
            namespace_scope=namespace_scope,
            base_errors=(
                None if base_errors_by_file is None else TypeErrors(base_errors_by_file)
            ),
        )
        return dict(errors.by_file)


def _content_mtime(text: str) -> int:
    """Deterministic positive virtual mtime >= 2 derived from file content.

    Keeps `default_mtime = 1` reserved for untouched silently-followed disk modules
    while letting seeded baseline builds and head builds share identical mtimes for
    every unchanged explicit module across commits.
    """
    value = (
        int.from_bytes(hashlib.blake2s(text.encode("utf-8"), digest_size=4).digest(), "big")
        & 0x7FFFFFFF
    )
    return value if value >= 2 else 2


def _head_mtimes(head: SourceState, base_by_path: Mapping[str, str]) -> dict[str, int]:
    mtimes: dict[str, int] = {}
    for path, _module, text in head.state:
        mt = _content_mtime(text)
        base_text = base_by_path.get(path)
        if base_text is not None and text != base_text and mt == _content_mtime(base_text):
            mt = 2 if mt != 2 else 3
        mtimes[path] = mt
    return mtimes


def _content_hash_hex(text: str) -> str:
    return hashlib.blake2s(text.encode("utf-8"), digest_size=16).hexdigest()


def _repo_relative_path(path: str, repo_root: Path) -> str:
    try:
        return Path(path).resolve().relative_to(repo_root).as_posix()
    except ValueError:
        return path


@dataclass(frozen=True)
class AnchorBaselineMeta:
    """Worktree-invariant content manifest for one immutable fine-grained anchor SQLite DB.

    Allows advancing `origin/main` by up to N files (or comparing a `head` branch across
    any worktree of the same repo) via zero-copy `FineGrainedBuildManager` in ~0.9s
    instead of rebuilding a 25-120s coarse baseline SQLite DB on every merge.
    """

    db_path: str
    namespace_scope: str
    module_fingerprints: dict[str, tuple[str, str, int]]
    errors_by_rel_path: dict[str, tuple[str, ...]]

    @classmethod
    def from_build(
        cls,
        *,
        db_path: Path,
        namespace_scope: str,
        repo_root: Path,
        base: SourceState,
        errors: TypeErrors,
    ) -> AnchorBaselineMeta:
        resolved_root = repo_root.resolve()
        fingerprints: dict[str, tuple[str, str, int]] = {}
        for path, module_name, text in base.state:
            rel = _repo_relative_path(path, resolved_root)
            fingerprints[rel] = (module_name, _content_hash_hex(text), _content_mtime(text))
        rel_errors: dict[str, tuple[str, ...]] = {}
        for path, messages in errors.by_file.items():
            rel_errors[_repo_relative_path(path, resolved_root)] = tuple(messages)
        return cls(
            db_path=str(db_path),
            namespace_scope=namespace_scope,
            module_fingerprints=fingerprints,
            errors_by_rel_path=rel_errors,
        )

    def has_existing_db(self) -> bool:
        return Path(self.db_path).is_file()

    @classmethod
    def load_for_scope(cls, path: Path, *, expected_scope: str) -> AnchorBaselineMeta | None:
        if not path.is_file():
            return None
        try:
            loaded: AnchorBaselineMeta = pickle.loads(path.read_bytes())
        except (OSError, EOFError, ValueError, AttributeError, pickle.UnpicklingError):
            path.unlink(missing_ok=True)
            return None
        if loaded.namespace_scope != expected_scope:
            return None
        if not loaded.has_existing_db():
            return None
        return loaded

    def remap_errors_by_file(
        self,
        repo_root: Path,
        target_paths_by_rel: Mapping[str, str],
    ) -> dict[str, tuple[str, ...]]:
        """Project worktree-relative anchor errors onto `repo_root`'s exact file paths."""
        resolved_root = repo_root.resolve()
        by_file: dict[str, tuple[str, ...]] = {}
        for rel, messages in self.errors_by_rel_path.items():
            mapped = target_paths_by_rel.get(rel)
            if mapped is None:
                mapped = rel if os.path.isabs(rel) else str(resolved_root / rel)
            by_file[mapped] = messages
        return by_file

    def diff_target(
        self,
        repo_root: Path,
        target: SourceState,
    ) -> tuple[list[str], list[tuple[str, str]], dict[str, int], dict[str, str]]:
        """Compare `target` against the anchor fingerprints in O(|target|).

        Returns `(changed_paths, removed_mod_and_path, mtimes, target_paths_by_rel)`.
        """
        resolved_root = repo_root.resolve()
        changed_paths: list[str] = []
        mtimes: dict[str, int] = {}
        target_paths_by_rel: dict[str, str] = {}
        seen_rels: set[str] = set()
        for path, _module_name, text in target.state:
            rel = _repo_relative_path(path, resolved_root)
            seen_rels.add(rel)
            target_paths_by_rel[rel] = path
            mt = _content_mtime(text)
            prev = self.module_fingerprints.get(rel)
            if prev is None:
                changed_paths.append(path)
                mtimes[path] = mt
            else:
                _prev_mod, prev_hash, prev_mtime = prev
                if _content_hash_hex(text) != prev_hash:
                    changed_paths.append(path)
                    if mt == prev_mtime:
                        mt = 2 if mt != 2 else 3
                    mtimes[path] = mt
                else:
                    mtimes[path] = prev_mtime
        removed_mod_and_path: list[tuple[str, str]] = []
        for rel, (mod_name, _prev_hash, _prev_mtime) in self.module_fingerprints.items():
            if rel not in seen_rels:
                abs_path = rel if os.path.isabs(rel) else str(resolved_root / rel)
                removed_mod_and_path.append((mod_name, abs_path))
        return changed_paths, removed_mod_and_path, mtimes, target_paths_by_rel


def child_type_errors_from_anchor(
    target_state: tuple[tuple[str, str, str], ...],
    repo_root: str,
    anchor: AnchorBaselineMeta,
    max_changed: int,
    base_state: tuple[tuple[str, str, str], ...],
    base_errors_by_file: dict[str, tuple[str, ...]],
    inputs: PythonModuleInputs,
) -> dict[str, tuple[str, ...]]:
    """Compute head `target_state` errors incrementally from `anchor` in an isolated child."""
    with inputs.activated(), ScanCache.isolated_scope():
        errors = TypeErrors.incremental_from_anchor(
            TextState(target_state),
            TextState(base_state),
            Path(repo_root),
            anchor,
            base_errors=TypeErrors(base_errors_by_file),
            max_changed=max_changed,
        )
        return dict(errors.by_file)


def child_advance_baseline_from_anchor(
    target_state: tuple[tuple[str, str, str], ...],
    repo_root: str,
    anchor: AnchorBaselineMeta,
    max_changed: int,
    inputs: PythonModuleInputs,
) -> dict[str, tuple[str, ...]] | None:
    """Advance baseline errors from `anchor` in an isolated child, or return None on rebuild."""
    with inputs.activated(), ScanCache.isolated_scope():
        advanced = TypeErrors.advance_baseline_from_anchor(
            TextState(target_state),
            Path(repo_root),
            anchor,
            max_changed=max_changed,
        )
        return None if advanced is None else dict(advanced.by_file)


def child_type_errors_baseline(
    base_state: tuple[tuple[str, str, str], ...],
    destination_db: str,
    namespace_scope: str,
    inputs: PythonModuleInputs,
    seed_db: str | None = None,
) -> dict[str, tuple[str, ...]]:
    """Build `base_state` and publish its SQLite cache in an isolated child."""

    with inputs.activated(), ScanCache.isolated_scope():
        errors = TypeErrors.build_baseline_cache(
            TextState(base_state),
            Path(destination_db),
            namespace_scope=namespace_scope,
            seed_db=(None if seed_db is None else Path(seed_db)),
        )
        return dict(errors.by_file)


_TYPE_ERRORS_CHILD = (
    f"import os, pickle, sys; from {__name__} import {child_type_errors.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({child_type_errors.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)
"""The command `TypeErrors.in_child` runs: a plain interpreter that imports only this module, so it
never re-runs the caller's main script the way a `multiprocessing` spawn does. It leaves by
`os._exit` once the answer is flushed: a normal exit tears down the ~880 MB mypy graph object by
object, 11 s of a 37 s child on NRA's own tree, for memory the kernel reclaims at once."""

_TYPE_ERRORS_INCREMENTAL_CHILD = (
    f"import os, pickle, sys; from {__name__} import {child_type_errors_incremental.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({child_type_errors_incremental.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)

_TYPE_ERRORS_BASELINE_CHILD = (
    f"import os, pickle, sys; from {__name__} import {child_type_errors_baseline.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({child_type_errors_baseline.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)

_TYPE_ERRORS_ANCHOR_CHILD = (
    f"import os, pickle, sys; from {__name__} import {child_type_errors_from_anchor.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({child_type_errors_from_anchor.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)

_TYPE_ERRORS_ANCHOR_ADVANCE_CHILD = (
    f"import os, pickle, sys; from {__name__} import {child_advance_baseline_from_anchor.__name__}; "
    f"sys.stdout.buffer.write(pickle.dumps({child_advance_baseline_from_anchor.__name__}("
    "*pickle.load(sys.stdin.buffer)))); sys.stdout.buffer.flush(); os._exit(0)"
)


class PendingTypeErrorsChild:
    """An isolated mypy diagnostic child running concurrently with structural analysis.

    Uses unlinked temporary files for stdin/stdout/stderr so large pickled payloads
    never block on OS pipe buffers and the parent stays single-threaded (fork-safe).
    """

    def __init__(self, script: str, payload: bytes, label: str) -> None:
        self._label = label
        self._finished = False
        temp_dir = _type_checker_temp_dir()
        stdin_file = tempfile.TemporaryFile(dir=temp_dir)
        stdin_file.write(payload)
        stdin_file.seek(0)
        self._stdout_file = tempfile.TemporaryFile(dir=temp_dir)
        self._stderr_file = tempfile.TemporaryFile(dir=temp_dir)
        try:
            self._proc = subprocess.Popen(
                ChildSearchPath.this_package().isolated_argv(script),
                stdin=stdin_file,
                stdout=self._stdout_file,
                stderr=self._stderr_file,
                env=ChildSearchPath.this_package().environment(),
            )
        except BaseException:
            self._stdout_file.close()
            self._stderr_file.close()
            raise
        finally:
            stdin_file.close()

    def ready(self) -> bool:
        """Whether an uncollected successful result can be read without waiting."""
        return not self._finished and self._proc.poll() == 0

    def wait_bytes(self) -> bytes:
        if self._finished:
            raise RuntimeError(f"the {self._label} child was already collected")
        self._finished = True
        try:
            rc = self._proc.poll()
            while rc is None:
                ExecutionCancelToken.check(self._label)
                try:
                    rc = self._proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    continue
            self._stdout_file.seek(0)
            stdout = self._stdout_file.read()
            if rc != 0:
                self._stderr_file.seek(0)
                stderr = self._stderr_file.read()
                raise RuntimeError(
                    f"the {self._label} child process failed:\n"
                    + stderr.decode(errors="replace")[-2000:]
                )
            return stdout
        except BaseException:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait()
            raise
        finally:
            self._stdout_file.close()
            self._stderr_file.close()

    def wait_errors(self) -> TypeErrors:
        found: dict[str, tuple[str, ...]] = pickle.loads(self.wait_bytes())
        return TypeErrors(found)

    def terminate(self) -> None:
        if self._finished:
            return
        self._finished = True
        try:
            if self._proc.poll() is None:
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
                    self._proc.wait()
        finally:
            self._stdout_file.close()
            self._stderr_file.close()


def _run_type_errors_child(script: str, payload: bytes, label: str) -> bytes:
    """Execute one isolated mypy diagnostic child and return its pickled stdout."""
    child = subprocess.run(
        ChildSearchPath.this_package().isolated_argv(script),
        input=payload,
        capture_output=True,
        check=False,
        env=ChildSearchPath.this_package().environment(),
    )
    if child.returncode != 0:
        raise RuntimeError(
            f"the {label} child process failed:\n"
            + child.stderr.decode(errors="replace")[-2000:]
        )
    return child.stdout


@dataclass(frozen=True)
class TypeErrors:
    """The errors one whole-tree build reports, by file and message: a change is
    proved type-safe when the build of its result reports none the build of its
    source does not. Lines are left out, since an edit moves the lines below it."""

    by_file: Mapping[str, tuple[str, ...]]

    @classmethod
    def from_errors_by_file(cls, by_file: Mapping[str, tuple[str, ...]]) -> TypeErrors:
        """Snapshot a mutable per-file error map into an immutable `TypeErrors`."""

        return cls(dict(by_file))

    @staticmethod
    def _parse_error_lines(lines: Iterable[str]) -> dict[str, tuple[str, ...]]:
        found: defaultdict[str, list[str]] = defaultdict(list)
        for line in lines:
            path, sep, rest = line.partition(":")
            _line, _sep, rest = rest.partition(":")
            kind, _sep, message = rest.strip().partition(": ")
            if sep and kind == "error":
                found[path].append(f"{_line}: {message}")
        return {path: tuple(messages) for path, messages in found.items()}

    @classmethod
    def of(cls, sources: SourceState) -> TypeErrors:
        """Fresh native diagnostics, memoized only for the exact same source state.

        Native whole-module refresh can change inferred members and both invent
        and lose errors on unchanged source. Each distinct state needs its own
        build; the inference session's mutable graph is not a diagnostic receipt.
        """

        built = _type_errors_by_state()
        state = sources.state
        if state not in built:
            built[state] = cls._built(sources)
        return built[state]

    @classmethod
    def is_available(cls) -> bool:
        """Whether mypy is importable in this runtime for whole-tree error diffs."""

        return importlib.util.find_spec("mypy") is not None

    @staticmethod
    def options() -> Options:
        """Diagnostic build flags, shared by the exact baseline key and fresh builds."""

        options = TypeCheckerSession.options()
        options.incremental = True
        options.fine_grained_incremental = False
        options.use_fine_grained_cache = False
        options.local_partial_types = True
        options.sqlite_cache = True
        options.sqlite_num_shards = 1
        options.fixed_format_cache = True
        options.cache_dir = os.devnull
        options.export_types = False
        options.preserve_asts = False
        options.ignore_errors = False
        return options

    @classmethod
    def require_available(cls) -> None:
        if not cls.is_available():
            raise NeedsInput(f"mypy is not installed ({TYPES_EXTRA})", NeededInput.PROOF)

    @classmethod
    def _built(
        cls,
        sources: TypeCheckerSources,
        *,
        options: Options | None = None,
        cache_policy: SourceBuildCachePolicy = _DEFAULT_SOURCE_BUILD_POLICY,
        extra_plugins: Sequence[Plugin] = (),
    ) -> TypeErrors:
        cls.require_available()
        build = importlib.import_module("mypy.build")
        effective_options = TypeErrors.options() if options is None else options
        unique, _shared = TypeCheckerSession.unique_sources(sources, effective_options)
        compiler_sources = CompilerNamespaceSources.prepared(
            unique, [source for _path, source in unique],
            TypeCheckerSession.compiler_filesystem(), effective_options,
            cache_policy=cache_policy,
        )
        with suspend_cyclic_gc(), _quiet_mypy():
            result = build.build(
                compiler_sources.entries, effective_options,
                fscache=compiler_sources.filesystem,
                extra_plugins=list(extra_plugins),
            )
        return cls(compiler_sources.paths.original_files(
            cls._parse_error_lines(result.errors)
        ))

    @classmethod
    def build_baseline_cache(
        cls,
        base: SourceState,
        destination_db: Path,
        *,
        namespace_scope: str,
        seed_db: Path | None = None,
    ) -> TypeErrors:
        """Build `base` once with mypy's native fine-grained SQLite cache and publish one immutable DB."""

        cls.require_available()
        destination_db.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(
            prefix="nra-mypy-seed-", dir=str(destination_db.parent)
        ) as staging_dir:
            options = TypeErrors.options()
            options.cache_dir = staging_dir
            options.cache_fine_grained = True
            staged_db = Path(staging_dir) / _mypy_cache_db_relative_path(options)
            if seed_db is not None and seed_db.is_file():
                try:
                    staged_db.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(seed_db, staged_db)
                    os.chmod(staged_db, 0o644)
                except OSError:
                    staged_db.unlink(missing_ok=True)
            policy = IncrementalCacheBuildPolicy(
                namespace_scope=namespace_scope,
                mtimes={path: _content_mtime(text) for path, _module, text in base.state},
                default_mtime=1,
            )
            errors = cls._built(
                base,
                options=options,
                cache_policy=policy,
                extra_plugins=_deserialized_builtins_plugins(options),
            )
            if not staged_db.is_file():
                raise FileNotFoundError(
                    f"mypy baseline build did not produce SQLite cache at {staged_db}"
                )
            _checkpoint_sqlite_cache(staged_db)
            os.chmod(staged_db, 0o644)
            os.replace(staged_db, destination_db)
        return errors

    @staticmethod
    def _target_module_id(target: str, graph: Mapping[str, State]) -> str | None:
        candidate = target
        while candidate:
            if candidate in graph:
                return candidate
            dot = candidate.rfind(".")
            if dot < 0:
                return None
            candidate = candidate[:dot]
        return None

    @classmethod
    def _coarse_incremental_from_baseline(
        cls,
        head: SourceState,
        base: SourceState,
        baseline_db: Path,
        *,
        namespace_scope: str,
    ) -> TypeErrors:
        """Coarse-grained incremental fallback against a writable copy of `baseline_db`."""

        base_by_path = {path: text for path, _module, text in base.state}
        head_paths = frozenset(path for path, _module, _text in head.state)
        mtimes = _head_mtimes(head, base_by_path)
        absent_paths = frozenset(base_by_path) - head_paths
        with tempfile.TemporaryDirectory(
            prefix="nra-mypy-head-", dir=str(baseline_db.parent)
        ) as head_dir:
            options = TypeErrors.options()
            options.cache_dir = head_dir
            options.cache_fine_grained = False
            target_db = Path(head_dir) / _mypy_cache_db_relative_path(options)
            target_db.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(baseline_db, target_db)
            os.chmod(target_db, 0o644)
            policy = IncrementalCacheBuildPolicy(
                namespace_scope=namespace_scope,
                mtimes=mtimes,
                default_mtime=1,
                absent_paths=absent_paths,
            )
            return cls._built(
                head,
                options=options,
                cache_policy=policy,
                extra_plugins=_deserialized_builtins_plugins(options),
            )

    _FINE_GRAINED_MAX_CHANGED_MODULES: ClassVar[int] = 64
    _FINE_GRAINED_TIMEOUT_SECONDS: ClassVar[int] = 30

    @staticmethod
    def _run_fine_grained_update(
        fg: FineGrainedBuildManager,
        changed_modules: list[tuple[str, str]],
        removed_modules: list[tuple[str, str]],
    ) -> list[str]:
        """Run `FineGrainedBuildManager.update` without re-checking untouched baseline errors.

        Mypy's stock `update()` reprocesses every target in `previous_targets_with_errors`
        once `changed_modules` empties — which on repos with thousands of pre-existing
        baseline errors (e.g. `personal-model`: 2,920) burns 10-26s re-checking untouched
        files (and could spin forever on skipped stdlib cache skeletons like `typing`).
        Because `_fine_grained_from_baseline` merges into `base_errors`, we collect each
        `update_one` step's messages directly, skip stdlib/sensitive no-ops, and re-verify
        only modules that recorded errors before a later step updated another module.
        """
        update_mod = importlib.import_module("mypy.server.update")
        util_mod = importlib.import_module("mypy.util")
        typeshed = fg.manager.options.abs_custom_typeshed_dir
        sensitive = update_mod.SENSITIVE_INTERNAL_MODULES

        def _drop_skipped(mods: list[tuple[str, str]]) -> list[tuple[str, str]]:
            return [
                (mid, path)
                for mid, path in mods
                if mid not in sensitive and not util_mod.is_stdlib_file(typeshed, path)
            ]

        fg.processed_targets.clear()
        combined = changed_modules + removed_modules
        removed_set = {module for module, _ in removed_modules}
        fg.changed_modules = combined
        if not combined:
            return fg.previous_messages

        fg.manager.find_module_cache.clear()
        fg.triggered = []
        fg.updated_modules = []
        pending = _drop_skipped(update_mod.dedupe_modules(combined + fg.stale))
        if not pending:
            return fg.previous_messages
        initial_set = {mid for mid, _ in pending}

        blocking_error: str | None = None
        if fg.blocking_error:
            pending = update_mod.dedupe_modules([fg.blocking_error] + pending)
            blocking_error = fg.blocking_error[0]
            fg.blocking_error = None

        msgs_by_file: dict[str, list[str]] = {}
        step_index = 0
        last_id = ""
        errored_targets_by_mod: dict[str, tuple[int, set[str]]] = {}

        def _record_step(next_id: str, next_path: str, step_msgs: list[str]) -> bool:
            msgs_by_file.pop(next_path, None)
            step_by_file: dict[str, list[str]] = {}
            for msg in step_msgs:
                fpath = msg.split(":", 1)[0]
                step_by_file.setdefault(fpath, []).append(msg)
            for fpath, flines in step_by_file.items():
                msgs_by_file[fpath] = flines
            return next_path in step_by_file

        while pending:
            pending, (next_id, next_path), blocker_messages = fg.update_one(
                pending, initial_set, removed_set, blocking_error, False,
            )
            if blocker_messages is not None:
                fg.blocking_error = (next_id, next_path)
                fg.stale = pending
                messages: list[str] = blocker_messages
                messages = update_mod.sort_messages_preserving_file_order(
                    messages, fg.previous_messages,
                )
                fg.previous_messages = messages.copy()
                return messages
            step_index += 1
            last_id = next_id
            step_targets = set(fg.manager.errors.targets())
            if _record_step(next_id, next_path, fg.manager.errors.new_messages()):
                errored_targets_by_mod[next_id] = (step_index, step_targets)
            else:
                errored_targets_by_mod.pop(next_id, None)
            pending = _drop_skipped(pending)

        # If a multi-file edit updated module A before module B (which defines a symbol A
        # uses), A's earlier step could record a transient error that B resolved. Re-check
        # only those earlier-errored targets via mypy's target propagator (never touching
        # unrelated pre-existing baseline errors from base.db).
        earlier_targets: set[str] = set()
        earlier_paths: set[str] = set()
        for mid, (err_step, targets) in errored_targets_by_mod.items():
            if err_step < step_index and mid in initial_set and mid not in removed_set:
                earlier_targets.update(targets)
                state = fg.graph.get(mid)
                if state is not None and state.path is not None:
                    earlier_paths.add(state.path)
        if earlier_targets:
            fg.manager.errors.reset()
            update_mod.propagate_changes_using_dependencies(
                fg.manager,
                fg.graph,
                fg.deps,
                set(),
                {last_id} if last_id else set(),
                earlier_targets,
                [],
            )
            for path in earlier_paths:
                msgs_by_file.pop(path, None)
            rechecked_by_file: dict[str, list[str]] = {}
            for msg in fg.manager.errors.new_messages():
                fpath = msg.split(":", 1)[0]
                rechecked_by_file.setdefault(fpath, []).append(msg)
            for fpath, flines in rechecked_by_file.items():
                msgs_by_file[fpath] = flines

        messages = [line for flines in msgs_by_file.values() for line in flines]
        messages = update_mod.sort_messages_preserving_file_order(
            messages, fg.previous_messages,
        )
        fg.previous_messages = messages.copy()
        return messages

    @classmethod
    def _run_fine_grained_from_db(
        cls,
        *,
        target: SourceState,
        baseline_db: Path,
        namespace_scope: str,
        anchor_errors: TypeErrors,
        changed_paths: list[str],
        removed_mod_and_path: list[tuple[str, str]],
        added_mod_ids: frozenset[str],
        mtimes: Mapping[str, int],
        max_changed: int,
    ) -> TypeErrors | None:
        """Zero-copy fine-grained incremental update against an immutable baseline SQLite DB."""
        if not changed_paths and not removed_mod_and_path:
            return anchor_errors
        if len(changed_paths) + len(removed_mod_and_path) > max_changed:
            return None
        target_by_path = {path: text for path, _module, text in target.state}
        target_mod_by_path = {path: module for path, module, _text in target.state}
        absent_paths = frozenset(path for _mod, path in removed_mod_and_path)

        build = importlib.import_module("mypy.build")
        update_mod = importlib.import_module("mypy.server.update")
        with tempfile.TemporaryDirectory(
            prefix="nra-mypy-fg-head-", dir=str(baseline_db.parent)
        ) as head_dir:
            options = TypeErrors.options()
            options.cache_dir = head_dir
            options.fine_grained_incremental = True
            options.use_fine_grained_cache = True
            options.cache_fine_grained = False
            target_db = Path(head_dir) / _mypy_cache_db_relative_path(options)
            target_db.parent.mkdir(parents=True, exist_ok=True)
            linked = False
            try:
                if not os.access(baseline_db, os.W_OK):
                    os.chmod(baseline_db, 0o644)
                os.symlink(baseline_db, target_db)
                linked = True
            except OSError:
                shutil.copyfile(baseline_db, target_db)
                os.chmod(target_db, 0o644)

            policy = IncrementalCacheBuildPolicy(
                namespace_scope=namespace_scope,
                mtimes=mtimes,
                default_mtime=1,
                absent_paths=absent_paths,
            )
            unique, _shared = TypeCheckerSession.unique_sources(target, options)
            compiler_sources = CompilerNamespaceSources.prepared(
                unique, [source for _path, source in unique],
                TypeCheckerSession.compiler_filesystem(), options,
                cache_policy=policy,
            )
            try:
                with suspend_cyclic_gc(), _quiet_mypy():
                    result = build.build(
                        compiler_sources.entries, options,
                        fscache=compiler_sources.filesystem,
                        extra_plugins=list(_deserialized_builtins_plugins(options)),
                    )
            except sqlite3.OperationalError:
                if not linked:
                    raise
                target_db.unlink(missing_ok=True)
                shutil.copyfile(baseline_db, target_db)
                os.chmod(target_db, 0o644)
                with suspend_cyclic_gc(), _quiet_mypy():
                    result = build.build(
                        compiler_sources.entries, options,
                        fscache=compiler_sources.filesystem,
                        extra_plugins=list(_deserialized_builtins_plugins(options)),
                    )
            if not result.used_cache:
                return None
            _finalize_deserialized_builtins_repair(result.manager)

            try:
                fg = update_mod.FineGrainedBuildManager(result)
            except _MYPY_INCREMENTAL_ICE_ERRORS as exc:
                _MYPY_INCREMENTAL_ICE_LOGGER.debug('mypy fine-grained manager ICE: %s', exc)
                return None
            orig_to_state = compiler_sources.canonical_states(fg.graph)
            entry_path_by_module = {
                entry.module: entry.path
                for entry in compiler_sources.entries
                if entry.path is not None
            }
            changed_args: list[tuple[str, str]] = []
            changed_mod_ids: set[str] = set()
            for orig in changed_paths:
                state = orig_to_state.get(orig)
                if state is not None and state.path is not None:
                    changed_args.append((state.id, state.path))
                    changed_mod_ids.add(state.id)
                else:
                    mod = target_mod_by_path[orig]
                    changed_args.append((mod, entry_path_by_module.get(mod, orig)))
                    changed_mod_ids.add(mod)

            removed_args: list[tuple[str, str]] = []
            for mod_id, orig in removed_mod_and_path:
                state = orig_to_state.get(orig) or fg.graph.get(mod_id)
                state_path = "" if state is None else (state.path or "")
                if state is not None and state_path:
                    removed_args.append((state.id, state_path))
                else:
                    removed_args.append((mod_id, orig))

            for state in fg.graph.values():
                state_path = state.path
                if not state_path or state.id in changed_mod_ids:
                    continue
                if not state.is_fresh() or (
                    added_mod_ids and any(dep in added_mod_ids for dep in state.suppressed)
                ):
                    changed_args.append((state.id, state_path))
                    changed_mod_ids.add(state.id)

            if len(changed_args) > max_changed:
                return None

            class _FineGrainedUpdateTimeout(Exception):
                pass

            @contextmanager
            def _bounded_fg_update() -> Iterator[None]:
                if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGALRM"):
                    yield
                    return
                previous_handler = signal.getsignal(signal.SIGALRM)
                previous_alarm = signal.alarm(0)

                def _on_alarm(_signum: int, _frame: object) -> None:
                    raise _FineGrainedUpdateTimeout()

                signal.signal(signal.SIGALRM, _on_alarm)
                signal.alarm(cls._FINE_GRAINED_TIMEOUT_SECONDS)
                try:
                    yield
                finally:
                    signal.alarm(0)
                    signal.signal(signal.SIGALRM, previous_handler)
                    if previous_alarm:
                        signal.alarm(previous_alarm)

            try:
                with suspend_cyclic_gc(), _quiet_mypy(), _bounded_fg_update():
                    messages = cls._run_fine_grained_update(fg, changed_args, removed_args)
            except (_FineGrainedUpdateTimeout, *_MYPY_INCREMENTAL_ICE_ERRORS) as exc:
                _MYPY_INCREMENTAL_ICE_LOGGER.debug('mypy fine-grained update ICE: %s', exc)
                return None
            if fg.blocking_error:
                return None

            explicit_origs = frozenset(target_by_path)
            silent_imports = options.follow_imports == "silent"

            def _filter_silent(
                errors_by_file: dict[str, tuple[str, ...]],
            ) -> dict[str, tuple[str, ...]]:
                if not silent_imports:
                    return errors_by_file
                return {
                    orig: errs
                    for orig, errs in errors_by_file.items()
                    if orig in explicit_origs
                }

            parsed = _filter_silent(
                compiler_sources.paths.original_files(cls._parse_error_lines(messages))
            )
            orig_by_mod = {
                state.id: orig for orig, state in compiler_sources.canonical_states(fg.graph).items()
            }
            whole_checked_mods = set(fg.updated_modules)
            target_touched_mods = {
                target_mod
                for target_sym in fg.processed_targets
                if (target_mod := cls._target_module_id(target_sym, fg.graph)) is not None
            }
            partial_dep_mods = [
                mod
                for mod in target_touched_mods
                if mod not in whole_checked_mods
                and mod in fg.graph
                and bool(fg.graph[mod].path)
                and (not silent_imports or orig_by_mod.get(mod, "") in explicit_origs)
                and (
                    orig_by_mod.get(mod, "") in anchor_errors.by_file
                    or orig_by_mod.get(mod, "") in parsed
                )
            ]
            if partial_dep_mods:
                recheck_args = [
                    (mod, dep_path)
                    for mod in partial_dep_mods
                    if (dep_path := fg.graph[mod].path)
                ]
                try:
                    with suspend_cyclic_gc(), _quiet_mypy(), _bounded_fg_update():
                        messages = cls._run_fine_grained_update(fg, recheck_args, [])
                except (_FineGrainedUpdateTimeout, *_MYPY_INCREMENTAL_ICE_ERRORS) as exc:
                    _MYPY_INCREMENTAL_ICE_LOGGER.debug('mypy fine-grained recheck ICE: %s', exc)
                    return None
                if fg.blocking_error:
                    return None
                parsed = _filter_silent(
                    compiler_sources.paths.original_files(cls._parse_error_lines(messages))
                )
                whole_checked_mods.update(fg.updated_modules)

            merged = {
                path: errs
                for path, errs in anchor_errors.by_file.items()
                if path not in absent_paths
                and (not silent_imports or path in explicit_origs)
            }
            fully_checked_origs = {
                orig_by_mod[mod]
                for mod in whole_checked_mods
                if mod in orig_by_mod
                and (not silent_imports or orig_by_mod[mod] in explicit_origs)
            } | set(changed_paths)
            for orig in fully_checked_origs:
                new_errs = parsed.get(orig)
                if new_errs:
                    merged[orig] = new_errs
                else:
                    merged.pop(orig, None)
            for orig, new_errs in parsed.items():
                if orig not in fully_checked_origs and new_errs:
                    merged[orig] = new_errs
            return cls(merged)

    @classmethod
    def _fine_grained_from_baseline(
        cls,
        head: SourceState,
        base: SourceState,
        baseline_db: Path,
        *,
        namespace_scope: str,
        base_errors: TypeErrors,
    ) -> TypeErrors | None:
        """Zero-copy fine-grained incremental update against an immutable baseline SQLite DB."""
        base_by_path = {path: text for path, _module, text in base.state}
        head_by_path = {path: text for path, _module, text in head.state}
        head_mod_by_path = {path: module for path, module, _text in head.state}
        base_mod_by_path = {path: module for path, module, _text in base.state}
        changed_paths = [
            path for path, text in head_by_path.items() if text != base_by_path.get(path)
        ]
        removed_mod_and_path = [
            (base_mod_by_path[path], path) for path in base_by_path if path not in head_by_path
        ]
        added_mod_ids = frozenset(
            head_mod_by_path[path] for path in changed_paths if path not in base_by_path
        )
        mtimes = _head_mtimes(head, base_by_path)
        return cls._run_fine_grained_from_db(
            target=head,
            baseline_db=baseline_db,
            namespace_scope=namespace_scope,
            anchor_errors=base_errors,
            changed_paths=changed_paths,
            removed_mod_and_path=removed_mod_and_path,
            added_mod_ids=added_mod_ids,
            mtimes=mtimes,
            max_changed=cls._FINE_GRAINED_MAX_CHANGED_MODULES,
        )

    @classmethod
    def fine_grained_from_anchor(
        cls,
        target: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        max_changed: int = 64,
    ) -> tuple[TypeErrors | None, frozenset[str], TypeErrors]:
        """Run fine-grained incremental update for `target` directly against `anchor.db_path`."""
        changed_paths, removed_mod_and_path, mtimes, target_paths_by_rel = anchor.diff_target(
            repo_root, target
        )
        anchor_errors = cls(anchor.remap_errors_by_file(repo_root, target_paths_by_rel))
        target_mod_by_path = {path: mod for path, mod, _text in target.state}
        anchor_mods = frozenset(mod for mod, _h, _mt in anchor.module_fingerprints.values())
        added_mod_ids = frozenset(
            target_mod_by_path[path]
            for path in changed_paths
            if target_mod_by_path[path] not in anchor_mods
        )
        result = cls._run_fine_grained_from_db(
            target=target,
            baseline_db=Path(anchor.db_path),
            namespace_scope=anchor.namespace_scope,
            anchor_errors=anchor_errors,
            changed_paths=changed_paths,
            removed_mod_and_path=removed_mod_and_path,
            added_mod_ids=added_mod_ids,
            mtimes=mtimes,
            max_changed=max_changed,
        )
        return result, frozenset(changed_paths), anchor_errors

    @classmethod
    def advance_baseline_from_anchor(
        cls,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        max_changed: int = 48,
    ) -> TypeErrors | None:
        """Advance `base_errors` from an immutable lineage anchor DB without a 25-120s rebuild."""
        cls.require_available()
        result, changed_paths, anchor_errors = cls.fine_grained_from_anchor(
            base, repo_root, anchor, max_changed=max_changed
        )
        if result is None:
            return None
        introduced = result.introduced_since(anchor_errors)
        if not introduced or all(site.path in changed_paths for site in introduced):
            return result
        return None

    @staticmethod
    def _state_unchanged(head: SourceState, base: SourceState) -> bool:
        return head.state == base.state

    @classmethod
    def incremental_from_anchor(
        cls,
        head: SourceState,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        base_errors: TypeErrors | None = None,
        max_changed: int = 64,
    ) -> TypeErrors:
        """Build `head` incrementally against an anchor DB, confirming untouched errors via coarse."""
        cls.require_available()
        if base_errors is not None and cls._state_unchanged(head, base):
            return base_errors
        fine_grained, changed_from_anchor, anchor_errors = cls.fine_grained_from_anchor(
            head, repo_root, anchor, max_changed=max_changed
        )
        if fine_grained is not None:
            compare_against = base_errors if base_errors is not None else anchor_errors
            introduced = fine_grained.introduced_since(compare_against)
            if not introduced:
                return fine_grained
            base_by_path = {path: text for path, _m, text in base.state}
            changed_from_base = {
                path for path, _m, text in head.state if text != base_by_path.get(path)
            }
            if all(
                site.path in changed_from_base and site.path in changed_from_anchor
                for site in introduced
            ):
                return fine_grained
        try:
            return cls._coarse_incremental_from_baseline(
                head, base, Path(anchor.db_path), namespace_scope=anchor.namespace_scope,
            )
        except _MYPY_INCREMENTAL_ICE_ERRORS as exc:
            _MYPY_INCREMENTAL_ICE_LOGGER.debug('mypy coarse incremental ICE: %s', exc)
            return cls._built(head)

    @classmethod
    def start_child_from_anchor(
        cls,
        head: SourceState,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        base_errors: TypeErrors,
        max_changed: int = 64,
    ) -> PendingTypeErrorsChild | TypeErrors:
        """Launch an anchor-backed incremental head build in an isolated child."""
        cls.require_available()
        if cls._state_unchanged(head, base):
            return base_errors
        request = pickle.dumps((
            head.state,
            str(repo_root),
            anchor,
            max_changed,
            base.state,
            dict(base_errors.by_file),
            PythonModuleInputs.current(),
        ))
        return PendingTypeErrorsChild(
            _TYPE_ERRORS_ANCHOR_CHILD, request, "anchor incremental type-error build's",
        )

    @classmethod
    def in_child_advance_from_anchor(
        cls,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        max_changed: int = 48,
    ) -> TypeErrors | None:
        """Try advancing baseline errors from `anchor` in an isolated child process."""
        cls.require_available()
        request = pickle.dumps((
            base.state,
            str(repo_root),
            anchor,
            max_changed,
            PythonModuleInputs.current(),
        ))
        stdout = _run_type_errors_child(
            _TYPE_ERRORS_ANCHOR_ADVANCE_CHILD, request, "anchor baseline advance's",
        )
        found: dict[str, tuple[str, ...]] | None = pickle.loads(stdout)
        return None if found is None else cls(found)

    @classmethod
    def in_child_from_anchor(
        cls,
        head: SourceState,
        base: SourceState,
        repo_root: Path,
        anchor: AnchorBaselineMeta,
        *,
        base_errors: TypeErrors,
        max_changed: int = 64,
    ) -> TypeErrors:
        """Run an anchor-backed incremental head build in an isolated child."""
        cls.require_available()
        if cls._state_unchanged(head, base):
            return base_errors
        request = pickle.dumps((
            head.state,
            str(repo_root),
            anchor,
            max_changed,
            base.state,
            dict(base_errors.by_file),
            PythonModuleInputs.current(),
        ))
        stdout = _run_type_errors_child(
            _TYPE_ERRORS_ANCHOR_CHILD, request, "anchor incremental type-error build's",
        )
        found: dict[str, tuple[str, ...]] = pickle.loads(stdout)
        return cls(found)

    @classmethod
    def incremental_from_baseline(
        cls,
        head: SourceState,
        base: SourceState,
        baseline_db: Path,
        *,
        namespace_scope: str,
        base_errors: TypeErrors | None = None,
    ) -> TypeErrors:
        """Build `head` incrementally against an immutable baseline `cache.db`.

        Uses zero-copy fine-grained cached incremental updates (`use_fine_grained_cache`)
        so single-file edits inside large import cycles avoid re-checking the entire SCC,
        falling back to coarse incremental mode if the cache is declined, a syntax error
        blocks fine-grained update, or fine-grained reports an introduced error in an
        untouched file (confirming `partial_dep_mods` against `mypy.build.build` semantic
        analysis without penalizing diffs whose introduced errors are all in changed files).
        """

        cls.require_available()
        if base_errors is not None:
            fine_grained = cls._fine_grained_from_baseline(
                head, base, baseline_db,
                namespace_scope=namespace_scope,
                base_errors=base_errors,
            )
            if fine_grained is not None:
                introduced = fine_grained.introduced_since(base_errors)
                if not introduced:
                    return fine_grained
                base_by_path = {path: text for path, _module, text in base.state}
                changed_paths = {
                    path
                    for path, _module, text in head.state
                    if text != base_by_path.get(path)
                }
                if all(site.path in changed_paths for site in introduced):
                    return fine_grained
        try:
            return cls._coarse_incremental_from_baseline(
                head, base, baseline_db, namespace_scope=namespace_scope,
            )
        except _MYPY_INCREMENTAL_ICE_ERRORS as exc:
            _MYPY_INCREMENTAL_ICE_LOGGER.debug('mypy coarse incremental ICE: %s', exc)
            return cls._built(head)

    @classmethod
    def in_child_baseline(
        cls,
        base: SourceState,
        destination_db: Path,
        *,
        namespace_scope: str,
        seed_db: Path | None = None,
    ) -> TypeErrors:
        """Build `base` and publish its SQLite cache in an isolated child process."""

        cls.require_available()
        request = pickle.dumps((
            base.state, str(destination_db), namespace_scope,
            PythonModuleInputs.current(),
            None if seed_db is None else str(seed_db),
        ))
        stdout = _run_type_errors_child(
            _TYPE_ERRORS_BASELINE_CHILD, request, "baseline type-error build's",
        )
        found: dict[str, tuple[str, ...]] = pickle.loads(stdout)
        return cls(found)

    @classmethod
    def start_child_incremental(
        cls,
        head: SourceState,
        base: SourceState,
        baseline_db: Path,
        *,
        namespace_scope: str,
        base_errors: TypeErrors | None = None,
    ) -> PendingTypeErrorsChild | TypeErrors:
        """Launch an incremental head build in an isolated child without blocking."""

        cls.require_available()
        if base_errors is not None and head.state == base.state:
            return base_errors
        request = pickle.dumps((
            head.state, base.state, str(baseline_db), namespace_scope,
            None if base_errors is None else dict(base_errors.by_file),
            PythonModuleInputs.current(),
        ))
        return PendingTypeErrorsChild(
            _TYPE_ERRORS_INCREMENTAL_CHILD, request, "incremental type-error build's",
        )

    @classmethod
    def in_child_incremental(
        cls,
        head: SourceState,
        base: SourceState,
        baseline_db: Path,
        *,
        namespace_scope: str,
        base_errors: TypeErrors | None = None,
    ) -> TypeErrors:
        """Run an incremental head build in an isolated child process."""

        cls.require_available()
        if base_errors is not None and head.state == base.state:
            return base_errors
        request = pickle.dumps((
            head.state, base.state, str(baseline_db), namespace_scope,
            None if base_errors is None else dict(base_errors.by_file),
            PythonModuleInputs.current(),
        ))
        stdout = _run_type_errors_child(
            _TYPE_ERRORS_INCREMENTAL_CHILD, request, "incremental type-error build's",
        )
        found: dict[str, tuple[str, ...]] = pickle.loads(stdout)
        return cls(found)

    @classmethod
    def in_child(cls, states: Sequence[SourceState]) -> tuple[TypeErrors, ...]:
        """Fresh errors for every distinct state, in order, in an isolated child.

        Exact-state memoization is shared within this call, never a mutable native
        update between different states. The active input authority travels once;
        source overlays do not replace its retained provider bytes.
        """

        cls.require_available()
        request = pickle.dumps((
            tuple(state.state for state in states), PythonModuleInputs.current(),
        ))
        stdout = _run_type_errors_child(
            _TYPE_ERRORS_CHILD, request, "type-error build's",
        )
        found: tuple[dict[str, tuple[str, ...]], ...] = pickle.loads(stdout)
        return tuple(cls(by_file) for by_file in found)

    def introduced_since(self, before: TypeErrors) -> tuple[CheckerSite, ...]:
        """Each error this build reports that `before` does not. Errors match by file and message,
        never by line, so an edit that moves an old error down the file does not report it; the
        line numbers mypy writes inside a message ("already defined on line 1351") are blanked
        for the match, since the same edit moves them too."""

        new: list[CheckerSite] = []
        for path, messages in self.by_file.items():
            earlier = Counter(
                _LINE_IN_MESSAGE.sub("line N", message.partition(": ")[2])
                for message in before.by_file.get(path, ())
            )
            for message in messages:
                line, _sep, text = message.partition(": ")
                key = _LINE_IN_MESSAGE.sub("line N", text)
                if earlier[key]:
                    earlier[key] -= 1
                else:
                    new.append(CheckerSite(path, int(line), text))
        return tuple(new)

    def new_since(self, before: TypeErrors) -> tuple[str, ...]:
        """Each error this build reports that `before` does not, as `path:line: message`."""

        return tuple(
            f"{site.path}:{site.line}: {site.message}" for site in self.introduced_since(before)
        )
