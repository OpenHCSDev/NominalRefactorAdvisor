"""Source-neutral query compilation inputs and their complete module facts."""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property, partial
from pathlib import Path
from typing import ClassVar, Self

from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_records import (
    CallSiteTuple,
    FieldAccessTuple,
    QueryModuleRecord,
    ReferenceSiteTuple,
)
from nominal_refactor_advisor.query_syntax import (
    QuerySourceSnapshot,
    QuerySourceText,
    QuerySyntaxInput,
)


@cache
def query_runtime_identity() -> tuple[str, str, str]:
    """Pin the CPython parser version once; venv/runtime paths do not change `ast.parse`."""
    return (
        sys.implementation.name,
        f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        sys.version,
    )


@dataclass(frozen=True)
class ModuleCompilationStamp:
    """Authenticated source digest and runtime environment shared by compilation inputs."""

    source_digest: str
    producer_revision: str
    interpreter: tuple[str, str, str]




@dataclass(frozen=True)
class SummaryInput(PythonImportNamespace, ModuleCompilationStamp, QuerySyntaxInput):
    """Shared compilation-input authority for disk-parsed and caller-captured AST summaries."""

    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    cache_bucket_name: ClassVar[str]

    @abstractmethod
    def recontext_inputs(
        self, identity: PythonImportNamespace, repo_roots: frozenset[str]
    ) -> SummaryInput: ...

    @abstractmethod
    def recontext_request(
        self,
        next_inputs: SummaryInput,
        summary: ModuleSummary,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
        source_path: str,
    ) -> PendingModuleSummary: ...

    def cache_records(
        self, summary: ModuleSummary, syntax: bytes
    ) -> tuple[tuple[str, str, object], ...]:
        """Ordered `(bucket, cache_key, payload)` records to publish atomically."""
        del syntax
        return ((self.cache_bucket_name, self.cache_key, summary),)

    def verify_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if summary.inputs != self or summary.source_text.digest != self.source_digest:
            raise ValueError("Compiled module did not retain its admitted inputs")
        self.verify_syntax(syntax)

    def verify_syntax(self, syntax: bytes) -> None:
        if syntax:
            raise ValueError("Source summary must not carry a syntax certificate")

    @property
    def package_name(self) -> str:
        return self.relative_import_package

    @property
    def repo_roots(self) -> frozenset[str]:
        return frozenset(self.repository_roots)

    def _cache_key_values(self) -> tuple[object, ...]:
        return (
            self.source_digest,
            self.producer_revision,
            self.interpreter,
            self.import_name,
            self.relative_import_package,
            self.repository_roots,
        )

    @cached_property
    def cache_key(self) -> str:
        # Addresses depend on declared values, not pickle's object-sharing memo.
        payload = json.dumps(self._cache_key_values(), ensure_ascii=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("ascii")).hexdigest()

    @classmethod
    def bind_source(
        cls, identity: PythonImportNamespace, repo_roots: frozenset[str], *,
        source_digest: str, producer_revision: str,
    ) -> partial[Self]:
        """Share the declared context constructor with positioned compilation inputs."""
        return partial(
            cls, import_name=identity.import_name,
            relative_import_package=identity.package_name,
            repository_roots=tuple(sorted(repo_roots)), source_digest=source_digest,
            producer_revision=producer_revision, interpreter=query_runtime_identity(),
        )


@dataclass(frozen=True)
class SourceSummaryInput(SummaryInput):
    """Disk-parsed module summary input: `(source_digest, interpreter)` fixes the AST uniquely."""

    cache_bucket_name = "context-v2"

    @classmethod
    def from_source(
        cls,
        identity: PythonImportNamespace,
        repo_roots: frozenset[str],
        *,
        source_digest: str,
        producer_revision: str,
    ) -> SourceSummaryInput:
        return cls.bind_source(
            identity, repo_roots, source_digest=source_digest,
            producer_revision=producer_revision,
        )()

    def recover_tree(
        self,
        source_text: QuerySourceText,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
    ) -> ast.Module:
        del syntax_bytes_for
        if source_text.digest != self.source_digest:
            raise ValueError(f"Source text digest mismatch for {self.import_name}")
        return source_text.parse(self.import_name)

    def recontext_inputs(
        self, identity: PythonImportNamespace, repo_roots: frozenset[str]
    ) -> SourceSummaryInput:
        return SourceSummaryInput.from_source(
            identity, repo_roots, source_digest=self.source_digest,
            producer_revision=self.producer_revision,
        )

    def recontext_request(
        self,
        next_inputs: SummaryInput,
        summary: ModuleSummary,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
        source_path: str,
    ) -> PendingModuleSummary:
        del syntax_bytes_for
        assert isinstance(next_inputs, SourceSummaryInput)
        return SourceModuleSummaryRequest(
            inputs=next_inputs, source_text=summary.source_text, source_path=source_path
        )


@dataclass(frozen=True)
class ModuleSummaryInput(SummaryInput):
    """Caller-captured AST summary input, keyed by its exact positioned syntax certificate."""

    cache_bucket_name = "modules-v2"

    syntax_digest: str

    def _cache_key_values(self) -> tuple[object, ...]:
        return (*super()._cache_key_values(), self.syntax_digest)

    @staticmethod
    def syntax_bytes(tree: ast.Module) -> bytes:
        # Retain positioned fields and extra caller-supplied AST state: extra
        # state may prevent reuse, but must never enable false reuse.
        return pickle.dumps(tree, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_digest(
        cls,
        identity: PythonImportNamespace,
        syntax_digest: str,
        repo_roots: frozenset[str],
        *,
        source_digest: str,
        producer_revision: str,
    ) -> ModuleSummaryInput:
        """Bind checked syntax to the compilation authority's actual producer."""
        return cls.bind_source(
            identity, repo_roots, source_digest=source_digest,
            producer_revision=producer_revision,
        )(syntax_digest=syntax_digest)

    def recover_tree(
        self,
        source_text: QuerySourceText,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
    ) -> ast.Module:
        del source_text
        raw = syntax_bytes_for(self)
        if hashlib.sha256(raw).hexdigest() != self.syntax_digest:
            raise ValueError(f"Syntax certificate digest mismatch for {self.cache_key}")
        return self.decode_tree(raw)

    def recontext_inputs(
        self, identity: PythonImportNamespace, repo_roots: frozenset[str]
    ) -> ModuleSummaryInput:
        return ModuleSummaryInput.from_digest(
            identity, self.syntax_digest, repo_roots,
            source_digest=self.source_digest, producer_revision=self.producer_revision,
        )

    def recontext_request(
        self,
        next_inputs: SummaryInput,
        summary: ModuleSummary,
        syntax_bytes_for: Callable[[QuerySyntaxInput], bytes],
        source_path: str,
    ) -> PendingModuleSummary:
        del source_path
        assert isinstance(next_inputs, ModuleSummaryInput)
        # Retain the certified original bytes. Re-pickling an equal AST can
        # change incidental object sharing and manufacture a new identity.
        return ModuleSummaryRequest(
            inputs=next_inputs,
            syntax=syntax_bytes_for(self),
            source_text=summary.source_text,
        )

    def cache_records(
        self, summary: ModuleSummary, syntax: bytes
    ) -> tuple[tuple[str, str, object], ...]:
        # Publish the input before any fact payload that may later require it.
        return (
            ("syntax-v2", self.cache_key, syntax),
            *super().cache_records(summary, syntax),
        )

    def verify_syntax(self, syntax: bytes) -> None:
        if hashlib.sha256(syntax).hexdigest() != self.syntax_digest:
            raise ValueError("Compiled module syntax certificate digest mismatch")


@dataclass(frozen=True)
class ModuleSummaryPreparation(ABC):
    """An admitted module is ready, or needs one independent compilation job."""

    def pending(self) -> tuple[PendingModuleSummary, ...]:
        return ()

    @abstractmethod
    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary: ...

    @abstractmethod
    def deliver_to(
        self,
        compiled: Mapping[SummaryInput, ModuleSummary],
        on_summary: Callable[[ModuleSummary], None],
    ) -> None: ...


@dataclass(frozen=True)
class PositionedModuleSummary(ModuleSummaryPreparation, QuerySourceSnapshot):
    """Text and positioned syntax share the compilation's one authenticated input."""

    inputs: SummaryInput
    source_text: QuerySourceText

    @property
    def syntax_input(self) -> QuerySyntaxInput:
        return self.inputs


@dataclass(frozen=True)
class PendingModuleSummary(PositionedModuleSummary):
    """The independent worker owns any remaining syntax preparation."""

    parsed_source_count: ClassVar[int] = 0

    @abstractmethod
    def prepare(self) -> tuple[SummaryInput, QuerySourceText, bytes, ast.Module]: ...

    def pending(self) -> tuple[PendingModuleSummary, ...]:
        return (self,)

    @property
    @abstractmethod
    def display_source_path(self) -> str: ...

    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary:
        return compiled[self.inputs]

    def deliver_to(
        self,
        compiled: Mapping[SummaryInput, ModuleSummary],
        on_summary: Callable[[ModuleSummary], None],
    ) -> None:
        summary = compiled.get(self.inputs)
        if summary is not None:
            on_summary(summary)


@dataclass(frozen=True)
class ModuleSummaryRequest(PendingModuleSummary):
    inputs: ModuleSummaryInput
    syntax: bytes

    @property
    def display_source_path(self) -> str:
        return self.inputs.import_name

    def prepare(self) -> tuple[ModuleSummaryInput, QuerySourceText, bytes, ast.Module]:
        return self.inputs, self.source_text, self.syntax, self.inputs.decode_tree(self.syntax)


@dataclass(frozen=True)
class SourceModuleSummaryRequest(PendingModuleSummary):
    """Exact captured disk text; no AST pickle leaves the worker."""

    parsed_source_count = 1

    inputs: SourceSummaryInput
    source_path: str

    @property
    def display_source_path(self) -> str:
        return self.source_path

    def prepare(self) -> tuple[SourceSummaryInput, QuerySourceText, bytes, ast.Module]:
        if query_runtime_identity() != self.inputs.interpreter:
            raise ValueError("Worker interpreter differs from admitted source context")
        tree = self.source_text.parse(self.source_path)
        return self.inputs, self.source_text, b"", tree


class ModuleCompilationOutcome(ABC):
    """Result of compiling one pending query module summary."""

    @abstractmethod
    def record_into(
        self,
        request: PendingModuleSummary,
        *,
        on_compiled: Callable[[PendingModuleSummary, ModuleSummary, bytes], None],
        on_skipped: Callable[[ForeignSyntaxSkip], None],
    ) -> None: ...


@dataclass(frozen=True)
class ForeignSyntaxSkip(ModuleCompilationOutcome):
    """A discovered .py file that could not be parsed as Python 3 syntax (e.g. Python 2 / Jython)."""

    source_path: str
    lineno: int | None
    reason: str

    def format_notice(self) -> str:
        location = f"{self.source_path}:{self.lineno}" if self.lineno is not None else self.source_path
        return f"{location} ({self.reason})"

    def record_into(
        self,
        request: PendingModuleSummary,
        *,
        on_compiled: Callable[[PendingModuleSummary, ModuleSummary, bytes], None],
        on_skipped: Callable[[ForeignSyntaxSkip], None],
    ) -> None:
        on_skipped(self)


@dataclass(frozen=True)
class CompiledModuleSummary(ModuleCompilationOutcome):
    """The worker returns facts with any caller-captured syntax certificate."""

    summary: ModuleSummary
    syntax: bytes

    def record_into(
        self,
        request: PendingModuleSummary,
        *,
        on_compiled: Callable[[PendingModuleSummary, ModuleSummary, bytes], None],
        on_skipped: Callable[[ForeignSyntaxSkip], None],
    ) -> None:
        on_compiled(request, self.summary, self.syntax)


@dataclass(frozen=True)
class ModuleSummary(PositionedModuleSummary):
    """One compilation, ready to bind the current source's path and stat values.

    The owned record constructor retains its declared field schema. Deferring
    only its source metadata avoids another field roster or forwarding facade.
    Disk-parsed summaries recover syntax from their admitted `source_text` on
    demand; caller-captured ASTs retain a separate syntax certificate.
    """

    record_factory: partial[QueryModuleRecord]
    references: tuple[ReferenceSiteTuple, ...]
    field_accesses: tuple[FieldAccessTuple, ...]
    call_sites: tuple[CallSiteTuple, ...]

    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary:
        return self

    def deliver_to(
        self,
        compiled: Mapping[SummaryInput, ModuleSummary],
        on_summary: Callable[[ModuleSummary], None],
    ) -> None:
        on_summary(self)

    def at_source(self, source_path: str, *, mtime_ns: int, byte_size: int) -> QueryModuleRecord:
        return self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)
