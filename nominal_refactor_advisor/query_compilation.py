"""Source-neutral query compilation inputs and their complete module facts."""

from __future__ import annotations

import ast
import hashlib
import json
import pickle
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import astuple, dataclass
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
    """Pin environment paths once; mutable launcher aliases are not identities."""
    return str(Path(sys.executable).resolve()), str(Path(sys.prefix).resolve()), sys.version


@dataclass(frozen=True)
class ModuleCompilationContext(PythonImportNamespace):
    """Authenticated source and environment, before positioned syntax is prepared."""

    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    source_digest: str
    producer_revision: str
    interpreter: tuple[str, str, str]

    @property
    def package_name(self) -> str:
        return self.relative_import_package

    @property
    def repo_roots(self) -> frozenset[str]:
        return frozenset(self.repository_roots)

    @cached_property
    def cache_key(self) -> str:
        # Addresses depend on declared values, not pickle's object-sharing memo.
        payload = json.dumps(astuple(self), ensure_ascii=True, separators=(",", ":"))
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
class ModuleSummaryInput(ModuleCompilationContext, QuerySyntaxInput):
    """Every semantic input to a summary, including the positioned syntax digest."""

    syntax_digest: str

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


@dataclass(frozen=True)
class ModuleSummaryPreparation(ABC):
    """An admitted module is ready, or needs one independent compilation job."""

    def pending(self) -> tuple[PendingModuleSummary, ...]:
        return ()

    @abstractmethod
    def finish(self, compiled: Mapping[ModuleCompilationContext, ModuleSummary]) -> ModuleSummary: ...


@dataclass(frozen=True)
class PositionedModuleSummary(ModuleSummaryPreparation, QuerySourceSnapshot):
    """Text and positioned syntax share the compilation's one authenticated input."""

    inputs: ModuleSummaryInput
    source_text: QuerySourceText

    @property
    def syntax_input(self) -> QuerySyntaxInput:
        return self.inputs


@dataclass(frozen=True)
class PendingModuleSummary(ModuleSummaryPreparation):
    """The independent worker owns any remaining syntax preparation."""

    parsed_source_count: ClassVar[int] = 0

    @property
    @abstractmethod
    def request_key(self) -> ModuleCompilationContext: ...

    @abstractmethod
    def prepare(self) -> tuple[ModuleSummaryRequest, ast.Module]: ...

    @abstractmethod
    def inputs_for_digest(self, syntax_digest: str) -> ModuleSummaryInput: ...

    def pending(self) -> tuple[PendingModuleSummary, ...]:
        return (self,)

    def finish(self, compiled: Mapping[ModuleCompilationContext, ModuleSummary]) -> ModuleSummary:
        return compiled[self.request_key]


@dataclass(frozen=True)
class ModuleSummaryRequest(PositionedModuleSummary, PendingModuleSummary):
    syntax: bytes

    @property
    def request_key(self) -> ModuleCompilationContext:
        return self.inputs

    def prepare(self) -> tuple[ModuleSummaryRequest, ast.Module]:
        return self, self.inputs.decode_tree(self.syntax)

    def inputs_for_digest(self, syntax_digest: str) -> ModuleSummaryInput:
        return self.inputs


@dataclass(frozen=True)
class SourceModuleSummaryRequest(PendingModuleSummary):
    """Exact captured disk text; no file read or retained AST enters the worker."""

    parsed_source_count = 1

    context: ModuleCompilationContext
    source_text: QuerySourceText
    source_path: str

    @property
    def request_key(self) -> ModuleCompilationContext:
        return self.context

    def prepare(self) -> tuple[ModuleSummaryRequest, ast.Module]:
        tree = self.source_text.parse(self.source_path)
        syntax = ModuleSummaryInput.syntax_bytes(tree)
        inputs = self.inputs_for_digest(hashlib.sha256(syntax).hexdigest())
        if inputs.interpreter != self.context.interpreter:
            raise ValueError("Worker interpreter differs from admitted source context")
        return ModuleSummaryRequest(inputs=inputs, source_text=self.source_text, syntax=syntax), tree

    def inputs_for_digest(self, syntax_digest: str) -> ModuleSummaryInput:
        return ModuleSummaryInput.from_digest(
            self.context, syntax_digest, self.context.repo_roots,
            source_digest=self.context.source_digest,
            producer_revision=self.context.producer_revision,
        )


@dataclass(frozen=True)
class CompiledModuleSummary:
    """The worker returns facts with the positioned syntax that produced them."""

    summary: ModuleSummary
    syntax: bytes


@dataclass(frozen=True)
class ModuleSummary(PositionedModuleSummary):
    """One compilation, ready to bind the current source's path and stat values.

    The owned record constructor retains its declared field schema. Deferring
    only its source metadata avoids another field roster or forwarding facade.
    The summary authority retains syntax separately for context changes; normal
    fact readers do not need to load that certificate.
    """

    record_factory: partial[QueryModuleRecord]
    references: tuple[ReferenceSiteTuple, ...]
    field_accesses: tuple[FieldAccessTuple, ...]
    call_sites: tuple[CallSiteTuple, ...]

    def finish(self, compiled: Mapping[ModuleCompilationContext, ModuleSummary]) -> ModuleSummary:
        return self

    def at_source(self, source_path: str, *, mtime_ns: int, byte_size: int) -> QueryModuleRecord:
        return self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)
