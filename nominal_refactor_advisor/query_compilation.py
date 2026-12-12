"""Source-neutral query compilation inputs and their complete module facts."""

from __future__ import annotations

import ast
import hashlib
import pickle
import sys
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import astuple, dataclass
from functools import cache, cached_property, partial
from pathlib import Path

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
class ModuleSummaryInput(PythonImportNamespace, QuerySyntaxInput):
    """Every semantic input to a summary; checkout paths and stats are absent."""

    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    syntax_digest: str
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
        return hashlib.sha256(pickle.dumps(astuple(self), protocol=pickle.HIGHEST_PROTOCOL)).hexdigest()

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
        return cls(
            import_name=identity.import_name,
            relative_import_package=identity.package_name,
            repository_roots=tuple(sorted(repo_roots)),
            syntax_digest=syntax_digest,
            source_digest=source_digest,
            producer_revision=producer_revision,
            interpreter=query_runtime_identity(),
        )


@dataclass(frozen=True)
class ModuleSummaryPreparation(QuerySourceSnapshot, ABC):
    """An admitted module is either already compiled or needs one independent job."""

    inputs: ModuleSummaryInput
    source_text: QuerySourceText

    @property
    def syntax_input(self) -> QuerySyntaxInput:
        return self.inputs

    def pending(self) -> tuple[ModuleSummaryRequest, ...]:
        return ()

    @abstractmethod
    def finish(self, compiled: Mapping[ModuleSummaryInput, ModuleSummary]) -> ModuleSummary: ...


@dataclass(frozen=True)
class ModuleSummaryRequest(ModuleSummaryPreparation):
    syntax: bytes

    def pending(self) -> tuple[ModuleSummaryRequest, ...]:
        return (self,)

    def finish(self, compiled: Mapping[ModuleSummaryInput, ModuleSummary]) -> ModuleSummary:
        return compiled[self.inputs]


@dataclass(frozen=True)
class ModuleSummary(ModuleSummaryPreparation):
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

    def finish(self, compiled: Mapping[ModuleSummaryInput, ModuleSummary]) -> ModuleSummary:
        return self

    def at_source(self, source_path: str, *, mtime_ns: int, byte_size: int) -> QueryModuleRecord:
        return self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)
