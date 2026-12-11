"""Source-neutral query compilation inputs and their complete module facts."""

from __future__ import annotations

import ast
import hashlib
import pickle
import sys
from dataclasses import astuple, dataclass
from functools import cache, cached_property, partial
from pathlib import Path

from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_records import (
    CallSiteTuple,
    FieldAccessTuple,
    QueryModuleRecord,
    ReferenceSiteTuple,
    query_cache_revision,
)


@cache
def query_runtime_identity() -> tuple[str, str, str]:
    """Pin environment paths once; mutable launcher aliases are not identities."""
    return str(Path(sys.executable).resolve()), str(Path(sys.prefix).resolve()), sys.version


@dataclass(frozen=True)
class ModuleSummaryInput(PythonImportNamespace):
    """Every semantic input to a summary; checkout paths and stats are absent."""

    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    syntax_digest: str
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

    @classmethod
    def capture(
        cls,
        identity: PythonImportNamespace,
        tree: ast.Module,
        repo_roots: frozenset[str],
    ) -> tuple[ModuleSummaryInput, bytes]:
        # Pickling retains positioned fields and any extra caller-supplied AST
        # state. Extra state may prevent reuse; it must never enable false reuse.
        syntax = cls.syntax_bytes(tree)
        return cls.from_digest(identity, hashlib.sha256(syntax).hexdigest(), repo_roots), syntax

    @staticmethod
    def syntax_bytes(tree: ast.Module) -> bytes:
        return pickle.dumps(tree, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_digest(
        cls,
        identity: PythonImportNamespace,
        syntax_digest: str,
        repo_roots: frozenset[str],
    ) -> ModuleSummaryInput:
        """Reuse a disk syntax stamp only after its source stat was checked."""
        return cls(
            import_name=identity.import_name,
            relative_import_package=identity.package_name,
            repository_roots=tuple(sorted(repo_roots)),
            syntax_digest=syntax_digest,
            producer_revision=query_cache_revision(),
            interpreter=query_runtime_identity(),
        )


@dataclass(frozen=True)
class ModuleSummary:
    """One compilation, ready to bind the current source's path and stat values.

    The owned record constructor retains its declared field schema. Deferring
    only its source metadata avoids another field roster or forwarding facade.
    The summary authority retains syntax separately for context changes; normal
    fact readers do not need to load that certificate.
    """

    inputs: ModuleSummaryInput
    record_factory: partial[QueryModuleRecord]
    references: tuple[ReferenceSiteTuple, ...]
    field_accesses: tuple[FieldAccessTuple, ...]
    call_sites: tuple[CallSiteTuple, ...]

    def at_source(self, source_path: str, *, mtime_ns: int, byte_size: int) -> QueryModuleRecord:
        return self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)
