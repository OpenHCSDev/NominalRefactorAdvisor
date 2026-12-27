from __future__ import annotations
from nominal_refactor_advisor.query_records import CallSiteTuple
from nominal_refactor_advisor.query_records import FieldAccessTuple
from nominal_refactor_advisor.query_records import QueryModuleRecord
from nominal_refactor_advisor.query_records import ReferenceSiteTuple
import ast
import hashlib
import pickle
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property, partial
from typing import ClassVar, Self
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_syntax import QuerySourceText, QuerySyntaxInput
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@cache
def query_runtime_identity() -> tuple[str, str, str]:
    return (sys.implementation.name, f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}', sys.version)


@dataclass(frozen=True)
class SummaryInput(PythonImportNamespace, QuerySyntaxInput):
    source_digest: str
    producer_revision: str
    interpreter: tuple[str, str, str]
    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    cache_bucket_name: ClassVar[str]

    @abstractmethod
    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> SummaryInput:
        ...

    @abstractmethod
    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> ModuleSummaryRequest | SourceModuleSummaryRequest:
        ...

    def cache_records(self, summary: ModuleSummary, syntax: bytes) -> tuple[tuple[str, str, object], ...]:
        return ((self.cache_bucket_name, self.cache_key, summary),)

    def verify_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if summary.inputs != self or summary.source_text.digest != self.source_digest:
            raise ValueError('Compiled module did not retain its admitted inputs')
        self.verify_syntax(syntax)

    def verify_syntax(self, syntax: bytes) -> None:
        if syntax:
            raise ValueError('Source summary must not carry a syntax certificate')
    package_name = AliasProperty[str]('relative_import_package')

    @property
    def repo_roots(self) -> frozenset[str]:
        return frozenset(self.repository_roots)

    def _cache_key_values(self) -> tuple[object, ...]:
        return (self.source_digest, self.producer_revision, self.interpreter, self.import_name, self.relative_import_package, self.repository_roots)

    @cached_property
    def cache_key(self) -> str:
        return hashlib.sha256(repr(self._cache_key_values()).encode('ascii')).hexdigest()

    @classmethod
    def bind_source(cls, identity: PythonImportNamespace, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> partial[Self]:
        return partial(cls, import_name=identity.import_name, relative_import_package=identity.package_name, repository_roots=tuple(sorted(repo_roots)), source_digest=source_digest, producer_revision=producer_revision, interpreter=query_runtime_identity())

@dataclass(frozen=True)
class SourceSummaryInput(SummaryInput):
    cache_bucket_name = 'context-v2'

    @classmethod
    def from_source(cls, identity: PythonImportNamespace, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> SourceSummaryInput:
        return cls.bind_source(identity, repo_roots, source_digest=source_digest, producer_revision=producer_revision)()

    def recover_tree(self, source_text: QuerySourceText, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes]) -> ast.Module:
        if source_text.digest != self.source_digest:
            raise ValueError(f'Source text digest mismatch for {self.import_name}')
        return source_text.parse(self.import_name)

    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> SourceSummaryInput:
        return SourceSummaryInput.from_source(identity, repo_roots, source_digest=self.source_digest, producer_revision=self.producer_revision)

    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> ModuleSummaryRequest | SourceModuleSummaryRequest:
        assert isinstance(next_inputs, SourceSummaryInput)
        return SourceModuleSummaryRequest(inputs=next_inputs, source_text=summary.source_text, source_path=source_path)

@dataclass(frozen=True)
class ModuleSummaryInput(SummaryInput):
    cache_bucket_name = 'modules-v2'
    syntax_digest: str

    def _cache_key_values(self) -> tuple[object, ...]:
        return (*super()._cache_key_values(), self.syntax_digest)

    @staticmethod
    def syntax_bytes(tree: ast.Module) -> bytes:
        return pickle.dumps(tree, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def from_digest(cls, identity: PythonImportNamespace, syntax_digest: str, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> ModuleSummaryInput:
        return cls.bind_source(identity, repo_roots, source_digest=source_digest, producer_revision=producer_revision)(syntax_digest=syntax_digest)

    def recover_tree(self, source_text: QuerySourceText, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes]) -> ast.Module:
        if hashlib.sha256((raw := syntax_bytes_for(self))).hexdigest() != self.syntax_digest:
            raise ValueError(f'Syntax certificate digest mismatch for {self.cache_key}')
        return self.decode_tree(raw)

    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> ModuleSummaryInput:
        return ModuleSummaryInput.from_digest(identity, self.syntax_digest, repo_roots, source_digest=self.source_digest, producer_revision=self.producer_revision)

    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> ModuleSummaryRequest | SourceModuleSummaryRequest:
        assert isinstance(next_inputs, ModuleSummaryInput)
        return ModuleSummaryRequest(inputs=next_inputs, syntax=syntax_bytes_for(self), source_text=summary.source_text)

    def cache_records(self, summary: ModuleSummary, syntax: bytes) -> tuple[tuple[str, str, object], ...]:
        return (('syntax-v2', self.cache_key, syntax), *super().cache_records(summary, syntax))

    def verify_syntax(self, syntax: bytes) -> None:
        if hashlib.sha256(syntax).hexdigest() != self.syntax_digest:
            raise ValueError('Compiled module syntax certificate digest mismatch')


@dataclass(frozen=True)
class ModuleSummaryRequest(ABC):
    inputs: ModuleSummaryInput
    source_text: QuerySourceText
    syntax_input = AliasProperty[QuerySyntaxInput]('inputs')
    parsed_source_count: ClassVar[int] = 0
    syntax: bytes
    display_source_path = AliasProperty[str]('inputs.import_name')

    def prepare(self):
        return (self.inputs, self.source_text, self.syntax, self.inputs.decode_tree(self.syntax))

    def pending(self) -> tuple[ModuleSummaryRequest | SourceModuleSummaryRequest, ...]:
        return (self,)

    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary:
        return compiled[self.inputs]

    def deliver_to(self, compiled: Mapping[SummaryInput, ModuleSummary], on_summary: Callable[[ModuleSummary], None]) -> None:
        if (summary := compiled.get(self.inputs)) is not None:
            on_summary(summary)

    def recover_snapshot_tree(self, syntax_bytes_for): return self.syntax_input.recover_tree(self.source_text, syntax_bytes_for)

@dataclass(frozen=True)
class SourceModuleSummaryRequest(ABC):
    inputs: SourceSummaryInput
    source_text: QuerySourceText
    syntax_input = AliasProperty[QuerySyntaxInput]('inputs')
    parsed_source_count = 1
    source_path: str
    display_source_path = AliasProperty[str]('source_path')

    def prepare(self) -> tuple[SourceSummaryInput, QuerySourceText, bytes, ast.Module]:
        if query_runtime_identity() != self.inputs.interpreter:
            raise ValueError('Worker interpreter differs from admitted source context')
        return (self.inputs, self.source_text, b'', self.source_text.parse(self.source_path))

    def pending(self) -> tuple[ModuleSummaryRequest | SourceModuleSummaryRequest, ...]:
        return (self,)

    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary:
        return compiled[self.inputs]

    def deliver_to(self, compiled: Mapping[SummaryInput, ModuleSummary], on_summary: Callable[[ModuleSummary], None]) -> None:
        if (summary := compiled.get(self.inputs)) is not None:
            on_summary(summary)

    def recover_snapshot_tree(self, syntax_bytes_for): return self.syntax_input.recover_tree(self.source_text, syntax_bytes_for)

@dataclass(frozen=True, kw_only=True)
class ModuleCompilationOutcome(ABC):

    def record_into(self, request, *, on_compiled, on_skipped):
        if self._fn_record_into is not None:
            return self._fn_record_into(self, request, on_compiled=on_compiled, on_skipped=on_skipped)
        raise NotImplementedError
    _state: tuple[object, ...] = ()
    _fn_record_into: object = None

@dataclass(frozen=True)
class ForeignSyntaxSkip(ModuleCompilationOutcome):
    source_path: str
    lineno: int | None
    reason: str

    def format_notice(self):
        return f"{(f'{self.source_path}:{self.lineno}' if self.lineno is not None else self.source_path)} ({self.reason})"

    def record_into(self, request, *, on_compiled, on_skipped):
        return (on_skipped(self), None)[1]

def _compiled_module_summary_record_into(self, request, *, on_compiled, on_skipped):
    return (on_compiled(request, self._state[0], self._state[1]), None)[1]

def CompiledModuleSummary(summary: ModuleSummary, syntax: bytes) -> ModuleCompilationOutcome:
    return ModuleCompilationOutcome(_state=(summary, syntax), _fn_record_into=_compiled_module_summary_record_into)

@dataclass(frozen=True)
class ModuleSummary(ABC):
    inputs: SummaryInput
    source_text: QuerySourceText
    syntax_input = AliasProperty[QuerySyntaxInput]('inputs')
    record_factory: partial[QueryModuleRecord]
    references: tuple[ReferenceSiteTuple, ...]
    field_accesses: tuple[FieldAccessTuple, ...]
    call_sites: tuple[CallSiteTuple, ...]

    def finish(self, compiled):
        return self

    def deliver_to(self, compiled, on_summary):
        return (on_summary(self), None)[1]

    def at_source(self, source_path, *, mtime_ns, byte_size):
        return self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)

    def pending(self):
        return ()

    def recover_snapshot_tree(self, syntax_bytes_for): return self.syntax_input.recover_tree(self.source_text, syntax_bytes_for)
