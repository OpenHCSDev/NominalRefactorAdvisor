from __future__ import annotations
from nominal_refactor_advisor.query_records import CallSiteTuple, FieldAccessTuple, QueryModuleRecord, ReferenceSiteTuple
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import hashlib
import json
import pickle
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cache, cached_property, partial
from typing import ClassVar, Self
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.query_syntax import QuerySourceSnapshot, QuerySourceText, QuerySyntaxInput
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

@cache
def query_runtime_identity() -> tuple[str, str, str]: return (sys.implementation.name, f'{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}', sys.version)

ModuleCompilationStamp = declare_record('ModuleCompilationStamp', [('source_digest', 'str'), ('producer_revision', 'str'), ('interpreter', 'tuple[str, str, str]')])

@dataclass(frozen=True)
class SummaryInput(PythonImportNamespace, ModuleCompilationStamp, QuerySyntaxInput):
    import_name: str
    relative_import_package: str
    repository_roots: tuple[str, ...]
    cache_bucket_name: ClassVar[str]
    @abstractmethod
    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> SummaryInput: ...
    @abstractmethod
    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> PendingModuleSummary: ...
    def cache_records(self, summary: ModuleSummary, syntax: bytes) -> tuple[tuple[str, str, object], ...]: return ((self.cache_bucket_name, self.cache_key, summary),)
    def verify_compiled(self, summary: ModuleSummary, syntax: bytes) -> None:
        if summary.inputs != self or summary.source_text.digest != self.source_digest: raise ValueError('Compiled module did not retain its admitted inputs')
        self.verify_syntax(syntax)
    def verify_syntax(self, syntax: bytes) -> None:
        if syntax: raise ValueError('Source summary must not carry a syntax certificate')
    package_name = AliasProperty[str]('relative_import_package')
    @property
    def repo_roots(self) -> frozenset[str]: return frozenset(self.repository_roots)
    def _cache_key_values(self) -> tuple[object, ...]: return (self.source_digest, self.producer_revision, self.interpreter, self.import_name, self.relative_import_package, self.repository_roots)
    @cached_property
    def cache_key(self) -> str: return hashlib.sha256(json.dumps(self._cache_key_values(), ensure_ascii=True, separators=(',', ':')).encode('ascii')).hexdigest()
    @classmethod
    def bind_source(cls, identity: PythonImportNamespace, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> partial[Self]:
        return partial(cls, import_name=identity.import_name, relative_import_package=identity.package_name, repository_roots=tuple(sorted(repo_roots)), source_digest=source_digest, producer_revision=producer_revision, interpreter=query_runtime_identity())

@dataclass(frozen=True)
class SourceSummaryInput(SummaryInput):
    cache_bucket_name = 'context-v2'
    @classmethod
    def from_source(cls, identity: PythonImportNamespace, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> SourceSummaryInput: return cls.bind_source(identity, repo_roots, source_digest=source_digest, producer_revision=producer_revision)()
    def recover_tree(self, source_text: QuerySourceText, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes]) -> ast.Module:
        if source_text.digest != self.source_digest: raise ValueError(f'Source text digest mismatch for {self.import_name}')
        return source_text.parse(self.import_name)
    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> SourceSummaryInput: return SourceSummaryInput.from_source(identity, repo_roots, source_digest=self.source_digest, producer_revision=self.producer_revision)
    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> PendingModuleSummary:
        assert isinstance(next_inputs, SourceSummaryInput)
        return SourceModuleSummaryRequest(inputs=next_inputs, source_text=summary.source_text, source_path=source_path)

@dataclass(frozen=True)
class ModuleSummaryInput(SummaryInput):
    cache_bucket_name = "modules-v2"
    syntax_digest: str
    def _cache_key_values(self) -> tuple[object, ...]: return (*super()._cache_key_values(), self.syntax_digest)
    @staticmethod
    def syntax_bytes(tree: ast.Module) -> bytes:
        # Retain positioned fields and extra caller-supplied AST state: extra
        # state may prevent reuse, but must never enable false reuse.
        return pickle.dumps(tree, protocol=pickle.HIGHEST_PROTOCOL)
    @classmethod
    def from_digest(cls, identity: PythonImportNamespace, syntax_digest: str, repo_roots: frozenset[str], *, source_digest: str, producer_revision: str) -> ModuleSummaryInput: return cls.bind_source(identity, repo_roots, source_digest=source_digest, producer_revision=producer_revision)(syntax_digest=syntax_digest)
    def recover_tree(self, source_text: QuerySourceText, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes]) -> ast.Module:
        if hashlib.sha256((raw := syntax_bytes_for(self))).hexdigest() != self.syntax_digest: raise ValueError(f'Syntax certificate digest mismatch for {self.cache_key}')
        return self.decode_tree(raw)
    def recontext_inputs(self, identity: PythonImportNamespace, repo_roots: frozenset[str]) -> ModuleSummaryInput: return ModuleSummaryInput.from_digest(identity, self.syntax_digest, repo_roots, source_digest=self.source_digest, producer_revision=self.producer_revision)
    def recontext_request(self, next_inputs: SummaryInput, summary: ModuleSummary, syntax_bytes_for: Callable[[QuerySyntaxInput], bytes], source_path: str) -> PendingModuleSummary:
        assert isinstance(next_inputs, ModuleSummaryInput)
        return ModuleSummaryRequest(inputs=next_inputs, syntax=syntax_bytes_for(self), source_text=summary.source_text)
    def cache_records(
        self, summary: ModuleSummary, syntax: bytes
    ) -> tuple[tuple[str, str, object], ...]:
        # Publish the input before any fact payload that may later require it.
        return (
            ("syntax-v2", self.cache_key, syntax),
            *super().cache_records(summary, syntax),
        )
    def verify_syntax(self, syntax: bytes) -> None:
        if hashlib.sha256(syntax).hexdigest() != self.syntax_digest: raise ValueError("Compiled module syntax certificate digest mismatch")

ModuleSummaryPreparation = declare_record('ModuleSummaryPreparation', _bases=(ABC,), namespace={'pending': lambda self: (), 'finish': abstractmethod(lambda self, compiled: None), 'deliver_to': abstractmethod(lambda self, compiled, on_summary: None)})

PositionedModuleSummary = declare_record('PositionedModuleSummary', [('inputs', 'SummaryInput'), ('source_text', 'QuerySourceText')], _bases=(ModuleSummaryPreparation, QuerySourceSnapshot), namespace={'syntax_input': AliasProperty[QuerySyntaxInput]('inputs')})

@dataclass(frozen=True)
class PendingModuleSummary(PositionedModuleSummary):
    parsed_source_count: ClassVar[int] = 0
    @abstractmethod
    def prepare(self) -> tuple[SummaryInput, QuerySourceText, bytes, ast.Module]: ...
    def pending(self) -> tuple[PendingModuleSummary, ...]: return (self,)
    @property
    @abstractmethod
    def display_source_path(self) -> str: ...
    def finish(self, compiled: Mapping[SummaryInput, ModuleSummary]) -> ModuleSummary: return compiled[self.inputs]
    def deliver_to(self, compiled: Mapping[SummaryInput, ModuleSummary], on_summary: Callable[[ModuleSummary], None]) -> None:
        if (summary := compiled.get(self.inputs)) is not None: on_summary(summary)

ModuleSummaryRequest = declare_record('ModuleSummaryRequest', [('inputs', 'ModuleSummaryInput'), ('syntax', 'bytes')], _bases=(PendingModuleSummary,), namespace={'display_source_path': AliasProperty[str]('inputs.import_name'), 'prepare': lambda self: (self.inputs, self.source_text, self.syntax, self.inputs.decode_tree(self.syntax))})

@dataclass(frozen=True)
class SourceModuleSummaryRequest(PendingModuleSummary):
    parsed_source_count = 1
    inputs: SourceSummaryInput
    source_path: str
    display_source_path = AliasProperty[str]('source_path')
    def prepare(self) -> tuple[SourceSummaryInput, QuerySourceText, bytes, ast.Module]:
        if query_runtime_identity() != self.inputs.interpreter: raise ValueError('Worker interpreter differs from admitted source context')
        return (self.inputs, self.source_text, b'', self.source_text.parse(self.source_path))

ModuleCompilationOutcome = declare_member('ModuleCompilationOutcome', (ABC,), record_into=abstractmethod(lambda self, request, *, on_compiled, on_skipped: None))

ForeignSyntaxSkip = declare_record('ForeignSyntaxSkip', [('source_path', 'str'), ('lineno', 'int | None'), ('reason', 'str')], _bases=(ModuleCompilationOutcome,), namespace={'format_notice': lambda self: f"{(f'{self.source_path}:{self.lineno}' if self.lineno is not None else self.source_path)} ({self.reason})", 'record_into': lambda self, request, *, on_compiled, on_skipped: (on_skipped(self), None)[1]})
CompiledModuleSummary = declare_record('CompiledModuleSummary', [('summary', 'ModuleSummary'), ('syntax', 'bytes')], _bases=(ModuleCompilationOutcome,), namespace={'record_into': lambda self, request, *, on_compiled, on_skipped: (on_compiled(request, self.summary, self.syntax), None)[1]})
ModuleSummary = declare_record('ModuleSummary', [('record_factory', 'partial[QueryModuleRecord]'), ('references', 'tuple[ReferenceSiteTuple, ...]'), ('field_accesses', 'tuple[FieldAccessTuple, ...]'), ('call_sites', 'tuple[CallSiteTuple, ...]')], _bases=(PositionedModuleSummary,), namespace={'finish': lambda self, compiled: self, 'deliver_to': lambda self, compiled, on_summary: (on_summary(self), None)[1], 'at_source': lambda self, source_path, *, mtime_ns, byte_size: self.record_factory(source_path=source_path, mtime_ns=mtime_ns, byte_size=byte_size)})
