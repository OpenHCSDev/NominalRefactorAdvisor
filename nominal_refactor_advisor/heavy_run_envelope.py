from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import functools
import hashlib
import os
import sys
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from pathlib import Path
from pycodify import Assignment, generate_python_source
from zmqruntime.messages import ExecutionRecord, ProcessIdentity
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.exit_status import ExitStatus
from nominal_refactor_advisor.heavy_run_reservations import HeavyAuditLane
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.resident_store import ExecutionCancelled, ContextStreamCapture
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.sdk_environment import SdkEnvironment, with_virtual_env, current_virtual_env
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
SubmittedInputReceipt = declare_record('SubmittedInputReceipt', [('roots', 'tuple[Path, ...]'), ('module_count', 'int'), ('source_bytes', 'int'), ('workload_digest', 'str', '')])

class ActivatedCorpus(ABC):
    @property
    @abstractmethod
    def receipt(self) -> SubmittedInputReceipt: raise NotImplementedError
    @abstractmethod
    def activated(self) -> AbstractContextManager[None]: raise NotImplementedError

class HeavyRequestOwner(ABC):
    @property
    @abstractmethod
    def heavy_request(self) -> HeavyRequest: raise NotImplementedError

@cache
def code_identity() -> str:
    package = ChildSearchPath.package_directory()
    digest = hashlib.sha256(f'{package}:{Path(sys.prefix).resolve()}'.encode())
    for source in sorted(package.rglob('*.py')):
        status = source.stat()
        digest.update(f'{source.relative_to(package)}:{status.st_size}:{status.st_mtime_ns}'.encode())
    return digest.hexdigest()[:16]
_DETECTOR_EXCLUDED_PREFIXES: tuple[str, ...] = ('cli.py', 'codemod_', 'heavy_run_', 'mcp_', 'operation_journal.py', 'query_verbs/', 'resident_', 'runtime_', 'sdk.py', 'sdk_')
_TYPE_CHECKER_INCLUDED_PREFIXES: tuple[str, ...] = ('basedpyright', 'fork_point_types.py', 'mypy', 'type_checker', 'type_errors', 'type_widening', 'typeshed', 'unresolved_names.py')
_UNIFICATION_INCLUDED_FILES: frozenset[str] = frozenset({'query_ast.py', 'query_collector.py', 'query_index.py', 'query_records.py', 'query_summary_cache.py', 'refactor_frontier.py'})

def _package_source_content_digest(*, excluded_prefixes: tuple[str, ...]=(), included_prefixes: tuple[str, ...]=(), included_files: frozenset[str] | None=None) -> str:
    package = ChildSearchPath.package_directory()
    digest = hashlib.sha256()
    for source in sorted(package.rglob('*.py')):
        rel = source.relative_to(package).as_posix()
        if included_files is not None and rel not in included_files or (included_prefixes and (not rel.startswith(included_prefixes))) or (excluded_prefixes and rel.startswith(excluded_prefixes)): continue
        digest.update(rel.encode('utf-8'))
        digest.update(b'\x00')
        digest.update(source.read_bytes())
        digest.update(b'\x00')
    return digest.hexdigest()[:16]

@functools.lru_cache(maxsize=1)
def detector_suite_semantic_identity() -> str: return _package_source_content_digest(excluded_prefixes=_DETECTOR_EXCLUDED_PREFIXES)

@functools.lru_cache(maxsize=1)
def type_checker_semantic_identity() -> str: return _package_source_content_digest(included_prefixes=_TYPE_CHECKER_INCLUDED_PREFIXES)

@functools.lru_cache(maxsize=1)
def unification_semantic_identity() -> str: return _package_source_content_digest(included_files=_UNIFICATION_INCLUDED_FILES)
AdmittedInLane = declare_member('AdmittedInLane', admission_lane=property(lambda self: HeavyAuditLane()))

def _env_positive_float(name: str) -> float | None:
    if not (raw := os.environ.get(name, '').strip()): return None
    try: value = float(raw)
    except ValueError: return None
    return value if value > 0.0 else None

@dataclass(frozen=True)
class HeavyRequest(AdmittedInLane, ABC):
    argv: tuple[str, ...]
    cwd: str = field(default_factory=os.getcwd)
    virtual_env: str | None = field(default_factory=lambda: current_virtual_env())
    code: str = field(default_factory=code_identity)
    operation: OperationIdentity = field(default_factory=OperationIdentity.new)
    caller: ProcessIdentity = field(default_factory=ProcessIdentity.current)
    queue_timeout_seconds: float | None = field(default_factory=lambda: _env_positive_float('NRA_QUEUE_TIMEOUT_SECONDS'))
    execution_timeout_seconds: float | None = field(default_factory=lambda: _env_positive_float('NRA_EXECUTION_TIMEOUT_SECONDS'))
    cancels_on_caller_exit = ConstantProperty[bool](False)
    def queue_deadline_from(self, now: float) -> float | None: return None if self.queue_timeout_seconds is None else now + self.queue_timeout_seconds
    def caller_exited(self) -> bool: return self.caller.is_alive() is False
    resource_directory = AliasProperty[str]('cwd')
    @abstractmethod
    def capture_inputs(self) -> ActivatedCorpus: raise NotImplementedError
    def memory_workload_identity(self, inputs: Callable[[], SubmittedInputReceipt]) -> str | None: return None
    def invoke(self) -> int:
        with with_virtual_env(self.virtual_env): return import_module('.cli', __package__).main(hard_exit_on_deadline=False)
    def source(self) -> str: return generate_python_source(Assignment('request', self))
    @classmethod
    def from_source(cls, source: str) -> HeavyRequest:
        namespace: dict[str, object] = {}
        exec(compile(source, '<nra heavy request>', 'exec'), namespace)
        if not isinstance((request := namespace['request']), cls): raise TypeError('The heavy request source did not construct a HeavyRequest')
        return request

ExecutionOptions = declare_member('ExecutionOptions', (AdmittedInLane, ABC), memory_workload_identity=lambda self: None, mutates_workspace=ConstantProperty[bool](False), invoke=abstractmethod(lambda self: None))
NativeExecutionOptions = declare_member('NativeExecutionOptions', (ExecutionOptions,), memory_workload_identity=lambda self: generate_python_source(Assignment('environment', (RuntimeRef.running().manifest, SdkEnvironment.running()))))
ThinCliExecutionOptions = declare_record('ThinCliExecutionOptions', _bases=(NativeExecutionOptions,), namespace={'invoke': lambda self: import_module(f'{__package__}.cli').main(hard_exit_on_deadline=False)})

@dataclass(frozen=True)
class HeavyAnswer:
    exit_code: int
    stdout: str
    stderr: str
    @classmethod
    def capture(cls, run: Callable[[], int]) -> HeavyAnswer:
        with ContextStreamCapture.capture() as (out, err):
            try: code = run()
            except ExecutionCancelled as error: return cls.cancelled(error)
            except SystemExit as exit: code = ExitStatus.of(exit)
            except Exception:
                traceback.print_exc()
                code = 1
        return cls(code, out.getvalue(), err.getvalue())
    @classmethod
    def cancelled(cls, error: ExecutionCancelled) -> HeavyAnswer: return cls.failed('cancelled')
    @classmethod
    def message(cls, exit_code: int, text: str) -> HeavyAnswer: return cls(exit_code, '', text)
    @classmethod
    def failed(cls, reason: str) -> HeavyAnswer: return cls.message(1, f'nra: the heavy-run worker failed: {reason}\n')
    @classmethod
    def of(cls, record: ExecutionRecord) -> HeavyAnswer:
        if (summary := record.results_summary) is None: raise RuntimeError(f"Execution {record.execution_id} ended as {record.status} without a captured NRA exit{(f': {record.error}' if record.error else '')}")
        return cls(**summary)
    def replay(self) -> int:
        sys.stdout.write(self.stdout)
        sys.stderr.write(self.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        return self.exit_code

class LocalHeavyAnswer(HeavyAnswer):
    @classmethod
    def cancelled(cls, error: ExecutionCancelled) -> HeavyAnswer: raise error
