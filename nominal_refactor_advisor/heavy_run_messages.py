"""Heavy NRA request identity and captured answers."""

from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import sys
import io
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field, fields
from functools import cache
from importlib import import_module
from pathlib import Path

from pycodify import Assignment, generate_python_source
from zmqruntime.messages import ExecutionRecord, ProcessIdentity

from nominal_refactor_advisor.analysis_scope import (
    AnalysisPathScope,
    SubmittedAnalysisPathScope,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.submission_inputs import (
    SubmittedDiffInputs,
    SubmittedInputReceipt,
    SubmittedSourceCorpus,
)
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.exit_status import ExitStatus
from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    HeavyAuditLane,
    ResidentDiffLane,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.resident_store import (
    ContextStreamCapture,
    ExecutionCancelled,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.sdk_environment import SdkEnvironment




@cache
def code_identity() -> str:
    """Pin this process's package, Python environment and source-file fingerprint.

    A new installed environment or changed checkout gets its own endpoint; an admitted
    request keeps the server that accepted it instead of being rerouted to new code.
    """

    package = ChildSearchPath.package_directory()
    digest = hashlib.sha256(f"{package}:{Path(sys.prefix).resolve()}".encode())
    for source in sorted(package.rglob("*.py")):
        status = source.stat()
        digest.update(f"{source.relative_to(package)}:{status.st_size}:{status.st_mtime_ns}".encode())
    return digest.hexdigest()[:16]


class AdmittedInLane:
    """Default scheduling lane governing concurrency, channel isolation, and RAM reserve."""

    @property
    def admission_lane(self) -> AdmissionLane:
        return HeavyAuditLane()




def _env_queue_timeout_seconds() -> float | None:
    raw = os.environ.get("NRA_QUEUE_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return value if value > 0.0 else None


@dataclass(frozen=True)
class HeavyRequest(AdmittedInLane, ABC):
    """One heavy `nra` invocation: its arguments after `nra`, where it ran, the code it expects."""

    argv: tuple[str, ...]
    cwd: str = field(default_factory=os.getcwd)
    virtual_env: str | None = field(default_factory=lambda: os.environ.get("VIRTUAL_ENV"))
    code: str = field(default_factory=code_identity)
    operation: OperationIdentity = field(default_factory=OperationIdentity.new)
    caller: ProcessIdentity = field(default_factory=ProcessIdentity.current)
    queue_timeout_seconds: float | None = field(default_factory=lambda: _env_queue_timeout_seconds())

    @property
    def cancels_on_caller_exit(self) -> bool:
        """Whether a dead submitting client cancels this job before or during execution."""
        return False

    def queue_deadline_from(self, now: float) -> float | None:
        if self.queue_timeout_seconds is None:
            return None
        return now + self.queue_timeout_seconds

    def caller_exited(self) -> bool:
        return self.caller.is_alive() is False

    @property
    def resource_directory(self) -> str:
        """The execution directory owns an invocation without a declared analysis scope."""
        return self.cwd

    @abstractmethod
    def capture_inputs(self) -> SubmittedSourceCorpus:
        """Capture this request's declared consumer input domain before enqueueing."""
        raise NotImplementedError

    def memory_workload_identity(
        self, inputs: Callable[[], SubmittedInputReceipt],
    ) -> str | None:
        """Unsupported domains never load the retained receipt for admission."""
        return None

    def invoke(self) -> int:
        """Execute this request once inside its admitted worker."""
        with InstalledModule.with_virtual_env(self.virtual_env):
            cli = import_module('.cli', __package__)
            return cli.main(hard_exit_on_deadline=False)

    def source(self) -> str:
        """This request as Python source, which the server executes to rebuild it."""
        return generate_python_source(Assignment("request", self))

    @classmethod
    def from_source(cls, source: str) -> HeavyRequest:
        namespace: dict[str, object] = {}
        exec(compile(source, "<nra heavy request>", "exec"), namespace)
        request = namespace["request"]
        if not isinstance(request, cls):
            raise TypeError('The heavy request source did not construct a HeavyRequest')
        return request


class ExecutionOptions(AdmittedInLane, ABC):
    """Resolved options execute through their original command-line owner."""

    def memory_workload_identity(self) -> str | None:
        """Select a memory-forecast cohort, or keep repository-wide history.

        This key never authorizes compiler-result reuse or narrower reader scope.
        Unstructured/generated/SDK requests retain the repository fallback.
        """
        return None

    @property
    def mutates_workspace(self) -> bool:
        """Whether executing these options writes changes back to the user's workspace."""
        return False

    @abstractmethod
    def invoke(self) -> int: ...


class NativeExecutionOptions(ExecutionOptions):
    """Normalized native requests forecast against their own retained workload."""

    def memory_workload_identity(self) -> str:
        return generate_python_source(Assignment("environment", (
            RuntimeRef.running().manifest, SdkEnvironment.running(),
        )))


@dataclass(frozen=True)
class ThinCliExecutionOptions(NativeExecutionOptions):
    """Defer full CLI/detector import until execution inside the already-warm server."""

    def invoke(self) -> int:
        cli = import_module(f"{__package__}.cli")
        return cli.main(hard_exit_on_deadline=False)


@dataclass(frozen=True, kw_only=True)
class CapturedSourceRequest(HeavyRequest):
    """A request captures its declared reader roots before entering the queue."""

    reader_roots: tuple[Path, ...]

    def capture_inputs(self) -> SubmittedSourceCorpus:
        return SubmittedSourceCorpus.capture(self.reader_roots)


@dataclass(frozen=True, kw_only=True)
class AnalysisRequest(CapturedSourceRequest):
    """An analysis belongs to its resolved input root, independently of launch cwd."""

    scope: SubmittedAnalysisPathScope
    execution_options: ExecutionOptions

    @property
    def cancels_on_caller_exit(self) -> bool:
        return self.execution_options.mutates_workspace

    def invoke(self) -> int:
        with InstalledModule.with_virtual_env(self.virtual_env), self.scope.activated():
            if not self.cancels_on_caller_exit:
                return self.execution_options.invoke()
            with ExecutionCancelled.guard_caller(self.caller.is_alive):
                ExecutionCancelled.require_live_caller(action="execution")
                return self.execution_options.invoke()

    def memory_workload_identity(
        self, inputs: Callable[[], SubmittedInputReceipt],
    ) -> str | None:
        domain = self.execution_options.memory_workload_identity()
        if not domain:
            return None
        receipt = inputs()
        return self.admission_lane.workload_identity(
            domain,
            receipt.module_count,
            lambda: self._captured_memory_identity(domain, receipt),
        )

    def _captured_memory_identity(
        self, domain: str, inputs: SubmittedInputReceipt,
    ) -> str:
        """Fingerprint retained inputs from their receipt, without loading source bytes."""
        request_inputs = tuple(
            (item.name, getattr(self, item.name))
            for item in fields(self)
            if item.name not in ("operation", "caller")
        )
        digest = hashlib.sha256(b'nra-memory-workload-v2\0')
        digest.update(pickle.dumps(
            (domain, request_inputs, inputs),
            protocol=pickle.HIGHEST_PROTOCOL,
        ))
        return digest.hexdigest()

    @property
    def resource_directory(self) -> str:
        return str(self.scope.primary_analysis_root)

    @property
    def admission_lane(self) -> AdmissionLane:
        return self.execution_options.admission_lane


@dataclass(frozen=True, kw_only=True)
class DiffAnalysisRequest(AnalysisRequest):
    """A diff request retains its submitted Git identities, not just a ref spelling."""

    diff_inputs: SubmittedDiffInputs

    @property
    def admission_lane(self) -> AdmissionLane:
        return ResidentDiffLane()

    def invoke(self) -> int:
        with self.diff_inputs.activated():
            return super().invoke()


class AnalysisInvocation(ABC):
    """Parsed inputs supply the same root to execution and host admission."""

    argv: tuple[str, ...]

    @property
    def cache_root(self) -> Path:
        return self.path_scope.primary_analysis_root

    @property
    @abstractmethod
    def path_scope(self) -> AnalysisPathScope:
        """The selected analysis and reporting roles, resolved before enqueue."""
        raise NotImplementedError

    @property
    def analysis_roots(self) -> tuple[Path, ...]:
        """The complete resolved analysis scope, before report filtering."""
        return self.path_scope.analysis_roots

    @property
    def reader_roots(self) -> tuple[Path, ...]:
        """Repository readers beside primary and external context modules."""
        return tuple(dict.fromkeys((
            *self.analysis_roots,
            *self.path_scope.report_roots,
            *(DeclaredRoot.enclosing_repo_root(root) or root for root in self.analysis_roots),
        )))

    @property
    @abstractmethod
    def execution_options(self) -> ExecutionOptions:
        """The options already resolved by this invocation's declared owner."""
        raise NotImplementedError

    @property
    def request_owner(self) -> AnalysisInvocation:
        return self

    def create_request(self) -> AnalysisRequest:
        return AnalysisRequest(
            argv=self.argv,
            scope=SubmittedAnalysisPathScope.capture(self.path_scope),
            reader_roots=self.reader_roots,
            execution_options=self.execution_options,
        )

    @property
    def heavy_request(self) -> AnalysisRequest:
        return self.request_owner.create_request()


@dataclass(frozen=True, kw_only=True)
class ParsedAnalysisInvocation(AnalysisInvocation):
    """Parser output and its original argument vector belong to one invocation."""

    args: argparse.Namespace
    argv: tuple[str, ...]


@dataclass(frozen=True)
class HeavyAnswer:
    """What a request printed and returned."""

    exit_code: int
    stdout: str
    stderr: str

    @classmethod
    def capture(cls, run: Callable[[], int]) -> HeavyAnswer:
        """Capture the real CLI outcome once, in either a resident thread or forked worker."""
        if ContextStreamCapture.is_installed():
            with ContextStreamCapture.capture() as (out, err):
                try:
                    code = run()
                except ExecutionCancelled:
                    return cls.failed("cancelled")
                except SystemExit as exit:
                    code = ExitStatus.of(exit)
                except Exception:
                    traceback.print_exc()
                    code = 1
            return cls(code, out.getvalue(), err.getvalue())
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            try:
                code = run()
            except ExecutionCancelled:
                return cls.failed("cancelled")
            except SystemExit as exit:
                code = ExitStatus.of(exit)
            except Exception:
                traceback.print_exc()
                code = 1
        return cls(code, out.getvalue(), err.getvalue())

    @classmethod
    def failed(cls, reason: str) -> HeavyAnswer:
        """The answer for a job whose worker died before answering."""
        return cls(1, "", f"nra: the heavy-run worker failed: {reason}\n")

    @classmethod
    def of(cls, record: ExecutionRecord) -> HeavyAnswer:
        """The answer a completed record carries: `finalize_execution_record` puts it there."""
        summary = record.results_summary
        if summary is None:
            detail = f': {record.error}' if record.error else ''
            raise RuntimeError(
                f'Execution {record.execution_id} ended as {record.status} without a captured NRA exit{detail}'
            )
        return cls(**summary)

    def replay(self) -> int:
        """Print the answer as the run would have, and return its exit code."""
        sys.stdout.write(self.stdout)
        sys.stderr.write(self.stderr)
        sys.stdout.flush()
        sys.stderr.flush()
        return self.exit_code
