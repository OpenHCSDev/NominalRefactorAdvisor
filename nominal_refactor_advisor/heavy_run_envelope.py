"""Leaf-light request/answer wire envelope for heavy NRA invocations.

Kept strictly free of `analysis_scope`, `submission_inputs`, `installed_source`,
`ast_tools`, `query_index`, and `tree_sitter` so `heavy_run_client` and
`operation_receipts` can queue, poll, and recover operations without loading
compiler or parser modules.
"""

from __future__ import annotations

import functools
import hashlib
import io
import os
import sys
import traceback
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import AbstractContextManager, redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from functools import cache
from importlib import import_module
from pathlib import Path

from pycodify import Assignment, generate_python_source
from zmqruntime.messages import ExecutionRecord, ProcessIdentity

from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.exit_status import ExitStatus
from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    HeavyAuditLane,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.resident_store import (
    ExecutionCancelled,
    ContextStreamCapture,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef
from nominal_refactor_advisor.sdk_environment import SdkEnvironment, with_virtual_env


@dataclass(frozen=True)
class SubmittedInputReceipt:
    """Small derived status metadata; transitions do not rewrite source bytes."""

    roots: tuple[Path, ...]
    module_count: int
    source_bytes: int
    workload_digest: str = ""


class ActivatedCorpus(ABC):
    """Submitted consumer source corpus that can be journaled and activated in a worker."""

    @property
    @abstractmethod
    def receipt(self) -> SubmittedInputReceipt:
        raise NotImplementedError

    @abstractmethod
    def activated(self) -> AbstractContextManager[None]:
        raise NotImplementedError


class HeavyRequestOwner(ABC):
    """Nominal owner that can materialize its `HeavyRequest` on demand."""

    @property
    @abstractmethod
    def heavy_request(self) -> HeavyRequest:
        raise NotImplementedError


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


_DETECTOR_EXCLUDED_PREFIXES: tuple[str, ...] = (
    "cli.py",
    "codemod_",
    "heavy_run_",
    "mcp_",
    "operation_journal.py",
    "query_verbs/",
    "resident_",
    "runtime_",
    "sdk.py",
    "sdk_",
)
_TYPE_CHECKER_INCLUDED_PREFIXES: tuple[str, ...] = (
    "basedpyright",
    "fork_point_types.py",
    "mypy",
    "type_checker",
    "type_errors",
    "type_widening",
    "typeshed",
    "unresolved_names.py",
)
_UNIFICATION_INCLUDED_FILES: frozenset[str] = frozenset({
    "query_ast.py",
    "query_collector.py",
    "query_index.py",
    "query_records.py",
    "query_summary_cache.py",
    "refactor_frontier.py",
})


def _package_source_content_digest(
    *,
    excluded_prefixes: tuple[str, ...] = (),
    included_prefixes: tuple[str, ...] = (),
    included_files: frozenset[str] | None = None,
) -> str:
    """Content-addressed digest of selected package Python sources (independent of sys.prefix and mtime)."""
    package = ChildSearchPath.package_directory()
    digest = hashlib.sha256()
    for source in sorted(package.rglob("*.py")):
        rel = source.relative_to(package).as_posix()
        if included_files is not None and rel not in included_files:
            continue
        if included_prefixes and not rel.startswith(included_prefixes):
            continue
        if excluded_prefixes and rel.startswith(excluded_prefixes):
            continue
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(source.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()[:16]


@functools.lru_cache(maxsize=1)
def detector_suite_semantic_identity() -> str:
    """Content-addressed identity for structural detector/analysis caches across runtimes."""
    return _package_source_content_digest(excluded_prefixes=_DETECTOR_EXCLUDED_PREFIXES)


@functools.lru_cache(maxsize=1)
def type_checker_semantic_identity() -> str:
    """Content-addressed identity for fork-point type-checker baseline caches across runtimes."""
    return _package_source_content_digest(included_prefixes=_TYPE_CHECKER_INCLUDED_PREFIXES)


@functools.lru_cache(maxsize=1)
def unification_semantic_identity() -> str:
    """Content-addressed identity for horizontal unification caches across worktrees and runtimes."""
    return _package_source_content_digest(included_files=_UNIFICATION_INCLUDED_FILES)


class AdmittedInLane:
    """Default scheduling lane governing concurrency, channel isolation, and RAM reserve."""

    @property
    def admission_lane(self) -> AdmissionLane:
        return HeavyAuditLane()




def _env_positive_float(name: str) -> float | None:
    raw = os.environ.get(name, "").strip()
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
    queue_timeout_seconds: float | None = field(
        default_factory=lambda: _env_positive_float("NRA_QUEUE_TIMEOUT_SECONDS")
    )
    execution_timeout_seconds: float | None = field(
        default_factory=lambda: _env_positive_float("NRA_EXECUTION_TIMEOUT_SECONDS")
    )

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
    def capture_inputs(self) -> ActivatedCorpus:
        """Capture this request's declared consumer input domain before enqueueing."""
        raise NotImplementedError

    def memory_workload_identity(
        self, inputs: Callable[[], SubmittedInputReceipt],
    ) -> str | None:
        """Unsupported domains never load the retained receipt for admission."""
        return None

    def invoke(self) -> int:
        """Execute this request once inside its admitted worker."""
        with with_virtual_env(self.virtual_env):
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
    def message(cls, exit_code: int, text: str) -> HeavyAnswer:
        """A known client outcome with a diagnostic and no captured command output."""
        return cls(exit_code, "", text)

    @classmethod
    def failed(cls, reason: str) -> HeavyAnswer:
        """The answer for a job whose worker died before answering."""
        return cls.message(1, f"nra: the heavy-run worker failed: {reason}\n")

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
