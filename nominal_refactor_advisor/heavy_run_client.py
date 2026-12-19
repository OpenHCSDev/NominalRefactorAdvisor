"""Thin client and host lock for submitting heavy NRA runs to `HeavyRunServer`.

Kept separate from `heavy_run_server.py` so client processes (`nra --diff-base`,
`nra codemod`, `nra operation`, `nra sdk`) connect and submit over ZMQ without
importing the server's detector registry, zygote, or resident analyzer.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import fcntl
from functools import wraps
import hashlib
import os
import pwd
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
from typing import ClassVar, Self

from zmqruntime.config import ZMQConfig
from zmqruntime.execution import ExecutionClient, ExecutionWaitResult
from zmqruntime.execution.responses import ExecutionSubmissionResponse
from zmqruntime.messages import (
    CancelRequest,
    CancelResponse,
    ControlErrorResponse,
    EndpointAudience,
    EndpointLaunch,
    EndpointLaunchMismatchError,
    ExecuteRequest,
    ExecuteResponse,
    MessageFields,
    ProcessIdentity,
    ResponseType,
    TaskProgress,
)

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.deadline import (
    ScanDeadlineExceeded,
    resume_active_scan_deadline_from_queue,
    suspend_active_scan_deadline_for_queue,
)
from nominal_refactor_advisor.heavy_run_progress import QueuedProgress
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorLifetime
from nominal_refactor_advisor.heavy_run_envelope import (
    HeavyAnswer,
    HeavyRequest,
    HeavyRequestOwner,
    code_identity,
)
from nominal_refactor_advisor.heavy_run_memory_cost import (
    HeavyJobMemoryCost,
    WorkloadMemoryCost,
    repository_of,
)
from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    HostMemoryReservations,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_journal import (
    HeavyOutcome,
    OperationJournal,
    SubmittedInputReceipt,
)
from nominal_refactor_advisor.runtime_layout import RuntimeRef


class HeavyRun:
    """The host-wide lock a heavy run holds while it works, in its own process when no server
    admitted it.

    Each heavy run holds 1-3 GB; several agents starting them at once filled a 16 GB host and got
    other sessions' work killed (Tristan, #nra 30879). A run already holding the lock re-enters it
    (a plan that scans), and children it forks share its descriptor. A child that execs a new NRA
    process does not: the lock file is opened close-on-exec, so a heavy run that starts another
    heavy `nra` and waits for it would wait forever. No heavy run does today (nra-forge, #nra
    30923, checked every spawn)."""

    lock_name: ClassVar[str] = "heavy-run.lock"
    _depth: ClassVar[ContextVar[int]] = ContextVar("nra_heavy_run_depth", default=0)
    """Heavy runs this thread/process is inside: a heavy entry point called within one runs inline."""
    _operation: ClassVar[ContextVar[OperationIdentity | None]] = ContextVar(
        "nra_heavy_run_operation",
        default=None,
    )

    @classmethod
    def lock_path(cls, lock_name: str = lock_name) -> Path:
        explicit_cache_home = os.environ.get(advisor_cache_layout.environment_cache_home_name)
        if explicit_cache_home:
            home = Path(explicit_cache_home)
        else:
            home = (
                Path(pwd.getpwuid(os.getuid()).pw_dir)
                / ".cache"
                / advisor_cache_layout.application_cache_dir_name
            )
        home.mkdir(parents=True, exist_ok=True)
        return home / lock_name

    @classmethod
    def holding(cls) -> bool:
        return cls._depth.get() > 0

    @classmethod
    def active_operation(cls) -> OperationIdentity | None:
        return cls._operation.get()

    @classmethod
    @contextmanager
    def entered(cls, *, operation: OperationIdentity | None = None) -> Iterator[None]:
        """Inside a heavy run already admitted: the server's worker, or the holder of `held`."""
        token = cls._depth.set(cls._depth.get() + 1)
        op_token = cls._operation.set(operation) if operation is not None else None
        try:
            yield
        finally:
            if op_token is not None:
                cls._operation.reset(op_token)
            cls._depth.reset(token)

    @classmethod
    @contextmanager
    def held(cls, lock_name: str = lock_name) -> Iterator[None]:
        """The host lock for `lock_name`, for a heavy run no server admitted (`RunsHere`)."""
        if cls._depth.get() > 0:
            with cls.entered():
                yield
            return
        with cls.lock_path(lock_name).open("a+", encoding="utf-8") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                lock.seek(0)
                print(
                    f"nra: queued behind the heavy NRA run held by PID {lock.read().strip() or '?'} "
                    "(one heavy run per host)",
                    file=sys.stderr,
                    flush=True,
                )
                fcntl.flock(lock, fcntl.LOCK_EX)
            lock.seek(0)
            lock.truncate()
            lock.write(str(os.getpid()))
            lock.flush()
            with cls.entered():
                yield


@dataclass(frozen=True)
class HeavyRunConfig(ZMQConfig):
    """The server's address, one per code/environment and cache home, apart from OpenHCS's.

    Its sockets live in the user's OS runtime directory (`/run/user/<uid>` when writable,
    else `$XDG_RUNTIME_DIR`, else the temporary directory), in a directory named for the cache
    home and loaded runtime. Preferring `/run/user/<uid>` prevents ad-hoc `$XDG_RUNTIME_DIR`
    overrides from spawning duplicate heavy-run servers and zygotes on one host. Not under the
    cache home: a Unix socket path holds at most 107 bytes, and a cache home a user chooses can
    be longer, which killed the server at startup (nra-forge, #nra 31189); and the cache sweep
    evicts directories there, which removed a live server's sockets."""

    app_name: str = "nra"
    code: str = field(default_factory=code_identity)

    @staticmethod
    def _runtime_socket_base() -> Path:
        uid_runtime = Path(f"/run/user/{os.getuid()}")
        if uid_runtime.is_dir() and os.access(uid_runtime, os.W_OK | os.X_OK):
            return uid_runtime
        return Path(os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())

    def socket_root(self) -> Path:
        cache_home = str(advisor_cache_layout.persistent_cache_home().resolve())
        digest = hashlib.sha256(f"{cache_home}:{self.code}".encode()).hexdigest()[:12]
        return self._runtime_socket_base() / f"nra-heavy-run-{digest}"


@dataclass(eq=False)
class HeavyRunClient(ExecutionClient[HeavyRequest, None]):
    """A heavy run's side: start the host's server when none runs, submit, wait for the answer."""

    request: HeavyRequest
    endpoint_root: Path = field(default_factory=lambda: Path(HeavyRunClient.code_root()))
    connect_seconds: ClassVar[float] = 60.0
    cancel_timeout_ms: ClassVar[int] = 10_000

    def __post_init__(self) -> None:
        config = HeavyRunConfig(code=self.request.code)
        super().__init__(
            config.default_port,
            persistent=True,
            config=config,
            progress_callback=self._show_progress,
        )

    def _show_progress(self, data: dict[str, object]) -> None:
        progress = TaskProgress.from_dict(data)
        if progress.subject_id == self.request.operation.hex:
            if progress.phase == QueuedProgress.label:
                suspend_active_scan_deadline_for_queue()
            else:
                resume_active_scan_deadline_from_queue()
            print(f"nra: {progress.phase}: {progress.status}", file=sys.stderr, flush=True)

    @classmethod
    def for_operation(cls, request: HeavyRequest, *, code_root: Path) -> Self:
        """Observe its original endpoint; construction neither connects nor submits.

        code_root is the original server launch root, never an archive location.
        """
        return cls(request=request, endpoint_root=code_root)

    def launch(self) -> EndpointLaunch:
        return EndpointLaunch.by_this_process(
            str(self.endpoint_root),
            EndpointAudience.of_persistent(self.persistent),
        )

    def serialize_task(self, task: HeavyRequest, config: None) -> ExecuteRequest:
        return ExecuteRequest(
            subject_id=task.operation.hex,
            pipeline_code=task.source(),
            config_params={},
        )

    def send_data(self, data: object) -> None:
        """Heavy runs travel on the control channel only."""

    @staticmethod
    def log_path() -> Path:
        """The server's log: a file in the cache home, which the sweep never removes."""
        return HeavyRun.lock_path().with_name("heavy-run-server.log")

    def _spawn_server_process(self) -> subprocess.Popen[bytes]:
        log_path = self.log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("ab") as output:
            return subprocess.Popen(
                ChildSearchPath.this_package().isolated_argv(
                    "from nominal_refactor_advisor.heavy_run_server import main; main()",
                    "--launch",
                    self.launch().to_argument(),
                ),
                stdin=subprocess.DEVNULL,
                stdout=output,
                stderr=subprocess.STDOUT,
                cwd=str(log_path.parent),
                env=ChildSearchPath.this_package().environment(),
                start_new_session=True,
            )

    @classmethod
    def outcome(cls, request: HeavyRequest) -> HeavyOutcome:
        """Use local execution only when connection failed before submission.

        A failed or disconnected admitted execution never becomes a second local run.
        """

        CoordinatorLifetime.running().refreshed().require_admission()
        journal = OperationJournal.default()
        journal.prepare(request)
        print(
            f"nra: operation {request.operation.hex}; recover with nra operation {request.operation.hex}",
            file=sys.stderr,
            flush=True,
        )
        runtime = RuntimeRef.running()
        manifest = runtime.manifest
        package_root = Path(__file__).resolve().parent
        if not package_root.is_relative_to(runtime.root.resolve()):
            return RunsHere(
                f"running source checkout {package_root.parent} instead of installed runtime "
                f"{runtime.root} (revision {manifest.revision[:12]})",
                request,
            )
        client = cls(request=request)
        try:
            try:
                connected = client.connect(timeout=cls.connect_seconds)
            except EndpointLaunchMismatchError as refusal:
                return RunsHere(f"the host's heavy NRA server runs other NRA code: {refusal}", request)
            except OSError as error:
                return RunsHere(f"the host's heavy NRA server socket failed ({error})", request)
            if not connected:
                return RunsHere(f"the host's heavy NRA server did not start; see {cls.log_path()}", request)
            print(
                f"nra: connected to the host's heavy NRA server (revision {manifest.revision[:12]}); "
                "submitting once (a slot per repository, more while memory allows)",
                file=sys.stderr,
                flush=True,
            )
            try:
                execution_id: str | None = None
                try:
                    with cls._sigterm_as_interrupt():
                        suspend_active_scan_deadline_for_queue()
                        submitted = client.submit_execution(request)
                        submission = ExecutionSubmissionResponse.from_wire(submitted)
                        if not submission.accepted:
                            waited = ExecutionWaitResult.from_wire(submitted)
                            return HeavyOutcome.from_wait(waited, request, journal)
                        execution_id = submission.require_execution_id("Execution submission")
                        waited = ExecutionWaitResult.from_wire(client.wait_for_completion(execution_id))
                except KeyboardInterrupt:
                    if execution_id is None:
                        raise
                    return cls._cancel_on_interrupt(client, execution_id, request, journal)
                except ScanDeadlineExceeded:
                    if execution_id is not None:
                        cls._cancel_on_interrupt(client, execution_id, request, journal)
                    raise
                finally:
                    resume_active_scan_deadline_from_queue()
                return HeavyOutcome.from_wait(waited, request, journal)
            except OSError as error:
                return RunsHere(f"the host's heavy NRA server socket failed ({error})", request)
        finally:
            client.disconnect()

    @staticmethod
    @contextmanager
    def _sigterm_as_interrupt() -> Iterator[None]:
        if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "SIGTERM"):
            yield
            return
        previous = signal.getsignal(signal.SIGTERM)

        def _on_sigterm(_signum: int, _frame: object) -> None:
            raise KeyboardInterrupt()

        signal.signal(signal.SIGTERM, _on_sigterm)
        try:
            yield
        finally:
            signal.signal(signal.SIGTERM, previous)

    def cancel_execution_reply(
        self,
        execution_id: str,
        *,
        timeout_ms: int,
    ) -> CancelResponse:
        """Send one cancel control request and decode every declared server reply shape."""
        raw = self._send_control_request(
            CancelRequest(execution_id=execution_id).to_dict(),
            timeout_ms=timeout_ms,
        )
        if raw.get(MessageFields.TYPE) == ControlErrorResponse.wire_type:
            error = ControlErrorResponse.from_dict(raw)
            return CancelResponse(
                status=error.status,
                workers_killed=0,
                error=error.message,
            )
        if "execution_id" in raw and "workers_killed" not in raw:
            reply = ExecuteResponse.from_dict(raw)
            return CancelResponse(
                status=reply.status,
                workers_killed=0,
                message=reply.message,
                error=reply.error,
            )
        return CancelResponse.from_dict(raw)

    @classmethod
    def _cancel_on_interrupt(
        cls,
        client: HeavyRunClient,
        execution_id: str,
        request: HeavyRequest,
        journal: OperationJournal,
    ) -> HeavyOutcome:
        """Cancel the admitted execution on the server so worker + slot + memory are reaped."""
        on_main = threading.current_thread() is threading.main_thread()
        prev_int = signal.getsignal(signal.SIGINT) if on_main else None
        prev_term = (
            signal.getsignal(signal.SIGTERM)
            if on_main and hasattr(signal, "SIGTERM")
            else None
        )
        if on_main:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, signal.SIG_IGN)
        try:
            try:
                response = client.cancel_execution_reply(
                    execution_id,
                    timeout_ms=cls.cancel_timeout_ms,
                )
                if response.status is not ResponseType.OK:
                    detail = response.error or response.message or response.status.value
                    print(
                        f"nra: cancel request for execution {execution_id} returned "
                        f"{response.status.value}: {detail}",
                        file=sys.stderr,
                        flush=True,
                    )
            except Exception as error:
                print(
                    f"nra: cancel request for execution {execution_id} failed: {error}",
                    file=sys.stderr,
                    flush=True,
                )
            return journal.read(request.operation).interrupted_wait(execution_id)
        finally:
            if on_main and prev_int is not None:
                signal.signal(signal.SIGINT, prev_int)
            if on_main and prev_term is not None and hasattr(signal, "SIGTERM"):
                signal.signal(signal.SIGTERM, prev_term)


@dataclass(frozen=True)
class _LocalAdmissionLease:
    """Host memory-ledger reservation held by a local `RunsHere` process (`--from` or fallback).

    Uses the same `HostMemoryReservations` owner as `HeavyRunServer` so local `--from` audits
    wait for busy repos or host memory pressure and publish their own lease so admitted server
    workers do not overlap them.
    """

    reservations: HostMemoryReservations
    execution_id: str
    repository: str
    directory: str
    lane: AdmissionLane
    forecast_kib: int
    poll_seconds: ClassVar[float] = 0.5

    @classmethod
    def for_request(
        cls,
        request: HeavyRequest,
        receipt_inputs: SubmittedInputReceipt,
        reservations: HostMemoryReservations,
    ) -> _LocalAdmissionLease:
        directory = request.resource_directory
        repository = repository_of(directory)
        lane = request.admission_lane
        memory_identity = request.memory_workload_identity(lambda: receipt_inputs)
        memory_cost: HeavyJobMemoryCost = (
            WorkloadMemoryCost.for_workload(
                repository,
                memory_identity,
                lane=lane,
                module_count=receipt_inputs.module_count,
            )
            if memory_identity
            else HeavyJobMemoryCost.at(repository)
        )
        return cls(
            reservations=reservations,
            execution_id=request.operation.hex,
            repository=repository,
            directory=directory,
            lane=lane,
            forecast_kib=memory_cost.forecast_kib(0),
        )

    @contextmanager
    def held(self) -> Iterator[None]:
        announced = False
        suspend_active_scan_deadline_for_queue()
        try:
            while not self.reservations.claim(
                self.execution_id,
                self.repository,
                self.forecast_kib,
                lane=self.lane,
                directory=self.directory,
            ):
                if not announced:
                    print(
                        f"nra: waiting for host admission slot ({self.lane.local_lock_name}, "
                        f"repo {self.repository}); running in this process once admitted",
                        file=sys.stderr,
                        flush=True,
                    )
                    announced = True
                time.sleep(self.poll_seconds)
        finally:
            resume_active_scan_deadline_from_queue()
        owner = ProcessIdentity.current()
        try:
            yield
        finally:
            self.reservations.release(self.execution_id, owner)


@dataclass(frozen=True)
class RunsHere(HeavyOutcome):
    """No server of this code answered. The run executes in this process, queued behind any other
    heavy run through the shared host memory reservation ledger, and says so: a server that
    silently failed would put every concurrent gate back in its own 1-3 GB process."""

    reason: str
    request: HeavyRequest

    def result(self, own: Callable[[], int]) -> int:
        CoordinatorLifetime.running().refreshed().require_admission()
        print(f"nra: {self.reason}; running in this process instead", file=sys.stderr, flush=True)
        journal = OperationJournal.default()
        with HeavyRunClient._sigterm_as_interrupt(), ExitStack() as admission:
            try:
                waiting = journal.change(self.request.operation, lambda receipt: receipt.local_waiting())
                lease = _LocalAdmissionLease.for_request(
                    self.request,
                    waiting.inputs,
                    HostMemoryReservations.here(),
                )
                admission.enter_context(lease.held())
                admission.enter_context(HeavyRun.held(self.request.admission_lane.local_lock_name))
            except KeyboardInterrupt:
                cancelled = journal.change(self.request.operation, lambda receipt: receipt.local_cancelled())
                return cancelled.answer().replay()
            journal.change(self.request.operation, lambda receipt: receipt.local_started())
            with journal.read_activated_inputs(self.request.operation).activated():
                answer = HeavyAnswer.capture(own)
            journal.change(self.request.operation, lambda receipt: receipt.local_completed(answer))
            return answer.replay()


def heavy_run[Invocation: HeavyRequestOwner](
    run: Callable[[Invocation], int],
) -> Callable[[Invocation], int]:
    """Run an entry point through the host server with its owner's declared input scope."""

    @wraps(run)
    def heavy(invocation: Invocation) -> int:
        if HeavyRun.holding():
            return run(invocation)
        return HeavyRunClient.outcome(invocation.heavy_request).result(lambda: run(invocation))

    return heavy
