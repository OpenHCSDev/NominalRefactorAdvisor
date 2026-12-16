"""Heavy NRA runs on one host batched into one warm server, served through ZMQRuntime.

#969 made a second heavy run (a scan, a diff gate, a codemod plan) wait for the first, then pay the
whole parse and analysis again in a new 1-3 GB process. Tristan, #nra 30924: "instead of doing
serial runs on a lock talk to each other and batch runs together"; 30952: reuse the OpenHCS
libraries for it. So a heavy run is a request to one execution server per host
(`zmqruntime.execution.ExecutionServer`), started by the first run that finds none and stopped by
ZMQRuntime's orphan rule once its starter is gone and no work is left. Each request travels as
Python source written by pycodify, the way OpenHCS sends its pipelines.

One slot for the host made a 4 s gate wait minutes behind other repositories' runs (pm-nra-zero,
#nra 31386); Tristan (#model 31403) asked for a slot per channel and more while memory allows. So
the server runs no job itself: `heavy_run_zygote` forks each admitted job from a warm,
single-threaded zygote, admits by repository and by free memory, and keeps recent `ResultReuse`
reports in the zygote so every forked worker inherits them copy-on-write.

A server running different NRA code (another checkout, an edited one) does not answer: ZMQRuntime
refuses a server whose code root differs, and the server itself refuses a request from code whose
files changed since it started. The caller then runs in its own process under `HeavyRun`.
"""

from __future__ import annotations

import fcntl
import gc
import hashlib
import logging
import os
import queue
import signal
import subprocess
import sys
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import Future
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from functools import partial, wraps
from importlib import import_module
from multiprocessing.connection import Connection
from pathlib import Path
from typing import ClassVar, Self

from zmqruntime.config import ZMQConfig
from zmqruntime.execution import ExecutionClient, ExecutionServer, ExecutionWaitResult
from zmqruntime.execution.responses import ExecutionSubmissionResponse
from zmqruntime.messages import (
    CancelRequest,
    CancelResponse,
    EndpointAudience,
    EndpointLaunch,
    EndpointLaunchMismatchError,
    ExecuteRequest,
    ExecuteResponse,
    ExecutionRecord,
    ExecutionStatus,
    ResponseType,
    TaskProgress,
)
from zmqruntime.runner import serve_forever

from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.heavy_run_messages import (
    AnalysisInvocation,
    HeavyAnswer,
    HeavyRequest,
    code_identity,
)
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining, CoordinatorLifetime
from nominal_refactor_advisor.heavy_run_progress import (
    HeavyRunProgress,
    ResidentQueuedProgress,
)
from nominal_refactor_advisor.heavy_run_reservations import HostMemory, ResidentDiffLane
from nominal_refactor_advisor.heavy_run_zygote import (
    InterruptJob,
    RunJob,
    StopZygote,
    Zygote,
    ZygoteCommand,
    ZygoteReply,
    ZygoteReplyTarget,
    start_zygote,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import HeavyOutcome, ReceiptJournal
from nominal_refactor_advisor.resident_analyzer import (
    ResidentAnalyzer,
    start_resident_analyzer,
)
from nominal_refactor_advisor.resident_store import (
    ExecutionArgv,
    ExecutionWorkingDirectory,
)
from nominal_refactor_advisor.result_reuse import ResultReuse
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

    @classmethod
    def lock_path(cls) -> Path:
        home = advisor_cache_layout.persistent_cache_home()
        home.mkdir(parents=True, exist_ok=True)
        return home / cls.lock_name

    @classmethod
    def holding(cls) -> bool:
        return cls._depth.get() > 0

    @classmethod
    @contextmanager
    def entered(cls) -> Iterator[None]:
        """Inside a heavy run already admitted: the server's worker, or the holder of `held`."""
        token = cls._depth.set(cls._depth.get() + 1)
        try:
            yield
        finally:
            cls._depth.reset(token)

    @classmethod
    @contextmanager
    def held(cls) -> Iterator[None]:
        """The host lock, for a heavy run no server admitted (`RunsHere`)."""
        if cls._depth.get() > 0:
            with cls.entered():
                yield
            return
        with cls.lock_path().open("a+", encoding="utf-8") as lock:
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


class OtherNraCode(RuntimeError):
    """The admitted request failed its code/zygote proof; it is never run a second time."""


def _run_in_this_process(request: HeavyRequest) -> HeavyAnswer:
    """Run `request` here, in a worker the zygote forked and admitted for it, as `nra` would in its
    directory, capturing what it prints. A run that raises answers as a process would: its
    traceback on stderr and exit code 1, so the caller prints the failure instead of running it a
    second time. Output a child process writes straight to file descriptors 1 and 2 is not
    captured."""

    saved_argv, saved_cwd = sys.argv, os.getcwd()
    sys.argv = ["nra", *request.argv]
    try:
        os.chdir(request.cwd)
        with HeavyRun.entered(), ReceiptJournal.default().read_inputs(request.operation).activated():
            return HeavyAnswer.capture(request.invoke)
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)


def _run_in_resident_process(request: HeavyRequest) -> HeavyAnswer:
    """Run `request` inside a worker thread of the shared resident analyzer with ContextVar isolation."""
    with (
        ExecutionWorkingDirectory.activated(request.cwd),
        ExecutionArgv.activated(request.argv),
        HeavyRun.entered(),
        ReceiptJournal.default().read_inputs(request.operation).activated(),
    ):
        return HeavyAnswer.capture(request.invoke)


@dataclass
class _WorkerBackend:
    """One child worker process (either the fork `Zygote` or the shared `ResidentAnalyzer`)."""

    name: str
    starter: Callable[[], tuple[int, Connection]]
    pid: int
    conn: Connection
    dead: bool = False

    def send(self, command: ZygoteCommand[HeavyRequest, HeavyAnswer]) -> bool:
        try:
            self.conn.send(command)
        except (BrokenPipeError, EOFError, OSError):
            return False
        return True

    def respawn(self) -> None:
        old_pid, old_conn = self.pid, self.conn
        try:
            old_conn.close()
        except OSError:
            pass
        try:
            os.waitpid(old_pid, os.WNOHANG)
        except ChildProcessError:
            pass
        self.pid, self.conn = self.starter()
        self.dead = False

    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None:
        logging.getLogger(__name__).error(
            "%s PID %d did not respond to InterruptJob(%s) within %.1fs; terminating it",
            self.name,
            self.pid,
            execution_id,
            timeout_seconds,
        )
        try:
            os.killpg(self.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        try:
            self.conn.close()
        except OSError:
            pass

    def reap_and_close(self) -> None:
        try:
            os.waitpid(self.pid, 0)
        except ChildProcessError:
            pass
        try:
            self.conn.close()
        except OSError:
            pass


class _WorkerTarget(ABC):
    """Execution target selected by `AdmissionLane.select_backend`."""

    def __init__(self, server: HeavyRunServer) -> None:
        self._server = server

    def _fail_exited_backend(self, backend: _WorkerBackend, execution_id: str) -> None:
        self._server._fail_waiting(
            execution_id,
            OtherNraCode(
                f"Cannot confirm cancellation: {backend.name} {backend.pid} exited"
            ),
        )

    @abstractmethod
    def dispatch(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None: ...

    @abstractmethod
    def interrupt(self, execution_id: str) -> None: ...

    @abstractmethod
    def on_job_completed(self, execution_id: str) -> None: ...

    @abstractmethod
    def on_backend_died(self, backend: _WorkerBackend) -> None: ...

    @abstractmethod
    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None: ...

    @abstractmethod
    def stop_all(self) -> None: ...

    @abstractmethod
    def reap_and_close_all(self) -> None: ...


class _ZygoteTarget(_WorkerTarget):
    """Single fork-zygote execution target (`HeavyAuditLane`, `CodemodFastLane`)."""

    def __init__(self, server: HeavyRunServer, backend: _WorkerBackend) -> None:
        super().__init__(server)
        self.backend = backend

    def dispatch(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None:
        self._server._send_job_to_backend(self.backend, self, job)

    def interrupt(self, execution_id: str) -> None:
        pid = self.backend.pid
        if not self._server._is_backend_in_flight(pid, execution_id):
            self._server._resolve_cancelled(execution_id)
            return
        if self.backend.dead or not self.backend.send(InterruptJob(execution_id)):
            self._fail_exited_backend(self.backend, execution_id)

    def on_job_completed(self, execution_id: str) -> None:
        return None

    def on_backend_died(self, backend: _WorkerBackend) -> None:
        return None

    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None:
        self.backend.terminate_wedged(execution_id, timeout_seconds)

    def stop_all(self) -> None:
        self.backend.send(StopZygote())

    def reap_and_close_all(self) -> None:
        self.backend.reap_and_close()


@dataclass
class _ResidentSlot:
    """One pre-forked single-threaded `ResidentAnalyzer` worker slot."""

    backend: _WorkerBackend
    _active_job_id: str = ""
    started_at: float = 0.0
    last_repository: str = ""

    @property
    def is_busy(self) -> bool:
        return bool(self._active_job_id)

    @property
    def is_idle(self) -> bool:
        return not self._active_job_id

    def owns(self, execution_id: str) -> bool:
        return self._active_job_id == execution_id

    def assign(self, execution_id: str, repository: str) -> None:
        self._active_job_id = execution_id
        self.started_at = time.monotonic()
        self.last_repository = repository

    def release(self) -> None:
        self._active_job_id = ""


class _ResidentPool(_WorkerTarget):
    """Pool of single-threaded `ResidentAnalyzer` workers with repo-affinity and explicit queueing."""

    second_slot_min_available_kib: ClassVar[int] = (
        ResidentDiffLane.min_reserve_kib + 1_048_576
    )

    def __init__(
        self,
        server: HeavyRunServer,
        backends: tuple[_WorkerBackend, ...],
    ) -> None:
        super().__init__(server)
        self._slots = tuple(_ResidentSlot(backend=b) for b in backends)
        self._pending: deque[RunJob[HeavyRequest, HeavyAnswer]] = deque()
        self._last_reported_ahead: dict[str, int] = {}

    def has_pending(self) -> bool:
        return bool(self._pending)

    def _active_count(self) -> int:
        return sum(1 for slot in self._slots if slot.is_busy)

    def _memory_permits_additional_worker(self) -> bool:
        try:
            return HostMemory.read().available_kib >= self.second_slot_min_available_kib
        except OSError:
            return True

    def _pick_idle_slot(self, repository: str) -> _ResidentSlot | None:
        active = self._active_count()
        if active >= 1 and not self._memory_permits_additional_worker():
            return None
        idle = [slot for slot in self._slots if slot.is_idle]
        if not idle:
            return None
        for slot in idle:
            if slot.last_repository == repository and not slot.backend.dead:
                return slot
        for slot in idle:
            if not slot.backend.dead:
                return slot
        return idle[0]

    def _start_on_slot(
        self, slot: _ResidentSlot, job: RunJob[HeavyRequest, HeavyAnswer]
    ) -> None:
        slot.assign(job.job_id, job.directory)
        self._last_reported_ahead.pop(job.job_id, None)
        if not self._server._send_job_to_backend(slot.backend, self, job):
            slot.release()

    def _publish_queue_positions(self) -> None:
        active = self._active_count()
        total = len(self._slots)
        for index, pending_job in enumerate(self._pending, start=1):
            if self._last_reported_ahead.get(pending_job.job_id) == index:
                continue
            self._last_reported_ahead[pending_job.job_id] = index
            self._server.job_progressed(
                pending_job.job_id,
                ResidentQueuedProgress(
                    ahead=index,
                    active_workers=active,
                    worker_count=total,
                ),
            )

    def dispatch(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None:
        slot = self._pick_idle_slot(job.directory)
        if slot is not None:
            self._start_on_slot(slot, job)
            return
        self._server._register_job_target(job.job_id, self)
        self._pending.append(job)
        self._publish_queue_positions()

    def drain(self) -> None:
        while self._pending:
            head = self._pending[0]
            if self._server._is_cancelled_or_done(head.job_id):
                self._pending.popleft()
                self._last_reported_ahead.pop(head.job_id, None)
                self._server._resolve_cancelled(head.job_id)
                continue
            slot = self._pick_idle_slot(head.directory)
            if slot is None:
                break
            self._pending.popleft()
            self._start_on_slot(slot, head)
        self._publish_queue_positions()

    def on_job_completed(self, execution_id: str) -> None:
        for slot in self._slots:
            if slot.owns(execution_id):
                slot.release()
                break
        self._last_reported_ahead.pop(execution_id, None)
        self.drain()

    def on_backend_died(self, backend: _WorkerBackend) -> None:
        for slot in self._slots:
            if slot.backend is backend:
                slot.release()
                break
        self.drain()

    def interrupt(self, execution_id: str) -> None:
        for idx, pending_job in enumerate(self._pending):
            if pending_job.job_id == execution_id:
                del self._pending[idx]
                self._last_reported_ahead.pop(execution_id, None)
                self._server._resolve_cancelled(execution_id)
                self._publish_queue_positions()
                return
        for slot in self._slots:
            if slot.owns(execution_id):
                if slot.backend.dead:
                    slot.release()
                    self._fail_exited_backend(slot.backend, execution_id)
                    self.drain()
                    return
                try:
                    os.kill(slot.backend.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    slot.release()
                    self._fail_exited_backend(slot.backend, execution_id)
                    self.drain()
                return
        self._server._resolve_cancelled(execution_id)

    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None:
        for slot in self._slots:
            if slot.owns(execution_id):
                slot.backend.terminate_wedged(execution_id, timeout_seconds)
                return

    def shed_pressure(self) -> None:
        for slot in self._slots:
            if not slot.backend.dead:
                try:
                    os.kill(slot.backend.pid, signal.SIGUSR2)
                except ProcessLookupError:
                    pass

    def cancel_newest_for_emergency(self) -> None:
        busy = [
            slot
            for slot in self._slots
            if slot.is_busy and not slot.backend.dead
        ]
        if not busy:
            return
        newest = max(busy, key=lambda slot: slot.started_at)
        try:
            os.kill(newest.backend.pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass

    def stop_all(self) -> None:
        while self._pending:
            pending_job = self._pending.popleft()
            self._server._fail_waiting(
                pending_job.job_id, OtherNraCode("heavy-run server is stopping")
            )
        for slot in self._slots:
            slot.backend.send(StopZygote())

    def reap_and_close_all(self) -> None:
        for slot in self._slots:
            slot.backend.reap_and_close()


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


class HeavyRunServer(ExecutionServer, ZygoteReplyTarget[HeavyAnswer]):
    """Hands each heavy request to its zygote, which runs it in a forked worker once admitted, and
    lingers `idle_seconds` after the last so a burst of gates shares one warm zygote.

    `queue_threads` threads take requests off ZMQRuntime's queue, each waiting for one answer, so
    as many jobs as admission allows run at once. The zygote keeps the newest `kept_reports` gate
    reports (`result_reuse`), so an identical gate is answered again instead of run again."""

    _server_type = "nra-heavy-run"
    idle_seconds: ClassVar[float] = 180.0
    interrupt_timeout_seconds: ClassVar[float] = 5.0
    kept_reports: ClassVar[int] = 4
    kept_baselines: ClassVar[int] = 8
    resident_kept_reports: ClassVar[int] = 16
    resident_kept_baselines: ClassVar[int] = 64
    resident_worker_count: ClassVar[int] = 2
    resident_watchdog_seconds: ClassVar[float] = 1.0
    queue_threads: ClassVar[int] = 8

    def __init__(self) -> None:
        self._lifetime = CoordinatorLifetime.running()
        code_identity()
        zygote_starter = partial(
            start_zygote, _run_in_this_process, HeavyAnswer.failed, self._warm_zygote
        )
        resident_starter = partial(
            start_resident_analyzer,
            _run_in_resident_process,
            HeavyAnswer.failed,
            self._warm_resident,
        )
        zygote_pid, zygote_conn = zygote_starter()
        self._zygote_backend = _WorkerBackend(
            Zygote.__name__, zygote_starter, zygote_pid, zygote_conn
        )
        resident_backends: list[_WorkerBackend] = []
        for idx in range(self.resident_worker_count):
            r_pid, r_conn = resident_starter()
            resident_backends.append(
                _WorkerBackend(
                    f"{ResidentAnalyzer.__name__}-{idx}",
                    resident_starter,
                    r_pid,
                    r_conn,
                )
            )
        self._resident_backends = tuple(resident_backends)
        self._zygote_target = _ZygoteTarget(self, self._zygote_backend)
        self._resident_pool = _ResidentPool(self, self._resident_backends)
        self._stopping = False
        self._stop_watchdog = threading.Event()
        super().__init__(config=HeavyRunConfig())
        self._last_finished = time.monotonic()
        self._answers: dict[str, HeavyAnswer] = {}
        self._waiting: dict[str, Future[HeavyAnswer]] = {}
        self._cancelled: set[str] = set()
        self._in_flight: dict[int, set[str]] = {
            self._zygote_backend.pid: set(),
            **{backend.pid: set() for backend in self._resident_backends},
        }
        self._job_targets: dict[str, _WorkerTarget] = {}
        self._commands: queue.Queue[Callable[[], bool]] = queue.Queue()
        self._sending = threading.RLock()
        self._cancel_lock = threading.RLock()
        self._queue_workers: list[threading.Thread] = []
        for backend, target in (
            (self._zygote_backend, self._zygote_target),
            *((b, self._resident_pool) for b in self._resident_backends),
        ):
            self._start_receiver_thread(backend, target)
        self._command_dispatcher = threading.Thread(
            target=self._dispatch_commands,
            daemon=True,
        )
        self._command_dispatcher.start()
        self._resident_watchdog = threading.Thread(
            target=self._resident_watchdog_loop,
            name="nra-resident-watchdog",
            daemon=True,
        )
        self._resident_watchdog.start()

    @property
    def zygote_backend(self) -> _WorkerTarget:
        return self._zygote_target

    @property
    def resident_backend(self) -> _WorkerTarget:
        return self._resident_pool

    def _start_receiver_thread(
        self, backend: _WorkerBackend, target: _WorkerTarget
    ) -> None:
        threading.Thread(
            target=self._receive_answers,
            args=(backend, target, backend.conn, backend.pid),
            daemon=True,
        ).start()

    def _respawn_backend_locked(
        self, backend: _WorkerBackend, target: _WorkerTarget
    ) -> None:
        """Replace a dead worker backend with a fresh warm one while holding `self._sending`."""
        backend.respawn()
        with self._cancel_lock:
            self._in_flight[backend.pid] = set()
        self._start_receiver_thread(backend, target)

    def _resident_watchdog_loop(self) -> None:
        """Monitor host memory outside single-threaded resident workers; shed or cancel on pressure."""
        while not self._stop_watchdog.wait(self.resident_watchdog_seconds):
            try:
                memory = HostMemory.read()
            except OSError:
                continue
            if memory.available_kib < memory.critical_floor_kib():
                self._resident_pool.shed_pressure()
            if memory.available_kib < memory.emergency_floor_kib():
                self._resident_pool.cancel_newest_for_emergency()
            elif (
                self._resident_pool.has_pending()
                and memory.available_kib >= _ResidentPool.second_slot_min_available_kib
            ):
                self._commands.put(self._dispatch_drain_resident)

    def _dispatch_commands(self) -> None:
        """Serialize writes to backends off the ZMQ control and queue-worker locks."""
        while True:
            action = self._commands.get()
            if not action():
                return

    def _is_cancelled_or_done(self, job_id: str) -> bool:
        with self._cancel_lock:
            waiting = self._waiting.get(job_id)
            return waiting is None or waiting.done() or job_id in self._cancelled

    def _is_backend_in_flight(self, pid: int, job_id: str) -> bool:
        with self._cancel_lock:
            return job_id in self._in_flight.get(pid, set())

    def _register_job_target(self, job_id: str, target: _WorkerTarget) -> None:
        with self._cancel_lock:
            self._job_targets[job_id] = target

    def _resolve_cancelled(self, execution_id: str) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(execution_id, None)
            self._job_targets.pop(execution_id, None)
        self._resolve_waiting(waiting, HeavyAnswer.failed("cancelled"))

    def _send_job_to_backend(
        self,
        backend: _WorkerBackend,
        target: _WorkerTarget,
        job: RunJob[HeavyRequest, HeavyAnswer],
    ) -> bool:
        if self._stopping:
            self._fail_waiting(job.job_id, OtherNraCode("heavy-run server is stopping"))
            return False
        if backend.dead:
            self._respawn_backend_locked(backend, target)
        pid = backend.pid
        with self._cancel_lock:
            self._in_flight.setdefault(pid, set()).add(job.job_id)
            self._job_targets[job.job_id] = target
        if not backend.send(job):
            with self._cancel_lock:
                self._in_flight.get(pid, set()).discard(job.job_id)
            self._respawn_backend_locked(backend, target)
            pid = backend.pid
            with self._cancel_lock:
                self._in_flight.setdefault(pid, set()).add(job.job_id)
            if not backend.send(job):
                with self._cancel_lock:
                    self._in_flight.get(pid, set()).discard(job.job_id)
                    self._job_targets.pop(job.job_id, None)
                self._fail_waiting(
                    job.job_id,
                    OtherNraCode(f"its {backend.name} (PID {pid}) exited"),
                )
                return False
        return True

    def _dispatch_run_job(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> bool:
        with self._cancel_lock:
            waiting = self._waiting.get(job.job_id)
            if waiting is None or waiting.done():
                return True
            if job.job_id in self._cancelled:
                self._waiting.pop(job.job_id, None)
                waiting.set_result(HeavyAnswer.failed("cancelled"))
                return True
        target: _WorkerTarget = job.admission_lane.select_backend(self)
        with self._sending:
            if self._stopping:
                self._fail_waiting(job.job_id, OtherNraCode("heavy-run server is stopping"))
                return False
            target.dispatch(job)
        return True

    def _dispatch_drain_resident(self) -> bool:
        with self._sending:
            if self._stopping:
                return False
            self._resident_pool.drain()
        return True

    def _dispatch_job_completed(self, target: _WorkerTarget, execution_id: str) -> bool:
        with self._sending:
            if self._stopping:
                return False
            target.on_job_completed(execution_id)
        return True

    def _dispatch_backend_died(
        self, target: _WorkerTarget, backend: _WorkerBackend
    ) -> bool:
        with self._sending:
            if self._stopping:
                return False
            target.on_backend_died(backend)
        return True

    @staticmethod
    def _resolve_waiting(
        waiting: Future[HeavyAnswer] | None,
        answer: HeavyAnswer,
    ) -> None:
        if waiting is not None and not waiting.done():
            waiting.set_result(answer)

    def _dispatch_interrupt_job(self, execution_id: str) -> bool:
        with self._sending:
            with self._cancel_lock:
                target = self._job_targets.get(execution_id)
            if target is None:
                self._resolve_cancelled(execution_id)
                return True
            target.interrupt(execution_id)
        return True

    def _dispatch_stop_backends(self) -> bool:
        with self._sending:
            self._zygote_target.stop_all()
            self._resident_pool.stop_all()
        return False

    def _fail_waiting(self, execution_id: str, exc: BaseException) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(execution_id, None)
            self._job_targets.pop(execution_id, None)
        if waiting is not None and not waiting.done():
            waiting.set_exception(exc)

    def _terminate_wedged_backend(self, execution_id: str) -> None:
        """Kill an unresponsive worker backend so `_receive_answers` unblocks waiters cleanly."""
        with self._cancel_lock:
            target = self._job_targets.get(execution_id, self._zygote_target)
        target.terminate_wedged(execution_id, self.interrupt_timeout_seconds)

    @classmethod
    def _warm_zygote(cls) -> None:
        """Warm the CLI imports and result reuse in the zygote once before it forks workers."""
        import_module(".cli", __package__)
        IssueDetector.registered_detector_types()
        ResultReuse.keep(reports=cls.kept_reports, baselines=cls.kept_baselines)
        gc.collect()
        gc.freeze()

    @classmethod
    def _warm_resident(cls) -> None:
        """Warm the CLI imports and expanded result reuse inside the shared resident analyzer."""
        import_module(".cli", __package__)
        IssueDetector.registered_detector_types()
        ResultReuse.keep(
            reports=cls.resident_kept_reports,
            baselines=cls.resident_kept_baselines,
        )
        gc.collect()

    def _start_queue_worker(self) -> None:
        self._queue_workers = [worker for worker in self._queue_workers if worker.is_alive()]
        for _ in range(self.queue_threads - len(self._queue_workers)):
            worker = threading.Thread(target=self._queue_worker, daemon=True)
            worker.start()
            self._queue_workers.append(worker)

    def _kill_worker_processes(self) -> int:
        """The worker backends own and reap their workers; `ExecutionServer.run_execution`'s
        finally block must not kill them when one job finishes."""
        return 0

    def _handle_cancel(self, message: dict[str, object]) -> dict[str, object]:
        # Record cancellation under `self._cancel_lock` (microseconds, zero I/O) before
        # running `super()._handle_cancel`, so `execute_task` cannot register after cancel
        # and no lock is ever held across blocking pipe writes or `waiting.result()`.
        execution_id = message.get("execution_id")
        if isinstance(execution_id, str) and execution_id in self.active_executions:
            with self._cancel_lock:
                self._cancelled.add(execution_id)
        response = super()._handle_cancel(message)
        if (
            response.get("status") == ResponseType.OK.value
            and isinstance(execution_id, str)
            and execution_id in self.active_executions
        ):
            record = self.active_executions[execution_id]
            operation = OperationIdentity.parse(record.subject_id)
            ReceiptJournal.default().change(operation, lambda receipt: receipt.reaped(record))
        return response

    def _interrupt_execution(self, execution_id: str) -> int:
        """Return only after queued removal or active-worker reaping is acknowledged."""
        with self._cancel_lock:
            self._cancelled.add(execution_id)
            self._answers.pop(execution_id, None)
            waiting = self._waiting.get(execution_id)
            if waiting is not None:
                self._commands.put(partial(self._dispatch_interrupt_job, execution_id))
        if waiting is not None:
            try:
                waiting.result(timeout=self.interrupt_timeout_seconds)
            except TimeoutError as exc:
                self._terminate_wedged_backend(execution_id)
                raise OtherNraCode(
                    f"Cannot confirm cancellation for {execution_id}: worker backend did not "
                    f"respond within {self.interrupt_timeout_seconds:.1f}s and was terminated"
                ) from exc
        # A not-yet-registered execution cannot register after cancellation:
        # execute_task checks `self._cancelled` and lifecycle under `self._cancel_lock`.
        record = self.active_executions[execution_id]
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.reaped(record))
        return int(waiting is not None)

    def stop(self) -> None:
        self._stopping = True
        self._stop_watchdog.set()
        super().stop()
        self._commands.put(self._dispatch_stop_backends)
        self._command_dispatcher.join(timeout=2.0)
        self._zygote_target.reap_and_close_all()
        self._resident_pool.reap_and_close_all()

    def _receive_answers(
        self,
        backend: _WorkerBackend,
        target: _WorkerTarget,
        conn: Connection,
        backend_pid: int,
    ) -> None:
        """Hand each answer a backend sends to the thread waiting for it; when a backend
        exits unexpectedly, fail only the jobs sent to that dead backend and mark it for
        respawn on the next request instead of permanently bricking the server."""

        try:
            while True:
                reply: ZygoteReply[HeavyAnswer] = conn.recv()
                if not isinstance(reply, ZygoteReply):
                    raise TypeError(f'Expected a zygote reply, got {type(reply).__name__}')
                reply.deliver(self)
        except (EOFError, OSError):
            gone = OtherNraCode(f"its {backend.name} (PID {backend_pid}) exited")
            to_fail: list[Future[HeavyAnswer]] = []
            with self._sending:
                if backend.conn is conn:
                    backend.dead = True
            with self._cancel_lock:
                dead_ids = self._in_flight.pop(backend_pid, set())
                for job_id in dead_ids:
                    self._job_targets.pop(job_id, None)
                    waiting = self._waiting.pop(job_id, None)
                    if waiting is not None:
                        to_fail.append(waiting)
            for waiting in to_fail:
                if not waiting.done():
                    waiting.set_exception(gone)
            self._commands.put(partial(self._dispatch_backend_died, target, backend))
            try:
                os.waitpid(backend_pid, os.WNOHANG)
            except ChildProcessError:
                pass

    def job_completed(self, job_id: str, answer: HeavyAnswer) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(job_id, None)
            target = self._job_targets.pop(job_id, None)
            for job_ids in self._in_flight.values():
                job_ids.discard(job_id)
        self._resolve_waiting(waiting, answer)
        if target is not None:
            self._commands.put(partial(self._dispatch_job_completed, target, job_id))

    def job_progressed(self, job_id: str, progress: HeavyRunProgress) -> None:
        record = self.active_executions.get(job_id)
        if record is None:
            return
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().progressed(operation, progress)
        self.send_progress_update(TaskProgress(
            execution_id=job_id,
            subject_id=record.subject_id,
            phase=progress.label,
            status=progress.description,
            percent=0.0,
            timestamp=time.time(),
            completed=0,
            total=0,
        ).to_dict())

    def _handle_execute(self, message: dict[str, object]) -> dict[str, object]:
        self._lifetime = self._lifetime.refreshed()
        try:
            self._lifetime.require_admission()
        except CoordinatorDraining as error:
            return ExecuteResponse(ResponseType.ERROR, error=str(error)).to_dict()
        request, error = self._validate_and_parse(message, ExecuteRequest)
        if error:
            return error
        operation = OperationIdentity.parse(request.subject_id)
        journal = ReceiptJournal.default()
        journal.change(operation, lambda receipt: receipt.submitted())
        response = super()._handle_execute(message)
        accepted = ExecutionSubmissionResponse.from_wire(response)
        execution_id = accepted.require_execution_id('Durable NRA admission')
        journal.change(operation, lambda receipt: receipt.admitted(execution_id))
        return response

    def _publish_terminal_record(self, record: ExecutionRecord) -> None:
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.completed(record))
        super()._publish_terminal_record(record)

    def execute_task(self, execution_id: str, request: ExecuteRequest) -> dict[str, object]:
        heavy = HeavyRequest.from_source(request.pipeline_code)
        admitted_receipt = ReceiptJournal.default().change(
            heavy.operation, lambda receipt: receipt.admitted(execution_id),
        )
        if heavy.code != code_identity():
            raise OtherNraCode(
                "it imported NRA code whose files have changed since it started; "
                "it answers when it next starts"
            )
        memory_identity = heavy.memory_workload_identity(
            lambda: admitted_receipt.inputs,
        )
        job: RunJob[HeavyRequest, HeavyAnswer] = RunJob(
            execution_id,
            heavy.resource_directory,
            heavy,
            memory_identity,
            heavy.admission_lane,
        )
        with self._cancel_lock:
            if (
                execution_id in self._cancelled
                or ExecutionStatus(self.active_executions[execution_id].status).is_terminal
            ):
                return {}
            answer: Future[HeavyAnswer] = Future()
            self._waiting[execution_id] = answer
            self._commands.put(partial(self._dispatch_run_job, job))
        try:
            resolved = answer.result()
        except BaseException:
            with self._cancel_lock:
                self._waiting.pop(execution_id, None)
            raise
        with self._cancel_lock:
            if (
                execution_id not in self._cancelled
                and not ExecutionStatus(self.active_executions[execution_id].status).is_terminal
            ):
                self._answers[execution_id] = resolved
        self._last_finished = time.monotonic()
        return {}

    def finalize_execution_record(self, record: ExecutionRecord) -> None:
        """Put the answer in the completed record, which is what the waiting client receives."""

        record.results_summary = asdict(self._answers.pop(record.execution_id))
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().change(operation, lambda receipt: receipt.reaped(record))

    def has_unfinished_work(self) -> bool:
        lingering = time.monotonic() - self._last_finished < self.idle_seconds
        return self._lifetime.keep_alive(
            active=super().has_unfinished_work() or not self.progress_queue.empty(),
            lingering=lingering,
        )

    def _stop_if_orphaned(self) -> None:
        self._lifetime = self._lifetime.refreshed()
        if not self.has_unfinished_work():
            self.request_shutdown()
            return
        super()._stop_if_orphaned()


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
            config.default_port, persistent=True, config=config,
            progress_callback=self._show_progress,
        )

    def _show_progress(self, data: dict[str, object]) -> None:
        progress = TaskProgress.from_dict(data)
        if progress.subject_id == self.request.operation.hex:
            print(f'nra: {progress.phase}: {progress.status}', file=sys.stderr, flush=True)

    @classmethod
    def for_operation(cls, request: HeavyRequest, *, code_root: Path) -> Self:
        """Observe its original endpoint; construction neither connects nor submits.

        code_root is the original server launch root, never an archive location.
        """
        return cls(request=request, endpoint_root=code_root)

    def launch(self) -> EndpointLaunch:
        return EndpointLaunch.by_this_process(
            str(self.endpoint_root), EndpointAudience.of_persistent(self.persistent),
        )

    def serialize_task(self, task: HeavyRequest, config: None) -> ExecuteRequest:
        return ExecuteRequest(subject_id=task.operation.hex, pipeline_code=task.source(), config_params={})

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
                    f"from {main.__module__} import {main.__name__}; {main.__name__}()",
                    "--launch", self.launch().to_argument(),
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

        # Admission and worker keys need this same manifest; read it before
        # creating a receipt or connecting to a server under another app's Python.
        _ = RuntimeRef.running().manifest
        CoordinatorLifetime.running().refreshed().require_admission()
        journal = ReceiptJournal.default()
        journal.prepare(request)
        print(f'nra: operation {request.operation.hex}; recover with nra operation {request.operation.hex}', file=sys.stderr, flush=True)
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
                "nra: connected to the host's heavy NRA server; submitting once "
                "(a slot per repository, more while memory allows)",
                file=sys.stderr,
                flush=True,
            )
            try:
                submitted = client.submit_execution(request)
                submission = ExecutionSubmissionResponse.from_wire(submitted)
                if not submission.accepted:
                    waited = ExecutionWaitResult.from_wire(submitted)
                    return HeavyOutcome.from_wait(waited, request, journal)
                execution_id = submission.require_execution_id("Execution submission")
                try:
                    with cls._sigterm_as_interrupt():
                        waited = ExecutionWaitResult.from_wire(client.wait_for_completion(execution_id))
                except KeyboardInterrupt:
                    return cls._cancel_on_interrupt(client, execution_id, request, journal)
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

    @classmethod
    def _cancel_on_interrupt(
        cls,
        client: HeavyRunClient,
        execution_id: str,
        request: HeavyRequest,
        journal: ReceiptJournal,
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
                CancelResponse.from_dict(
                    client._send_control_request(
                        CancelRequest(execution_id=execution_id).to_dict(),
                        timeout_ms=cls.cancel_timeout_ms,
                    )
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
class RunsHere(HeavyOutcome):
    """No server of this code answered. The run executes in this process, queued behind any other
    heavy run, and says so: a server that silently failed would put every concurrent gate back
    in its own 1-3 GB process."""

    reason: str
    request: HeavyRequest

    def result(self, own: Callable[[], int]) -> int:
        CoordinatorLifetime.running().refreshed().require_admission()
        print(f"nra: {self.reason}; running in this process instead", file=sys.stderr, flush=True)
        journal = ReceiptJournal.default()
        journal.change(self.request.operation, lambda receipt: receipt.submitted())
        with HeavyRun.held(), journal.read_inputs(self.request.operation).activated():
            answer = HeavyAnswer.capture(own)
        journal.change(self.request.operation, lambda receipt: receipt.local_completed(answer))
        return answer.replay()


def heavy_run[Invocation: AnalysisInvocation](
    run: Callable[[Invocation], int],
) -> Callable[[Invocation], int]:
    """Run an entry point through the host server with its owner's declared input scope."""

    @wraps(run)
    def heavy(invocation: Invocation) -> int:
        if HeavyRun.holding():
            return run(invocation)
        return HeavyRunClient.outcome(invocation.heavy_request).result(lambda: run(invocation))

    return heavy


def main() -> None:
    """The server process. It is started as `-c "from ... import main; main()"`, never as
    `-m`: under `-m` this module would run as `__main__` beside its imported copy, with a second
    `HeavyRun` whose lock the requests it runs cannot see, and it would hand them to itself."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    launch = EndpointLaunch.from_argument(sys.argv[sys.argv.index("--launch") + 1])
    serve_forever(HeavyRunServer().launched_by(launch))
