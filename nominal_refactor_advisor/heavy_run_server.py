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

import gc
import logging
import os
import queue
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import asdict, dataclass
from functools import partial
from importlib import import_module
from multiprocessing.connection import Connection
from typing import ClassVar

from zmqruntime.execution import ExecutionServer
from zmqruntime.execution.responses import ExecutionSubmissionResponse
from zmqruntime.messages import (
    EndpointLaunch,
    ExecuteRequest,
    ExecuteResponse,
    ExecutionRecord,
    ExecutionStatus,
    ProcessIdentity,
    ResponseType,
    TaskProgress,
)
from zmqruntime.runner import serve_forever

from nominal_refactor_advisor.ast_tools import release_process_heap_pages
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.heavy_run_client import HeavyRun, HeavyRunConfig
from nominal_refactor_advisor.heavy_run_envelope import (
    detector_suite_semantic_identity,
    type_checker_semantic_identity,
    unification_semantic_identity,
)
from nominal_refactor_advisor.heavy_run_messages import (
    HeavyAnswer,
    HeavyRequest,
    code_identity,
)
from nominal_refactor_advisor.heavy_run_lifetime import CoordinatorDraining, CoordinatorLifetime
from nominal_refactor_advisor.heavy_run_progress import (
    HeavyRunProgress,
    ResidentAdmissionUnavailableBlocker,
    ResidentBudgetMemoryBlocker,
    ResidentQueueBlocker,
    ResidentQueuedProgress,
    ResidentReserveMemoryBlocker,
    ResidentSecondSlotMemoryBlocker,
    ResidentSlotHolder,
    ResidentSlotsBusyBlocker,
)
from nominal_refactor_advisor.heavy_run_memory_cost import HeavyJobMemoryCost
from nominal_refactor_advisor.heavy_run_reservations import HostMemory, HostMemoryReservations, ResidentDiffLane
from nominal_refactor_advisor.worker_plan import ProcessTreeMemory
from nominal_refactor_advisor.heavy_run_zygote import (
    InterruptJob,
    RunJob,
    StopZygote,
    Zygote,
    ZygoteCommand,
    ZygoteReply,
    ZygoteReplyTarget,
    _FORK_RESIDENT_OP,
    _REAP_RESIDENT_OP,
    _STILL_RUNNING_CODE,
    run_zygote,
)
from nominal_refactor_advisor.operation_identity import OperationIdentity
from nominal_refactor_advisor.operation_receipts import ReceiptJournal
from nominal_refactor_advisor.resident_analyzer import (
    ResidentAnalyzer,
    run_resident_analyzer,
)
from nominal_refactor_advisor.resident_store import (
    ExecutionArgv,
    ExecutionCancelled,
    ExecutionWorkingDirectory,
)
from nominal_refactor_advisor.result_reuse import ResultReuse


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
        with HeavyRun.entered(operation=request.operation), ReceiptJournal.default().read_inputs(request.operation).activated():
            return HeavyAnswer.capture(request.invoke)
    finally:
        sys.argv = saved_argv
        os.chdir(saved_cwd)


def _run_in_resident_process(request: HeavyRequest) -> HeavyAnswer:
    """Run `request` inside a worker thread of the shared resident analyzer with ContextVar isolation."""
    with (
        ExecutionWorkingDirectory.activated(request.cwd),
        ExecutionArgv.activated(request.argv),
        HeavyRun.entered(operation=request.operation),
        ReceiptJournal.default().read_inputs(request.operation).activated(),
    ):
        return HeavyAnswer.capture(request.invoke)


def _serve_forked_resident_fd(fd: int) -> None:
    """Entry point for a `ResidentAnalyzer` forked directly from the pre-warmed `Zygote`."""
    run_resident_analyzer(
        Connection(fd),
        _run_in_resident_process,
        HeavyAnswer.failed,
        HeavyRunServer._warm_forked_resident,
    )


def _serve_zygote_fd(fd: int, spawn_fd: int = -1) -> None:
    """Entry point for a spawned single-threaded `Zygote` worker process."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    spawn_channel = socket.socket(fileno=spawn_fd) if spawn_fd >= 0 else None
    run_zygote(
        Connection(fd),
        _run_in_this_process,
        HeavyAnswer.failed,
        HeavyRunServer._warm_zygote,
        spawn_channel=spawn_channel,
        spawn_resident=_serve_forked_resident_fd if spawn_channel is not None else None,
    )


def _serve_resident_fd(fd: int) -> None:
    """Entry point for a spawned single-threaded `ResidentAnalyzer` worker process."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    run_resident_analyzer(
        Connection(fd),
        _run_in_resident_process,
        HeavyAnswer.failed,
        HeavyRunServer._warm_resident,
    )


type _WorkerProcess = subprocess.Popen[bytes] | _ForkedResidentProcess


class _ZygoteForkChannel:
    """Thread-safe `SCM_RIGHTS` control socket asking the pre-warmed `Zygote` to fork residents."""

    def __init__(self, sock: socket.socket) -> None:
        self._sock = sock
        self._lock = threading.Lock()
        self._closed = False

    def _recv_exact(self, size: int) -> bytes:
        chunks = bytearray()
        while len(chunks) < size:
            chunk = self._sock.recv(size - len(chunks))
            if not chunk:
                raise EOFError("zygote fork channel closed")
            chunks.extend(chunk)
        return bytes(chunks)

    def fork_resident(self) -> tuple[_ForkedResidentProcess, Connection]:
        server_sock, worker_sock = socket.socketpair()
        server_fd = server_sock.detach()
        worker_fd = worker_sock.detach()
        try:
            with self._lock:
                if self._closed:
                    raise OSError("zygote fork channel is closed")
                socket.send_fds(self._sock, [_FORK_RESIDENT_OP], [worker_fd])
                (pid,) = struct.unpack("!i", self._recv_exact(4))
                if pid <= 0:
                    raise OSError(f"zygote refused resident fork (status {pid})")
        except BaseException:
            os.close(server_fd)
            raise
        finally:
            os.close(worker_fd)
        return _ForkedResidentProcess(pid, self), Connection(server_fd)

    def poll_pid(self, pid: int) -> int | None:
        with self._lock:
            if self._closed:
                return 0
            try:
                self._sock.sendall(_REAP_RESIDENT_OP + struct.pack("!i", pid))
                (code,) = struct.unpack("!i", self._recv_exact(4))
            except (EOFError, OSError):
                self._closed = True
                return 0
        return None if code == _STILL_RUNNING_CODE else code

    def close(self) -> None:
        with self._lock:
            self._closed = True
            try:
                self._sock.close()
            except OSError:
                pass


class _ForkedResidentProcess:
    """Process handle for a `ResidentAnalyzer` forked from the pre-warmed `Zygote`."""

    def __init__(self, pid: int, channel: _ZygoteForkChannel) -> None:
        self.pid = pid
        self._channel = channel
        self.returncode: int | None = None

    def poll(self) -> int | None:
        if self.returncode is not None:
            return self.returncode
        code = self._channel.poll_pid(self.pid)
        if code is not None:
            self.returncode = code
        return self.returncode

    def wait(self, timeout: float | None = None) -> int:
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            code = self.poll()
            if code is not None:
                return code
            if deadline is not None and time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"ResidentAnalyzer({self.pid})", timeout or 0.0)
            time.sleep(0.01)


def _spawn_zygote_process() -> tuple[subprocess.Popen[bytes], Connection, _ZygoteForkChannel]:
    """Spawn the single pre-warmed `Zygote` with both job and resident-fork channels."""
    server_sock, worker_sock = socket.socketpair()
    spawn_parent_sock, spawn_child_sock = socket.socketpair()
    server_fd = server_sock.detach()
    worker_fd = worker_sock.detach()
    spawn_child_fd = spawn_child_sock.detach()
    worker_signals = {signal.SIGUSR1, signal.SIGUSR2}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, worker_signals)
    try:
        proc = subprocess.Popen(
            ChildSearchPath.this_package().isolated_argv(
                f"from nominal_refactor_advisor.heavy_run_server import _serve_zygote_fd; "
                f"_serve_zygote_fd({worker_fd}, {spawn_child_fd})",
            ),
            stdin=subprocess.DEVNULL,
            pass_fds=(worker_fd, spawn_child_fd),
            close_fds=True,
            env=ChildSearchPath.this_package().environment(),
            start_new_session=True,
        )
    except BaseException:
        os.close(server_fd)
        spawn_parent_sock.close()
        raise
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        os.close(worker_fd)
        os.close(spawn_child_fd)
    return proc, Connection(server_fd), _ZygoteForkChannel(spawn_parent_sock)


def _spawn_worker_process(
    entrypoint: str,
) -> tuple[subprocess.Popen[bytes], Connection]:
    """Spawn a clean single-threaded worker over a socketpair without forking live threads."""
    server_sock, worker_sock = socket.socketpair()
    server_fd = server_sock.detach()
    worker_fd = worker_sock.detach()
    worker_signals = {signal.SIGUSR1, signal.SIGUSR2}
    previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, worker_signals)
    try:
        proc = subprocess.Popen(
            ChildSearchPath.this_package().isolated_argv(
                f"from nominal_refactor_advisor.heavy_run_server import {entrypoint}; {entrypoint}({worker_fd})",
            ),
            stdin=subprocess.DEVNULL,
            pass_fds=(worker_fd,),
            close_fds=True,
            env=ChildSearchPath.this_package().environment(),
            start_new_session=True,
        )
    except BaseException:
        os.close(server_fd)
        raise
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        os.close(worker_fd)
    return proc, Connection(server_fd)


@dataclass
class _WorkerBackend:
    """One spawned child worker process (either the fork `Zygote` or a `ResidentAnalyzer`)."""

    name: str
    starter: Callable[[], tuple[_WorkerProcess, Connection]]
    proc: _WorkerProcess
    conn: Connection
    dead: bool = False

    @property
    def pid(self) -> int:
        return self.proc.pid

    def send(self, command: ZygoteCommand[HeavyRequest, HeavyAnswer]) -> bool:
        try:
            self.conn.send(command)
        except (BrokenPipeError, EOFError, OSError):
            return False
        return True

    @staticmethod
    def _kill_process_group(pid: int) -> None:
        try:
            os.killpg(pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    @classmethod
    def format_exit_status(cls, proc: _WorkerProcess) -> str:
        """Describe how `proc` ended (`killed by SIGKILL (signal 9)` / `exited with status N`)."""
        returncode = proc.returncode
        if returncode is None:
            returncode = proc.poll()
        if returncode is None:
            return "exited"
        if returncode < 0:
            signum = -returncode
            try:
                sig_name = signal.Signals(signum).name
            except ValueError:
                return f"killed by signal {signum}"
            return f"killed by {sig_name} (signal {signum})"
        return f"exited with status {returncode}"

    @classmethod
    def reap_process(cls, proc: _WorkerProcess, *, timeout: float = 2.0) -> None:
        if proc.poll() is not None:
            return
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            cls._kill_process_group(proc.pid)
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                pass

    def respawn(self) -> None:
        old_proc, old_conn = self.proc, self.conn
        try:
            old_conn.close()
        except OSError:
            pass
        self.reap_process(old_proc)
        self.proc, self.conn = self.starter()
        self.dead = False

    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None:
        self.dead = True
        logging.getLogger(__name__).error(
            "%s PID %d did not respond to InterruptJob(%s) within %.1fs; terminating it",
            self.name,
            self.pid,
            execution_id,
            timeout_seconds,
        )
        self._kill_process_group(self.pid)
        try:
            self.conn.close()
        except OSError:
            pass

    def reap_and_close(self) -> None:
        self.reap_process(self.proc)
        try:
            self.conn.close()
        except OSError:
            pass


class _WorkerTarget(ABC):
    """Execution target selected by `AdmissionLane.select_backend`."""

    def __init__(self, server: HeavyRunServer) -> None:
        self._server = server

    def _fail_exited_backend(self, backend: _WorkerBackend, execution_id: str) -> None:
        exit_detail = _WorkerBackend.format_exit_status(backend.proc)
        self._server._resolve_or_fail_exited_job(
            execution_id,
            OtherNraCode(
                f"Cannot confirm cancellation: {backend.name} (PID {backend.pid}) {exit_detail}"
            ),
        )

    @abstractmethod
    def dispatch(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None: ...

    @abstractmethod
    def interrupt(self, execution_id: str) -> None: ...

    @abstractmethod
    def on_job_completed(self, execution_id: str) -> None: ...

    def on_worker_ready(self, execution_id: str) -> None:
        del execution_id

    @abstractmethod
    def on_backend_died(
        self, backend: _WorkerBackend, dead_proc: _WorkerProcess
    ) -> None: ...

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

    def on_backend_died(
        self, backend: _WorkerBackend, dead_proc: _WorkerProcess
    ) -> None:
        del backend, dead_proc
        return None

    def terminate_wedged(self, execution_id: str, timeout_seconds: float) -> None:
        self.backend.terminate_wedged(execution_id, timeout_seconds)

    def stop_all(self) -> None:
        self.backend.send(StopZygote())

    def reap_and_close_all(self) -> None:
        self.backend.reap_and_close()


@dataclass
class _ResidentSlot:
    """One spawned single-threaded `ResidentAnalyzer` worker slot."""

    backend: _WorkerBackend
    _active_job_id: str = ""
    _reclaiming_job_id: str = ""
    started_at: float = 0.0
    last_repository: str = ""
    caller: ProcessIdentity | None = None
    interrupted_at: float = 0.0
    active_memory_cost: HeavyJobMemoryCost | None = None
    execution_timeout_seconds: float | None = None

    def current_pss_kib(self) -> int:
        if self.backend.dead:
            return 0
        return ProcessTreeMemory.read(self.backend.pid).proportional_kib

    def record_completed_peak(self) -> None:
        if self.active_memory_cost is None:
            return
        observed_pss_kib = self.current_pss_kib()
        if observed_pss_kib <= 0:
            return
        try:
            self.active_memory_cost.remember_peak(observed_pss_kib)
        except OSError:
            pass

    def record_emergency_lower_bound(self, observed_pss_kib: int) -> None:
        if observed_pss_kib <= 0:
            return
        cost = self.active_memory_cost
        if cost is None and self.last_repository:
            cost = HeavyJobMemoryCost.at(self.last_repository)
        if cost is None:
            return
        try:
            cost.remember_lower_bound(observed_pss_kib)
        except OSError:
            pass

    @property
    def is_busy(self) -> bool:
        return bool(self._active_job_id)

    @property
    def is_occupied(self) -> bool:
        return bool(self._active_job_id or self._reclaiming_job_id)

    @property
    def is_idle(self) -> bool:
        return not self.is_occupied

    def owns(self, execution_id: str) -> bool:
        return self._active_job_id == execution_id

    def owns_reclaim(self, execution_id: str) -> bool:
        return self._reclaiming_job_id == execution_id or self._active_job_id == execution_id

    def assign(
        self,
        execution_id: str,
        repository: str,
        caller: ProcessIdentity | None = None,
        memory_cost: HeavyJobMemoryCost | None = None,
        execution_timeout_seconds: float | None = None,
    ) -> None:
        self._active_job_id = execution_id
        self._reclaiming_job_id = ""
        self.started_at = time.monotonic()
        self.last_repository = repository
        self.caller = caller
        self.interrupted_at = 0.0
        self.active_memory_cost = memory_cost
        self.execution_timeout_seconds = execution_timeout_seconds

    def active_job_id(self) -> str:
        return self._active_job_id

    def holder(self) -> ResidentSlotHolder | None:
        if self._active_job_id:
            return ResidentSlotHolder(
                execution_id=self._active_job_id,
                worker_pid=self.backend.pid,
                repository=self.last_repository,
                reclaiming=False,
            )
        if self._reclaiming_job_id:
            return ResidentSlotHolder(
                execution_id=self._reclaiming_job_id,
                worker_pid=self.backend.pid,
                repository=self.last_repository,
                reclaiming=True,
            )
        return None

    def caller_is_dead(self) -> bool:
        return self.caller is not None and self.caller.is_alive() is False

    def execution_expired(self, now: float) -> bool:
        return (
            self.execution_timeout_seconds is not None
            and (now - self.started_at) >= self.execution_timeout_seconds
        )

    def wedged_past(self, now: float, timeout_seconds: float) -> bool:
        return self.interrupted_at > 0.0 and (now - self.interrupted_at) >= timeout_seconds

    def mark_interrupted(self) -> None:
        if self.interrupted_at == 0.0:
            self.interrupted_at = time.monotonic()

    def begin_reclaim(self) -> None:
        self._reclaiming_job_id = self._active_job_id
        self._active_job_id = ""
        self.caller = None
        self.interrupted_at = 0.0
        self.active_memory_cost = None
        self.execution_timeout_seconds = None

    def release(self) -> None:
        self._active_job_id = ""
        self._reclaiming_job_id = ""
        self.caller = None
        self.interrupted_at = 0.0
        self.active_memory_cost = None
        self.execution_timeout_seconds = None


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
        self._last_reported_progress: dict[str, ResidentQueuedProgress] = {}

    def has_pending(self) -> bool:
        return bool(self._pending)

    def _active_count(self) -> int:
        return sum(1 for slot in self._slots if slot.is_occupied)

    def _slot_holders(self) -> tuple[ResidentSlotHolder, ...]:
        return tuple(
            holder
            for slot in self._slots
            if (holder := slot.holder()) is not None
        )

    def _memory_admission_block(
        self,
        job: RunJob[HeavyRequest, HeavyAnswer],
        slot: _ResidentSlot,
        *,
        active_count: int,
    ) -> tuple[ResidentQueueBlocker | None, tuple[ResidentSlotHolder, ...]]:
        try:
            memory = HostMemory.read()
            reservations = HostMemoryReservations.here().snapshot()
        except OSError as error:
            return ResidentAdmissionUnavailableBlocker(error=repr(error)), ()
        lane = job.admission_lane
        if active_count >= 1 and not lane.permits_second_slot(
            memory.available_kib, self.second_slot_min_available_kib
        ):
            return (
                ResidentSecondSlotMemoryBlocker(
                    available_kib=memory.available_kib,
                    min_available_kib=self.second_slot_min_available_kib,
                ),
                (),
            )
        forecast_kib = job.memory_cost.forecast_kib(0)
        current_pss_kib = slot.current_pss_kib()
        expected_growth_kib = max(0, forecast_kib - current_pss_kib)
        if expected_growth_kib == 0 and current_pss_kib > 0:
            reserve_kib = lane.effective_reserve_kib(memory)
            if memory.available_kib < reserve_kib:
                return (
                    ResidentReserveMemoryBlocker(
                        available_kib=memory.available_kib,
                        reserve_kib=reserve_kib,
                        slot_pss_kib=current_pss_kib,
                    ),
                    (),
                )
            return None, ()
        host_budget_kib = lane.budget_kib(memory)
        reserved_growth_kib = lane.reserved_growth_kib(reservations)
        if host_budget_kib - reserved_growth_kib < expected_growth_kib:
            reservation_holders = tuple(
                ResidentSlotHolder(
                    execution_id=reservation.execution_id,
                    worker_pid=reservation.owner.pid,
                    repository=reservation.repository or reservation.directory,
                )
                for reservation in reservations
            )
            return (
                ResidentBudgetMemoryBlocker(
                    expected_growth_kib=expected_growth_kib,
                    host_budget_kib=host_budget_kib,
                    reserved_growth_kib=reserved_growth_kib,
                ),
                reservation_holders,
            )
        return None, ()

    @staticmethod
    def _affinity_key(job: RunJob[HeavyRequest, HeavyAnswer]) -> str:
        return job.memory_workload_identity or job.directory

    def _select_slot_or_blocker(
        self, job: RunJob[HeavyRequest, HeavyAnswer]
    ) -> tuple[_ResidentSlot | None, ResidentQueueBlocker | None, tuple[ResidentSlotHolder, ...]]:
        idle = [slot for slot in self._slots if slot.is_idle]
        if not idle:
            return None, ResidentSlotsBusyBlocker(), ()
        affinity_key = self._affinity_key(job)
        chosen = idle[0]
        for slot in idle:
            if slot.last_repository == affinity_key and not slot.backend.dead:
                chosen = slot
                break
        else:
            for slot in idle:
                if not slot.backend.dead:
                    chosen = slot
                    break
        blocker, reservation_holders = self._memory_admission_block(
            job, chosen, active_count=self._active_count()
        )
        if blocker is not None:
            return None, blocker, reservation_holders
        return chosen, None, ()

    def _pick_idle_slot(
        self, job: RunJob[HeavyRequest, HeavyAnswer]
    ) -> _ResidentSlot | None:
        slot, _blocker, _holders = self._select_slot_or_blocker(job)
        return slot

    def _start_on_slot(
        self, slot: _ResidentSlot, job: RunJob[HeavyRequest, HeavyAnswer]
    ) -> None:
        slot.assign(
            job.job_id,
            self._affinity_key(job),
            job.request.caller,
            memory_cost=job.memory_cost,
            execution_timeout_seconds=job.execution_timeout_seconds,
        )
        self._last_reported_progress.pop(job.job_id, None)
        if not self._server._send_job_to_backend(slot.backend, self, job):
            slot.release()

    def _publish_queue_positions(self) -> None:
        active = self._active_count()
        total = len(self._slots)
        slot_holders = self._slot_holders()
        for index, pending_job in enumerate(self._pending, start=1):
            _slot, blocker, reservation_holders = self._select_slot_or_blocker(pending_job)
            effective_blocker: ResidentQueueBlocker = (
                blocker if blocker is not None else ResidentSlotsBusyBlocker()
            )
            progress = ResidentQueuedProgress(
                ahead=index,
                active_workers=active,
                worker_count=total,
                lane=pending_job.admission_lane,
                blocker=effective_blocker,
                occupying=slot_holders,
                memory_reservations=reservation_holders,
            )
            previous = self._last_reported_progress.get(pending_job.job_id, HeavyRunProgress())
            if previous == progress:
                continue
            self._last_reported_progress[pending_job.job_id] = progress
            self._server.job_progressed(pending_job.job_id, progress, previous=previous)

    def _enqueue_pending(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None:
        priority = job.admission_lane.priority
        for idx, queued in enumerate(self._pending):
            if queued.admission_lane.priority > priority:
                self._pending.insert(idx, job)
                return
        self._pending.append(job)

    def dispatch(self, job: RunJob[HeavyRequest, HeavyAnswer]) -> None:
        slot = self._pick_idle_slot(job)
        if slot is not None:
            self._start_on_slot(slot, job)
            return
        self._server._register_job_target(job.job_id, self)
        self._enqueue_pending(job)
        self._publish_queue_positions()

    def _drop_abandoned_pending(self) -> bool:
        removed = False
        for idx in range(len(self._pending) - 1, -1, -1):
            pending_job = self._pending[idx]
            now = time.monotonic()
            caller = pending_job.request.caller
            if caller is not None and caller.is_alive() is False:
                del self._pending[idx]
                self._last_reported_progress.pop(pending_job.job_id, None)
                self._server.record_cancel_reason(
                    pending_job.job_id, "cancelled: submitting client exited"
                )
                self._server._resolve_cancelled(pending_job.job_id)
                removed = True
            elif pending_job.queue_expired(now):
                del self._pending[idx]
                self._last_reported_progress.pop(pending_job.job_id, None)
                self._server.record_cancel_reason(
                    pending_job.job_id,
                    f"cancelled: queue deadline exceeded at position {idx + 1} "
                    f"in lane {pending_job.admission_lane.lane_name}",
                )
                self._server._resolve_cancelled(pending_job.job_id)
                removed = True
        return removed

    def drain(self) -> None:
        idx = 0
        while idx < len(self._pending):
            pending_job = self._pending[idx]
            caller = pending_job.request.caller
            caller_dead = caller is not None and caller.is_alive() is False
            if self._server._is_cancelled_or_done(pending_job.job_id) or caller_dead:
                del self._pending[idx]
                self._last_reported_progress.pop(pending_job.job_id, None)
                if caller_dead:
                    self._server.record_cancel_reason(
                        pending_job.job_id, "cancelled: submitting client exited"
                    )
                self._server._resolve_cancelled(pending_job.job_id)
                continue
            slot = self._pick_idle_slot(pending_job)
            if slot is None:
                if self._active_count() >= len(self._slots):
                    break
                idx += 1
                continue
            del self._pending[idx]
            self._start_on_slot(slot, pending_job)
        self._publish_queue_positions()

    def on_job_completed(self, execution_id: str) -> None:
        for slot in self._slots:
            if slot.owns(execution_id):
                slot.record_completed_peak()
                slot.begin_reclaim()
                break
        self._last_reported_progress.pop(execution_id, None)
        self.drain()

    def on_worker_ready(self, execution_id: str) -> None:
        for slot in self._slots:
            if slot.owns_reclaim(execution_id):
                slot.release()
                break
        self.drain()

    def on_backend_died(
        self, backend: _WorkerBackend, dead_proc: _WorkerProcess
    ) -> None:
        if backend.proc is not dead_proc:
            return
        for slot in self._slots:
            if slot.backend is backend:
                slot.release()
                break
        self.drain()

    def interrupt(self, execution_id: str) -> None:
        for idx, pending_job in enumerate(self._pending):
            if pending_job.job_id == execution_id:
                del self._pending[idx]
                self._last_reported_progress.pop(execution_id, None)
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
                slot.mark_interrupted()
                try:
                    os.kill(slot.backend.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    slot.release()
                    self._fail_exited_backend(slot.backend, execution_id)
                    self.drain()
                return
        self._server._resolve_cancelled(execution_id)

    def reap_wedged_and_abandoned(self, interrupt_timeout_seconds: float) -> None:
        """Interrupt busy slots whose submitting client exited and kill wedged interrupts."""
        if self._drop_abandoned_pending():
            self._publish_queue_positions()
        now = time.monotonic()
        for slot in self._slots:
            if not slot.is_busy or slot.backend.dead:
                continue
            job_id = slot.active_job_id()
            if slot.wedged_past(now, interrupt_timeout_seconds):
                slot.backend.terminate_wedged(job_id, interrupt_timeout_seconds)
                continue
            if slot.interrupted_at == 0.0 and slot.caller_is_dead():
                self._interrupt_slot(slot, job_id, "cancelled: submitting client exited")
            elif slot.interrupted_at == 0.0 and slot.execution_expired(now):
                assert slot.execution_timeout_seconds is not None
                self._interrupt_slot(
                    slot,
                    job_id,
                    f"cancelled: admitted execution budget exceeded "
                    f"({slot.execution_timeout_seconds:.1f}s)",
                )

    def _interrupt_slot(self, slot: _ResidentSlot, job_id: str, reason: str) -> None:
        slot.mark_interrupted()
        self._server.record_cancel_reason(job_id, reason)
        try:
            os.kill(slot.backend.pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass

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

    def cancel_newest_for_emergency(self, memory: HostMemory) -> bool:
        if any(
            slot.is_busy and not slot.backend.dead and slot.interrupted_at > 0.0
            for slot in self._slots
        ):
            # One victim is already unwinding an interrupt (or about to be terminated at
            # `wedged_interrupt_grace_seconds`); wait for it to release memory instead of
            # cascading emergency kills across every remaining slot on the next 1s tick.
            return False
        busy = [
            slot
            for slot in self._slots
            if slot.is_busy and not slot.backend.dead and slot.interrupted_at == 0.0
        ]
        if not busy:
            return False
        pss_by_pid = {
            slot.backend.pid: ProcessTreeMemory.read(slot.backend.pid).proportional_kib
            for slot in busy
        }
        victim = max(
            busy,
            key=lambda slot: (pss_by_pid.get(slot.backend.pid, 0), slot.started_at),
        )
        victim.mark_interrupted()
        victim_job_id = victim.active_job_id()
        victim_pss_kib = pss_by_pid.get(victim.backend.pid, 0)
        victim.record_emergency_lower_bound(victim_pss_kib)
        avail_gib = memory.available_kib / 1_048_576
        floor_gib = memory.emergency_floor_kib() / 1_048_576
        pss_gib = victim_pss_kib / 1_048_576
        reason = (
            f"terminated by host memory watchdog: host MemAvailable {avail_gib:.2f} GiB "
            f"dropped below emergency floor {floor_gib:.2f} GiB "
            f"(resident worker {victim.backend.name} PID {victim.backend.pid}, PSS {pss_gib:.2f} GiB)"
        )
        self._server.record_cancel_reason(victim_job_id, reason)
        logging.getLogger(__name__).warning(
            "Emergency memory cancel on %s PID %d job %s: available=%d MiB < floor=%d MiB (PSS=%d MiB)",
            victim.backend.name,
            victim.backend.pid,
            victim_job_id,
            memory.available_kib // 1024,
            memory.emergency_floor_kib() // 1024,
            victim_pss_kib // 1024,
        )
        try:
            os.kill(victim.backend.pid, signal.SIGUSR1)
        except ProcessLookupError:
            pass
        return True

    def stop_all(self) -> None:
        stop_reason = "heavy-run server is stopping (runtime upgrade or shutdown)"
        while self._pending:
            pending_job = self._pending.popleft()
            self._server._fail_waiting(pending_job.job_id, OtherNraCode(stop_reason))
        for slot in self._slots:
            if slot.is_busy and not slot.backend.dead:
                self._server.record_cancel_reason(slot.active_job_id(), stop_reason)
                try:
                    os.kill(slot.backend.pid, signal.SIGUSR1)
                except ProcessLookupError:
                    pass
            slot.backend.send(StopZygote())

    def reap_and_close_all(self) -> None:
        for slot in self._slots:
            slot.backend.reap_and_close()


class HeavyRunServer(ExecutionServer, ZygoteReplyTarget[HeavyAnswer]):
    """Hands each heavy request to its zygote, which runs it in a forked worker once admitted, and
    lingers `idle_seconds` after the last so a burst of gates shares one warm zygote.

    `queue_threads` threads take requests off ZMQRuntime's queue, each waiting for one answer, so
    as many jobs as admission allows run at once. The zygote keeps the newest `kept_reports` gate
    reports (`result_reuse`), so an identical gate is answered again instead of run again."""

    _server_type = "nra-heavy-run"
    idle_seconds: ClassVar[float] = 900.0
    interrupt_timeout_seconds: ClassVar[float] = 5.0
    wedged_interrupt_grace_seconds: ClassVar[float] = 15.0
    emergency_shed_grace_seconds: ClassVar[float] = 3.0
    terminated_settle_seconds: ClassVar[float] = 2.0
    kept_reports: ClassVar[int] = 4
    kept_baselines: ClassVar[int] = 8
    resident_kept_reports: ClassVar[int] = 16
    resident_kept_baselines: ClassVar[int] = 64
    resident_worker_count: ClassVar[int] = ResidentDiffLane.max_jobs
    resident_watchdog_seconds: ClassVar[float] = 1.0
    queue_threads: ClassVar[int] = 8

    def __init__(self) -> None:
        self._lifetime = CoordinatorLifetime.running()
        code_identity()
        self._zygote_fork_channel: _ZygoteForkChannel | None = None

        def _start_zygote() -> tuple[_WorkerProcess, Connection]:
            old_channel = self._zygote_fork_channel
            if old_channel is not None:
                old_channel.close()
            proc, conn, fork_channel = _spawn_zygote_process()
            self._zygote_fork_channel = fork_channel
            return proc, conn

        def _start_resident() -> tuple[_WorkerProcess, Connection]:
            channel = self._zygote_fork_channel
            if channel is not None:
                try:
                    return channel.fork_resident()
                except (EOFError, OSError):
                    channel.close()
            return _spawn_worker_process(_serve_resident_fd.__name__)

        zygote_proc, zygote_conn = _start_zygote()
        self._zygote_backend = _WorkerBackend(
            Zygote.__name__, _start_zygote, zygote_proc, zygote_conn
        )
        resident_backends: list[_WorkerBackend] = []
        for idx in range(self.resident_worker_count):
            r_proc, r_conn = _start_resident()
            resident_backends.append(
                _WorkerBackend(
                    f"{ResidentAnalyzer.__name__}-{idx}",
                    _start_resident,
                    r_proc,
                    r_conn,
                )
            )
        self._resident_backends = tuple(resident_backends)
        self._zygote_target = _ZygoteTarget(self, self._zygote_backend)
        self._resident_pool = _ResidentPool(self, self._resident_backends)
        self._stopping = False
        self._stop_watchdog = threading.Event()
        self._emergency_shed_at = 0.0
        super().__init__(config=HeavyRunConfig())
        self._last_finished = time.monotonic()
        self._answers: dict[str, HeavyAnswer] = {}
        self._waiting: dict[str, Future[HeavyAnswer]] = {}
        self._cancelled: set[str] = set()
        self._cancel_reasons: dict[str, str] = {}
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
            args=(backend, target, backend.proc, backend.conn),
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
            with self._sending:
                self._resident_pool.reap_wedged_and_abandoned(
                    self.wedged_interrupt_grace_seconds
                )
            try:
                memory = HostMemory.read()
            except OSError:
                continue
            if memory.available_kib < memory.critical_floor_kib():
                with self._sending:
                    self._resident_pool.shed_pressure()
            if memory.available_kib < memory.emergency_floor_kib():
                now = time.monotonic()
                if self._emergency_shed_at == 0.0:
                    self._emergency_shed_at = now
                    with self._sending:
                        self._resident_pool.shed_pressure()
                elif now - self._emergency_shed_at >= self.emergency_shed_grace_seconds:
                    with self._sending:
                        if self._resident_pool.cancel_newest_for_emergency(memory):
                            self._emergency_shed_at = now
            else:
                self._emergency_shed_at = 0.0
                if (
                    self._resident_pool.has_pending()
                    and memory.available_kib > ResidentDiffLane().effective_reserve_kib(memory)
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

    def record_cancel_reason(self, execution_id: str, reason: str) -> None:
        if not execution_id or not reason:
            return
        with self._cancel_lock:
            self._cancel_reasons.setdefault(execution_id, reason)

    def _resolve_cancelled(self, execution_id: str) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(execution_id, None)
            self._job_targets.pop(execution_id, None)
            reason = self._cancel_reasons.pop(execution_id, "") or "cancelled"
        self._resolve_waiting(waiting, HeavyAnswer.failed(reason))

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
                exit_detail = _WorkerBackend.format_exit_status(backend.proc)
                self._resolve_or_fail_exited_job(
                    job.job_id,
                    OtherNraCode(f"its {backend.name} (PID {pid}) {exit_detail}"),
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
                reason = self._cancel_reasons.pop(job.job_id, "") or "cancelled"
                waiting.set_result(HeavyAnswer.failed(reason))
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

    def _dispatch_worker_ready(self, execution_id: str) -> bool:
        with self._sending:
            if self._stopping:
                return False
            self._resident_pool.on_worker_ready(execution_id)
        return True

    def _dispatch_backend_died(
        self,
        target: _WorkerTarget,
        backend: _WorkerBackend,
        dead_proc: _WorkerProcess,
    ) -> bool:
        with self._sending:
            if self._stopping:
                return False
            target.on_backend_died(backend, dead_proc)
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
            self._resident_pool.stop_all()
        return False

    def _fail_waiting(self, execution_id: str, exc: BaseException) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(execution_id, None)
            self._job_targets.pop(execution_id, None)
            self._cancel_reasons.pop(execution_id, None)
        if waiting is not None and not waiting.done():
            waiting.set_exception(exc)

    def _resolve_or_fail_exited_job(
        self, execution_id: str, fallback_exc: BaseException
    ) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(execution_id, None)
            self._job_targets.pop(execution_id, None)
            cancel_reason = self._cancel_reasons.pop(execution_id, "")
        if waiting is None or waiting.done():
            return
        if cancel_reason:
            waiting.set_result(HeavyAnswer.failed(cancel_reason))
        else:
            waiting.set_exception(fallback_exc)

    def _terminate_wedged_backend(self, execution_id: str) -> None:
        """Kill an unresponsive worker backend so `_receive_answers` unblocks waiters cleanly."""
        with self._cancel_lock:
            target = self._job_targets.get(execution_id, self._zygote_target)
        target.terminate_wedged(execution_id, self.interrupt_timeout_seconds)

    @classmethod
    def _warm_shared_runtime(cls) -> None:
        """Pre-import diff-base runtime and compute immutable semantic identities before
        `gc.freeze()` so forked workers share them via COW instead of pinning job arenas."""
        import_module(".cli", __package__)
        import_module(".diff_base", __package__)
        IssueDetector.registered_detector_types()
        detector_suite_semantic_identity()
        type_checker_semantic_identity()
        unification_semantic_identity()

    @classmethod
    def _warm_zygote(cls) -> None:
        """Warm the CLI imports and result reuse in the zygote once before it forks workers."""
        cls._warm_shared_runtime()
        ResultReuse.keep(reports=cls.kept_reports, baselines=cls.kept_baselines)
        gc.collect()
        release_process_heap_pages()
        gc.freeze()

    @classmethod
    def _warm_forked_resident(cls) -> None:
        """Configure expanded result reuse in a resident forked from the already-frozen `Zygote`,
        preserving any baseline or report entries already absorbed by the parent zygote."""
        ResultReuse.expand(
            reports=cls.resident_kept_reports,
            baselines=cls.resident_kept_baselines,
        )

    @classmethod
    def _warm_resident(cls) -> None:
        """Warm the CLI imports and expanded result reuse inside a standalone resident analyzer."""
        cls._warm_shared_runtime()
        ResultReuse.keep(
            reports=cls.resident_kept_reports,
            baselines=cls.resident_kept_baselines,
        )
        gc.collect()
        release_process_heap_pages()
        gc.freeze()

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
                try:
                    waiting.result(timeout=self.terminated_settle_seconds)
                except TimeoutError as settle_exc:
                    raise OtherNraCode(
                        f"Cannot confirm cancellation for {execution_id}: worker backend did not "
                        f"respond within {self.interrupt_timeout_seconds:.1f}s and did not settle "
                        f"within {self.terminated_settle_seconds:.1f}s after termination"
                    ) from settle_exc
                except (ExecutionCancelled, OtherNraCode):
                    pass
            except (ExecutionCancelled, OtherNraCode):
                pass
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
        self._resident_pool.reap_and_close_all()
        if self._zygote_fork_channel is not None:
            self._zygote_fork_channel.close()
        with self._sending:
            self._zygote_target.stop_all()
        self._zygote_target.reap_and_close_all()

    def _receive_answers(
        self,
        backend: _WorkerBackend,
        target: _WorkerTarget,
        proc: _WorkerProcess,
        conn: Connection,
    ) -> None:
        """Hand each answer a backend sends to the thread waiting for it; when a backend
        exits unexpectedly, fail only the jobs sent to that dead backend and mark it for
        respawn on the next request instead of permanently bricking the server."""

        backend_pid = proc.pid
        try:
            while True:
                reply: ZygoteReply[HeavyAnswer] = conn.recv()
                if not isinstance(reply, ZygoteReply):
                    raise TypeError(f'Expected a zygote reply, got {type(reply).__name__}')
                reply.deliver(self)
        except (EOFError, OSError):
            with self._sending:
                if backend.conn is conn:
                    backend.dead = True
            _WorkerBackend.reap_process(proc)
            exit_detail = _WorkerBackend.format_exit_status(proc)
            gone = OtherNraCode(
                "heavy-run server is stopping (runtime upgrade or shutdown)"
                if self._stopping
                else f"its {backend.name} (PID {backend_pid}) {exit_detail}"
            )
            to_resolve: list[tuple[Future[HeavyAnswer], str]] = []
            with self._cancel_lock:
                dead_ids = self._in_flight.pop(backend_pid, set())
                for job_id in dead_ids:
                    self._job_targets.pop(job_id, None)
                    cancel_reason = self._cancel_reasons.pop(job_id, "")
                    waiting = self._waiting.pop(job_id, None)
                    if waiting is not None:
                        to_resolve.append((waiting, cancel_reason))
            for waiting, cancel_reason in to_resolve:
                if waiting.done():
                    continue
                if cancel_reason:
                    waiting.set_result(HeavyAnswer.failed(cancel_reason))
                else:
                    waiting.set_exception(gone)
            self._commands.put(partial(self._dispatch_backend_died, target, backend, proc))

    def job_completed(self, job_id: str, answer: HeavyAnswer) -> None:
        with self._cancel_lock:
            waiting = self._waiting.pop(job_id, None)
            target = self._job_targets.pop(job_id, None)
            cancel_reason = self._cancel_reasons.pop(job_id, "")
            for job_ids in self._in_flight.values():
                job_ids.discard(job_id)
        if cancel_reason and answer == HeavyAnswer.failed("cancelled"):
            answer = HeavyAnswer.failed(cancel_reason)
        self._resolve_waiting(waiting, answer)
        if target is not None:
            self._commands.put(partial(self._dispatch_job_completed, target, job_id))

    def worker_ready(self, job_id: str) -> None:
        self._commands.put(partial(self._dispatch_worker_ready, job_id))

    def job_progressed(
        self,
        job_id: str,
        progress: HeavyRunProgress,
        *,
        previous: HeavyRunProgress = HeavyRunProgress(),
    ) -> None:
        record = self.active_executions.get(job_id)
        if record is None:
            return
        operation = OperationIdentity.parse(record.subject_id)
        ReceiptJournal.default().progressed(operation, progress)
        if progress.display_key == previous.display_key:
            return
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
        except CoordinatorDraining as draining:
            return dict(ExecuteResponse(ResponseType.ERROR, error=str(draining)).to_dict())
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
        if heavy.cancels_on_caller_exit and heavy.caller_exited():
            with self._cancel_lock:
                self._cancelled.add(execution_id)
                self._answers[execution_id] = HeavyAnswer.failed(
                    "cancelled: submitting client exited"
                )
            return {}
        queue_deadline = heavy.queue_deadline_from(time.monotonic())
        job: RunJob[HeavyRequest, HeavyAnswer] = RunJob(
            execution_id,
            heavy.resource_directory,
            heavy,
            memory_identity,
            heavy.admission_lane,
            heavy.caller if heavy.cancels_on_caller_exit else None,
            admitted_receipt.inputs.module_count,
            queue_deadline=queue_deadline,
            execution_timeout_seconds=heavy.execution_timeout_seconds,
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


def main() -> None:
    """The server process. It is started as `-c "from ... import main; main()"`, never as
    `-m`: under `-m` this module would run as `__main__` beside its imported copy, with a second
    `HeavyRun` whose lock the requests it runs cannot see, and it would hand them to itself."""

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    launch = EndpointLaunch.from_argument(sys.argv[sys.argv.index("--launch") + 1])
    serve_forever(HeavyRunServer().launched_by(launch))
