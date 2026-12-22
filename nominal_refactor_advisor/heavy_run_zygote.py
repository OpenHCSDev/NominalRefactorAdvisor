from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import time
import gc
import os
import select
import signal
import socket
import struct
import traceback
from threading import RLock
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from multiprocessing.connection import Connection, Pipe
from multiprocessing.reduction import ForkingPickler
from pathlib import Path
from time import monotonic
from typing import ClassVar
from zmqruntime.messages import ProcessIdentity
from nominal_refactor_advisor.ast_tools import PythonModuleInputs, flush_family_sqlite_stores
from nominal_refactor_advisor.heavy_run_memory_cost import HeavyJobMemoryCost, WorkloadMemoryCost, repository_of
from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, HeavyAuditLane, HostMemory, HostMemoryReservations
from nominal_refactor_advisor.heavy_run_progress import HeavyRunProgress, QueuedMemoryProgress, RunningProgress
from nominal_refactor_advisor.fork_point_types import ForkPointBuild, ForkPointKey, ForkPointSeed, ForkPointTypes, PendingTypeComparison, WarmBuildPool, WarmBuildSeedRequired, WarmBuildSlot
from nominal_refactor_advisor.result_reuse import ProducedReuse, ResultReuse
from nominal_refactor_advisor.type_checker_session import SourceState, TextState, TypeErrors
from nominal_refactor_advisor.worker_plan import ProcessTreeMemory, WorkerMemoryBudget
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

def resident_kib(pid: int) -> int:
    try: status = Path(f'/proc/{pid}/status').read_text()
    except FileNotFoundError: return 0
    return int(next((line for line in status.splitlines() if line.startswith('VmRSS:')), 'VmRSS: 0').split()[1])

@dataclass(frozen=True)
class QueuedJob[Request]:
    job_id: str
    directory: str
    request: Request
    memory_workload_identity: str | None = None
    admission_lane: AdmissionLane = HeavyAuditLane()
    cancel_on_caller_exit: ProcessIdentity | None = None
    module_count: int = 0
    submitted_at: float = field(default_factory=time.monotonic)
    queue_deadline: float | None = None
    execution_timeout_seconds: float | None = None
    def queue_expired(self, now: float) -> bool: return self.queue_deadline is not None and now >= self.queue_deadline
    def caller_exited(self) -> bool: return self.cancel_on_caller_exit is not None and self.cancel_on_caller_exit.is_alive() is False
    @cached_property
    def repository(self) -> str: return repository_of(self.directory)
    def effective_lane(self, forecast_kib: int) -> AdmissionLane: return self.admission_lane.effective_for(forecast_kib)
    def channel_for(self, lane: AdmissionLane) -> str: return lane.channel_for(self.repository, self.directory)
    @cached_property
    def memory_cost(self) -> HeavyJobMemoryCost: return WorkloadMemoryCost.for_workload(self.repository, self.memory_workload_identity, lane=self.admission_lane, module_count=self.module_count) if self.memory_workload_identity is not None else HeavyJobMemoryCost.at(self.repository)

WarmBuildLease = declare_record('WarmBuildLease', [('slot', 'WarmBuildSlot'), ('initial_kib', 'int'), ('capacity_credit_kib', 'int', 0)], namespace={'growth_kib': lambda self, baseline_kib: max(0, baseline_kib - self.initial_kib), 'borrowed': lambda self, slot: BorrowedWarmBuildLease(slot, self.initial_kib if slot is self.slot else slot.build.memory_kib(), self.capacity_credit_kib if slot is self.slot else 0), 'released': lambda self, pid: self})

class BorrowedWarmBuildLease(WarmBuildLease):
    def released(self, pid: int) -> WarmBuildLease:
        self.slot.release(pid)
        return ReleasedWarmBuildLease(self.slot, self.initial_kib, self.capacity_credit_kib)

ReleasedWarmBuildLease = declare_member('ReleasedWarmBuildLease', (WarmBuildLease,))

class NonBlockingConnection:
    _SMALL_FRAME_LIMIT: ClassVar[int] = 16384
    _READ_CHUNK_BYTES: ClassVar[int] = 65536
    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._fd = conn.fileno()
        os.set_blocking(self._fd, False)
        self._outbox: deque[memoryview] = deque()
        self._inbox = bytearray()
        self._closed = False
    raw = AliasProperty[Connection]('_conn')
    def fileno(self) -> int: return self._fd
    def has_pending_write(self) -> bool: return bool(self._outbox)
    def send(self, obj: object) -> None:
        if self._closed: raise OSError('handle is closed')
        if (size := len((payload := memoryview(ForkingPickler.dumps(obj))))) > 2147483647:
            self._outbox.append(memoryview(struct.pack('!iQ', -1, size)))
            self._outbox.append(payload)
        elif size <= self._SMALL_FRAME_LIMIT: self._outbox.append(memoryview(struct.pack('!i', size) + payload.tobytes()))
        else:
            self._outbox.append(memoryview(struct.pack('!i', size)))
            self._outbox.append(payload)
        self.flush()
    def flush(self) -> None:
        while self._outbox:
            chunk = self._outbox[0]
            try: written = os.write(self._fd, chunk)
            except BlockingIOError: return
            if written <= 0: raise BrokenPipeError('zero-byte write on non-blocking IPC channel')
            if written >= len(chunk): self._outbox.popleft()
            else: self._outbox[0] = chunk[written:]
    def drain_messages(self) -> tuple[list[object], bool]:
        eof = False
        while True:
            try: chunk = os.read(self._fd, self._READ_CHUNK_BYTES)
            except BlockingIOError: break
            if not chunk:
                eof = True
                break
            self._inbox.extend(chunk)
        messages: list[object] = []
        offset = 0
        available = len(self._inbox)
        while available - offset >= 4:
            size, = struct.unpack_from('!i', self._inbox, offset)
            header_len = 4
            if size == -1:
                if available - offset < 12: break
                size, = struct.unpack_from('!Q', self._inbox, offset + 4)
                header_len = 12
            if size < 0: raise ValueError(f'Corrupt IPC frame length: {size}')
            if available < (frame_end := (offset + header_len + size)): break
            with memoryview(self._inbox)[offset + header_len:frame_end] as frame: messages.append(ForkingPickler.loads(frame))
            offset = frame_end
        if offset:
            del self._inbox[:offset]
        return (messages, eof)
    def close(self) -> None:
        if self._closed: return
        self._closed = True
        self._outbox.clear()
        self._inbox.clear()
        self._conn.close()

@dataclass
class RunningJob[Request]:
    job: QueuedJob[Request]
    owner: ProcessIdentity
    answers: NonBlockingConnection
    forecast_kib: int
    lane: AdmissionLane = HeavyAuditLane()
    peak_kib: int = 0
    current_kib: int = 0
    leases: dict[ForkPointKey, WarmBuildLease] = field(default_factory=dict)
    pid = AliasProperty[int]('owner.pid')
    @property
    def channel(self) -> str: return self.job.channel_for(self.lane)
    def observe(self, peak_sample_kib: int, own_kib: int, shared_credits: dict[ForkPointKey, int]) -> None:
        self.current_kib = own_kib
        for key, credit in shared_credits.items():
            self.leases[key] = replace(self.leases[key], capacity_credit_kib=credit)
            self.current_kib += credit
        self.peak_kib = max(self.peak_kib, peak_sample_kib)
        self.forecast_kib = max(self.forecast_kib, self.job.memory_cost.forecast_kib(peak_sample_kib))
    def remaining_growth_kib(self) -> int: return max(0, self.forecast_kib - self.current_kib)
    def borrow_baseline(self, slot: WarmBuildSlot) -> None:
        if (key := slot.key) not in self.leases: self.leases[key] = BorrowedWarmBuildLease(slot, slot.build.memory_kib())
        else:
            previous = self.leases[key]
            self.leases[key] = previous.borrowed(slot)
            self.current_kib += self.leases[key].capacity_credit_kib - previous.capacity_credit_kib
    def revoke_baseline(self, slot: WarmBuildSlot) -> None:
        if (key := slot.key) in self.leases and self.leases[key].slot is slot:
            self.current_kib -= self.leases[key].capacity_credit_kib
            del self.leases[key]
    def release_baseline(self, key: ForkPointKey) -> None: self.leases[key] = self.leases[key].released(self.pid)

@dataclass
class JobMemoryObservation[Request]:
    running: RunningJob[Request]
    own_kib: int
    shared_growth_kib: int = 0
    shared_credits: dict[ForkPointKey, int] = field(default_factory=dict)
    def apply(self) -> None: self.running.observe(self.own_kib + self.shared_growth_kib, self.own_kib, self.shared_credits)

@dataclass(frozen=True)
class BaselineMemoryClaim[Request]:
    job: JobMemoryObservation[Request]
    key: ForkPointKey
    growth_kib: int
    def allocate(self, credited_kib: int, requested_kib: int) -> None: self.job.shared_credits[self.key] = self.growth_kib * credited_kib // max(1, requested_kib)

@dataclass
class BaselineMemoryObservation[Request]:
    current_kib: int
    claims: list[BaselineMemoryClaim[Request]] = field(default_factory=list)
    def claim(self, job: JobMemoryObservation[Request], key: ForkPointKey, growth_kib: int) -> None:
        job.shared_growth_kib += growth_kib
        self.claims.append(BaselineMemoryClaim(job, key, growth_kib))
    def apply(self) -> None:
        requested = sum((claim.growth_kib for claim in self.claims))
        credited = min(self.current_kib, requested)
        for claim in self.claims: claim.allocate(credited, requested)

@dataclass
class JobAdmission[Request]:
    running: dict[int, RunningJob[Request]] = field(default_factory=dict)
    waiting: deque[QueuedJob[Request]] = field(default_factory=deque)
    served: deque[str] = field(default_factory=deque)
    'Channels in the order they last started a job: the least recent goes first.'
    def observe(self) -> None:
        baselines: dict[int, BaselineMemoryObservation[Request]] = {}
        jobs: list[JobMemoryObservation[Request]] = []
        for running in self.running.values():
            job = JobMemoryObservation(running, ProcessTreeMemory.read(running.pid).proportional_kib)
            jobs.append(job)
            for key, lease in running.leases.items():
                if (identity := id(lease.slot)) not in baselines: baselines[identity] = BaselineMemoryObservation(lease.slot.build.memory_kib())
                baseline = baselines[identity]
                baseline.claim(job, key, lease.growth_kib(baseline.current_kib))
        for baseline in baselines.values(): baseline.apply()
        for job in jobs: job.apply()
    def running_in_lane(self, lane: AdmissionLane) -> tuple[RunningJob[Request], ...]: return tuple((running for running in self.running.values() if lane.shares_slot_pool_with(running.lane)))
    def busy(self, channel: str, lane: AdmissionLane=HeavyAuditLane()) -> bool: return any((running.channel == channel for running in self.running_in_lane(lane)))
    def has_slot(self, job: QueuedJob[Request], forecast_kib: int=0) -> bool:
        lane = job.effective_lane(forecast_kib)
        channel = job.channel_for(lane)
        same_pool = self.running_in_lane(lane)
        return not any((running.channel == channel for running in same_pool)) and len(same_pool) < lane.slot_limit()
    def admits(self, job: QueuedJob[Request], forecast_kib: int) -> bool:
        if not self.has_slot(job, forecast_kib): return False
        lane = job.effective_lane(forecast_kib)
        counted = tuple(self.running.values())
        return lane.budget_kib(HostMemory.read()) - sum((running.remaining_growth_kib() for running in counted)) >= lane.required_budget_kib(forecast_kib, has_active_counted=bool(counted))
    def next_job(self, forecast: Callable[[QueuedJob[Request]], int], reserve: Callable[[QueuedJob[Request], AdmissionLane, int], bool]) -> tuple[QueuedJob[Request], AdmissionLane, int] | None:
        now = time.monotonic()
        order = {channel: index for index, channel in enumerate(self.served)}
        candidates = [(job, (cost := forecast(job)), (lane := job.effective_lane(cost)), job.channel_for(lane)) for job in self.waiting]
        candidates.sort(key=lambda item: (item[2].effective_priority(now - item[0].submitted_at), order.get(item[3], -1)))
        for job, cost, lane, channel in candidates:
            if self.admits(job, cost) and reserve(job, lane, cost):
                self.waiting.remove(job)
                if channel in self.served: self.served.remove(channel)
                self.served.append(channel)
                return (job, lane, cost)
        return None
    def expire_waiters(self, now: float) -> tuple[tuple[QueuedJob[Request], int], ...]:
        expired: list[tuple[QueuedJob[Request], int]] = []
        kept: deque[QueuedJob[Request]] = deque()
        for position, job in enumerate(self.waiting, start=1):
            if job.queue_expired(now): expired.append((job, position))
            else: kept.append(job)
        if expired: self.waiting = kept
        return tuple(expired)

class ZygoteReplyTarget[Answer](ABC):
    @abstractmethod
    def job_completed(self, job_id: str, answer: Answer) -> None: ...
    @abstractmethod
    def job_progressed(self, job_id: str, progress: HeavyRunProgress) -> None: ...
    def worker_ready(self, job_id: str) -> None: """A single-job worker finished post-job cleanup and can accept its next job."""

class ZygoteReply[Answer](ABC):
    @abstractmethod
    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None: ...

@dataclass(frozen=True)
class FinishedJob[Answer](ZygoteReply[Answer]):
    job_id: str
    answer: Answer
    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None: target.job_completed(self.job_id, self.answer)

@dataclass(frozen=True)
class WorkerReady[Answer](ZygoteReply[Answer]):
    job_id: str
    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None: target.worker_ready(self.job_id)

@dataclass(frozen=True)
class ProgressedJob[Answer](ZygoteReply[Answer]):
    job_id: str
    progress: HeavyRunProgress
    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None: target.job_progressed(self.job_id, self.progress)

class JobCommandTarget[Request, Answer](ABC):
    @abstractmethod
    def enqueue_job(self, command: RunJob[Request, Answer]) -> None: ...
    @abstractmethod
    def interrupt(self, job_id: str) -> None: ...
    @abstractmethod
    def stop_all(self) -> None: ...

class ZygoteCommand[Request, Answer](ABC):
    @abstractmethod
    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool: """Carry out this command on `target`; return False to stop serving."""

@dataclass(frozen=True)
class RunJob[Request, Answer](QueuedJob[Request], ZygoteCommand[Request, Answer]):
    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.enqueue_job(self)
        return True

@dataclass(frozen=True)
class InterruptJob[Request, Answer](ZygoteCommand[Request, Answer]):
    job_id: str
    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.interrupt(self.job_id)
        return True

@dataclass(frozen=True)
class StopZygote[Request, Answer](ZygoteCommand[Request, Answer]):
    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.stop_all()
        return False

WorkerAdmission = declare_record('WorkerAdmission', [('peak_kib', 'int')])

class WorkerEvent[Answer](ABC):
    @abstractmethod
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None: ...

@dataclass(frozen=True)
class ReportedProgress[Answer](WorkerEvent[Answer]):
    progress: HeavyRunProgress
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None: zygote.server.send(ProgressedJob[Answer](running.job.job_id, self.progress))

@dataclass(frozen=True)
class CompletedWork[Answer](WorkerEvent[Answer]):
    answer: Answer
    produced: ProducedReuse
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        zygote._reap(running)
        self.produced.absorb()
        zygote.server.send(FinishedJob(running.job.job_id, self.answer))

@dataclass(frozen=True)
class LookupWarmBuild[Answer](WorkerEvent[Answer]):
    key: ForkPointKey
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        if (slot := zygote.warm_builds.lookup(self.key, running.pid, running.answers.send)) is None:
            running.answers.send(WarmBuildSeedRequired())
            return
        zygote._attach_baseline(running, slot)

@dataclass(frozen=True)
class RequestedWarmBuild[Answer](WorkerEvent[Answer]):
    seed: ForkPointSeed
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None: zygote._attach_baseline(running, zygote.warm_builds.request(self.seed, running.pid, running.answers.send))

@dataclass(frozen=True)
class ReleasedWarmBuild[Answer](WorkerEvent[Answer]):
    key: ForkPointKey
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        zygote.admission.observe()
        if self.key in running.leases: running.release_baseline(self.key)

@dataclass
class BrokeredWarmBuild[Answer](ForkPointBuild):
    channel: Connection
    _exchange: RLock = field(default_factory=RLock)
    def _receive_build(self) -> ForkPointBuild:
        if not isinstance((reply := self.channel.recv()), ForkPointBuild): raise TypeError(f'Expected a fork-point build, got {type(reply).__name__}')
        return reply
    def start_compared(self, key: ForkPointKey, head: SourceState, base: SourceState, *, baseline_inputs: PythonModuleInputs | None=None, on_finish: Callable[[], None] | None=None) -> PendingTypeComparison:
        def _release() -> None:
            with self._exchange: self.channel.send(ReleasedWarmBuild[Answer](key))
            if on_finish is not None: on_finish()
        with self._exchange:
            self.channel.send(LookupWarmBuild[Answer](key))
            reply = self._receive_build()
            seed_inputs = PythonModuleInputs.current() if baseline_inputs is None else baseline_inputs
            def start_seed() -> Callable[[], ForkPointBuild]:
                self.channel.send(RequestedWarmBuild[Answer](ForkPointSeed(key, TextState(base.state), seed_inputs)))
                return self._receive_build
            try: return reply.resolve_brokered_start(key, head, base, start_seed, baseline_inputs=baseline_inputs, on_finish=_release)
            except BaseException:
                _release()
                raise
    def compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
    ) -> tuple[TypeErrors, TypeErrors, ForkPointSeed | None]:
        # One owned channel has no request-id multiplexing: replies cannot cross callers.
        with self._exchange:
            self.channel.send(LookupWarmBuild[Answer](key))
            reply = self._receive_build()
            try:
                seed_inputs = (
                    PythonModuleInputs.current()
                    if baseline_inputs is None
                    else baseline_inputs
                )
                def send_seed() -> ForkPointBuild:
                    self.channel.send(RequestedWarmBuild[Answer](ForkPointSeed(
                        key, TextState(base.state), seed_inputs,
                    )))
                    return self._receive_build()
                return reply.resolve_brokered(
                    key, head, base, send_seed, baseline_inputs=baseline_inputs
                )
            finally: self.channel.send(ReleasedWarmBuild[Answer](key))

_FORK_RESIDENT_OP = b'F'
_REAP_RESIDENT_OP = b'R'
_STILL_RUNNING_CODE = -2147483648
_RETAINED_RESIDENT_EXIT_CODES = 64

@dataclass
class Zygote[Request, Answer](JobCommandTarget[Request, Answer]):
    server: NonBlockingConnection
    run: Callable[[Request], Answer]
    """Runs one request in the worker and returns its answer."""
    failed: Callable[[str], Answer]
    """The answer for a worker that died without one."""
    admission: JobAdmission[Request] = field(default_factory=JobAdmission)
    warm_builds: WarmBuildPool = field(default_factory=WarmBuildPool)
    reservations: HostMemoryReservations = field(default_factory=HostMemoryReservations.here)
    spawn_channel: socket.socket | None = None
    spawn_resident: Callable[[int], None] | None = None
    _forked_residents: dict[int, int | None] = field(default_factory=dict)
    _low_memory_ticks: int = 0
    poll_seconds: ClassVar[float] = 1.0
    """How often waiting jobs are reconsidered while nothing arrives: memory frees on its own."""
    observe_interval_seconds: ClassVar[float] = 0.25
    """Minimum interval between /proc memory observations while draining bursty pipe traffic."""
    low_memory_kill_ticks: ClassVar[int] = 10
    """Consecutive 1 s polls below `HostMemory.critical_floor_kib()` before terminating largest worker."""
    def enqueue_job(self, command: RunJob[Request, Answer]) -> None:
        self.admission.waiting.append(command)
        forecast_kib = self._forecast(command)
        lane = command.effective_lane(forecast_kib)
        reservations = self.reservations.snapshot()
        progress = QueuedMemoryProgress(forecast_kib=forecast_kib, host_budget_kib=lane.budget_kib(HostMemory.read()), reserved_growth_kib=lane.reserved_growth_kib(reservations), lane=lane)
        self.server.send(ProgressedJob[Answer](command.job_id, progress))
    def _handle_server_poll(self, mask: int) -> tuple[bool, bool]:
        if mask & select.POLLOUT:
            try: self.server.flush()
            except (BrokenPipeError, EOFError, OSError):
                self.stop_all()
                return False, True
        if not (mask & (select.POLLIN | select.POLLHUP | select.POLLERR)): return True, False
        try: messages, eof = self.server.drain_messages()
        except (BrokenPipeError, EOFError, OSError):
            self.stop_all()
            return False, True
        changed = False
        for message in messages:
            if not isinstance(message, ZygoteCommand): raise TypeError(f"Expected a zygote command, got {type(message).__name__}")
            changed = True
            if not message.apply(self): return False, True
        if eof:
            self.stop_all()
            return False, True
        return True, changed
    def _handle_worker_poll(self, running: RunningJob[Request], mask: int) -> tuple[bool, bool]:
        if running.pid not in self.admission.running: return (True, False)
        if mask & select.POLLOUT:
            try: running.answers.flush()
            except (BrokenPipeError, EOFError, OSError):
                self._kill_and_reap(running)
                self.server.send(FinishedJob(running.job.job_id, self.failed('its worker disconnected before receiving reply')))
                return (True, True)
        return (True, False) if not mask & (select.POLLIN | select.POLLHUP | select.POLLERR) else (True, self._drain_worker(running))
    def _handle_seed_poll(self, slot: WarmBuildSlot, mask: int) -> tuple[bool, bool]:
        slot.advance()
        self._deliver(slot)
        return (True, True)
    def _reap_forked_residents(self) -> None:
        for pid, code in tuple(self._forked_residents.items()):
            if code is not None: continue
            try: waited, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                self._forked_residents[pid] = 0
                continue
            if waited == pid: self._forked_residents[pid] = os.waitstatus_to_exitcode(status)
        if len(self._forked_residents) > _RETAINED_RESIDENT_EXIT_CODES:
            for old_pid in [p for p, c in self._forked_residents.items() if c is not None][:-_RETAINED_RESIDENT_EXIT_CODES]: self._forked_residents.pop(old_pid, None)
    def _poll_forked_resident(self, pid: int) -> int | None:
        self._reap_forked_residents()
        if pid not in self._forked_residents:
            try: waited, status = os.waitpid(pid, os.WNOHANG)
            except ChildProcessError: return 0
            return os.waitstatus_to_exitcode(status) if waited == pid else None
        if (code := self._forked_residents[pid]) is not None: self._forked_residents.pop(pid, None)
        return code
    def _handle_spawn_poll(self, mask: int) -> tuple[bool, bool]:
        if self.spawn_channel is None or not mask & (select.POLLIN | select.POLLHUP | select.POLLERR): return (True, False)
        try: data, fds, _flags, _addr = socket.recv_fds(self.spawn_channel, 16, 1)
        except OSError:
            self.spawn_channel.close()
            self.spawn_channel = None
            return (True, False)
        if not data:
            for fd in fds: os.close(fd)
            self.spawn_channel.close()
            self.spawn_channel = None
            return (True, False)
        if (op := data[:1]) == _FORK_RESIDENT_OP:
            if not fds or self.spawn_resident is None:
                for fd in fds: os.close(fd)
                self.spawn_channel.sendall(struct.pack('!i', -1))
                return (True, False)
            for extra in fds[1:]: os.close(extra)
            self._reap_forked_residents()
            worker_fd = fds[0]
            assert self.spawn_resident is not None
            previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR1, signal.SIGUSR2})
            try: pid = os.fork()
            except BaseException:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
                os.close(worker_fd)
                raise
            if pid == 0:
                self.server.close()
                if self.spawn_channel is not None: self.spawn_channel.close()
                for running in self.admission.running.values(): running.answers.close()
                for pipe in self.warm_builds.waitables(): pipe.close()
                try:
                    os.setsid()
                    self.spawn_resident(worker_fd)
                except BaseException:
                    traceback.print_exc()
                    os._exit(1)
                os._exit(0)
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
            os.close(worker_fd)
            self._forked_residents[pid] = None
            pid = pid
            self.spawn_channel.sendall(struct.pack('!i', pid))
            return (True, False)
        for fd in fds: os.close(fd)
        if op == _REAP_RESIDENT_OP and len(data) >= 5:
            pid, = struct.unpack('!i', data[1:5])
            code = self._poll_forked_resident(pid)
            self.spawn_channel.sendall(struct.pack('!i', _STILL_RUNNING_CODE if code is None else code))
            return (True, False)
        self.spawn_channel.sendall(struct.pack('!i', -1))
        return (True, False)
    def _reap_disconnected_callers(self) -> None:
        for queued in list(self.admission.waiting):
            if queued.caller_exited():
                self.admission.waiting.remove(queued)
                self.server.send(FinishedJob(queued.job_id, self.failed('cancelled: submitting client exited')))
        for queued, position in self.admission.expire_waiters(time.monotonic()):
            self.server.send(FinishedJob(queued.job_id, self.failed(f'cancelled: queue deadline exceeded at position {position} in lane {queued.admission_lane.lane_name}')))
        for running in list(self.admission.running.values()):
            if running.job.caller_exited():
                self._kill_and_reap(running)
                self.server.send(FinishedJob(running.job.job_id, self.failed('cancelled: submitting client exited')))
    def serve(self) -> None:
        last_observed = 0.0
        timeout_ms = int(self.poll_seconds * 1000)
        try:
            while True:
                _poller = select.poll()
                _targets: dict[int, Callable[[int], tuple[bool, bool]]] = {}
                server_fd = self.server.fileno()
                _poller.register(server_fd, select.POLLIN | (select.POLLOUT if self.server.has_pending_write() else 0))
                _targets[server_fd] = self._handle_server_poll
                if self.spawn_channel is not None:
                    spawn_fd = self.spawn_channel.fileno()
                    _poller.register(spawn_fd, select.POLLIN)
                    _targets[spawn_fd] = self._handle_spawn_poll
                for _running in self.admission.running.values():
                    _fd = _running.answers.fileno()
                    _poller.register(_fd, select.POLLIN | (select.POLLOUT if _running.answers.has_pending_write() else 0))
                    _targets[_fd] = partial(self._handle_worker_poll, _running)
                for seed_pipe, _slot in self.warm_builds.waitables().items():
                    _fd = seed_pipe.fileno()
                    _poller.register(_fd, select.POLLIN)
                    _targets[_fd] = partial(self._handle_seed_poll, _slot)
                poller, targets = (_poller, _targets)
                events = poller.poll(timeout_ms)
                state_changed = False
                for fd, mask in events:
                    if (handler := targets.get(fd)) is None: raise RuntimeError('The zygote received readiness from an unregistered channel')
                    keep_serving, changed = handler(mask)
                    if not keep_serving: return
                    if changed: state_changed = True
                now = monotonic()
                if not events or now - last_observed >= self.observe_interval_seconds:
                    self._reap_forked_residents()
                    self._reap_disconnected_callers()
                    self.admission.observe()
                    for running in self.admission.running.values(): self.reservations.observe(running.job.job_id, running.owner, running.remaining_growth_kib())
                    self._enforce_memory_budget()
                    last_observed = now
                if state_changed or not events:
                    for slot in tuple(self.warm_builds.slots.values()):
                        if not slot.build.needs_seed or not slot.users: continue
                        slot.start((self.server.raw, *(job.answers.raw for job in self.admission.running.values()), *self.warm_builds.waitables()))
                        progress = slot.build.progress(slot.key)
                        for pid in slot.waiting: self.server.send(ProgressedJob[Answer](self.admission.running[pid].job.job_id, progress))
                    self._start_admitted()
                    while self.warm_builds.evict_idle(expired_only=True, before_drop=self._revoke_baseline):
                        pass
        except (BrokenPipeError, EOFError, OSError): pass
        finally: self.stop_all()
    def interrupt(self, job_id: str) -> None:
        for queued in list(self.admission.waiting):
            if queued.job_id == job_id:
                self.admission.waiting.remove(queued)
                self.server.send(FinishedJob(job_id, self.failed('cancelled')))
                return
        for running in list(self.admission.running.values()):
            if running.job.job_id == job_id:
                self._kill_and_reap(running)
                self.server.send(FinishedJob(job_id, self.failed('cancelled')))
                return
    def stop_all(self) -> None:
        for running in list(self.admission.running.values()): self._kill_and_reap(running)
        self.warm_builds.close()
        if self.spawn_channel is not None:
            try: self.spawn_channel.close()
            except OSError: pass
            self.spawn_channel = None
        self._reap_forked_residents()
    def _enforce_memory_budget(self, read_memory: Callable[[], HostMemory]=HostMemory.read) -> None:
        try: memory = read_memory()
        except OSError: return
        if memory.available_kib < HeavyAuditLane().effective_reserve_kib(memory):
            shed = False
            while self.warm_builds.evict_idle(expired_only=False, before_drop=self._revoke_baseline):
                shed = True
            if ResultReuse.clear() > 0: shed = True
            if shed:
                gc.collect()
                try: memory = read_memory()
                except OSError: return
        if (worker_cap_kib := memory.max_worker_kib()) > 0:
            for running in list(self.admission.running.values()):
                if running.current_kib > worker_cap_kib:
                    self._terminate_for_memory(running, f'worker PSS {running.current_kib / 1048576:.2f} GiB exceeded per-worker ceiling {worker_cap_kib / 1048576:.2f} GiB (host MemAvailable {memory.available_kib / 1048576:.2f} GiB)')
                    try: memory = read_memory()
                    except OSError: return
        if not self.admission.running:
            self._low_memory_ticks = 0
            return
        emergency_kib = memory.emergency_floor_kib()
        critical_kib = memory.critical_floor_kib()
        if memory.available_kib < emergency_kib:
            self._low_memory_ticks = 0
            victim = max(self.admission.running.values(), key=lambda item: (item.current_kib, item.peak_kib))
            self._terminate_for_memory(victim, f'host MemAvailable {memory.available_kib / 1048576:.2f} GiB dropped below emergency floor {emergency_kib / 1048576:.2f} GiB (victim PSS {victim.current_kib / 1048576:.2f} GiB)')
            return
        if memory.available_kib < critical_kib:
            self._low_memory_ticks += 1
            if self._low_memory_ticks >= self.low_memory_kill_ticks:
                self._low_memory_ticks = 0
                victim = max(self.admission.running.values(), key=lambda item: (item.current_kib, item.peak_kib))
                self._terminate_for_memory(victim, f'host MemAvailable {memory.available_kib / 1048576:.2f} GiB stayed below safety floor {critical_kib / 1048576:.2f} GiB for {self.low_memory_kill_ticks}s (victim PSS {victim.current_kib / 1048576:.2f} GiB)')
        else: self._low_memory_ticks = 0
    def _terminate_for_memory(self, running: RunningJob[Request], detail: str) -> None:
        running.job.memory_cost.remember_lower_bound(max(running.peak_kib, running.current_kib))
        self._kill_and_reap(running)
        while self.warm_builds.evict_idle(expired_only=False, before_drop=self._revoke_baseline):
            pass
        self.server.send(FinishedJob(running.job.job_id, self.failed(f'terminated by host memory watchdog: {detail}')))
    def _kill_and_reap(self, running: RunningJob[Request]) -> None:
        try:
            # The leader is still our unreaped child, so its PID/group cannot
            # have been reused. SDK descendants and shared-seed head children
            # join this group; the shared seed itself does not.
            os.killpg(running.pid, signal.SIGKILL)
        except ProcessLookupError: pass
        self._reap(running, record_peak=False)
    def _start_admitted(self) -> None:
        self._reap_disconnected_callers()
        while self.admission.waiting:
            if (admitted := self.admission.next_job(self._forecast, self._reserve)) is not None:
                self._fork(*admitted)
                continue
            if not any((self.admission.has_slot(job, self._forecast(job)) for job in self.admission.waiting)) or not self.warm_builds.evict_idle(expired_only=False, before_drop=self._revoke_baseline): return
    def _revoke_baseline(self, slot: WarmBuildSlot) -> None:
        for running in self.admission.running.values():
            running.revoke_baseline(slot)
            self.reservations.observe(running.job.job_id, running.owner, running.remaining_growth_kib())
    def _reserve(self, job: QueuedJob[Request], lane: AdmissionLane, forecast_kib: int) -> bool: return self.reservations.claim(job.job_id, job.repository, forecast_kib, lane=lane, directory=job.directory, read_memory=HostMemory.read)
    def _forecast(self, job: QueuedJob[Request]) -> int: return job.memory_cost.forecast_kib(resident_kib(os.getpid()))
    def _fork(self, job: QueuedJob[Request], lane: AdmissionLane, forecast_kib: int) -> None:
        answers, sender = Pipe(duplex=True)
        try: pid = os.fork()
        except BaseException:
            answers.close()
            sender.close()
            self.reservations.release(job.job_id, ProcessIdentity.current())
            raise
        if pid == 0:
            answers.close()
            self.server.close()
            if self.spawn_channel is not None: self.spawn_channel.close()
            for running in self.admission.running.values(): running.answers.close()
            for pipe in self.warm_builds.waitables(): pipe.close()
            try:
                if not isinstance((grant := sender.recv()), WorkerAdmission): raise TypeError(f'Expected worker admission, got {type(grant).__name__}')
                channel_lock = RLock()
                ForkPointTypes.use(BrokeredWarmBuild[Answer](sender, channel_lock))
                def _send_progress(progress: HeavyRunProgress) -> None:
                    with channel_lock: sender.send(ReportedProgress[Answer](progress))
                HeavyRunProgress.publish_through(_send_progress)
                WorkerMemoryBudget.admit(grant.peak_kib)
                answer = self.run(job.request)
                flush_family_sqlite_stores()
                with channel_lock: sender.send(CompletedWork(answer, ResultReuse.produced()))
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        sender.close()
        try:
            os.setpgid(pid, pid)
            owner = ProcessIdentity.for_pid(pid)
            self.reservations.delegate(job.job_id, owner)
        except BaseException:
            answers.close()
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            self.reservations.release(job.job_id, ProcessIdentity.current())
            raise
        answers_channel = NonBlockingConnection(answers)
        self.admission.running[pid] = RunningJob(job, owner, answers_channel, forecast_kib, lane=lane)
        answers_channel.send(WorkerAdmission(forecast_kib))
        self.server.send(ProgressedJob[Answer](job.job_id, RunningProgress()))
    def _drain_worker(self, running: RunningJob[Request]) -> bool:
        try: messages, eof = running.answers.drain_messages()
        except (BrokenPipeError, EOFError, OSError):
            status = self._reap(running)
            self.server.send(FinishedJob(running.job.job_id, self.failed(f'its worker exited with status {status} before answering')))
            return True
        changed = False
        for event in messages:
            if running.pid not in self.admission.running: return True
            if not isinstance(event, WorkerEvent): raise TypeError(f'Expected a worker event, got {type(event).__name__}')
            changed = True
            event.apply(self, running)
        if eof and running.pid in self.admission.running:
            status = self._reap(running)
            self.server.send(FinishedJob(running.job.job_id, self.failed(f'its worker exited with status {status} before answering')))
            return True
        return changed
    def _attach_baseline(self, running: RunningJob[Request], slot: WarmBuildSlot) -> None:
        running.borrow_baseline(slot)
        self._deliver(slot)
        if running.pid in slot.waiting: self.server.send(ProgressedJob[Answer](running.job.job_id, slot.build.progress(slot.key)))
    def _deliver(self, slot: WarmBuildSlot) -> None:
        waiting = slot.waiting.copy()
        for pid in slot.deliver():
            running = self.admission.running[pid]
            self._kill_and_reap(running)
            self.server.send(FinishedJob(running.job.job_id, self.failed('worker disconnected from its warm build')))
        for pid in waiting - slot.waiting:
            if (running := self.admission.running.get(pid)) is not None: self.server.send(ProgressedJob[Answer](running.job.job_id, slot.build.progress(slot.key)))
    def _reap(self, running: RunningJob[Request], *, record_peak: bool = True) -> int:
        for key in tuple(running.leases): running.release_baseline(key)
        running.answers.close()
        _, status, usage = os.wait4(running.pid, 0)
        del self.admission.running[running.pid]
        self.reservations.release(running.job.job_id, running.owner)
        if record_peak and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0: running.job.memory_cost.remember_peak(max(running.peak_kib, usage.ru_maxrss))
        return status

def run_zygote[Request, Answer](zygote_end: Connection, run: Callable[[Request], Answer], failed: Callable[[str], Answer], warm: Callable[[], None], *, spawn_channel: socket.socket | None=None, spawn_resident: Callable[[int], None] | None=None) -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGUSR1, signal.SIGUSR2})
    try:
        warm()
        Zygote(NonBlockingConnection(zygote_end), run, failed, spawn_channel=spawn_channel, spawn_resident=spawn_resident).serve()
    finally:
        flush_family_sqlite_stores()
        os._exit(0)
