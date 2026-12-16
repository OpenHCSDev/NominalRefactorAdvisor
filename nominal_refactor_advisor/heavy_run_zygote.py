"""The heavy-run server's worker parent: one warm, single-threaded process that forks each job.

#977 ran every heavy job inside the server process, one at a time, because a job changes
process-wide state (`chdir`, `sys.argv`, stdout). One slot for the host made a 4 s gate wait 3-11
minutes behind other repositories' runs (pm-nra-zero, #nra 31386). Tristan (#model 31403): at
least one slot per channel, about three at once while memory allows.

So the server forks this zygote at startup, before ZMQRuntime starts any thread (forking a
process with live threads leaves the child holding locks nobody will release). The zygote warms
imports and result reuse, freezes its permanent GC generation, reads `ZygoteCommand`s from the
server over a pipe, and forks one worker per admitted job; the worker shares the zygote's imports
and kept results copy-on-write, runs the job, sends its answer and newly computed reuse entries
back, and exits.

Admission (`JobAdmission`) decides in this one place, delegating per-lane rules to `AdmissionLane`:
- `HeavyAuditLane` (default): at most one job per repository across all worktrees, up to 3 concurrent
  heavy jobs, preserving 15% physical RAM after all live reservations;
- `CodemodFastLane` (bounded AST codemods <= 1.25 GiB forecast): at most one codemod per worktree
  directory, up to 2 concurrent fast-lane jobs, preserving max(512 MiB, 5% RAM) after fast-lane
  reservations, prioritized ahead of queued heavy audits (larger codemods demote to `HeavyAuditLane`);
- waiting jobs are served by lane priority and round-robin by channel within each lane.

A supported exact workload retains its own high-water mark; unsupported reader
 domains keep the repository high-water fallback (`HeavyJobMemoryCost`).
"""

from __future__ import annotations

import gc
import os
import select
import signal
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
from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    HeavyAuditLane,
    HostMemory,
    HostMemoryReservations,
)
from nominal_refactor_advisor.heavy_run_progress import (
    HeavyRunProgress, QueuedMemoryProgress, RunningProgress,
)

from nominal_refactor_advisor.fork_point_types import (
    ForkPointBuild,
    ForkPointKey,
    ForkPointSeed,
    ForkPointTypes,
    PendingTypeComparison,
    WarmBuildPool,
    WarmBuildSeedRequired,
    WarmBuildSlot,
)
from nominal_refactor_advisor.result_reuse import ProducedReuse, ResultReuse
from nominal_refactor_advisor.type_checker_session import SourceState, TextState, TypeErrors
from nominal_refactor_advisor.worker_plan import ProcessTreeMemory, WorkerMemoryBudget, WorkerMemoryCost


class HeavyJobMemoryCost(WorkerMemoryCost):
    """A repository's whole-job high-water mark, shared by its worktrees and kept
    apart from the per-detector-worker peaks a scan records."""

    _RECORD_DIRECTORY = "heavy-job-peak"
    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 3
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 4

    def forecast_kib(self, parent_resident_kib: int) -> int:
        """The measured peak, or a fork grown by a fifth before any."""
        return max(parent_resident_kib * 6 // 5, self._remembered_kib())

    def _store_peak(self, recorded: int) -> None:
        self._session_peaks[self.record] = recorded
        self.record.parent.mkdir(parents=True, exist_ok=True)
        staged = self.record.with_suffix(f".{os.getpid()}")
        staged.write_text(str(recorded), encoding="ascii")
        staged.replace(self.record)

    def remember_peak(self, peak: int) -> None:
        """Snap upward immediately on a higher clean peak; decay gently downward
        when clean runs stay well below an older spike so a one-off cold-seed run
        cannot pin the scheduler forecast at multiple GiB forever."""
        if peak <= 0:
            return
        current = max(self._session_peaks.get(self.record, 0), self._remembered_kib())
        if current <= 0 or peak >= current:
            recorded = peak
        else:
            num = self._DOWNWARD_DECAY_NUMERATOR
            den = self._DOWNWARD_DECAY_DENOMINATOR
            recorded = max(peak, (current * num + peak * (den - num)) // den)
        self._store_peak(recorded)


@dataclass(frozen=True)
class WorkloadMemoryCost(HeavyJobMemoryCost):
    """One supported workload cohort, respecting its lane's repository-peak sharing policy."""

    _DOWNWARD_DECAY_NUMERATOR: ClassVar[int] = 1
    _DOWNWARD_DECAY_DENOMINATOR: ClassVar[int] = 2

    repository_cost: HeavyJobMemoryCost
    cold_cap_kib: int = HeavyAuditLane.cold_fallback_cap_kib
    shares_repo_peak: bool = True

    @classmethod
    def for_workload(
        cls,
        repository: str,
        identity: str,
        *,
        lane: AdmissionLane = HeavyAuditLane(),
    ) -> WorkloadMemoryCost:
        repository_cost = HeavyJobMemoryCost.at(repository)
        record = HeavyJobMemoryCost.at(
            f'nra-workload-v1:{repository}:{identity}'
        ).record
        return cls(
            record,
            repository_cost,
            cold_cap_kib=lane.cold_fallback_cap_kib,
            shares_repo_peak=lane.shares_repo_peak_history,
        )

    def forecast_kib(self, parent_resident_kib: int) -> int:
        """Use this workload's remembered peak, or its lane's bounded cold forecast."""
        measured = max(self._session_peaks.get(self.record, 0), self._remembered_kib())
        if measured > 0:
            return max(parent_resident_kib * 6 // 5, measured)
        cold_floor = max(parent_resident_kib * 6 // 5, self.cold_cap_kib)
        if not self.shares_repo_peak:
            return cold_floor
        repo_peak = self.repository_cost.forecast_kib(parent_resident_kib)
        return min(repo_peak, cold_floor)

    def remember_peak(self, peak: int) -> None:
        super().remember_peak(peak)
        if self.shares_repo_peak:
            self.repository_cost.remember_peak(peak)


def repository_of(directory: str) -> str:
    """The repository a directory belongs to, as its git common directory: every worktree of one
    repository answers the same. A directory outside any repository is its own."""

    for candidate in (Path(directory), *Path(directory).parents):
        dot_git = candidate / ".git"
        if dot_git.is_dir():
            return str(dot_git.resolve())
        if dot_git.is_file():
            pointer = dot_git.read_text().partition("gitdir:")[2].strip()
            git_dir = (candidate / pointer).resolve()
            return str(git_dir.parent.parent if git_dir.parent.name == "worktrees" else git_dir)
    return directory


def resident_kib(pid: int) -> int:
    """A process's resident size now, or 0 once it is gone."""

    try:
        status = Path(f"/proc/{pid}/status").read_text()
    except FileNotFoundError:
        return 0
    line = next((line for line in status.splitlines() if line.startswith("VmRSS:")), "VmRSS: 0")
    return int(line.split()[1])


@dataclass(frozen=True)
class QueuedJob[Request]:
    """A job the server handed over: its id there, where it runs, and the request to run."""

    job_id: str
    directory: str
    request: Request
    memory_workload_identity: str | None = None
    admission_lane: AdmissionLane = HeavyAuditLane()

    @cached_property
    def repository(self) -> str:
        return repository_of(self.directory)

    def effective_lane(self, forecast_kib: int) -> AdmissionLane:
        return self.admission_lane.effective_for(forecast_kib)

    def channel_for(self, lane: AdmissionLane) -> str:
        return lane.channel_for(self.repository, self.directory)

    @cached_property
    def memory_cost(self) -> HeavyJobMemoryCost:
        # The server derives this once through the original request authority.
        # The generic zygote never imports a concrete request or reads its corpus.
        if self.memory_workload_identity is not None:
            return WorkloadMemoryCost.for_workload(
                self.repository,
                self.memory_workload_identity,
                lane=self.admission_lane,
            )
        return HeavyJobMemoryCost.at(self.repository)


@dataclass(frozen=True)
class WarmBuildLease:
    """A job's baseline memory contribution, retained after its borrow ends.

    Ending a borrow permits eviction; it does not free resident baseline pages.
    The slot's build owns those pages until its dropped transition releases them.
    """

    slot: WarmBuildSlot
    initial_kib: int
    capacity_credit_kib: int = 0

    def growth_kib(self, baseline_kib: int) -> int:
        return max(0, baseline_kib - self.initial_kib)

    def borrowed(self, slot: WarmBuildSlot) -> WarmBuildLease:
        initial = self.initial_kib if slot is self.slot else slot.build.memory_kib()
        credit = self.capacity_credit_kib if slot is self.slot else 0
        return BorrowedWarmBuildLease(slot, initial, credit)

    def released(self, pid: int) -> WarmBuildLease:
        return self


class BorrowedWarmBuildLease(WarmBuildLease):
    """A live borrow also prevents the pool from evicting its baseline."""

    def released(self, pid: int) -> WarmBuildLease:
        self.slot.release(pid)
        return ReleasedWarmBuildLease(self.slot, self.initial_kib, self.capacity_credit_kib)


class ReleasedWarmBuildLease(WarmBuildLease):
    """Only memory attribution remains; the pool may evict this baseline."""


class NonBlockingConnection:
    """Non-blocking framed IPC endpoint compatible with `multiprocessing.connection.Connection`.

    Uses the exact 4-byte (or -1 + 8-byte) length-prefixed `_ForkingPickler` wire framing
    of `Connection`, while setting `O_NONBLOCK` on this endpoint only. Outbound writes queue
    in memory and flush on `POLLOUT`; inbound reads buffer incrementally on `POLLIN`. The
    single-threaded zygote therefore never blocks on a full socketpair buffer regardless of
    payload size or peer read timing.
    """

    _SMALL_FRAME_LIMIT: ClassVar[int] = 16_384
    _READ_CHUNK_BYTES: ClassVar[int] = 65_536

    def __init__(self, conn: Connection) -> None:
        self._conn = conn
        self._fd = conn.fileno()
        os.set_blocking(self._fd, False)
        self._outbox: deque[memoryview] = deque()
        self._inbox = bytearray()
        self._closed = False

    @property
    def raw(self) -> Connection:
        return self._conn

    def fileno(self) -> int:
        return self._fd

    def has_pending_write(self) -> bool:
        return bool(self._outbox)

    def send(self, obj: object) -> None:
        if self._closed:
            raise OSError("handle is closed")
        payload = memoryview(ForkingPickler.dumps(obj))
        size = len(payload)
        if size > 0x7FFFFFFF:
            self._outbox.append(memoryview(struct.pack("!iQ", -1, size)))
            self._outbox.append(payload)
        elif size <= self._SMALL_FRAME_LIMIT:
            self._outbox.append(memoryview(struct.pack("!i", size) + payload.tobytes()))
        else:
            self._outbox.append(memoryview(struct.pack("!i", size)))
            self._outbox.append(payload)
        self.flush()

    def flush(self) -> None:
        while self._outbox:
            chunk = self._outbox[0]
            try:
                written = os.write(self._fd, chunk)
            except BlockingIOError:
                return
            if written <= 0:
                raise BrokenPipeError("zero-byte write on non-blocking IPC channel")
            if written >= len(chunk):
                self._outbox.popleft()
            else:
                self._outbox[0] = chunk[written:]

    def drain_messages(self) -> tuple[list[object], bool]:
        eof = False
        while True:
            try:
                chunk = os.read(self._fd, self._READ_CHUNK_BYTES)
            except BlockingIOError:
                break
            if not chunk:
                eof = True
                break
            self._inbox.extend(chunk)
        messages: list[object] = []
        offset = 0
        available = len(self._inbox)
        while available - offset >= 4:
            (size,) = struct.unpack_from("!i", self._inbox, offset)
            header_len = 4
            if size == -1:
                if available - offset < 12:
                    break
                (size,) = struct.unpack_from("!Q", self._inbox, offset + 4)
                header_len = 12
            if size < 0:
                raise ValueError(f"Corrupt IPC frame length: {size}")
            frame_end = offset + header_len + size
            if available < frame_end:
                break
            with memoryview(self._inbox)[offset + header_len : frame_end] as frame:
                messages.append(ForkingPickler.loads(frame))
            offset = frame_end
        if offset:
            del self._inbox[:offset]
        return messages, eof

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._outbox.clear()
        self._inbox.clear()
        self._conn.close()


@dataclass
class RunningJob[Request]:
    """A forked worker running one job, and the peak it was admitted at."""

    job: QueuedJob[Request]
    owner: ProcessIdentity
    answers: NonBlockingConnection
    forecast_kib: int
    lane: AdmissionLane = HeavyAuditLane()
    peak_kib: int = 0
    current_kib: int = 0
    leases: dict[ForkPointKey, WarmBuildLease] = field(default_factory=dict)

    @property
    def pid(self) -> int:
        return self.owner.pid

    @property
    def channel(self) -> str:
        return self.job.channel_for(self.lane)

    def observe(
        self, peak_sample_kib: int, own_kib: int, shared_credits: dict[ForkPointKey, int],
    ) -> None:
        """Keep conservative job peaks separate from uniquely charged shared pages."""
        self.current_kib = own_kib
        for key, credit in shared_credits.items():
            self.leases[key] = replace(self.leases[key], capacity_credit_kib=credit)
            self.current_kib += credit
        self.peak_kib = max(self.peak_kib, peak_sample_kib)
        self.forecast_kib = max(
            self.forecast_kib,
            self.job.memory_cost.forecast_kib(peak_sample_kib),
        )

    def remaining_growth_kib(self) -> int:
        return max(0, self.forecast_kib - self.current_kib)

    def borrow_baseline(self, slot: WarmBuildSlot) -> None:
        key = slot.key
        if key not in self.leases:
            self.leases[key] = BorrowedWarmBuildLease(slot, slot.build.memory_kib())
        else:
            previous = self.leases[key]
            self.leases[key] = previous.borrowed(slot)
            self.current_kib += self.leases[key].capacity_credit_kib - previous.capacity_credit_kib

    def revoke_baseline(self, slot: WarmBuildSlot) -> None:
        """Revoke only this slot's last credit before its physical pages are freed."""
        key = slot.key
        if key in self.leases and self.leases[key].slot is slot:
            self.current_kib -= self.leases[key].capacity_credit_kib
            del self.leases[key]

    def release_baseline(self, key: ForkPointKey) -> None:
        self.leases[key] = self.leases[key].released(self.pid)


@dataclass
class JobMemoryObservation[Request]:
    """One sample's distinct peak and host-capacity projections for a job."""

    running: RunningJob[Request]
    own_kib: int
    shared_growth_kib: int = 0
    shared_credits: dict[ForkPointKey, int] = field(default_factory=dict)

    def apply(self) -> None:
        self.running.observe(
            self.own_kib + self.shared_growth_kib, self.own_kib, self.shared_credits,
        )


@dataclass(frozen=True)
class BaselineMemoryClaim[Request]:
    job: JobMemoryObservation[Request]
    key: ForkPointKey
    growth_kib: int

    def allocate(self, credited_kib: int, requested_kib: int) -> None:
        self.job.shared_credits[self.key] = self.growth_kib * credited_kib // max(1, requested_kib)


@dataclass
class BaselineMemoryObservation[Request]:
    """Sample each shared process tree once; never credit its pages twice."""

    current_kib: int
    claims: list[BaselineMemoryClaim[Request]] = field(default_factory=list)

    def claim(self, job: JobMemoryObservation[Request], key: ForkPointKey, growth_kib: int) -> None:
        job.shared_growth_kib += growth_kib
        self.claims.append(BaselineMemoryClaim(job, key, growth_kib))

    def apply(self) -> None:
        requested = sum(claim.growth_kib for claim in self.claims)
        credited = min(self.current_kib, requested)
        for claim in self.claims:
            claim.allocate(credited, requested)


@dataclass
class JobAdmission[Request]:
    """Which waiting job starts next, decided in one place for every job on the host."""

    running: dict[int, RunningJob[Request]] = field(default_factory=dict)
    waiting: deque[QueuedJob[Request]] = field(default_factory=deque)
    served: deque[str] = field(default_factory=deque)
    """Channels in the order they last started a job: the least recent goes first."""

    def observe(self) -> None:
        """Linear in running jobs and their baseline claims, including released borrows."""
        baselines: dict[int, BaselineMemoryObservation[Request]] = {}
        jobs: list[JobMemoryObservation[Request]] = []
        for running in self.running.values():
            job = JobMemoryObservation(running, ProcessTreeMemory.read(running.pid).proportional_kib)
            jobs.append(job)
            for key, lease in running.leases.items():
                identity = id(lease.slot)
                if identity not in baselines:
                    baselines[identity] = BaselineMemoryObservation(lease.slot.build.memory_kib())
                baseline = baselines[identity]
                baseline.claim(job, key, lease.growth_kib(baseline.current_kib))
        for baseline in baselines.values():
            baseline.apply()
        for job in jobs:
            job.apply()

    def running_in_lane(self, lane: AdmissionLane) -> tuple[RunningJob[Request], ...]:
        return tuple(
            running for running in self.running.values()
            if lane.shares_slot_pool_with(running.lane)
        )

    def busy(self, channel: str, lane: AdmissionLane = HeavyAuditLane()) -> bool:
        return any(running.channel == channel for running in self.running_in_lane(lane))

    def has_slot(self, job: QueuedJob[Request], forecast_kib: int = 0) -> bool:
        lane = job.effective_lane(forecast_kib)
        channel = job.channel_for(lane)
        same_pool = self.running_in_lane(lane)
        return (
            not any(running.channel == channel for running in same_pool)
            and len(same_pool) < lane.slot_limit()
        )

    def admits(self, job: QueuedJob[Request], forecast_kib: int) -> bool:
        if not self.has_slot(job, forecast_kib):
            return False
        lane = job.effective_lane(forecast_kib)
        counted = [
            running
            for running in self.running.values()
            if lane.counts_growth_of(running.lane)
        ]
        growth = sum(running.remaining_growth_kib() for running in counted)
        required = lane.required_budget_kib(forecast_kib, has_active_counted=bool(counted))
        return lane.budget_kib(HostMemory.read()) - growth >= required

    def next_job(
        self,
        forecast: Callable[[QueuedJob[Request]], int],
        reserve: Callable[[QueuedJob[Request], AdmissionLane, int], bool],
    ) -> tuple[QueuedJob[Request], AdmissionLane, int] | None:
        """The waiting job to start now, prioritizing faster lanes and serving channels round-robin;
        the caller starts it before asking again."""

        order = {channel: index for index, channel in enumerate(self.served)}
        candidates = [
            (job, (cost := forecast(job)), (lane := job.effective_lane(cost)), job.channel_for(lane))
            for job in self.waiting
        ]
        candidates.sort(key=lambda item: (item[2].priority, order.get(item[3], -1)))
        for job, cost, lane, channel in candidates:
            if self.admits(job, cost) and reserve(job, lane, cost):
                self.waiting.remove(job)
                if channel in self.served:
                    self.served.remove(channel)
                self.served.append(channel)
                return job, lane, cost
        return None


class ZygoteReplyTarget[Answer](ABC):
    """The server receives completions and admission progress through one owned channel."""

    @abstractmethod
    def job_completed(self, job_id: str, answer: Answer) -> None: ...

    @abstractmethod
    def job_progressed(self, job_id: str, progress: HeavyRunProgress) -> None: ...


class ZygoteReply[Answer](ABC):
    @abstractmethod
    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None: ...


@dataclass(frozen=True)
class FinishedJob[Answer](ZygoteReply[Answer]):
    job_id: str
    answer: Answer

    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None:
        target.job_completed(self.job_id, self.answer)


@dataclass(frozen=True)
class ProgressedJob[Answer](ZygoteReply[Answer]):
    job_id: str
    progress: HeavyRunProgress

    def deliver(self, target: ZygoteReplyTarget[Answer]) -> None:
        target.job_progressed(self.job_id, self.progress)


class JobCommandTarget[Request, Answer](ABC):
    """Worker-process command target implemented by both `Zygote` and `ResidentAnalyzer`."""

    @abstractmethod
    def enqueue_job(self, command: RunJob[Request, Answer]) -> None: ...

    @abstractmethod
    def interrupt(self, job_id: str) -> None: ...

    @abstractmethod
    def stop_all(self) -> None: ...


class ZygoteCommand[Request, Answer](ABC):
    """A command the heavy-run server sends its worker backend over their pipe."""

    @abstractmethod
    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        """Carry out this command on `target`; return False to stop serving."""


@dataclass(frozen=True)
class RunJob[Request, Answer](ZygoteCommand[Request, Answer]):
    """Queue one heavy job for admission and execution."""

    job_id: str
    directory: str
    request: Request
    memory_workload_identity: str | None = None
    admission_lane: AdmissionLane = HeavyAuditLane()

    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.enqueue_job(self)
        return True


@dataclass(frozen=True)
class InterruptJob[Request, Answer](ZygoteCommand[Request, Answer]):
    """Cancel one waiting or running job, killing and reaping its worker if already forked."""

    job_id: str

    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.interrupt(self.job_id)
        return True


@dataclass(frozen=True)
class StopZygote[Request, Answer](ZygoteCommand[Request, Answer]):
    """Stop serving, killing and reaping every running worker so nothing is orphaned."""

    def apply(self, target: JobCommandTarget[Request, Answer]) -> bool:
        target.stop_all()
        return False


@dataclass(frozen=True)
class WorkerAdmission:
    """The parent has bound the host-wide capacity lease to this exact worker."""

    peak_kib: int


class WorkerEvent[Answer](ABC):
    """A worker's result or warm-baseline request over its owned duplex channel."""

    @abstractmethod
    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None: ...


@dataclass(frozen=True)
class ReportedProgress[Answer](WorkerEvent[Answer]):
    """Partial worker output on its existing channel; the job remains running."""

    progress: HeavyRunProgress

    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        zygote.server.send(ProgressedJob[Answer](running.job.job_id, self.progress))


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
    """Lightweight key-only probe so warm/disk-cached hits never pipe 30+ MB seed payloads."""

    key: ForkPointKey

    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        slot = zygote.warm_builds.lookup(self.key, running.pid, running.answers.send)
        if slot is None:
            running.answers.send(WarmBuildSeedRequired())
            return
        zygote._attach_baseline(running, slot)


@dataclass(frozen=True)
class RequestedWarmBuild[Answer](WorkerEvent[Answer]):
    seed: ForkPointSeed

    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        slot = zygote.warm_builds.request(self.seed, running.pid, running.answers.send)
        zygote._attach_baseline(running, slot)


@dataclass(frozen=True)
class ReleasedWarmBuild[Answer](WorkerEvent[Answer]):
    """The comparison has returned; later worker activity no longer borrows its baseline."""

    key: ForkPointKey

    def apply[Request](self, zygote: Zygote[Request, Answer], running: RunningJob[Request]) -> None:
        zygote.admission.observe()
        if self.key in running.leases:
            running.release_baseline(self.key)


@dataclass
class BrokeredWarmBuild[Answer](ForkPointBuild):
    """Ask the zygote for the keyed baseline before doing any cold compilation."""

    channel: Connection
    _exchange: RLock = field(default_factory=RLock)

    def _receive_build(self) -> ForkPointBuild:
        reply: ForkPointBuild = self.channel.recv()
        if not isinstance(reply, ForkPointBuild):
            raise TypeError(f'Expected a fork-point build, got {type(reply).__name__}')
        return reply

    def start_compared(
        self,
        key: ForkPointKey,
        head: SourceState,
        base: SourceState,
        *,
        baseline_inputs: PythonModuleInputs | None = None,
        on_finish: Callable[[], None] | None = None,
    ) -> PendingTypeComparison:
        def _release() -> None:
            with self._exchange:
                self.channel.send(ReleasedWarmBuild[Answer](key))
            if on_finish is not None:
                on_finish()

        with self._exchange:
            self.channel.send(LookupWarmBuild[Answer](key))
            reply = self._receive_build()
            seed_inputs = (
                PythonModuleInputs.current()
                if baseline_inputs is None
                else baseline_inputs
            )

            def start_seed() -> Callable[[], ForkPointBuild]:
                self.channel.send(RequestedWarmBuild[Answer](ForkPointSeed(
                    key, TextState(base.state), seed_inputs,
                )))
                return self._receive_build

            try:
                return reply.resolve_brokered_start(
                    key, head, base, start_seed,
                    baseline_inputs=baseline_inputs, on_finish=_release,
                )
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
            finally:
                self.channel.send(ReleasedWarmBuild[Answer](key))


@dataclass
class Zygote[Request, Answer](JobCommandTarget[Request, Answer]):
    """The single-threaded parent of every job's worker."""

    server: NonBlockingConnection
    run: Callable[[Request], Answer]
    """Runs one request in the worker and returns its answer."""
    failed: Callable[[str], Answer]
    """The answer for a worker that died without one."""
    admission: JobAdmission[Request] = field(default_factory=JobAdmission)
    warm_builds: WarmBuildPool = field(default_factory=WarmBuildPool)
    reservations: HostMemoryReservations = field(default_factory=HostMemoryReservations.here)
    _low_memory_ticks: int = 0

    poll_seconds: ClassVar[float] = 1.0
    """How often waiting jobs are reconsidered while nothing arrives: memory frees on its own."""
    observe_interval_seconds: ClassVar[float] = 0.25
    """Minimum interval between /proc memory observations while draining bursty pipe traffic."""
    low_memory_kill_ticks: ClassVar[int] = 10
    """Consecutive 1 s polls below `HostMemory.critical_floor_kib()` before terminating largest worker."""

    def enqueue_job(self, command: RunJob[Request, Answer]) -> None:
        job = QueuedJob(
            command.job_id,
            command.directory,
            command.request,
            command.memory_workload_identity,
            command.admission_lane,
        )
        self.admission.waiting.append(job)
        forecast_kib = self._forecast(job)
        lane = job.effective_lane(forecast_kib)
        reservations = self.reservations.snapshot()
        progress = QueuedMemoryProgress(
            forecast_kib=forecast_kib,
            host_budget_kib=lane.budget_kib(HostMemory.read()),
            reserved_growth_kib=lane.reserved_growth_kib(reservations),
            lane=lane,
        )
        self.server.send(ProgressedJob[Answer](command.job_id, progress))

    def _handle_server_poll(self, mask: int) -> tuple[bool, bool]:
        if mask & select.POLLOUT:
            try:
                self.server.flush()
            except (BrokenPipeError, EOFError, OSError):
                self.stop_all()
                return False, True
        if not (mask & (select.POLLIN | select.POLLHUP | select.POLLERR)):
            return True, False
        try:
            messages, eof = self.server.drain_messages()
        except (BrokenPipeError, EOFError, OSError):
            self.stop_all()
            return False, True
        changed = False
        for message in messages:
            if not isinstance(message, ZygoteCommand):
                raise TypeError(f"Expected a zygote command, got {type(message).__name__}")
            changed = True
            if not message.apply(self):
                return False, True
        if eof:
            self.stop_all()
            return False, True
        return True, changed

    def _handle_worker_poll(self, running: RunningJob[Request], mask: int) -> tuple[bool, bool]:
        if running.pid not in self.admission.running:
            return True, False
        if mask & select.POLLOUT:
            try:
                running.answers.flush()
            except (BrokenPipeError, EOFError, OSError):
                self._fail_disconnected_worker(
                    running, "its worker disconnected before receiving reply"
                )
                return True, True
        if not (mask & (select.POLLIN | select.POLLHUP | select.POLLERR)):
            return True, False
        return True, self._drain_worker(running)

    def _handle_seed_poll(self, slot: WarmBuildSlot, mask: int) -> tuple[bool, bool]:
        del mask
        slot.advance()
        self._deliver(slot)
        return True, True

    def _register_poll_targets(self) -> tuple[select.poll, dict[int, Callable[[int], tuple[bool, bool]]]]:
        poller = select.poll()
        targets: dict[int, Callable[[int], tuple[bool, bool]]] = {}
        server_fd = self.server.fileno()
        server_mask = select.POLLIN | (select.POLLOUT if self.server.has_pending_write() else 0)
        poller.register(server_fd, server_mask)
        targets[server_fd] = self._handle_server_poll
        for running in self.admission.running.values():
            fd = running.answers.fileno()
            mask = select.POLLIN | (select.POLLOUT if running.answers.has_pending_write() else 0)
            poller.register(fd, mask)
            targets[fd] = partial(self._handle_worker_poll, running)
        for seed_pipe, slot in self.warm_builds.waitables().items():
            fd = seed_pipe.fileno()
            poller.register(fd, select.POLLIN)
            targets[fd] = partial(self._handle_seed_poll, slot)
        return poller, targets

    def _observe_and_enforce(self) -> None:
        self.admission.observe()
        for running in self.admission.running.values():
            self.reservations.observe(
                running.job.job_id, running.owner, running.remaining_growth_kib(),
            )
        self._enforce_memory_budget()

    def serve(self) -> None:
        last_observed = 0.0
        timeout_ms = int(self.poll_seconds * 1000)
        try:
            while True:
                poller, targets = self._register_poll_targets()
                events = poller.poll(timeout_ms)
                state_changed = False
                for fd, mask in events:
                    handler = targets.get(fd)
                    if handler is None:
                        raise RuntimeError('The zygote received readiness from an unregistered channel')
                    keep_serving, changed = handler(mask)
                    if not keep_serving:
                        return
                    if changed:
                        state_changed = True
                now = monotonic()
                if not events or (now - last_observed) >= self.observe_interval_seconds:
                    self._observe_and_enforce()
                    last_observed = now
                if state_changed or not events:
                    self._start_seeds()
                    self._start_admitted()
                    while self.warm_builds.evict_idle(expired_only=True, before_drop=self._revoke_baseline):
                        pass
        except (BrokenPipeError, EOFError, OSError):
            pass
        finally:
            self.stop_all()

    def interrupt(self, job_id: str) -> None:
        """Cancel a waiting job or kill and reap a running worker for `job_id`."""

        for queued in list(self.admission.waiting):
            if queued.job_id == job_id:
                self.admission.waiting.remove(queued)
                self.server.send(FinishedJob(job_id, self.failed("cancelled")))
                return
        for running in list(self.admission.running.values()):
            if running.job.job_id == job_id:
                self._kill_and_reap(running)
                self.server.send(FinishedJob(job_id, self.failed("cancelled")))
                return

    def stop_all(self) -> None:
        """Kill and reap every running worker and warm-build child so stopping orphans nothing."""

        for running in list(self.admission.running.values()):
            self._kill_and_reap(running)
        self.warm_builds.close()

    def _enforce_memory_budget(
        self, read_memory: Callable[[], HostMemory] = HostMemory.read
    ) -> None:
        """Shed idle caches under pressure and kill runaway workers before host RAM collapses."""
        try:
            memory = read_memory()
        except OSError:
            return

        # 1. Shed all idle warm baselines and kept reuse results whenever below heavy-audit reserve.
        reserve_kib = HeavyAuditLane().effective_reserve_kib(memory)
        if memory.available_kib < reserve_kib:
            shed = False
            while self.warm_builds.evict_idle(
                expired_only=False, before_drop=self._revoke_baseline
            ):
                shed = True
            if ResultReuse.clear() > 0:
                shed = True
            if shed:
                gc.collect()
                try:
                    memory = read_memory()
                except OSError:
                    return

        # 2. Hard per-worker PSS ceiling catches runaway leaks even on an otherwise empty host.
        worker_cap_kib = memory.max_worker_kib()
        if worker_cap_kib > 0:
            for running in list(self.admission.running.values()):
                if running.current_kib > worker_cap_kib:
                    self._terminate_for_memory(
                        running,
                        f"worker PSS {running.current_kib / 1_048_576:.2f} GiB exceeded "
                        f"per-worker ceiling {worker_cap_kib / 1_048_576:.2f} GiB "
                        f"(host MemAvailable {memory.available_kib / 1_048_576:.2f} GiB)",
                    )
                    try:
                        memory = read_memory()
                    except OSError:
                        return

        if not self.admission.running:
            self._low_memory_ticks = 0
            return

        # 3. Host safety-floor watchdog: immediate kill below emergency floor, or after
        #    `low_memory_kill_ticks` consecutive ticks below critical floor (3.0 GiB on 16 GiB).
        emergency_kib = memory.emergency_floor_kib()
        critical_kib = memory.critical_floor_kib()
        if memory.available_kib < emergency_kib:
            self._low_memory_ticks = 0
            victim = max(
                self.admission.running.values(),
                key=lambda item: (item.current_kib, item.peak_kib),
            )
            self._terminate_for_memory(
                victim,
                f"host MemAvailable {memory.available_kib / 1_048_576:.2f} GiB dropped below "
                f"emergency floor {emergency_kib / 1_048_576:.2f} GiB "
                f"(victim PSS {victim.current_kib / 1_048_576:.2f} GiB)",
            )
            return

        if memory.available_kib < critical_kib:
            self._low_memory_ticks += 1
            if self._low_memory_ticks >= self.low_memory_kill_ticks:
                self._low_memory_ticks = 0
                victim = max(
                    self.admission.running.values(),
                    key=lambda item: (item.current_kib, item.peak_kib),
                )
                self._terminate_for_memory(
                    victim,
                    f"host MemAvailable {memory.available_kib / 1_048_576:.2f} GiB stayed below "
                    f"safety floor {critical_kib / 1_048_576:.2f} GiB for "
                    f"{self.low_memory_kill_ticks}s "
                    f"(victim PSS {victim.current_kib / 1_048_576:.2f} GiB)",
                )
        else:
            self._low_memory_ticks = 0

    def _terminate_for_memory(self, running: RunningJob[Request], detail: str) -> None:
        self._kill_and_reap(running)
        while self.warm_builds.evict_idle(
            expired_only=False, before_drop=self._revoke_baseline
        ):
            pass
        self.server.send(
            FinishedJob(
                running.job.job_id,
                self.failed(f"terminated by host memory watchdog: {detail}"),
            )
        )

    def _kill_and_reap(self, running: RunningJob[Request]) -> None:
        try:
            # The leader is still our unreaped child, so its PID/group cannot
            # have been reused. SDK descendants and shared-seed head children
            # join this group; the shared seed itself does not.
            os.killpg(running.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._reap(running, record_peak=False)

    def _start_admitted(self) -> None:
        while self.admission.waiting:
            admitted = self.admission.next_job(self._forecast, self._reserve)
            if admitted is not None:
                self._fork(*admitted)
                continue
            if not any(
                self.admission.has_slot(job, self._forecast(job))
                for job in self.admission.waiting
            ):
                return
            if not self.warm_builds.evict_idle(expired_only=False, before_drop=self._revoke_baseline):
                return

    def _revoke_baseline(self, slot: WarmBuildSlot) -> None:
        for running in self.admission.running.values():
            running.revoke_baseline(slot)
            self.reservations.observe(
                running.job.job_id, running.owner, running.remaining_growth_kib(),
            )

    def _reserve(self, job: QueuedJob[Request], lane: AdmissionLane, forecast_kib: int) -> bool:
        return self.reservations.claim(
            job.job_id,
            job.repository,
            forecast_kib,
            lane=lane,
            directory=job.directory,
            read_memory=HostMemory.read,
        )

    def _forecast(self, job: QueuedJob[Request]) -> int:
        return job.memory_cost.forecast_kib(resident_kib(os.getpid()))

    def _fork(self, job: QueuedJob[Request], lane: AdmissionLane, forecast_kib: int) -> None:
        answers, sender = Pipe(duplex=True)
        try:
            pid = os.fork()
        except BaseException:
            answers.close()
            sender.close()
            self.reservations.release(job.job_id, ProcessIdentity.current())
            raise
        if pid == 0:
            answers.close()
            self.server.close()
            for running in self.admission.running.values():
                running.answers.close()
            for pipe in self.warm_builds.waitables():
                pipe.close()
            try:
                grant: WorkerAdmission = sender.recv()
                if not isinstance(grant, WorkerAdmission):
                    raise TypeError(f'Expected worker admission, got {type(grant).__name__}')
                channel_lock = RLock()
                ForkPointTypes.use(BrokeredWarmBuild[Answer](sender, channel_lock))

                def _send_progress(progress: HeavyRunProgress) -> None:
                    with channel_lock:
                        sender.send(ReportedProgress[Answer](progress))

                HeavyRunProgress.publish_through(_send_progress)
                WorkerMemoryBudget.admit(grant.peak_kib)
                answer = self.run(job.request)
                flush_family_sqlite_stores()
                with channel_lock:
                    sender.send(CompletedWork(answer, ResultReuse.produced()))
            except BaseException:
                traceback.print_exc()
                os._exit(1)
            os._exit(0)
        sender.close()
        try:
            # The child waits for WorkerAdmission before executing. Establish
            # its cancellation group before publishing that admission.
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

    def _fail_disconnected_worker(self, running: RunningJob[Request], detail: str) -> None:
        self._kill_and_reap(running)
        self.server.send(FinishedJob(running.job.job_id, self.failed(detail)))

    def _drain_worker(self, running: RunningJob[Request]) -> bool:
        try:
            messages, eof = running.answers.drain_messages()
        except (BrokenPipeError, EOFError, OSError):
            status = self._reap(running)
            self.server.send(FinishedJob(
                running.job.job_id,
                self.failed(f"its worker exited with status {status} before answering"),
            ))
            return True
        changed = False
        for event in messages:
            if running.pid not in self.admission.running:
                return True
            if not isinstance(event, WorkerEvent):
                raise TypeError(f'Expected a worker event, got {type(event).__name__}')
            changed = True
            event.apply(self, running)
        if eof and running.pid in self.admission.running:
            status = self._reap(running)
            self.server.send(FinishedJob(
                running.job.job_id,
                self.failed(f"its worker exited with status {status} before answering"),
            ))
            return True
        return changed

    def _attach_baseline(self, running: RunningJob[Request], slot: WarmBuildSlot) -> None:
        running.borrow_baseline(slot)
        self._deliver(slot)
        if running.pid in slot.waiting:
            self.server.send(ProgressedJob[Answer](
                running.job.job_id, slot.build.progress(slot.key),
            ))

    def _deliver(self, slot: WarmBuildSlot) -> None:
        waiting = slot.waiting.copy()
        for pid in slot.deliver():
            running = self.admission.running[pid]
            self._kill_and_reap(running)
            self.server.send(FinishedJob(
                running.job.job_id, self.failed('worker disconnected from its warm build'),
            ))
        for pid in waiting - slot.waiting:
            running = self.admission.running.get(pid)
            if running is not None:
                self.server.send(ProgressedJob[Answer](
                    running.job.job_id, slot.build.progress(slot.key),
                ))

    def _start_seeds(self) -> None:
        for slot in tuple(self.warm_builds.slots.values()):
            if not slot.build.needs_seed or not slot.users:
                continue
            # Its users already own whole-job capacity, including baseline growth
            # measured by RunningJob.observe. Re-admitting that promised growth here
            # can leave every admitted worker waiting for a baseline nobody starts.
            channels = (
                self.server.raw,
                *(job.answers.raw for job in self.admission.running.values()),
                *self.warm_builds.waitables(),
            )
            slot.start(channels)
            progress = slot.build.progress(slot.key)
            for pid in slot.waiting:
                running = self.admission.running[pid]
                self.server.send(ProgressedJob[Answer](running.job.job_id, progress))

    def _reap(self, running: RunningJob[Request], *, record_peak: bool = True) -> int:
        for key in tuple(running.leases):
            running.release_baseline(key)
        running.answers.close()
        _, status, usage = os.wait4(running.pid, 0)
        del self.admission.running[running.pid]
        self.reservations.release(running.job.job_id, running.owner)
        if record_peak and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
            running.job.memory_cost.remember_peak(max(running.peak_kib, usage.ru_maxrss))
        return status


def start_zygote[Request, Answer](
    run: Callable[[Request], Answer],
    failed: Callable[[str], Answer],
    warm: Callable[[], None],
) -> tuple[int, Connection]:
    """Fork the zygote now, while this process has one thread; warm it, then serve jobs. Returns
    the zygote's pid and the server's end of the pipe to it."""

    server_end, zygote_end = Pipe(duplex=True)
    pid = os.fork()
    if pid == 0:
        server_end.close()
        try:
            warm()
            Zygote(NonBlockingConnection(zygote_end), run, failed).serve()
        finally:
            flush_family_sqlite_stores()
            os._exit(0)
    zygote_end.close()
    return pid, server_end
