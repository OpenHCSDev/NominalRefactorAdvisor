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

Admission (`JobAdmission`) decides in this one place:
- a repository with no running job always gets one (worktrees of one repository are one channel);
- any further job starts while the host's available memory, after a reserve and the growth still
  expected from running jobs, covers its forecast peak, up to `slot_limit()` at once;
- waiting jobs are served round-robin by repository, so the busiest channel cannot starve the rest.

A job's forecast is the peak its directory's last job reached (`HeavyJobMemoryCost`).
"""

from __future__ import annotations

import os
import signal
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from multiprocessing.connection import Connection, Pipe, wait
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.fork_point_types import ForkPointSeed, ForkPointTypes
from nominal_refactor_advisor.result_reuse import ResultReuse
from nominal_refactor_advisor.worker_plan import WorkerMemoryCost


class HeavyJobMemoryCost(WorkerMemoryCost):
    """The peak one whole heavy job reached in a directory (its process and the largest process it
    started), kept apart from the per-detector-worker peaks a scan records."""

    _RECORD_DIRECTORY = "heavy-job-peak"

    def forecast_kib(self, parent_resident_kib: int) -> int:
        """The last measured peak here, or a fork of the zygote grown by a fifth before any."""
        return max(parent_resident_kib * 6 // 5, self._remembered_kib())


@dataclass(frozen=True)
class HostMemory:
    """The host's memory as `/proc/meminfo` reports it, in KiB."""

    available_kib: int
    total_kib: int

    reserve_share: ClassVar[float] = 0.15
    reserve_floor_kib: ClassVar[int] = 2 * 1024 * 1024
    """Memory no admitted job may count on: the owner's own work runs on this host too."""

    @classmethod
    def read(cls) -> HostMemory:
        fields = {
            name: int(value.split()[0])
            for name, _, value in (
                line.partition(":") for line in Path("/proc/meminfo").read_text().splitlines()
            )
        }
        return cls(fields["MemAvailable"], fields["MemTotal"])

    @property
    def spare_kib(self) -> int:
        reserve = max(self.reserve_floor_kib, int(self.total_kib * self.reserve_share))
        return self.available_kib - reserve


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

    @property
    def repository(self) -> str:
        return repository_of(self.directory)


@dataclass
class RunningJob[Request]:
    """A forked worker running one job, and the peak it was admitted at."""

    job: QueuedJob[Request]
    pid: int
    answers: Connection
    forecast_kib: int

    def remaining_growth_kib(self) -> int:
        return max(0, self.forecast_kib - resident_kib(self.pid))


@dataclass
class JobAdmission[Request]:
    """Which waiting job starts next, decided in one place for every job on the host."""

    max_jobs: ClassVar[int] = 3

    running: dict[int, RunningJob[Request]] = field(default_factory=dict)
    waiting: deque[QueuedJob[Request]] = field(default_factory=deque)
    served: deque[str] = field(default_factory=deque)
    """Repositories in the order they last started a job: the least recent goes first."""

    @classmethod
    def slot_limit(cls) -> int:
        """Cap extra concurrent jobs by both `max_jobs` and available cores (leaving one free)."""
        return max(1, min(cls.max_jobs, (os.cpu_count() or 2) - 1))

    def busy(self, repository: str) -> bool:
        return any(job.job.repository == repository for job in self.running.values())

    def admits(self, job: QueuedJob[Request], forecast_kib: int) -> bool:
        if not self.busy(job.repository):
            return True
        if len(self.running) >= self.slot_limit():
            return False
        growth = sum(running.remaining_growth_kib() for running in self.running.values())
        return HostMemory.read().spare_kib - growth >= forecast_kib

    def next_job(
        self, forecast: Callable[[QueuedJob[Request]], int]
    ) -> tuple[QueuedJob[Request], int] | None:
        """The waiting job to start now, with its forecast, taking repositories round-robin; the
        caller starts it before asking again."""

        order = {repository: index for index, repository in enumerate(self.served)}
        for job in sorted(self.waiting, key=lambda candidate: order.get(candidate.repository, -1)):
            cost = forecast(job)
            if self.admits(job, cost):
                self.waiting.remove(job)
                if job.repository in self.served:
                    self.served.remove(job.repository)
                self.served.append(job.repository)
                return job, cost
        return None


class ZygoteCommand[Request, Answer](ABC):
    """A command the heavy-run server sends its zygote over their pipe."""

    @abstractmethod
    def apply(self, zygote: Zygote[Request, Answer]) -> bool:
        """Carry out this command on `zygote`; return False to stop serving."""


@dataclass(frozen=True)
class RunJob[Request, Answer](ZygoteCommand[Request, Answer]):
    """Queue one heavy job for admission and execution in a forked worker."""

    job_id: str
    directory: str
    request: Request

    def apply(self, zygote: Zygote[Request, Answer]) -> bool:
        zygote.admission.waiting.append(QueuedJob(self.job_id, self.directory, self.request))
        return True


@dataclass(frozen=True)
class InterruptJob[Request, Answer](ZygoteCommand[Request, Answer]):
    """Cancel one waiting or running job, killing and reaping its worker if already forked."""

    job_id: str

    def apply(self, zygote: Zygote[Request, Answer]) -> bool:
        zygote.interrupt(self.job_id)
        return True


@dataclass(frozen=True)
class StopZygote[Request, Answer](ZygoteCommand[Request, Answer]):
    """Stop serving, killing and reaping every running worker so nothing is orphaned."""

    def apply(self, zygote: Zygote[Request, Answer]) -> bool:
        zygote.stop_all()
        return False


@dataclass
class Zygote[Request, Answer]:
    """The single-threaded parent of every job's worker."""

    server: Connection
    run: Callable[[Request], Answer]
    """Runs one request in the worker and returns its answer."""
    failed: Callable[[str], Answer]
    """The answer for a worker that died without one."""
    admission: JobAdmission[Request] = field(default_factory=JobAdmission)
    _pending_seed: ForkPointSeed | None = field(default=None, init=False)

    poll_seconds: ClassVar[float] = 1.0
    """How often waiting jobs are reconsidered while nothing arrives: memory frees on its own."""

    def serve(self) -> None:
        try:
            while True:
                by_pipe = {running.answers: running for running in self.admission.running.values()}
                seed_pipes: list[Connection] = []
                ForkPointTypes.append_waitables(seed_pipes)
                for ready in wait([self.server, *by_pipe, *seed_pipes], timeout=self.poll_seconds):
                    if ready is self.server:
                        try:
                            command: ZygoteCommand[Request, Answer] = self.server.recv()
                        except EOFError:
                            self.stop_all()
                            return
                        ForkPointTypes.touch()
                        if not command.apply(self):
                            return
                    elif ready in by_pipe and by_pipe[ready].pid in self.admission.running:
                        ForkPointTypes.touch()
                        self._finish(by_pipe[ready])
                    else:
                        ForkPointTypes.advance_ready()
                self._start_admitted()
                self._seed_between_jobs()
                if not self.admission.running and not self.admission.waiting:
                    ForkPointTypes.drop_if_idle()
        finally:
            ForkPointTypes.drop_idle()

    def interrupt(self, job_id: str) -> None:
        """Cancel a waiting job or kill and reap a running worker for `job_id`."""

        for queued in list(self.admission.waiting):
            if queued.job_id == job_id:
                self.admission.waiting.remove(queued)
                self.server.send((job_id, self.failed("cancelled")))
                return
        for running in list(self.admission.running.values()):
            if running.job.job_id == job_id:
                self._kill_and_reap(running)
                self.server.send((job_id, self.failed("cancelled")))
                return

    def stop_all(self) -> None:
        """Kill and reap every running worker and warm-build child so stopping orphans nothing."""

        for running in list(self.admission.running.values()):
            self._kill_and_reap(running)
        ForkPointTypes.drop_idle()

    def _kill_and_reap(self, running: RunningJob[Request]) -> None:
        try:
            os.kill(running.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self._reap(running)

    def _start_admitted(self) -> None:
        while (admitted := self.admission.next_job(self._forecast)) is not None:
            self._fork(*admitted)

    def _forecast(self, job: QueuedJob[Request]) -> int:
        return HeavyJobMemoryCost.at(job.directory).forecast_kib(resident_kib(os.getpid()))

    def _fork(self, job: QueuedJob[Request], forecast_kib: int) -> None:
        answers, sender = Pipe(duplex=False)
        pid = os.fork()
        if pid == 0:
            answers.close()
            self.server.close()
            for running in self.admission.running.values():
                running.answers.close()
            try:
                answer = self.run(job.request)
                sender.send((answer, ResultReuse.reports.produced(), ForkPointTypes.wanted()))
            finally:
                os._exit(0)
        sender.close()
        self.admission.running[pid] = RunningJob(job, pid, answers, forecast_kib)

    def _finish(self, running: RunningJob[Request]) -> None:
        try:
            answer, produced, wanted = running.answers.recv()
        except EOFError:
            status = self._reap(running)
            self.server.send(
                (
                    running.job.job_id,
                    self.failed(f"its worker exited with status {status} before answering"),
                )
            )
            return
        self._reap(running)
        ResultReuse.reports.absorb(produced)
        self.server.send((running.job.job_id, answer))
        if wanted:
            self._pending_seed = wanted[-1]

    def _seed_between_jobs(self) -> None:
        if self.admission.running or self.admission.waiting:
            return
        if self._pending_seed is None:
            return
        seed = self._pending_seed
        self._pending_seed = None
        ForkPointTypes.seed(seed, close_in_child=(self.server,))

    def _reap(self, running: RunningJob[Request]) -> int:
        running.answers.close()
        _, status, usage = os.wait4(running.pid, 0)
        del self.admission.running[running.pid]
        HeavyJobMemoryCost.at(running.job.directory).remember_peak(usage.ru_maxrss)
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
            Zygote(zygote_end, run, failed).serve()
        finally:
            os._exit(0)
    zygote_end.close()
    return pid, server_end
