"""Admission phases carried from the zygote to the existing operation receipt and stream."""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from typing import ClassVar

from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, HeavyAuditLane
from nominal_refactor_advisor.resident_store import ExecutionCancelToken


def _write_progress(progress: HeavyRunProgress) -> None:
    print(f'nra: {progress.label}: {progress.description}', file=sys.stderr, flush=True)


_CONTEXT_PUBLISHER: ContextVar[Callable[[HeavyRunProgress], None] | None] = ContextVar(
    "nra_progress_publisher", default=None
)


@dataclass(frozen=True)
class HeavyRunProgress:
    """No phase has been recorded; this is not evidence of queueing or execution."""

    label: ClassVar[str] = 'UNKNOWN'
    _publisher: ClassVar[Callable[[HeavyRunProgress], None]] = _write_progress
    _publisher_pid: ClassVar[int | None] = None

    @classmethod
    def publish_through(cls, publisher: Callable[[HeavyRunProgress], None]) -> None:
        """Bind this worker's existing progress channel before executing its request."""
        cls._publisher = publisher
        cls._publisher_pid = os.getpid()

    @classmethod
    def has_bound_publisher(cls) -> bool:
        """Whether this execution is streaming progress through a bound host server channel."""
        return _CONTEXT_PUBLISHER.get() is not None or cls._publisher_pid == os.getpid()

    @classmethod
    @contextmanager
    def scoped_publisher(
        cls, publisher: Callable[[HeavyRunProgress], None]
    ) -> Iterator[None]:
        """Bind a per-thread/per-request progress publisher inside a shared resident worker."""
        token = _CONTEXT_PUBLISHER.set(publisher)
        try:
            yield
        finally:
            _CONTEXT_PUBLISHER.reset(token)

    def publish(self) -> None:
        """Publish partial progress, without completing or reaping the operation."""
        ExecutionCancelToken.check(self.label)
        scoped = _CONTEXT_PUBLISHER.get()
        if scoped is not None:
            scoped(self)
            return
        owner_pid = HeavyRunProgress._publisher_pid
        if owner_pid is not None and os.getpid() != owner_pid:
            return
        HeavyRunProgress._publisher(self)

    @property
    def description(self) -> str:
        return 'No admission phase has been recorded'

    def summary(self) -> dict[str, object]:
        return {'phase': self.label, 'description': self.description, **asdict(self)}

    def retain_result(self, write: Callable[[HeavyRunProgress], None]) -> None:
        """Ordinary phase updates carry no independently completed result."""


class CompletedPhaseProgress(HeavyRunProgress):
    """A completed result remains readable after another phase takes over."""

    def retain_result(self, write: Callable[[HeavyRunProgress], None]) -> None:
        write(self)


@dataclass(frozen=True)
class StructuralProgress(HeavyRunProgress):
    step: str
    started_at: float = field(default_factory=time.time)
    label = 'STRUCTURE'

    @property
    def description(self) -> str:
        return self.step


@dataclass(frozen=True)
class CodemodStageProgress(StructuralProgress):
    """Live codemod phase streamed to the waiting client through the host server."""

    label = 'CODEMOD'


@dataclass(frozen=True)
class QueuedProgress(HeavyRunProgress):
    label = 'QUEUED'

    @property
    def description(self) -> str:
        return 'Waiting for repository and host memory capacity'


@dataclass(frozen=True)
class ResidentQueuedProgress(QueuedProgress):
    """Waiting for an idle single-threaded resident worker slot."""

    ahead: int
    active_workers: int
    worker_count: int

    @property
    def description(self) -> str:
        return (
            f"Waiting for a resident diff-base worker "
            f"({self.ahead} ahead; {self.active_workers}/{self.worker_count} active)"
        )


@dataclass(frozen=True)
class QueuedMemoryProgress(QueuedProgress):
    """The scheduler's capacity snapshot when this job entered its queue."""

    forecast_kib: int
    host_budget_kib: int
    reserved_growth_kib: int
    lane: AdmissionLane = HeavyAuditLane()

    @property
    def description(self) -> str:
        shortfall_kib = max(
            0, self.forecast_kib + self.reserved_growth_kib - self.host_budget_kib,
        )
        return (
            f'{super().description} [{self.lane.lane_name}]; at queue entry: '
            f'forecast {self.forecast_kib} KiB (including initial-fork floor), '
            f'host budget {self.host_budget_kib} KiB (after reserve), '
            f'remaining reservations {self.reserved_growth_kib} KiB, '
            f'memory shortfall {shortfall_kib} KiB'
        )

    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'lane': self.lane.lane_name}


@dataclass(frozen=True)
class RunningProgress(HeavyRunProgress):
    label = 'RUNNING'

    @property
    def description(self) -> str:
        return 'The admitted worker is running'


@dataclass(frozen=True)
class WaitingOnSeedProgress(HeavyRunProgress):
    fork_point: str
    label = 'WAITING_ON_SEED'

    @property
    def description(self) -> str:
        return f'Waiting for baseline {self.fork_point[:8]} within admitted job capacity'


@dataclass(frozen=True)
class BuildingSeedProgress(WaitingOnSeedProgress):
    pid: int
    label = 'BUILDING_SEED'

    @property
    def description(self) -> str:
        return f'Building baseline {self.fork_point[:8]} in seed worker {self.pid}'


@dataclass(frozen=True)
class FailedSeedProgress(WaitingOnSeedProgress):
    detail: str
    label = 'SEED_FAILED'

    @property
    def description(self) -> str:
        return f'Baseline {self.fork_point[:8]} failed: {self.detail}'


class ReadySeedProgress(WaitingOnSeedProgress):
    label = 'SEED_READY'

    @property
    def description(self) -> str:
        return f'Baseline {self.fork_point[:8]} is ready; comparing head diagnostics'
