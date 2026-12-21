"""Admission phases carried from the zygote to the existing operation receipt and stream."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import os
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import ClassVar

from nominal_refactor_advisor.heavy_run_reservations import (
    AdmissionLane,
    HeavyAuditLane,
    ResidentDiffLane,
)
from nominal_refactor_advisor.resident_store import ExecutionCancelToken
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty


def _write_progress(progress: HeavyRunProgress) -> None:
    print(f'nra: {progress.label}: {progress.description}', file=sys.stderr, flush=True)


_CONTEXT_PUBLISHER: ContextVar[Callable[[HeavyRunProgress], None] | None] = ContextVar(
    "nra_progress_publisher", default=None
)
_CONTEXT_OBSERVER: ContextVar[Callable[[], None] | None] = ContextVar(
    "nra_progress_observer", default=None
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

    @classmethod
    @contextmanager
    def observing(cls, observe: Callable[[], None]) -> Iterator[None]:
        """Collect ready results at existing progress updates and on scope exit."""
        previous = _CONTEXT_OBSERVER.get()
        execution_pid = os.getpid()

        def observe_here() -> None:
            if os.getpid() == execution_pid:
                if previous is not None:
                    previous()
                observe()

        token = _CONTEXT_OBSERVER.set(observe_here)
        try:
            yield
        finally:
            _CONTEXT_OBSERVER.reset(token)
            observe_here()

    @classmethod
    @contextmanager
    def retaining_to(
        cls, write: Callable[[HeavyRunProgress], object]
    ) -> Iterator[None]:
        """Retain this operation's updates while preserving its current display."""
        previous = _CONTEXT_PUBLISHER.get()
        if previous is None:
            previous = cls._publisher
        execution_pid = os.getpid()
        display_context = copy_context()

        def retain_and_publish(progress: HeavyRunProgress) -> None:
            if os.getpid() == execution_pid:
                write(progress)
                # Keep the selected display outside the body's stdio capture,
                # without discarding the caller's own outer capture/context.
                display_context.copy().run(previous, progress)

        with cls.scoped_publisher(retain_and_publish):
            yield

    def publish(self) -> None:
        """Publish partial progress, without completing or reaping the operation."""
        observe = _CONTEXT_OBSERVER.get()
        if observe is not None:
            observe()
        ExecutionCancelToken.check(self.label)
        self._deliver()

    def _deliver(self) -> None:
        scoped = _CONTEXT_PUBLISHER.get()
        if scoped is not None:
            scoped(self)
            return
        owner_pid = HeavyRunProgress._publisher_pid
        if owner_pid is not None and os.getpid() != owner_pid:
            return
        HeavyRunProgress._publisher(self)

    description = ConstantProperty[str]('No admission phase has been recorded')

    @property
    def display_key(self) -> object:
        """Facts whose change warrants another live progress line."""
        return self

    def summary(self) -> dict[str, object]:
        return {'phase': self.label, 'description': self.description, **asdict(self)}

    def retain_result(self, write: Callable[[HeavyRunProgress], None]) -> None:
        """Ordinary phase updates carry no independently completed result."""




StructuralProgress = declare_record('StructuralProgress', [('step', 'str'), ('started_at', 'float', field(default_factory=time.time))], _bases=(HeavyRunProgress,), namespace={'label': 'STRUCTURE', 'description': AliasProperty[str]('step')})


CodemodStageProgress = declare_record('CodemodStageProgress', _bases=(StructuralProgress,), namespace={'label': 'CODEMOD'})


QueuedProgress = declare_record('QueuedProgress', _bases=(HeavyRunProgress,), namespace={'label': 'QUEUED', 'description': ConstantProperty[str]('Waiting for repository and host memory capacity')})


class ResidentQueueBlocker(ABC):
    """Reason a queued resident job cannot be admitted onto an idle worker slot."""

    blocker_kind: ClassVar[str]

    @abstractmethod
    def describe(self) -> str:
        """Human-readable explanation of why admission is currently blocked."""

    @property
    def display_key(self) -> object:
        """A new reason matters; fluctuating capacity figures remain in the receipt."""
        return type(self)

    def _extra_summary_fields(self) -> dict[str, object]:
        return {}

    def summary_fields(self) -> dict[str, object]:
        result: dict[str, object] = {"blocker": self.blocker_kind}
        for field_info in fields(self):  # type: ignore[arg-type]
            result[field_info.name] = getattr(self, field_info.name)
        result.update(self._extra_summary_fields())
        return result


@dataclass(frozen=True)
class ResidentAdmissionUnavailableBlocker(ResidentQueueBlocker):
    """The host memory or reservation observation failed before admission."""

    blocker_kind: ClassVar[str] = "admission_unavailable"

    error: str

    @property
    def display_key(self) -> object:
        return self

    def describe(self) -> str:
        return f"host admission evidence unavailable: {self.error}"


@dataclass(frozen=True)
class ResidentSlotsBusyBlocker(ResidentQueueBlocker):
    """Every resident worker slot is occupied by an active or reclaiming job."""

    blocker_kind: ClassVar[str] = "slots_busy"

    def describe(self) -> str:
        return "all resident slots busy"


@dataclass(frozen=True)
class ResidentSecondSlotMemoryBlocker(ResidentQueueBlocker):
    """An idle slot exists, but host available RAM is below the second-slot floor."""

    blocker_kind: ClassVar[str] = "second_slot_memory_floor"

    available_kib: int
    min_available_kib: int

    def describe(self) -> str:
        return (
            f"host available memory {self.available_kib} KiB "
            f"below second-slot floor {self.min_available_kib} KiB"
        )


@dataclass(frozen=True)
class ResidentReserveMemoryBlocker(ResidentQueueBlocker):
    """An idle warm slot exists, but host available RAM is below the lane reserve."""

    blocker_kind: ClassVar[str] = "memory_reserve"

    available_kib: int
    reserve_kib: int
    slot_pss_kib: int

    def describe(self) -> str:
        return (
            f"host available memory {self.available_kib} KiB "
            f"below reserve {self.reserve_kib} KiB "
            f"(warm slot PSS {self.slot_pss_kib} KiB)"
        )


@dataclass(frozen=True)
class ResidentBudgetMemoryBlocker(ResidentQueueBlocker):
    """An idle slot exists, but expected growth exceeds remaining host budget."""

    blocker_kind: ClassVar[str] = "memory_budget"

    expected_growth_kib: int
    host_budget_kib: int
    reserved_growth_kib: int

    @property
    def shortfall_kib(self) -> int:
        remaining_kib = self.host_budget_kib - self.reserved_growth_kib
        return max(0, self.expected_growth_kib - remaining_kib)

    def describe(self) -> str:
        remaining_kib = self.host_budget_kib - self.reserved_growth_kib
        return (
            f"expected growth {self.expected_growth_kib} KiB exceeds remaining "
            f"host budget {remaining_kib} KiB "
            f"(budget {self.host_budget_kib} KiB, "
            f"reservations {self.reserved_growth_kib} KiB, "
            f"shortfall {self.shortfall_kib} KiB)"
        )

    def _extra_summary_fields(self) -> dict[str, object]:
        return {"shortfall_kib": self.shortfall_kib}


@dataclass(frozen=True)
class ResidentSlotHolder:
    """Execution identity reported by a resident slot or the host reservation ledger."""

    execution_id: str
    worker_pid: int
    repository: str = ""
    reclaiming: bool = False

    def format_inline(self) -> str:
        parts = [f"pid {self.worker_pid}"]
        if self.repository:
            repo_name = Path(self.repository).name or self.repository
            parts.append(repo_name)
        if self.reclaiming:
            parts.append("reclaiming")
        return f"{self.execution_id[:8]} ({', '.join(parts)})"

    def summary(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ResidentQueuedProgress(QueuedProgress):
    """Waiting for admission onto a resident worker slot."""

    ahead: int
    active_workers: int
    worker_count: int
    lane: AdmissionLane = ResidentDiffLane()
    blocker: ResidentQueueBlocker = ResidentSlotsBusyBlocker()
    occupying: tuple[ResidentSlotHolder, ...] = ()
    memory_reservations: tuple[ResidentSlotHolder, ...] = ()

    @property
    def display_key(self) -> object:
        return (
            type(self), self.ahead, self.active_workers, self.worker_count,
            self.lane, self.blocker.display_key, self.occupying,
            self.memory_reservations,
        )

    @property
    def description(self) -> str:
        parts = [
            f"queue position {self.ahead}",
            f"{self.active_workers}/{self.worker_count} resident slots occupied",
            self.blocker.describe(),
        ]
        if self.occupying:
            holders = ", ".join(holder.format_inline() for holder in self.occupying)
            parts.append(f"resident slot holders: {holders}")
        if self.memory_reservations:
            holders = ", ".join(holder.format_inline() for holder in self.memory_reservations)
            parts.append(f"host memory reservations (separate from resident slots): {holders}")
        parts.append("latest capacity snapshot retained in the operation receipt")
        return f"Waiting for resident admission [{self.lane.lane_name}] ({'; '.join(parts)})"

    def summary(self) -> dict[str, object]:
        return {
            **super().summary(),
            "lane": self.lane.lane_name,
            "ahead": self.ahead,
            "active_workers": self.active_workers,
            "worker_count": self.worker_count,
            **self.blocker.summary_fields(),
            "occupying": [holder.summary() for holder in self.occupying],
            "memory_reservations": [holder.summary() for holder in self.memory_reservations],
        }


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


RunningProgress = declare_record('RunningProgress', _bases=(HeavyRunProgress,), namespace={'label': 'RUNNING', 'description': ConstantProperty[str]('The admitted worker is running')})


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
