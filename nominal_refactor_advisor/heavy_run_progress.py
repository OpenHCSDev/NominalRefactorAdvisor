from __future__ import annotations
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
from nominal_refactor_advisor.heavy_run_reservations import AdmissionLane, HeavyAuditLane, ResidentDiffLane
from nominal_refactor_advisor.resident_store import ExecutionCancelToken
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from dataclasses import KW_ONLY
def _write_progress(progress: HeavyRunProgress) -> None: print(f'nra: {progress.label}: {progress.description}', file=sys.stderr, flush=True)
_CONTEXT_PUBLISHER: ContextVar[Callable[[HeavyRunProgress], None] | None] = ContextVar('nra_progress_publisher', default=None)
_CONTEXT_OBSERVER: ContextVar[Callable[[], None] | None] = ContextVar('nra_progress_observer', default=None)

@dataclass(frozen=True)
class HeavyRunProgress:
    label: ClassVar[str] = 'UNKNOWN'
    _publisher: ClassVar[Callable[[HeavyRunProgress], None]] = _write_progress
    _publisher_pid: ClassVar[int | None] = None
    @classmethod
    def publish_through(cls, publisher: Callable[[HeavyRunProgress], None]) -> None:
        cls._publisher = publisher
        cls._publisher_pid = os.getpid()
    @classmethod
    def has_bound_publisher(cls) -> bool: return _CONTEXT_PUBLISHER.get() is not None or cls._publisher_pid == os.getpid()
    @classmethod
    @contextmanager
    def scoped_publisher(cls, publisher: Callable[[HeavyRunProgress], None]) -> Iterator[None]:
        token = _CONTEXT_PUBLISHER.set(publisher)
        try: yield
        finally: _CONTEXT_PUBLISHER.reset(token)
    @classmethod
    @contextmanager
    def observing(cls, observe: Callable[[], None]) -> Iterator[None]:
        previous = _CONTEXT_OBSERVER.get()
        execution_pid = os.getpid()
        def observe_here() -> None:
            if os.getpid() == execution_pid:
                if previous is not None: previous()
                observe()
        token = _CONTEXT_OBSERVER.set(observe_here)
        try: yield
        finally:
            _CONTEXT_OBSERVER.reset(token)
            observe_here()
    @classmethod
    @contextmanager
    def retaining_to(cls, write: Callable[[HeavyRunProgress], object]) -> Iterator[None]:
        if (previous := _CONTEXT_PUBLISHER.get()) is None: previous = cls._publisher
        execution_pid = os.getpid()
        display_context = copy_context()
        def retain_and_publish(progress: HeavyRunProgress) -> None:
            if os.getpid() == execution_pid:
                write(progress)
                display_context.copy().run(previous, progress)
        with cls.scoped_publisher(retain_and_publish): yield
    def publish(self) -> None:
        if (observe := _CONTEXT_OBSERVER.get()) is not None: observe()
        ExecutionCancelToken.check(self.label)
        self._deliver()
    def _deliver(self) -> None:
        if (scoped := _CONTEXT_PUBLISHER.get()) is not None:
            scoped(self)
            return
        if (owner_pid := HeavyRunProgress._publisher_pid) is not None and os.getpid() != owner_pid: return
        HeavyRunProgress._publisher(self)
    description = ConstantProperty[str]('No admission phase has been recorded')
    @property
    def display_key(self) -> object: return self
    def summary(self) -> dict[str, object]: return {'phase': self.label, 'description': self.description, **asdict(self)}
    def retain_result(self, write: Callable[[HeavyRunProgress], None]) -> None: """Ordinary phase updates carry no independently completed result."""

@dataclass(frozen=True)
class StructuralProgress(HeavyRunProgress):
    step: str
    started_at: float = field(default_factory=time.time)
    label = 'STRUCTURE'
    description = AliasProperty[str]('step')
@dataclass(frozen=True)
class CodemodStageProgress(StructuralProgress):
    label = 'CODEMOD'
@dataclass(frozen=True)
class QueuedProgress(HeavyRunProgress):
    label = 'QUEUED'
    @property
    def description(self) -> str: return self._fn_description(self) if self._fn_description is not None else 'Waiting for repository and host memory capacity'
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_description: object = None
    _fn_summary: object = None
    def summary(self) -> dict[str, object]: return self._fn_summary(self) if self._fn_summary is not None else super().summary()

class ResidentQueueBlocker(ABC):
    blocker_kind: ClassVar[str]
    @abstractmethod
    def describe(self) -> str: """Human-readable explanation of why admission is currently blocked."""
    @property
    def display_key(self) -> object: return type(self)
    def _extra_summary_fields(self) -> dict[str, object]: return {}
    def summary_fields(self) -> dict[str, object]:
        result: dict[str, object] = {"blocker": self.blocker_kind}
        for field_info in fields(self):  # type: ignore[arg-type]
            result[field_info.name] = getattr(self, field_info.name)
        result.update(self._extra_summary_fields())
        return result

@dataclass(frozen=True)
class ResidentAdmissionUnavailableBlocker(ResidentQueueBlocker):
    blocker_kind: ClassVar[str] = 'admission_unavailable'
    error: str
    @property
    def display_key(self): return self
    def describe(self): return f'host admission evidence unavailable: {self.error}'
@dataclass(frozen=True)
class ResidentSlotsBusyBlocker(ResidentQueueBlocker):
    blocker_kind: ClassVar[str] = 'slots_busy'
    def describe(self): return 'all resident slots busy'
@dataclass(frozen=True)
class ResidentSecondSlotMemoryBlocker(ResidentQueueBlocker):
    blocker_kind: ClassVar[str] = 'second_slot_memory_floor'
    available_kib: int
    min_available_kib: int
    def describe(self): return f'host available memory {self.available_kib} KiB below second-slot floor {self.min_available_kib} KiB'
@dataclass(frozen=True)
class ResidentReserveMemoryBlocker(ResidentQueueBlocker):
    blocker_kind: ClassVar[str] = 'memory_reserve'
    available_kib: int
    reserve_kib: int
    slot_pss_kib: int
    def describe(self): return f'host available memory {self.available_kib} KiB below reserve {self.reserve_kib} KiB (warm slot PSS {self.slot_pss_kib} KiB)'
@dataclass(frozen=True)
class ResidentBudgetMemoryBlocker(ResidentQueueBlocker):
    blocker_kind: ClassVar[str] = 'memory_budget'
    expected_growth_kib: int
    host_budget_kib: int
    reserved_growth_kib: int
    @property
    def shortfall_kib(self): return max(0, self.expected_growth_kib - (self.host_budget_kib - self.reserved_growth_kib))
    def describe(self): return f'expected growth {self.expected_growth_kib} KiB exceeds remaining host budget {self.host_budget_kib - self.reserved_growth_kib} KiB (budget {self.host_budget_kib} KiB, reservations {self.reserved_growth_kib} KiB, shortfall {self.shortfall_kib} KiB)'
    def _extra_summary_fields(self): return {'shortfall_kib': self.shortfall_kib}

@dataclass(frozen=True)
class ResidentSlotHolder:
    execution_id: str
    worker_pid: int
    repository: str = ''
    reclaiming: bool = False
    def format_inline(self) -> str:
        parts = [f'pid {self.worker_pid}']
        if self.repository: parts.append(Path(self.repository).name or self.repository)
        if self.reclaiming: parts.append('reclaiming')
        return f"{self.execution_id[:8]} ({', '.join(parts)})"
    def summary(self) -> dict[str, object]: return asdict(self)

@dataclass(frozen=True)
class ResidentQueuedProgress(QueuedProgress):
    ahead: int
    active_workers: int
    worker_count: int
    lane: AdmissionLane = ResidentDiffLane()
    blocker: ResidentQueueBlocker = ResidentSlotsBusyBlocker()
    occupying: tuple[ResidentSlotHolder, ...] = ()
    memory_reservations: tuple[ResidentSlotHolder, ...] = ()
    @property
    def display_key(self) -> object: return (type(self), self.ahead, self.active_workers, self.worker_count, self.lane, self.blocker.display_key, self.occupying, self.memory_reservations)
    @property
    def description(self) -> str:
        parts = [f'queue position {self.ahead}', f'{self.active_workers}/{self.worker_count} resident slots occupied', self.blocker.describe()]
        if self.occupying:
            holders = ', '.join((holder.format_inline() for holder in self.occupying))
            parts.append(f'resident slot holders: {holders}')
        if self.memory_reservations:
            holders = ', '.join((holder.format_inline() for holder in self.memory_reservations))
            parts.append(f'host memory reservations (separate from resident slots): {holders}')
        parts.append('latest capacity snapshot retained in the operation receipt')
        return f"Waiting for resident admission [{self.lane.lane_name}] ({'; '.join(parts)})"
    def summary(self) -> dict[str, object]:
        return {**super().summary(), 'lane': self.lane.lane_name, 'ahead': self.ahead, 'active_workers': self.active_workers, 'worker_count': self.worker_count, **self.blocker.summary_fields(), 'occupying': [holder.summary() for holder in self.occupying], 'memory_reservations': [holder.summary() for holder in self.memory_reservations]}

def _queuedmemoryprogress_description(self) -> str: return f'{super(QueuedProgress, self).description} [{self._state[3].lane_name}]; at queue entry: forecast {self._state[0]} KiB (including initial-fork floor), host budget {self._state[1]} KiB (after reserve), remaining reservations {self._state[2]} KiB, memory shortfall {max(0, self._state[0] + self._state[2] - self._state[1])} KiB'
def _queuedmemoryprogress_summary(self) -> dict[str, object]: return {**super(QueuedProgress, self).summary(), 'lane': self._state[3].lane_name}
def QueuedMemoryProgress(forecast_kib: int, host_budget_kib: int, reserved_growth_kib: int, lane: AdmissionLane = HeavyAuditLane()) -> QueuedProgress: return QueuedProgress(_state=(forecast_kib, host_budget_kib, reserved_growth_kib, lane), _fn_description=_queuedmemoryprogress_description, _fn_summary=_queuedmemoryprogress_summary)
@dataclass(frozen=True)
class RunningProgress(HeavyRunProgress):
    label = 'RUNNING'
    description = ConstantProperty[str]('The admitted worker is running')
@dataclass(frozen=True)
class WaitingOnSeedProgress(HeavyRunProgress):
    fork_point: str
    label = 'WAITING_ON_SEED'
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    label: object = 'WAITING_ON_SEED'
    _fn_description: object = None
    @property
    def description(self):
        if self._fn_description is not None: return self._fn_description(self)
        return f'Waiting for baseline {self.fork_point[:8]} within admitted job capacity'
def _buildingseedprogress_description(self): return f'Building baseline {self.fork_point[:8]} in seed worker {self._state[0]}'
def BuildingSeedProgress(fork_point, pid: int) -> WaitingOnSeedProgress: return WaitingOnSeedProgress(fork_point=fork_point, _state=(pid,), label='BUILDING_SEED', _fn_description=_buildingseedprogress_description)
def _failedseedprogress_description(self): return f'Baseline {self.fork_point[:8]} failed: {self._state[0]}'
def FailedSeedProgress(fork_point, detail: str) -> WaitingOnSeedProgress: return WaitingOnSeedProgress(fork_point=fork_point, _state=(detail,), label='SEED_FAILED', _fn_description=_failedseedprogress_description)
class ReadySeedProgress(WaitingOnSeedProgress):
    label = 'SEED_READY'
    @property
    def description(self): return f'Baseline {self.fork_point[:8]} is ready; comparing head diagnostics'
