from __future__ import annotations
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
import hashlib
import os
from pathlib import Path
import pickle
import sys
from typing import Any, ClassVar
from zmqruntime.messages import ProcessIdentity
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.runtime_layout import RuntimeLayout
from dataclasses import KW_ONLY
class _DualMethod:
    def __init__(self, fn): self._fn = fn
    def __get__(self, obj, owner=None): return self._fn.__get__(owner if obj is None else obj)
@dataclass(frozen=True)
class HostMemory:
    available_kib: int
    total_kib: int
    reserve_share: ClassVar[float] = 0.2
    critical_floor_cap_kib: ClassVar[int] = 2621440
    emergency_floor_cap_kib: ClassVar[int] = 1835008
    max_worker_share: ClassVar[float] = 0.42
    @classmethod
    def read(cls): return cls((fields := {name: int(value.split()[0]) for name, _, value in (line.partition(':') for line in Path('/proc/meminfo').read_text().splitlines())})['MemAvailable'], fields['MemTotal'])
    def effective_reserve_kib(self, reserve_share, min_reserve_kib=0): return max(min(min_reserve_kib, self.total_kib // 3), int(self.total_kib * reserve_share))
    def spare_kib_with_reserve(self, reserve_share, min_reserve_kib=0): return max(0, self.available_kib - self.effective_reserve_kib(reserve_share, min_reserve_kib))
    def critical_floor_kib(self): return min(self.critical_floor_cap_kib, self.total_kib // 4)
    def emergency_floor_kib(self): return min(self.emergency_floor_cap_kib, self.total_kib // 5)
    def max_worker_kib(self): return int(self.total_kib * self.max_worker_share)
    @property
    def spare_kib(self): return self.spare_kib_with_reserve(self.reserve_share, HeavyAuditLane.min_reserve_kib)
@dataclass(frozen=True)
class AdmissionBudget:
    def required_spare_kib(self, lane, requested_kib, *, has_active_counted): return self._fn_required_spare_kib(lane, requested_kib, has_active_counted=has_active_counted)
    _fn_required_spare_kib: object = None
    def __call__(self): return self
def _forecast_required_spare_kib(lane: AdmissionLane, requested_kib: int, *, has_active_counted: bool) -> int:
    return lane.required_budget_kib(requested_kib, has_active_counted=has_active_counted)
ForecastAdmissionBudget = AdmissionBudget(_fn_required_spare_kib=_forecast_required_spare_kib)

@dataclass(frozen=True)
class AdmissionLane(ABC):
    lane_name: str | None = None
    priority: int | None = None
    aging_promotion_seconds: float = 0.0
    max_jobs: int | None = None
    reserve_share: float | None = None
    min_reserve_kib: int = 0
    idle_admit_cap_kib: int = 0
    cold_fallback_cap_kib: ClassVar[int] = 1572864
    shares_repo_peak_history: ClassVar[bool] = True
    cold_base_kib: ClassVar[int] = 0
    cold_per_module_kib: ClassVar[int] = 0
    cold_max_kib: ClassVar[int] = 0
    _: KW_ONLY
    _fn_channel_for: object = None
    @contextmanager
    def local_guard(self) -> Iterator[None]: yield
    def permits_second_slot(self, available_kib: int, min_available_kib: int) -> bool: return available_kib >= min_available_kib
    def cold_forecast_kib(self, module_count: int=0) -> int: return self.cold_fallback_cap_kib if self.cold_per_module_kib <= 0 else min(self.cold_max_kib, max(self.cold_fallback_cap_kib, self.cold_base_kib + max(0, module_count) * self.cold_per_module_kib))
    def cohort_module_bucket(self, module_count: int) -> int: return 1 << max(8, (max(1, module_count) - 1).bit_length())
    def workload_identity(self, domain: str, module_count: int, exact_identity: Callable[[], str]) -> str: return exact_identity()
    def select_backend(self, backends: Any) -> Any: return backends.zygote_backend
    @_DualMethod
    def slot_limit(cls) -> int: return max(1, min(cls.max_jobs, (os.cpu_count() or 2) - 1))
    def effective_for(self, forecast_kib: int) -> AdmissionLane: return self
    def channel_for(self, repository: str, directory: str) -> str:
        if self._fn_channel_for is not None: return self._fn_channel_for(repository, directory)
        raise NotImplementedError
    def effective_reserve_kib(self, memory: HostMemory) -> int: return memory.effective_reserve_kib(self.reserve_share, self.min_reserve_kib)
    def budget_kib(self, memory: HostMemory) -> int: return memory.spare_kib_with_reserve(self.reserve_share, self.min_reserve_kib)
    def effective_priority(self, waited_seconds: float) -> float: return float(self.priority) if self.aging_promotion_seconds <= 0.0 else max(0.0, float(self.priority) - max(waited_seconds, 0.0) / self.aging_promotion_seconds)
    def shares_slot_pool_with(self, other: AdmissionLane) -> bool: return self == other
    def reserved_growth_kib(self, reservations: tuple[MemoryReservation, ...]) -> int: return sum((item.remaining_kib for item in reservations))
    def required_budget_kib(self, forecast_kib: int, *, has_active_counted: bool) -> int: return min(forecast_kib, self.idle_admit_cap_kib) if not has_active_counted and self.idle_admit_cap_kib > 0 else forecast_kib
    def permits_claim(self, channel: str, forecast_kib: int, live: tuple[MemoryReservation, ...], memory: HostMemory, *, budget: AdmissionBudget=ForecastAdmissionBudget()) -> bool:
        return False if len((same_pool := tuple((item for item in live if self.shares_slot_pool_with(item.lane))))) >= self.slot_limit() or any((item.channel == channel for item in same_pool)) else self.budget_kib(memory) - self.reserved_growth_kib(live) >= budget.required_spare_kib(self, forecast_kib, has_active_counted=bool(live))
    def __call__(self): return self
def _heavy_audit_channel_for(repository: str, directory: str) -> str:
    return repository
HeavyAuditLane = AdmissionLane(lane_name='heavy-audit', priority=2, aging_promotion_seconds=180.0, max_jobs=3, reserve_share=HostMemory.reserve_share, min_reserve_kib=3145728, idle_admit_cap_kib=1048576, _fn_channel_for=_heavy_audit_channel_for)

@dataclass(frozen=True)
class IsolatedWorktreeLane(AdmissionLane):
    priority: ClassVar[int] = 0
    shares_repo_peak_history: ClassVar[bool] = False
    channel_prefix: ClassVar[str]
    def workload_identity(self, domain: str, module_count: int, exact_identity: Callable[[], str]) -> str:
        module_bucket = self.cohort_module_bucket(module_count)
        digest = hashlib.sha256(b'nra-memory-workload-v2\x00')
        digest.update(pickle.dumps((domain, self.lane_name, module_bucket), protocol=pickle.HIGHEST_PROTOCOL))
        return digest.hexdigest()
    def channel_for(self, repository: str, directory: str) -> str: return f'{self.channel_prefix}:{Path(directory).resolve()}'

@dataclass(frozen=True)
class CodemodFastLane(IsolatedWorktreeLane):
    lane_name: ClassVar[str] = 'codemod-fast'
    mutation_lock_name: ClassVar[str] = 'heavy-run-codemod.lock'
    channel_prefix: ClassVar[str] = 'codemod'
    max_jobs: ClassVar[int] = 2
    reserve_share: ClassVar[float] = 0.12
    min_reserve_kib: ClassVar[int] = HostMemory.emergency_floor_cap_kib
    max_forecast_kib: ClassVar[int] = 1835008
    cold_fallback_cap_kib: ClassVar[int] = 524288
    cold_base_kib: ClassVar[int] = 262144
    cold_per_module_kib: ClassVar[int] = 1280
    cold_max_kib: ClassVar[int] = 2621440
    @contextmanager
    def local_guard(self) -> Iterator[None]:
        path = advisor_cache_layout.host_cache_home() / self.mutation_lock_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('a+b') as lock:
            try: fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(f'nra: waiting for codemod mutation serialization at {path}; host capacity is already reserved', file=sys.stderr, flush=True)
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield
    def effective_for(self, forecast_kib: int) -> AdmissionLane: return HeavyAuditLane() if forecast_kib > self.max_forecast_kib else self
@dataclass(frozen=True)
class ResidentDiffLane(IsolatedWorktreeLane):
    lane_name: ClassVar[str] = 'resident-diff'
    priority: ClassVar[int] = 1
    aging_promotion_seconds: ClassVar[float] = 120.0
    channel_prefix: ClassVar[str] = 'resident'
    max_jobs: ClassVar[int] = 4
    reserve_share: ClassVar[float] = 0.1
    min_reserve_kib: ClassVar[int] = HostMemory.emergency_floor_cap_kib
    idle_admit_cap_kib: ClassVar[int] = 0
    cold_fallback_cap_kib: ClassVar[int] = 393216
    cold_base_kib: ClassVar[int] = 393216
    cold_per_module_kib: ClassVar[int] = 1536
    cold_max_kib: ClassVar[int] = 2621440
    def select_backend(self, backends): return backends.resident_backend
@dataclass(frozen=True)
class ResidentQueryLane(ResidentDiffLane):
    lane_name: ClassVar[str] = 'resident-query'
    priority: ClassVar[int] = 0
    shares_repo_peak_history: ClassVar[bool] = False
    cold_fallback_cap_kib: ClassVar[int] = 131072
    cold_base_kib: ClassVar[int] = 131072
    cold_per_module_kib: ClassVar[int] = 256
    cold_max_kib: ClassVar[int] = 524288
    def permits_second_slot(self, available_kib, min_available_kib): return True
@dataclass(frozen=True)
class MemoryReservation:
    execution_id: str
    repository: str
    owner: ProcessIdentity
    peak_kib: int
    remaining_kib: int
    lane: AdmissionLane = HeavyAuditLane()
    directory: str = ''
    @property
    def channel(self): return self.lane.channel_for(self.repository, self.directory or self.repository)

@dataclass(frozen=True)
class HostMemoryReservations:
    root: Path
    @classmethod
    def here(cls) -> HostMemoryReservations: return cls(RuntimeLayout.host_default().admissions)
    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True, mode=448)
        with (self.root / 'lock').open('a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    def _path(self, execution_id: str) -> Path: return self.root / (hashlib.sha256(execution_id.encode()).hexdigest() + '.lease')
    @staticmethod
    def _read(path: Path) -> MemoryReservation:
        with path.open('rb') as stream: value = pickle.load(stream)
        if not isinstance(value, MemoryReservation): raise TypeError(f'{path}: expected a memory reservation, got {type(value).__name__}')
        return value
    def _write(self, reservation: MemoryReservation) -> None:
        path = self._path(reservation.execution_id)
        pending = path.with_suffix('.pending')
        with pending.open('wb') as stream: pickle.dump(reservation, stream, protocol=pickle.HIGHEST_PROTOCOL)
        pending.replace(path)
    def _live(self) -> tuple[MemoryReservation, ...]:
        for _path in self.root.glob('*.pending'):
            try: _reservation = self._read(_path)
            except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
                _path.unlink(missing_ok=True)
                continue
            if _reservation.owner.is_alive() is False: _path.unlink(missing_ok=True)
        live: list[MemoryReservation] = []
        for path in self.root.glob('*.lease'):
            if (reservation := self._read(path)).owner.is_alive() is False: path.unlink()
            else: live.append(reservation)
        return tuple(live)
    def claim(self, execution_id: str, repository: str, forecast_kib: int, *, lane: AdmissionLane=HeavyAuditLane(), directory: str='', read_memory: Callable[[], HostMemory]=HostMemory.read, budget: AdmissionBudget=ForecastAdmissionBudget()) -> bool:
        with self._locked():
            if not (effective_lane := lane.effective_for(forecast_kib)).permits_claim(effective_lane.channel_for(repository, directory or repository), forecast_kib, self._live(), read_memory(), budget=budget):
                return False
            if self._path(execution_id).exists(): raise RuntimeError(f'Execution {execution_id} already owns a memory reservation')
            self._write(MemoryReservation(execution_id, repository, ProcessIdentity.current(), forecast_kib, forecast_kib, lane=effective_lane, directory=directory or repository))
            return True
    def delegate(self, execution_id: str, owner: ProcessIdentity) -> None:
        with self._locked():
            if not (reservation := self._read(self._path(execution_id))).owner.is_current(): raise RuntimeError(f'Execution {execution_id}: only its owner can delegate capacity')
            self._write(replace(reservation, owner=owner))
    def observe(self, execution_id: str, owner: ProcessIdentity, remaining_kib: int) -> None:
        with self._locked():
            if owner.is_alive() is False: return
            if (reservation := self._read(self._path(execution_id))).owner != owner: raise RuntimeError(f'Execution {execution_id}: memory observation changed owner')
            self._write(replace(reservation, remaining_kib=remaining_kib))
    def release(self, execution_id: str, owner: ProcessIdentity) -> None:
        with self._locked():
            if not (path := self._path(execution_id)).exists() and owner.is_alive() is False: return
            if self._read(path).owner != owner: raise RuntimeError(f'Execution {execution_id}: capacity release changed owner')
            path.unlink()
    def snapshot(self) -> tuple[MemoryReservation, ...]:
        with self._locked(): return self._live()
