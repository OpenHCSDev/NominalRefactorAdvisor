"""Host-wide capacity leases shared by NRA helpers and source generations.

A claim is written before forking. The child waits until its exact process identity
owns that claim, so a parent dying during handoff never leaves unreserved work running.
Only proven-dead owners are removed; an inaccessible owner retains its capacity.
"""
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


@dataclass(frozen=True)
class HostMemory:
    """The host's memory as `/proc/meminfo` reports it, in KiB."""

    available_kib: int
    total_kib: int

    reserve_share: ClassVar[float] = 0.20
    """Keep this fraction of physical RAM free for heavy audits; never shrinks under pressure."""
    critical_floor_cap_kib: ClassVar[int] = 2_621_440
    """Sustained watchdog kill floor (2.5 GiB on >=10 GiB hosts) protecting connector headroom."""
    emergency_floor_cap_kib: ClassVar[int] = 1_835_008
    """Immediate watchdog kill threshold (1.75 GiB on >=9 GiB hosts) before swap thrashing."""
    max_worker_share: ClassVar[float] = 0.42
    """Single-worker PSS ceiling as a share of physical RAM (~6.5 GiB on 15.5 GiB hosts)."""

    @classmethod
    def read(cls) -> HostMemory:
        fields = {
            name: int(value.split()[0])
            for name, _, value in (
                line.partition(":") for line in Path("/proc/meminfo").read_text().splitlines()
            )
        }
        return cls(fields["MemAvailable"], fields["MemTotal"])

    @classmethod
    def available_budget(cls) -> int:
        return cls.read().spare_kib

    def effective_reserve_kib(self, reserve_share: float, min_reserve_kib: int = 0) -> int:
        capped_floor = min(min_reserve_kib, self.total_kib // 3)
        return max(capped_floor, int(self.total_kib * reserve_share))

    def spare_kib_with_reserve(self, reserve_share: float, min_reserve_kib: int = 0) -> int:
        reserve_kib = self.effective_reserve_kib(reserve_share, min_reserve_kib)
        return max(0, self.available_kib - reserve_kib)

    def critical_floor_kib(self) -> int:
        return min(self.critical_floor_cap_kib, self.total_kib // 4)

    def emergency_floor_kib(self) -> int:
        return min(self.emergency_floor_cap_kib, self.total_kib // 5)

    def max_worker_kib(self) -> int:
        return int(self.total_kib * self.max_worker_share)

    @property
    def spare_kib(self) -> int:
        return self.spare_kib_with_reserve(self.reserve_share, HeavyAuditLane.min_reserve_kib)


@dataclass(frozen=True)
class AdmissionBudget:
    """An enforced bound needs its entire amount free before admission."""

    def required_spare_kib(
        self,
        lane: AdmissionLane,
        requested_kib: int,
        *,
        has_active_counted: bool,
    ) -> int:
        return requested_kib


@dataclass(frozen=True)
class ForecastAdmissionBudget(AdmissionBudget):
    """Estimated NRA peaks retain the lane's idle-host forecast policy."""

    def required_spare_kib(
        self,
        lane: AdmissionLane,
        requested_kib: int,
        *,
        has_active_counted: bool,
    ) -> int:
        return lane.required_budget_kib(
            requested_kib, has_active_counted=has_active_counted
        )


@dataclass(frozen=True)
class AdmissionLane(ABC):
    """Scheduling lane owning slot pool, channel isolation, RAM reserve, and queue priority."""

    lane_name: ClassVar[str]
    priority: ClassVar[int]
    aging_promotion_seconds: ClassVar[float] = 0.0
    max_jobs: ClassVar[int]
    reserve_share: ClassVar[float]
    min_reserve_kib: ClassVar[int] = 0
    idle_admit_cap_kib: ClassVar[int] = 0
    """When nonzero and no counted lease is active, cap the first job's required spare budget so a
    historical outlier peak cannot permanently starve an idle host."""
    cold_fallback_cap_kib: ClassVar[int] = 1_572_864
    """Cold-workload memory forecast cap before a workload records its own measured peak."""
    shares_repo_peak_history: ClassVar[bool] = True
    """Whether cold forecasts read and completed runs update the shared repository peak."""
    cold_base_kib: ClassVar[int] = 0
    cold_per_module_kib: ClassVar[int] = 0
    cold_max_kib: ClassVar[int] = 0

    @contextmanager
    def local_guard(self) -> Iterator[None]:
        """The shared ledger already admits ordinary local work; no second capacity gate."""
        yield

    def permits_second_slot(self, available_kib: int, min_available_kib: int) -> bool:
        """Whether host RAM permits opening an additional concurrent resident slot."""
        return available_kib >= min_available_kib

    def cold_forecast_kib(self, module_count: int = 0) -> int:
        """Cold-workload memory forecast before a workload records its own measured peak."""
        if self.cold_per_module_kib <= 0:
            return self.cold_fallback_cap_kib
        scaled = self.cold_base_kib + max(0, module_count) * self.cold_per_module_kib
        return min(self.cold_max_kib, max(self.cold_fallback_cap_kib, scaled))

    def cohort_module_bucket(self, module_count: int) -> int:
        """Coarse power-of-two module tier (min 256) isolating scoped vs full-repo cohorts."""
        return 1 << max(8, (max(1, module_count) - 1).bit_length())

    def workload_identity(
        self,
        domain: str,
        module_count: int,
        exact_identity: Callable[[], str],
    ) -> str:
        """Select the memory-forecast cohort key for a workload in this lane."""
        del domain, module_count
        return exact_identity()

    def select_backend(self, backends: Any) -> Any:
        """Select which worker backend serves jobs admitted in this lane."""
        return backends.zygote_backend

    @classmethod
    def slot_limit(cls) -> int:
        """Cap concurrent jobs in this lane by both `max_jobs` and available cores."""
        return max(1, min(cls.max_jobs, (os.cpu_count() or 2) - 1))

    def effective_for(self, forecast_kib: int) -> AdmissionLane:
        """Return the lane governing a job with this forecast peak."""
        return self

    @abstractmethod
    def channel_for(self, repository: str, directory: str) -> str:
        """Serialization key: at most one job in this lane runs per channel at a time."""
        raise NotImplementedError

    def effective_reserve_kib(self, memory: HostMemory) -> int:
        """Reserve floor this lane protects on `memory`."""
        return memory.effective_reserve_kib(self.reserve_share, self.min_reserve_kib)

    def budget_kib(self, memory: HostMemory) -> int:
        """Host memory available to this lane after applying its reserve floor."""
        return memory.spare_kib_with_reserve(self.reserve_share, self.min_reserve_kib)

    def effective_priority(self, waited_seconds: float) -> float:
        """Lane priority after wait-time aging so slower lanes never starve indefinitely."""
        if self.aging_promotion_seconds <= 0.0:
            return float(self.priority)
        return max(
            0.0,
            float(self.priority) - max(waited_seconds, 0.0) / self.aging_promotion_seconds,
        )

    def shares_slot_pool_with(self, other: AdmissionLane) -> bool:
        """Whether `other` draws from this lane's concurrent-job slot pool."""
        return self == other

    def reserved_growth_kib(self, reservations: tuple[MemoryReservation, ...]) -> int:
        """Total remaining reserved growth across all live leases on the host memory ledger."""
        return sum(item.remaining_kib for item in reservations)

    def required_budget_kib(self, forecast_kib: int, *, has_active_counted: bool) -> int:
        if not has_active_counted and self.idle_admit_cap_kib > 0:
            return min(forecast_kib, self.idle_admit_cap_kib)
        return forecast_kib

    def permits_claim(
        self,
        channel: str,
        forecast_kib: int,
        live: tuple[MemoryReservation, ...],
        memory: HostMemory,
        *,
        budget: AdmissionBudget = ForecastAdmissionBudget(),
    ) -> bool:
        """Decide whether live host leases and memory admit one new claim in this lane."""
        same_pool = tuple(item for item in live if self.shares_slot_pool_with(item.lane))
        if len(same_pool) >= self.slot_limit():
            return False
        if any(item.channel == channel for item in same_pool):
            return False
        has_active_counted = bool(live)
        required = budget.required_spare_kib(
            self, forecast_kib, has_active_counted=has_active_counted
        )
        return self.budget_kib(memory) - self.reserved_growth_kib(live) >= required


@dataclass(frozen=True)
class HeavyAuditLane(AdmissionLane):
    """Default lane for full scans and `--diff-base` runs: 1 per repo, max(3.0 GiB, 20%) RAM reserve."""

    lane_name: ClassVar[str] = "heavy-audit"
    priority: ClassVar[int] = 2
    aging_promotion_seconds: ClassVar[float] = 180.0
    max_jobs: ClassVar[int] = 3
    reserve_share: ClassVar[float] = HostMemory.reserve_share
    min_reserve_kib: ClassVar[int] = 3_145_728
    idle_admit_cap_kib: ClassVar[int] = 1_048_576

    def channel_for(self, repository: str, directory: str) -> str:
        return repository



@dataclass(frozen=True)
class IsolatedWorktreeLane(AdmissionLane):
    """Per-worktree admission lane with its own slot pool and isolated memory cohort."""

    priority: ClassVar[int] = 0
    shares_repo_peak_history: ClassVar[bool] = False
    channel_prefix: ClassVar[str]

    def workload_identity(
        self,
        domain: str,
        module_count: int,
        exact_identity: Callable[[], str],
    ) -> str:
        del exact_identity
        module_bucket = self.cohort_module_bucket(module_count)
        digest = hashlib.sha256(b"nra-memory-workload-v2\0")
        digest.update(
            pickle.dumps(
                (domain, self.lane_name, module_bucket),
                protocol=pickle.HIGHEST_PROTOCOL,
            )
        )
        return digest.hexdigest()

    def channel_for(self, repository: str, directory: str) -> str:
        return f"{self.channel_prefix}:{Path(directory).resolve()}"



@dataclass(frozen=True)
class CodemodFastLane(IsolatedWorktreeLane):
    """Bounded fast lane for AST codemods: 1 per worktree, 12% (min 1.75 GiB) reserve.

    Codemods share one per-repo, per-corpus-tier fast-lane memory cohort (never inheriting heavy
    `--diff-base` peaks), scale cold forecasts with submitted module count from
    `cold_fallback_cap_kib` (512 MiB) up to `cold_max_kib` (2.5 GiB), and demote automatically to
    `HeavyAuditLane` when their forecast exceeds `max_forecast_kib` (1.25 GiB).
    """

    lane_name: ClassVar[str] = "codemod-fast"
    mutation_lock_name: ClassVar[str] = "heavy-run-codemod.lock"
    channel_prefix: ClassVar[str] = "codemod"
    max_jobs: ClassVar[int] = 2
    reserve_share: ClassVar[float] = 0.12
    min_reserve_kib: ClassVar[int] = HostMemory.emergency_floor_cap_kib
    max_forecast_kib: ClassVar[int] = 1_835_008
    cold_fallback_cap_kib: ClassVar[int] = 524_288
    cold_base_kib: ClassVar[int] = 262_144
    cold_per_module_kib: ClassVar[int] = 1_280
    cold_max_kib: ClassVar[int] = 2_621_440

    @contextmanager
    def local_guard(self) -> Iterator[None]:
        """Keep codemod mutation isolation across fast/heavy memory-pool promotion."""
        path = advisor_cache_layout.host_cache_home() / self.mutation_lock_name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+b") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                print(
                    f"nra: waiting for codemod mutation serialization at {path}; "
                    "host capacity is already reserved",
                    file=sys.stderr,
                    flush=True,
                )
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def effective_for(self, forecast_kib: int) -> AdmissionLane:
        if forecast_kib > self.max_forecast_kib:
            return HeavyAuditLane()
        return self


@dataclass(frozen=True)
class ResidentDiffLane(IsolatedWorktreeLane):
    """Shared resident-process lane for read-only `--diff-base` runs.

    Concurrent callers run in worker threads inside one shared `ResidentAnalyzer` process
    sharing immutable content-addressed `ParsedModule` hashes, `ModuleSummary` records,
    and horizontal unification frontiers instead of forking a fresh 1.57 GiB worker per caller.
    """

    lane_name: ClassVar[str] = "resident-diff"
    priority: ClassVar[int] = 1
    aging_promotion_seconds: ClassVar[float] = 120.0
    channel_prefix: ClassVar[str] = "resident"
    max_jobs: ClassVar[int] = 4
    reserve_share: ClassVar[float] = 0.10
    min_reserve_kib: ClassVar[int] = HostMemory.emergency_floor_cap_kib
    idle_admit_cap_kib: ClassVar[int] = 0
    cold_fallback_cap_kib: ClassVar[int] = 393_216
    cold_base_kib: ClassVar[int] = 393_216
    cold_per_module_kib: ClassVar[int] = 1_536
    cold_max_kib: ClassVar[int] = 2_621_440

    def select_backend(self, backends: Any) -> Any:
        return backends.resident_backend


@dataclass(frozen=True)
class ResidentQueryLane(ResidentDiffLane):
    """Shared resident-process lane for read-only `nra query` invocations.

    Routes queries into the COW-forked `ResidentAnalyzer` pool so repeat and
    cross-worktree queries reuse warm in-memory `ResidentRepoStore` records
    instead of spawning an isolated 800+ MiB CLI process per query.
    """

    lane_name: ClassVar[str] = "resident-query"
    priority: ClassVar[int] = 0
    shares_repo_peak_history: ClassVar[bool] = False
    cold_fallback_cap_kib: ClassVar[int] = 131_072
    cold_base_kib: ClassVar[int] = 131_072
    cold_per_module_kib: ClassVar[int] = 256
    cold_max_kib: ClassVar[int] = 524_288

    def permits_second_slot(self, available_kib: int, min_available_kib: int) -> bool:
        del available_kib, min_available_kib
        return True


@dataclass(frozen=True)
class MemoryReservation:
    execution_id: str
    repository: str
    owner: ProcessIdentity
    peak_kib: int
    remaining_kib: int
    lane: AdmissionLane = HeavyAuditLane()
    directory: str = ""

    @property
    def channel(self) -> str:
        return self.lane.channel_for(self.repository, self.directory or self.repository)


@dataclass(frozen=True)
class HostMemoryReservations:
    root: Path

    @classmethod
    def here(cls) -> HostMemoryReservations:
        return cls(RuntimeLayout.host_default().admissions)

    @contextmanager
    def _locked(self) -> Iterator[None]:
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (self.root / 'lock').open('a+b') as stream:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)

    def _path(self, execution_id: str) -> Path:
        return self.root / (hashlib.sha256(execution_id.encode()).hexdigest() + '.lease')

    @staticmethod
    def _read(path: Path) -> MemoryReservation:
        with path.open('rb') as stream:
            value = pickle.load(stream)
        if not isinstance(value, MemoryReservation):
            raise TypeError(f'{path}: expected a memory reservation, got {type(value).__name__}')
        return value

    def _write(self, reservation: MemoryReservation) -> None:
        path = self._path(reservation.execution_id)
        pending = path.with_suffix('.pending')
        with pending.open('wb') as stream:
            pickle.dump(reservation, stream, protocol=pickle.HIGHEST_PROTOCOL)
        pending.replace(path)

    def _live(self) -> tuple[MemoryReservation, ...]:
        self._sweep_stale_pending()
        live: list[MemoryReservation] = []
        for path in self.root.glob('*.lease'):
            reservation = self._read(path)
            if reservation.owner.is_alive() is False:
                path.unlink()
            else:
                live.append(reservation)
        return tuple(live)

    def _sweep_stale_pending(self) -> None:
        for path in self.root.glob('*.pending'):
            try:
                reservation = self._read(path)
            except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
                path.unlink(missing_ok=True)
                continue
            if reservation.owner.is_alive() is False:
                path.unlink(missing_ok=True)

    def claim(
        self,
        execution_id: str,
        repository: str,
        forecast_kib: int,
        *,
        lane: AdmissionLane = HeavyAuditLane(),
        directory: str = "",
        read_memory: Callable[[], HostMemory] = HostMemory.read,
        budget: AdmissionBudget = ForecastAdmissionBudget(),
    ) -> bool:
        with self._locked():
            live = self._live()
            effective_lane = lane.effective_for(forecast_kib)
            channel = effective_lane.channel_for(repository, directory or repository)
            if not effective_lane.permits_claim(
                channel, forecast_kib, live, read_memory(), budget=budget
            ):
                return False
            if self._path(execution_id).exists():
                raise RuntimeError(f'Execution {execution_id} already owns a memory reservation')
            self._write(MemoryReservation(
                execution_id,
                repository,
                ProcessIdentity.current(),
                forecast_kib,
                forecast_kib,
                lane=effective_lane,
                directory=directory or repository,
            ))
            return True

    def delegate(self, execution_id: str, owner: ProcessIdentity) -> None:
        with self._locked():
            reservation = self._read(self._path(execution_id))
            if not reservation.owner.is_current():
                raise RuntimeError(f'Execution {execution_id}: only its owner can delegate capacity')
            self._write(replace(reservation, owner=owner))

    def observe(self, execution_id: str, owner: ProcessIdentity, remaining_kib: int) -> None:
        with self._locked():
            # Another helper may already have reaped this dead owner's reservation.
            if owner.is_alive() is False:
                return
            reservation = self._read(self._path(execution_id))
            if reservation.owner != owner:
                raise RuntimeError(f'Execution {execution_id}: memory observation changed owner')
            self._write(replace(reservation, remaining_kib=remaining_kib))

    def release(self, execution_id: str, owner: ProcessIdentity) -> None:
        with self._locked():
            path = self._path(execution_id)
            if not path.exists() and owner.is_alive() is False:
                return
            reservation = self._read(path)
            if reservation.owner != owner:
                raise RuntimeError(f'Execution {execution_id}: capacity release changed owner')
            path.unlink()

    def snapshot(self) -> tuple[MemoryReservation, ...]:
        with self._locked():
            return self._live()
