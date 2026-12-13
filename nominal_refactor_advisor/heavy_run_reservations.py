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
from typing import ClassVar

from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.runtime_layout import RuntimeLayout


@dataclass(frozen=True)
class HostMemory:
    """The host's memory as `/proc/meminfo` reports it, in KiB."""

    available_kib: int
    total_kib: int

    reserve_share: ClassVar[float] = 0.15
    """Keep this fraction of physical RAM free for heavy audits; never shrinks under pressure."""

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

    def spare_kib_with_reserve(self, reserve_share: float, min_reserve_kib: int = 0) -> int:
        reserve_kib = max(min_reserve_kib, int(self.total_kib * reserve_share))
        return max(0, self.available_kib - reserve_kib)

    @property
    def spare_kib(self) -> int:
        return self.spare_kib_with_reserve(self.reserve_share)


@dataclass(frozen=True)
class AdmissionLane(ABC):
    """Scheduling lane owning slot pool, channel isolation, RAM reserve, and queue priority."""

    lane_name: ClassVar[str]
    priority: ClassVar[int]
    max_jobs: ClassVar[int]
    reserve_share: ClassVar[float]
    min_reserve_kib: ClassVar[int] = 0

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

    def budget_kib(self, memory: HostMemory) -> int:
        """Host memory available to this lane after applying its reserve floor."""
        return memory.spare_kib_with_reserve(self.reserve_share, self.min_reserve_kib)

    @abstractmethod
    def counts_growth_of(self, other: AdmissionLane) -> bool:
        """Whether a live job or lease in `other` counts against this lane's memory budget."""
        raise NotImplementedError

    def shares_slot_pool_with(self, other: AdmissionLane) -> bool:
        """Whether `other` draws from this lane's concurrent-job slot pool."""
        return self == other

    def reserved_growth_kib(self, reservations: tuple[MemoryReservation, ...]) -> int:
        """Total remaining reserved growth across live leases that count against this lane."""
        return sum(
            item.remaining_kib for item in reservations if self.counts_growth_of(item.lane)
        )

    def permits_claim(
        self,
        channel: str,
        forecast_kib: int,
        live: tuple[MemoryReservation, ...],
        memory: HostMemory,
    ) -> bool:
        """Decide whether live host leases and memory admit one new claim in this lane."""
        same_pool = tuple(item for item in live if self.shares_slot_pool_with(item.lane))
        if len(same_pool) >= self.slot_limit():
            return False
        if any(item.channel == channel for item in same_pool):
            return False
        return self.budget_kib(memory) - self.reserved_growth_kib(live) >= forecast_kib


@dataclass(frozen=True)
class HeavyAuditLane(AdmissionLane):
    """Default lane for full scans and `--diff-base` runs: 1 per repo, 15% RAM reserve."""

    lane_name: ClassVar[str] = "heavy-audit"
    priority: ClassVar[int] = 1
    max_jobs: ClassVar[int] = 3
    reserve_share: ClassVar[float] = HostMemory.reserve_share

    def channel_for(self, repository: str, directory: str) -> str:
        return repository

    def counts_growth_of(self, other: AdmissionLane) -> bool:
        return True


@dataclass(frozen=True)
class CodemodFastLane(AdmissionLane):
    """Bounded fast lane for small AST codemods: 1 per worktree, 5% (min 512 MiB) reserve.

    Codemods forecasting above `max_forecast_kib` demote automatically to `HeavyAuditLane`.
    """

    lane_name: ClassVar[str] = "codemod-fast"
    priority: ClassVar[int] = 0
    max_jobs: ClassVar[int] = 2
    reserve_share: ClassVar[float] = 0.05
    min_reserve_kib: ClassVar[int] = 524_288
    max_forecast_kib: ClassVar[int] = 524_288

    def effective_for(self, forecast_kib: int) -> AdmissionLane:
        if forecast_kib > self.max_forecast_kib:
            return HeavyAuditLane()
        return self

    def channel_for(self, repository: str, directory: str) -> str:
        return f"codemod:{Path(directory).resolve()}"

    def counts_growth_of(self, other: AdmissionLane) -> bool:
        return self.shares_slot_pool_with(other)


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
        return cls(RuntimeLayout.default().admissions)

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
        live: list[MemoryReservation] = []
        for path in self.root.glob('*.lease'):
            reservation = self._read(path)
            if reservation.owner.is_alive() is False:
                path.unlink()
            else:
                live.append(reservation)
        return tuple(live)

    def claim(
        self,
        execution_id: str,
        repository: str,
        forecast_kib: int,
        *,
        lane: AdmissionLane = HeavyAuditLane(),
        directory: str = "",
        read_memory: Callable[[], HostMemory] = HostMemory.read,
    ) -> bool:
        with self._locked():
            live = self._live()
            effective_lane = lane.effective_for(forecast_kib)
            channel = effective_lane.channel_for(repository, directory or repository)
            if not effective_lane.permits_claim(channel, forecast_kib, live, read_memory()):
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
