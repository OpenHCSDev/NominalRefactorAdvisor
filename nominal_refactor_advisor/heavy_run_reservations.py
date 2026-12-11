"""Host-wide capacity leases shared by NRA helpers and source generations.

A claim is written before forking. The child waits until its exact process identity
owns that claim, so a parent dying during handoff never leaves unreserved work running.
Only proven-dead owners are removed; an inaccessible owner retains its capacity.
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
import fcntl
import hashlib
from pathlib import Path
import pickle

from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.runtime_layout import RuntimeLayout


@dataclass(frozen=True)
class MemoryReservation:
    execution_id: str
    repository: str
    owner: ProcessIdentity
    peak_kib: int
    remaining_kib: int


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
        self, execution_id: str, repository: str, forecast_kib: int,
        maximum_jobs: int, available_kib: Callable[[], int],
    ) -> bool:
        with self._locked():
            live = self._live()
            if len(live) >= maximum_jobs or any(item.repository == repository for item in live):
                return False
            if available_kib() - sum(item.remaining_kib for item in live) < forecast_kib:
                return False
            if self._path(execution_id).exists():
                raise RuntimeError(f'Execution {execution_id} already owns a memory reservation')
            self._write(MemoryReservation(
                execution_id, repository, ProcessIdentity.current(), forecast_kib, forecast_kib,
            ))
            return True

    def can_grow(self, available_kib: Callable[[], int]) -> bool:
        with self._locked():
            return available_kib() >= sum(item.remaining_kib for item in self._live())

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
