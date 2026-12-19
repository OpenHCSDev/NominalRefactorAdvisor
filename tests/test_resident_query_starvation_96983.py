from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
from zmqruntime.messages import ProcessIdentity

from nominal_refactor_advisor.heavy_run_reservations import (
    HostMemory,
    HostMemoryReservations,
    MemoryReservation,
    ResidentDiffLane,
    ResidentQueryLane,
)
from nominal_refactor_advisor.heavy_run_server import _ResidentPool


@dataclass
class _StubBackend:
    dead: bool = False
    pss_kib: int = 0
    pid: int | None = None

    def current_pss_kib(self) -> int:
        return self.pss_kib


@dataclass
class _StubMemoryCost:
    forecast: int

    def forecast_kib(self, active_count: int = 0) -> int:
        del active_count
        return self.forecast


@dataclass
class _StubRequest:
    caller: Any = None


@dataclass
class _StubJob:
    job_id: str
    admission_lane: Any
    memory_cost: _StubMemoryCost
    directory: str = "/tmp/repo"
    memory_workload_identity: str = ""
    request: _StubRequest = field(default_factory=_StubRequest)
    execution_timeout_seconds: float | None = None


class _StubServer:
    def __init__(self) -> None:
        self.started: list[tuple[str, _StubBackend]] = []
        self.registered: list[str] = []
        self.progressed: list[tuple[str, Any]] = []
        self.cancelled: set[str] = set()

    def _register_job_target(self, job_id: str, target: Any) -> None:
        del target
        self.registered.append(job_id)

    def _send_job_to_backend(self, backend: _StubBackend, target: Any, job: _StubJob) -> bool:
        del target
        self.started.append((job.job_id, backend))
        return True

    def job_progressed(self, job_id: str, progress: Any) -> None:
        self.progressed.append((job_id, progress))

    def _is_cancelled_or_done(self, job_id: str) -> bool:
        return job_id in self.cancelled

    def record_cancel_reason(self, job_id: str, reason: str) -> None:
        del job_id, reason

    def _resolve_cancelled(self, job_id: str) -> None:
        self.cancelled.add(job_id)


def _patch_memory(
    monkeypatch: pytest.MonkeyPatch,
    *,
    available_kib: int,
    total_kib: int = 16_777_216,
    reservations: tuple[MemoryReservation, ...] = (),
) -> None:
    monkeypatch.setattr(
        HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=total_kib, available_kib=available_kib)),
    )

    class _StubStore:
        def snapshot(self) -> tuple[MemoryReservation, ...]:
            return reservations

    monkeypatch.setattr(HostMemoryReservations, "here", classmethod(lambda cls: _StubStore()))


def test_resident_pool_admits_query_behind_memory_blocked_diff_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 2.5 GiB available -> 2.6 GiB diff-base forecast cannot fit, 128 MiB query fits easily.
    _patch_memory(monkeypatch, available_kib=2_500_000)
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]

    heavy_diff = _StubJob(
        job_id="diff-1",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=2_621_440),
    )
    light_query = _StubJob(
        job_id="query-1",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )

    pool.dispatch(heavy_diff)  # type: ignore[arg-type]
    assert server.started == []
    assert [j.job_id for j in pool._pending] == ["diff-1"]

    # Put query behind diff in pending and drain: query must NOT starve at 0/2 active.
    pool._pending.append(light_query)  # type: ignore[arg-type]
    pool.drain()
    assert [job_id for job_id, _ in server.started] == ["query-1"]
    assert [j.job_id for j in pool._pending] == ["diff-1"]


def test_resident_pool_prioritizes_query_ahead_of_pending_diff_jobs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_memory(monkeypatch, available_kib=8_000_000)
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(),))  # type: ignore[arg-type]

    running = _StubJob(
        job_id="diff-running",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=500_000),
    )
    queued_diff = _StubJob(
        job_id="diff-queued",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=500_000),
    )
    queued_query = _StubJob(
        job_id="query-queued",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )

    pool.dispatch(running)  # type: ignore[arg-type]
    pool.dispatch(queued_diff)  # type: ignore[arg-type]
    pool.dispatch(queued_query)  # type: ignore[arg-type]

    assert [j.job_id for j in pool._pending] == ["query-queued", "diff-queued"]


def test_resident_query_bypasses_second_slot_headroom_when_diff_slot_active(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Available RAM is below second_slot_min_available_kib, but well above
    # ResidentQueryLane's own reserve + 128 MiB forecast.
    below_second_slot = _ResidentPool.second_slot_min_available_kib - 100_000
    _patch_memory(monkeypatch, available_kib=below_second_slot)
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]

    first_diff = _StubJob(
        job_id="diff-1",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=200_000),
    )
    second_diff = _StubJob(
        job_id="diff-2",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=200_000),
    )
    second_query = _StubJob(
        job_id="query-2",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )

    pool.dispatch(first_diff)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1"]

    # Second ResidentDiffLane job must wait for second_slot_min_available_kib.
    pool.dispatch(second_diff)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1"]

    # Lightweight ResidentQueryLane job is admitted immediately onto the second slot.
    pool.dispatch(second_query)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1", "query-2"]


def test_resident_query_admitted_while_diff_audit_holds_large_reservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """98448: heavy diff-base reservations must not starve lightweight queries when RAM is healthy."""
    available_kib = ResidentQueryLane.min_reserve_kib + 500_000
    _patch_memory(monkeypatch, available_kib=available_kib)
    diff_reservation = MemoryReservation(
        execution_id="diff-1",
        repository="/repo",
        owner=ProcessIdentity.current(),
        peak_kib=2_500_000,
        remaining_kib=2_500_000,
        lane=ResidentDiffLane(),
    )
    monkeypatch.setattr(
        HostMemoryReservations,
        "snapshot",
        lambda self: (diff_reservation,),
    )
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]

    running_diff = _StubJob(
        job_id="diff-1",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=200_000),
    )
    # Mark slot 0 active directly so we test slot 1 admission under an active heavy reservation.
    pool._start_on_slot(pool._slots[0], running_diff)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1"]

    queued_query = _StubJob(
        job_id="query-1",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )
    pool.dispatch(queued_query)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1", "query-1"]


def test_resident_query_still_respects_own_reserve_and_query_reservations() -> None:
    """98448: ResidentQueryLane still accounts for concurrent query reservations and reserve floor."""
    lane = ResidentQueryLane()
    diff_res = MemoryReservation(
        execution_id="diff-1",
        repository="/repo",
        owner=ProcessIdentity.current(),
        peak_kib=2_500_000,
        remaining_kib=2_500_000,
        lane=ResidentDiffLane(),
    )
    query_res = MemoryReservation(
        execution_id="query-1",
        repository="/repo",
        owner=ProcessIdentity.current(),
        peak_kib=262_144,
        remaining_kib=262_144,
        lane=ResidentQueryLane(),
    )
    assert lane.reserved_growth_kib((diff_res, query_res)) == 262_144
    assert ResidentDiffLane().reserved_growth_kib((diff_res, query_res)) == 2_762_144
