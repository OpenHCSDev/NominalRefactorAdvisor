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




def test_resident_query_positive_growth_funds_all_live_reservations(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """100411: positive-growth queries must still fund all live heavy future reservations."""
    available_kib = ResidentQueryLane.min_reserve_kib + 500_000
    diff_reservation = MemoryReservation(
        execution_id="diff-1",
        repository="/repo",
        owner=ProcessIdentity.current(),
        peak_kib=2_500_000,
        remaining_kib=2_500_000,
        lane=ResidentDiffLane(),
    )
    _patch_memory(monkeypatch, available_kib=available_kib, reservations=(diff_reservation,))
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]

    running_diff = _StubJob(
        job_id="diff-1",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=200_000),
    )
    pool._start_on_slot(pool._slots[0], running_diff)  # type: ignore[arg-type]

    # Cold slot (current_pss_kib == 0) has positive expected growth (131_072 KiB),
    # which cannot fit alongside the 2.5 GiB live heavy reservation.
    cold_query = _StubJob(
        job_id="query-cold",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )
    pool.dispatch(cold_query)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1"]
    assert [j.job_id for j in pool._pending] == ["query-cold"]


def test_resident_query_zero_growth_on_warm_slot_admitted_above_reserve_floor(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """100411: genuinely zero added growth on an already-warm slot bypasses other future promises."""
    available_kib = ResidentQueryLane.min_reserve_kib + 500_000
    diff_reservation = MemoryReservation(
        execution_id="diff-1",
        repository="/repo",
        owner=ProcessIdentity.current(),
        peak_kib=2_500_000,
        remaining_kib=2_500_000,
        lane=ResidentDiffLane(),
    )
    _patch_memory(monkeypatch, available_kib=available_kib, reservations=(diff_reservation,))
    server = _StubServer()
    pool = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]
    monkeypatch.setattr(pool._slots[1], "current_pss_kib", lambda: 200_000)

    running_diff = _StubJob(
        job_id="diff-1",
        admission_lane=ResidentDiffLane(),
        memory_cost=_StubMemoryCost(forecast=200_000),
    )
    pool._start_on_slot(pool._slots[0], running_diff)  # type: ignore[arg-type]

    # Warm slot (current_pss_kib=200_000 >= forecast=131_072) has 0 added growth.
    warm_query = _StubJob(
        job_id="query-warm",
        admission_lane=ResidentQueryLane(),
        memory_cost=_StubMemoryCost(forecast=131_072),
    )
    pool.dispatch(warm_query)  # type: ignore[arg-type]
    assert [job_id for job_id, _ in server.started] == ["diff-1", "query-warm"]

    # Below reserve floor, even zero-growth warm queries must wait.
    _patch_memory(
        monkeypatch,
        available_kib=ResidentQueryLane.min_reserve_kib - 10_000,
        reservations=(diff_reservation,),
    )
    pool2 = _ResidentPool(server, (_StubBackend(), _StubBackend()))  # type: ignore[arg-type]
    monkeypatch.setattr(pool2._slots[1], "current_pss_kib", lambda: 200_000)
    pool2._start_on_slot(pool2._slots[0], running_diff)  # type: ignore[arg-type]
    pool2.dispatch(warm_query)  # type: ignore[arg-type]
    assert [j.job_id for j in pool2._pending] == ["query-warm"]


def test_resident_query_lane_counts_all_live_reservations() -> None:
    """100411: AdmissionLane.reserved_growth_kib preserves all live promises for ResidentQueryLane."""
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
    assert ResidentQueryLane().reserved_growth_kib((diff_res, query_res)) == 2_762_144
