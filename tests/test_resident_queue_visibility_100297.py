from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
from zmqruntime.messages import ProcessIdentity

import nominal_refactor_advisor.heavy_run_server as server_mod
from nominal_refactor_advisor.heavy_run_progress import (
    ResidentBudgetMemoryBlocker,
    ResidentQueuedProgress,
    ResidentReserveMemoryBlocker,
    ResidentSecondSlotMemoryBlocker,
    ResidentSlotsBusyBlocker,
)
from nominal_refactor_advisor.heavy_run_reservations import (
    HeavyAuditLane,
    HostMemory,
    HostMemoryReservations,
    MemoryReservation,
    ResidentDiffLane,
    ResidentQueryLane,
)
from nominal_refactor_advisor.heavy_run_server import _ResidentPool
from nominal_refactor_advisor.heavy_run_zygote import RunJob


@dataclass
class _StubBackend:
    name: str
    pid: int
    dead: bool = False


class _RecordingServer:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []
        self.progress: list[tuple[str, ResidentQueuedProgress]] = []

    def _send_job_to_backend(self, backend: _StubBackend, _target: object, job: object) -> bool:
        self.sent.append((backend.name, getattr(job, "job_id")))
        return True

    def _register_job_target(self, _job_id: str, _target: object) -> None:
        return None

    def job_progressed(self, job_id: str, progress: object) -> None:
        assert isinstance(progress, ResidentQueuedProgress)
        self.progress.append((job_id, progress))


class _FixedReservations:
    def __init__(self, entries: tuple[MemoryReservation, ...]) -> None:
        self._entries = entries

    def snapshot(self) -> tuple[MemoryReservation, ...]:
        return self._entries


@dataclass(frozen=True)
class _FixedMemoryCost:
    kib: int

    def forecast_kib(self, _floor_kib: int) -> int:
        return self.kib


@dataclass(frozen=True)
class _FixedCostRunJob(RunJob[object, object]):
    fixed_forecast_kib: int = 0

    @property
    def memory_cost(self) -> _FixedMemoryCost:  # type: ignore[override]
        return _FixedMemoryCost(self.fixed_forecast_kib)


def _job(
    job_id: str,
    directory: Path,
    *,
    lane: ResidentDiffLane,
    forecast_kib: int,
) -> RunJob[object, object]:
    return _FixedCostRunJob(
        job_id,
        str(directory),
        SimpleNamespace(caller=None),
        admission_lane=lane,
        fixed_forecast_kib=forecast_kib,
    )


def test_zero_active_budget_blocker_reports_query_lane_and_external_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """100237: a queued `nra query` with 0/4 active must report `[resident-query]`,
    the memory budget shortfall, and the external host reservation holding RAM."""
    server = _RecordingServer()
    pool = _ResidentPool(
        server,  # type: ignore[arg-type]
        (_StubBackend("ResidentAnalyzer-0", pid=4101), _StubBackend("ResidentAnalyzer-1", pid=4102)),  # type: ignore[arg-type]
    )
    holder_res = MemoryReservation(
        execution_id="deadbeef111122223333444455556666",
        repository="/repos/openhcs",
        owner=ProcessIdentity(9999, 1),
        peak_kib=4_000_000,
        remaining_kib=2_500_000,
        lane=HeavyAuditLane(),
    )
    monkeypatch.setattr(
        server_mod.HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=16_000_000, available_kib=3_000_000)),
    )
    monkeypatch.setattr(
        HostMemoryReservations,
        "here",
        classmethod(lambda cls: _FixedReservations((holder_res,))),
    )
    monkeypatch.setattr(pool._slots[0], "current_pss_kib", lambda: 0)

    query_job = _job("bdcd21679afb4ab5", tmp_path / "openhcs", lane=ResidentQueryLane(), forecast_kib=500_000)
    pool.dispatch(query_job)  # type: ignore[arg-type]

    assert server.sent == []
    assert len(server.progress) == 1
    job_id, progress = server.progress[0]
    assert job_id == "bdcd21679afb4ab5"
    assert progress.active_workers == 0
    assert progress.worker_count == 2
    assert isinstance(progress.blocker, ResidentBudgetMemoryBlocker)
    assert "[resident-query]" in progress.description
    assert "resident diff-base worker" not in progress.description
    assert "0/2 active" in progress.description
    assert "shortfall" in progress.description
    assert "deadbeef" in progress.description
    assert "pid 9999" in progress.description
    summary = progress.summary()
    assert summary["lane"] == "resident-query"
    assert summary["blocker"] == "memory_budget"
    assert summary["occupying"] == [
        {
            "execution_id": "deadbeef111122223333444455556666",
            "worker_pid": 9999,
            "repository": "/repos/openhcs",
            "reclaiming": False,
        }
    ]


def test_one_active_second_slot_floor_reports_occupying_slot_holder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """100297: a diff-base job queued at 1/2 active due to the second-slot floor
    must name the occupying resident operation and worker PID plus the floor blocker."""
    server = _RecordingServer()
    pool = _ResidentPool(
        server,  # type: ignore[arg-type]
        (_StubBackend("ResidentAnalyzer-0", pid=4201), _StubBackend("ResidentAnalyzer-1", pid=4202)),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        server_mod.HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=32_000_000, available_kib=12_000_000)),
    )
    monkeypatch.setattr(
        HostMemoryReservations,
        "here",
        classmethod(lambda cls: _FixedReservations(())),
    )
    monkeypatch.setattr(pool._slots[0], "current_pss_kib", lambda: 0)
    monkeypatch.setattr(pool._slots[1], "current_pss_kib", lambda: 0)

    first = _job("aaaa111122223333", tmp_path / "openhcs", lane=ResidentDiffLane(), forecast_kib=400_000)
    pool.dispatch(first)  # type: ignore[arg-type]
    assert server.sent == [("ResidentAnalyzer-0", "aaaa111122223333")]

    # Drop available RAM below second_slot_min_available_kib so the 2nd diff job queues.
    monkeypatch.setattr(
        server_mod.HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=32_000_000, available_kib=pool.second_slot_min_available_kib - 1024)),
    )
    second = _job("265a5e3a8d994b9a", tmp_path / "openhcs", lane=ResidentDiffLane(), forecast_kib=400_000)
    pool.dispatch(second)  # type: ignore[arg-type]

    assert len(server.progress) == 1
    job_id, progress = server.progress[0]
    assert job_id == "265a5e3a8d994b9a"
    assert isinstance(progress.blocker, ResidentSecondSlotMemoryBlocker)
    assert "[resident-diff]" in progress.description
    assert "1/2 active" in progress.description
    assert "second-slot floor" in progress.description
    assert "aaaa1111" in progress.description
    assert "pid 4201" in progress.description
    assert progress.summary()["blocker"] == "second_slot_memory_floor"


def test_all_slots_busy_and_holder_turnover_republishes_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When all slots are busy and the occupying holder changes while queue position
    remains 1, the waiting job receives an updated progress event with the new holder."""
    server = _RecordingServer()
    pool = _ResidentPool(
        server,  # type: ignore[arg-type]
        (_StubBackend("ResidentAnalyzer-0", pid=4301),),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(pool, "_memory_admission_block", lambda *a, **kw: (None, ()))

    j1 = _job("11111111aaaaaaaa", tmp_path / "repo-a", lane=ResidentDiffLane(), forecast_kib=100_000)
    j2 = _job("22222222bbbbbbbb", tmp_path / "repo-b", lane=ResidentDiffLane(), forecast_kib=100_000)
    pool.dispatch(j1)  # type: ignore[arg-type]
    pool.dispatch(j2)  # type: ignore[arg-type]

    assert len(server.progress) == 1
    assert isinstance(server.progress[0][1].blocker, ResidentSlotsBusyBlocker)
    assert "11111111" in server.progress[0][1].description

    # Duplicate publish with identical state is suppressed.
    pool._publish_queue_positions()
    assert len(server.progress) == 1

    # Slot transitions to reclaiming -> holder changes -> republished even at ahead=1.
    pool._slots[0].begin_reclaim()
    pool._publish_queue_positions()
    assert len(server.progress) == 2
    assert "reclaiming" in server.progress[1][1].description
    assert server.progress[1][1].occupying[0].reclaiming is True


def test_warm_slot_reserve_blocker_reports_reserve_and_pss(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Zero-growth warm slot blocked by lane reserve reports `memory_reserve`."""
    server = _RecordingServer()
    pool = _ResidentPool(
        server,  # type: ignore[arg-type]
        (_StubBackend("ResidentAnalyzer-0", pid=4401),),  # type: ignore[arg-type]
    )
    monkeypatch.setattr(
        server_mod.HostMemory,
        "read",
        classmethod(lambda cls: HostMemory(total_kib=16_000_000, available_kib=500_000)),
    )
    monkeypatch.setattr(
        HostMemoryReservations,
        "here",
        classmethod(lambda cls: _FixedReservations(())),
    )
    monkeypatch.setattr(pool._slots[0], "current_pss_kib", lambda: 600_000)

    job = _job("33333333cccccccc", tmp_path / "repo-c", lane=ResidentQueryLane(), forecast_kib=400_000)
    pool.dispatch(job)  # type: ignore[arg-type]

    assert len(server.progress) == 1
    progress = server.progress[0][1]
    assert isinstance(progress.blocker, ResidentReserveMemoryBlocker)
    assert "below reserve" in progress.description
    assert "warm slot PSS 600000 KiB" in progress.description
    assert progress.summary()["blocker"] == "memory_reserve"
