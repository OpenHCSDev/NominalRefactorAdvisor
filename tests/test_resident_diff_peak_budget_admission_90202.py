from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest

from nominal_refactor_advisor.heavy_run_memory_cost import (
    HeavyJobMemoryCost,
    WorkloadMemoryCost,
)
from nominal_refactor_advisor.heavy_run_reservations import (
    HostMemory,
    HostMemoryReservations,
    ResidentDiffLane,
)
from nominal_refactor_advisor.heavy_run_server import _ResidentPool
from nominal_refactor_advisor.heavy_run_zygote import RunJob
from nominal_refactor_advisor.worker_plan import ProcessTreeMemory


def test_resident_diff_lane_reserve_and_cold_forecast_scale_with_modules() -> None:
    """ResidentDiffLane protects the emergency floor and scales cold forecasts with module count (90202)."""
    lane = ResidentDiffLane()
    assert lane.min_reserve_kib >= HostMemory.emergency_floor_cap_kib
    assert lane.idle_admit_cap_kib == 0
    small_forecast = lane.cold_forecast_kib(20)
    full_core_forecast = lane.cold_forecast_kib(900)
    assert small_forecast == lane.cold_base_kib + 20 * lane.cold_per_module_kib
    assert full_core_forecast > 1_500_000
    assert lane.required_budget_kib(2_500_000, has_active_counted=False) == 2_500_000


def test_cold_shared_repo_workload_honors_recorded_repo_peak(tmp_path: Path) -> None:
    """A cold ResidentDiffLane workload honors a higher remembered repository peak instead of clamping to cold_floor (90202)."""
    repo_cost = HeavyJobMemoryCost(tmp_path / "repo_peak")
    repo_cost.remember_lower_bound(2_537_554)  # ~2.42 GiB
    wl_cost = WorkloadMemoryCost(
        tmp_path / "cold_diff_workload",
        repo_cost,
        cold_cap_kib=ResidentDiffLane().cold_forecast_kib(50),
        shares_repo_peak=True,
    )
    assert wl_cost.forecast_kib(0) == 2_537_554


@dataclass
class _StubBackend:
    name: str = "ResidentAnalyzer-0"
    pid: int = 424242
    dead: bool = False


class _StubServer:
    def __init__(self) -> None:
        self.dispatched: list[str] = []
        self.registered: list[str] = []
        self.progressed: list[tuple[str, int]] = []

    def _send_job_to_backend(self, backend: object, target: object, job: object) -> bool:
        self.dispatched.append(job.job_id)  # type: ignore[attr-defined]
        return True

    def _register_job_target(self, job_id: str, target: object) -> None:
        self.registered.append(job_id)

    def job_progressed(self, job_id: str, progress: object) -> None:
        self.progressed.append((job_id, progress.ahead))  # type: ignore[attr-defined]

    def _is_cancelled_or_done(self, job_id: str) -> bool:
        return False


def test_resident_pool_queues_when_headroom_below_forecast_and_admits_when_recovered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """_ResidentPool queues a 2.42 GiB diff scan when MemAvailable is too tight, then admits once headroom recovers (90202)."""
    repo_dir = tmp_path / "core_repo"
    repo_dir.mkdir()
    peak_kib = 2_537_554  # ~2.42 GiB
    workload_id = "diff:full-core"
    cost = WorkloadMemoryCost.for_workload(
        str(repo_dir),
        workload_id,
        lane=ResidentDiffLane(),
        module_count=900,
    )
    cost.remember_lower_bound(peak_kib)

    server = _StubServer()
    backend = _StubBackend()
    pool = _ResidentPool(server, (backend,))  # type: ignore[arg-type]

    job = RunJob(
        job_id="job-full-core-diff",
        directory=str(repo_dir),
        request=type("_Req", (), {"caller": None})(),  # type: ignore[arg-type]
        memory_workload_identity=workload_id,
        admission_lane=ResidentDiffLane(),
        module_count=900,
    )

    tight_mem = HostMemory(total_kib=32_000_000, available_kib=3_000_000)
    plenty_mem = HostMemory(total_kib=32_000_000, available_kib=8_000_000)
    current_mem = [tight_mem]

    monkeypatch.setattr(HostMemory, "read", classmethod(lambda cls: current_mem[0]))
    monkeypatch.setattr(HostMemoryReservations, "snapshot", lambda self: ())
    monkeypatch.setattr(
        ProcessTreeMemory,
        "read",
        classmethod(lambda cls, pid: ProcessTreeMemory(proportional_kib=200_000)),
    )

    pool.dispatch(job)
    assert server.dispatched == []
    assert pool.has_pending()

    current_mem[0] = plenty_mem
    pool.drain()
    assert server.dispatched == ["job-full-core-diff"]
    assert not pool.has_pending()
