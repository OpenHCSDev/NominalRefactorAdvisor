from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from nominal_refactor_advisor.heavy_run_memory_cost import (
    HeavyJobMemoryCost,
    WorkloadMemoryCost,
)
from nominal_refactor_advisor.heavy_run_zygote import Zygote


def test_workload_and_repo_memory_cost_decay_on_clean_runs(tmp_path: Path) -> None:
    repo_record = tmp_path / "repo_peak"
    wl_record = tmp_path / "wl_peak"
    repo_cost = HeavyJobMemoryCost(repo_record)
    wl_cost = WorkloadMemoryCost(wl_record, repo_cost)

    spike_kib = 4_200_000  # ~4.1 GiB cold-seed spike
    steady_kib = 360_000   # ~352 MiB steady-state warm run

    wl_cost.remember_peak(spike_kib)
    assert wl_cost.forecast_kib(100_000) == spike_kib
    assert repo_cost.forecast_kib(100_000) == spike_kib

    # First clean warm run halves the workload forecast toward steady_kib
    wl_cost.remember_peak(steady_kib)
    expected_wl_1 = (spike_kib + steady_kib) // 2
    expected_repo_1 = (spike_kib * 3 + steady_kib) // 4
    assert wl_cost.forecast_kib(100_000) == expected_wl_1
    assert repo_cost.forecast_kib(100_000) == expected_repo_1

    # Three more clean warm runs bring the workload forecast well under 1 GiB
    for _ in range(3):
        wl_cost.remember_peak(steady_kib)
    assert wl_cost.forecast_kib(100_000) < 900_000

    # A genuine higher clean peak still snaps upward immediately
    higher_kib = 1_500_000
    wl_cost.remember_peak(higher_kib)
    assert wl_cost.forecast_kib(100_000) == higher_kib


def test_reap_ignores_killed_and_nonzero_exit_peaks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo_cost = HeavyJobMemoryCost(tmp_path / "repo_peak")
    wl_cost = WorkloadMemoryCost(tmp_path / "wl_peak", repo_cost)
    wl_cost.remember_peak(360_000)

    class _FakeConn:
        def close(self) -> None:
            pass

    class _FakeReservations:
        def release(self, job_id: str, owner: object) -> None:
            pass

    def _run_reap(exit_status: int, *, record_peak: bool) -> None:
        running = SimpleNamespace(
            pid=99999,
            leases={},
            answers=_FakeConn(),
            peak_kib=4_300_000,
            owner=object(),
            job=SimpleNamespace(job_id="j1", memory_cost=wl_cost),
        )
        zygote = object.__new__(Zygote)
        zygote.admission = SimpleNamespace(running={99999: running})
        zygote.reservations = _FakeReservations()
        monkeypatch.setattr(
            os,
            "wait4",
            lambda pid, opts: (pid, exit_status, SimpleNamespace(ru_maxrss=4_300_000)),
        )
        zygote._reap(running, record_peak=record_peak)  # type: ignore[arg-type]

    # Killed/cancelled worker (`record_peak=False`) must not poison forecast
    _run_reap(0, record_peak=False)
    assert wl_cost.forecast_kib(100_000) == 360_000
    assert repo_cost.forecast_kib(100_000) == 360_000

    # Non-zero exit / SIGKILL status (`9` = killed by SIGKILL) must not poison forecast
    _run_reap(9, record_peak=True)
    assert wl_cost.forecast_kib(100_000) == 360_000
    assert repo_cost.forecast_kib(100_000) == 360_000

    # Clean exit (`0`) with `record_peak=True` updates normally
    _run_reap(0, record_peak=True)
    assert wl_cost.forecast_kib(100_000) == 4_300_000
