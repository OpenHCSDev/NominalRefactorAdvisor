from __future__ import annotations

import fcntl
from pathlib import Path

import pytest

from nominal_refactor_advisor.heavy_run_client import HeavyRun
from nominal_refactor_advisor.heavy_run_reservations import (
    CodemodFastLane,
    HeavyAuditLane,
)


def test_codemod_fast_lane_local_lock_does_not_block_on_heavy_audit_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CodemodFastLane RunsHere fallback uses its own lock file so previews never sit behind full scans (88267)."""
    monkeypatch.setenv("NRA_CACHE_HOME", str(tmp_path))
    audit_lock_path = HeavyRun.lock_path(HeavyAuditLane.local_lock_name)
    codemod_lock_path = HeavyRun.lock_path(CodemodFastLane.local_lock_name)
    assert audit_lock_path != codemod_lock_path

    with audit_lock_path.open("a+", encoding="utf-8") as audit_lock:
        fcntl.flock(audit_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        entered = False
        with HeavyRun.held(CodemodFastLane.local_lock_name):
            entered = True
        assert entered is True


def test_codemod_fast_lane_keeps_large_repo_cold_forecast_and_demotes_oversized() -> None:
    """Large-repo (~1,077 modules) cold codemods stay on CodemodFastLane; oversized forecasts still demote."""
    lane = CodemodFastLane()
    pm_cold_forecast = lane.cold_forecast_kib(1077)
    assert lane.effective_for(pm_cold_forecast) == lane
    assert lane.effective_for(lane.max_forecast_kib + 1) == HeavyAuditLane()
