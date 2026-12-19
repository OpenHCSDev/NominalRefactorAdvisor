from __future__ import annotations

from nominal_refactor_advisor.heavy_run_reservations import (
    CodemodFastLane,
    HeavyAuditLane,
)


def test_codemod_fast_lane_keeps_large_repo_cold_forecast_and_demotes_oversized() -> None:
    """Large-repo (~1,077 modules) cold codemods stay on CodemodFastLane; oversized forecasts still demote."""
    lane = CodemodFastLane()
    pm_cold_forecast = lane.cold_forecast_kib(1077)
    assert lane.effective_for(pm_cold_forecast) == lane
    assert lane.effective_for(lane.max_forecast_kib + 1) == HeavyAuditLane()
