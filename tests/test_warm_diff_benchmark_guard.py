"""Regression tests for the pinned warm-diff wall-time & peak-RSS benchmark guard."""

from __future__ import annotations

import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from tools.measurements.warm_diff_benchmark import (
    BenchmarkReport,
    ScenarioBudget,
    ScenarioMeasurement,
    budgets_from_baseline,
    evaluate_budgets,
    measure_subprocess,
    run_warm_diff_1file_scenario,
)


def _init_temp_git_repo(repo_dir: Path) -> Path:
    repo_dir.mkdir(parents=True, exist_ok=True)
    target = repo_dir / "sample_mod.py"
    target.write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
    )
    subprocess.run(["git", "init", "-q"], cwd=str(repo_dir), check=True)
    subprocess.run(
        ["git", "config", "user.email", "bench@example.com"],
        cwd=str(repo_dir),
        check=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Bench"],
        cwd=str(repo_dir),
        check=True,
    )
    subprocess.run(["git", "add", "sample_mod.py"], cwd=str(repo_dir), check=True)
    subprocess.run(
        ["git", "commit", "-q", "-m", "init"],
        cwd=str(repo_dir),
        check=True,
    )
    return target


def test_evaluate_budgets_passes_within_limits_and_fails_closed_on_regression() -> None:
    base = ScenarioMeasurement(
        name="warm_diff_1file",
        command="python -m nominal_refactor_advisor.cli",
        wall_seconds=10.5,
        peak_rss_mib=420.0,
        exit_code=0,
    )
    budgets = {
        "warm_diff_1file": ScenarioBudget(max_wall_seconds=12.0, max_peak_rss_mib=500.0)
    }
    assert evaluate_budgets((base,), budgets) == ()

    wall_violations = evaluate_budgets((replace(base, wall_seconds=14.1),), budgets)
    assert len(wall_violations) == 1
    assert wall_violations[0].metric == "wall_seconds"

    rss_violations = evaluate_budgets((replace(base, peak_rss_mib=610.0),), budgets)
    assert len(rss_violations) == 1
    assert rss_violations[0].metric == "peak_rss_mib"

    exit_violations = evaluate_budgets((replace(base, exit_code=2),), {})
    assert len(exit_violations) == 1
    assert exit_violations[0].metric == "exit_code"


def test_budgets_from_baseline_adds_tolerances(tmp_path: Path) -> None:
    baseline_file = tmp_path / "baseline.json"
    baseline_report = BenchmarkReport.build(
        git_rev="abc1234",
        python_version="3.12.0",
        scenarios=(
            ScenarioMeasurement(
                name="warm_diff_1file",
                command="python",
                wall_seconds=8.25,
                peak_rss_mib=300.0,
                exit_code=0,
            ),
        ),
        violations=(),
    )
    baseline_file.write_text(baseline_report.render_json() + "\n", encoding="utf-8")
    budgets = budgets_from_baseline(
        baseline_file,
        wall_regression_seconds=2.0,
        rss_regression_mib=128.0,
    )
    assert budgets["warm_diff_1file"] == ScenarioBudget(
        max_wall_seconds=10.25,
        max_peak_rss_mib=428.0,
    )


def test_measure_subprocess_captures_wall_and_positive_peak_rss(tmp_path: Path) -> None:
    result = measure_subprocess(
        "python_noop",
        (sys.executable, "-c", "x = [0] * 10000; print(len(x))"),
        cwd=tmp_path,
        env={"PATH": ""},
        wrapper_python=Path(sys.executable),
    )
    assert result.exit_code == 0
    assert result.wall_seconds >= 0.0
    assert result.peak_rss_mib > 0.0


def test_warm_diff_1file_scenario_runs_in_isolated_worktree(tmp_path: Path) -> None:
    repo_dir = tmp_path / "repo"
    target = _init_temp_git_repo(repo_dir)
    original_content = target.read_text(encoding="utf-8")
    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    measurement = run_warm_diff_1file_scenario(
        repo_dir,
        "sample_mod.py",
        python_executable=Path(sys.executable),
        cache_root=cache_root,
    )
    assert target.read_text(encoding="utf-8") == original_content
    assert measurement.wall_seconds >= 0.0
    assert measurement.peak_rss_mib > 0.0


def test_pinned_baseline_json_schema_is_valid() -> None:
    baseline_path = (
        Path(__file__).resolve().parents[1]
        / "tools"
        / "measurements"
        / "warm_diff_baseline.json"
    )
    report = BenchmarkReport.load(baseline_path)
    assert report.passed is True
    names = {scenario.name for scenario in report.scenarios}
    assert "warm_diff_1file" in names
    assert "warm_diff_1file_real_edit" in names
    assert "target_scoped_fix_hit" in names
    for scenario in report.scenarios:
        assert scenario.exit_code == 0
        assert scenario.wall_seconds > 0.0
        assert scenario.peak_rss_mib >= 50.0
