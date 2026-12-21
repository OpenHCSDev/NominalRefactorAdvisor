"""Repeatable end-to-end wall-time & peak-RSS benchmark and regression guard.

Runs fresh-subprocess NRA commands in an isolated temporary git worktree so the
caller's checkout is never modified, records exact end-to-end wall time and
isolated child peak RSS (`ru_maxrss`), and optionally fails closed when a run
exceeds pinned baseline budgets (e.g. a silent +2.0s warm-diff regression).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter

_RSS_MARKER = "__NRA_BENCH_MAXRSS_RAW__="
_RSS_WRAPPER_CODE = (
    "import resource, subprocess, sys; "
    "rc = subprocess.call(sys.argv[1:]); "
    "rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss; "
    f"sys.stderr.write(f'\\n{_RSS_MARKER}{{rss}}\\n'); "
    "sys.exit(rc)"
)
_WARM_DIFF_SENTINEL = "\n# nra-warm-diff-benchmark-sentinel\n"
_REAL_EDIT_SNIPPET = "\n\ndef _nra_benchmark_real_edit(value: int) -> int:\n    return value + 1\n"
_SILENT_FALLBACK_SNIPPET = (
    "\n\ndef _nra_benchmark_silent_fallback() -> object:\n"
    "    try:\n"
    "        import json as _bench_json\n"
    "        return _bench_json\n"
    "    except Exception:\n"
    "        return None\n"
)


@dataclass(frozen=True)
class ScenarioBudget:
    """Upper bounds for one benchmark scenario."""

    max_wall_seconds: float
    max_peak_rss_mib: float


@dataclass(frozen=True)
class ScenarioMeasurement:
    """Fresh-subprocess wall-time and peak-RSS measurement for one scenario."""

    name: str
    command: str
    wall_seconds: float
    peak_rss_mib: float
    exit_code: int

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, object]) -> ScenarioMeasurement:
        return cls(
            name=str(payload["name"]),
            command=str(payload["command"]),
            wall_seconds=float(str(payload["wall_seconds"])),
            peak_rss_mib=float(str(payload["peak_rss_mib"])),
            exit_code=int(str(payload["exit_code"])),
        )


@dataclass(frozen=True)
class BudgetViolation:
    """One failed wall-time, peak-RSS, or exit-code check."""

    scenario: str
    metric: str
    measured: float
    limit: float

    @classmethod
    def from_json_dict(cls, payload: Mapping[str, object]) -> BudgetViolation:
        return cls(
            scenario=str(payload["scenario"]),
            metric=str(payload["metric"]),
            measured=float(str(payload["measured"])),
            limit=float(str(payload["limit"])),
        )


@dataclass(frozen=True)
class BenchmarkReport:
    """Complete benchmark run report with optional budget violations."""

    git_rev: str
    python_version: str
    passed: bool
    scenarios: tuple[ScenarioMeasurement, ...]
    violations: tuple[BudgetViolation, ...]

    @classmethod
    def build(
        cls,
        *,
        git_rev: str,
        python_version: str,
        scenarios: tuple[ScenarioMeasurement, ...],
        violations: tuple[BudgetViolation, ...],
    ) -> BenchmarkReport:
        passed = not violations and all(
            scenario.exit_code == 0 for scenario in scenarios
        )
        return cls(
            git_rev=git_rev,
            python_version=python_version,
            passed=passed,
            scenarios=scenarios,
            violations=violations,
        )

    @classmethod
    def load(cls, path: Path) -> BenchmarkReport:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            git_rev=str(raw["git_rev"]),
            python_version=str(raw["python_version"]),
            passed=bool(raw["passed"]),
            scenarios=tuple(
                ScenarioMeasurement.from_json_dict(entry)
                for entry in raw["scenarios"]
            ),
            violations=tuple(
                BudgetViolation.from_json_dict(entry)
                for entry in raw.get("violations", ())
            ),
        )

    def render_json(self) -> str:
        return json.dumps(asdict(self), indent=2)


@dataclass(frozen=True)
class BenchmarkRunOptions:
    """Parsed CLI options for a benchmark invocation."""

    repo_root: Path
    target_relpath: str
    selected_scenarios: tuple[str, ...]
    python_executable: Path
    baseline_paths: tuple[Path, ...]
    max_wall_regression_seconds: float
    max_rss_regression_mib: float
    output_paths: tuple[Path, ...]

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> BenchmarkRunOptions:
        selected = tuple(
            name.strip() for name in args.scenarios.split(",") if name.strip()
        )
        baseline_paths = (args.baseline,) if args.baseline else ()
        output_paths = tuple(
            path for path in (args.write_baseline, args.json_out) if path
        )
        return cls(
            repo_root=args.repo.resolve(),
            target_relpath=args.target,
            selected_scenarios=selected,
            python_executable=Path(os.path.abspath(args.python)),
            baseline_paths=baseline_paths,
            max_wall_regression_seconds=args.max_wall_regression_seconds,
            max_rss_regression_mib=args.max_rss_regression_mib,
            output_paths=output_paths,
        )

    def load_budgets(self) -> dict[str, ScenarioBudget]:
        budgets: dict[str, ScenarioBudget] = {}
        for baseline_path in self.baseline_paths:
            budgets.update(
                budgets_from_baseline(
                    baseline_path,
                    wall_regression_seconds=self.max_wall_regression_seconds,
                    rss_regression_mib=self.max_rss_regression_mib,
                )
            )
        return budgets


def _ru_maxrss_to_mib(raw_maxrss: int) -> float:
    divisor = float(1024 * 1024) if sys.platform == "darwin" else 1024.0
    return round(raw_maxrss / divisor, 2)


def _extract_peak_rss_mib(stderr_text: str) -> float:
    for line in reversed(stderr_text.splitlines()):
        if line.startswith(_RSS_MARKER):
            raw_value = int(line.removeprefix(_RSS_MARKER).strip())
            return _ru_maxrss_to_mib(raw_value)
    return 0.0


def measure_subprocess(
    name: str,
    command: tuple[str, ...],
    *,
    cwd: Path,
    env: Mapping[str, str],
    wrapper_python: Path,
) -> ScenarioMeasurement:
    """Run `command` inside an isolated wrapper subprocess and measure wall + peak RSS."""
    started = perf_counter()
    completed = subprocess.run(
        [str(wrapper_python), "-c", _RSS_WRAPPER_CODE, *command],
        cwd=str(cwd),
        env=dict(env),
        capture_output=True,
        text=True,
        check=False,
    )
    wall_seconds = round(perf_counter() - started, 3)
    peak_rss_mib = _extract_peak_rss_mib(completed.stderr)
    return ScenarioMeasurement(
        name=name,
        command=shlex.join(command),
        wall_seconds=wall_seconds,
        peak_rss_mib=peak_rss_mib,
        exit_code=completed.returncode,
    )


def evaluate_budgets(
    measurements: Sequence[ScenarioMeasurement],
    budgets: Mapping[str, ScenarioBudget],
) -> tuple[BudgetViolation, ...]:
    """Check each measured scenario against explicit wall-time and peak-RSS limits."""
    violations: list[BudgetViolation] = []
    for measurement in measurements:
        if measurement.exit_code != 0:
            violations.append(
                BudgetViolation(
                    scenario=measurement.name,
                    metric="exit_code",
                    measured=float(measurement.exit_code),
                    limit=0.0,
                )
            )
        budget = budgets.get(measurement.name)
        if budget is None:
            continue
        if measurement.wall_seconds > budget.max_wall_seconds:
            violations.append(
                BudgetViolation(
                    scenario=measurement.name,
                    metric="wall_seconds",
                    measured=measurement.wall_seconds,
                    limit=budget.max_wall_seconds,
                )
            )
        if measurement.peak_rss_mib > budget.max_peak_rss_mib:
            violations.append(
                BudgetViolation(
                    scenario=measurement.name,
                    metric="peak_rss_mib",
                    measured=measurement.peak_rss_mib,
                    limit=budget.max_peak_rss_mib,
                )
            )
    return tuple(violations)


def budgets_from_baseline(
    baseline_path: Path,
    *,
    wall_regression_seconds: float,
    rss_regression_mib: float,
) -> dict[str, ScenarioBudget]:
    """Build per-scenario budgets from a pinned baseline JSON report."""
    report = BenchmarkReport.load(baseline_path)
    return {
        measurement.name: ScenarioBudget(
            max_wall_seconds=round(
                measurement.wall_seconds + wall_regression_seconds, 3
            ),
            max_peak_rss_mib=round(
                measurement.peak_rss_mib + rss_regression_mib, 2
            ),
        )
        for measurement in report.scenarios
    }


def _git_head_rev(repo_root: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )
    return completed.stdout.strip() or "unknown"


def _bench_env(repo_root: Path, cache_root: Path) -> dict[str, str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root)
    env["XDG_CACHE_HOME"] = str(cache_root)
    env["NRA_DISABLE_HEAVY_RUN_DAEMON"] = "1"
    return env


def _create_temp_worktree(repo_root: Path, worktree_dir: Path) -> None:
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(worktree_dir), "HEAD"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )


def _remove_temp_worktree(repo_root: Path, worktree_dir: Path) -> None:
    subprocess.run(
        ["git", "worktree", "remove", "--force", str(worktree_dir)],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=False,
    )


def _run_warm_diff_scenario(
    scenario_name: str,
    edit_snippet: str,
    repo_root: Path,
    target_relpath: str,
    *,
    python_executable: Path,
    cache_root: Path,
) -> ScenarioMeasurement:
    """Measure warm-cache `--diff-base HEAD` on a deterministic 1-file edit."""
    with tempfile.TemporaryDirectory(prefix="nra-warm-diff-wt-") as tmp_dir:
        worktree_dir = Path(tmp_dir) / "wt"
        _create_temp_worktree(repo_root, worktree_dir)
        try:
            env = _bench_env(worktree_dir, cache_root)
            command = (
                str(python_executable),
                "-m",
                "nominal_refactor_advisor.cli",
                target_relpath,
                "--diff-base",
                "HEAD",
                "--allow-zero-compression",
                "--no-economics",
                "--parse-workers",
                "1",
                "--analysis-workers",
                "1",
            )
            subprocess.run(
                command,
                cwd=str(worktree_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            target_file = worktree_dir / target_relpath
            target_file.write_text(
                target_file.read_text(encoding="utf-8") + edit_snippet,
                encoding="utf-8",
            )
            return measure_subprocess(
                scenario_name,
                command,
                cwd=worktree_dir,
                env=env,
                wrapper_python=python_executable,
            )
        finally:
            _remove_temp_worktree(repo_root, worktree_dir)



def run_warm_diff_1file_scenario(
    repo_root: Path,
    target_relpath: str,
    *,
    python_executable: Path,
    cache_root: Path,
) -> ScenarioMeasurement:
    return _run_warm_diff_scenario(
        "warm_diff_1file",
        _WARM_DIFF_SENTINEL,
        repo_root,
        target_relpath,
        python_executable=python_executable,
        cache_root=cache_root,
    )


def run_warm_diff_1file_real_edit_scenario(
    repo_root: Path,
    target_relpath: str,
    *,
    python_executable: Path,
    cache_root: Path,
) -> ScenarioMeasurement:
    return _run_warm_diff_scenario(
        "warm_diff_1file_real_edit",
        _REAL_EDIT_SNIPPET,
        repo_root,
        target_relpath,
        python_executable=python_executable,
        cache_root=cache_root,
    )


def run_target_scoped_fix_scenario(
    repo_root: Path,
    target_relpath: str,
    *,
    python_executable: Path,
    cache_root: Path,
) -> ScenarioMeasurement:
    """Measure target-scoped `nra fix <file:line> --json` on a PER_MODULE finding."""
    with tempfile.TemporaryDirectory(prefix="nra-target-fix-wt-") as tmp_dir:
        worktree_dir = Path(tmp_dir) / "wt"
        _create_temp_worktree(repo_root, worktree_dir)
        try:
            env = _bench_env(worktree_dir, cache_root)
            target_file = worktree_dir / target_relpath
            original_text = target_file.read_text(encoding="utf-8")
            updated_text = original_text + _SILENT_FALLBACK_SNIPPET
            target_file.write_text(updated_text, encoding="utf-8")
            except_line = max(
                idx
                for idx, line in enumerate(updated_text.splitlines(), 1)
                if line.strip() == "except Exception:"
            )
            command = (
                str(python_executable),
                "-c",
                (
                    "import contextlib, io, json, sys; "
                    "from nominal_refactor_advisor.cli import run_fix_argv; "
                    "buf = io.StringIO(); "
                    "cm = contextlib.redirect_stdout(buf); "
                    "cm.__enter__(); "
                    "rc = run_fix_argv(tuple(sys.argv[1:])); "
                    "cm.__exit__(None, None, None); "
                    "payload = json.loads(buf.getvalue()); "
                    "assert 'synthesis_report' in payload; "
                    "sys.exit(0 if rc in (0, 1) else rc)"
                ),
                f"{target_relpath}:{except_line}",
                "--json",
            )
            subprocess.run(
                command,
                cwd=str(worktree_dir),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return measure_subprocess(
                "target_scoped_fix_hit",
                command,
                cwd=worktree_dir,
                env=env,
                wrapper_python=python_executable,
            )
        finally:
            _remove_temp_worktree(repo_root, worktree_dir)


ScenarioRunner = Callable[..., ScenarioMeasurement]
SCENARIO_RUNNERS: Mapping[str, ScenarioRunner] = {
    "warm_diff_1file": run_warm_diff_1file_scenario,
    "warm_diff_1file_real_edit": run_warm_diff_1file_real_edit_scenario,
    "target_scoped_fix_hit": run_target_scoped_fix_scenario,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run pinned end-to-end wall-time & peak-RSS benchmarks for NRA "
            "and optionally fail on regressions."
        )
    )
    parser.add_argument(
        "--repo",
        type=Path,
        default=Path("."),
        help="Git repository root to benchmark.",
    )
    parser.add_argument(
        "--target",
        default="nominal_refactor_advisor/finding_fix.py",
        help="Relative Python file path used for 1-file warm-diff and fix scenarios.",
    )
    parser.add_argument(
        "--scenarios",
        default="warm_diff_1file,warm_diff_1file_real_edit,target_scoped_fix_hit",
        help="Comma-separated scenarios to run: warm_diff_1file, target_scoped_fix_hit.",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python interpreter used to invoke nominal_refactor_advisor.cli.",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        default=None,
        help="Optional pinned baseline JSON file to check regressions against.",
    )
    parser.add_argument(
        "--max-wall-regression-seconds",
        type=float,
        default=2.0,
        help="Allowed wall-time regression above baseline before failing (default: 2.0s).",
    )
    parser.add_argument(
        "--max-rss-regression-mib",
        type=float,
        default=128.0,
        help="Allowed peak-RSS regression above baseline before failing (default: 128 MiB).",
    )
    parser.add_argument(
        "--write-baseline",
        type=Path,
        default=None,
        help="Optional output path to write the measured report as a pinned baseline JSON.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Optional output path to write the full JSON benchmark report.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    options = BenchmarkRunOptions.from_namespace(build_parser().parse_args(argv))
    measurements: list[ScenarioMeasurement] = []
    with tempfile.TemporaryDirectory(prefix="nra-bench-cache-") as cache_dir:
        cache_root = Path(cache_dir)
        for scenario_name in options.selected_scenarios:
            runner = SCENARIO_RUNNERS.get(scenario_name)
            if runner is None:
                raise SystemExit(f"Unknown benchmark scenario: {scenario_name}")
            measurements.append(
                runner(
                    options.repo_root,
                    options.target_relpath,
                    python_executable=options.python_executable,
                    cache_root=cache_root,
                )
            )

    violations = evaluate_budgets(measurements, options.load_budgets())
    report = BenchmarkReport.build(
        git_rev=_git_head_rev(options.repo_root),
        python_version=platform.python_version(),
        scenarios=tuple(measurements),
        violations=violations,
    )
    rendered = report.render_json()
    print(rendered)
    for out_path in options.output_paths:
        out_path.write_text(rendered + "\n", encoding="utf-8")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
