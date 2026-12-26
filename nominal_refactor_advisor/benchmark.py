from __future__ import annotations
from dataclasses import asdict
import argparse
import os
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from time import monotonic, sleep
from typing import Any
from nominal_refactor_advisor.child_search_path import ChildSearchPath

@dataclass(frozen=True)
class FocusedScanBenchmarkRun:
    label: str
    wall_seconds: float
    peak_rss_mb: float | None
    return_code: int
    timed_out: bool
    finding_count: int | None
    scan_mode: str | None
    scan_complete: bool | None
    parse_seconds: float | None
    analysis_seconds: float | None
    analysis_cache_status: str | None
    payload_error: str | None = None

@dataclass(frozen=True)
class FocusedScanBenchmarkReport:
    targets: tuple[str, ...]
    cache_root: str
    cold: FocusedScanBenchmarkRun
    warm: FocusedScanBenchmarkRun

def rss_bytes(root_pid: int) -> int | None:
    if not Path('/proc').is_dir():
        return None
    pending = [root_pid]
    seen: set[int] = set()
    total_bytes = 0
    sampled = False
    while pending:
        if (pid := pending.pop()) in seen:
            continue
        seen.add(pid)
        status_path = Path(f'/proc/{pid}/status')
        try:
            status_text = status_path.read_text(encoding='utf-8')
        except OSError:
            continue
        for line in status_text.splitlines():
            if line.startswith('VmRSS:'):
                total_bytes += int(line.split()[1]) * 1024
                sampled = True
                break
        children_path = Path(f'/proc/{pid}/task/{pid}/children')
        try:
            pending.extend((int(child_pid) for child_pid in children_path.read_text().split()))
        except OSError:
            continue
    return total_bytes if sampled else None

def _focused_scan_benchmark_run(*, _f_python_executable: Path, _f_advisor_root: Path, _f_targets: tuple[Path, ...], _f_cache_root: Path, _f_timeout_seconds: float, _f_scan_budget_seconds: float, _f_sample_interval_seconds: float) -> FocusedScanBenchmarkReport:
    return FocusedScanBenchmarkReport(targets=tuple((path.as_posix() for path in _f_targets)), cache_root=_f_cache_root.as_posix(), cold=_focused_scan_benchmark_run_once('cold', _f_python_executable=_f_python_executable, _f_advisor_root=_f_advisor_root, _f_targets=_f_targets, _f_cache_root=_f_cache_root, _f_timeout_seconds=_f_timeout_seconds, _f_scan_budget_seconds=_f_scan_budget_seconds, _f_sample_interval_seconds=_f_sample_interval_seconds), warm=_focused_scan_benchmark_run_once('warm', _f_python_executable=_f_python_executable, _f_advisor_root=_f_advisor_root, _f_targets=_f_targets, _f_cache_root=_f_cache_root, _f_timeout_seconds=_f_timeout_seconds, _f_scan_budget_seconds=_f_scan_budget_seconds, _f_sample_interval_seconds=_f_sample_interval_seconds))

def _focused_scan_benchmark_run_once(label: str, *, _f_python_executable: Path, _f_advisor_root: Path, _f_targets: tuple[Path, ...], _f_cache_root: Path, _f_timeout_seconds: float, _f_scan_budget_seconds: float, _f_sample_interval_seconds: float) -> FocusedScanBenchmarkRun:
    _f_cache_root.mkdir(parents=True, exist_ok=True)
    command = [_f_python_executable.as_posix(), '-m', __package__, '--cache-dir', (_f_cache_root / 'ast').as_posix(), '--scan-budget-seconds', str(_f_scan_budget_seconds), '--parse-workers', '1', '--analysis-workers', '1', *(path.as_posix() for path in _f_targets)]
    environment = ChildSearchPath((_f_advisor_root,)).environment()
    with tempfile.TemporaryFile(mode='w+t', encoding='utf-8') as stdout_file, tempfile.TemporaryFile(mode='w+t', encoding='utf-8') as stderr_file:
        started = monotonic()
        process = subprocess.Popen(command, cwd=_f_advisor_root, env=environment, stdout=stdout_file, stderr=stderr_file, text=True, start_new_session=True)
        peak_rss_bytes: int | None = None
        timed_out = False
        while process.poll() is None:
            if (sampled_rss := rss_bytes(process.pid)) is not None:
                peak_rss_bytes = max(peak_rss_bytes or 0, sampled_rss)
            if monotonic() - started >= _f_timeout_seconds:
                timed_out = True
                _focused_scan_benchmark_terminate_process_group(process)
                break
            sleep(_f_sample_interval_seconds)
        return_code = process.wait()
        wall_seconds = round(monotonic() - started, 3)
        stdout_file.seek(0)
        stdout_text = stdout_file.read()
        stderr_file.seek(0)
        stderr_text = stderr_file.read()
    payload, payload_error = _focused_scan_benchmark_payload(stdout_text, stderr_text)
    timing = payload.get('timing') if isinstance(payload, dict) else None
    scan_status = payload.get('scan_status') if isinstance(payload, dict) else None
    return FocusedScanBenchmarkRun(label=label, wall_seconds=wall_seconds, peak_rss_mb=None if peak_rss_bytes is None else round(peak_rss_bytes / 1024 ** 2, 1), return_code=return_code, timed_out=timed_out, finding_count=_focused_scan_benchmark_optional_int(payload, 'finding_count'), scan_mode=_focused_scan_benchmark_optional_str(scan_status, 'mode'), scan_complete=_focused_scan_benchmark_optional_bool(scan_status, 'complete'), parse_seconds=_focused_scan_benchmark_optional_float(timing, 'parse_seconds'), analysis_seconds=_focused_scan_benchmark_optional_float(timing, 'analysis_seconds'), analysis_cache_status=_focused_scan_benchmark_optional_str(timing, 'analysis_cache_status'), payload_error=payload_error)

def _focused_scan_benchmark_terminate_process_group(process: subprocess.Popen[str]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=2.0)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass

def _focused_scan_benchmark_payload(stdout_text: str, stderr_text: str) -> tuple[dict[str, Any], str | None]:
    import ast as _ast
    try:
        payload = _ast.literal_eval(stdout_text.strip())
    except (ValueError, SyntaxError) as error:
        return ({}, (stderr_text.strip() or stdout_text.strip() or str(error))[-2000:])
    return ({}, 'benchmark subprocess emitted a non-dict payload') if not isinstance(payload, dict) else (payload, None)

def _focused_scan_benchmark_optional_int(payload: object, key: str) -> int | None:
    return None if not isinstance(payload, dict) else value if isinstance((value := payload.get(key)), int) and (not isinstance(value, bool)) else None

def _focused_scan_benchmark_optional_str(payload: object, key: str) -> str | None:
    return None if not isinstance(payload, dict) else value if isinstance((value := payload.get(key)), str) else None

def _focused_scan_benchmark_optional_bool(payload: object, key: str) -> bool | None:
    return None if not isinstance(payload, dict) else value if isinstance((value := payload.get(key)), bool) else None

def _focused_scan_benchmark_optional_float(payload: object, key: str) -> float | None:
    return None if not isinstance(payload, dict) else float(value) if isinstance((value := payload.get(key)), (int, float)) else None

def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description='Measure cold and warm focused NRA loop scans.')
    parser.add_argument('targets', nargs='+', type=Path)
    parser.add_argument('--python', type=Path, default=Path(sys.executable))
    parser.add_argument('--advisor-root', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--work-dir', type=Path, default=Path('build/benchmarks'))
    parser.add_argument('--timeout-seconds', type=float, default=60.0)
    parser.add_argument('--scan-budget-seconds', type=float, default=45.0)
    parser.add_argument('--max-cold-seconds', type=float)
    parser.add_argument('--max-cold-rss-mb', type=float)
    parser.add_argument('--max-warm-seconds', type=float)
    parser.add_argument('--max-warm-rss-mb', type=float)
    return parser

def _exceeds(value: float | None, maximum: float | None) -> bool:
    return False if maximum is None else value is None or value > maximum

def _report_failed(report: FocusedScanBenchmarkReport, args: argparse.Namespace) -> bool:
    runs = (report.cold, report.warm)
    return True if any((run.return_code != 0 or run.timed_out or run.payload_error is not None or (run.scan_mode != 'focused_local_partial') or (run.scan_complete is not False) or (run.finding_count is None) for run in runs)) or report.cold.finding_count != report.warm.finding_count else any((_exceeds(report.cold.wall_seconds, args.max_cold_seconds), _exceeds(report.cold.peak_rss_mb, args.max_cold_rss_mb), _exceeds(report.warm.wall_seconds, args.max_warm_seconds), _exceeds(report.warm.peak_rss_mb, args.max_warm_rss_mb)))

def main(argv: list[str] | None=None) -> int:
    args = _argument_parser().parse_args(argv)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='focused-scan-', dir=args.work_dir) as cache_root_text:
        report = _focused_scan_benchmark_run(_f_python_executable=args.python, _f_advisor_root=args.advisor_root, _f_targets=tuple(args.targets), _f_cache_root=Path(cache_root_text), _f_timeout_seconds=args.timeout_seconds, _f_scan_budget_seconds=args.scan_budget_seconds, _f_sample_interval_seconds=0.01)
        print(repr(asdict(report)))
        return 1 if _report_failed(report, args) else 0

def process_main() -> None:
    raise SystemExit(main())
if __name__ == '__main__':
    process_main()
