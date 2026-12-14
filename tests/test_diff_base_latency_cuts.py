from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.ast_tools import (
    ParsedModuleSet,
    PythonSourcePathPolicy,
    parse_python_module_roots,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.analysis import (
    AnalysisPathScope,
    _prewarm_compact_families,
    analyze_modules_with_cache,
)
from nominal_refactor_advisor.class_index import (
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.worker_plan import _fork_map_batches
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._carrier_collapse import (
    ClosedParameterConveyorDetector,
    CompactProductFlowRepository,
)
from nominal_refactor_advisor.detectors._restated_facts import (
    ForeignAbsenceProbeDetector,
)
from nominal_refactor_advisor.type_checker_session import TypeCheckerSession


def _parse_tmp_pkg(tmp_path: Path, files: dict[str, str]) -> ParsedModuleSet:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        target = pkg / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    parsed = parse_python_module_roots((pkg,), source_policy=PythonSourcePathPolicy())
    return ParsedModuleSet.of(tuple(parsed))


def test_foreign_absence_probe_focused_report_scope_parity_and_short_circuit(
    tmp_path: Path,
) -> None:
    modules = _parse_tmp_pkg(
        tmp_path,
        {
            "owner.py": (
                "from dataclasses import dataclass\n"
                "@dataclass\n"
                "class Job:\n"
                "    result: str | None\n"
            ),
            "prober.py": (
                "from demo_pkg.owner import Job\n"
                "def render(job: Job) -> str:\n"
                "    if job.result is None:\n"
                "        return 'pending'\n"
                "    return job.result\n"
            ),
            "clean.py": (
                "def add(a: int, b: int) -> int:\n"
                "    return a + b\n"
            ),
        },
    )
    cfg = DetectorConfig()
    detector = ForeignAbsenceProbeDetector()
    full_findings = detector.detect(modules, cfg)

    prober_path = (tmp_path / "demo_pkg" / "prober.py").resolve()
    clean_path = (tmp_path / "demo_pkg" / "clean.py").resolve()

    focused_prober = detector.detect_focused_report_scope(
        modules, cfg, lambda p: p.resolve() == prober_path
    )
    expected_prober = [
        f
        for f in full_findings
        if any(Path(e.file_path).resolve() == prober_path for e in f.evidence)
    ]
    assert len(focused_prober) == len(expected_prober) >= 1
    assert [
        (f.pattern_id, tuple((e.file_path, e.line) for e in f.evidence))
        for f in focused_prober
    ] == [
        (f.pattern_id, tuple((e.file_path, e.line) for e in f.evidence))
        for f in expected_prober
    ]

    with patch.object(
        TypeCheckerSession,
        "answers",
        side_effect=AssertionError("clean module should not invoke type checker"),
    ):
        focused_clean = detector.detect_focused_report_scope(
            modules, cfg, lambda p: p.resolve() == clean_path
        )
    assert focused_clean == []


def test_carrier_collapse_focused_modules_cached_in_scan_cache(
    tmp_path: Path,
) -> None:
    modules = _parse_tmp_pkg(
        tmp_path,
        {
            "carrier.py": (
                "from dataclasses import dataclass\n"
                "@dataclass(frozen=True)\n"
                "class Payload:\n"
                "    alpha: int\n"
                "    beta: str\n"
            ),
            "flow.py": (
                "from demo_pkg.carrier import Payload\n"
                "def step_one(p: Payload) -> str:\n"
                "    return f'{p.alpha}:{p.beta}'\n"
            ),
        },
    )
    flow_path = (tmp_path / "demo_pkg" / "flow.py").resolve()
    includes_flow = lambda p: p.resolve() == flow_path

    orig = CompactProductFlowRepository.focused_module_names
    calls = 0

    def counting_focused_module_names(*args: object, **kwargs: object) -> frozenset[str]:
        nonlocal calls
        calls += 1
        return orig(*args, **kwargs)  # type: ignore[arg-type]

    with ScanCache.scope():
        with patch.object(
            CompactProductFlowRepository,
            "focused_module_names",
            side_effect=counting_focused_module_names,
        ):
            plan = ClosedParameterConveyorDetector.focused_prewarm_plan(
                modules, includes_flow
            )
            focused = ClosedParameterConveyorDetector._focused_product_flow_modules(
                modules, includes_flow
            )
    assert plan is not None
    assert len(focused) >= 1
    assert calls == 1


def test_prewarm_compact_families_preloads_disk_cache_without_forking(
    tmp_path: Path,
) -> None:
    modules = _parse_tmp_pkg(
        tmp_path,
        {
            f"mod_{idx}.py": (
                f"class Sample{idx}:\n"
                f"    def value(self) -> int:\n"
                f"        return {idx}\n"
            )
            for idx in range(8)
        },
    )
    cache_dir = tmp_path / "family_cache"
    cache_dir.mkdir()
    pkg = tmp_path / "demo_pkg"
    warmed = parse_python_module_roots((pkg,), cache_dir=cache_dir)
    for mod in warmed:
        mod.family_batch(CompactModuleClassProjectionFamily)

    fresh = parse_python_module_roots((pkg,), cache_dir=cache_dir)
    assert all(
        not mod.has_family_batch(CompactModuleClassProjectionFamily) for mod in fresh
    )
    with patch(
        "nominal_refactor_advisor.analysis._fork_map_batches",
        side_effect=AssertionError("should not fork when disk cache satisfies all modules"),
    ):
        _prewarm_compact_families(
            fresh,
            (CompactModuleClassProjectionFamily,),
            analysis_workers=4,
        )
    assert all(
        mod.has_family_batch(CompactModuleClassProjectionFamily) for mod in fresh
    )


def test_fork_map_batches_runs_parent_task_and_preserves_order() -> None:
    parent_ran: list[str] = []

    def _run_parent() -> None:
        parent_ran.append("done")

    results = _fork_map_batches(
        [10, 20, 30, 40],
        2,
        lambda batch: [item * 3 for item in batch],
        parent_task=_run_parent,
    )
    assert results == [30, 60, 90, 120]
    assert parent_ran == ["done"]


def test_fork_map_batches_runs_parent_task_on_single_item() -> None:
    parent_ran: list[str] = []

    results = _fork_map_batches(
        [7],
        1,
        lambda batch: [item + 1 for item in batch],
        parent_task=lambda: parent_ran.append("single"),
    )
    assert results == [8]
    assert parent_ran == ["single"]


def test_focused_analysis_parallel_overlapped_matches_serial_parity(
    tmp_path: Path,
) -> None:
    modules = _parse_tmp_pkg(
        tmp_path,
        {
            "owner.py": (
                "class Owner:\n"
                "    def __init__(self, label: str | None) -> None:\n"
                "        self.label = label\n"
                "    def format(self) -> str:\n"
                "        return self.label or ''\n"
            ),
            "caller.py": (
                "from demo_pkg.owner import Owner\n"
                "def read_label(o: Owner) -> str:\n"
                "    if o.label is None:\n"
                "        return 'missing'\n"
                "    return o.label\n"
            ),
        },
    )
    caller_path = (tmp_path / "demo_pkg" / "caller.py").resolve()
    config = DetectorConfig()
    report_scope = AnalysisPathScope(
        analysis_roots=(tmp_path / "demo_pkg",),
        report_roots=(caller_path,),
    )
    serial_res = analyze_modules_with_cache(
        (tmp_path / "demo_pkg",),
        modules,
        config,
        analysis_cache_dir=tmp_path / "cache_serial",
        analysis_workers=1,
        report_scope=report_scope,
    )
    parallel_res = analyze_modules_with_cache(
        (tmp_path / "demo_pkg",),
        modules,
        config,
        analysis_cache_dir=tmp_path / "cache_parallel",
        analysis_workers=4,
        report_scope=report_scope,
    )
    serial_keys = sorted(
        (f.detector_id or '', f.title, f.summary) for f in serial_res.findings
    )
    parallel_keys = sorted(
        (f.detector_id or '', f.title, f.summary) for f in parallel_res.findings
    )
    assert parallel_keys == serial_keys
