from __future__ import annotations

import gc
from pathlib import Path
from unittest import mock

from nominal_refactor_advisor import analysis
from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    _MidJobGcBudget,
    parse_python_module_roots,
)
from nominal_refactor_advisor.detectors._deferred_callback_key_collision import (
    ConstantKeyDeferredCallbackOverwriteDetector,
)


def test_mid_job_gc_budget_throttles_full_gc_until_rss_delta_or_force() -> None:
    floor = analysis._MID_JOB_GC_RSS_FLOOR_BYTES
    full_delta = analysis._MID_JOB_FULL_GC_RSS_DELTA_BYTES
    rss_values = iter([
        floor,                      # __init__
        floor + 10 * 1024 * 1024,   # +10 MiB -> gen-1 only
        floor + 20 * 1024 * 1024,   # +20 MiB -> gen-1 only
        floor + full_delta + 1024,  # >= full_delta -> full GC
        floor + 30 * 1024 * 1024,   # reset baseline after full GC
        floor + 35 * 1024 * 1024,   # +5 MiB -> gen-1 only
        floor + 25 * 1024 * 1024,   # force_full baseline
    ])
    gc_calls: list[tuple[int, ...]] = []
    trim_calls: list[bool] = []

    def _record_gc(*args: int) -> int:
        gc_calls.append(args)
        return 0

    def _record_trim() -> None:
        trim_calls.append(True)

    with (
        mock.patch.object(
            analysis,
            "_current_process_rss_bytes",
            side_effect=lambda: next(rss_values),
        ),
        mock.patch.object(gc, "collect", side_effect=_record_gc),
        mock.patch.object(
            analysis,
            "release_process_heap_pages",
            side_effect=_record_trim,
        ),
    ):
        budget = _MidJobGcBudget()
        budget.reclaim()
        budget.reclaim()
        assert gc_calls == [(1,), (1,)]

        budget.reclaim()
        assert gc_calls == [(1,), (1,), ()]

        budget.reclaim()
        assert gc_calls == [(1,), (1,), (), (1,)]

        budget.reclaim(force_full=True)
        assert gc_calls == [(1,), (1,), (), (1,), ()]
        assert len(trim_calls) == 5


def test_deferred_callback_detector_skips_ast_hydration_on_unrelated_modules(
    tmp_path: Path,
) -> None:
    unrelated = tmp_path / "unrelated.py"
    unrelated.write_text("def helper(x: int) -> int:\n    return x + 1\n", encoding="utf-8")
    modules = parse_python_module_roots((tmp_path,))
    mod = modules.modules[0]
    mod.release_transient_ast_caches()
    assert "module" not in mod.__dict__

    findings = ConstantKeyDeferredCallbackOverwriteDetector().detect(
        modules,
        DetectorConfig(),
    )
    assert findings == []
    assert "module" not in mod.__dict__
