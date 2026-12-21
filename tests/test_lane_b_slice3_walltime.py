from __future__ import annotations

import gc
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from nominal_refactor_advisor import analysis as analysis_mod
from nominal_refactor_advisor import analysis_cache
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._carrier_collapse import (
    ClosedParameterConveyorDetector,
    DeclaredCarrierExpansionDetector,
)
from nominal_refactor_advisor.detectors._non_exception_except_handler import (
    NonExceptionExceptHandlerDetector,
)
from nominal_refactor_advisor.implementation_identity import ImplementationSource
from nominal_refactor_advisor.scan_cache import ScanCache


def test_detector_implementation_hash_uses_stat_verified_process_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = (
        NonExceptionExceptHandlerDetector.__module__,
        NonExceptionExceptHandlerDetector.__qualname__,
    )
    analysis_cache._PROCESS_DETECTOR_HASH_CACHE.pop(key, None)

    orig_names = analysis_cache.detector_implementation_module_names
    calls = 0

    def counting_names(detector_type: Any) -> tuple[str, ...]:
        nonlocal calls
        calls += 1
        return orig_names(detector_type)

    monkeypatch.setattr(
        analysis_cache,
        "detector_implementation_module_names",
        counting_names,
    )

    with ScanCache.scope():
        first = analysis_cache.detector_implementation_hash(
            NonExceptionExceptHandlerDetector
        )
    assert calls == 1

    # Fresh ScanCache scope should hit the stat-verified process cache without recomputing.
    with ScanCache.scope():
        second = analysis_cache.detector_implementation_hash(
            NonExceptionExceptHandlerDetector
        )
    assert second == first
    assert calls == 1

    # Simulated stat change must invalidate the process cache and recompute.
    digest, reached, tracked = analysis_cache._PROCESS_DETECTOR_HASH_CACHE[key]
    tampered = ((tracked[0][0], tracked[0][1] + 1, tracked[0][2]), *tracked[1:])
    analysis_cache._PROCESS_DETECTOR_HASH_CACHE[key] = (digest, reached, tampered)
    with ScanCache.scope():
        third = analysis_cache.detector_implementation_hash(
            NonExceptionExceptHandlerDetector
        )
    assert third == first
    assert calls == 2


def test_carrier_collapse_detectors_share_focused_product_flow_scope() -> None:
    assert ClosedParameterConveyorDetector.include_return_factories is True
    assert DeclaredCarrierExpansionDetector.include_return_factories is True


def test_mid_job_gc_budget_skips_gen1_when_full_gc_is_due(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rss_value = [analysis_mod._MID_JOB_GC_RSS_FLOOR_BYTES]
    gc_calls: list[tuple[Any, ...]] = []
    trim_calls: list[int] = []

    monkeypatch.setattr(
        analysis_mod, "_current_process_rss_bytes", lambda: rss_value[0]
    )

    def _record_gc(*args: Any) -> int:
        gc_calls.append(args)
        return 0

    monkeypatch.setattr(gc, "collect", _record_gc)
    monkeypatch.setattr(
        analysis_mod,
        "release_process_heap_pages",
        lambda: trim_calls.append(1),
    )

    budget = analysis_mod._MidJobGcBudget()

    # Small RSS delta: gen-1 only.
    rss_value[0] += 8 * 1024 * 1024
    budget.reclaim()
    assert gc_calls == [(1,)]

    # Large RSS delta: go straight to full gc.collect() without a redundant gen-1 sweep.
    rss_value[0] += analysis_mod._MID_JOB_FULL_GC_RSS_DELTA_BYTES
    budget.reclaim()
    assert gc_calls == [(1,), ()]
    assert len(trim_calls) == 2


def test_non_exception_except_handler_prefilter_avoids_parsing_mention_only_modules(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "demo_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    target_path = pkg / "handler.py"
    target_path.write_text(
        "from demo_pkg.model import BadRecord\n"
        "def run() -> None:\n"
        "    try:\n"
        "        pass\n"
        "    except BadRecord:\n"
        "        pass\n"
    )
    model_path = pkg / "model.py"
    model_path.write_text(
        "class BadRecord:\n"
        "    pass\n"
    )
    mention_path = pkg / "mention_only.py"
    mention_path.write_text(
        "from demo_pkg.model import BadRecord\n"
        "class Unrelated:\n"
        "    note = 'BadRecord'\n"
    )

    modules = analysis_mod.parse_python_module_roots((pkg,), use_parse_cache=False)
    for mod in modules:
        if mod.module_name.endswith("mention_only"):
            mod.release_transient_ast_caches()
    parsed_names: list[str] = []
    orig_class_bases = (
        __import__(
            "nominal_refactor_advisor.detectors._non_exception_except_handler",
            fromlist=["_class_bases_in_module"],
        )._class_bases_in_module
    )

    def tracking_class_bases(mod: ParsedModule, names: frozenset[str] | None = None) -> Any:
        parsed_names.append(mod.module_name)
        return orig_class_bases(mod, names)

    with mock.patch(
        "nominal_refactor_advisor.detectors._non_exception_except_handler._class_bases_in_module",
        side_effect=tracking_class_bases,
    ):
        findings = NonExceptionExceptHandlerDetector().detect_focused_report_scope(
            modules,
            DetectorConfig(),
            lambda p: p.resolve() == target_path.resolve(),
        )

    assert len(findings) == 1
    assert len(parsed_names) == 1 and parsed_names[0].endswith("model")


def test_analysis_cache_signatures_are_checkout_root_agnostic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = (
        NonExceptionExceptHandlerDetector.__module__,
        NonExceptionExceptHandlerDetector.__qualname__,
    )

    def _run_with_prefix(prefix: str) -> tuple[str, object]:
        analysis_cache._PROCESS_DETECTOR_HASH_CACHE.pop(key, None)

        def fake_from_module_name(
            cls: type[ImplementationSource], module_name: str
        ) -> ImplementationSource:
            return cls(
                module_name,
                f"sig:{module_name}",
                f"{prefix}/{module_name.replace('.', '/')}.py",
            )

        monkeypatch.setattr(
            ImplementationSource,
            "from_module_name",
            classmethod(fake_from_module_name),
        )
        with ScanCache.scope():
            det_hash = analysis_cache.detector_implementation_hash(
                NonExceptionExceptHandlerDetector
            )
            mod_sig = analysis_cache._module_source_signature(
                NonExceptionExceptHandlerDetector.__module__
            )
            return det_hash, mod_sig

    hash_wt1, sig_wt1 = _run_with_prefix("/tmp/worktree-a")
    hash_wt2, sig_wt2 = _run_with_prefix("/tmp/worktree-b")
    assert hash_wt1 == hash_wt2
    assert sig_wt1 == sig_wt2
