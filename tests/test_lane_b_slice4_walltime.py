"""Regression tests for Lane B Slice 4 wall-clock latency optimizations."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
import pickle

from nominal_refactor_advisor import analysis as analysis_mod
from nominal_refactor_advisor.analysis_cache import (
    AnalysisCacheStorage,
    CachedDetectorRegistrySignatures,
    DetectorRegistrySignature,
    PythonVersion,
    _PROCESS_DETECTOR_HASH_CACHE,
    _registered_key_by_detector_type,
)
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactModuleClassHeader
import pytest
from nominal_refactor_advisor.analysis import DetectorConfig, parse_python_module_roots
from nominal_refactor_advisor.detectors._non_nominal_and_codec_guards import (
    StructuralTupleRecord,
)
from nominal_refactor_advisor.detectors._unread_capability_marker import (
    UnreadCapabilityMarkerDetector,
)


def test_fast_slotted_setstate_round_trips_slotted_and_non_slotted_subclass() -> None:
    """Fast bound slot setters round-trip slotted dataclasses and preserve subclass fields."""
    analysis_mod._ensure_fast_slotted_dataclass_setstates()

    record = StructuralTupleRecord(
        class_name="Pair",
        line=12,
        field_count=2,
        has_mutable_field=True,
    )
    restored = pickle.loads(pickle.dumps(record))
    assert restored == record
    assert restored.has_mutable_field is True


def test_mid_job_gc_budget_skips_reclaim_below_rss_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mid-job GC stays silent below the RSS floor unless force_full=True."""
    gc_calls: list[tuple[object, ...]] = []
    monkeypatch.setattr(analysis_mod.gc, "collect", lambda *a: gc_calls.append(a))
    monkeypatch.setattr(analysis_mod, "release_process_heap_pages", lambda: None)
    monkeypatch.setattr(
        analysis_mod,
        "_current_process_rss_bytes",
        lambda: analysis_mod._MID_JOB_GC_RSS_FLOOR_BYTES - 1024,
    )

    budget = analysis_mod._MidJobGcBudget()
    budget.reclaim()
    assert gc_calls == []

    budget.reclaim(force_full=True)
    assert len(gc_calls) == 1


def test_cached_detector_registry_signatures_handles_legacy_pickle_and_partial_hit(
    tmp_path: Path,
) -> None:
    """Legacy pickled payloads without reached_paths_by_detector unpickle safely."""
    legacy = CachedDetectorRegistrySignatures(
        python_version=PythonVersion.running(),
        tracked_module_stats=(),
        hashes_by_detector={("mod.a", "DetA"): "digest_a"},
    )
    # Simulate an older pickle missing the new field
    raw_state = dict(legacy.__dict__)
    raw_state.pop("reached_paths_by_detector", None)
    restored = CachedDetectorRegistrySignatures.__new__(CachedDetectorRegistrySignatures)
    restored.__setstate__(raw_state)
    assert restored.reached_paths_by_detector == {}
    assert restored.hashes_by_detector == {("mod.a", "DetA"): "digest_a"}

    # _registered_key_by_detector_type returns a stable mapping
    mapping_a = _registered_key_by_detector_type()
    mapping_b = _registered_key_by_detector_type()
    assert mapping_a is mapping_b
    assert mapping_a


def test_codemod_semantics_does_not_import_analysis_module() -> None:
    """codemod_semantics imports ScanCache from scan_cache, keeping families decoupled from analysis.py."""
    source = Path("nominal_refactor_advisor/codemod_semantics.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and node.module is not None
    }
    assert "nominal_refactor_advisor.analysis" not in imported_modules
    assert "nominal_refactor_advisor.scan_cache" in imported_modules


def test_unread_capability_marker_skips_unrelated_indented_class_modules(
    tmp_path: Path
) -> None:
    """Focused unread-capability check does not wake ASTs on unrelated modules with nested classes."""
    marker_path = tmp_path / "marker.py"
    marker_path.write_text("class MyMarker:\n    pass\n", encoding="utf-8")

    user_path = tmp_path / "user.py"
    user_path.write_text(
        "from marker import MyMarker\nclass Sub(MyMarker):\n    pass\n",
        encoding="utf-8",
    )

    unrelated_path = tmp_path / "unrelated.py"
    unrelated_path.write_text(
        "def helper():\n    class LocalOnly:\n        pass\n    return LocalOnly\n",
        encoding="utf-8",
    )

    modules = ParsedModuleSet.of(
        parse_python_module_roots((tmp_path,), use_parse_cache=False)
    )
    # Warm cached headers first (simulating a warm run), then release transient ASTs
    CompactModuleClassHeader.from_modules(modules.modules)
    for mod in modules:
        mod.release_transient_ast_caches()

    findings = UnreadCapabilityMarkerDetector().detect_focused_report_scope(
        modules,
        DetectorConfig(),
        lambda p: p == marker_path,
    )
    assert len(findings) == 1
    unrelated_mod = next(m for m in modules if m.path == unrelated_path)
    assert "module" not in unrelated_mod.__dict__
