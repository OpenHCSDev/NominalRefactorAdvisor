"""Regression tests for Lane B Slice 2 head-detector wall-time optimizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import nominal_refactor_advisor.analysis as analysis_mod
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex


def test_dataclass_fields_with_owners_memoizes_diamond_hierarchy(
    tmp_path: Path,
) -> None:
    src = """\
from dataclasses import dataclass

@dataclass
class Root:
    a: int
    b: str

@dataclass
class Left(Root):
    c: float

@dataclass
class Right(Root):
    b: str
    d: bool

@dataclass
class Leaf(Left, Right):
    e: bytes
"""
    file_path = tmp_path / "diamond_dc.py"
    file_path.write_text(src, encoding="utf-8")
    modules = parse_python_module_roots((tmp_path,))
    index = CompactClassFamilyIndex.from_modules(modules.modules)

    leaf_mro = index.declared_mro_type("diamond_dc.Leaf")
    assert leaf_mro is not None

    expected_owners = (
        ("a", "diamond_dc.Root"),
        ("b", "diamond_dc.Root"),
        ("d", "diamond_dc.Right"),
        ("c", "diamond_dc.Left"),
        ("e", "diamond_dc.Leaf"),
    )

    first = index._dataclass_fields_with_owners(leaf_mro)
    assert tuple((name, owner) for name, (owner, _) in first.items()) == expected_owners

    cache = index._dataclass_fields_with_owners_cache
    for symbol in (
        "diamond_dc.Root",
        "diamond_dc.Left",
        "diamond_dc.Right",
        "diamond_dc.Leaf",
    ):
        assert symbol in cache

    first.clear()
    second = index._dataclass_fields_with_owners(leaf_mro)
    assert tuple((name, owner) for name, (owner, _) in second.items()) == expected_owners


def test_mid_job_gc_budget_reclaim_if_rss_grew_throttles_small_deltas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    floor = analysis_mod._MID_JOB_GC_RSS_FLOOR_BYTES
    gen1_delta = analysis_mod._MID_JOB_GEN1_GC_RSS_DELTA_BYTES
    full_delta = analysis_mod._MID_JOB_FULL_GC_RSS_DELTA_BYTES
    rss_value = [floor]
    gc_calls: list[tuple[Any, ...]] = []
    trim_calls: list[int] = []

    monkeypatch.setattr(analysis_mod, "_current_process_rss_bytes", lambda: rss_value[0])

    def _record_gc(*args: Any) -> int:
        gc_calls.append(args)
        return 0

    monkeypatch.setattr(analysis_mod.gc, "collect", _record_gc)
    monkeypatch.setattr(
        analysis_mod,
        "release_process_heap_pages",
        lambda: trim_calls.append(1),
    )

    budget = analysis_mod._MidJobGcBudget()

    rss_value[0] += gen1_delta // 2
    budget.reclaim_if_rss_grew()
    assert gc_calls == []
    assert trim_calls == []

    rss_value[0] = floor + gen1_delta
    budget.reclaim_if_rss_grew()
    assert gc_calls == [(1,)]
    assert len(trim_calls) == 1

    rss_value[0] = floor + full_delta
    budget.reclaim_if_rss_grew()
    assert gc_calls == [(1,), ()]
    assert len(trim_calls) == 2

    budget.reclaim(force_full=True)
    assert gc_calls == [(1,), (), ()]
    assert len(trim_calls) == 3
