"""Lane D Slice 10 tests: diff-gate fast path & per-callable statement-region cache keys."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor import diff_base, refactor_frontier
from nominal_refactor_advisor.analysis import parse_python_modules
from nominal_refactor_advisor.diff_base import (
    _EMPTY_FRONTIER,
    _build_diff_refactor_frontier,
    _reclaim_diff_base_memory,
)
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.family_shared_work import (
    _statement_region_cluster_cache_key,
)


def test_diff_refactor_frontier_skips_unification_by_default_and_short_circuits_empty(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []

    def fail_if_called(root: Path, **kwargs: object) -> tuple[object, ...]:
        calls.append(root)
        raise AssertionError("unification scan must not run in default diff-base frontier")

    monkeypatch.setattr(
        refactor_frontier,
        "collect_horizontal_unification_candidates_for_root",
        fail_if_called,
    )

    mod_path = tmp_path / "sample.py"
    mod_path.write_text("def alpha() -> int:\n    return 1\n", encoding="utf-8")
    modules = parse_python_modules(tmp_path)

    frontier = _build_diff_refactor_frontier(
        (),
        tmp_path,
        head_modules=modules,
        prove_recipes=True,
    )
    assert frontier is _EMPTY_FRONTIER
    assert calls == []


def test_reclaim_diff_base_memory_gates_back_to_back_full_gc_on_rss_growth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    gc_calls: list[int | None] = []
    rss_sequence = iter([
        1024 * 1024,  # 1st call: above 960 MiB floor -> full GC
        1010 * 1024,  # post-GC RSS recorded
        1020 * 1024,  # 2nd call: +10 MiB (< 64 MiB growth) -> gen-1 only
        1100 * 1024,  # 3rd call: +90 MiB (>= 64 MiB growth) -> full GC
        1080 * 1024,  # post-GC RSS recorded
    ])

    def fake_rss() -> int:
        return next(rss_sequence)

    def fake_collect(generation: int = 2) -> int:
        gc_calls.append(generation)
        return 0

    monkeypatch.setattr(diff_base, "_LAST_DIFF_BASE_FULL_GC_RSS_KIB", 0)
    monkeypatch.setattr(diff_base.NraHostProcesses, "current_rss_kib", staticmethod(fake_rss))
    monkeypatch.setattr(diff_base.gc, "collect", fake_collect)
    monkeypatch.setattr(diff_base, "release_process_heap_pages", lambda: None)

    _reclaim_diff_base_memory()
    _reclaim_diff_base_memory()
    _reclaim_diff_base_memory()

    assert gc_calls == [2, 1, 2]


def test_statement_region_cache_key_stable_across_unrelated_tail_edits(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    mod_a = pkg / "mod_a.py"
    mod_b = pkg / "mod_b.py"
    base_a = (
        "def target_one(x: int) -> int:\n"
        "    y = x + 1\n"
        "    return y * 2\n"
    )
    mod_a.write_text(base_a, encoding="utf-8")
    mod_b.write_text(
        "def target_two(x: int) -> int:\n"
        "    y = x + 1\n"
        "    return y * 2\n",
        encoding="utf-8",
    )

    cluster = ("pkg.mod_a.target_one", "pkg.mod_b.target_two")
    idx1 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    key1 = _statement_region_cluster_cache_key(idx1, cluster)

    # Append an unrelated declaration at the bottom of mod_a; target_one's lines & body are unchanged.
    mod_a.write_text(base_a + "\n_UNRELATED_SENTINEL = 'v2'\n", encoding="utf-8")
    idx2 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    key2 = _statement_region_cluster_cache_key(idx2, cluster)
    assert key2 == key1

    # Editing target_one itself MUST invalidate the cluster key.
    mod_a.write_text(
        "def target_one(x: int) -> int:\n"
        "    y = x + 2\n"
        "    return y * 2\n",
        encoding="utf-8",
    )
    idx3 = RepositoryQueryIndex.from_inputs(tmp_path, include_tests=False)
    key3 = _statement_region_cluster_cache_key(idx3, cluster)
    assert key3 != key1
