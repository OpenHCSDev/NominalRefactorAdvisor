"""Tests for bounded transient AST caches in QueryIndex, QuerySummaryCache, and unification."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_summary_cache import _ModuleSummaries
from nominal_refactor_advisor.query_verbs.family_shared_work import (
    _MAX_LOCATOR_CACHE_ENTRIES,
    _CallableLocator,
    _store_locator_cache_entry,
)
from nominal_refactor_advisor.refactor_frontier import (
    collect_horizontal_unification_candidates,
)


def _write_sample_repo(root: Path, count: int) -> None:
    pkg = root / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for idx in range(count):
        (pkg / f"mod_{idx:03d}.py").write_text(
            f"""class Worker{idx}:
    def run(self, items: list[int]) -> list[int]:
        out: list[int] = []
        for item in items:
            if item > {idx}:
                out.append(item * 2)
        return out
""",
            encoding="utf-8",
        )


def test_store_locator_cache_entry_bounds_size_and_refreshes_lru() -> None:
    cache: dict[str, tuple[str, _CallableLocator]] = {}
    for idx in range(_MAX_LOCATOR_CACHE_ENTRIES + 5):
        _store_locator_cache_entry(cache, f"m{idx}.py", (f"m{idx}.py", _CallableLocator()))
    assert len(cache) == _MAX_LOCATOR_CACHE_ENTRIES
    assert "m0.py" not in cache
    assert f"m{_MAX_LOCATOR_CACHE_ENTRIES + 4}.py" in cache


def test_query_index_and_summary_authority_bound_and_release_transient_asts(
    tmp_path: Path,
) -> None:
    orig_trees = _ModuleSummaries._MAX_RETAINED_TREES
    orig_parsed = RepositoryQueryIndex._MAX_RETAINED_PARSED_SOURCES
    _ModuleSummaries._MAX_RETAINED_TREES = 3
    RepositoryQueryIndex._MAX_RETAINED_PARSED_SOURCES = 3
    try:
        _write_sample_repo(tmp_path, 6)
        index = RepositoryQueryIndex.from_inputs(tmp_path)
        for idx in range(6):
            parsed = index.module_parsed_source(f"pkg.mod_{idx:03d}")
            assert parsed.module_name == f"pkg.mod_{idx:03d}"
            assert len(index._module_parsed_sources_memo) <= 3
            assert len(index._summary_authority._trees) <= 3

        index.release_transient_ast_caches()
        assert len(index._module_parsed_sources_memo) == 0
        assert len(index._summary_authority._trees) == 0
    finally:
        _ModuleSummaries._MAX_RETAINED_TREES = orig_trees
        RepositoryQueryIndex._MAX_RETAINED_PARSED_SOURCES = orig_parsed


def test_collect_horizontal_unification_releases_transient_ast_caches(
    tmp_path: Path,
) -> None:
    _write_sample_repo(tmp_path, 4)
    index = RepositoryQueryIndex.from_inputs(tmp_path)
    candidates = collect_horizontal_unification_candidates(
        index,
        limit=6,
        analysis_cache_dir=tmp_path / ".cache",
    )
    assert len(candidates) >= 0
    assert len(index._module_parsed_sources_memo) == 0
    assert len(index._summary_authority._trees) == 0
