from __future__ import annotations

import ast
import shutil
from pathlib import Path

from nominal_refactor_advisor import refactor_frontier
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs import analysis as query_analysis
from nominal_refactor_advisor.query_verbs.family_shared_work import _CallableLocator


def test_callable_locator_indexes_statement_suites_without_expression_walk(tmp_path: Path) -> None:
    src = tmp_path / "sample.py"
    src.write_text(
        """
class Outer:
    def method_a(self, x: int) -> int:
        if x > 0:
            def nested_if() -> int:
                return x + 1
        for _ in range(1):
            async def nested_for() -> int:
                return x
        try:
            def nested_try() -> int:
                return x
        except ValueError:
            def nested_except() -> int:
                return 0
        finally:
            def nested_finally() -> int:
                return 1
        match x:
            case 1:
                def nested_match() -> int:
                    return 2
        return x

def top_fn(a: int) -> int:
    return a * 2
""",
        encoding="utf-8",
    )
    locator = _CallableLocator.from_source_path(str(src))
    expected_qualnames = [
        "Outer.method_a",
        "Outer.method_a.nested_except",
        "Outer.method_a.nested_finally",
        "Outer.method_a.nested_for",
        "Outer.method_a.nested_if",
        "Outer.method_a.nested_match",
        "Outer.method_a.nested_try",
        "top_fn",
    ]
    assert sorted(locator.by_qualname) == expected_qualnames
    assert locator.by_qualname["Outer.method_a.nested_for"].__class__ is ast.AsyncFunctionDef


def test_parallel_method_contracts_parses_each_source_file_at_most_once(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "pkg" / "mod_a.py").write_text(
        """
class Alpha:
    def compute(self, x: int) -> int:
        return x + 1
    def render(self, x: int) -> str:
        return str(x)
""",
        encoding="utf-8",
    )
    (tmp_path / "pkg" / "mod_b.py").write_text(
        """
class Beta:
    def compute(self, x: int) -> int:
        return x + 2
    def render(self, x: int) -> str:
        return repr(x)
""",
        encoding="utf-8",
    )
    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    calls: list[str] = []
    orig = _CallableLocator.from_source_path

    def _counting_from_source_path(cls, src_path: str) -> _CallableLocator:
        calls.append(src_path)
        return orig(src_path)

    monkeypatch.setattr(_CallableLocator, "from_source_path", classmethod(_counting_from_source_path))
    query_analysis._find_parallel_method_contracts(idx, (), target_filter="", min_cluster=2)
    assert len(calls) == len(set(calls)), f"Parsed duplicate files across method groups: {calls}"


def test_unification_stage_disk_cache_survives_coarse_frontier_miss(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    (repo / "pkg" / "mod_a.py").write_text(
        """
class Alpha:
    def run(self, x: int) -> int:
        y = abs(x)
        z = max(y, 1)
        return min(z, 10)
""",
        encoding="utf-8",
    )
    (repo / "pkg" / "mod_b.py").write_text(
        """
class Beta:
    def run(self, x: int) -> int:
        y = abs(x)
        z = max(y, 1)
        return min(z, 10)
""",
        encoding="utf-8",
    )
    cache_dir = tmp_path / "cache"
    idx = RepositoryQueryIndex.load(repo, include_tests=False)

    # First run populates both coarse frontier and per-stage disk caches.
    first = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx, analysis_cache_dir=cache_dir
    )
    assert (cache_dir / "unification-stage-v1").is_dir()

    # Simulate a fresh forked worker after a 1-file edit invalidating coarse prod_digest:
    # clear coarse frontier cache and ResidentRepoStore, but keep semantic stage disk cache.
    shutil.rmtree(cache_dir / "unification-frontier-v2", ignore_errors=True)
    refactor_frontier.ResidentRepoStore.shed()

    def _forbid(*args, **kwargs):
        raise AssertionError("Stage should have hit persistent disk cache")

    monkeypatch.setattr(refactor_frontier, "_find_parallel_method_contracts", _forbid)
    monkeypatch.setattr(refactor_frontier, "_find_parallel_motif_clusters", _forbid)

    second = refactor_frontier.collect_horizontal_unification_candidates_for_root(
        repo, query_index=idx, analysis_cache_dir=cache_dir
    )
    assert second == first
