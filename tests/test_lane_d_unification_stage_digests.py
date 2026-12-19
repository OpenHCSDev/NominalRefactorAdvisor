"""Regression tests for cross-worktree unification stage digest stability (Lane D Slice 5)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.analysis import parallel_methods_input_digest
from nominal_refactor_advisor.refactor_frontier import (
    _converter_facts_digest,
    _unification_stage_cache_path,
    collect_horizontal_unification_candidates,
)


def _write_sample_repo(root: Path) -> None:
    pkg = root / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for idx, mod_name in enumerate(("alpha", "beta", "gamma")):
        cls_name = mod_name.capitalize()
        (pkg / f"{mod_name}.py").write_text(
            "from dataclasses import dataclass\n\n"
            "@dataclass\n"
            f"class {cls_name}:\n"
            "    x: int\n"
            "    y: str\n\n"
            "    def run(self, value: int) -> int:\n"
            "        self.x = value + 1\n"
            f"        return self.x + {idx}\n",
            encoding="utf-8",
        )
    (pkg / "caller.py").write_text(
        "from pkg.alpha import Alpha\n"
        "from pkg.beta import Beta\n"
        "from pkg.gamma import Gamma\n\n"
        "def run_all() -> int:\n"
        "    return Alpha(1, 'a').run(1) + Beta(2, 'b').run(2) + Gamma(3, 'c').run(3)\n",
        encoding="utf-8",
    )


def test_query_index_and_unification_digests_are_worktree_path_independent(
    tmp_path: Path,
) -> None:
    wt_a = tmp_path / "worktree_alpha"
    wt_b = tmp_path / "worktree_beta"
    _write_sample_repo(wt_a)
    _write_sample_repo(wt_b)

    idx_a = RepositoryQueryIndex.load(wt_a, include_tests=False, use_cache=False)
    idx_b = RepositoryQueryIndex.load(wt_b, include_tests=False, use_cache=False)

    assert idx_a.dto_digest() == idx_b.dto_digest()
    assert idx_a.class_hierarchy_digest() == idx_b.class_hierarchy_digest()
    assert idx_a.classes_digest() == idx_b.classes_digest()
    assert idx_a.class_members_digest() == idx_b.class_members_digest()
    assert idx_a.state_shape_digest() == idx_b.state_shape_digest()
    assert parallel_methods_input_digest(idx_a, ()) == parallel_methods_input_digest(idx_b, ())
    assert _converter_facts_digest(idx_a, (), idx_a.dto_digest()) == _converter_facts_digest(
        idx_b, (), idx_b.dto_digest()
    )


def test_unification_stage_disk_cache_hits_across_worktrees(tmp_path: Path) -> None:
    wt_a = tmp_path / "wt_one"
    wt_b = tmp_path / "wt_two"
    cache_dir = tmp_path / "shared_analysis_cache"
    _write_sample_repo(wt_a)
    _write_sample_repo(wt_b)

    idx_a = RepositoryQueryIndex.load(wt_a, include_tests=False, use_cache=False)
    idx_b = RepositoryQueryIndex.load(wt_b, include_tests=False, use_cache=False)

    frontier_a = collect_horizontal_unification_candidates(
        idx_a,
        analysis_cache_dir=cache_dir,
    )
    stage_files_after_a = sorted(cache_dir.rglob("*.pkl"))
    assert stage_files_after_a, "Expected unification-stage-v1 cache files after first worktree run"

    frontier_b = collect_horizontal_unification_candidates(
        idx_b,
        analysis_cache_dir=cache_dir,
    )
    stage_files_after_b = sorted(cache_dir.rglob("*.pkl"))

    # Second worktree must reuse every single stage cache file with zero duplicate stage writes.
    assert stage_files_after_b == stage_files_after_a
    assert len(frontier_b) == len(frontier_a)
    assert _unification_stage_cache_path(
        cache_dir, "dto_overlap_v2", "code", (), idx_a.dto_digest()
    ) == _unification_stage_cache_path(
        cache_dir, "dto_overlap_v2", "code", (), idx_b.dto_digest()
    )
