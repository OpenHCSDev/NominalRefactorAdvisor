from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

from nominal_refactor_advisor.heavy_run_envelope import (
    ChildSearchPath,
    detector_suite_semantic_identity,
    type_checker_semantic_identity,
    unification_semantic_identity,
)
from nominal_refactor_advisor.refactor_frontier import (
    _unification_cache_path,
    collect_horizontal_unification_candidates_for_root,
)


def _clear_semantic_caches() -> None:
    detector_suite_semantic_identity.cache_clear()
    type_checker_semantic_identity.cache_clear()
    unification_semantic_identity.cache_clear()


def test_semantic_identities_ignore_mtime_and_unrelated_modules(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    (pkg / "query_verbs").mkdir(parents=True)
    analysis_py = pkg / "analysis.py"
    leverage_py = pkg / "query_verbs" / "leverage.py"
    type_py = pkg / "type_checker_session.py"
    frontier_py = pkg / "refactor_frontier.py"
    analysis_py.write_text("X = 1\n", encoding="utf-8")
    leverage_py.write_text("Y = 1\n", encoding="utf-8")
    type_py.write_text("Z = 1\n", encoding="utf-8")
    frontier_py.write_text("W = 1\n", encoding="utf-8")

    with patch.object(ChildSearchPath, "package_directory", return_value=pkg):
        _clear_semantic_caches()
        det_a = detector_suite_semantic_identity()
        tc_a = type_checker_semantic_identity()
        uni_a = unification_semantic_identity()

        # Touch mtimes + edit unrelated query_verbs/leverage.py: none of the 3 semantic identities should bust
        os.utime(analysis_py, (1_700_000_000, 1_700_000_000))
        os.utime(type_py, (1_700_000_000, 1_700_000_000))
        leverage_py.write_text("Y = 2\n", encoding="utf-8")
        _clear_semantic_caches()
        assert detector_suite_semantic_identity() == det_a
        assert type_checker_semantic_identity() == tc_a
        assert unification_semantic_identity() == uni_a

        # Editing analysis.py busts detector_suite_semantic_identity only
        analysis_py.write_text("X = 2\n", encoding="utf-8")
        _clear_semantic_caches()
        assert detector_suite_semantic_identity() != det_a
        assert type_checker_semantic_identity() == tc_a
        assert unification_semantic_identity() == uni_a

        # Editing type_checker_session.py busts type_checker_semantic_identity
        type_py.write_text("Z = 2\n", encoding="utf-8")
        _clear_semantic_caches()
        assert type_checker_semantic_identity() != tc_a
        assert unification_semantic_identity() == uni_a

        # Editing refactor_frontier.py busts unification_semantic_identity
        frontier_py.write_text("W = 2\n", encoding="utf-8")
        _clear_semantic_caches()
        assert unification_semantic_identity() != uni_a
    _clear_semantic_caches()


def test_unification_disk_cache_shared_across_worktrees(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    wt_a = tmp_path / "wt_a"
    wt_b = tmp_path / "wt_b"
    for wt in (wt_a, wt_b):
        (wt / "pkg").mkdir(parents=True)
        (wt / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (wt / "pkg" / "mod.py").write_text("class Alpha:\n    x: int = 1\n", encoding="utf-8")

    # Both worktrees share the exact same cache path and hit on the second worktree without recomputing
    res_a = collect_horizontal_unification_candidates_for_root(wt_a, analysis_cache_dir=cache_dir)
    with patch(
        "nominal_refactor_advisor.refactor_frontier.collect_horizontal_unification_candidates",
        side_effect=AssertionError("expected cross-worktree cache hit"),
    ):
        res_b = collect_horizontal_unification_candidates_for_root(wt_b, analysis_cache_dir=cache_dir)
    assert res_a == res_b
    assert _unification_cache_path(cache_dir, "abc", "def", 5) == _unification_cache_path(
        cache_dir, "abc", "def", 5
    )
