from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor import diff_base, refactor_frontier
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation
from nominal_refactor_advisor.refactor_frontier import (
    HorizontalUnificationCandidate,
    RefactorPlanFrontier,
)


def _sample_finding(path: Path) -> RefactorFinding:
    return RefactorFinding(
        detector_id="silent_exception_fallback",
        pattern_id=PatternId.NOMINAL_BOUNDARY,
        title="Silent exception fallback",
        why="Swallows unexpected failures.",
        capability_gap="Explicit error propagation",
        relation_context="sample",
        summary="Broad except returns default value.",
        evidence=(SourceLocation(file_path=str(path), line=4, symbol="parse_count"),),
    )


def test_build_diff_refactor_frontier_empty_findings_skips_repo_unification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_unification(
        *args: object, **kwargs: object
    ) -> tuple[HorizontalUnificationCandidate, ...]:
        raise AssertionError("repo-wide unification must not run for --diff-base frontier")

    monkeypatch.setattr(
        refactor_frontier,
        "collect_horizontal_unification_candidates_for_root",
        _forbid_unification,
    )
    frontier = diff_base._build_diff_refactor_frontier(
        (),
        tmp_path,
        head_modules=ParsedModuleSet(modules=()),
    )
    assert frontier.plans == ()
    assert frontier.unification_candidates == ()


def test_build_diff_refactor_frontier_with_findings_skips_repo_unification(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _forbid_unification(
        *args: object, **kwargs: object
    ) -> tuple[HorizontalUnificationCandidate, ...]:
        raise AssertionError("repo-wide unification must not run for --diff-base frontier")

    monkeypatch.setattr(
        refactor_frontier,
        "collect_horizontal_unification_candidates_for_root",
        _forbid_unification,
    )
    finding = _sample_finding(tmp_path / "sample.py")
    frontier = diff_base._build_diff_refactor_frontier(
        (finding,),
        tmp_path,
        head_modules=ParsedModuleSet(modules=()),
        prove_recipes=False,
    )
    assert frontier.unification_candidates == ()


def test_from_source_context_default_still_collects_unification_candidates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[Path] = []

    def _record_unification(
        repo_root: Path, **kwargs: object
    ) -> tuple[HorizontalUnificationCandidate, ...]:
        calls.append(repo_root)
        return ()

    monkeypatch.setattr(
        refactor_frontier,
        "collect_horizontal_unification_candidates_for_root",
        _record_unification,
    )
    RefactorPlanFrontier.from_source_context(
        (),
        (),
        tmp_path,
        modules=ParsedModuleSet(modules=()),
        prove_recipes=False,
    )
    assert calls == [tmp_path]
