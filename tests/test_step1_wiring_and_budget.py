from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from nominal_refactor_advisor.codemod_runtime import (
    CurrentSnapshotRecipeBatchEvaluation,
    FindingRecipeFrontierBudget,
    FindingRecipeSetAssessment,
    FindingRecipeSetDisposition,
    FindingRecipeSetSimulation,
    FindingRecipeSynthesisReport,
    FindingRecipeSynthesisStatus,
    _normalize_refusal_reason,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.cli import finding_recipe_plan_summary_lines


def test_installed_module_prefers_target_repo_venv_and_normalizes_src_root(tmp_path: Path) -> None:
    repo = tmp_path / "demo_repo"
    src = repo / "src"
    src.mkdir(parents=True)
    (repo / "pyproject.toml").write_text("[project]\nname = 'demo'\n")
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    site = repo / ".venv" / "lib" / py_ver / "site-packages"
    pkg = site / "shared_dep"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    target_mod = pkg / "newer_submod.py"
    target_mod.write_text("class NewerBase:\n    pass\n")

    InstalledModule._located_source.cache_clear()
    found_from_src = InstalledModule.source_path("shared_dep.newer_submod", repo_root=src)
    assert found_from_src == target_mod

    with InstalledModule.cached_in(None, scanned=src):
        found_ctx = InstalledModule.source_path("shared_dep.newer_submod")
        assert found_ctx == target_mod


def test_normalize_refusal_reason_groups_symbols_and_lines() -> None:
    r1 = "`metaclass_registry.declared_family.DeclaredFirstMembers` at a.py:12 has no declaration"
    r2 = "`other_pkg.Base` at sub/b.py:99 has no declaration"
    assert _normalize_refusal_reason(r1) == _normalize_refusal_reason(r2)
    assert "`<symbol>`" in _normalize_refusal_reason(r1)
    assert "<file>:<line>" in _normalize_refusal_reason(r1)


def test_frontier_budget_validates_simulation_seconds() -> None:
    assert FindingRecipeFrontierBudget().max_simulation_seconds == 45.0
    assert FindingRecipeFrontierBudget(max_simulation_seconds=None).max_simulation_seconds is None
    with pytest.raises(ValueError, match="positive"):
        FindingRecipeFrontierBudget(max_simulation_seconds=0.0)


def test_candidate_simulations_prioritize_high_loc_and_respect_wall_clock_budget() -> None:
    def _fake_cand(fid: str, loc: int) -> SimpleNamespace:
        delta = SimpleNamespace(upper_bound_removable_loc=loc, lower_bound_removable_loc=loc)
        finding = SimpleNamespace(
            stable_id=fid,
            detector_id="compose_bases",
            metrics=SimpleNamespace(impact_delta=delta),
        )
        return SimpleNamespace(
            finding_id=fid,
            record=SimpleNamespace(finding=finding),
            candidate_recipes=(),
        )

    cands = (_fake_cand("low", 5), _fake_cand("high", 200), _fake_cand("mid", 40))
    ev = CurrentSnapshotRecipeBatchEvaluation(
        candidates=cands,  # type: ignore[arg-type]
        source_snapshot=None,
        batch_projection=SimpleNamespace(),  # type: ignore[arg-type]
        frontier_budget=FindingRecipeFrontierBudget(max_simulation_seconds=0.05),
    )
    order: list[int] = []

    def _slow_sim(indices: tuple[int, ...]) -> FindingRecipeSetSimulation:
        idx = indices[0]
        order.append(idx)
        time.sleep(0.06)
        return FindingRecipeSetSimulation(
            FindingRecipeSetAssessment(
                candidate_indices=(idx,),
                disposition=FindingRecipeSetDisposition.UNPROVED,
                reason="simulated-first",
            )
        )

    with patch.object(CurrentSnapshotRecipeBatchEvaluation, "simulate_recipe_set", side_effect=_slow_sim):
        sims = ev.candidate_simulations

    # High-LOC candidate (index 1) must be simulated FIRST before budget expires
    assert order == [1]
    assert sims[1].assessment.reason == "simulated-first"
    assert sims[0].assessment.disposition is FindingRecipeSetDisposition.UNPROVED
    assert "wall-clock budget" in sims[0].assessment.reason
    assert sims[2].assessment.disposition is FindingRecipeSetDisposition.UNPROVED


def test_refusal_histogram_ranks_by_lost_loc_and_renders_in_plan_summary() -> None:
    def _rec(fid: str, det: str, loc: int, reason: str, candidate: bool = False) -> SimpleNamespace:
        delta = SimpleNamespace(upper_bound_removable_loc=loc, lower_bound_removable_loc=loc)
        finding = SimpleNamespace(
            stable_id=fid,
            detector_id=det,
            title=fid,
            summary=fid,
            capability_gap="",
            metrics=SimpleNamespace(impact_delta=delta),
        )
        status = (
            FindingRecipeSynthesisStatus.EXECUTABLE_CANDIDATE
            if candidate
            else FindingRecipeSynthesisStatus.REJECTED_BY_SAFETY_CHECK
        )
        return SimpleNamespace(
            finding=finding,
            finding_id=fid,
            detector_id=det,
            status=status,
            reason=reason,
            needs=(),
            need_prompt=None,
        )

    records = (
        _rec("f1", "compose_bases", 120, "`Foo` has no declaration"),
        _rec("f2", "compose_bases", 80, "`Bar` has no declaration"),
        _rec("f3", "single_consumer_mixin", 10, "MRO collision on `Baz`"),
        _rec("f4", "single_consumer_mixin", 500, "ready", candidate=True),
    )
    report = FindingRecipeSynthesisReport(records=records)  # type: ignore[arg-type]
    hist = report.refusal_histogram
    assert len(hist) == 2
    assert hist[0].lost_loc == 200
    assert hist[0].count == 2
    assert hist[0].detectors == ("compose_bases",)
    assert hist[1].lost_loc == 10
    assert hist[1].count == 1

    fake_plan = SimpleNamespace(
        document=SimpleNamespace(recipes=()),
        report=report,
        application_blocked=False,
        application_block_reason="",
    )
    lines = finding_recipe_plan_summary_lines(
        plan=fake_plan,  # type: ignore[arg-type]
        apply_command="nra --apply",
        applying=False,
        record_limit=20,
    )
    joined = "\n".join(lines)
    assert "Top refusal buckets (by lost LOC):" in joined
    assert "[~200 LOC | 2 finding(s) | compose_bases]" in joined
