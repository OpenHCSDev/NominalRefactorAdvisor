"""Verify the worked action-batch C3 factorization example."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_batch import build_plan

from nominal_refactor_advisor import ProgramGraph, apply_morphism_plan_to_disk


def test_action_batch_c3_factorization(tmp_path: Path) -> None:
    _, plan = build_plan(tmp_path)
    assert len(plan.added_classes) == 1
    apply_morphism_plan_to_disk(plan)
    after_graph = ProgramGraph.build(tmp_path)
    assert after_graph.compute_biclique_bundles() == ()
