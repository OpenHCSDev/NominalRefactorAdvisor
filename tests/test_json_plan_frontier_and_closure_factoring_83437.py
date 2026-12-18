"""Tests for populated JSON plan_frontier and honest closure_to_owner factoring follow-ups (83437)."""
from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.analysis import analyze_modules
from nominal_refactor_advisor.ast_tools import parse_python_module_roots
from nominal_refactor_advisor.cli import JsonPayloadBuilder
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.planner import build_refactor_plans
from nominal_refactor_advisor.refactors.closure_owner import ClosureToOwnerOperation


def test_json_payload_builder_populates_plan_frontier_executions_and_unification(
    tmp_path: Path,
) -> None:
    """CLI --json payload populates plan_frontier executions/unification instead of empty lists (83437)."""
    mod_a = tmp_path / "alpha.py"
    mod_a.write_text(
        "class AlphaHelper:\n"
        "    def run(self, x: int) -> int:\n"
        "        return x + 1\n\n"
        "class AlphaProxy(AlphaHelper):\n"
        "    def run(self, x: int) -> int:\n"
        "        return super().run(x)\n",
        encoding="utf-8",
    )
    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_modules(modules)
    plans = build_refactor_plans(findings, tmp_path)
    payload = json.loads(
        json.dumps(
            JsonPayloadBuilder(
                findings=findings,
                plans=plans,
                modules=modules,
                repo_root=tmp_path,
            ).build()
        )
    )
    frontier = payload["plan_frontier"]
    assert isinstance(frontier, dict)
    assert "executions" in frontier
    assert "unification_candidates" in frontier
    assert isinstance(frontier["executions"], list)
    assert isinstance(frontier["unification_candidates"], list)
    assert isinstance(frontier["unassessed_finding_ids"], list)
    executed_ids = {item["finding_id"] for item in frontier["executions"] if "finding_id" in item}
    assert executed_ids.isdisjoint(set(frontier["unassessed_finding_ids"]))


def test_closure_to_owner_factoring_follow_ups_frame_relocation_not_savings() -> None:
    """ClosureToOwnerOperation frames +LOC/+class as relocation prep and links factoring queries (83437)."""
    op = ClosureToOwnerOperation(
        target=SourceRewriteTarget(
            file_path="train_offbox/stages/looped/programmed_trainer.py",
            qualname="ProgrammedTrainer.evaluate_held_out",
        ),
        closures=("_eval_chunk",),
        owner="_HeldOutEvaluation",
    )
    leads = op.factoring_follow_ups(net_loc_delta=59, classes_delta=1)
    assert len(leads) == 3
    assert "Relocation prep only" in leads[0]
    assert "+59" in leads[0]
    assert "nra query parallel-paths --in train_offbox/stages/looped/programmed_trainer.py" in leads[1]
    assert "nra query shared-members --in train_offbox/stages/looped/programmed_trainer.py" in leads[2]
