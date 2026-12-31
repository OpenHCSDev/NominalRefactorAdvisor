"""Worked example of Rung-5 C3 provider factorization and quotient merge."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor import (
    ChainFixpointOperation,
    MorphismPlan,
    ProgramGraph,
    verify_morphism_plan,
)

BEFORE = """\
class JsonAuditSink:
    def format_entry(self, tag: str, count: int) -> str:
        clean = tag.strip().lower()
        clamped = max(count, 0)
        prefix = "ok" if clamped > 0 else "empty"
        return f"{prefix}:{clean}:{clamped}"

    def flush_sink(self) -> bool:
        return True


class CsvAuditSink:
    def format_entry(self, tag: str, count: int) -> str:
        clean = tag.strip().lower()
        clamped = max(count, 0)
        prefix = "ok" if clamped > 0 else "empty"
        return f"{prefix}:{clean}:{clamped}"

    def delimiter(self) -> str:
        return ","


SINKS = (JsonAuditSink, CsvAuditSink)
"""


def build_plan(workspace: Path) -> tuple[ProgramGraph, MorphismPlan]:
    target = workspace / "sinks.py"
    target.write_text(BEFORE, encoding="utf-8")
    graph = ProgramGraph.build(workspace)
    plan = ChainFixpointOperation().plan_fixpoint(graph)
    assert verify_morphism_plan(graph, plan) == ()
    return graph, plan
