"""Regression tests for C3 diamond descendant winners in `restated_override` (110183)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.analysis import analyze_paths


def _write_module(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _restated_summaries(root: Path) -> list[str]:
    findings = analyze_paths((root,))
    return [f.summary for f in findings if f.detector_id == "restated_override"]


def test_restated_override_skipped_when_composed_descendant_exposes_conflicting_sibling(
    tmp_path: Path,
) -> None:
    _write_module(tmp_path / "pkg" / "__init__.py", "")
    _write_module(
        tmp_path / "pkg" / "goal_presentation.py",
        "class GoalExecution:\n"
        "    continues_on_stop = False\n\n"
        "class StandbyExecutionMethods(GoalExecution):\n"
        "    continues_on_stop = False\n\n"
        "class ActiveExecution(GoalExecution):\n"
        "    continues_on_stop = True\n\n"
        "class WaitingExecution(StandbyExecutionMethods, ActiveExecution):\n"
        "    pass\n",
    )

    assert _restated_summaries(tmp_path) == []


def test_restated_override_still_reported_when_descendant_exposes_same_binding(
    tmp_path: Path,
) -> None:
    _write_module(tmp_path / "pkg" / "__init__.py", "")
    _write_module(
        tmp_path / "pkg" / "goal_presentation.py",
        "class GoalExecution:\n"
        "    continues_on_stop = False\n\n"
        "class StandbyExecutionMethods(GoalExecution):\n"
        "    continues_on_stop = False\n\n"
        "class NeutralMixin(GoalExecution):\n"
        "    other_flag = True\n\n"
        "class WaitingExecution(StandbyExecutionMethods, NeutralMixin):\n"
        "    pass\n",
    )

    symbols = _restated_summaries(tmp_path)
    assert len(symbols) == 1
    assert "StandbyExecutionMethods" in symbols[0]
