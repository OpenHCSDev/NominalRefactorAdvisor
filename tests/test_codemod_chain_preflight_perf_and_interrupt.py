"""Tests for shared chain preflight optimizations and interrupt preservation (81824)."""

from __future__ import annotations

import signal
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_cli import (
    _ChainTimeBudget,
    _InterruptibleChainBudget,
    _execute_disjoint_waves,
)
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot


def test_referenced_import_modules_incremental_matches_full(tmp_path: Path) -> None:
    """Child snapshots update _all_referenced_import_modules incrementally from parent."""
    (tmp_path / "a.py").write_text("import os\nfrom pathlib import Path\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("import json\n", encoding="utf-8")
    parsed = parse_python_modules(tmp_path)
    snap = CodemodSourceSnapshot.from_modules(parsed)
    assert "os" in snap._all_referenced_import_modules
    assert "pathlib.Path" in snap._all_referenced_import_modules
    assert "json" in snap._all_referenced_import_modules

    child = snap.with_virtual_sources(
        {str(tmp_path / "b.py"): "import math\nfrom collections import Counter\n"}
    )
    refs = child._all_referenced_import_modules
    assert "os" in refs
    assert "math" in refs
    assert "collections.Counter" in refs
    assert "json" not in refs


def test_interruptible_chain_budget_stops_and_keeps_proved_steps(tmp_path: Path) -> None:
    """When interrupted after step 1 is proved, remaining steps are left pending and step 1 is kept."""
    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    parsed = parse_python_modules(tmp_path)
    snap = CodemodSourceSnapshot.from_modules(parsed)
    budget = _InterruptibleChainBudget(_ChainTimeBudget())
    calls: list[int] = []

    def step1(_s: CodemodSourceSnapshot) -> tuple[object, ...]:
        calls.append(1)
        budget.mark_interrupted(signal.SIGTERM)
        return ()

    def step2(_s: CodemodSourceSnapshot) -> tuple[object, ...]:
        calls.append(2)
        return ()

    skipped: list[object] = []
    outcome = _execute_disjoint_waves(
        [
            (1, "extract-mixin", step1),  # type: ignore[list-item]
            (2, "extract-mixin", step2),  # type: ignore[list-item]
        ],
        snap,
        skipped_steps=skipped,  # type: ignore[arg-type]
        budget=budget,
    )
    assert calls == [1], f"Step 2 must not start after interrupt, got calls={calls}"
    assert outcome.budget_exhausted is True
    assert outcome.remaining_step_count == 1
    assert budget.interrupted is True
    assert "SIGTERM" in budget.summary()
