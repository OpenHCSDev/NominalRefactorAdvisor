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


def test_compact_indexed_class_body_declaration_names_works_with_slots(tmp_path: Path) -> None:
    """Slotted CompactIndexedClass must compute and cache body_declaration_names without __dict__."""
    from nominal_refactor_advisor.class_index import CompactIndexedClass

    (tmp_path / "m.py").write_text(
        "class Foo:\n"
        "    x: int = 1\n"
        "    def bar(self) -> int:\n"
        "        return self.x\n",
        encoding="utf-8",
    )
    parsed = parse_python_modules(tmp_path)
    snap = CodemodSourceSnapshot.from_modules(parsed)
    cls = snap.compact_class_index.classes_by_symbol["m.Foo"]
    assert isinstance(cls, CompactIndexedClass)
    assert not hasattr(cls, "__dict__")
    first = cls.body_declaration_names
    second = cls.body_declaration_names
    assert first == frozenset({"x", "bar"})
    assert first is second


def test_execute_disjoint_waves_separates_internal_errors_from_skipped_steps(tmp_path: Path) -> None:
    """Internal bugs (e.g. TypeError) must go to internal_errors, never skipped_steps."""
    from nominal_refactor_advisor.codemod_cli import SkippedCodemodStep

    (tmp_path / "m.py").write_text("x = 1\n", encoding="utf-8")
    parsed = parse_python_modules(tmp_path)
    snap = CodemodSourceSnapshot.from_modules(parsed)

    def unproved_step(_s: CodemodSourceSnapshot) -> tuple[object, ...]:
        raise ValueError("precondition unproved")

    def buggy_step(_s: CodemodSourceSnapshot) -> tuple[object, ...]:
        raise TypeError("internal slots bug")

    skipped: list[SkippedCodemodStep] = []
    internal: list[SkippedCodemodStep] = []
    _execute_disjoint_waves(
        [
            (1, "extract-mixin", unproved_step),  # type: ignore[list-item]
            (2, "extract-mixin", buggy_step),  # type: ignore[list-item]
        ],
        snap,
        skipped_steps=skipped,
        internal_errors=internal,
    )
    assert [s.step_index for s in skipped] == [1]
    assert [s.error_type for s in skipped] == ["ValueError"]
    assert [s.step_index for s in internal] == [2]
    assert [s.error_type for s in internal] == ["TypeError"]

    # Without an internal_errors sink, unexpected TypeError must propagate directly.
    try:
        _execute_disjoint_waves(
            [(1, "extract-mixin", buggy_step)],  # type: ignore[list-item]
            snap,
            skipped_steps=[],
        )
    except TypeError as exc:
        assert "internal slots bug" in str(exc)
    else:
        raise AssertionError("Expected TypeError to propagate when internal_errors is None")


def test_source_reproved_operation_does_not_swallow_type_error() -> None:
    """SourceReprovedOperation.required_reproof must convert ValueError, not TypeError."""
    from dataclasses import dataclass
    from nominal_refactor_advisor.codemod_reproof import (
        CodemodOperationPreflightError,
        SourceReprovedOperation,
    )

    @dataclass(frozen=True)
    class _DummyOp(SourceReprovedOperation):
        def operation_key(self) -> str:
            return "dummy"

        def source_edits_from_snapshot(self, snapshot: object) -> tuple[object, ...]:
            return ()

    def _raise_value() -> object:
        raise ValueError("unproved")

    def _raise_type() -> object:
        raise TypeError("bug")

    try:
        _DummyOp().required_reproof(_raise_value)
    except CodemodOperationPreflightError as exc:
        assert "unproved" in str(exc)
    else:
        raise AssertionError("Expected CodemodOperationPreflightError for ValueError")

    try:
        _DummyOp().required_reproof(_raise_type)
    except TypeError as exc:
        assert "bug" in str(exc)
    else:
        raise AssertionError("Expected TypeError to propagate directly")
