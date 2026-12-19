from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

from nominal_refactor_advisor.codemod_cli import (
    extract_method_operation,
    run_codemod,
)


def _load_module(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_extract_method_tail_return_repro_and_runtime(tmp_path: Path) -> None:
    """Extracts a tail-returning loop span (like LinuxProcessOperations.members_of_group) with free-var binding."""
    mod_path = tmp_path / "proc_ops.py"
    mod_path.write_text(
        """\
from __future__ import annotations


class ProcOps:
    def __init__(self, rows: list[tuple[int, int]]) -> None:
        self._rows = rows

    def members_of_group(self, pgid: int) -> tuple[int, ...]:
        if pgid <= 0:
            return ()
        members: list[int] = []
        for pid, grp in self._rows:
            if grp == pgid:
                members.append(pid)
        return tuple(members)
""",
        encoding="utf-8",
    )

    op = extract_method_operation(
        mod_path,
        "ProcOps",
        "members_of_group",
        11,
        15,
        "_collect_group_members",
    )
    outcome = run_codemod(op, paths=tmp_path, apply=True)
    assert outcome.applied

    updated = mod_path.read_text(encoding="utf-8")
    assert "return self._collect_group_members(pgid)" in updated
    assert "def _collect_group_members(self, pgid: int) -> tuple[int, ...]:" in updated

    mod = _load_module(mod_path, "test_extract_method_tail_mod")
    ops = mod.ProcOps([(10, 1), (11, 2), (12, 1)])
    assert ops.members_of_group(1) == (10, 12)
    assert ops.members_of_group(0) == ()


def test_extract_method_live_out_variables_and_annotations(tmp_path: Path) -> None:
    """Extracts a mid-method block computing live-out variables, preserving parameter annotations."""
    mod_path = tmp_path / "buffer_ops.py"
    mod_path.write_text(
        """\
from __future__ import annotations


class BufferOps:
    def compute(self, scale: int, items: list[int]) -> int:
        offset: int = 5
        total = 0
        for item in items:
            total += item * scale
        total += offset
        return total * 2
""",
        encoding="utf-8",
    )

    op = extract_method_operation(
        mod_path,
        "BufferOps",
        "compute",
        7,
        10,
        "_sum_scaled",
    )
    outcome = run_codemod(op, paths=tmp_path, apply=True)
    assert outcome.applied

    updated = mod_path.read_text(encoding="utf-8")
    assert "total = self._sum_scaled(items, scale, offset)" in updated
    assert "def _sum_scaled(self, items: list[int], scale: int, offset: int):" in updated
    assert "return total" in updated

    mod = _load_module(mod_path, "test_extract_method_live_out_mod")
    assert mod.BufferOps().compute(3, [1, 2, 3]) == 46


def test_extract_method_rejects_early_return_fallthrough(tmp_path: Path) -> None:
    """Rejects extracting a span with an early return when statements follow."""
    mod_path = tmp_path / "early_ret.py"
    mod_path.write_text(
        """\
from __future__ import annotations


def check(x: int) -> int:
    if x < 0:
        return 0
    return x + 1
""",
        encoding="utf-8",
    )

    op = extract_method_operation(mod_path, "", "check", 5, 6, "_guard")
    with pytest.raises(ValueError, match="early return"):
        run_codemod(op, paths=tmp_path, apply=False)


def test_extract_method_rejects_partial_statement_cut(tmp_path: Path) -> None:
    """Rejects a line range that cuts through the middle of a compound statement."""
    mod_path = tmp_path / "partial.py"
    mod_path.write_text(
        """\
from __future__ import annotations


def work(items: list[int]) -> int:
    total = 0
    for x in items:
        total += x
    return total
""",
        encoding="utf-8",
    )

    op = extract_method_operation(mod_path, "", "work", 5, 6, "_bad_cut")
    with pytest.raises(ValueError, match="cuts through statement"):
        run_codemod(op, paths=tmp_path, apply=False)
