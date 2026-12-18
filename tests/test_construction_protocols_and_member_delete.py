from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.construction_protocols import construction_protocols
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.refactors.member_delete import DeleteClassMemberOperation
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget


def _index_repo(tmp_path: Path, files: dict[str, str]) -> RepositoryQueryIndex:
    for rel, content in files.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return RepositoryQueryIndex.from_inputs(tmp_path)


def test_construction_protocols_detects_straight_line_skip(tmp_path: Path) -> None:
    index = _index_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/svc.py": (
                "class Service:\n"
                "    def configure(self, mode: str) -> None:\n"
                "        self.mode = mode\n"
                "    def serve(self) -> None:\n"
                "        pass\n"
                "\n"
                "def a() -> None:\n"
                "    svc = Service()\n"
                "    svc.configure('prod')\n"
                "    svc.serve()\n"
                "\n"
                "def b() -> None:\n"
                "    svc = Service()\n"
                "    svc.configure('dev')\n"
                "    svc.serve()\n"
                "\n"
                "def c() -> None:\n"
                "    svc = Service()\n"
                "    svc.serve()\n"
            ),
        },
    )
    rows = construction_protocols(index)
    assert len(rows) == 1
    assert rows[0].short == "Service"
    assert rows[0].method == "configure"
    assert len(rows[0].following) == 2
    assert len(rows[0].skipping) == 1


def test_construction_protocols_suppresses_callback_deferred_calls(tmp_path: Path) -> None:
    """Reproduces Descent.begin: calls inside nested step callbacks are not post-construction skips."""
    index = _index_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/descent.py": (
                "class Descent:\n"
                "    def begin(self, step: int) -> float:\n"
                "        return float(step)\n"
                "\n"
                "def fit_bare_a() -> None:\n"
                "    descent = Descent()\n"
                "    def _step(s: int) -> None:\n"
                "        descent.begin(s)\n"
                "    _step(1)\n"
                "\n"
                "def fit_bare_b() -> None:\n"
                "    descent = Descent()\n"
                "    def _step(s: int) -> None:\n"
                "        descent.begin(s)\n"
                "    _step(2)\n"
                "\n"
                "def fit_assigned_a() -> None:\n"
                "    descent = Descent()\n"
                "    def _step(s: int) -> float:\n"
                "        lr = descent.begin(s)\n"
                "        return lr\n"
                "    _step(3)\n"
                "\n"
                "def fit_assigned_b() -> None:\n"
                "    descent = Descent()\n"
                "    def _step(s: int) -> float:\n"
                "        rate = descent.begin(s)\n"
                "        return rate\n"
                "    _step(4)\n"
            ),
        },
    )
    assert construction_protocols(index) == []


def test_construction_protocols_suppresses_loop_deferred_and_value_returning_calls(
    tmp_path: Path,
) -> None:
    """Reproduces DeviceTrainingLoop.run_on_device and per-step loop calls."""
    index = _index_repo(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/loops.py": (
                "from contextlib import nullcontext\n"
                "\n"
                "class DeviceTrainingLoop:\n"
                "    def run_on_device(self) -> list[int]:\n"
                "        return [1]\n"
                "\n"
                "def caller_a() -> None:\n"
                "    loop = DeviceTrainingLoop()\n"
                "    loop.run_on_device()\n"
                "\n"
                "def caller_b() -> None:\n"
                "    loop = DeviceTrainingLoop()\n"
                "    loop.run_on_device()\n"
                "\n"
                "def caller_nested_return() -> list[int]:\n"
                "    loop = DeviceTrainingLoop()\n"
                "    with nullcontext():\n"
                "        try:\n"
                "            return loop.run_on_device()\n"
                "        finally:\n"
                "            pass\n"
                "\n"
                "class Stepper:\n"
                "    def step(self, i: int) -> None:\n"
                "        pass\n"
                "    def finish(self) -> None:\n"
                "        pass\n"
                "\n"
                "def straight_a() -> None:\n"
                "    s = Stepper()\n"
                "    s.step(0)\n"
                "\n"
                "def straight_b() -> None:\n"
                "    s = Stepper()\n"
                "    s.step(1)\n"
                "\n"
                "def looped() -> None:\n"
                "    s = Stepper()\n"
                "    for i in range(3):\n"
                "        s.step(i)\n"
                "\n"
                "def other() -> None:\n"
                "    s = Stepper()\n"
                "    s.finish()\n"
            ),
        },
    )
    assert construction_protocols(index) == []


def test_delete_member_separates_proven_family_reads_from_unresolved_receivers(
    tmp_path: Path,
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod = tmp_path / "pkg" / "policy.py"
    mod.write_text(
        "from typing import Any\n"
        "\n"
        "class WindowPackingPolicy:\n"
        "    @classmethod\n"
        "    def build(cls) -> 'WindowPackingPolicy':\n"
        "        return cls()\n"
        "\n"
        "    @classmethod\n"
        "    def from_default(cls) -> 'WindowPackingPolicy':\n"
        "        return cls.build()\n"
        "\n"
        "def unrelated_untyped(other: Any) -> object:\n"
        "    return other.build()\n",
        encoding="utf-8",
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {str(f): f.read_text(encoding="utf-8") for f in tmp_path.rglob("*.py")},
        analysis_roots=(tmp_path,),
    )
    op = DeleteClassMemberOperation(
        target=SourceRewriteTarget.for_symbol(str(mod), "WindowPackingPolicy"),
        member_name="build",
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    message = str(exc_info.value)
    assert "1 proven on the family, 1 unresolved same-name receiver(s)" in message
    assert "proven family reads (1):" in message
    assert "unresolved same-name receivers (1):" in message
    assert "cls.build" in message
    assert "other.build" in message


def test_delete_member_reports_zero_proven_when_only_unresolved_remain(
    tmp_path: Path,
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    mod = tmp_path / "pkg" / "policy.py"
    mod.write_text(
        "from typing import Any\n"
        "\n"
        "class WindowPackingPolicy:\n"
        "    @classmethod\n"
        "    def build(cls) -> 'WindowPackingPolicy':\n"
        "        return cls()\n"
        "\n"
        "def unrelated_untyped(other: Any) -> object:\n"
        "    return other.build()\n",
        encoding="utf-8",
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping(
        {str(f): f.read_text(encoding="utf-8") for f in tmp_path.rglob("*.py")},
        analysis_roots=(tmp_path,),
    )
    op = DeleteClassMemberOperation(
        target=SourceRewriteTarget.for_symbol(str(mod), "WindowPackingPolicy"),
        member_name="build",
    )
    with pytest.raises(NeedsInput) as exc_info:
        op.source_edits_from_snapshot(snapshot)
    message = str(exc_info.value)
    assert "0 proven family reads remain, 1 unresolved same-name receiver(s) remain:" in message
    assert "other.build" in message
