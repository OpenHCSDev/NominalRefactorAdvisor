"""Tests for static `DeclaredFamily` -> companion `member_named` join tracing (93494)."""

from __future__ import annotations

import json
from pathlib import Path

from nominal_refactor_advisor.query import run_query_argv


def _write_companion_family_repo(root: Path, *, include_tasks_panel: bool) -> None:
    pkg = root / "app"
    qt = pkg / "qt"
    qt.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (qt / "__init__.py").write_text("", encoding="utf-8")

    (pkg / "declarations.py").write_text(
        """from __future__ import annotations
from abc import ABC
from typing import ClassVar


class DeclaredFamily:
    declared_name: ClassVar[str] = ""

    def __init_subclass__(cls, *, affix: str = "", **kwargs: object) -> None:
        super().__init_subclass__(**kwargs)


class ModuleMembers:
    @classmethod
    def member_named(cls, name: str):
        raise KeyError(name)


class ThreadSidebarPanel(DeclaredFamily, affix="SidebarPanel"):
    deferred_qt_module: ClassVar[str | None] = None

    @classmethod
    def qt_panel_module(cls) -> str:
        return cls.deferred_qt_module or f"{cls.declared_name}_panel"


class DmSidebarPanel(ThreadSidebarPanel, ABC):
    pass


class PlanSidebarPanel(ThreadSidebarPanel):
    pass


class CommsSidebarPanel(DmSidebarPanel):
    deferred_qt_module = "thread_comms_panel"


class TasksSidebarPanel(DmSidebarPanel):
    pass
""",
        encoding="utf-8",
    )

    (qt / "placement.py").write_text(
        """from __future__ import annotations
from functools import partial
from app.declarations import DeclaredFamily, ModuleMembers, ThreadSidebarPanel


class DeferredSidebarPanel(
    ModuleMembers,
    DeclaredFamily,
    affix="DeferredSidebarPanel",
    discovery_package="app.qt",
):
    @classmethod
    def build(cls, host: object) -> object:
        return host


class Layout:
    def register(self) -> list[object]:
        builders = []
        for panel_type in (ThreadSidebarPanel,):
            builders.append(
                partial(self._build_sidebar_panel, panel_type.qt_panel_module())
            )
        return builders

    def _build_sidebar_panel(self, module_name: str) -> object:
        return DeferredSidebarPanel.member_named(module_name).build(self)
""",
        encoding="utf-8",
    )

    (qt / "plan_panel.py").write_text(
        """from app.qt.placement import DeferredSidebarPanel


class PlanPanelDeferredSidebarPanel(DeferredSidebarPanel):
    pass
""",
        encoding="utf-8",
    )

    (qt / "thread_comms_panel.py").write_text(
        """from app.qt.placement import DeferredSidebarPanel


class ThreadCommsPanelDeferredSidebarPanel(DeferredSidebarPanel):
    pass
""",
        encoding="utf-8",
    )

    if include_tasks_panel:
        (qt / "tasks_panel.py").write_text(
            """from app.qt.placement import DeferredSidebarPanel


class TasksPanelDeferredSidebarPanel(DeferredSidebarPanel):
    pass
""",
            encoding="utf-8",
        )

    # Unrelated family using generic `declared_name` must NOT trigger false positives.
    (pkg / "unrelated.py").write_text(
        """from app.declarations import DeclaredFamily, ModuleMembers


class FlashTone(ModuleMembers, DeclaredFamily, affix="Tone"):
    pass


class InfoTone(FlashTone):
    pass


def lookup_tone(item: object) -> object:
    return FlashTone.member_named(item.declared_name)
""",
        encoding="utf-8",
    )


def test_mro_and_family_keys_report_missing_deferred_member(tmp_path: Path, capsys) -> None:
    _write_companion_family_repo(tmp_path, include_tasks_panel=False)

    # 1. `nra query mro TasksSidebarPanel` surfaces the missing companion member
    exit_code = run_query_argv(["mro", "TasksSidebarPanel", "--root", str(tmp_path)])
    assert exit_code == 0
    out = capsys.readouterr().out
    assert "companion family joins (1):" in out
    assert "via qt_panel_module() -> DeferredSidebarPanel.member_named" in out
    assert "[2/3 matched, 1 MISSING]" in out
    assert (
        "TasksSidebarPanel -> 'tasks_panel' -> MISSING in DeferredSidebarPanel "
        "(expected under app.qt.tasks_panel)"
    ) in out
    assert "FlashTone" not in out

    # 2. `nra query family-keys ThreadSidebarPanel --json` reports full family join payload
    exit_code = run_query_argv(
        ["family-keys", "ThreadSidebarPanel", "--root", str(tmp_path), "--json"]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    joins = payload["companion_family_joins"]
    assert len(joins) == 1
    join = joins[0]
    assert join["key_producer"] == "qt_panel_module"
    assert join["key_is_call"] is True
    assert join["target_family"].endswith("DeferredSidebarPanel")
    assert join["matched_count"] == 2
    assert join["missing_count"] == 1
    by_key = {entry["key"]: entry for entry in join["entries"]}
    assert by_key["thread_comms_panel"]["matched"] is True
    assert by_key["plan_panel"]["matched"] is True
    assert by_key["tasks_panel"]["matched"] is False
    assert by_key["tasks_panel"]["expected_module"] == "app.qt.tasks_panel"

    # 3. `nra query family-keys TasksSidebarPanel` resolves enclosing root and focuses member
    exit_code = run_query_argv(
        ["family-keys", "TasksSidebarPanel", "--root", str(tmp_path)]
    )
    assert exit_code == 0
    member_out = capsys.readouterr().out
    assert "FAMILY KEYS app.declarations.ThreadSidebarPanel" in member_out
    assert "TasksSidebarPanel -> 'tasks_panel' -> MISSING in DeferredSidebarPanel" in member_out
    assert "PlanSidebarPanel ->" not in member_out


def test_mro_and_family_keys_report_matched_deferred_member(tmp_path: Path, capsys) -> None:
    _write_companion_family_repo(tmp_path, include_tasks_panel=True)

    exit_code = run_query_argv(["mro", "TasksSidebarPanel", "--root", str(tmp_path), "--json"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    joins = payload["companion_family_joins"]
    assert len(joins) == 1
    assert joins[0]["matched_count"] == 3
    assert joins[0]["missing_count"] == 0
    tasks_entry = next(e for e in joins[0]["entries"] if e["key"] == "tasks_panel")
    assert tasks_entry["matched"] is True
    assert tasks_entry["target_fqn"].endswith("TasksPanelDeferredSidebarPanel")
