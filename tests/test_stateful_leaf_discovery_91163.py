"""Regression tests for #nra 91163 stateful-leaf & fast-only DTO-overlap leverage discovery."""

from __future__ import annotations

import ast
import json
import pytest
from pathlib import Path

from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import _find_stateful_leaf_enum_collapses
from nominal_refactor_advisor.refactors.classitis_codemods import (
    partition_stateful_thin_leaf_candidates_ast,
)


def _class_node(source: str, name: str) -> ast.ClassDef:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return node
    raise AssertionError(f"Class {name} not found")


def test_partition_mixed_family_and_trivial_tag_methods() -> None:
    src = """
from dataclasses import dataclass
from typing import ClassVar

@dataclass(frozen=True)
class Event:
    timestamp: int

@dataclass(frozen=True)
class Created(Event):
    TAG: ClassVar[str] = "created"
    actor: str

    @property
    def kind(self) -> str:
        return "created"

@dataclass(frozen=True)
class Deleted(Event):
    TAG: ClassVar[str] = "deleted"
    reason: str

    def tag_name(self) -> str:
        return "deleted"

@dataclass(frozen=True)
class RichCustom(Event):
    payload: str

    def format_report(self) -> str:
        return f"rich:{self.payload}:{self.timestamp}"
"""
    base_node = _class_node(src, "Event")
    leaves = [
        (_class_node(src, "Created"), src),
        (_class_node(src, "Deleted"), src),
        (_class_node(src, "RichCustom"), src),
    ]
    indices, has_trivial = partition_stateful_thin_leaf_candidates_ast(base_node, src, leaves)
    assert indices == (0, 1)
    assert has_trivial is True


def test_leverage_surfaces_mixed_declared_family_and_ancestor_subclasses_scoping(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "models.py").write_text(
        """
from dataclasses import dataclass
from typing import ClassVar
from nominal_refactor_advisor.declared_family import DeclaredFamily

class RootCodec:
    @classmethod
    def all_codecs(cls):
        return cls.__subclasses__()

@dataclass(frozen=True)
class ActionFamily(DeclaredFamily):
    order_id: str

@dataclass(frozen=True)
class ApproveAction(ActionFamily):
    KIND: ClassVar[str] = "approve"
    reviewer: str

    @property
    def verb(self) -> str:
        return "approve"

@dataclass(frozen=True)
class RejectAction(ActionFamily):
    KIND: ClassVar[str] = "reject"
    reason: str

    @property
    def verb(self) -> str:
        return "reject"

@dataclass(frozen=True)
class EscalateAction(ActionFamily):
    target: str

    def render_summary(self) -> str:
        return f"{self.order_id}->{self.target}"

def inspect_actions():
    return ActionFamily.members()

@dataclass(frozen=True)
class PacketBase(RootCodec):
    seq: int

@dataclass(frozen=True)
class AckPacket(PacketBase):
    code: int

@dataclass(frozen=True)
class NackPacket(PacketBase):
    error: str
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(pkg)
    rows = _find_stateful_leaf_enum_collapses(index, (), ())
    by_name = {row.local_qualname: row for row in rows}

    assert "ActionFamily" in by_name
    action_row = by_name["ActionFamily"]
    assert action_row.subclass_count == 2
    assert action_row.total_subclass_count == 3
    assert action_row.executable is False
    assert action_row.chain_step() == ()

    assert "PacketBase" in by_name
    packet_row = by_name["PacketBase"]
    assert packet_row.subclass_count == 2
    assert packet_row.total_subclass_count == 2
    assert packet_row.executable is True

    assert "RootCodec" not in by_name


def test_sibling_fqn_filter_excludes_only_matched_leaf_not_short_name_collision(
    tmp_path: Path,
) -> None:
    main_pkg = tmp_path / "main_pkg"
    sib_pkg = tmp_path / "sib_pkg"
    main_pkg.mkdir()
    sib_pkg.mkdir()
    (main_pkg / "__init__.py").write_text("", encoding="utf-8")
    (sib_pkg / "__init__.py").write_text("", encoding="utf-8")

    (main_pkg / "events.py").write_text(
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class JobEvent:
    job_id: str

@dataclass(frozen=True)
class Started(JobEvent):
    worker: str

@dataclass(frozen=True)
class Completed(JobEvent):
    duration_ms: int

@dataclass(frozen=True)
class Failed(JobEvent):
    error: str
""",
        encoding="utf-8",
    )
    (sib_pkg / "other.py").write_text(
        """
class Completed:
    pass
""",
        encoding="utf-8",
    )
    (sib_pkg / "consumer.py").write_text(
        """
from main_pkg.events import Started
from sib_pkg.other import Completed

def use_both():
    return (Started, Completed)
""",
        encoding="utf-8",
    )

    main_index = RepositoryQueryIndex.load(main_pkg)
    sib_index = RepositoryQueryIndex.load(sib_pkg)
    rows = _find_stateful_leaf_enum_collapses(main_index, (), (sib_index,))
    by_name = {row.local_qualname: row for row in rows}

    assert "JobEvent" in by_name
    job_row = by_name["JobEvent"]
    # Started is excluded by qualified FQN; Completed (short-name collision only) + Failed remain!
    assert job_row.subclass_count == 2
    assert job_row.total_subclass_count == 3
    assert job_row.executable is False


def test_fast_only_leverage_surfaces_dto_overlaps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    pkg = tmp_path / "dto_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "records.py").write_text(
        """
from dataclasses import dataclass

@dataclass(frozen=True)
class OrderDraft:
    order_id: str
    owner: str
    title: str
    priority: int
    status: str

@dataclass(frozen=True)
class OrderSnapshot:
    order_id: str
    owner: str
    title: str
    priority: int
    status: str
    archived_at: str = ""
""",
        encoding="utf-8",
    )

    rc = run_query_argv(["leverage", str(pkg), "--fast-only", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["mode"] == "fast"
    assert len(payload["dto_overlaps"]) >= 1
    titles = [item["title"] for item in payload["collapse_targets"] if item["kind"] == "dto_overlap"]
    assert any("OrderDraft" in title and "OrderSnapshot" in title for title in titles)
