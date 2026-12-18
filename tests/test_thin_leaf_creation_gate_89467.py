from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.diff_base import ThinLeafCreation
from nominal_refactor_advisor.diff_compression_gate import ChangedCodeSizeDelta
from nominal_refactor_advisor.models import SourceLocation


def _parsed(tmp_path: Path, rel: str, source: str) -> ParsedModule:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path=path,
        module_name=rel.removesuffix(".py").replace("/", "."),
        module=ast.parse(source),
        source=source,
    )


def _delta(added_classes: tuple[tuple[str, str, int], ...], class_delta: int = 1) -> ChangedCodeSizeDelta:
    return ChangedCodeSizeDelta(
        loc_delta=5,
        ast_node_delta=20,
        class_delta=class_delta,
        added_classes=added_classes,
    )


def test_flags_new_thin_subclass_in_dense_family_89467(tmp_path: Path) -> None:
    src = """
from dataclasses import dataclass

class WireModel:
    pass

@dataclass(frozen=True)
class PingModel(WireModel):
    ts: int

@dataclass(frozen=True)
class PongModel(WireModel):
    ts: int

@dataclass(frozen=True)
class AckModel(WireModel):
    seq: int

@dataclass(frozen=True)
class NackModel(WireModel):
    reason: str

@dataclass(frozen=True)
class RetryModel(WireModel):
    attempt: int
"""
    mod = _parsed(tmp_path, "pkg/wire.py", src)
    records = _delta((("pkg/wire.py", "RetryModel", 24),), class_delta=1).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert len(records) == 1
    rec = records[0]
    assert rec.symbol == "RetryModel"
    assert rec.family_owner == "WireModel"
    assert rec.family_kind == "dense_subclass_family"
    assert rec.existing_sibling_count == 4
    assert rec.thin_sibling_count == 4
    assert rec.data_field_count == 1
    finding = ThinLeafCreation(
        location=SourceLocation(rec.rel_path, rec.line, rec.symbol),
        record=rec,
    ).finding()
    assert finding.detector_id == "thin_leaf_creation"
    assert "RetryModel" in finding.summary
    assert "WireModel" in finding.summary


def test_flags_new_thin_dataclass_in_dense_module_89467(tmp_path: Path) -> None:
    src = """
from dataclasses import dataclass

@dataclass(frozen=True)
class OrderA:
    id: str

@dataclass(frozen=True)
class OrderB:
    id: str

@dataclass(frozen=True)
class OrderC:
    id: str

@dataclass(frozen=True)
class OrderD:
    id: str

@dataclass(frozen=True)
class OrderE:
    id: str

@dataclass(frozen=True)
class OrderF:
    id: str

@dataclass(frozen=True)
class OrderG:
    id: str
"""
    mod = _parsed(tmp_path, "pkg/orders.py", src)
    records = _delta((("pkg/orders.py", "OrderG", 28),), class_delta=1).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert len(records) == 1
    assert records[0].symbol == "OrderG"
    assert records[0].family_kind == "dense_module_dataclass_family"
    assert records[0].existing_sibling_count == 6


def test_skips_small_family_behavioral_subclass_and_net_shrinking_refactor_89467(tmp_path: Path) -> None:
    src = """
from dataclasses import dataclass
from enum import Enum

class GoalState:
    pass

@dataclass(frozen=True)
class ActiveGoal(GoalState):
    started_at: int

@dataclass(frozen=True)
class PausedGoal(GoalState):
    paused_at: int

@dataclass(frozen=True)
class DoneGoal(GoalState):
    finished_at: int

class WireModel:
    pass

class W1(WireModel):
    pass

class W2(WireModel):
    pass

class W3(WireModel):
    pass

class W4(WireModel):
    pass

class BehavioralWire(WireModel):
    def encode(self, payload: bytes) -> bytes:
        header = len(payload).to_bytes(4, "big")
        return header + payload

class WireKind(Enum):
    PING = "ping"
"""
    mod = _parsed(tmp_path, "pkg/states.py", src)
    records = _delta(
        (
            ("pkg/states.py", "DoneGoal", 17),
            ("pkg/states.py", "BehavioralWire", 36),
            ("pkg/states.py", "WireKind", 41),
        ),
        class_delta=3,
    ).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod,),
    )
    assert records == ()

    src_dense = src + "\nclass W5(WireModel):\n    pass\n"
    mod_dense = _parsed(tmp_path, "pkg/states_shrink.py", src_dense)
    records_shrink = _delta((("pkg/states_shrink.py", "W5", 45),), class_delta=0).detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(mod_dense,),
    )
    assert records_shrink == ()
