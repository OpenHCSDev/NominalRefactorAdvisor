"""Regression tests for FastSlottedState unpickling on hybrid slotted+dict dataclasses."""

from __future__ import annotations

import pickle
from dataclasses import dataclass

from nominal_refactor_advisor.product_flow import (
    CompactAttributeTarget,
    CompactFlowPosition,
    CompactValueUse,
    OpaqueValueExpression,
)
from nominal_refactor_advisor.value_graph import FastSlottedState


@dataclass(frozen=True, slots=True)
class _SlottedBase(FastSlottedState):
    base_value: int


@dataclass(frozen=True)
class _HybridChild(_SlottedBase):
    child_name: str


@dataclass(frozen=True)
class _HybridGrandchild(_HybridChild):
    extra_flag: bool


@dataclass(frozen=True)
class _PureDictRecord(FastSlottedState):
    alpha: int
    beta: str


@dataclass(frozen=True, slots=True)
class _PureSlottedRecord(FastSlottedState):
    alpha: int
    beta: str


def test_compact_attribute_target_pickle_roundtrip() -> None:
    receiver_use = CompactValueUse(
        value=OpaqueValueExpression(),
        position=CompactFlowPosition(
            branch_path=(),
            statement_index=0,
            event_index=0,
            evaluation_path=(),
        ),
    )
    target = CompactAttributeTarget(
        receiver_use=receiver_use,
        attribute_name="payload",
    )
    restored = pickle.loads(pickle.dumps(target))
    assert restored == target
    assert restored.receiver_use == receiver_use
    assert restored.attribute_name == "payload"


def test_hybrid_slotted_base_with_dict_subclass_pickle_roundtrip() -> None:
    child = _HybridChild(base_value=42, child_name="alpha")
    restored_child = pickle.loads(pickle.dumps(child))
    assert restored_child == child
    assert restored_child.base_value == 42
    assert restored_child.child_name == "alpha"

    grandchild = _HybridGrandchild(base_value=99, child_name="beta", extra_flag=True)
    restored_grandchild = pickle.loads(pickle.dumps(grandchild))
    assert restored_grandchild == grandchild
    assert restored_grandchild.base_value == 99
    assert restored_grandchild.child_name == "beta"
    assert restored_grandchild.extra_flag is True


def test_pure_dict_and_pure_slotted_records_still_roundtrip() -> None:
    dict_record = _PureDictRecord(alpha=1, beta="two")
    assert pickle.loads(pickle.dumps(dict_record)) == dict_record

    slotted_record = _PureSlottedRecord(alpha=3, beta="four")
    assert pickle.loads(pickle.dumps(slotted_record)) == slotted_record
