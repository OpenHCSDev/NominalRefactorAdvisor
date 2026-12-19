from __future__ import annotations

import pickle

from nominal_refactor_advisor.resident_store import ResidentRepoStore
from nominal_refactor_advisor.product_flow import (
    BareCallTargetReference,
    CompactBindingTarget,
    CompactFlowPosition,
    QualifiedCallTargetReference,
)
from nominal_refactor_advisor.value_expression import LexicalValueReference


def test_product_flow_flyweights_intern_on_construct_and_unpickle() -> None:
    ResidentRepoStore.trim_post_job()

    pos_a = CompactFlowPosition((), 3, 1)
    pos_b = CompactFlowPosition((), 3, 1)
    assert pos_a is pos_b
    assert pickle.loads(pickle.dumps(pos_a)) is pos_a

    bare_a = BareCallTargetReference("len")
    bare_b = BareCallTargetReference("len")
    assert bare_a is bare_b
    assert pickle.loads(pickle.dumps(bare_a)) is bare_a

    lex_a = LexicalValueReference("self", ("items",))
    lex_b = LexicalValueReference("self", ("items",))
    assert lex_a is lex_b
    assert pickle.loads(pickle.dumps(lex_a)) is lex_a

    qual_a = QualifiedCallTargetReference(lex_a)
    qual_b = QualifiedCallTargetReference(lex_b)
    assert qual_a is qual_b
    assert pickle.loads(pickle.dumps(qual_a)) is qual_a

    bind_a = CompactBindingTarget("result")
    bind_b = CompactBindingTarget("result")
    assert bind_a is bind_b
    assert pickle.loads(pickle.dumps(bind_a)) is bind_a


def test_product_flow_flyweights_are_shed_by_post_job_trim() -> None:
    pos_before = CompactFlowPosition((), 7, 2)
    ResidentRepoStore.trim_post_job()
    pos_after = CompactFlowPosition((), 7, 2)
    assert pos_before == pos_after
    assert pos_before is not pos_after
