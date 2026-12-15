"""Regression tests for 70825 self-contradicting synthesized codemods."""
from __future__ import annotations

import ast
from types import SimpleNamespace

import pytest

from nominal_refactor_advisor.refactors.constant_subtype_answer import NeedsInput
from nominal_refactor_advisor.refactors.constant_subtype_answer import (
    _validate_pushed_receiver_attributes,
)
from nominal_refactor_advisor.refactors.dispatch_polymorphism import (
    LiteralDispatchFindingRecipeSynthesizer,
    _module_defers_annotations,
)
from nominal_refactor_advisor.refactors.repeated_literal_roster import (
    _covered_class_family_for_roster,
)


def _fake_class(
    symbol: str,
    qualname: str,
    *,
    simple_name: str,
    is_abstract: bool = False,
    declared_base_names: tuple[str, ...] = (),
    resolved_base_symbols: tuple[str, ...] = (),
    method_names: tuple[str, ...] = (),
    init_attribute_annotations: tuple[tuple[str, str], ...] = (),
) -> SimpleNamespace:
    return SimpleNamespace(
        symbol=symbol,
        qualname=qualname,
        simple_name=simple_name,
        is_abstract=is_abstract,
        base_references_are_complete=True,
        declared_base_names=declared_base_names,
        resolved_base_symbols=resolved_base_symbols,
        method_names=method_names,
        direct_member_declarations=(),
        body_declarations=(),
        init_attribute_annotations=init_attribute_annotations,
        init_attribute_calls=(),
    )


def test_validate_pushed_receiver_attributes_rejects_undeclared_member() -> None:
    """70825 #1: Pushing `self.future.set_result(None)` onto PendingDemand must be refused."""
    classes = {
        "m.PendingDemand": _fake_class(
            "m.PendingDemand",
            "PendingDemand",
            simple_name="PendingDemand",
            method_names=("cancel",),
        )
    }
    stmts = tuple(ast.parse("self.future.set_result(None)\n").body)
    with pytest.raises(NeedsInput, match="self.future"):
        _validate_pushed_receiver_attributes(classes, "m.PendingDemand", "self", stmts)


def test_validate_pushed_receiver_attributes_allows_declared_mro_member() -> None:
    classes = {
        "m.BaseDemand": _fake_class(
            "m.BaseDemand",
            "BaseDemand",
            simple_name="BaseDemand",
            init_attribute_annotations=(("future", "Future"),),
        ),
        "m.PendingDemand": _fake_class(
            "m.PendingDemand",
            "PendingDemand",
            simple_name="PendingDemand",
            declared_base_names=("BaseDemand",),
            resolved_base_symbols=("m.BaseDemand",),
        ),
    }
    stmts = tuple(ast.parse("self.future.set_result(None)\n").body)
    _validate_pushed_receiver_attributes(classes, "m.PendingDemand", "self", stmts)


def test_covered_class_family_for_roster_catches_latent_implementation_roster() -> None:
    """70825 #3: Hoisting ['LocalBus', 'HeldBus', 'HeldBus'] covers BusChoice subclasses."""
    classes = {
        "m.BusChoice": _fake_class(
            "m.BusChoice", "BusChoice", simple_name="BusChoice", is_abstract=True
        ),
        "m.LocalBus": _fake_class(
            "m.LocalBus",
            "LocalBus",
            simple_name="LocalBus",
            resolved_base_symbols=("m.BusChoice",),
        ),
        "m.HeldBus": _fake_class(
            "m.HeldBus",
            "HeldBus",
            simple_name="HeldBus",
            resolved_base_symbols=("m.BusChoice",),
        ),
    }
    index = SimpleNamespace(classes_by_symbol=classes)
    assert (
        _covered_class_family_for_roster(index, ("LocalBus", "HeldBus", "HeldBus"))
        == "BusChoice"
    )
    assert _covered_class_family_for_roster(index, ("alpha", "beta")) is None


def test_module_defers_annotations_and_single_site_synthesis_guard() -> None:
    """70825 #2: Future annotations defer self-refs, and single-site synthesis is rejected."""
    mod_with = ast.parse("from __future__ import annotations\nx = 1\n")
    mod_without = ast.parse("x = 1\n")
    assert _module_defers_annotations(mod_with) is True
    assert _module_defers_annotations(mod_without) is False

    synth = LiteralDispatchFindingRecipeSynthesizer()
    ev = synth.evaluate_recipe_for_finding(SimpleNamespace(), context=SimpleNamespace())
    assert type(ev).__name__ == "RejectedRecipeEvaluation"
    assert "single_site_family" in str(ev)
