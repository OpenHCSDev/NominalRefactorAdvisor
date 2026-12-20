"""Regression and parity tests for Lane B Slice 8 (native_compilation + product_flow)."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

from nominal_refactor_advisor import native_compilation as nc
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.product_flow import (
    BareCallTargetReference,
    CompactProductFlowModuleProjectionFamily,
    CurrentClassMethodReference,
    QualifiedCallTargetReference,
)


def _parsed(source: str, name: str = "sample_mod") -> ParsedModule:
    return ParsedModule(
        path=Path(f"{name}.py"),
        module_name=name,
        module=ast.parse(source),
        source=source,
    )


def _complex_control_flow_sample(items: list[int]) -> int:
    total = 0
    for idx, value in enumerate(items):
        if value < 0:
            continue
        try:
            match value:
                case 0:
                    total += 1
                case 1 | 2:
                    total += idx
                case _:
                    while value > 10:
                        value -= 3
                    total += value
        except ValueError:
            total -= 1
        finally:
            total += 0
    return total


def test_fast_findlabels_matches_dis_findlabels_on_complex_control_flow() -> None:
    raw = _complex_control_flow_sample.__code__.co_code
    assert nc._fast_findlabels(raw) == set(nc._DIS_FINDLABELS(raw))


def test_lazy_declaration_observation_matches_eager_with_annotated_and_decorated_defs() -> None:
    source = """
def deco(fn):
    return fn

def plain(x: int) -> int:
    return x + 1

@deco
def decorated(y: str) -> str:
    return y.strip()

class Widget:
    def method(self, value: int) -> int:
        return plain(value)

    @classmethod
    def build(cls) -> "Widget":
        return cls()
"""
    m_lazy = _parsed(source, "annotated_mod")
    proj_lazy = m_lazy.native_compilation.project_declarations()

    orig_store: Any = nc.NativeDeclarationObservation._observe_installation_store
    orig_step: Any = nc.NativeDeclarationObservation._observe_non_store_instruction
    eager_store: Any = nc.NativeScopeObservation._observe_installation_store
    eager_step: Any = nc.NativeScopeObservation._observe_non_store_instruction
    try:
        nc.NativeDeclarationObservation._observe_installation_store = eager_store  # type: ignore[method-assign]
        nc.NativeDeclarationObservation._observe_non_store_instruction = eager_step  # type: ignore[method-assign]
        m_eager = _parsed(source, "annotated_mod")
        proj_eager = m_eager.native_compilation.project_declarations()
    finally:
        nc.NativeDeclarationObservation._observe_installation_store = orig_store  # type: ignore[method-assign]
        nc.NativeDeclarationObservation._observe_non_store_instruction = orig_step  # type: ignore[method-assign]

    assert proj_lazy == proj_eager


def test_product_flow_call_target_and_declaration_suite_parity() -> None:
    source = """
class Service:
    def helper(self, x: int) -> int:
        return x * 2

    def run(self, items: list[int]) -> int:
        total = 0
        if items:
            def nested(v: int) -> int:
                return v + 1
            for item in items:
                total += self.helper(nested(item))
        return abs(total)
"""
    mod = _parsed(source, "service_mod")
    proj = CompactProductFlowModuleProjectionFamily().collect(mod)[0]
    targets = {
        call.target
        for scope in proj.flows
        for call in scope.calls
    }
    assert any(
        isinstance(t, CurrentClassMethodReference) and t.method_name == "helper"
        for t in targets
    )
    assert any(
        isinstance(t, BareCallTargetReference) and t.function_name == "nested"
        for t in targets
    )
    assert any(
        isinstance(t, BareCallTargetReference) and t.function_name == "abs"
        for t in targets
    )
    assert any(scope.owner.qualname.endswith("nested") for scope in proj.flows)


def test_product_flow_qualified_call_target_fast_path() -> None:
    source = """
import math

def compute(x: float) -> float:
    return math.sqrt(x)
"""
    mod = _parsed(source, "qual_mod")
    proj = CompactProductFlowModuleProjectionFamily().collect(mod)[0]
    targets = {
        call.target
        for scope in proj.flows
        for call in scope.calls
    }
    assert any(
        isinstance(t, QualifiedCallTargetReference)
        and t.reference.root_name == "math"
        and t.reference.attribute_path == ("sqrt",)
        for t in targets
    )
