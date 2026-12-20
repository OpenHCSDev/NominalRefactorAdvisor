"""Regression tests for Track F Slice 7: slotted high-cardinality compilation/binding/flow dataclasses."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.call_binding import (
    DefaultedUnannotatedParameter,
    UndefaultedAnnotatedParameter,
    UndefaultedUnannotatedParameter,
)
from nominal_refactor_advisor.lexical_bindings import (
    FromImportDeclaration,
    ImportAlias,
    ImportedNameOrigin,
    ImportFromModuleName,
)
from nominal_refactor_advisor.native_compilation import (
    NativeBindingTransfer,
    NativeCaptureSite,
    NativeConstantValue,
    NativeFunctionAttributeValue,
    NativeFunctionValue,
    NativeTypedValue,
)
from nominal_refactor_advisor.product_flow import (
    CompactDefinitionTarget,
    CompactImportTarget,
    CompactProductFlowModuleProjectionFamily,
)


def _has_instance_dict(cls: type[object]) -> bool:
    return any("__dict__" in base.__dict__ for base in cls.__mro__)


def test_high_cardinality_dataclasses_omit_instance_dict() -> None:
    slotted_types: tuple[type[object], ...] = (
        NativeFunctionValue,
        NativeTypedValue,
        NativeBindingTransfer,
        NativeCaptureSite,
        NativeConstantValue,
        NativeFunctionAttributeValue,
        UndefaultedAnnotatedParameter,
        UndefaultedUnannotatedParameter,
        DefaultedUnannotatedParameter,
        ImportedNameOrigin,
        ImportAlias,
        FromImportDeclaration,
        ImportFromModuleName,
        CompactImportTarget,
        CompactDefinitionTarget,
    )
    for cls in slotted_types:
        assert not _has_instance_dict(cls), f"{cls.__module__}.{cls.__qualname__} still allocates __dict__"


def test_slotted_compilation_and_product_flow_round_trip() -> None:
    source = """
from math import sqrt as root

def compute(x: float, scale=2.0) -> float:
    return root(x) * scale
"""
    mod = ParsedModule(
        path=Path("sample_slotted.py"),
        module_name="sample_slotted",
        module=ast.parse(source),
        source=source,
    )
    proj = CompactProductFlowModuleProjectionFamily().collect(mod)[0]
    assert len(proj.flows) >= 1
    assert mod.native_compilation.project_declarations() is not None
