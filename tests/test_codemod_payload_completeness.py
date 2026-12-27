"""Regression tests for complete codemod payload field declarations (`107776`)."""

from __future__ import annotations

import ast
def _to_native_payload(obj):
    return obj.to_payload() if hasattr(obj, 'to_payload') else asdict(obj)


from pathlib import Path

import nominal_refactor_advisor.codemod_cli  # noqa: F401
from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import (
    SourceRewritePlanItem,
    SourceRewriteTarget,
)
from dataclasses import asdict
from nominal_refactor_advisor.refactors.extract_method import ExtractMethodOperation
from nominal_refactor_advisor.refactors.extract_predicate import (
    ExtractPredicateOperation,
    ExtractPredicateToOwnerOperation,
)


def _concrete_plan_item_subclasses(
    root: type[object],
) -> list[type[SourceRewritePlanItem]]:
    found: set[type[object]] = set()
    stack: list[type[object]] = [root]
    while stack:
        current = stack.pop()
        for sub in current.__subclasses__():
            if sub not in found:
                found.add(sub)
                stack.append(sub)
    return sorted(
        (
            cls
            for cls in found
            if issubclass(cls, SourceRewritePlanItem)
            and cls.__module__.startswith("nominal_refactor_advisor.")
            and not cls.__name__.startswith("_")
            and not getattr(cls, "__abstractmethods__", None)
        ),
        key=lambda cls: (cls.__module__, cls.__qualname__),
    )


def test_all_concrete_source_rewrite_plan_items_have_complete_payload_bindings() -> None:
    """Every concrete production `SourceRewritePlanItem` subclass declares all fields for JSON."""
    subclasses = _concrete_plan_item_subclasses(SourceRewritePlanItem)
    assert subclasses
    failures: list[str] = []
    for cls in subclasses:
        try:
            cls.payload_bindings()
        except TypeError as exc:
            failures.append(f"{cls.__module__}.{cls.__qualname__}: {exc}")
    assert failures == []


def test_extract_method_json_preview_serializes_cleanly(tmp_path: Path) -> None:
    """`ExtractMethodOperation` supports `--json` serialization without TypeError (`107776`)."""
    mod = tmp_path / "planning.py"
    mod.write_text(
        '''from __future__ import annotations


class ArtifactGraph:
    def __init__(self, items: list[tuple[str, int]]) -> None:
        self.items = items

    def output_storage_keys(self) -> dict[str, int]:
        index: dict[str, int] = {}
        for name, value in self.items:
            index[name] = value
        return index
''',
        encoding="utf-8",
    )

    op = ExtractMethodOperation(
        target=SourceRewriteTarget(file_path=str(mod)),
        owner_qualname="ArtifactGraph",
        method_name="output_storage_keys",
        start_line=9,
        end_line=11,
        helper_name="_output_storage_key_index",
    )
    report = run_codemod((op,), paths=[tmp_path], apply=False)
    assert report.is_clean
    serialized = _to_native_payload(op)
    assert serialized["operation"] == "extract_method"
    assert serialized["helper_name"] == op.helper_name
    assert serialized["start_line"] == op.start_line
    assert serialized["end_line"] == op.end_line


def test_extract_predicate_operations_serialize_to_json_payload() -> None:
    """Both `ExtractPredicateOperation` and `ExtractPredicateToOwnerOperation` serialize cleanly."""
    expected_methods = ("first", "second")
    pred_op = ExtractPredicateOperation(
        target=SourceRewriteTarget(file_path="demo.py"),
        class_qualname="Demo",
        predicate_expr="self.count > 0",
        helper_name="_has_items",
        method_names=expected_methods,
    )
    pred_json = _to_native_payload(pred_op)
    assert pred_json["helper_name"] == pred_op.helper_name
    assert pred_json["method_names"] == expected_methods

    owner_op = ExtractPredicateToOwnerOperation(
        target=SourceRewriteTarget(file_path="demo.py"),
        owner_qualname="Demo",
        predicate_expr="item.count > 0",
        helper_name="has_items",
        receiver_name="item",
        consumer_symbols=("demo.use_item",),
        owner_file_path="demo.py",
    )
    owner_json = _to_native_payload(owner_op)
    assert owner_json["helper_name"] == "has_items"
    assert owner_json["consumer_symbols"] == ("demo.use_item",)
