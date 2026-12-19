"""Regression tests for PEP 258 attribute-docstring preservation in `collapse_mixin` (`97939`)."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.collapse_mixin import (
    CollapseSingleConsumerMixinOperation,
)


def _class_body_field_docstrings(source: str, class_name: str) -> tuple[dict[str, str], list[str]]:
    """Return `(field_name -> adjacent PEP 258 docstring, orphan string literals after methods)`."""
    tree = ast.parse(source)
    cls_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    field_docs: dict[str, str] = {}
    orphan_after_methods: list[str] = []
    seen_method = False
    body = cls_node.body
    for idx, stmt in enumerate(body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            seen_method = True
            continue
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and idx + 1 < len(body)
        ):
            nxt = body[idx + 1]
            if (
                isinstance(nxt, ast.Expr)
                and isinstance(nxt.value, ast.Constant)
                and isinstance(nxt.value.value, str)
            ):
                field_docs[stmt.target.id] = nxt.value.value
        elif (
            seen_method
            and isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            orphan_after_methods.append(stmt.value.value)
    return field_docs, orphan_after_methods


def test_collapse_mixin_preserves_pep258_attribute_docstrings_adjacent_to_fields(
    tmp_path: Path,
) -> None:
    """Inlining a mixin keeps PEP 258 field docstrings attached to their fields, not after methods."""
    mod = tmp_path / "bindings.py"
    mod.write_text(
        '''from dataclasses import dataclass


@dataclass(frozen=True)
class SourceBindingDeclarationsMixin:
    """Reusable source-binding field declarations."""

    source_filters: tuple[str, ...] = ()
    """Filters limiting the source universe."""

    image_plane_sources: tuple[str, ...] = ()
    """Exact image-plane source records."""

    def count_filters(self) -> int:
        return len(self.source_filters)


@dataclass(frozen=True)
class SourceBindingsConfig(SourceBindingDeclarationsMixin):
    """Concrete source bindings configuration."""

    extra: str = ""
    """Extra configuration note."""

    def summary(self) -> str:
        return f"{self.extra}:{self.count_filters()}"
''',
        encoding="utf-8",
    )

    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(
            file_path=str(mod),
            qualname="SourceBindingDeclarationsMixin",
        ),
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    updated = mod.read_text(encoding="utf-8")
    field_docs, orphans = _class_body_field_docstrings(updated, "SourceBindingsConfig")
    assert orphans == []
    assert field_docs == {
        "source_filters": "Filters limiting the source universe.",
        "image_plane_sources": "Exact image-plane source records.",
        "extra": "Extra configuration note.",
    }


def test_collapse_mixin_overridden_field_does_not_strand_mixin_or_owner_docstring(
    tmp_path: Path,
) -> None:
    """When owner overrides a mixin dataclass field, owner's docstring stays with the hoisted field."""
    mod = tmp_path / "override_bindings.py"
    mod.write_text(
        '''from dataclasses import dataclass


@dataclass(frozen=True)
class BaseFieldsMixin:
    """Base fields."""

    alpha: int = 1
    """Mixin alpha doc."""

    beta: int = 2
    """Mixin beta doc."""


@dataclass(frozen=True)
class ConcreteConfig(BaseFieldsMixin):
    """Concrete config overriding alpha."""

    alpha: int = 10
    """Owner alpha doc."""

    def total(self) -> int:
        return self.alpha + self.beta
''',
        encoding="utf-8",
    )

    op = CollapseSingleConsumerMixinOperation(
        target=SourceRewriteTarget(
            file_path=str(mod),
            qualname="BaseFieldsMixin",
        ),
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    updated = mod.read_text(encoding="utf-8")
    field_docs, orphans = _class_body_field_docstrings(updated, "ConcreteConfig")
    assert orphans == []
    assert "Mixin alpha doc." not in updated
    assert field_docs == {
        "alpha": "Owner alpha doc.",
        "beta": "Mixin beta doc.",
    }
