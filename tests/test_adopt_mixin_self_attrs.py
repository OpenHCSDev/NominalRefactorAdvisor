from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.adopt_mixin import AdoptMixinOperation


def _simulate_adopt(
    tmp_path: Path,
    source: str,
    *,
    mixin_name: str,
    adopter_name: str,
    drop_members: tuple[str, ...] = (),
) -> dict[str, str]:
    module = tmp_path / "pkg" / "models.py"
    module.parent.mkdir(parents=True, exist_ok=True)
    (module.parent / "__init__.py").write_text("", encoding="utf-8")
    module.write_text(source, encoding="utf-8")
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): path.read_text(encoding="utf-8") for path in sorted(tmp_path.rglob("*.py"))})
    op = AdoptMixinOperation(
        target=SourceRewriteTarget(file_path=str(module), qualname=mixin_name),
        adopters=(SourceRewriteTarget(file_path=str(module), qualname=adopter_name),),
        drop_members=drop_members,
    )
    recipe = RefactorRecipe(recipe_id="test-adopt").with_operation(op)
    result = recipe.simulate(snapshot)
    result.preflight_report.require_clean()
    return dict(result.simulation.rewritten_sources)


def test_adopt_mixin_drop_method_refuses_missing_self_attr(tmp_path: Path) -> None:
    source = """from dataclasses import dataclass


class PathDescribableMixin:
    def describe(self) -> str:
        return str(self.path)


@dataclass
class MicroBatchWidths:
    text: int
    image: int

    def describe(self) -> str:
        return f"text={self.text}, image={self.image}"
"""
    with pytest.raises(Exception) as exc_info:
        _simulate_adopt(
            tmp_path,
            source,
            mixin_name="PathDescribableMixin",
            adopter_name="MicroBatchWidths",
            drop_members=("describe",),
        )
    message = str(exc_info.value)
    assert "self.path" in message
    assert "PathDescribableMixin.describe" in message


def test_adopt_mixin_drop_method_allows_declared_dataclass_field(tmp_path: Path) -> None:
    source = """from dataclasses import dataclass
from pathlib import Path


class PathDescribableMixin:
    def describe(self) -> str:
        return str(self.path)


@dataclass
class ArtifactRecord:
    path: Path
    size: int

    def describe(self) -> str:
        return str(self.path)
"""
    rewritten = _simulate_adopt(
        tmp_path,
        source,
        mixin_name="PathDescribableMixin",
        adopter_name="ArtifactRecord",
        drop_members=("describe",),
    )
    updated = next(iter(rewritten.values()))
    assert "class ArtifactRecord(PathDescribableMixin):" in updated
    assert "def describe(self) -> str:\n        return str(self.path)\n" in updated


def test_adopt_mixin_allows_init_assigned_and_property_attrs(tmp_path: Path) -> None:
    source = """class PathDescribableMixin:
    def describe(self) -> str:
        return f"{self.path}:{self.label}"


class InitAssigned:
    def __init__(self, path: str) -> None:
        self.path = path

    @property
    def label(self) -> str:
        return "ok"

    def describe(self) -> str:
        return f"{self.path}:{self.label}"
"""
    rewritten = _simulate_adopt(
        tmp_path,
        source,
        mixin_name="PathDescribableMixin",
        adopter_name="InitAssigned",
        drop_members=("describe",),
    )
    updated = next(iter(rewritten.values()))
    assert "class InitAssigned(PathDescribableMixin):" in updated


def test_adopt_mixin_refuses_newly_offered_method_missing_self_attr(tmp_path: Path) -> None:
    source = """class SummaryMixin:
    def summary(self) -> str:
        return str(self.missing_field)


class PlainWidget:
    name: str
"""
    with pytest.raises(Exception) as exc_info:
        _simulate_adopt(
            tmp_path,
            source,
            mixin_name="SummaryMixin",
            adopter_name="PlainWidget",
        )
    assert "self.missing_field" in str(exc_info.value)


def test_adopt_mixin_allows_hasattr_guarded_and_dynamic_getattr(tmp_path: Path) -> None:
    source = """class GuardedMixin:
    def describe(self) -> str:
        if hasattr(self, "optional_note"):
            return str(self.optional_note)
        return "none"


class DynamicBag:
    def __getattr__(self, name: str) -> str:
        return name


class PlainTarget:
    value: int
"""
    rewritten = _simulate_adopt(
        tmp_path,
        source,
        mixin_name="GuardedMixin",
        adopter_name="PlainTarget",
    )
    assert "class PlainTarget(GuardedMixin):" in next(iter(rewritten.values()))


def test_adopt_mixin_does_not_count_attrs_only_assigned_in_dropped_method(tmp_path: Path) -> None:
    source = """class ReaderMixin:
    def read_token(self) -> str:
        return str(self.legacy_token)


class LegacyConsumer:
    def read_token(self) -> str:
        self.legacy_token = "x"
        return self.legacy_token
"""
    with pytest.raises(Exception) as exc_info:
        _simulate_adopt(
            tmp_path,
            source,
            mixin_name="ReaderMixin",
            adopter_name="LegacyConsumer",
            drop_members=("read_token",),
        )
    assert "self.legacy_token" in str(exc_info.value)
