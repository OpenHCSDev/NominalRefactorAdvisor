from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import (
    ExtractMixinCodemodVerb,
    KwargifyCallersCodemodVerb,
)
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation


def _write_pkg(tmp_path: Path, files: dict[str, str]) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    for rel, content in files.items():
        path = pkg / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


def test_kwargify_callers_verb_rewrites_positional_and_receiver_constructions(
    tmp_path: Path,
) -> None:
    _write_pkg(
        tmp_path,
        {
            "models.py": """from dataclasses import dataclass


@dataclass(frozen=True)
class Alpha:
    item_id: str
    turn_id: int

    @classmethod
    def make(cls, item_id: str, turn_id: int) -> "Alpha":
        return cls(item_id, turn_id)


@dataclass(frozen=True)
class Beta:
    item_id: str
    turn_id: int
""",
            "callers.py": """from pkg.models import Alpha, Beta


def build() -> tuple[Alpha, Beta]:
    return Alpha("i1", 2), Beta(item_id="i2", turn_id=3)
""",
        },
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): path.read_text(encoding="utf-8") for path in sorted(tmp_path.rglob("*.py"))})
    args = argparse.Namespace(targets=["Alpha,Beta"])
    ops = KwargifyCallersCodemodVerb.build_operations(args, snapshot)
    assert len(ops) == 1
    recipe = RefactorRecipe(recipe_id="test-kwargify")
    for op in ops:
        recipe = recipe.with_operation(op)
    result = recipe.simulate(snapshot)
    result.preflight_report.require_clean()
    callers_src = result.simulation.rewritten_sources[str(tmp_path / "pkg" / "callers.py")]
    models_src = result.simulation.rewritten_sources[str(tmp_path / "pkg" / "models.py")]
    assert 'Alpha(item_id="i1", turn_id=2)' in callers_src
    assert "cls(item_id=item_id, turn_id=turn_id)" in models_src


def test_kwargify_callers_refuses_star_args_and_no_positional_calls(
    tmp_path: Path,
) -> None:
    _write_pkg(
        tmp_path,
        {
            "models.py": """from dataclasses import dataclass


@dataclass(frozen=True)
class StarTarget:
    a: int
    b: int


@dataclass(frozen=True)
class AlreadyKw:
    a: int


def bad(items: tuple[int, ...]) -> StarTarget:
    return StarTarget(*items)


def good() -> AlreadyKw:
    return AlreadyKw(a=1)
""",
        },
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): path.read_text(encoding="utf-8") for path in sorted(tmp_path.rglob("*.py"))})
    star_ops = KwargifyCallersCodemodVerb.build_operations(
        argparse.Namespace(targets=["StarTarget"]), snapshot
    )
    recipe = RefactorRecipe(recipe_id="test-star").with_operation(star_ops[0])
    with pytest.raises(Exception):
        recipe.simulate(snapshot).preflight_report.require_clean()

    kw_ops = KwargifyCallersCodemodVerb.build_operations(
        argparse.Namespace(targets=["AlreadyKw"]), snapshot
    )
    recipe_kw = RefactorRecipe(recipe_id="test-kw").with_operation(kw_ops[0])
    with pytest.raises(Exception):
        recipe_kw.simulate(snapshot).preflight_report.require_clean()


def test_extract_mixin_with_kwargify_callers_clears_positional_guard(
    tmp_path: Path,
) -> None:
    _write_pkg(
        tmp_path,
        {
            "models.py": """from dataclasses import dataclass


@dataclass(frozen=True)
class FirstRow:
    label: str
    item_id: str
    turn_id: int


@dataclass(frozen=True)
class SecondRow:
    score: int
    item_id: str
    turn_id: int
""",
            "callers.py": """from pkg.models import FirstRow, SecondRow


def make_rows() -> tuple[FirstRow, SecondRow]:
    return FirstRow("x", "a", 1), SecondRow(9, "b", 2)
""",
        },
    )
    snapshot = CodemodSourceSnapshot.from_source_mapping({str(path): path.read_text(encoding="utf-8") for path in sorted(tmp_path.rglob("*.py"))})
    models_path = str(tmp_path / "pkg" / "models.py")
    sources = (
        SourceRewriteTarget.for_symbol(models_path, "FirstRow"),
        SourceRewriteTarget.for_symbol(models_path, "SecondRow"),
    )

    # Without kwargify_callers, positional construction blocks extraction.
    blocked_op = ExtractMixinOperation.from_sources(
        sources=sources,
        member_names=("item_id", "turn_id"),
        mixin_name="RowIdentityMixin",
        docstring="Own item_id and turn_id.",
        kwargify_callers=False,
    )
    with pytest.raises(Exception) as exc_info:
        RefactorRecipe(recipe_id="blocked").with_operation(blocked_op).simulate(
            snapshot
        ).preflight_report.require_clean()
    assert "by position" in str(exc_info.value)

    # With kwargify_callers=True (via CLI verb), callers are rewritten and mixin is extracted.
    args = argparse.Namespace(
        sources=["FirstRow,SecondRow"],
        members=["item_id,turn_id"],
        destination=f"{models_path}:RowIdentityMixin",
        doc="Own item_id and turn_id.",
        kwargify_callers=True,
        partial=False,
    )
    ops = ExtractMixinCodemodVerb.build_operations(args, snapshot)
    recipe = RefactorRecipe(recipe_id="unblocked")
    for op in ops:
        recipe = recipe.with_operation(op)
    result = recipe.simulate(snapshot)
    result.preflight_report.require_clean()
    callers_src = result.simulation.rewritten_sources[str(tmp_path / "pkg" / "callers.py")]
    models_src = result.simulation.rewritten_sources[models_path]
    assert 'FirstRow(label="x", item_id="a", turn_id=1)' in callers_src
    assert 'SecondRow(score=9, item_id="b", turn_id=2)' in callers_src
    assert "class RowIdentityMixin:" in models_src
    assert "class FirstRow(RowIdentityMixin):" in models_src
    assert "class SecondRow(RowIdentityMixin):" in models_src
