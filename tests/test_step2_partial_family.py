"""Tests for Step 2 partial-family execution on compose-bases and extract-mixin."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_arguments import (
    ComposeBasesArguments,
    ExtractMixinArguments,
)
from nominal_refactor_advisor.codemod import CodemodSourceSnapshot, SourceRewriteTarget
from nominal_refactor_advisor.refactors.compose_bases import ComposeBasesOperation
from nominal_refactor_advisor.refactors.extract_mixin import ExtractMixinOperation
from nominal_refactor_advisor.refactors.compose_bases import NeedsInput


def _snapshot_from_files(tmp_path: Path, files: dict[str, str]) -> CodemodSourceSnapshot:
    for rel, content in files.items():
        target = tmp_path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return CodemodSourceSnapshot.from_source_mapping({str(path): path.read_text(encoding="utf-8") for path in sorted(tmp_path.rglob("*.py"))})


def _apply_edits(source: str, edits: tuple[object, ...], file_path: str) -> str:
    lines = source.splitlines(keepends=True)
    for edit in sorted(
        (e for e in edits if getattr(e, "file_path", None) == file_path),
        key=lambda e: (getattr(e, "start_line", 0), getattr(e, "end_line", 0)),
        reverse=True,
    ):
        start = getattr(edit, "start_line") - 1
        end = getattr(edit, "end_line")
        lines[start:end] = list(getattr(edit, "replacement_lines"))
    return "".join(lines)


def test_compose_bases_partial_skips_blocked_source(tmp_path: Path) -> None:
    src = """class BaseA:
    def a(self) -> int:
        return 1


class BaseB:
    def b(self) -> int:
        return 2


class CleanOne(BaseA, BaseB):
    pass


class CleanTwo(BaseA, BaseB):
    pass


class BlockedOnlyA(BaseA):
    pass
"""
    snap = _snapshot_from_files(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": src})
    mod_path = str(tmp_path / "pkg/mod.py")
    targets = (
        SourceRewriteTarget.for_symbol(mod_path, "CleanOne"),
        SourceRewriteTarget.for_symbol(mod_path, "CleanTwo"),
        SourceRewriteTarget.for_symbol(mod_path, "BlockedOnlyA"),
    )
    bases = ("pkg.mod.BaseA", "pkg.mod.BaseB")

    strict_op = ComposeBasesOperation(
        target=targets[0],
        sources=targets,
        bases=bases,
        composite_name="ABComposite",
        docstring="Composes BaseA and BaseB.",
        home_module="pkg.mod",
        partial=False,
    )
    with pytest.raises(NeedsInput):
        strict_op.source_edits_from_snapshot(snap)

    partial_op = ComposeBasesOperation(
        target=targets[0],
        sources=targets,
        bases=bases,
        composite_name="ABComposite",
        docstring="Composes BaseA and BaseB.",
        home_module="pkg.mod",
        partial=True,
    )
    edits = partial_op.source_edits_from_snapshot(snap)
    assert edits
    assert any("Skipped 1 blocked source(s): `BlockedOnlyA`" in e.rationale for e in edits)
    rewritten = _apply_edits(src, edits, mod_path)
    assert "class ABComposite(BaseA, BaseB):" in rewritten
    assert "class CleanOne(ABComposite):" in rewritten
    assert "class CleanTwo(ABComposite):" in rewritten
    assert "class BlockedOnlyA(BaseA):" in rewritten


def test_compose_bases_partial_refuses_when_fewer_than_two_clean(tmp_path: Path) -> None:
    src = """class BaseA:
    pass


class BaseB:
    pass


class CleanOne(BaseA, BaseB):
    pass


class BlockedOne(BaseA):
    pass


class BlockedTwo(BaseB):
    pass
"""
    snap = _snapshot_from_files(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": src})
    mod_path = str(tmp_path / "pkg/mod.py")
    targets = (
        SourceRewriteTarget.for_symbol(mod_path, "CleanOne"),
        SourceRewriteTarget.for_symbol(mod_path, "BlockedOne"),
        SourceRewriteTarget.for_symbol(mod_path, "BlockedTwo"),
    )
    partial_op = ComposeBasesOperation(
        target=targets[0],
        sources=targets,
        bases=("pkg.mod.BaseA", "pkg.mod.BaseB"),
        composite_name="ABComposite",
        docstring="Composes BaseA and BaseB.",
        home_module="pkg.mod",
        partial=True,
    )
    with pytest.raises(NeedsInput):
        partial_op.source_edits_from_snapshot(snap)


def test_extract_mixin_partial_skips_blocked_sibling(tmp_path: Path) -> None:
    src = """class CleanOne:
    def label(self) -> str:
        return "ok"


class CleanTwo:
    def label(self) -> str:
        return "ok"


class DivergentThree:
    def label(self) -> str:
        return "different"
"""
    snap = _snapshot_from_files(tmp_path, {"pkg/__init__.py": "", "pkg/mod.py": src})
    mod_path = str(tmp_path / "pkg/mod.py")
    sources = (
        SourceRewriteTarget.for_symbol(mod_path, "CleanOne"),
        SourceRewriteTarget.for_symbol(mod_path, "CleanTwo"),
        SourceRewriteTarget.for_symbol(mod_path, "DivergentThree"),
    )

    strict_op = ExtractMixinOperation.from_sources(
        sources=sources,
        member_names=("label",),
        mixin_name="LabelMixin",
        docstring="Provides label().",
        partial=False,
    )
    with pytest.raises(NeedsInput):
        strict_op.source_edits_from_snapshot(snap)

    partial_op = ExtractMixinOperation.from_sources(
        sources=sources,
        member_names=("label",),
        mixin_name="LabelMixin",
        docstring="Provides label().",
        partial=True,
    )
    edits = partial_op.source_edits_from_snapshot(snap)
    assert edits
    assert any("Skipped 1 blocked class(es): `DivergentThree`" in e.rationale for e in edits)
    rewritten = _apply_edits(src, edits, mod_path)
    assert "class LabelMixin:" in rewritten
    assert "class CleanOne(LabelMixin):" in rewritten
    assert "class CleanTwo(LabelMixin):" in rewritten
    assert 'return "different"' in rewritten


def test_cli_arguments_expose_partial_flag() -> None:
    p1 = argparse.ArgumentParser()
    ExtractMixinArguments.configure_parser(p1)
    ns1 = p1.parse_args(["--members", "a", "--from", "A,B,C", "--to", "m.py:M", "--partial"])
    assert ns1.partial is True

    p2 = argparse.ArgumentParser()
    ComposeBasesArguments.configure_parser(p2)
    ns2 = p2.parse_args(["--bases", "X,Y", "--from", "A,B,C", "--to", "m.py:C", "--partial"])
    assert ns2.partial is True
