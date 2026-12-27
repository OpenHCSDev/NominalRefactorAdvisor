"""Regression tests for #126319 diff-base acceleration and leverage.py soundness."""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

from nominal_refactor_advisor import class_index
from nominal_refactor_advisor.analysis import (
    _missing_disk_family_tasks,
    _prewarm_module_family_tasks,
    parse_python_module_roots,
)
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_overlap import (
    ClassOverlapMetrics,
    ClassOverlapShape,
    ComposeExisting,
    ExtractMixin,
)
from nominal_refactor_advisor.codemod_cli import AllRows
from nominal_refactor_advisor.detectors import _class_overlap
from nominal_refactor_advisor.detectors._class_overlap import DuplicateClassDetector
from nominal_refactor_advisor.diff_base import _class_overlap_gone_can_survive_untouched
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import (
    LeverageQueryVerb,
    _parse_chain_verbs,
)
from nominal_refactor_advisor.source_location import SourceLocation


def test_duplicate_overlap_projection_deleted_and_detector_uses_ssot_family(tmp_path: Path) -> None:
    assert not hasattr(class_index, "ModuleClassOverlapProjection")
    assert not hasattr(_class_overlap, "ModuleClassOverlapProjectionFamily")
    assert DuplicateClassDetector.module_projection_family is CompactModuleClassProjectionFamily
    assert DuplicateClassDetector.compact_class_projection_fact is None

    a = tmp_path / "a.py"
    b = tmp_path / "b.py"
    body = (
        "from dataclasses import dataclass\n\n"
        "@dataclass(frozen=True)\n"
        "class {name}:\n"
        "    alpha: int\n"
        "    beta: str\n"
        "    gamma: float\n"
        "    delta: bool = False\n"
        "    def total(self) -> float:\n"
        "        return float(self.alpha) + self.gamma\n"
    )
    a.write_text(body.format(name="FirstRecord"), encoding="utf-8")
    b.write_text(body.format(name="SecondRecord"), encoding="utf-8")

    mod_set = parse_python_module_roots((tmp_path,))
    findings = DuplicateClassDetector().detect_focused_report_scope(
        mod_set,
        _class_overlap.DetectorConfig(),
        lambda path: Path(path).resolve() == a.resolve(),
    )
    assert len(findings) == 1
    assert "FirstRecord" in findings[0].summary and "SecondRecord" in findings[0].summary


def test_non_persisted_modules_keep_prewarmed_batches_in_ram(tmp_path: Path) -> None:
    f = tmp_path / "in_mem.py"
    f.write_text("class Sample:\n    x: int = 1\n", encoding="utf-8")
    raw = f.read_text(encoding="utf-8")
    mod = ParsedModule(path=f, module_name="in_mem", source=raw, module=ast.parse(raw))
    assert not mod.collected_family_cache.persistence_enabled

    tasks, missing = _missing_disk_family_tasks((mod,), ((0, (CompactModuleClassProjectionFamily,)),))
    assert tasks == [(0, (CompactModuleClassProjectionFamily,))]
    assert missing == {CompactModuleClassProjectionFamily}

    _prewarm_module_family_tasks(
        (mod,),
        tasks,
        "1 family",
        1,
        release_batches_after_collect=True,
    )
    assert mod.has_family_batch(CompactModuleClassProjectionFamily)


def test_class_overlap_gone_untouched_prefilter_soundness() -> None:
    dup_metrics = ClassOverlapMetrics(
        shape=ClassOverlapShape.DUPLICATE_CLASS,
        move=ComposeExisting,
        owner_symbol="pkg.a.Owner",
        restating_symbols=("pkg.b.Twin",),
        shared_declaration_names=("x", "y", "z"),
        confidence_score=0.95,
        receipts=(),
    )
    finding = RefactorFinding(
        pattern_id=PatternId.DUPLICATE_CLASS,
        detector_id="duplicate_class",
        title="dup",
        summary="dup",
        why="why",
        capability_gap="gap",
        relation_context="",
        evidence=(
            SourceLocation("pkg/a.py", 1, "pkg.a.Owner"),
            SourceLocation("pkg/b.py", 1, "pkg.b.Twin"),
        ),
        metrics=dup_metrics,
    )
    head_map = {"pkg.a.Owner": "pkg/a.py", "pkg.b.Twin": "pkg/b.py"}
    assert not _class_overlap_gone_can_survive_untouched(
        finding, head_map, frozenset({"pkg/a.py"})
    )
    assert not _class_overlap_gone_can_survive_untouched(
        finding, {"pkg.b.Twin": "pkg/b.py"}, frozenset({"pkg/c.py"})
    )
    assert _class_overlap_gone_can_survive_untouched(
        finding, head_map, frozenset({"pkg/c.py"})
    )

    mixin_metrics = ClassOverlapMetrics(
        shape=ClassOverlapShape.MISSING_MIXIN,
        move=ExtractMixin,
        owner_symbol="pkg.a.First",
        restating_symbols=("pkg.a.First", "pkg.b.Second"),
        shared_declaration_names=("x", "y", "z"),
        confidence_score=0.9,
        receipts=(),
    )
    mixin_finding = RefactorFinding(
        pattern_id=PatternId.MISSING_MIXIN,
        detector_id="missing_mixin",
        title="mixin",
        summary="mixin",
        why="why",
        capability_gap="gap",
        relation_context="",
        evidence=(
            SourceLocation("pkg/a.py", 1, "pkg.a.First"),
            SourceLocation("pkg/b.py", 1, "pkg.b.Second"),
        ),
        metrics=mixin_metrics,
    )
    assert not _class_overlap_gone_can_survive_untouched(
        mixin_finding,
        {"pkg.a.First": "pkg/a.py", "pkg.b.Second": "pkg/b.py"},
        frozenset({"pkg/a.py"}),
    )


def test_leverage_four_soundness_fixes(tmp_path: Path) -> None:
    assert _parse_chain_verbs("collapse-sole-subclass", fast_only=True) == frozenset(
        {"collapse-sole-subclass"}
    )

    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text(
        "from pkg.models import DEFAULT_BASE, DEFAULT_CHILD, LeftArm, RightArm, consume_adt\n",
        encoding="utf-8",
    )
    (pkg / "models.py").write_text(
        "from __future__ import annotations\n"
        "from dataclasses import dataclass\n\n"
        "class ConstructedBase:\n"
        "    def __init__(self, x: int) -> None:\n"
        "        self.x = x\n"
        "    def double(self) -> int:\n"
        "        return self.x * 2\n\n"
        "class OnlyChild(ConstructedBase):\n"
        "    def triple(self) -> int:\n"
        "        return self.x * 3\n\n"
        "DEFAULT_BASE = ConstructedBase(1)\n"
        "DEFAULT_CHILD = OnlyChild(2)\n\n"
        "@dataclass(frozen=True)\n"
        "class PolymorphicAdt:\n"
        "    tag: str = 'adt'\n\n"
        "@dataclass(frozen=True)\n"
        "class LeftArm(PolymorphicAdt):\n"
        "    left: int = 1\n\n"
        "@dataclass(frozen=True)\n"
        "class RightArm(PolymorphicAdt):\n"
        "    right: int = 2\n\n"
        "def consume_adt(item: PolymorphicAdt) -> str:\n"
        "    return item.tag\n",
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text(
        "from pkg import DEFAULT_BASE, DEFAULT_CHILD, LeftArm, RightArm, consume_adt\n"
        "USED = (DEFAULT_BASE, DEFAULT_CHILD, LeftArm(), RightArm(), consume_adt)\n",
        encoding="utf-8",
    )

    idx = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    plan = LeverageQueryVerb.collect_chain_plan(idx, limit=AllRows(), min_net_loc=-20)
    by_verb: dict[str, set[str]] = {}
    for st in plan.steps:
        if len(st) >= 3:
            by_verb.setdefault(st[0], set()).add(st[2])

    assert "ConstructedBase" not in by_verb.get("collapse-mixin", set())
    assert "OnlyChild" in by_verb.get("collapse-sole-subclass", set())
    assert "PolymorphicAdt" not in by_verb.get("collapse-field-subset-mixin", set())

    parser = argparse.ArgumentParser()
    parser.add_argument("--timing", action="store_true")
    LeverageQueryVerb.configure_parser(parser)
    args = parser.parse_args(["--fast-only", "--min-net-loc", "1", str(tmp_path)])
    res = LeverageQueryVerb._execute(idx, args)
    rendered = "\n".join(res.lines) if hasattr(res, "lines") else res.text
    assert "sole_subclass_collapses=1" in rendered
    assert "OnlyChild -> ConstructedBase" in rendered
