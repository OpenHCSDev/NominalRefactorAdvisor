"""Exact parity and fast-path regression tests for Lane B Slice 7."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.diff_base import (
    _ClassMethodImplementationCollector,
    _FamilyImplementationIndex,
)
from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    _ClassShapeCollector,
)


def _parsed_from_text(tmp_path: Path, rel: str, source: str) -> ParsedModule:
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")
    return ParsedModule(
        path=path,
        module_name=rel.removesuffix(".py").replace("/", "."),
        module=ast.parse(source),
        source=source,
    )


def test_detect_thin_leaf_early_exit_skips_untouched_module_ast_parse(
    tmp_path: Path,
) -> None:
    """When no added class is a thin candidate, untouched modules are never AST-parsed."""
    added = _parsed_from_text(
        tmp_path,
        "pkg/changed.py",
        (
            "class HeavyAdded:\n"
            "    def compute(self, x: int) -> int:\n"
            "        total = x + 1\n"
            "        return total * 2\n"
        ),
    )
    untouched = _parsed_from_text(
        tmp_path,
        "pkg/untouched.py",
        "class Existing:\n    value: int = 1\n",
    )
    untouched.release_transient_ast_caches()

    delta = ChangedCodeSizeDelta(
        loc_delta=10,
        class_delta=1,
        added_classes=(("pkg/changed.py", "HeavyAdded", 1),),
    )
    records = delta.detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(added, untouched),
    )
    assert records == ()
    assert "module" not in untouched.__dict__


def test_detect_thin_leaf_tracks_transitive_sibling_subclassing_in_third_module(
    tmp_path: Path,
) -> None:
    """Pass 2b excludes existing siblings subclassed in a third module that omits Base."""
    base_mod = _parsed_from_text(
        tmp_path,
        "pkg/base.py",
        (
            "class BaseOp:\n"
            "    def run(self) -> int:\n"
            "        return 1\n"
            "class Sib1(BaseOp):\n"
            "    tag: str = 'a'\n"
            "class Sib2(BaseOp):\n"
            "    tag: str = 'b'\n"
            "class Sib3(BaseOp):\n"
            "    tag: str = 'c'\n"
            "class Sib4(BaseOp):\n"
            "    tag: str = 'd'\n"
            "class Sib5(BaseOp):\n"
            "    tag: str = 'e'\n"
        ),
    )
    # Third module does NOT mention BaseOp, but subclasses Sib4 (making Sib4 non-leaf).
    sub_mod = _parsed_from_text(
        tmp_path,
        "pkg/sub.py",
        "from pkg.base import Sib5\nclass GrandChild(Sib5):\n    extra: int = 2\n",
    )
    added_mod = _parsed_from_text(
        tmp_path,
        "pkg/added.py",
        "from pkg.base import BaseOp\nclass NewLeaf(BaseOp):\n    tag: str = 'e'\n",
    )

    delta = ChangedCodeSizeDelta(
        loc_delta=5,
        class_delta=1,
        added_classes=(("pkg/added.py", "NewLeaf", 2),),
    )
    records = delta.detect_thin_leaf_creation(
        repo_root=tmp_path,
        head_modules=(base_mod, sub_mod, added_mod),
    )
    assert len(records) == 1
    assert records[0].symbol == "NewLeaf"
    assert records[0].family_owner == "BaseOp"
    # Sib1, Sib2, Sib3 are leaves (3); Sib4 was excluded because GrandChild subclasses it.
    assert records[0].existing_sibling_count == 4
    assert records[0].thin_sibling_count == 4


def test_class_shape_collector_visits_nested_classes_in_statement_suites() -> None:
    """Statement-suite traversal still finds classes nested inside if/try/def blocks."""
    source = (
        "def factory():\n"
        "    if True:\n"
        "        class InsideIf:\n"
        "            x: int = 1\n"
        "    try:\n"
        "        class InsideTry:\n"
        "            y: int = 2\n"
        "    finally:\n"
        "        class InsideFinally:\n"
        "            z: int = 3\n"
    )
    collector = _ClassShapeCollector("pkg/nested.py")
    collector.visit(ast.parse(source))
    assert [s.location.symbol for s in collector.shapes] == [
        "InsideIf",
        "InsideTry",
        "InsideFinally",
    ]


def test_family_implementation_index_lazy_digest_and_nested_owners(
    tmp_path: Path,
) -> None:
    """_FamilyImplementationIndex indexes nested owners lazily and filters no-op methods."""
    source = (
        "class Outer:\n"
        "    def real(self) -> int:\n"
        "        return 42\n"
        "    def noop(self) -> None:\n"
        "        pass\n"
        "    class Inner:\n"
        "        def compute(self) -> str:\n"
        "            return 'ok'\n"
    )
    mod = _parsed_from_text(tmp_path, "pkg/mod.py", source)
    modules = ParsedModuleSet.of((mod,))
    class_index = CompactClassFamilyIndex.from_modules((mod,))
    impl_index = _FamilyImplementationIndex(modules)

    outer_decl = next(
        c for c in class_index.classes_by_symbol.values() if c.qualname == "Outer"
    )
    inner_decl = next(
        c for c in class_index.classes_by_symbol.values() if c.qualname == "Outer.Inner"
    )

    assert impl_index.method(outer_decl, "real") is not None
    assert impl_index.method(outer_decl, "noop") is None
    assert impl_index.method(outer_decl, "missing") is None
    assert impl_index.method(inner_decl, "compute") is not None

    collector = _ClassMethodImplementationCollector()
    collector.visit(mod.module)
    assert ("Outer", "real") in collector.methods
    assert ("Outer.Inner", "compute") in collector.methods
