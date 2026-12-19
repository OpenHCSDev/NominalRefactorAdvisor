from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_imports import ImportBoundNameRemoval, ModuleImportMutation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_cli import _qualified_rewrite_target
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    obsolete_import_edits,
)
from nominal_refactor_advisor.refactors.restated_bases import DropRestatedBasesOperation


def _restated_base_snapshot(tmp_path: Path, leaf_source: str) -> tuple[CodemodSourceSnapshot, Path]:
    pkg = tmp_path / "pkg"
    leaf_py = pkg / "leaf.py"
    sources = {
        str(pkg / "__init__.py"): "",
        str(pkg / "wire.py"): "class WireRecord:\n    pass\n",
        str(pkg / "mid.py"): "from pkg.wire import WireRecord\n\nclass Mid(WireRecord):\n    pass\n",
        str(leaf_py): leaf_source,
    }
    return CodemodSourceSnapshot.from_source_mapping(sources, analysis_roots=(tmp_path,)), leaf_py


def test_obsolete_import_edits_survives_independent_ast_parse_97301(tmp_path: Path) -> None:
    leaf_source = (
        "from pkg.mid import Mid\n"
        "from pkg.wire import WireRecord\n\n"
        "class Leaf(Mid, WireRecord):\n"
        "    pass\n"
    )
    snapshot, leaf_py = _restated_base_snapshot(tmp_path, leaf_source)
    separate_snapshot, _ = _restated_base_snapshot(tmp_path, leaf_source)
    wire_base = OverlapClass.require(
        separate_snapshot, _qualified_rewrite_target(str(leaf_py), "Leaf")
    ).node.bases[1]

    edits = obsolete_import_edits(snapshot, str(leaf_py), (wire_base,), "drop restated base")
    assert len(edits) == 1
    mutation = edits[0]
    assert isinstance(mutation, ModuleImportMutation)
    assert mutation.bound_name_removals == (ImportBoundNameRemoval(name="WireRecord"),)


@pytest.mark.parametrize(
    ("import_line", "base_name", "expected_removals"),
    [
        ("from pkg.wire import WireRecord", "WireRecord", ("WireRecord",)),
        ("from pkg.wire import WireRecord as WR", "WR", ("WR",)),
        ("from pkg.wire import WireRecord as WireRecord", "WireRecord", ()),
    ],
)
def test_drop_restated_bases_prunes_unused_imports_after_reparse_97301(
    tmp_path: Path,
    import_line: str,
    base_name: str,
    expected_removals: tuple[str, ...],
) -> None:
    leaf_source = (
        f"from pkg.mid import Mid\n"
        f"{import_line}\n\n"
        f"class Leaf(Mid, {base_name}):\n"
        f"    pass\n"
    )
    snapshot, leaf_py = _restated_base_snapshot(tmp_path, leaf_source)
    # Simulate ScanCache AST eviction between target resolution and obsolete_import_edits.
    snapshot._parsed_modules_by_file_path.clear()
    object.__setattr__(snapshot, "module_node_cache", {})

    op = DropRestatedBasesOperation(target=_qualified_rewrite_target(str(leaf_py), "Leaf"))
    edits = op.source_edits_from_snapshot(snapshot)
    removed = tuple(
        removal.name
        for edit in edits
        if isinstance(edit, ModuleImportMutation)
        for removal in edit.bound_name_removals
    )
    assert removed == expected_removals
