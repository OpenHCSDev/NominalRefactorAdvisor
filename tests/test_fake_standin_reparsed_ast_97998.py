"""Regression test for _TestModuleFakeFlow.binding_key across re-parsed ASTs (#97998)."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._test_fake_stand_ins import (
    _ProductionScope,
    _TestModuleFakeFlow,
)


def test_binding_key_resolves_reparsed_name_by_source_span(tmp_path: Path) -> None:
    """An ast.Name from a separate parse of the same module resolves via source span without KeyError."""
    source = (
        "class ActsForTeam:\n"
        "    pass\n\n"
        "class LocalChild(ActsForTeam):\n"
        "    pass\n"
    )
    file_path = tmp_path / "test_sample.py"
    file_path.write_text(source, encoding="utf-8")

    module = ParsedModule(
        path=file_path,
        module_name="test_sample",
        source=source,
        module=ast.parse(source),
    )
    scope = _ProductionScope.of(ParsedModuleSet((module,)))
    flow = _TestModuleFakeFlow(module=module, scope=scope)

    # Parse the identical source separately to simulate ScanCache AST eviction + reparse.
    reparsed_tree = ast.parse(source)
    reparsed_child = reparsed_tree.body[1]
    assert isinstance(reparsed_child, ast.ClassDef)
    reparsed_base = reparsed_child.bases[0]
    assert isinstance(reparsed_base, ast.Name)
    assert reparsed_base not in flow.node_indices

    resolved = flow.local_class(reparsed_base)
    assert resolved is not None
    assert resolved.name == "ActsForTeam"

    # A synthetic/foreign ast.Name with no matching span returns None instead of KeyError.
    foreign = ast.Name(id="NonExistentBase", ctx=ast.Load(), lineno=999, col_offset=0)
    assert flow.binding_key(foreign) is None
