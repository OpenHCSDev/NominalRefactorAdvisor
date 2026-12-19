from __future__ import annotations

import ast
from pathlib import Path

import pytest

from nominal_refactor_advisor.source_execution import (
    SourceClassEntry,
    SourceModuleExecution,
)
from nominal_refactor_advisor.ast_tools import SourceModule


def _class_entry(tmp_path: Path, filename: str, source: str, index: int = -1) -> tuple[SourceModuleExecution, SourceClassEntry]:
    path = tmp_path / filename
    path.write_text(source, encoding="utf-8")
    module = SourceModule.from_source_path(path, source).parse()
    execution = SourceModuleExecution.from_module(module)
    classes = [node for node in module.module.body if isinstance(node, ast.ClassDef)]
    entry = execution.class_entry(classes[index])
    assert isinstance(entry, SourceClassEntry)
    return execution, entry


def test_root_class_type_dictionary_constructed_contents_admitted(tmp_path: Path) -> None:
    execution, entry = _class_entry(
        tmp_path,
        "root_plain.py",
        "class Owner:\n    x = 1\n",
    )
    namespace = entry.type_dictionary
    contents = namespace.constructed_contents
    contents.require_closed()
    assert "__module__" in contents.names
    assert "x" in contents.names
    assert "__doc__" in contents.names
    assert "__dict__" in contents.names


def test_inherited_class_layout_remains_open(tmp_path: Path) -> None:
    execution, entry = _class_entry(
        tmp_path,
        "root_inherited.py",
        "class Parent:\n    pass\nclass Owner(Parent):\n    pass\n",
        index=1,
    )
    prefix = execution.required_prefix(execution.source.module_context, None)
    with pytest.raises(ValueError, match="Native inherited type layout remains unproved"):
        entry.type_dictionary.require_available(execution.kernel, prefix)


@pytest.mark.parametrize(
    ("name", "source", "reason"),
    [
        (
            "cell",
            "class Owner:\n    def method(self):\n        pass\n",
            "Native type layout or cell update effects remain unproved",
        ),
        (
            "decoration",
            "def identity(cls):\n    return cls\n@identity\nclass Owner:\n    pass\n",
            "Post-construction class decoration effects remain unproved",
        ),
        (
            "module_fallback",
            "class Owner:\n    del __module__\n",
            "Native type module fallback remains unproved",
        ),
    ],
)
def test_unsupported_construction_boundaries_remain_open(
    tmp_path: Path, name: str, source: str, reason: str
) -> None:
    _, entry = _class_entry(tmp_path, f"root_open_{name}.py", source)
    with pytest.raises(ValueError, match=reason):
        entry.type_dictionary.constructed_contents.require_closed()
