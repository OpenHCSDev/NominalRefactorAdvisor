"""Regression tests for metaclass-conflict preflight in HoistSharedBaseOperation."""

from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod import (
    CodemodExecutionResult,
    hoist_shared_base_operation,
    run_codemod,
    snapshot_from_paths,
)
from nominal_refactor_advisor.needed_input import NeedsInput


def _run_hoist(tmp_path: Path, source: str, *, target: str = "Target", hoisted: str = "Hoisted") -> CodemodExecutionResult:
    module_path = tmp_path / "mod.py"
    module_path.write_text(source, encoding="utf-8")
    snapshot = snapshot_from_paths(module_path)
    operation = hoist_shared_base_operation(str(module_path), target, str(module_path), hoisted)
    return run_codemod(operation, snapshot=snapshot, apply=False)


def test_hoist_rejects_direct_metaclass_conflict(tmp_path: Path) -> None:
    source = """
class MetaA(type):
    pass

class MetaB(type):
    pass

class Target(metaclass=MetaA):
    pass

class Hoisted(metaclass=MetaB):
    pass

class Combined(MetaA, MetaB):
    pass

class Child1(Target, Hoisted, metaclass=Combined):
    pass

class Child2(Target, Hoisted, metaclass=Combined):
    pass
"""
    with pytest.raises(NeedsInput, match="metaclass conflict"):
        _run_hoist(tmp_path, source)


def test_hoist_rejects_inherited_metaclass_conflict(tmp_path: Path) -> None:
    source = """
class MetaA(type):
    pass

class MetaB(type):
    pass

class BaseA(metaclass=MetaA):
    pass

class BaseB(metaclass=MetaB):
    pass

class Target(BaseA):
    pass

class Hoisted(BaseB):
    pass

class Combined(MetaA, MetaB):
    pass

class Child1(Target, Hoisted, metaclass=Combined):
    pass

class Child2(Target, Hoisted, metaclass=Combined):
    pass
"""
    with pytest.raises(NeedsInput, match="metaclass conflict"):
        _run_hoist(tmp_path, source)


def test_hoist_rejects_descendant_metaclass_conflict(tmp_path: Path) -> None:
    source = """
class MetaB(type):
    pass

class MetaC(type):
    pass

class Target:
    pass

class Hoisted(metaclass=MetaB):
    pass

class Child1(Target, Hoisted):
    pass

class Child2(Target, Hoisted):
    pass

class OtherChild(Target, metaclass=MetaC):
    pass
"""
    with pytest.raises(NeedsInput, match="metaclass conflict"):
        _run_hoist(tmp_path, source)


def test_hoist_rejects_incompatible_stdlib_metaclasses(tmp_path: Path) -> None:
    source = """
from abc import ABC
from enum import Enum

class Target(ABC):
    pass

class Hoisted(Enum):
    A = 1

class Child1(Target, Hoisted):
    pass
"""
    with pytest.raises(NeedsInput, match="metaclass conflict"):
        _run_hoist(tmp_path, source)


def test_hoist_allows_compatible_subclass_metaclass(tmp_path: Path) -> None:
    source = """
from abc import ABC, ABCMeta

class SubABCMeta(ABCMeta):
    pass

class Target(ABC):
    pass

class Hoisted(metaclass=SubABCMeta):
    pass

class Child1(Target, Hoisted):
    pass

class Child2(Target, Hoisted):
    pass
"""
    result = _run_hoist(tmp_path, source)
    assert result.is_clean


def test_hoist_allows_compatible_combined_metaclass(tmp_path: Path) -> None:
    source = """
class MetaA(type):
    pass

class MetaB(type):
    pass

class Combined(MetaA, MetaB):
    pass

class Target(metaclass=Combined):
    pass

class Hoisted(metaclass=MetaB):
    pass

class Child1(Target, Hoisted):
    pass

class Child2(Target, Hoisted):
    pass
"""
    result = _run_hoist(tmp_path, source)
    assert result.is_clean
