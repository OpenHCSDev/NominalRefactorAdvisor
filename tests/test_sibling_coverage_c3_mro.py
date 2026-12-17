"""Tests for C3 MRO concrete method inheritance in sibling coverage (81050, 80631, 80632)."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.diff_base import _concrete_inherited_methods_under_base


def _declared_maps(
    idx: CompactClassFamilyIndex,
) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    declared: dict[str, frozenset[str]] = {}
    concrete: dict[str, frozenset[str]] = {}
    for sym, decl in idx.classes_by_symbol.items():
        names = frozenset(m.name for m in decl.callable_member_declarations)
        declared[sym] = names
        concrete[sym] = names.difference(decl.abstract_method_names)
    return declared, concrete


def test_mixin_intermediate_satisfies_abstract_base_in_c3_order(tmp_path: Path) -> None:
    """Repro for 81050 (gate226): InputMessage(_NoVerdict, Message) supplies concrete methods."""
    (tmp_path / "seq.py").write_text(
        """from abc import ABC, abstractmethod

class Message(ABC):
    @abstractmethod
    def ends_task(self) -> bool: ...
    @abstractmethod
    def is_final_verdict(self) -> bool: ...

class _NoVerdict:
    def ends_task(self) -> bool:
        return False
    def is_final_verdict(self) -> bool:
        return False

class InputMessage(_NoVerdict, Message):
    pass

class UserSide(InputMessage):
    pass

class User(UserSide):
    pass

class BareMessage(Message):
    pass
"""
    )
    idx = CompactClassFamilyIndex.from_modules(parse_python_modules(tmp_path))
    declared, concrete = _declared_maps(idx)

    for cls_name in ("UserSide", "User"):
        sym = next(s for s in idx.classes_by_symbol if s.endswith(f".{cls_name}"))
        inherited = _concrete_inherited_methods_under_base(sym, idx, declared, concrete)
        assert "ends_task" in inherited
        assert "is_final_verdict" in inherited

    bare_sym = next(s for s in idx.classes_by_symbol if s.endswith(".BareMessage"))
    bare_inherited = _concrete_inherited_methods_under_base(bare_sym, idx, declared, concrete)
    assert "ends_task" not in bare_inherited
    assert "is_final_verdict" not in bare_inherited


def test_concrete_default_above_edited_base_is_inherited(tmp_path: Path) -> None:
    """Repro for 80631/80632 (gate141): concrete defaults on ancestors above base_sym."""
    (tmp_path / "env.py").write_text(
        """class RewardProvider:
    def foresight(self) -> float:
        return 0.0

class ChargedRewardProvider(RewardProvider):
    def reward_term(self) -> float:
        return 1.0

class Task(ChargedRewardProvider):
    pass

class ExternalShellTask(Task):
    pass
"""
    )
    idx = CompactClassFamilyIndex.from_modules(parse_python_modules(tmp_path))
    declared, concrete = _declared_maps(idx)
    ext_sym = next(s for s in idx.classes_by_symbol if s.endswith(".ExternalShellTask"))
    inherited = _concrete_inherited_methods_under_base(ext_sym, idx, declared, concrete)
    assert "foresight" in inherited
    assert "reward_term" in inherited


def test_closer_abstractmethod_blocks_concrete_ancestor_behind_it(tmp_path: Path) -> None:
    """C3 order must stop at a closer @abstractmethod re-declaration."""
    (tmp_path / "reabs.py").write_text(
        """from abc import ABC, abstractmethod

class GrandParent:
    def compute(self) -> int:
        return 1

class Parent(GrandParent, ABC):
    @abstractmethod
    def compute(self) -> int: ...

class Child(Parent):
    pass
"""
    )
    idx = CompactClassFamilyIndex.from_modules(parse_python_modules(tmp_path))
    declared, concrete = _declared_maps(idx)
    child_sym = next(s for s in idx.classes_by_symbol if s.endswith(".Child"))
    inherited = _concrete_inherited_methods_under_base(child_sym, idx, declared, concrete)
    assert "compute" not in inherited
