from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.diff_base import _concrete_inherited_methods_under_base


def _build_index(
    tmp_path: Path, source: str
) -> tuple[CompactClassFamilyIndex, dict[str, frozenset[str]]]:
    mod_path = tmp_path / "pkg" / "models.py"
    mod_path.parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / "pkg" / "__init__.py").write_text("")
    mod_path.write_text(source)
    parsed = parse_python_modules(tmp_path)
    index = CompactClassFamilyIndex.from_modules(parsed)
    concrete_by_sym: dict[str, frozenset[str]] = {}
    for sym, cls in index.classes_by_symbol.items():
        names = frozenset(m.name for m in cls.callable_member_declarations)
        concrete_by_sym[sym] = names.difference(cls.abstract_method_names)
    return index, concrete_by_sym


def test_concrete_default_above_base_sym_is_inherited(tmp_path: Path) -> None:
    """80631 / 80632: Task inherits RewardProvider.foresight above base_sym."""
    source = """
class RewardProvider:
    def foresight(self) -> float:
        return 0.0

class CoherenceDiscipline(RewardProvider):
    pass

class ChargedRewardProvider(CoherenceDiscipline):
    def reward_term(self) -> float:
        return 1.0

class Task(ChargedRewardProvider):
    pass

class ExternalShellTask(Task):
    pass
"""
    index, concrete = _build_index(tmp_path, source)
    task_sym = next(s for s in index.classes_by_symbol if s.endswith(".Task"))
    shell_sym = next(s for s in index.classes_by_symbol if s.endswith(".ExternalShellTask"))
    inherited = _concrete_inherited_methods_under_base(shell_sym, task_sym, index, concrete)
    assert "foresight" in inherited
    assert "reward_term" in inherited


def test_cooperative_mixin_before_and_after_abstract_base(tmp_path: Path) -> None:
    """81050: InputMessage(_NoVerdict, Message) resolves concrete; BadChild(Message, _NoVerdict) stays abstract."""
    source = """
from abc import ABC, abstractmethod

class Message(ABC):
    @abstractmethod
    def ends_task(self) -> bool:
        ...

    @abstractmethod
    def is_final_verdict(self) -> bool:
        ...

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

class BadChild(Message, _NoVerdict):
    pass
"""
    index, concrete = _build_index(tmp_path, source)
    msg_sym = next(s for s in index.classes_by_symbol if s.endswith(".Message"))
    user_sym = next(s for s in index.classes_by_symbol if s.endswith(".User"))
    bad_sym = next(s for s in index.classes_by_symbol if s.endswith(".BadChild"))

    user_inherited = _concrete_inherited_methods_under_base(user_sym, msg_sym, index, concrete)
    assert {"ends_task", "is_final_verdict"}.issubset(user_inherited)

    bad_inherited = _concrete_inherited_methods_under_base(bad_sym, msg_sym, index, concrete)
    assert "ends_task" not in bad_inherited
    assert "is_final_verdict" not in bad_inherited


def test_reabstracted_method_in_c3_mro_shadows_concrete_ancestor(tmp_path: Path) -> None:
    """An @abstractmethod on base_sym still shadows a concrete default above base_sym."""
    source = """
from abc import ABC, abstractmethod

class GrandParent:
    def compute(self) -> int:
        return 1

class AbstractBase(GrandParent, ABC):
    @abstractmethod
    def compute(self) -> int:
        ...

class MissingChild(AbstractBase):
    pass
"""
    index, concrete = _build_index(tmp_path, source)
    base_sym = next(s for s in index.classes_by_symbol if s.endswith(".AbstractBase"))
    child_sym = next(s for s in index.classes_by_symbol if s.endswith(".MissingChild"))
    inherited = _concrete_inherited_methods_under_base(child_sym, base_sym, index, concrete)
    assert "compute" not in inherited
