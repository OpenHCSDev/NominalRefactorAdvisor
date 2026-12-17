from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    CollapseHollowHierarchyToEnumOperation,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    CollapseHollowSubclassesOperation,
)


def _write_declared_family_stub(pkg: Path) -> None:
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "family.py").write_text(
        """
class DeclaredFamily:
    def __init_subclass__(
        cls,
        *,
        affix: str | None = None,
        declared_name: str | None = None,
    ) -> None:
        super().__init_subclass__()
""",
        encoding="utf-8",
    )


def test_collapse_hollow_to_enum_supports_pure_tag_declared_family(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _write_declared_family_stub(pkg)
    timing = pkg / "timing.py"
    timing.write_text(
        """
from pkg.family import DeclaredFamily


class TimingPhase(DeclaredFamily, affix="Timing", declared_name=None):
    \"\"\"Pure-tag timing phase.\"\"\"


class SetupTiming(TimingPhase): ...
class DecodeTiming(TimingPhase): ...
class IdleTiming(TimingPhase, declared_name="idle_wait"): ...
""",
        encoding="utf-8",
    )
    caller = pkg / "caller.py"
    caller.write_text(
        """
from pkg.timing import DecodeTiming, SetupTiming, TimingPhase


def pick(flag: bool) -> type[TimingPhase]:
    return SetupTiming if flag else DecodeTiming
""",
        encoding="utf-8",
    )

    op = CollapseHollowHierarchyToEnumOperation(
        target=SourceRewriteTarget(file_path=str(timing), qualname="TimingPhase")
    )
    run_codemod((op,), paths=[tmp_path], apply=True)

    timing_text = timing.read_text(encoding="utf-8")
    caller_text = caller.read_text(encoding="utf-8")
    assert "class TimingPhase(Enum):" in timing_text
    assert "SETUP = 'setup'" in timing_text
    assert "DECODE = 'decode'" in timing_text
    assert "IDLE = 'idle'" in timing_text
    assert "class SetupTiming" not in timing_text
    assert "TimingPhase.SETUP" in caller_text
    assert "TimingPhase.DECODE" in caller_text


def test_collapse_hollow_to_enum_refuses_live_declared_family_api_with_location(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _write_declared_family_stub(pkg)
    timing = pkg / "timing.py"
    timing.write_text(
        """
from pkg.family import DeclaredFamily


class TimingPhase(DeclaredFamily, affix="Timing", declared_name=None):
    pass


class SetupTiming(TimingPhase): ...
class DecodeTiming(TimingPhase): ...
""",
        encoding="utf-8",
    )
    caller = pkg / "caller.py"
    caller.write_text(
        """
from pkg.timing import TimingPhase


def lookup(name: str):
    return TimingPhase.member_named(name)
""",
        encoding="utf-8",
    )

    op = CollapseHollowHierarchyToEnumOperation(
        target=SourceRewriteTarget(file_path=str(timing), qualname="TimingPhase")
    )
    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        run_codemod((op,), paths=[tmp_path], apply=False)
    assert "TimingPhase.member_named" in str(exc_info.value)
    assert "caller.py:" in str(exc_info.value)


def test_collapse_hollow_subclasses_reports_exact_declared_family_api_callsite(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    _write_declared_family_stub(pkg)
    targets = pkg / "targets.py"
    targets.write_text(
        """
from pkg.family import DeclaredFamily


class Target(DeclaredFamily, declared_name=None):
    def __init__(self, label: str = "") -> None:
        self.label = label


class MixedTarget(Target, declared_name=None):
    pass


class AlphaTarget(MixedTarget):
    label = "alpha"


class BetaTarget(MixedTarget):
    label = "beta"
""",
        encoding="utf-8",
    )
    caller = pkg / "caller.py"
    caller.write_text(
        """
from pkg.targets import Target


def discover(cap: str):
    return Target.members_with(cap)
""",
        encoding="utf-8",
    )

    op = CollapseHollowSubclassesOperation(
        target=SourceRewriteTarget(file_path=str(targets), qualname="MixedTarget")
    )
    with pytest.raises(CodemodPlanPreflightError) as exc_info:
        run_codemod((op,), paths=[tmp_path], apply=False)
    assert "Target.members_with" in str(exc_info.value)
    assert "caller.py:" in str(exc_info.value)
