from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.analysis import DetectorConfig
from nominal_refactor_advisor.ast_tools import parse_python_modules
import nominal_refactor_advisor.class_mro as class_mro_module
from nominal_refactor_advisor.detectors._family_member_flattened_to_builtin import (
    FamilyMemberFlattenedToBuiltinDetector,
)


def test_focused_precheck_skips_mro_for_non_colliding_families(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "base.py").write_text(
        "class Base:\n"
        "    kind: str | None = None\n"
        "    tag: str = 'base'\n"
    )
    (tmp_path / "pkg" / "leaves.py").write_text(
        "from pkg.base import Base\n"
        "class A(Base):\n"
        "    kind = 'alpha'\n"
        "    tag = 'a'\n"
        "class B(Base):\n"
        "    kind = 'beta'\n"
        "    tag = 'b'\n"
    )
    (tmp_path / "pkg" / "consumer.py").write_text(
        "from pkg.base import Base\n"
        "def render(x: Base) -> str:\n"
        "    return str(x.kind) + str(x.tag)\n"
    )

    modules = parse_python_modules(tmp_path)
    lp_calls = 0
    orig_lp = class_mro_module.ClassMroAuthority.lookup_prefix

    def counting_lp(self, symbol: str):
        nonlocal lp_calls
        lp_calls += 1
        return orig_lp(self, symbol)

    monkeypatch.setattr(class_mro_module.ClassMroAuthority, "lookup_prefix", counting_lp)

    target = (tmp_path / "pkg" / "leaves.py").resolve()
    findings = FamilyMemberFlattenedToBuiltinDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda p: p.resolve() == target
    )
    assert findings == []
    assert lp_calls == 0


def test_focused_precheck_still_detects_real_coercion_collision(tmp_path: Path) -> None:
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text("")
    (tmp_path / "pkg" / "base.py").write_text("class Base:\n    code = 0\n")
    (tmp_path / "pkg" / "leaves.py").write_text(
        "from pkg.base import Base\n"
        "class IntLeaf(Base):\n"
        "    code = 1\n"
        "class StrLeaf(Base):\n"
        "    code = '1'\n"
    )
    (tmp_path / "pkg" / "consumer.py").write_text(
        "from pkg.base import Base\n"
        "def render(x: Base) -> str:\n"
        "    return str(x.code)\n"
    )

    modules = parse_python_modules(tmp_path)
    target = (tmp_path / "pkg" / "leaves.py").resolve()
    findings = FamilyMemberFlattenedToBuiltinDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda p: p.resolve() == target
    )
    assert len(findings) == 1
    assert "code" in str(findings[0])
