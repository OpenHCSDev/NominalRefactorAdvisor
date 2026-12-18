from __future__ import annotations

from pathlib import Path
import textwrap
import pytest

from nominal_refactor_advisor.codemod_cli import (
    extract_predicate_operation,
    run_codemod,
)
from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
    RepeatedSiblingPredicateDetector,
)
import ast
from nominal_refactor_advisor.ast_tools import ParsedModule


def _write(root: Path, rel: str, text: str) -> Path:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def test_extract_predicate_static_helper_preserves_caller_returns_and_short_circuit(
    tmp_path: Path,
) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    policy = _write(
        tmp_path,
        "pkg/policy.py",
        """
        class CheckpointingMode:
            def min_free(self, free_bytes: int, model_bytes: int) -> int:
                if free_bytes <= 0 or model_bytes <= 0:
                    return 0
                return free_bytes + model_bytes

            def fits(self, free_bytes: int, model_bytes: int) -> bool:
                if free_bytes <= 0 or model_bytes <= 0:
                    return False
                return free_bytes >= model_bytes

            @classmethod
            def label(cls, free_bytes: int, model_bytes: int) -> str:
                if free_bytes <= 0 or model_bytes <= 0:
                    return "invalid"
                return "ok"
        """,
    )

    result = run_codemod(
        extract_predicate_operation(
            policy,
            "CheckpointingMode",
            "free_bytes <= 0 or model_bytes <= 0",
            "_has_nonpositive_bytes",
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    updated = policy.read_text(encoding="utf-8")
    assert "@staticmethod" in updated
    assert "def _has_nonpositive_bytes(free_bytes: int, model_bytes: int) -> bool:" in updated
    assert "return free_bytes <= 0 or model_bytes <= 0" in updated
    assert "if self._has_nonpositive_bytes(free_bytes, model_bytes):" in updated
    assert "if cls._has_nonpositive_bytes(free_bytes, model_bytes):" in updated
    assert "return 0" in updated
    assert "return False" in updated
    assert 'return "invalid"' in updated


def test_extract_predicate_classmethod_with_cls_attrs(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    policy = _write(
        tmp_path,
        "pkg/policy.py",
        """
        class Mode:
            base_floor: int = 0
            multiplier: float = 0.0

            @classmethod
            def min_free(cls) -> int:
                if cls.base_floor <= 0 and cls.multiplier <= 0.0:
                    return 0
                return cls.base_floor

            @classmethod
            def fits(cls) -> bool:
                if cls.base_floor <= 0 and cls.multiplier <= 0.0:
                    return True
                return False
        """,
    )

    result = run_codemod(
        extract_predicate_operation(
            policy,
            "Mode",
            "cls.base_floor <= 0 and cls.multiplier <= 0.0",
            "_is_unbounded",
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    updated = policy.read_text(encoding="utf-8")
    assert "def _is_unbounded(cls) -> bool:" in updated
    assert "if cls._is_unbounded():" in updated
    assert "return 0" in updated
    assert "return True" in updated


def test_extract_predicate_refuses_existing_member_or_missing_binding(tmp_path: Path) -> None:
    _write(tmp_path, "pkg/__init__.py", "")
    mod = _write(
        tmp_path,
        "pkg/mod.py",
        """
        class Box:
            def _taken(self) -> bool:
                return True

            def a(self, x: int, y: int) -> int:
                if x > 0 and y > 0:
                    return 1
                return 0

            def b(self, x: int, y: int) -> int:
                if x > 0 and y > 0:
                    return 2
                return 0
        """,
    )

    with pytest.raises(ValueError, match="already defines member"):
        run_codemod(
            extract_predicate_operation(mod, "Box", "x > 0 and y > 0", "_taken"),
            paths=(tmp_path,),
            apply=False,
        )


def test_repeated_sibling_predicate_detector_prescribes_extract_predicate(tmp_path: Path) -> None:
    mod = _write(
        tmp_path,
        "pkg/policy.py",
        """
        class CheckpointingMode:
            def a(self, free_bytes: int, model_bytes: int) -> int:
                if free_bytes <= 0 or model_bytes <= 0:
                    return 0
                return 1

            def b(self, free_bytes: int, model_bytes: int) -> bool:
                if free_bytes <= 0 or model_bytes <= 0:
                    return False
                return True

            def c(self, free_bytes: int, model_bytes: int) -> str:
                if free_bytes <= 0 or model_bytes <= 0:
                    return "no"
                return "yes"
        """,
    )
    text = mod.read_text(encoding="utf-8")
    parsed = ParsedModule(path=mod, module_name="pkg.policy", module=ast.parse(text), source=text)
    detector = RepeatedSiblingPredicateDetector()
    findings = detector._findings_for_module(parsed, None)  # type: ignore[arg-type]
    assert len(findings) == 1
    assert "nra codemod extract-predicate" in findings[0].summary
    assert "CheckpointingMode" in findings[0].summary


def test_extract_predicate_refuses_when_optional_narrowing_would_be_lost(tmp_path: Path) -> None:
    """Reproduces DeviceHardwareEnvelope (82614): guard narrows Optional for following dereferences."""
    _write(tmp_path, "pkg/__init__.py", "")
    mod = _write(
        tmp_path,
        "pkg/env.py",
        """
        class DeviceHardwareEnvelope:
            def micro_rows(self) -> int:
                if self.stage._hardware_envelope is None or self.device.type != "cuda":
                    return 1
                return self.stage._hardware_envelope.state.micro_rows

            def patch_budget(self) -> int:
                if self.stage._hardware_envelope is None or self.device.type != "cuda":
                    return 0
                return self.stage._hardware_envelope.total_vram_bytes(self.device)
        """,
    )
    op = extract_predicate_operation(
        mod,
        "DeviceHardwareEnvelope",
        'self.stage._hardware_envelope is None or self.device.type != "cuda"',
        "_uses_cpu_limits",
    )
    with pytest.raises(ValueError, match="lose Optional/type narrowing"):
        run_codemod(op, paths=(tmp_path,), apply=False)


def test_sibling_predicate_detector_advises_returning_narrowed_value_not_bool_codemod() -> None:
    import ast
    from nominal_refactor_advisor.ast_tools import ParsedModule
    from nominal_refactor_advisor.detectors._base import DetectorConfig
    from nominal_refactor_advisor.detectors._mode_bag_and_sibling_predicate import (
        RepeatedSiblingPredicateDetector,
    )

    src = (
        "class DeviceHardwareEnvelope:\n"
        "    def micro_rows(self) -> int:\n"
        "        if self.stage._hardware_envelope is None or self.device.type != 'cuda':\n"
        "            return 1\n"
        "        return self.stage._hardware_envelope.state.micro_rows\n"
        "\n"
        "    def patch_budget(self) -> int:\n"
        "        if self.stage._hardware_envelope is None or self.device.type != 'cuda':\n"
        "            return 0\n"
        "        return self.stage._hardware_envelope.total_vram_bytes(self.device)\n"
        "\n"
        "    def reserve(self) -> int:\n"
        "        if self.stage._hardware_envelope is None or self.device.type != 'cuda':\n"
        "            return 0\n"
        "        return self.stage._hardware_envelope.reserve_bytes\n"
    )
    parsed = ParsedModule(path=Path("pkg/env.py"), module_name="pkg.env", module=ast.parse(src), source=src)
    findings = RepeatedSiblingPredicateDetector()._findings_for_module(
        parsed, DetectorConfig()
    )
    assert len(findings) == 1
    assert "returns the narrowed value" in findings[0].summary
    assert "nra codemod extract-predicate" not in findings[0].summary
