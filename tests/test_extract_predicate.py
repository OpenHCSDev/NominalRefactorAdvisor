from __future__ import annotations

from pathlib import Path
import textwrap
import pytest

from nominal_refactor_advisor.codemod_cli import (
    extract_predicate_operation,
    extract_predicate_to_owner_operation,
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



def test_extract_predicate_to_owner_moves_foreign_receiver_preserving_short_circuit(
    tmp_path: Path,
) -> None:
    """99939: move sitting: Round predicate onto Round preserving short-circuit order."""
    _write(tmp_path, "practice/__init__.py", "")
    round_mod = _write(
        tmp_path,
        "practice/round.py",
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Round:
            kinds: tuple[str, ...]
            seeds: int
            samples: int
        """,
    )
    rollout = _write(
        tmp_path,
        "practice/rollout.py",
        """
        from practice.round import Round

        def reject_round(sitting: Round) -> bool:
            if len(sitting.kinds) != 1 or sitting.seeds != 1 or sitting.samples < 2:
                return True
            return False
        """,
    )

    result = run_codemod(
        extract_predicate_to_owner_operation(
            rollout,
            "practice.round.Round",
            "len(sitting.kinds) != 1 or sitting.seeds != 1 or sitting.samples < 2",
            "has_invalid_group_shape",
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    updated_round = round_mod.read_text(encoding="utf-8")
    updated_rollout = rollout.read_text(encoding="utf-8")
    assert "def has_invalid_group_shape(self) -> bool:" in updated_round
    assert (
        "return len(self.kinds) != 1 or self.seeds != 1 or self.samples < 2"
        in updated_round
    )
    assert "if sitting.has_invalid_group_shape():" in updated_rollout


def test_extract_predicate_to_owner_disambiguates_qualified_owner_and_rejects_wrong_type(
    tmp_path: Path,
) -> None:
    """99939: bare Verdict is ambiguous; practice.admission.Verdict succeeds; practice.key.Verdict rejects."""
    _write(tmp_path, "practice/__init__.py", "")
    admission_mod = _write(
        tmp_path,
        "practice/admission.py",
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Verdict:
            judge: str
            checks: int

            def covers(self, minimum: int) -> bool:
                return self.checks >= minimum
        """,
    )
    _write(
        tmp_path,
        "practice/key.py",
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Verdict:
            token: str
        """,
    )
    rollout = _write(
        tmp_path,
        "practice/rollout.py",
        """
        from practice import admission

        def check_verdict(verdict: admission.Verdict, min_checks: int) -> bool:
            if bool(verdict.judge) and verdict.checks >= min_checks:
                return verdict.covers(min_checks)
            return False
        """,
    )

    with pytest.raises(ValueError, match="ambiguous"):
        run_codemod(
            extract_predicate_to_owner_operation(
                rollout,
                "Verdict",
                "bool(verdict.judge) and verdict.checks >= min_checks",
                "has_provenance",
            ),
            paths=(tmp_path,),
            apply=False,
        )

    with pytest.raises(ValueError, match="practice.admission.Verdict"):
        run_codemod(
            extract_predicate_to_owner_operation(
                rollout,
                "practice.key.Verdict",
                "bool(verdict.judge) and verdict.checks >= min_checks",
                "has_provenance",
            ),
            paths=(tmp_path,),
            apply=False,
        )

    result = run_codemod(
        extract_predicate_to_owner_operation(
            rollout,
            "practice.admission.Verdict",
            "bool(verdict.judge) and verdict.checks >= min_checks",
            "has_provenance",
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    updated_admission = admission_mod.read_text(encoding="utf-8")
    updated_rollout = rollout.read_text(encoding="utf-8")
    assert "def has_provenance(self, min_checks: int) -> bool:" in updated_admission
    assert "return bool(self.judge) and self.checks >= min_checks" in updated_admission
    assert "if verdict.has_provenance(min_checks):" in updated_rollout


def test_extract_predicate_to_owner_rejects_unproved_receiver_binding(
    tmp_path: Path,
) -> None:
    """99939: unannotated receiver cannot be proved to bind to declared owner."""
    _write(tmp_path, "practice/__init__.py", "")
    _write(
        tmp_path,
        "practice/round.py",
        """
        class Round:
            samples: int = 0
        """,
    )
    rollout = _write(
        tmp_path,
        "practice/rollout.py",
        """
        def check(sitting) -> bool:
            return sitting.samples < 2
        """,
    )

    with pytest.raises(ValueError, match="cannot prove receiver"):
        run_codemod(
            extract_predicate_to_owner_operation(
                rollout,
                "practice.round.Round",
                "sitting.samples < 2",
                "too_small",
            ),
            paths=(tmp_path,),
            apply=False,
        )


def test_extract_predicate_to_owner_same_file_and_cli_verb(tmp_path: Path) -> None:
    """99939: works when consumer and owner live in the same file, and parses via CLI verb."""
    _write(tmp_path, "pkg/__init__.py", "")
    mod = _write(
        tmp_path,
        "pkg/shapes.py",
        """
        from dataclasses import dataclass

        @dataclass(frozen=True)
        class Box:
            width: int
            height: int

        def is_flat(item: Box) -> bool:
            return item.width == 0 or item.height == 0
        """,
    )

    result = run_codemod(
        extract_predicate_to_owner_operation(
            mod,
            "Box",
            "item.width == 0 or item.height == 0",
            "is_degenerate",
        ),
        paths=(tmp_path,),
        apply=True,
    )
    assert result.applied
    updated = mod.read_text(encoding="utf-8")
    assert "def is_degenerate(self) -> bool:" in updated
    assert "return self.width == 0 or self.height == 0" in updated
    assert "return item.is_degenerate()" in updated
