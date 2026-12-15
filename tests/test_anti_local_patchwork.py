"""Tests for anti-local-patchwork upgrades: misplaced_carrier_field, relocation hints, literal_sentinel_coercion."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, parse_python_modules
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._iden_boundary_laws import MisplacedCarrierFieldDetector
from nominal_refactor_advisor.detectors._literal_sentinel import LiteralSentinelCoercionDetector
from nominal_refactor_advisor.detectors._relocations import OptionalFieldTrampolineDetector
from nominal_refactor_advisor.diff_base import newly_introduced_type_widening_findings
from nominal_refactor_advisor.patterns import PatternId


def _write_tree(root: Path, files: dict[str, str]) -> ParsedModuleSet:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return parse_python_modules(root)


def test_misplaced_carrier_field_flags_upper_layer_only_fields_and_skips_pure_dtos(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/core/__init__.py": "",
            "pkg/core/plan.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class CompiledStepPlan:
    step_id: str
    input_memory_type: str | None = None
    output_memory_type: str | None = None
    device_assignment: str | None = None
""",
            "pkg/core/runner.py": """
from pkg.core.plan import CompiledStepPlan

def run_step(plan: CompiledStepPlan) -> str:
    return plan.step_id
""",
            "pkg/array_steps/__init__.py": "",
            "pkg/array_steps/exec.py": """
from pkg.core.plan import CompiledStepPlan

def prepare_array(plan: CompiledStepPlan) -> tuple[str | None, str | None]:
    return plan.input_memory_type, plan.output_memory_type
""",
            "pkg/payload/__init__.py": "",
            "pkg/payload/io.py": """
from pkg.core.plan import CompiledStepPlan

def pick_device(plan: CompiledStepPlan) -> str | None:
    return plan.device_assignment
""",
            "pkg/models/__init__.py": "",
            "pkg/models/dto.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class PureUserDto:
    user_handle: str
    display_label: str
""",
            "pkg/ui/__init__.py": "",
            "pkg/ui/view.py": """
from pkg.models.dto import PureUserDto

def render(dto: PureUserDto) -> str:
    return f"{dto.user_handle}: {dto.display_label}"
""",
        },
    )
    detector = MisplacedCarrierFieldDetector()
    findings = detector.detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    assert len(findings) == 1
    finding = findings[0]
    assert finding.pattern_id == PatternId.MISPLACED_CARRIER_FIELD
    assert "CompiledStepPlan" in finding.summary
    assert "input_memory_type" in finding.summary
    assert "output_memory_type" in finding.summary
    assert "device_assignment" in finding.summary
    assert "pkg.array_steps" in finding.summary
    assert "pkg.payload" in finding.summary
    assert "PureUserDto" not in finding.summary


def test_type_widening_and_trampoline_prescriptions_recommend_relocation(
    tmp_path: Path,
) -> None:
    base_root = tmp_path / "base"
    head_root = tmp_path / "head"

    base_files = {
        "pkg/__init__.py": "",
        "pkg/core/__init__.py": "",
        "pkg/core/plan.py": """
from dataclasses import dataclass

@dataclass
class CompiledStepPlan:
    step_id: str
    input_device: str | None = None

    def with_input_device(self, on_device):
        if self.input_device is not None:
            return on_device(self.input_device)
        return None
""",
        "pkg/array_steps/__init__.py": "",
        "pkg/array_steps/exec.py": """
def bind(plan):
    return plan.input_device
""",
        "pkg/payload/__init__.py": "",
        "pkg/payload/io.py": """
def dispatch(plan, fn):
    return plan.with_input_device(fn)
""",
    }
    head_files = dict(base_files)
    head_files["pkg/core/plan.py"] = base_files["pkg/core/plan.py"].replace(
        "input_device: str | None = None",
        "input_device: object = None",
    )

    base_mods = _write_tree(base_root, base_files)
    head_mods = _write_tree(head_root, head_files)

    widening = newly_introduced_type_widening_findings(
        repo_root=head_root,
        head_modules=head_mods,
        base_modules=base_mods,
        changed_files=("pkg/core/plan.py",),
    )
    assert len(widening) == 1
    assert widening[0].pattern_id == PatternId.TYPE_ANNOTATION_WIDENING_ESCAPE
    assert "pkg.array_steps" in widening[0].summary
    assert "relocate" in widening[0].summary.lower()

    trampoline = OptionalFieldTrampolineDetector().detect_focused_report_scope(
        base_mods, DetectorConfig(), lambda _p: True
    )
    assert len(trampoline) == 1
    assert trampoline[0].pattern_id == PatternId.OPTIONAL_FIELD_TRAMPOLINE
    assert "pkg.array_steps" in trampoline[0].summary
    assert "pkg.payload" in trampoline[0].summary
    assert "relocate" in trampoline[0].summary.lower()


def test_literal_sentinel_coercion_detects_cross_stratum_enum_and_skips_dunders(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/array_steps/__init__.py": "",
            "pkg/array_steps/enums.py": """
from enum import StrEnum

class MemoryType(StrEnum):
    NUMPY = "numpy"
    TORCH = "torch"
""",
            "pkg/array_steps/consumer.py": """
def read_mem(plan):
    return plan.effective_memory_type
""",
            "pkg/core/__init__.py": "",
            "pkg/core/plan.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class CompiledStepPlan:
    input_memory_type: str | None = None
    retry_budget: int | None = None
    label: str | None = None

    @property
    def effective_memory_type(self) -> str:
        return "numpy" if self.input_memory_type is None else self.input_memory_type

    @property
    def effective_retry_budget(self) -> int:
        if self.retry_budget is None:
            return -1
        return self.retry_budget

    @property
    def safe_label(self) -> str:
        return self.label or ""

    def __str__(self) -> str:
        return self.label or ""
""",
        },
    )
    findings = LiteralSentinelCoercionDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    symbols = {f.evidence[0].symbol: f for f in findings}
    assert "CompiledStepPlan.effective_memory_type" in symbols
    assert "CompiledStepPlan.effective_retry_budget" in symbols
    assert "CompiledStepPlan.safe_label" in symbols
    assert "CompiledStepPlan.__str__" not in symbols

    mem_finding = symbols["CompiledStepPlan.effective_memory_type"]
    assert mem_finding.pattern_id == PatternId.LITERAL_SENTINEL_COERCION
    assert "MemoryType.NUMPY" in mem_finding.summary
    assert "pkg.array_steps" in mem_finding.summary
    assert "relocate" in mem_finding.summary.lower()
