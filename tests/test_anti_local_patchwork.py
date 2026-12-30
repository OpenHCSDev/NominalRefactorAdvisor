"""Tests for anti-local-patchwork upgrades: misplaced_carrier_field, relocation hints, literal_sentinel_coercion."""

from __future__ import annotations

from pathlib import Path
from nominal_refactor_advisor.detectors._consolidated_detectors_1 import OwnedSingleDispatchDetector
from nominal_refactor_advisor.detectors._anti_cheat_seals import DynamicClassFactoryDetector
from nominal_refactor_advisor.detectors._consolidated_detectors_6 import ShadowDeclaredFamilyDetector
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.leverage import _LeverageContext, _find_dead_classes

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


def test_misplaced_carrier_field_not_fooled_by_fstring_summary_reads(tmp_path: Path) -> None:
    """Inert f-string/str/repr summary reads in lower layer cannot mask upper-layer-only fields."""
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/studio/__init__.py": "",
            "pkg/studio/forms.py": """
from dataclasses import dataclass

@dataclass
class StudioFlatForm:
    complex_id: str = "1hsg"
    forli_entropy_penalty: float = 0.35
    metal_half_width: float = 0.25

def render_title(fm: StudioFlatForm) -> str:
    cid = fm.complex_id
    return f"{cid} (FO={fm.forli_entropy_penalty:.2f}, mw={fm.metal_half_width:.2f})"
""",
            "pkg/physics/__init__.py": "",
            "pkg/physics/bridge.py": """
from pkg.studio.forms import StudioFlatForm

def compute_hydration_term(fm: StudioFlatForm) -> float:
    return fm.forli_entropy_penalty * 2.0 + fm.metal_half_width
""",
        },
    )
    findings = MisplacedCarrierFieldDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    assert len(findings) == 1
    assert "forli_entropy_penalty" in findings[0].summary
    assert "metal_half_width" in findings[0].summary


def test_value_registry_shadow_side_table_detected(tmp_path: Path) -> None:
    """Runtime .register(...) choice registries mapped to leaf constructors of an existing nominal hierarchy are caught."""

    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/domain/__init__.py": "",
            "pkg/domain/hydration.py": """
from abc import ABC
from dataclasses import dataclass

class HydrationModel(ABC):
    pass

@dataclass(frozen=True)
class DryHydrationModel(HydrationModel):
    scale: float = 0.0

@dataclass(frozen=True)
class CoupledHydrationModel(HydrationModel):
    entropy: float = 0.35
""",
            "pkg/studio/__init__.py": "",
            "pkg/studio/choices.py": """
class ChoiceAxis:
    def __init__(self, name: str) -> None:
        self.name = name
    def register(self, item: object) -> object:
        return item

HydrationChoice = ChoiceAxis("hydration")
DryChoice = HydrationChoice.register("dry")
CoupledChoice = HydrationChoice.register("coupled")
""",
            "pkg/studio/bridge.py": """
from pkg.domain.hydration import CoupledHydrationModel, DryHydrationModel
from pkg.studio.choices import CoupledChoice, DryChoice

_HYDRATION_BUILDERS = {
    DryChoice: lambda _fm: DryHydrationModel(),
    CoupledChoice: lambda fm: CoupledHydrationModel(entropy=fm),
}
""",
        },
    )
    findings = ShadowDeclaredFamilyDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    assert any(
        f.pattern_id == PatternId.SHADOW_DECLARED_FAMILY_SIDE_TABLE
        and "HydrationChoice" in f.summary
        and "HydrationModel" in f.summary
        for f in findings
    ), findings


def test_dead_class_catches_passive_tuple_sink_and_respects_external_subclass_kwargs(tmp_path: Path) -> None:
    """Passive tuple helper writing an unread attribute does not mask dead classes; external shows=(...) hooks are respected."""

    _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/views.py": """
from some_uninstalled_ui_lib import ExternalDeclaredViews, ExternalWidget

class LiveRegisteredEditor(ExternalDeclaredViews, ExternalWidget, shows=(bool,)):
    pass

class GamedDeadClassA:
    pass

class GamedDeadClassB:
    pass

def _dummy_tuple() -> tuple[type, ...]:
    return (GamedDeadClassA, GamedDeadClassB)

class HostController:
    def __init__(self) -> None:
        self._unread_sink = _dummy_tuple()

    def run(self) -> int:
        return 42

def entry() -> int:
    return HostController().run()
""",
        },
    )
    index = RepositoryQueryIndex.load(tmp_path, include_tests=True)
    ctx = _LeverageContext.build(index, ())
    dead = _find_dead_classes(ctx, (), dead_module_names=frozenset(), excluded_specs=frozenset())
    dead_repr = " ".join(repr(item) for item in dead)
    assert "GamedDeadClassA" in dead_repr
    assert "GamedDeadClassB" in dead_repr
    assert "LiveRegisteredEditor" not in dead_repr


def test_dynamic_class_factory_catches_builtins_build_class(tmp_path: Path) -> None:
    """Direct builtins.__build_class__ calls cannot bypass DynamicClassFactoryDetector."""

    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/launder.py": """
import builtins

class BasePolicy:
    pass

LaunderedPolicy = builtins.__build_class__(lambda ns: None, "LaunderedPolicy", BasePolicy)
""",
        },
    )
    findings = DynamicClassFactoryDetector().detect_focused_report_scope(
        modules,
        DetectorConfig(),
        lambda p: True,
    )
    assert any("LaunderedPolicy" in f.summary and "__build_class__" in f.summary for f in findings)


def test_value_family_choice_menu_shadowing_declared_family_detected(tmp_path: Path) -> None:
    """ValueFamily choice menus projecting 1:1 into DeclaredFamily members without a dict table are flagged."""

    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/domain.py": """
class DeclaredFamily:
    pass

class BatchAugmentationPolicy(DeclaredFamily):
    pass

class IdentityBatchAugmentation(BatchAugmentationPolicy, declared_name="none"):
    pass

class MixupBatchAugmentation(BatchAugmentationPolicy, declared_name="mixup"):
    pass

class CutMixBatchAugmentation(BatchAugmentationPolicy, declared_name="cutmix"):
    pass
""",
            "pkg/forms.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class LearnerAugmentationChoice:
    declared_name: str

    @classmethod
    def register(cls, inst):
        return inst

NoAug = LearnerAugmentationChoice.register(LearnerAugmentationChoice("none"))
MixupAug = LearnerAugmentationChoice.register(LearnerAugmentationChoice("mixup"))
CutMixAug = LearnerAugmentationChoice.register(LearnerAugmentationChoice("cutmix"))
""",
        },
    )
    findings = ShadowDeclaredFamilyDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    assert any(
        "LearnerAugmentationChoice" in f.summary and "BatchAugmentationPolicy" in f.summary
        for f in findings
    ), [f.summary for f in findings]


def test_boolean_singledispatch_nonetype_laundering_detected(tmp_path: Path) -> None:
    """Boolean-returning @singledispatch over NoneType / type(None) is flagged as None-check laundering."""
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/editing.py": """
from functools import singledispatch
from types import NoneType

@singledispatch
def _is_held_optional_value(_value: object) -> bool:
    return True

@_is_held_optional_value.register(NoneType)
def _(_value: None) -> bool:
    return False
""",
        },
    )
    findings = LiteralSentinelCoercionDetector().detect_focused_report_scope(
        modules, DetectorConfig(), lambda _p: True
    )
    assert any("_is_held_optional_value" in f.summary and "launders" in f.summary for f in findings), [
        f.summary for f in findings
    ]


def test_owned_single_dispatch_ignores_fallback_duplicating_dummy_arms(tmp_path: Path) -> None:
    """Dummy @register arms that duplicate the fallback body cannot suppress OwnedSingleDispatchDetector."""
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/gamed_sd.py": """
from functools import singledispatch

@singledispatch
def extract_label(val: object) -> str:
    del val
    return ""

@extract_label.register(str)
def _(val: str) -> str:
    return val.strip()

@extract_label.register(int)
def _(val: int) -> str:
    del val
    return ""

@extract_label.register(float)
def _(val: float) -> str:
    del val
    return ""
""",
        },
    )
    findings = OwnedSingleDispatchDetector().detect_focused_report_scope(modules, DetectorConfig(), lambda _p: True)
    assert any("extract_label" in f.summary for f in findings)
