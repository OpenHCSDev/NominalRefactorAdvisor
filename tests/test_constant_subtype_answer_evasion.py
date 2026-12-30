"""Regression tests for ConstantSubtypeAnswerDetector ast.Compare/Match and disjoint-interval numeric evasion."""

from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, parse_python_modules
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, ExecutableRecipeEvaluation
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocations import ConstantSubtypeAnswerDetector
from nominal_refactor_advisor.patterns import PatternId


def _write_tree(root: Path, files: dict[str, str]) -> ParsedModuleSet:
    for rel, content in files.items():
        target = root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return parse_python_modules(root)


def test_disjoint_interval_numeric_subtype_answer_caught_while_arithmetic_use_spared(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/atoms.py": """
from abc import ABC, abstractmethod
from dataclasses import dataclass

class AtomOrigin(ABC):
    @property
    @abstractmethod
    def lever_arm_radius(self) -> float: ...

@dataclass(frozen=True)
class InputHeavyAtom(AtomOrigin):
    @property
    def lever_arm_radius(self) -> float:
        return 0.0

@dataclass(frozen=True)
class GeneratedPolarHydrogen(AtomOrigin):
    bond_length: float = 1.0

    @property
    def lever_arm_radius(self) -> float:
        return self.bond_length + 1.0e-6

def record_prepared_kind(origin: AtomOrigin) -> str:
    if origin.lever_arm_radius > 0.0:
        return "polar_h"
    return "heavy"

def select_heavy_origins(origins: list[AtomOrigin]) -> list[AtomOrigin]:
    return [origin for origin in origins if origin.lever_arm_radius == 0.0]

def compute_rotational_torque(origin: AtomOrigin, force: float) -> float:
    if origin.lever_arm_radius > 0.0:
        return force * origin.lever_arm_radius
    return 0.0
""",
        },
    )
    detector = ConstantSubtypeAnswerDetector()
    findings = detector.detect(modules, DetectorConfig())
    assert len(findings) == 1
    finding = findings[0]
    assert finding.pattern_id == PatternId.CONSTANT_SUBTYPE_ANSWER
    consumer_symbols = {loc.symbol for loc in finding.metrics.consumer_locations}
    assert consumer_symbols == {"record_prepared_kind", "select_heavy_origins"}
    assert "compute_rotational_torque" not in consumer_symbols

    snapshot = CodemodSourceSnapshot.from_modules(modules)
    evaluation = detector.evaluate_recipe_for_finding(finding, snapshot)
    assert not isinstance(evaluation, ExecutableRecipeEvaluation)


def test_non_disjoint_positive_offsets_do_not_false_fire(tmp_path: Path) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/shapes.py": """
from abc import ABC, abstractmethod
from dataclasses import dataclass

class PaddedExtent(ABC):
    @property
    @abstractmethod
    def extent(self) -> float: ...

@dataclass(frozen=True)
class BoxExtent(PaddedExtent):
    width: float = 2.0

    @property
    def extent(self) -> float:
        return self.width + 1.0

@dataclass(frozen=True)
class CircleExtent(PaddedExtent):
    radius: float = 3.0

    @property
    def extent(self) -> float:
        return self.radius + 2.0

def is_nonempty(item: PaddedExtent) -> bool:
    if item.extent > 0.0:
        return True
    return False
""",
        },
    )
    findings = ConstantSubtypeAnswerDetector().detect(modules, DetectorConfig())
    assert findings == []


def test_string_compare_membership_and_match_caught_while_peer_equality_spared(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/blocks.py": """
class BlockSpec:
    kind = "base"

class VisionBlock(BlockSpec):
    kind = "vision"

class TabularBlock(BlockSpec):
    kind = "tabular"

def select_encoder(block: BlockSpec) -> int:
    if block.kind == "vision":
        return 1
    return 0

def supports_supervised(block: BlockSpec) -> bool:
    if block.kind in ("vision", "tabular"):
        return True
    return False

def describe_block(block: BlockSpec) -> str:
    match block.kind:
        case "vision":
            return "img"
        case _:
            return "other"

def same_kind(left: BlockSpec, right: BlockSpec) -> bool:
    if left.kind == right.kind:
        return True
    return False
""",
        },
    )
    findings = ConstantSubtypeAnswerDetector().detect(modules, DetectorConfig())
    assert len(findings) == 1
    finding = findings[0]
    assert finding.pattern_id == PatternId.CONSTANT_SUBTYPE_ANSWER
    consumer_symbols = {loc.symbol for loc in finding.metrics.consumer_locations}
    assert consumer_symbols == {"select_encoder", "supports_supervised", "describe_block"}
    assert "same_kind" not in consumer_symbols


def test_integer_constant_equality_detected_and_pushes_cleanly_while_arithmetic_spared(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/tiers.py": """
class TierSpec:
    rank = 0

class PriorityTierSpec(TierSpec):
    rank = 1

def tier_badge(spec: TierSpec) -> str:
    if spec.rank == 1:
        return "priority"
    return "standard"
""",
        },
    )
    detector = ConstantSubtypeAnswerDetector()
    findings = detector.detect(modules, DetectorConfig())
    assert len(findings) == 1
    finding = findings[0]
    assert finding.pattern_id == PatternId.CONSTANT_SUBTYPE_ANSWER
    assert {loc.symbol for loc in finding.metrics.consumer_locations} == {"tier_badge"}

    snapshot = CodemodSourceSnapshot.from_modules(modules)
    evaluation = detector.evaluate_recipe_for_finding(finding, snapshot)
    assert isinstance(evaluation, ExecutableRecipeEvaluation)
    simulated = evaluation.recipe.simulate(snapshot)
    assert simulated.is_clean
    rewritten = simulated.simulation.rewritten_source(str((tmp_path / "pkg/tiers.py").resolve()))
    assert "def tier_badge(self) -> str:" in rewritten
    assert "rank =" not in rewritten


def test_stateless_mro_projection_squared_offset_and_unhandled_expr(
    tmp_path: Path,
) -> None:
    modules = _write_tree(
        tmp_path,
        {
            "pkg/__init__.py": "",
            "pkg/energy.py": """
from dataclasses import dataclass

@dataclass(frozen=True)
class EnergyTerm:
    scale: float = 0.0

    @property
    def penalty_floor(self) -> float:
        return 0.0

@dataclass(frozen=True)
class ActiveEnergyTerm(EnergyTerm):
    @property
    def penalty_floor(self) -> float:
        return (self.scale ** 2) + 0.25

def evaluate_term(term: EnergyTerm) -> str:
    if term.penalty_floor > 0.0:
        return "active"
    return "idle"
""",
        },
    )
    findings = ConstantSubtypeAnswerDetector().detect(modules, DetectorConfig())
    assert len(findings) == 1
    assert findings[0].pattern_id == PatternId.CONSTANT_SUBTYPE_ANSWER
    assert {loc.symbol for loc in findings[0].metrics.consumer_locations} == {"evaluate_term"}
