from __future__ import annotations

import ast
from dataclasses import replace
from pathlib import Path

from nominal_refactor_advisor.ast_tools import AstParentIndex, parse_python_module_roots
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocations import OwnStateBranchAnswerDetector
from nominal_refactor_advisor.models import DeclaredBasePick, OwnStateBranchAnswerMetrics
from nominal_refactor_advisor.codemod_runtime import RejectedRecipeEvaluation
from nominal_refactor_advisor.refactors.own_state_branch_answer import (
    OwnStateBranchAnswerOperation,
    _is_in_annotation_or_type_check,
)


def test_generic_base_subscript_and_cast_treated_as_type_references() -> None:
    tree = ast.parse(
        """
from typing import Generic, TypeVar, cast
T = TypeVar("T")
class Base(Generic[T]):
    pass
class Record:
    pass
class Parser(Base[Record]):
    pass
class NestedParser(Base[list[Record]]):
    pass
class DirectSub(Record):
    pass
def f(x: object) -> Record:
    return cast(Record, x)
"""
    )
    parents = AstParentIndex.of(tree)
    by_line = {
        node.lineno: node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "Record" and isinstance(node.ctx, ast.Load)
    }
    assert _is_in_annotation_or_type_check(by_line[8], parents) is True
    assert _is_in_annotation_or_type_check(by_line[10], parents) is True
    assert _is_in_annotation_or_type_check(by_line[12], parents) is False
    assert _is_in_annotation_or_type_check(by_line[15], parents) is True


def test_own_state_branch_answer_succeeds_with_generic_base_subscript_and_cast(
    tmp_path: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/record.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class MetricRecord:
    val: float | None = None

    def is_present(self) -> bool:
        return self.val is not None
""",
        "pkg/consumer.py": """from typing import Generic, TypeVar, cast
from pkg.record import MetricRecord

T = TypeVar("T")

class GenericHolder(Generic[T]):
    pass

class MetricHolder(GenericHolder[MetricRecord]):
    pass

def make_metric(v: float | None) -> MetricRecord:
    return MetricRecord(val=v)

def coerce_metric(x: object) -> MetricRecord:
    return cast(MetricRecord, x)

def describe_metric(rec: MetricRecord) -> str:
    if rec.is_present():
        return "present"
    return "absent"
""",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    modules = parse_python_module_roots((tmp_path,))
    detector = OwnStateBranchAnswerDetector()
    findings = detector.detect(modules, DetectorConfig())
    assert len(findings) == 1
    finding = findings[0]
    assert isinstance(finding.metrics, OwnStateBranchAnswerMetrics)
    finding_with_pick = replace(
        finding,
        metrics=finding.metrics.with_base_pick(
            DeclaredBasePick(
                name="PresentMetricRecord",
                judgement="MetricRecord with a present value.",
            )
        ),
    )
    snapshot = CodemodSourceSnapshot.from_modules(modules, (finding_with_pick,))
    evaluation = detector.evaluate_recipe_for_finding(finding_with_pick, snapshot)
    assert evaluation.recipe is not None
    assert any(
        isinstance(op, OwnStateBranchAnswerOperation) for op in evaluation.recipe.operations
    )


def test_own_state_branch_answer_class_attr_binding_gives_consumer_subtype_prescription(
    tmp_path: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/record.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class NcmMeasurements:
    val_fiber_collapse_rate: float | None = None

    def fiber_collapsed(self) -> bool:
        return self.val_fiber_collapse_rate is not None and self.val_fiber_collapse_rate > 0.5
""",
        "pkg/parsers.py": """from typing import Generic, TypeVar
from pkg.record import NcmMeasurements

T = TypeVar("T")

class ReceiptLogParser(Generic[T]):
    record_type: type[T]

class Stage5GeneratorLogParser(ReceiptLogParser[NcmMeasurements]):
    record_type = NcmMeasurements
""",
        "pkg/checks.py": """from pkg.record import NcmMeasurements

def check_record(last: NcmMeasurements) -> str:
    if last.fiber_collapsed():
        return "collapsed"
    return "ok"
""",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    modules = parse_python_module_roots((tmp_path,))
    detector = OwnStateBranchAnswerDetector()
    findings = detector.detect(modules, DetectorConfig())
    assert len(findings) == 1
    snapshot = CodemodSourceSnapshot.from_modules(modules, findings)
    evaluation = detector.evaluate_recipe_for_finding(findings[0], snapshot)
    assert isinstance(evaluation, RejectedRecipeEvaluation)
    assert "Stage5GeneratorLogParser.record_type" in evaluation.reason
    assert "consumer-owned `NcmMeasurements` subtype" in evaluation.reason
    assert ":9 " not in evaluation.reason


def test_own_state_branch_answer_annotated_class_attr_binding_gives_prescription(
    tmp_path: Path,
) -> None:
    files = {
        "pkg/__init__.py": "",
        "pkg/record.py": """from dataclasses import dataclass

@dataclass(frozen=True)
class NcmMeasurements:
    val_multi_pass_delta: float | None = None

    def multi_pass_regressed(self) -> bool:
        return self.val_multi_pass_delta is not None and self.val_multi_pass_delta > 0.0
""",
        "pkg/parsers.py": """from typing import ClassVar, Generic, TypeVar
from pkg.record import NcmMeasurements

T = TypeVar("T")

class ReceiptLogParser(Generic[T]):
    pass

class Stage5Parser(ReceiptLogParser[NcmMeasurements]):
    record_type: ClassVar[type[NcmMeasurements]] = NcmMeasurements
""",
        "pkg/checks.py": """from pkg.record import NcmMeasurements

def check_record(last: NcmMeasurements) -> str:
    if last.multi_pass_regressed():
        return "regressed"
    return "ok"
""",
    }
    for rel, content in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    modules = parse_python_module_roots((tmp_path,))
    detector = OwnStateBranchAnswerDetector()
    findings = detector.detect(modules, DetectorConfig())
    assert len(findings) == 1
    snapshot = CodemodSourceSnapshot.from_modules(modules, findings)
    evaluation = detector.evaluate_recipe_for_finding(findings[0], snapshot)
    assert isinstance(evaluation, RejectedRecipeEvaluation)
    assert "Stage5Parser.record_type" in evaluation.reason
    assert "consumer-owned `NcmMeasurements` subtype" in evaluation.reason
