"""Slop that moved out of the older detectors' sight: declared-name type tests, erased
decode records, spellings that coincide across families, and the fold that realigns them."""

from pathlib import Path

import pytest

from nominal_refactor_advisor.analysis import analyze_path
from nominal_refactor_advisor.codemod import FindingRecipeEvaluator
from nominal_refactor_advisor.detectors._restated_facts import (
    CoincidentSpellingDetector,
    ErasedDecodeRecordDetector,
    OwnTypeTestDetector,
)
from nominal_refactor_advisor.patterns import PatternId

FAMILY = '''
class DeclaredFamily:
    declared_name = None

    def __init_subclass__(cls, declared_name=None, **kwargs):
        super().__init_subclass__(**kwargs)
        cls.declared_name = declared_name


class AnthropicBlock(DeclaredFamily, declared_name=None):
    pass


class TextBlock(AnthropicBlock, declared_name="text"):
    pass


class ToolUseBlock(AnthropicBlock, declared_name="tool_use"):
    pass


class ContentPart(DeclaredFamily, declared_name=None):
    pass


class TextContentPart(ContentPart, declared_name="text"):
    pass
'''

COINCIDENT = '''
from pkg.family import TextContentPart, ToolUseBlock


def read(block):
    if block.get("type") == TextContentPart.declared_name:
        return block.get("text")
    if block.get("type") == ToolUseBlock.declared_name:
        return block.get("name")
    return None


def kinds(block):
    return block.get("type") in (TextContentPart.declared_name, ToolUseBlock.declared_name)
'''

SAME_FAMILY = '''
from pkg.family import TextBlock, ToolUseBlock


def read(block):
    return block.get("type") in (TextBlock.declared_name, ToolUseBlock.declared_name)
'''

ERASED = '''
from dataclasses import dataclass


@dataclass(frozen=True)
class _ReadBRecord:
    type: object = None
    text: object = None


@dataclass(frozen=True)
class _SharedRecord:
    text: object = None


def read(b):
    decoded = _ReadBRecord(type=b.get("type"), text=b.get("text"))
    return decoded.text


def first(b):
    return _SharedRecord(text=b.get("text")).text


def second(b):
    return _SharedRecord(text=b["text"]).text
'''


def _package(tmp_path: Path, consumer: str) -> Path:
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "family.py").write_text(FAMILY)
    (package / "consumer.py").write_text(consumer)
    return package


def _findings(path: Path, detector: type):
    detector_id = detector.effective_detector_id()
    return [finding for finding in analyze_path(path) if finding.detector_id == detector_id]


@pytest.mark.parametrize("detector", (CoincidentSpellingDetector, ErasedDecodeRecordDetector))
def test_every_finding_states_fact_and_owner_and_is_certified(detector):
    spec = detector.finding_spec
    assert spec.certification.value == "certified"
    assert detector.restated.fact in spec.why
    assert detector.restated.owner in spec.why
    assert issubclass(detector, FindingRecipeEvaluator) is bool(detector.restated.operations)


def test_patterns_continue_the_stable_sequence():
    assert [PatternId.ERASED_DECODE_RECORD, PatternId.COINCIDENT_SPELLING] == [
        PatternId(77),
        PatternId(78),
    ]


def test_declared_name_comparison_is_a_type_test(tmp_path):
    package = _package(tmp_path, SAME_FAMILY)
    (finding,) = _findings(package, OwnTypeTestDetector)
    assert "pkg.family.TextBlock" in finding.summary
    assert "pkg.family.ToolUseBlock" in finding.summary


def test_coincident_spelling_names_both_families(tmp_path):
    package = _package(tmp_path, COINCIDENT)
    findings = _findings(package, CoincidentSpellingDetector)
    assert {finding.evidence[0].symbol for finding in findings} == {"read", "kinds"}
    assert all("2 families" in finding.summary for finding in findings)


def test_one_family_is_no_coincidence(tmp_path):
    package = _package(tmp_path, SAME_FAMILY)
    assert _findings(package, CoincidentSpellingDetector) == []


def test_erased_record_built_once_from_reads(tmp_path):
    package = _package(tmp_path, ERASED)
    (finding,) = _findings(package, ErasedDecodeRecordDetector)
    assert "`_ReadBRecord`" in finding.summary
    assert [location.line for location in finding.evidence] == [6, 17]


def _realign(tmp_path: Path, consumer: str):
    from nominal_refactor_advisor.ast_tools import parse_python_modules
    from nominal_refactor_advisor.codemod import (
        CodemodSourceSnapshot,
        RealignCoincidentSpellingOperation,
        SourceRewriteTarget,
    )

    package = _package(tmp_path, consumer)
    family = (package / "family.py").as_posix()
    operation = RealignCoincidentSpellingOperation(
        target=SourceRewriteTarget(file_path=(package / "consumer.py").as_posix()),
        family=SourceRewriteTarget(file_path=family, qualname="AnthropicBlock"),
        coincident=(SourceRewriteTarget(file_path=family, qualname="TextContentPart"),),
    )
    return package, operation, CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))


def test_realign_names_the_owning_member_and_drops_the_coincident_import(tmp_path):
    from nominal_refactor_advisor.codemod import RefactorRecipe

    package, operation, snapshot = _realign(tmp_path, COINCIDENT)
    simulation = RefactorRecipe("realign").with_operation(operation).simulate(snapshot)
    assert simulation.is_clean, simulation.preflight_report
    consumer = simulation.simulation.rewritten_sources[(package / "consumer.py").as_posix()]
    assert "TextContentPart" not in consumer
    assert 'block.get("type") == TextBlock.declared_name' in consumer
    assert "(TextBlock.declared_name, ToolUseBlock.declared_name)" in consumer
    assert "TextBlock" in consumer.split("def read")[0]


def test_realign_refuses_a_consumer_that_compares_only_the_coincident_family(tmp_path):
    from nominal_refactor_advisor.codemod import RefactorRecipe
    from nominal_refactor_advisor.codemod_preflight import CodemodPlanPreflightError

    _package_root, operation, snapshot = _realign(
        tmp_path,
        "from pkg.family import TextContentPart, ToolUseBlock\n\n\n"
        "def own(part):\n    return part == TextContentPart.declared_name\n\n\n"
        "def mixed(block):\n"
        "    return block in (TextContentPart.declared_name, ToolUseBlock.declared_name)\n",
    )
    with pytest.raises(CodemodPlanPreflightError, match="`own` compares"):
        RefactorRecipe("realign").with_operation(operation).simulate(snapshot)
