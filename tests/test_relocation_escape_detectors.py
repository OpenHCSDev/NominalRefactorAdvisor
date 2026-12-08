"""Shapes a restated fact takes after a count-driven pass moved it out of sight."""

from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, SourceModule
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocation_escapes import (
    AttributeAliasMethodDetector,
    NumberedSiblingDetector,
    ScanJoinedEscapeDetector,
    SingleSiteFamilyDetector,
)
from nominal_refactor_advisor.patterns import PatternId

MASK_FAMILY = '''
from abc import ABC, abstractmethod
from dataclasses import dataclass


class MaskPresence(ABC):
    @classmethod
    def from_optional(cls, value: object) -> "MaskPresence":
        return AbsentMaskPresence() if value is None else HeldMaskPresence(value)

    @abstractmethod
    def for_mask(self, shape: int) -> object: ...


class AbsentMaskPresence(MaskPresence):
    def for_mask(self, shape: int) -> object:
        return [1] * shape


@dataclass(frozen=True)
class HeldMaskPresence(MaskPresence):
    value: object

    def for_mask(self, shape: int) -> object:
        return self.value


def smooth(mask: object, shape: int) -> object:
    return MaskPresence.from_optional(mask).for_mask(shape)
'''


def _findings(detector: ScanJoinedEscapeDetector, *sources: str):
    modules = [
        SourceModule(Path(f"pkg/m{index}.py"), f"pkg.m{index}", source).parse()
        for index, source in enumerate(sources)
    ]
    return detector.detect(ParsedModuleSet.of(modules), DetectorConfig())


def _lines(findings) -> list[tuple[str, int]]:
    return [(site.file_path, site.line) for finding in findings for site in finding.evidence]


def test_numbered_class_whose_stem_is_declared_in_another_module_is_a_finding():
    findings = _findings(
        NumberedSiblingDetector(),
        "class KeyMixin:\n    key = 'a'\n",
        "class KeyMixin2:\n    key = 'b'\n",
    )
    assert [finding.pattern_id for finding in findings] == [PatternId.NUMBERED_SIBLING]
    assert _lines(findings) == [("pkg/m1.py", 1)]


def test_numbered_method_beside_its_stem_is_a_finding():
    findings = _findings(
        NumberedSiblingDetector(),
        "class Handler:\n"
        "    def handle_state(self):\n        return False\n"
        "    def handle_state_2(self):\n        return False\n",
    )
    assert _lines(findings) == [("pkg/m0.py", 4)]


def test_versions_subclasses_and_names_without_a_stem_are_not_numbered_siblings():
    assert (
        _findings(
            NumberedSiblingDetector(),
            # a subclass of its stem is a declared successor
            "class Stage:\n    pass\nclass Stage2(Stage):\n    pass\n",
            # the digit numbers the format, and no underscore sets it off
            "def read_ttyrec(path):\n    return path\ndef read_ttyrec2(path):\n    return path\n",
            # no unnumbered stem is declared
            "class Sha256:\n    pass\ndef to_utf_8(text):\n    return text\n",
        )
        == []
    )


def test_family_built_and_asked_at_one_site_is_a_finding():
    findings = _findings(SingleSiteFamilyDetector(), MASK_FAMILY)
    assert [finding.pattern_id for finding in findings] == [PatternId.SINGLE_SITE_FAMILY]
    assert "MaskPresence" in findings[0].summary


def test_family_asked_from_a_second_module_is_not_single_site():
    assert (
        _findings(
            SingleSiteFamilyDetector(),
            MASK_FAMILY,
            "from pkg.m0 import MaskPresence\n"
            "def sharpen(mask, shape):\n"
            "    return MaskPresence.from_optional(mask).for_mask(shape)\n"
            "def normalize(mask, shape):\n"
            "    return MaskPresence.from_optional(mask).for_mask(shape)\n",
        )
        == []
    )


def test_alias_spelled_by_two_classes_is_one_finding_even_beside_a_computing_member():
    alias = (
        "class {name}:\n    declared_name = 'x'\n"
        "    @classmethod\n    def wire_name(cls):\n        return str(cls.declared_name)\n"
    )
    findings = _findings(
        AttributeAliasMethodDetector(),
        alias.format(name="Tier"),
        alias.format(name="Policy"),
        "class Encoded:\n    def wire_name(self):\n        return 'enc'.upper()\n",
    )
    assert [finding.pattern_id for finding in findings] == [PatternId.ATTRIBUTE_ALIAS_METHOD]
    assert _lines(findings) == [("pkg/m0.py", 4), ("pkg/m1.py", 4)]


def test_lone_alias_declared_no_other_way_is_a_finding():
    findings = _findings(
        AttributeAliasMethodDetector(),
        "class Status:\n    restart_required = False\n"
        "    def reconnect_required(self):\n        return self.restart_required\n",
    )
    assert _lines(findings) == [("pkg/m0.py", 3)]


def test_interface_answers_private_state_and_unscanned_lineage_are_not_aliases():
    assert (
        _findings(
            AttributeAliasMethodDetector(),
            # another class computes the same method: one member's answer
            "class Labelled:\n    title = 't'\n    def label(self):\n        return self.title\n"
            "class Computed:\n    def label(self):\n        return 'c'.upper()\n",
            # two classes answer one method from different attributes
            "class Roi:\n    roi_suffix = 'r'\n    def suffix(self):\n        return self.roi_suffix\n"
            "class Graph:\n    graph_suffix = 'g'\n    def suffix(self):\n        return self.graph_suffix\n",
            # a property over private state publishes it
            "class Box:\n    _width = 1\n    def width_px(self):\n        return self._width\n",
            # the base is not in the scan and may declare the method
            "from toolkit import Widget\n"
            "class Panel(Widget):\n    size = 1\n    def size_hint(self):\n        return self.size\n",
        )
        == []
    )
