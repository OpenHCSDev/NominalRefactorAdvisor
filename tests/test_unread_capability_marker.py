"""A member-less class other classes inherit and nothing asks about."""

from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet, SourceModule
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._unread_capability_marker import (
    UnreadCapabilityMarkerDetector,
)
from nominal_refactor_advisor.patterns import PatternId

PIPELINE = '''
class StepCapability:
    """Cooperative root."""


class HardwareEnvelopeStep(StepCapability):
    """Capability marker: live batch sizing against VRAM."""


class FullPipeline(HardwareEnvelopeStep):
    def run(self) -> int:
        return 1
'''


def _findings(*sources: str):
    modules = [
        SourceModule(Path(f"pkg/m{index}.py"), f"pkg.m{index}", source).parse()
        for index, source in enumerate(sources)
    ]
    return UnreadCapabilityMarkerDetector().detect(ParsedModuleSet.of(modules), DetectorConfig())


def _symbols(findings) -> list[str]:
    return [site.symbol for finding in findings for site in finding.evidence]


def test_markers_named_only_in_base_lists_are_one_finding_per_module():
    findings = _findings(PIPELINE)
    assert [finding.pattern_id for finding in findings] == [PatternId.UNREAD_CAPABILITY_MARKER]
    assert _symbols(findings) == ["StepCapability", "HardwareEnvelopeStep"]


def test_marker_a_consumer_asks_for_is_not_a_finding():
    asked = "from pkg.m0 import HardwareEnvelopeStep\n" "def sized(pipeline):\n" "    return isinstance(pipeline, HardwareEnvelopeStep)\n"
    assert _symbols(_findings(PIPELINE, asked)) == ["StepCapability"]


def test_marker_whose_root_is_asked_is_not_a_finding():
    enumerated = "from pkg.m0 import StepCapability\n" "def members():\n" "    return StepCapability.__subclasses__()\n"
    assert _findings(PIPELINE, enumerated) == []


def test_annotation_registry_string_and_class_keyword_each_ask():
    assert (
        _findings(
            "class Marked:\n    pass\nclass Uses(Marked):\n    x = 1\n" "def read(value: Marked) -> None:\n    del value\n",
            "class Keyed:\n    pass\nclass Member(Keyed):\n    x = 1\nREGISTRY = {'Keyed': 1}\n",
            "class Rooted:\n    pass\nclass Declared(Rooted, kind='a'):\n    x = 1\n"
            "class Other(Declared, kind=Rooted):\n    x = 2\n",
        )
        == []
    )


def test_export_list_alone_does_not_ask():
    findings = _findings(
        "__all__ = ['Marker', 'Carrier']\n" "class Marker:\n    pass\n" "class Carrier(Marker):\n    x = 1\n"
    )
    assert _symbols(findings) == ["Marker"]


def test_classes_whose_header_states_a_fact_or_whose_lineage_is_unscanned_are_not_markers():
    assert (
        _findings(
            # an exception type: the base is not in the scan and raises and excepts read it
            "class BandError(RuntimeError):\n    pass\nclass LowBandError(BandError):\n    code = 1\n",
            # a combination of two bases
            "class A:\n    a = 1\nclass B:\n    b = 1\nclass Both(A, B):\n    pass\n"
            "class Leaf(Both):\n    c = 1\n",
            # a bound type argument
            "from typing import Generic, TypeVar\nT = TypeVar('T')\n"
            "class Loader(Generic[T]):\n    kind = 'l'\n"
            "class IntLoader(Loader[int]):\n    pass\nclass Fast(IntLoader):\n    speed = 2\n",
            # nothing inherits it
            "class Alone:\n    pass\n",
        )
        == []
    )
