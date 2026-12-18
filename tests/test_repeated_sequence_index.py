from __future__ import annotations

from pathlib import Path

import ast
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._repeated_sequence_index import (
    RepeatedSequenceIndexInLoopDetector,
)


def _scan(source: str, file_path: str = "pkg/loss.py") -> list[str]:
    parsed = ParsedModule(path=Path(file_path), module_name="pkg.loss", module=ast.parse(source), source=source)
    findings = RepeatedSequenceIndexInLoopDetector()._findings_for_module(
        parsed, DetectorConfig()
    )
    return [f.summary for f in findings]


def test_flags_comprehension_sequence_index_and_surfaces_nearby_map_owner() -> None:
    src = (
        "class StackedLogVarRows:\n"
        "    def __init__(self, refs, absent, slot_of):\n"
        "        self._references = refs\n"
        "        self.absent_reference_terms = absent\n"
        "        self._slot_of = slot_of\n"
        "        width = len(slot_of)\n"
        "        sources = [\n"
        "            self._slot_of[ref]\n"
        "            if ref in self._slot_of\n"
        "            else width + self.absent_reference_terms.index(ref)\n"
        "            for ref in self._references\n"
        "        ]\n"
        "        self.sources = sources\n"
    )
    summaries = _scan(src)
    assert len(summaries) == 1
    assert "self.absent_reference_terms.index(ref)" in summaries[0]
    assert "self._slot_of" in summaries[0]


def test_clean_preindexed_dict_lookup_has_zero_findings() -> None:
    src = (
        "class StackedLogVarRows:\n"
        "    def __init__(self, refs, absent, slot_of):\n"
        "        source_of = dict(slot_of)\n"
        "        width = len(slot_of)\n"
        "        for i, ref in enumerate(absent):\n"
        "            source_of[ref] = width + i\n"
        "        self.sources = [source_of.get(ref, width + len(absent)) for ref in refs]\n"
    )
    assert _scan(src) == []


def test_skips_loop_variable_as_receiver_and_small_literal_tuples() -> None:
    src = (
        "def parse_lines(lines: list[str], tags: list[str]) -> list[int]:\n"
        "    a = [line.index(':') for line in lines]\n"
        "    b = [('x', 'y', 'z').index(t) for t in tags]\n"
        "    return a + b\n"
    )
    assert _scan(src) == []
