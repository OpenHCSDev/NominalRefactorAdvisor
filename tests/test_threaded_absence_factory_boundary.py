"""Tests for multi-state nominal-family factory boundaries in ThreadedAbsenceDetector (84092)."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.detectors._relocations import ThreadedAbsenceDetector


def _run_threaded_absence(tmp_path: Path, source: str):
    path = tmp_path / "factory.py"
    path.write_text(source)
    parsed = ParsedModule(
        path=path,
        module_name="factory",
        source=source,
        module=ast.parse(source, filename=str(path)),
    )
    return ThreadedAbsenceDetector().detect(ParsedModuleSet.of([parsed]), DetectorConfig())


def test_four_state_classmethod_factory_decides_absence_84092(tmp_path: Path) -> None:
    """Nested return-exhaustive `@classmethod` decoding 2 nullable inputs into 4 nominal states."""
    source = '''from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class PackedDistillBatch:
    ids: list[int]

    @classmethod
    def create(
        cls,
        ids: list[int],
        weights: list[float] | None,
        vision: str | None,
    ) -> PackedDistillBatch:
        if vision is None:
            if weights is None:
                return cls(ids=ids)
            return _WeightedPackedDistillBatch(ids=ids, weights=weights)
        if weights is None:
            return _VisionPackedDistillBatch(ids=ids, vision=vision)
        return _WeightedVisionPackedDistillBatch(ids=ids, weights=weights, vision=vision)


@dataclass(frozen=True)
class _WeightedPackedDistillBatch(PackedDistillBatch):
    weights: list[float]


@dataclass(frozen=True)
class _VisionPackedDistillBatch(PackedDistillBatch):
    vision: str


@dataclass(frozen=True)
class _WeightedVisionPackedDistillBatch(_WeightedPackedDistillBatch, _VisionPackedDistillBatch):
    pass


def caller(ids: list[int], weights: list[float] | None, vision: str | None) -> PackedDistillBatch:
    return PackedDistillBatch.create(ids=ids, weights=weights, vision=vision)
'''
    findings = _run_threaded_absence(tmp_path, source)
    assert findings == []


def test_non_factory_function_still_flags_threaded_absence(tmp_path: Path) -> None:
    """Control: a regular helper threading `weights: list[float] | None` still flags threaded_absence."""
    source = '''from __future__ import annotations

def apply_weights(xs: list[float], weights: list[float] | None) -> list[float]:
    if weights is None:
        return xs
    if weights is not None:
        return [x * w for x, w in zip(xs, weights, strict=True)]
    return xs


def caller(xs: list[float], weights: list[float] | None) -> list[float]:
    return apply_weights(xs, weights)
'''
    findings = _run_threaded_absence(tmp_path, source)
    assert any("apply_weights" in f.summary for f in findings)
