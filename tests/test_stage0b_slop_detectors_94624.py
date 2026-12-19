from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.detectors._stage0b_slop import (
    DataclassFactoryOmitsDefaultedFieldSiteFamily,
    IntraClassNearDuplicateSiblingSiteFamily,
    PseudoAbstractMethodSiteFamily,
    SplitPredicateFeatureEnvySiteFamily,
)


def _sites_for(family_cls, source: str, filename: str = "stage0b_sample.py"):
    parsed = ParsedModule(path=Path(filename), module_name='stage0b_sample', source=source, module=ast.parse(source))
    return list(family_cls.sites(parsed))


def test_pseudo_abstract_method_flags_missing_abc_or_decorator() -> None:
    source = """\
from abc import ABC, abstractmethod


class UnenforcedBase:
    def feature_dim(self) -> int:
        raise NotImplementedError


class MissingAbcBase:
    @abstractmethod
    def run(self) -> None:
        raise NotImplementedError("subclass must implement")


class ProperAbstract(ABC):
    @abstractmethod
    def ok(self) -> int:
        raise NotImplementedError
"""
    sites = _sites_for(PseudoAbstractMethodSiteFamily, source)
    symbols = {s.symbol for s in sites}
    assert "UnenforcedBase.feature_dim" in symbols
    assert "MissingAbcBase.run" in symbols
    assert "ProperAbstract.ok" not in symbols


def test_dataclass_factory_omits_defaulted_field() -> None:
    source = """\
from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class Caps:
    tokens_by_modality: dict[str, int]
    rows_by_modality: dict[str, int] = field(default_factory=dict)

    @classmethod
    def of_widths(cls, widths: dict[str, int]) -> "Caps":
        return cls(tokens_by_modality={k: v * 2 for k, v in widths.items()})

    @classmethod
    def of_widths_safe(cls, widths: dict[str, int], rows: dict[str, int]) -> "Caps":
        return cls(tokens_by_modality=widths, rows_by_modality=rows)

    def with_tokens(self, tokens: dict[str, int]) -> "Caps":
        return replace(self, tokens_by_modality=tokens)
"""
    sites = _sites_for(DataclassFactoryOmitsDefaultedFieldSiteFamily, source)
    assert len(sites) == 1
    assert sites[0].symbol == "Caps.of_widths"
    assert "rows_by_modality" in sites[0].group


def test_intra_class_near_duplicate_sibling_methods() -> None:
    source = """\
class BatchPlanner:
    def plan_into(self, row, caps, out):
        buf = self._buffers[row.modality]
        max_tokens = caps.tokens_for(row.modality)
        max_rows = caps.max_rows_for(row.modality)
        next_tokens = buf.tokens + row.tokens
        next_rows = buf.rows + 1
        if buf.items and (next_tokens > max_tokens or next_rows > max_rows):
            out.append(buf.flush())
            next_tokens = row.tokens
            next_rows = 1
        buf.items.append(row)
        buf.tokens = next_tokens
        buf.rows = next_rows
        if buf.tokens >= max_tokens or buf.rows >= max_rows:
            out.append(buf.flush())
        return len(out)

    def plan_unit_into(self, unit, caps, out):
        buf = self._buffers[unit.modality]
        max_tokens = caps.tokens_for(unit.modality)
        max_rows = caps.max_rows_for(unit.modality)
        next_tokens = buf.tokens + unit.tokens
        next_rows = buf.rows + unit.count
        if buf.items and (next_tokens > max_tokens or next_rows > max_rows):
            out.append(buf.flush())
            next_tokens = unit.tokens
            next_rows = unit.count
        buf.items.extend(unit.rows)
        buf.tokens = next_tokens
        buf.rows = next_rows
        if buf.tokens >= max_tokens or buf.rows >= max_rows:
            out.append(buf.flush())
        return len(out)
"""
    sites = _sites_for(IntraClassNearDuplicateSiblingSiteFamily, source)
    assert len(sites) == 1
    assert sites[0].symbol == "BatchPlanner.plan_into"
    assert "plan_unit_into" in sites[0].group


def test_split_predicate_feature_envy() -> None:
    source = """\
def plan_into(buf, row, caps):
    max_tokens = caps.tokens_for(row.modality)
    max_rows = caps.max_rows_for(row.modality)
    if buf.tokens + row.tokens > max_tokens or buf.rows + 1 > max_rows:
        return True
    return False


def coalesce_slots(slot_a, slot_b, caps):
    if (
        slot_a.tokens + slot_b.tokens > caps.tokens_for(slot_a.modality)
        or slot_a.rows + slot_b.rows > caps.max_rows_for(slot_a.modality)
    ):
        return False
    return True
"""
    sites = _sites_for(SplitPredicateFeatureEnvySiteFamily, source)
    symbols = {s.symbol for s in sites}
    assert symbols == {"plan_into", "coalesce_slots"}
