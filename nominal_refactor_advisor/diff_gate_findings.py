from __future__ import annotations
from nominal_refactor_advisor.taxonomy import CapabilityTag
from nominal_refactor_advisor.taxonomy import ObservationTag
from nominal_refactor_advisor.patterns import PatternId
from typing import ClassVar
from abc import ABC, abstractmethod
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.taxonomy import CERTIFIED, HIGH_CONFIDENCE
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from dataclasses import dataclass

@dataclass(frozen=True, kw_only=True)
class DiffGateFinding(ABC):
    pattern_id: PatternId | None = None
    detector_id: str | None = None
    title: str | None = None
    why: str | None = None
    capability_gap: str | None = None
    capability_tags: tuple[CapabilityTag, ...] | None = None
    observation_tags: tuple[ObservationTag, ...] | None = None
    relation_context = ''
    @property
    def relation(self) -> str: return self._fn_relation if self._fn_relation is not None else self.relation_context
    _state_diffgatefinding: tuple[object, ...] = ()
    _fn_relation: object = None
    _fn_summary: object = None
    _fn_evidence: object = None
    def __post_init__(self) -> None:
        cls = type(self)
        for attr in ('pattern_id', 'detector_id', 'title', 'why', 'capability_gap', 'capability_tags', 'observation_tags'):
            if getattr(self, attr) is None and (cls_val := getattr(cls, attr, None)) is not None:
                object.__setattr__(self, attr, cls_val)
    @property
    def summary(self): return self._fn_summary(self)
    @property
    def evidence(self): return self._fn_evidence(self)
    def finding(self): return RefactorFinding(pattern_id=self.pattern_id, detector_id=self.detector_id, title=self.title, why=self.why, capability_gap=self.capability_gap, relation_context=self.relation, confidence=HIGH_CONFIDENCE, certification=CERTIFIED, capability_tags=self.capability_tags, observation_tags=self.observation_tags, summary=self.summary, evidence=self.evidence)
