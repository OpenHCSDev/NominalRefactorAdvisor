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
    relation_context: ClassVar[str] = ''
    relation = AliasProperty[str]('relation_context')
    _state_diffgatefinding: tuple[object, ...] = ()
    relation: object = AliasProperty[str]('relation_context')
    _fn_summary: object = None
    _fn_evidence: object = None
    _fn_relation: object = None
    @property
    def summary(self):
        if self._fn_summary is not None: return self._fn_summary(self)
        raise AttributeError('summary')
    @property
    def evidence(self):
        if self._fn_evidence is not None: return self._fn_evidence(self)
        raise AttributeError('evidence')
    def finding(self): return RefactorFinding(pattern_id=self.pattern_id, detector_id=self.detector_id, title=self.title, why=self.why, capability_gap=self.capability_gap, relation_context=self.relation, confidence=HIGH_CONFIDENCE, certification=CERTIFIED, capability_tags=self.capability_tags, observation_tags=self.observation_tags, summary=self.summary, evidence=self.evidence)
    @property
    def relation(self):
        if self._fn_relation is not None: return self._fn_relation(self)
        raise AttributeError('relation')
