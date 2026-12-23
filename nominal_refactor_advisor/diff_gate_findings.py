from __future__ import annotations
from nominal_refactor_advisor.taxonomy import CapabilityTag
from nominal_refactor_advisor.taxonomy import ObservationTag
from nominal_refactor_advisor.patterns import PatternId
from typing import ClassVar
from abc import ABC, abstractmethod
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.taxonomy import CERTIFIED, HIGH_CONFIDENCE
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

class DiffGateFinding(ABC):
    pattern_id: ClassVar[PatternId]
    detector_id: ClassVar[str]
    title: ClassVar[str]
    why: ClassVar[str]
    capability_gap: ClassVar[str]
    capability_tags: ClassVar[tuple[CapabilityTag, ...]]
    observation_tags: ClassVar[tuple[ObservationTag, ...]]
    relation_context: ClassVar[str] = ''
    relation = AliasProperty[str]('relation_context')
    @property
    @abstractmethod
    def summary(self): return None
    @property
    @abstractmethod
    def evidence(self): return None
    def finding(self): return RefactorFinding(pattern_id=self.pattern_id, detector_id=self.detector_id, title=self.title, why=self.why, capability_gap=self.capability_gap, relation_context=self.relation, confidence=HIGH_CONFIDENCE, certification=CERTIFIED, capability_tags=self.capability_tags, observation_tags=self.observation_tags, summary=self.summary, evidence=self.evidence)
