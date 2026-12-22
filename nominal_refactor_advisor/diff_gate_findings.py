from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member
from abc import ABC, abstractmethod
from typing import ClassVar
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CERTIFIED, HIGH_CONFIDENCE, CapabilityTag, ObservationTag
from nominal_refactor_advisor.descriptor_algebra import AliasProperty

DiffGateFinding = declare_member('DiffGateFinding', (ABC,), _annotations={'pattern_id': 'ClassVar[PatternId]', 'detector_id': 'ClassVar[str]', 'title': 'ClassVar[str]', 'why': 'ClassVar[str]', 'capability_gap': 'ClassVar[str]', 'relation_context': 'ClassVar[str]', 'capability_tags': 'ClassVar[tuple[CapabilityTag, ...]]', 'observation_tags': 'ClassVar[tuple[ObservationTag, ...]]'}, relation_context='', relation=AliasProperty[str]('relation_context'), summary=property(abstractmethod(lambda self: None)), evidence=property(abstractmethod(lambda self: None)), finding=lambda self: RefactorFinding(pattern_id=self.pattern_id, detector_id=self.detector_id, title=self.title, why=self.why, capability_gap=self.capability_gap, relation_context=self.relation, confidence=HIGH_CONFIDENCE, certification=CERTIFIED, capability_tags=self.capability_tags, observation_tags=self.observation_tags, summary=self.summary, evidence=self.evidence))
