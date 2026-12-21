"""Findings the diff gate raises itself, beside the detectors it runs over the changed files.

Each kind owns its pattern, wording and tags as class attributes; an instance holds only what
differs per site. `finding()` builds the report row, so the gate has one constructor for all
of them instead of one hand-written `RefactorFinding(...)` per kind.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import (
    CERTIFIED,
    HIGH_CONFIDENCE,
    CapabilityTag,
    ObservationTag,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty


class DiffGateFinding(ABC):
    """One site the diff gate reports."""

    pattern_id: ClassVar[PatternId]
    detector_id: ClassVar[str]
    title: ClassVar[str]
    why: ClassVar[str]
    capability_gap: ClassVar[str]
    relation_context: ClassVar[str] = ""
    capability_tags: ClassVar[tuple[CapabilityTag, ...]]
    observation_tags: ClassVar[tuple[ObservationTag, ...]]

    relation = AliasProperty[str]('relation_context')

    @property
    @abstractmethod
    def summary(self) -> str: ...

    @property
    @abstractmethod
    def evidence(self) -> tuple[SourceLocation, ...]: ...

    def finding(self) -> RefactorFinding:
        return RefactorFinding(
            pattern_id=self.pattern_id,
            detector_id=self.detector_id,
            title=self.title,
            why=self.why,
            capability_gap=self.capability_gap,
            relation_context=self.relation,
            confidence=HIGH_CONFIDENCE,
            certification=CERTIFIED,
            capability_tags=self.capability_tags,
            observation_tags=self.observation_tags,
            summary=self.summary,
            evidence=self.evidence,
        )
