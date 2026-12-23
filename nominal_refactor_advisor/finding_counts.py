from __future__ import annotations
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.json_reports import json_report_property
@dataclass(frozen=True)
class FindingPatternCount(SemanticRecord):
    pattern_id: int
    count: int
    @json_report_property()
    def pattern_name(self): return PatternId(self.pattern_id).display_name
@dataclass(frozen=True)
class FindingDetectorCount(SemanticRecord):
    detector_id: str
    count: int

@dataclass(frozen=True)
class FindingSummary(SemanticRecord):
    finding_count: int
    pattern_counts: tuple[FindingPatternCount, ...]
    detector_counts: tuple[FindingDetectorCount, ...]
    @classmethod
    def empty(cls) -> FindingSummary: return cls(finding_count=0, pattern_counts=(), detector_counts=())
    @classmethod
    def from_findings(cls, findings: list[RefactorFinding] | tuple[RefactorFinding, ...]) -> FindingSummary:
        return cls(finding_count=len(findings), pattern_counts=tuple((FindingPatternCount(pattern_id, count) for pattern_id, count in sorted(Counter((int(finding.pattern_id) for finding in findings)).items()))), detector_counts=finding_detector_counts_authority_detector_counts(findings))
    def detector_count(self, detector_id: str) -> int: return next((detector_count.count for detector_count in self.detector_counts if detector_count.detector_id == detector_id), 0)
    def top_pattern_histogram(self, *, limit: int=12) -> str:
        if not (ranked := sorted(self.pattern_counts, key=lambda item: (-item.count, item.pattern_id))): return ''
        head = ' | '.join((f'P{item.pattern_id}: {item.count}' for item in ranked[:limit]))
        return f'{head} (+{remaining} more patterns)' if (remaining := (len(ranked) - limit)) > 0 else head

def finding_detector_counts_authority_detector_counts(findings: Iterable[RefactorFinding]) -> tuple[FindingDetectorCount, ...]: return tuple((FindingDetectorCount(detector_id=detector_id, count=count) for detector_id, count in sorted(Counter((finding.detector_id for finding in findings)).items())))
