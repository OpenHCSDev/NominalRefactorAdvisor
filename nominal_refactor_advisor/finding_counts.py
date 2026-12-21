"""Nominal count records derived from emitted refactoring findings."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from nominal_refactor_advisor.json_reports import SemanticRecord
from nominal_refactor_advisor.models import RefactorFinding


FindingPatternCount = declare_record('FindingPatternCount', [('pattern_id', 'int'), ('count', 'int')], _bases=(SemanticRecord,))


FindingDetectorCount = declare_record('FindingDetectorCount', [('detector_id', 'str'), ('count', 'int')], _bases=(SemanticRecord,))


@dataclass(frozen=True)
class FindingSummary(SemanticRecord):
    """Compact count projection for advisor loop payloads."""

    finding_count: int
    pattern_counts: tuple[FindingPatternCount, ...]
    detector_counts: tuple[FindingDetectorCount, ...]

    @classmethod
    def empty(cls) -> FindingSummary:
        return cls(
            finding_count=0,
            pattern_counts=(),
            detector_counts=(),
        )

    @classmethod
    def from_findings(
        cls,
        findings: list[RefactorFinding] | tuple[RefactorFinding, ...],
    ) -> FindingSummary:
        return cls(
            finding_count=len(findings),
            pattern_counts=tuple(
                FindingPatternCount(pattern_id, count)
                for pattern_id, count in sorted(
                    Counter(int(finding.pattern_id) for finding in findings).items()
                )
            ),
            detector_counts=finding_detector_counts_authority_detector_counts(findings),
        )

    def detector_count(self, detector_id: str) -> int:
        return next(
            (
                detector_count.count
                for detector_count in self.detector_counts
                if detector_count.detector_id == detector_id
            ),
            0,
        )

    def detector_counts_text(self) -> str:
        return ", ".join(
            (
                f"{detector_count.detector_id}={detector_count.count}"
                for detector_count in self.detector_counts
            )
        )

    def top_pattern_histogram(self, *, limit: int = 12) -> str:
        """Compact top-pattern count histogram (`P23: 233 | P111: 126 | ...`)."""

        ranked = sorted(
            self.pattern_counts,
            key=lambda item: (-item.count, item.pattern_id),
        )
        if not ranked:
            return ""
        head = " | ".join(f"P{item.pattern_id}: {item.count}" for item in ranked[:limit])
        remaining = len(ranked) - limit
        if remaining > 0:
            return f"{head} (+{remaining} more patterns)"
        return head


def finding_detector_counts_authority_detector_counts(findings: Iterable[RefactorFinding]) -> tuple[FindingDetectorCount, ...]:
    counts = Counter((finding.detector_id for finding in findings))
    return tuple(
        (
            FindingDetectorCount(detector_id=detector_id, count=count)
            for detector_id, count in sorted(counts.items())
        )
    )
