"""Detect consumer-prefixed capability classes and repeated prefixed sibling suffixes."""

from __future__ import annotations

from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.prefixed_capability_class import (
    PrefixedCapabilityClassCandidate,
    PrefixedCapabilityClassFindingRecipeSynthesizer,
    prefixed_capability_candidates,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


class PrefixedCapabilityClassDetector(
    CompactClassRepositoryCandidateDetector[PrefixedCapabilityClassCandidate],
    PrefixedCapabilityClassFindingRecipeSynthesizer,
):
    """A general capability class carrying a concrete consumer/member prefix, or prefixed sibling clones."""

    finding_spec = finding_spec_template(
        PatternId.PREFIXED_CAPABILITY_CLASS,
        "Capability class carries a concrete consumer prefix or duplicates a sibling suffix",
        "A standalone capability class glues a concrete family-member prefix (`<Prefix><Core>`) onto its name despite zero prefix-specific dependencies and consumers across other hierarchies, or sibling `<PrefixA><Core>`/`<PrefixB><Core>` classes repeat identical members without one unprefixed `<Core>` base.",
        "one unprefixed `<Core>` capability declaration reused across every consumer hierarchy",
        "CamelCase prefix matching concrete sibling members, prefix-free capability body, and cross-prefix/multi-hierarchy inheritance (or sibling prefixed classes sharing >= 75% identical body declarations)",
        (
            CapabilityTag.NOMINAL_IDENTITY,
            CapabilityTag.SHARED_ALGORITHM_AUTHORITY,
        ),
        (
            ObservationTag.CLASS_FAMILY,
            ObservationTag.NORMALIZED_AST,
        ),
    )
    finding_renderer = CandidateFindingRenderer(
        summary=lambda candidate: candidate.summary(),
        evidence=lambda candidate: candidate.evidence,
        metrics=lambda candidate: candidate.metrics(),
    )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[PrefixedCapabilityClassCandidate, ...]:
        del config
        return prefixed_capability_candidates(context.class_index)


__all__ = ("PrefixedCapabilityClassDetector",)
