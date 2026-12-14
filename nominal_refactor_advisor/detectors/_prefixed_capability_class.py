"""Detect consumer-prefixed capability classes and repeated prefixed sibling suffixes."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import (
    CandidateFindingRenderer,
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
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

    supports_focused_report_scope = True

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[PrefixedCapabilityClassCandidate, ...]:
        del config
        if context.focused_class_symbols is not None:
            if not context.focused_class_symbols:
                return ()
            return prefixed_capability_candidates(
                context.class_index,
                target_symbols=context.focused_class_symbols,
            )
        return prefixed_capability_candidates(context.class_index)

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules or all("class " not in m.source for m in target_modules):
            return []
        target_paths = frozenset(m.file_path for m in target_modules)
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        target_symbols = frozenset(
            sym
            for sym, indexed in class_index.classes_by_symbol.items()
            if indexed.file_path in target_paths
        )
        if not target_symbols:
            return []
        parsed_by_path = {m.file_path: m.module for m in target_modules}
        candidates = prefixed_capability_candidates(
            class_index,
            parsed_by_path,
            target_symbols=target_symbols,
        )
        return self._normalize_findings(
            [self._finding_for_candidate(candidate) for candidate in candidates],
            config,
        )


__all__ = ("PrefixedCapabilityClassDetector",)
