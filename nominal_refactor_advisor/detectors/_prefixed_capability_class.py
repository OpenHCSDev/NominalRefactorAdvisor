from __future__ import annotations
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.prefixed_capability_class import PrefixedCapabilityClassCandidate, PrefixedCapabilityClassFindingRecipeSynthesizer, prefixed_capability_candidates
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag

class PrefixedCapabilityClassDetector(CompactClassRepositoryCandidateDetector[PrefixedCapabilityClassCandidate], PrefixedCapabilityClassFindingRecipeSynthesizer):
    finding_spec = finding_spec_template(PatternId.PREFIXED_CAPABILITY_CLASS, 'Capability class carries a concrete consumer prefix or duplicates a sibling suffix', 'A standalone capability class glues a concrete family-member prefix (`<Prefix><Core>`) onto its name despite zero prefix-specific dependencies and consumers across other hierarchies, or sibling `<PrefixA><Core>`/`<PrefixB><Core>` classes repeat identical members without one unprefixed `<Core>` base.', 'one unprefixed `<Core>` capability declaration reused across every consumer hierarchy', 'CamelCase prefix matching concrete sibling members, prefix-free capability body, and cross-prefix/multi-hierarchy inheritance (or sibling prefixed classes sharing >= 75% identical body declarations)', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST))
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.summary(), evidence=lambda candidate: candidate.evidence, metrics=lambda candidate: candidate.metrics())
    supports_focused_report_scope = True
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[PrefixedCapabilityClassCandidate, ...]:
        return (() if not context.focused_class_symbols else prefixed_capability_candidates(context.class_index, target_symbols=context.focused_class_symbols)) if context.focused_class_symbols is not None else prefixed_capability_candidates(context.class_index)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if (scope := CompactClassFamilyIndex.focused_scope(modules, includes_path)) is None: return []
        target_modules, target_paths, class_index, target_symbols = scope
        return self._normalize_findings([self._finding_for_candidate(candidate) for candidate in prefixed_capability_candidates(class_index, {m.file_path: m.module for m in target_modules}, target_symbols=target_symbols)], config)
__all__ = ('PrefixedCapabilityClassDetector',)
