"""A base another base of the same class already supplies."""

from __future__ import annotations

import ast
from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactIndexedClass,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.class_overlap import ClassOverlapVerdicts
from nominal_refactor_advisor.detectors._class_overlap import (
    _focused_header_overlap_state,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassRepositoryCandidateDetector,
    CompactClassRepositoryContext,
    CompactModuleProjectionDetectorMixin,
    CompactProjectionGroups,
    CrossModuleCandidateDetector,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.restated_bases import DropRestatedBasesOperation
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept


@ScanCache.cached
def _base_restated_base_slot() -> list[
    tuple[
        tuple[CompactModuleClassProjection, ...],
        CompactClassFamilyIndex,
        dict[str, RestatedBaseCandidate],
    ]
    | None
]:
    return [None]


@dataclass(frozen=True)
class RestatedBaseCandidate:
    """One class and the bases it lists that another of its bases supplies."""

    indexed: CompactIndexedClass
    restated: tuple[tuple[str, str], ...]
    """Each restated base, with the base whose order already holds it."""

    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (SourceLocation(self.indexed.file_path, self.indexed.line, self.indexed.qualname),)


class ClassRestatementDetector[
    CompactProjectionItemT,
    RestatementCandidateT: RestatedBaseCandidate,
](
    CompactModuleProjectionDetectorMixin[CompactProjectionItemT],
    CrossModuleCandidateDetector[RestatementCandidateT],
):
    """Class-anchored evidence, with full repository lookup and suppression context."""

    supports_focused_report_scope = True

    @staticmethod
    def _verdicts(context: CompactClassRepositoryContext) -> ClassOverlapVerdicts:
        return context.cached(
            ClassOverlapVerdicts,
            lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index),
        )

    @abstractmethod
    def _candidate_for_class(
        self, verdicts: ClassOverlapVerdicts, indexed: CompactIndexedClass
    ) -> RestatementCandidateT | None:
        """Evaluate one original class against the complete repository."""
        raise NotImplementedError

    def _filter_candidates(
        self,
        projections_by_family: CompactProjectionGroups,
        candidates: tuple[RestatementCandidateT, ...],
    ) -> tuple[RestatementCandidateT, ...]:
        return candidates

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        if not any(
            includes_path(module.path)
            and module.syntax_index.node_indices_by_type.get(ast.ClassDef)
            for module in modules
        ):
            return []
        light_projections, class_index, _bodies, _aliases = _focused_header_overlap_state(
            modules
        )
        verdicts = ClassOverlapVerdicts(light_projections, class_index)
        candidates = tuple(
            candidate
            for indexed in class_index.classes_by_symbol.values()
            if includes_path(Path(indexed.file_path))
            if (candidate := self._candidate_for_class(verdicts, indexed)) is not None
        )
        # Focused results never enter either shared full-repository incremental slot.
        return self._normalize_findings(
            self._findings_for_candidates(candidates, config),
            config,
        )


class RestatedBaseDetector(
    ClassRestatementDetector[CompactModuleClassProjection, RestatedBaseCandidate],
    CompactClassRepositoryCandidateDetector[RestatedBaseCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    ClassFamilyAuthorityConcept,
):
    """A class listing a base its other bases already supply."""

    finding_spec = finding_spec_template(
        PatternId.RESTATED_BASE,
        "A class lists a base another of its bases supplies",
        "The class names a base that another of its bases already has in its order, and its order is the same without the name: the base list restates an ancestry the other base declares, a second copy that has to be kept in step with it.",
        "the base list without the restated base",
        "a plain-name base that another direct base's C3 order holds, whose removal leaves the class's C3 order unchanged",
        (CapabilityTag.MRO_ORDERING,),
        (ObservationTag.CLASS_FAMILY,),
    )

    def _candidate_for_class(
        self, verdicts: ClassOverlapVerdicts, indexed: CompactIndexedClass
    ) -> RestatedBaseCandidate | None:
        if len(indexed.base_references) < 2 or len(indexed.base_argument_sources) != len(
            indexed.base_references
        ):
            return None
        try:
            restated = verdicts.restated_bases(
                indexed.symbol,
                tuple(not arguments for arguments in indexed.base_argument_sources),
            )
            if not restated:
                return None
            listed = verdicts.bases(indexed.symbol)
        except NeedsInput:
            return None
        return RestatedBaseCandidate(
            indexed,
            tuple((listed[index], supplier) for index, supplier in restated),
        )

    def _candidates_from_compact_context(
        self,
        context: CompactClassRepositoryContext,
        config: DetectorConfig,
    ) -> tuple[RestatedBaseCandidate, ...]:
        del config
        verdicts = self._verdicts(context)
        _candidate_for = partial(self._candidate_for_class, verdicts)

        if ScanCache.active() is not None:
            slot = _base_restated_base_slot()
            base_entry = slot[0]
            if base_entry is not None:
                base_projs, base_index, base_by_symbol = base_entry
                base_by_path = {p.file_path: p for p in base_projs}
                cur_projs = tuple(context.projections)
                cur_by_path = {p.file_path: p for p in cur_projs}
                changed = tuple(
                    p for p in cur_projs if base_by_path.get(p.file_path) is not p
                )
                removed = tuple(
                    p for path, p in base_by_path.items() if path not in cur_by_path
                )
                if len(changed) + len(removed) <= 64:
                    old_by_sym = {
                        c.symbol: c
                        for p in (
                            *(
                                base_by_path[p.file_path]
                                for p in changed
                                if p.file_path in base_by_path
                            ),
                            *removed,
                        )
                        for c in p.classes
                    }
                    new_by_sym = {c.symbol: c for p in changed for c in p.classes}

                    def _rb_sig(c: CompactIndexedClass) -> tuple[object, ...]:
                        return (
                            c.base_references,
                            c.base_argument_sources,
                            c.base_references_are_complete,
                            c.resolved_base_symbols,
                            c.declared_base_names,
                            c.mro_bases_are_static,
                            c.star_resolution,
                        )

                    semantically_changed: set[str] = set()
                    line_shifted: dict[str, CompactIndexedClass] = {}
                    for sym in old_by_sym.keys() | new_by_sym.keys():
                        old_c = old_by_sym.get(sym)
                        new_c = new_by_sym.get(sym)
                        if old_c is None or new_c is None or _rb_sig(old_c) != _rb_sig(new_c):
                            semantically_changed.add(sym)
                        elif old_c.line != new_c.line:
                            line_shifted[sym] = new_c
                    affected: set[str] = set(semantically_changed)
                    for sym in semantically_changed:
                        affected.update(base_index.descendant_symbols(sym))
                        affected.update(context.class_index.descendant_symbols(sym))
                    classes = context.class_index.classes_by_symbol
                    by_symbol = {
                        sym: (
                            replace(cand, indexed=line_shifted[sym])
                            if sym in line_shifted
                            else cand
                        )
                        for sym, cand in base_by_symbol.items()
                        if sym in classes and sym not in affected
                    }
                    for sym in affected:
                        indexed = classes.get(sym)
                        if indexed is None:
                            continue
                        cand = _candidate_for(indexed)
                        if cand is not None:
                            by_symbol[sym] = cand
                    return tuple(
                        sorted(
                            by_symbol.values(),
                            key=lambda candidate: (
                                candidate.indexed.file_path,
                                candidate.indexed.line,
                            ),
                        )
                    )

        by_symbol_full: dict[str, RestatedBaseCandidate] = {}
        for indexed in context.class_index.classes_by_symbol.values():
            cand = _candidate_for(indexed)
            if cand is not None:
                by_symbol_full[indexed.symbol] = cand
        if ScanCache.active() is not None:
            slot = _base_restated_base_slot()
            if slot[0] is None:
                slot[0] = (
                    tuple(context.projections),
                    context.class_index,
                    by_symbol_full,
                )
        return tuple(
            sorted(
                by_symbol_full.values(),
                key=lambda candidate: (candidate.indexed.file_path, candidate.indexed.line),
            )
        )

    def _finding_for_candidate(self, candidate: RestatedBaseCandidate) -> RefactorFinding:
        return self.build_finding(
            f"`{candidate.indexed.qualname}` lists "
            + ", ".join(
                f"`{base.rpartition('.')[2]}`, which `{supplier.rpartition('.')[2]}` already supplies"
                for base, supplier in candidate.restated
            )
            + ": its order is the same without it.",
            candidate.evidence,
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "dropping a restated base needs source context and its class",
                (NeededInput.PROOF,),
            )
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        symbol = index.symbol_for(file_path=evidence.file_path, qualname=evidence.symbol)
        indexed = None if symbol is None else index.classes_by_symbol.get(symbol)
        if indexed is None:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` left the source",
                (NeededInput.PROOF,),
            )
        operation = DropRestatedBasesOperation(target=source_rewrite_target(indexed))
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason="Another base already supplies it: the class order and every lookup stay the same.",
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)


__all__ = ("ClassRestatementDetector", "RestatedBaseCandidate", "RestatedBaseDetector")
