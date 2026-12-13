"""Hubs whose declarations sit above the hidden imports that read them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    ScanCache,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.detectors._base import (
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.detectors._hidden_imports import (
    CompactHiddenImportCandidateDetector,
)
from nominal_refactor_advisor.hidden_imports import (
    CompactHiddenImportPlan,
    HiddenImportModuleFamily,
)
from nominal_refactor_advisor.import_cycle_cuts import CycleCutEdge
from nominal_refactor_advisor.models import (
    HiddenImportCycleMetrics,
    RefactorFinding,
)
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.hidden_import_cuts import (
    HiddenImportCutFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class HiddenImportCycleCandidate:
    """One hub and the modules whose hidden imports of it close a cycle."""

    hub: str
    file_path: str
    readers: tuple[str, ...]
    reader_locations: tuple[SourceLocation, ...] = ()
    cut_edges: tuple[CycleCutEdge, ...] = ()


@ScanCache.cached
def _focused_hidden_import_plan(
    modules: ParsedModuleSet,
) -> CompactHiddenImportPlan:
    with suspend_cyclic_gc():
        CollectedFamilyCacheContext.preload_family_batches(
            modules.modules, HiddenImportModuleFamily
        )
        projections = tuple(
            fact
            for module in modules.modules
            for fact in module.family_batch(HiddenImportModuleFamily).items
        )
        return CompactHiddenImportPlan.from_projections(projections)


class HiddenImportCycleDetector(
    HiddenImportCutFindingRecipeSynthesizer,
    CompactHiddenImportCandidateDetector[HiddenImportCycleCandidate],
):
    """A module other modules can import only by hiding it, because it loads them."""

    candidate_type = HiddenImportCycleCandidate
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(
        PatternId.HIDDEN_IMPORT_CYCLE,
        "A hub's declarations sit above the modules that read them",
        "Modules import names from this hub under `TYPE_CHECKING` or inside functions, and importing them at the top would close a cycle, since the hub already loads them: the names are declared above their readers.",
        "the declarations the readers take, in a module below the hub that loads no reader",
        "a module that cycle-refused hidden imports read names from",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = frozenset(
            module.module_name for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        context = _focused_hidden_import_plan(modules)
        candidates = tuple(
            HiddenImportCycleCandidate(
                hub,
                context.paths_by_module[hub],
                readers,
                tuple(
                    SourceLocation(
                        context.paths_by_module[reader],
                        context.hub_reader_lines.get((hub, reader), 1),
                        reader,
                    )
                    for reader in readers
                    if reader in context.paths_by_module
                ),
                context.hub_cut_edges.get(hub, ()),
            )
            for hub, readers in sorted(context.hub_readers.items())
            if hub in context.paths_by_module
            and (hub in target_modules or not target_modules.isdisjoint(readers))
        )
        return [self._finding_for_candidate(candidate) for candidate in candidates]

    def _candidates_from_compact_context(
        self,
        context: CompactHiddenImportPlan,
        config: DetectorConfig,
    ) -> tuple[HiddenImportCycleCandidate, ...]:
        del config
        return tuple(
            HiddenImportCycleCandidate(
                hub,
                context.paths_by_module[hub],
                readers,
                tuple(
                    SourceLocation(
                        context.paths_by_module[reader],
                        context.hub_reader_lines.get((hub, reader), 1),
                        reader,
                    )
                    for reader in readers
                    if reader in context.paths_by_module
                ),
                context.hub_cut_edges.get(hub, ()),
            )
            for hub, readers in sorted(context.hub_readers.items())
            if hub in context.paths_by_module
        )

    def _finding_for_candidate(self, candidate: HiddenImportCycleCandidate) -> RefactorFinding:
        cut_prescription = (
            " Cheapest cut edge(s): "
            + "; ".join(edge.format_prescription() for edge in candidate.cut_edges)
            + "."
            if candidate.cut_edges
            else ""
        )
        return self.build_finding(
            f"`{candidate.hub}` loads {len(candidate.readers)} module(s) that import it only by hiding the import: "
            + ", ".join(f"`{reader}`" for reader in candidate.readers)
            + f".{cut_prescription}",
            (
                SourceLocation(candidate.file_path, 1, candidate.hub),
                *candidate.reader_locations,
            ),
            metrics=HiddenImportCycleMetrics(
                hub=candidate.hub,
                readers=candidate.readers,
            ),
        )


__all__ = ("HiddenImportCycleCandidate", "HiddenImportCycleDetector")
