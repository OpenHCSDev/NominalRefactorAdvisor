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
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.refactors.type_only_readers import ContractBaseCandidate
from nominal_refactor_advisor.refactors.type_only_readers import DeclareContractBaseOperation
from nominal_refactor_advisor.models import DeclaredBasePickMetrics
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactor_concepts import HiddenImportCutConcept
from nominal_refactor_advisor.refactors.hidden_import_cuts import HiddenImportCuts
from nominal_refactor_advisor.refactors.hidden_import_cuts import HubCut
from nominal_refactor_advisor.refactors.hidden_import_cuts import HubRetype
from nominal_refactor_advisor.refactors.hidden_import_cuts import HubStays
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.needed_input import NeedsInput
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from collections.abc import Sequence
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.type_checker_session import TypeErrors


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
    CompactHiddenImportCandidateDetector[HiddenImportCycleCandidate],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    HiddenImportCutConcept,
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

    action_key_child_subject = "hidden_import_cycle"

    prefers_parallel_synthesis = True

    @classmethod
    def prewarm_parallel_synthesis(
        cls,
        snapshot: CodemodSourceSnapshot,
        findings: Sequence[RefactorFinding],
    ) -> None:
        cuts = HiddenImportCuts.of(snapshot)
        _ = snapshot.module_import_graph.import_edges_by_module
        has_retype = False
        for finding in findings:
            if finding.detector_id != cls.effective_detector_id():
                continue
            evidence = finding.primary_evidence
            if evidence is None:
                continue
            plans = cuts.plans_for_hub(evidence.symbol)
            if plans and isinstance(
                next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1]),
                HubRetype,
            ):
                has_retype = True
            elif (
                isinstance(finding.metrics, DeclaredBasePickMetrics)
                and finding.metrics.picked_base is not None
            ):
                has_retype = True
        if has_retype and TypeErrors.is_available():
            _ = snapshot.type_errors

    @classmethod
    def parallel_synthesis_priority(
        cls,
        finding: RefactorFinding,
        snapshot: CodemodSourceSnapshot | None = None,
    ) -> int:
        if snapshot is None or finding.primary_evidence is None:
            return 0
        cuts = HiddenImportCuts.of(snapshot)
        plans = cuts.plans_for_hub(finding.primary_evidence.symbol)
        if not plans:
            return 0
        chosen = next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1])
        return chosen.synthesis_priority()

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        evidence = finding.primary_evidence
        if context is None or evidence is None:
            return self.rejected_evaluation(
                "cutting a hidden cycle needs source context and its hub",
                (NeededInput.OPERATION,),
            )
        snapshot = context.execution_snapshot()
        cuts = HiddenImportCuts.of(snapshot)
        plans = cuts.plans_for_hub(evidence.symbol)
        if not plans:
            return self.rejected_evaluation(
                f"`{evidence.symbol}` keeps no cycle a hidden import closes",
                (NeededInput.SOURCE_CHANGE,),
            )
        plan = next((plan for plan in plans if isinstance(plan, HubCut | HubRetype)), plans[-1])
        if isinstance(plan, HubStays):
            picked = (
                finding.metrics.picked_base
                if isinstance(finding.metrics, DeclaredBasePickMetrics)
                else None
            )
            try:
                candidate = ContractBaseCandidate.for_needs(
                    snapshot,
                    cuts.imports,
                    plan.hub,
                    plan.needs,
                    contract_name=None if picked is None else picked.name,
                )
            except NeedsInput as error:
                return self.stopped_evaluation(error)
            if candidate is not None and not candidate.accessed_members:
                return self.stopped_evaluation(
                    NeedsInput(
                        f"{', '.join(f'`{r}`' for r in candidate.reader_modules)} "
                        f"read{'s' if len(candidate.reader_modules) == 1 else ''} "
                        f"`{candidate.owner_module}.{candidate.class_name}` only by name: move it "
                        "below its readers or delete the dependency; a contract with no members "
                        "would only rename the cycle",
                        NeededInput.SOURCE_CHANGE,
                    )
                )
            if candidate is not None:
                if picked is None:
                    members_note = (
                        f" (contract members: {', '.join(f'`{m}`' for m in candidate.accessed_members)})"
                    )
                    dest_note = (
                        f"in `{candidate.destination_module}`"
                        if candidate.destination_module is not None
                        else "in a new module below its readers"
                    )
                    return self.stopped_evaluation(
                        NeedsInput(
                            f"declare a nominal contract base for `{candidate.owner_module}.{candidate.class_name}` "
                            f"{dest_note} for {', '.join(f'`{r}`' for r in candidate.reader_modules)}"
                            f"{members_note}: pick `owner={plan.hub!r}`, `name`, and `judgement`",
                            NeededInput.OWNER_PICK,
                        )
                    )
                assert candidate.destination_module is not None
                operation = DeclareContractBaseOperation(
                    target=SourceRewriteTarget(
                        file_path=candidate.owner_file_path,
                        qualname=candidate.class_name,
                    ),
                    readers=candidate.readers,
                    hubs=candidate.read_hubs,
                    class_name=candidate.class_name,
                    contract_name=picked.name,
                    docstring=picked.judgement,
                    destination_module=candidate.destination_module,
                )
                try:
                    recipe = RefactorRecipe(
                        recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                        reason=(
                            f"Declaring nominal contract base `{picked.name}` in "
                            f"`{candidate.destination_module}` for `{candidate.class_name}` "
                            f"lets {len(candidate.readers)} guarded import(s) load with no cycle."
                        ),
                    ).with_proved_operation(operation, context)
                except (NeedsInput, ValueError) as error:
                    return self.stopped_evaluation(error)
                return self.executable_evaluation(recipe)
        return plan.evaluate_plan_recipe(context, self, finding)


__all__ = ("HiddenImportCycleCandidate", "HiddenImportCycleDetector")
