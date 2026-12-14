"""Flat modules a destination table sends into a package."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence
from pathlib import Path

from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.package_move import DestinationTable
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactModuleProjectionDetectorMixin,
    DetectorConfig,
    IssueDetector,
    high_confidence_certified_spec,
)
from nominal_refactor_advisor.refactors.package_move import ClusterLayers
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.models import PackageDestinationMetrics
from nominal_refactor_advisor.refactor_concepts import PackageMoveConcept
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin
from nominal_refactor_advisor.ast_tools import PythonSourcePathPolicy


class FlatModulePackageDestinationDetector(
    CompactModuleProjectionDetectorMixin[CompactModuleClassProjection],
    PrimaryEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    PackageMoveConcept,
):
    """One finding per flat module the run's destination tables send somewhere."""

    module_projection_family = CompactModuleClassProjectionFamily
    pure_compact_projection_function = False
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        if not config.package_destination_tables:
            return []
        target_paths = frozenset(
            module.file_path for module in modules if includes_path(module.path)
        )
        if not target_paths:
            return []
        table = DestinationTable.from_texts(config.package_destination_tables)
        identities = table.module_headers(
            tuple(modules),
            lambda mods: CompactModuleClassHeader.from_modules(tuple(mods)),
        )
        return [
            self.build_finding(
                f"`{destination.source_path}` belongs in "
                f"`{destination.destination_path}`, the package its destination "
                "table declares.",
                (SourceLocation(destination.source_path, 1, "<module>"),),
                metrics=destination.metrics(),
            )
            for destination in table.destinations(identities)
            if destination.source_path in target_paths
        ]

    @classmethod
    def carry_forward_projection_families(
        cls,
        *,
        same_report_roots: bool,
    ) -> tuple[type[CollectedFamily], ...]:
        del same_report_roots
        return ()
    finding_spec = high_confidence_certified_spec(
        PatternId.FLAT_MODULE_WITH_DECLARED_PACKAGE,
        "A flat module belongs in the package its destination table declares",
        "The destination table declares the package this module's behaviour "
        "belongs to, so the flat path restates an ownership the table already owns.",
        "the module's declarations in its package and the flat module dissolved",
        "a flat module of a root package that a destination-table row names by "
        "file or by a class it alone declares",
        (CapabilityTag.PROVENANCE,),
        (ObservationTag.PARTIAL_VIEW,),
    )

    @classmethod
    def prebuild_in_memory_shared_context(
        cls,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: MutableMapping[Hashable, object],
        config: DetectorConfig,
    ) -> None:
        del projections_by_family, shared_contexts, config

    def detect_with_prepared_projections(
        self,
        modules: ParsedModuleSet,
        projections_by_family: Mapping[type[CollectedFamily], Sequence[object]],
        shared_contexts: Mapping[Hashable, object],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del projections_by_family, shared_contexts
        return self.detect(modules, config)

    def _collect_findings(
        self, modules: ParsedModuleSet, config: DetectorConfig
    ) -> list[RefactorFinding]:
        return self._findings_from_compact_projections(
            DestinationTable.from_texts(config.package_destination_tables).module_headers(
                tuple(modules), type(self).compact_module_projections
            ),
            config,
        )

    def _findings_from_compact_projections(
        self,
        projections: Sequence[CompactModuleClassProjection],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        """Findings are this detector's answers, so they are computed here, where the
        cache key reads them, never on the answer-free synthesizer it inherits."""
        return [
            self.build_finding(
                f"`{destination.source_path}` belongs in "
                f"`{destination.destination_path}`, the package its destination "
                "table declares.",
                (SourceLocation(destination.source_path, 1, "<module>"),),
                metrics=destination.metrics(),
            )
            for destination in DestinationTable.from_texts(
                config.package_destination_tables
            ).destinations(projections)
        ]

    @classmethod
    def scan_policy(
        cls,
        policy: PythonSourcePathPolicy,
        roots: tuple[Path, ...],
        config: DetectorConfig,
    ) -> PythonSourcePathPolicy:
        return DestinationTable.from_texts(config.package_destination_tables).scan_domain(
            policy, roots
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        metrics = finding.metrics
        evidence = finding.primary_evidence
        if (
            context is None
            or evidence is None
            or not isinstance(metrics, PackageDestinationMetrics)
        ):
            return self.rejected_evaluation(
                "a package move needs source context and its destination metrics",
                (NeededInput.PROOF,),
            )
        source_path = evidence.file_path
        layers = ClusterLayers(
            context,
            metrics.cluster_paths,
            metrics.cluster_destination_paths,
            metrics.cluster_merge_source_paths,
        )
        if source_path not in layers.present_paths:
            return self.rejected_evaluation(
                f"{source_path!r} is already gone",
                (NeededInput.PROOF,),
            )
        if layers.mutual_imports:
            return self.rejected_evaluation(
                "; ".join(
                    f"{left} and {right} import each other"
                    for left, right in layers.mutual_imports
                )
                + ", so no move order keeps either importable: declare one "
                "merging into the other (`a.py` merges into `b.py`)",
                (NeededInput.OWNER_PICK,),
            )
        if source_path in layers.dissolve_refusals:
            report = layers.dissolve_refusals[source_path]
            return self.rejected_evaluation(
                f"stays: its dissolve refused: {report.message}",
                report.needs,
            )
        if source_path in layers.dissolving_paths[1:]:
            return self.rejected_evaluation(
                f"dissolves in {layers.dissolving_paths[0]}'s stage",
                (NeededInput.OPERATION,),
            )
        if source_path in layers.dissolving_paths:
            return self.executable_evaluation(layers.dissolve_recipe())
        batch = layers.batch_paths
        if batch and source_path in layers.batch_refusals:
            report = layers.batch_refusals[source_path]
            return self.rejected_evaluation(
                f"left {batch[0]}'s batch, refused: {report.message}",
                report.needs,
            )
        if batch and source_path in layers.batch_exclusions:
            return self.rejected_evaluation(
                f"left {batch[0]}'s batch: {layers.batch_exclusions[source_path]}",
                (NeededInput.OPERATION,),
            )
        if batch:
            if source_path != batch[0]:
                return self.rejected_evaluation(
                    f"moves in {batch[0]}'s batch",
                    (NeededInput.OPERATION,),
                )
            return self.executable_evaluation(layers.batch_recipe())
        if source_path in layers.top_refusals:
            report = layers.top_refusals[source_path]
            return self.rejected_evaluation(
                f"refused: {report.message}",
                report.needs,
            )
        if layers.next_path is None:
            return self.rejected_evaluation(
                "every flat module of the table is imported by another one that "
                "still declares names, so their imports form a cycle no move order breaks",
                (NeededInput.SOURCE_CHANGE,),
            )
        if layers.next_path != source_path:
            waits_for = layers.upper_importers(source_path)
            reason = (
                f"waits for {', '.join(waits_for)}, which import it and move first"
                if waits_for
                else f"waits its turn behind {layers.next_path}"
            )
            return self.rejected_evaluation(reason, (NeededInput.OPERATION,))
        return self.executable_evaluation(layers.single_recipe(source_path))
