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
from nominal_refactor_advisor.refactors.package_move import (
    DestinationTable,
    PackageMoveFindingRecipeSynthesizer,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import (
    CompactModuleProjectionDetectorMixin,
    DetectorConfig,
    IssueDetector,
    high_confidence_certified_spec,
)


class FlatModulePackageDestinationDetector(
    PackageMoveFindingRecipeSynthesizer,
    CompactModuleProjectionDetectorMixin[CompactModuleClassProjection],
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
