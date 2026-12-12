"""Detect hand-typed dotted class-name string rosters restating capability membership (MEMB-2)."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactMultiProjectionCandidateDetector,
    CompactProjectionGroups,
    DetectorConfig,
    finding_spec_template,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.roster_to_capability_mixin import (
    extract_dotted_class_rosters,
    minimal_sound_ancestor_cover,
    module_compares_roster_against_dotted_names,
    most_specific_common_ancestor,
)
from nominal_refactor_advisor.restated_fact_observations import (
    RestatingSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class DottedClassRosterSite(RestatingSite):
    """Per-module compact projection of one dotted class-path literal roster."""

    roster_name: str
    entries: tuple[str, ...]
    compared_with_dotted_name: bool


@dataclass(frozen=True)
class DottedClassRosterModule(RestatingSiteModule):
    """All dotted class-path literal rosters collected from one module."""

    sites: tuple[DottedClassRosterSite, ...]


class DottedClassRosterProjectionFamily(
    RestatingSiteFamily[DottedClassRosterModule]
):
    """Per-module compact projection for dotted class-name string rosters."""

    item_type = DottedClassRosterModule

    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[DottedClassRosterSite]:
        rosters = extract_dotted_class_rosters(parsed_module)
        if not rosters:
            return
        for roster in rosters:
            compared = module_compares_roster_against_dotted_names(
                parsed_module.module, roster.name
            )
            yield DottedClassRosterSite(
                file_path=roster.file_path,
                lineno=roster.line,
                symbol=roster.qualname,
                group=roster.qualname,
                detail=roster.entries,
                roster_name=roster.name,
                entries=roster.entries,
                compared_with_dotted_name=compared,
            )


@dataclass(frozen=True)
class DottedClassRosterCandidate:
    """One module- or class-level literal listing dotted class paths in the repository."""

    file_path: str
    line: int
    name: str
    qualname: str
    total_entries: int
    resolved_symbols: tuple[str, ...]
    unresolved_entries: tuple[str, ...]
    common_family_symbol: str | None
    minimal_cover_symbols: tuple[str, ...]
    compared_with_dotted_name: bool


class DottedClassRosterDetector(
    CompactMultiProjectionCandidateDetector[DottedClassRosterCandidate]
):
    """Detect `frozenset`/`set`/`tuple`/`list` literals of dotted class-path strings (MEMB-2)."""

    supports_focused_report_scope = True
    module_projection_families = (
        DottedClassRosterProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    compact_shared_group_context_builder = staticmethod(
        CompactClassFamilyIndex.from_projection_groups
    )

    finding_spec = finding_spec_template(
        PatternId.DOTTED_CLASS_ROSTER,
        "Dotted class-name string roster restates capability membership (MEMB-2)",
        "A hand-typed collection of `'pkg.mod.ClassName'` strings compared against `f'{cls.__module__}.{cls.__name__}'` duplicates class membership outside the declarations and drifts whenever subclasses are added or renamed.",
        "a capability mixin inherited by the minimal ancestor cover and queried via `issubclass` / `Family.members_with(Mixin)` (`roster_to_capability_mixin`)",
        "literal collection of `>= 2` dotted class-path strings resolving to classes in the repository class index",
        (CapabilityTag.CAPABILITY_MARKER_IDENTITY, CapabilityTag.CLASS_LEVEL_REGISTRATION),
        (ObservationTag.CAPABILITY_MARKER, ObservationTag.CLASS_FAMILY),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(
            module for module in modules if includes_path(module.path)
        )
        if not target_modules:
            return []
        roster_modules = tuple(
            DottedClassRosterModule(
                module_name=mod.module_name,
                sites=tuple(DottedClassRosterProjectionFamily.sites(mod)),
            )
            for mod in target_modules
        )
        if not any(mod.sites for mod in roster_modules):
            return []
        index = CompactClassFamilyIndex.from_modules(modules)
        return [
            self._finding_for_candidate(candidate)
            for candidate in self._candidates_from_rosters(roster_modules, index)
        ]

    def _candidates_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> Sequence[DottedClassRosterCandidate]:
        del config
        roster_modules = DottedClassRosterProjectionFamily.modules_in(
            projections_by_family
        )
        index = CompactClassFamilyIndex.require(context)
        return self._candidates_from_rosters(roster_modules, index)

    @staticmethod
    def _candidates_from_rosters(
        roster_modules: Sequence[DottedClassRosterModule],
        index: CompactClassFamilyIndex,
    ) -> tuple[DottedClassRosterCandidate, ...]:
        candidates: list[DottedClassRosterCandidate] = []
        for mod in roster_modules:
            for site in mod.sites:
                resolved = tuple(
                    dict.fromkeys(
                        entry
                        for entry in site.entries
                        if entry in index.classes_by_symbol
                    )
                )
                unresolved = tuple(
                    entry
                    for entry in site.entries
                    if entry not in index.classes_by_symbol
                )
                if len(resolved) < 2 or len(resolved) * 2 < len(site.entries):
                    continue
                common_family = most_specific_common_ancestor(index, resolved)
                if not common_family and not site.compared_with_dotted_name:
                    continue
                cover = minimal_sound_ancestor_cover(
                    index,
                    frozenset(resolved),
                    family_root=common_family,
                )
                candidates.append(
                    DottedClassRosterCandidate(
                        file_path=site.file_path,
                        line=site.lineno,
                        name=site.roster_name,
                        qualname=site.symbol,
                        total_entries=len(site.entries),
                        resolved_symbols=resolved,
                        unresolved_entries=unresolved,
                        common_family_symbol=common_family,
                        minimal_cover_symbols=cover,
                        compared_with_dotted_name=site.compared_with_dotted_name,
                    )
                )
        return tuple(
            sorted(
                candidates,
                key=lambda item: (item.file_path, item.line, item.qualname),
            )
        )

    def _finding_for_candidate(
        self, candidate: DottedClassRosterCandidate
    ) -> RefactorFinding:
        family_note = (
            f" under `{candidate.common_family_symbol}`"
            if candidate.common_family_symbol
            else ""
        )
        stale_note = (
            f" ({len(candidate.unresolved_entries)} stale/unresolved)"
            if candidate.unresolved_entries
            else ""
        )
        return self.build_finding(
            f"`{candidate.qualname}` hand-lists {len(candidate.resolved_symbols)}/"
            f"{candidate.total_entries} dotted class paths{family_note}{stale_note} "
            f"(MEMB-2); a capability mixin covers all {len(candidate.resolved_symbols)} "
            f"classes with {len(candidate.minimal_cover_symbols)} base declaration(s) "
            "via `roster_to_capability_mixin`.",
            (SourceLocation(candidate.file_path, candidate.line, candidate.qualname),),
        )


__all__ = (
    "DottedClassRosterCandidate",
    "DottedClassRosterDetector",
    "DottedClassRosterModule",
    "DottedClassRosterProjectionFamily",
    "DottedClassRosterSite",
)
