from __future__ import annotations
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.installed_owners import InstalledOwner
from dataclasses import dataclass
from nominal_refactor_advisor.class_index import CompactModuleClassProjection
from nominal_refactor_advisor.installed_owners import RegistrationOwners, RegistrationRole
from collections.abc import Callable
from pathlib import Path
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.owner_candidates import OwnerCandidate, ranked
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.hand_rolled_registration import HandRolledRegistrationFindingRecipeSynthesizer
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.detectors._base import CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, finding_spec_template
@dataclass(frozen=True)
class HandRolledRegistration:
    indexed_class: CompactIndexedClass
    role: RegistrationRole
    owners: tuple[InstalledOwner, ...]
    scope: RegistrationOwners
    @property
    def location(self): return SourceLocation(self.indexed_class.file_path, self.indexed_class.line, self.indexed_class.symbol)

class HandRolledRegistrationDetector(HandRolledRegistrationFindingRecipeSynthesizer, CompactClassRepositoryCandidateDetector[HandRolledRegistration]):
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        target_classes = [(indexed_class, roles) for module in modules if includes_path(module.path) for indexed_class in CompactModuleClassProjection.from_module(module).classes if (roles := RegistrationRole.played(indexed_class.registry_facts.stores_created_class, indexed_class.registry_facts.stores_subclass))]
        if not target_classes: return []
        target_classes.sort(key=lambda pair: pair[0].symbol)
        all_headers = CompactModuleClassProjection.from_modules(modules.modules)
        scope_cache: dict[tuple[str, Path | None], RegistrationOwners] = {}
        candidates: list[HandRolledRegistration] = []
        for indexed_class, roles in target_classes:
            if (scope := scope_cache.get((key := (indexed_class.module_name.split('.')[0], DeclaredRoot.nearest_pyproject(Path(indexed_class.file_path)))))) is None:
                scope = RegistrationOwners.for_package(all_headers, indexed_class.module_name, Path(indexed_class.file_path))
                scope_cache[key] = scope
            if (owners := ranked(scope.candidates(frozenset({indexed_class.symbol}), roles, 0))): candidates.append(HandRolledRegistration(indexed_class, roles[0], owners, scope))
        return self._normalize_findings(self._findings_for_candidates(candidates, config), config)
    finding_spec = finding_spec_template(PatternId.AUTO_REGISTER_META, 'A class registers its family by hand while a dependency already owns registration', 'The class stores each class it creates (as a metaclass) or each subclass (from `__init_subclass__`) into a mapping itself. A package the project already depends on declares a class whose creation path does the same, read from its installed source. Keeping both keeps two registration algorithms whose uniqueness and inheritance rules drift apart.', 'the installed owner, composed by the family root; the local registration deleted', 'a scanned class whose creation path stores the created class into a mapping, beside an installed class whose creation path does', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.MANUAL_REGISTRATION, ObservationTag.CLASS_FAMILY))
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[HandRolledRegistration, ...]:
        candidates: list[HandRolledRegistration] = [HandRolledRegistration(indexed_class, roles[0], owners, scope) for indexed_class in sorted(context.class_index.classes_by_symbol.values(), key=lambda item: item.symbol) if (roles := RegistrationRole.played((facts := indexed_class.registry_facts).stores_created_class, facts.stores_subclass)) if (owners := ranked((scope := context.cached((RegistrationOwners, indexed_class.module_name.split('.')[0], DeclaredRoot.nearest_pyproject(Path(indexed_class.file_path))), lambda: RegistrationOwners.for_package(context.projections, indexed_class.module_name, Path(indexed_class.file_path)))).candidates(frozenset({indexed_class.symbol}), roles, 0)))]
        return tuple(candidates)
    def _finding_for_candidate(self, candidate: HandRolledRegistration) -> RefactorFinding:
        return self.build_finding(f'`{candidate.indexed_class.qualname}` {candidate.role.finding_text}. Installed owners (confidence uncalibrated): ' + OwnerCandidate.ranked_text(candidate.owners) + '. Move: make the family inherit or compose ' + f"`{candidate.owners[0].installed.symbol}` and delete this class's own registration. Considered: " + (', '.join(candidate.scope.distributions) or 'no distributions') + f'; {candidate.scope.premise}' + ''.join((f'; gap: {gap}' for gap in candidate.scope.gaps)) + '.', (candidate.location,))
__all__ = ('HandRolledRegistration', 'HandRolledRegistrationDetector')
