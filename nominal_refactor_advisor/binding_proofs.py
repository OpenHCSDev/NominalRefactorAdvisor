from __future__ import annotations
import ast
from collections import defaultdict
from dataclasses import dataclass, field
from functools import cached_property
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_index import CompactModuleStarImportOrigin, ModuleNominalBindingAuthority, ModuleNominalBindingSnapshotPolicy, ModuleNominalBindingView, ModuleNominalBindingWitness, RepositoryPublicExposureAuthority, module_star_import_origins, nominal_reference_root_name
from nominal_refactor_advisor.public_exports import CompactModulePublicExportContract, CompactPublicNameExposure, module_public_export_contract

@dataclass(frozen=True)
class RepositoryModuleBindingProof(RepositoryPublicExposureAuthority, ModuleNominalBindingView):
    modules: tuple[ParsedModule, ...]
    _public_export_contracts: dict[str, CompactModulePublicExportContract] = field(default_factory=dict, init=False, repr=False, compare=False)
    _star_import_origins: dict[str, tuple[CompactModuleStarImportOrigin, ...]] = field(default_factory=dict, init=False, repr=False, compare=False)
    @cached_property
    def _modules_by_unique_name(self) -> dict[str, ParsedModule]:
        counts: dict[str, int] = defaultdict(int)
        for module in self.modules: counts[module.module_name] += 1
        return {module.module_name: module for module in self.modules if counts[module.module_name] == 1}
    def contains_module(self, module_name: str) -> bool: return module_name in self._modules_by_unique_name
    def exposure_for(self, module_name: str, binding_name: str) -> CompactPublicNameExposure:
        if (module := self._modules_by_unique_name.get(module_name)) is None: return CompactPublicNameExposure.UNRESOLVED
        if (contract := self._public_export_contracts.get(module_name)) is None:
            contract = module_public_export_contract(module)
            self._public_export_contracts[module_name] = contract
        return contract.exposure_for(binding_name)
    def star_import_origins_for(self, module_name: str) -> tuple[CompactModuleStarImportOrigin, ...]:
        if (cached := self._star_import_origins.get(module_name)) is not None: return cached
        if (module := self._modules_by_unique_name.get(module_name)) is None or not module.has_star_import:
            origins: tuple[CompactModuleStarImportOrigin, ...] = ()
        else: origins = module_star_import_origins(module)
        self._star_import_origins[module_name] = origins
        return origins
    def parse_excludes_star_imports(self, module: ParsedModule, name: str) -> bool: return True if not module.has_star_import else self.star_imports_exclude(module.module_name, name) if self.contains_module(module.module_name) else False
    def unshadowed_builtin_witness(self, module: ParsedModule, name: str, *, line: int, preceding_class_bound_names: frozenset[str]) -> ModuleNominalBindingWitness | None:
        return None if not (self.parse_excludes_star_imports(module, name) and ModuleNominalBindingAuthority(module).snapshot_before(line, policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION).resolves_unshadowed_builtin(name, preceding_class_bound_names=preceding_class_bound_names)) else ModuleNominalBindingWitness(f'builtins.{name}', name)
    def reference_witness_at(self, module: ParsedModule, reference: ast.expr, *, line: int) -> ModuleNominalBindingWitness | None:
        return None if (root_name := nominal_reference_root_name(reference)) is None or not self.parse_excludes_star_imports(module, root_name) else None if (qualified_name := ModuleNominalBindingAuthority(module).qualified_name_at(reference, line=line, policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION)) is None else ModuleNominalBindingWitness(qualified_name, root_name)
