"""Detector for a repo class that re-declares a contract a package it imports already owns."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    ParsedModule,
    ParsedModuleSet,
    collect_family_items,
)
from nominal_refactor_advisor.class_index import (
    CompactClassFamilyIndex,
    CompactModuleClassProjectionFamily,
)
from nominal_refactor_advisor.detectors._base import (
    CompactClassIndexMultiProjectionDetector,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
    finding_spec_template,
)
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.severed_cooperative_super import _is_abstract_method
from nominal_refactor_advisor.restated_fact_observations import (
    NestedClassSiteFamily,
    RestatingSiteModule,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag


@dataclass(frozen=True)
class ClassContractSite(RestatingSite):
    """What one class body says about its contract.

    `abstract` names the members the class leaves to its subclasses; `declared` the members
    it defines; `read` the attribute names its body reads off any receiver, so a class that
    calls `cls.from_wire(...)` without defining it still states that it expects one."""

    abstract: tuple[str, ...]
    declared: tuple[str, ...]
    read: tuple[str, ...]

    @property
    def class_symbol(self) -> str:
        return self.group

    @property
    def name(self) -> str:
        return self.group.rpartition(".")[2]

    @property
    def states(self) -> frozenset[str]:
        return frozenset((*self.abstract, *self.declared, *self.read))


@dataclass(frozen=True)
class DispatchCopySite(RestatingSite):
    """A module function whose type-test ladder hands one arm to an imported owner's method
    of the same name: the owner already dispatches every arm the ladder restates."""

    owner_module: str
    owner: str
    method: str
    arms: int

    def foreign_owner(self) -> str:
        return f"{self.owner_module}.{self.owner}.{self.method}"


@dataclass(frozen=True)
class ClassContractModule(RestatingSiteModule):
    """One module's class contracts, its dispatch copies, and the absolute modules it imports
    names from."""

    sites: tuple[ClassContractSite, ...]
    imported_modules: tuple[str, ...] = ()
    dispatch_copies: tuple[DispatchCopySite, ...] = ()


_MIN_LADDER_ARMS = 3


class ClassContractProjectionFamily(NestedClassSiteFamily[ClassContractModule]):
    """Per-module class contracts; read alike from scanned and installed source."""

    item_type = ClassContractModule
    focused_report_local_only = False

    @classmethod
    def build_module(
        cls, parsed_module: ParsedModule, sites: tuple[ClassContractSite, ...]
    ) -> ClassContractModule:
        imported = sorted(
            {
                node.module
                for node in ast.walk(parsed_module.module)
                if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
            }
        )
        return ClassContractModule(
            module_name=parsed_module.module_name,
            sites=sites,
            imported_modules=tuple(imported),
            dispatch_copies=tuple(cls._dispatch_copies(parsed_module)),
        )

    @staticmethod
    def _dispatch_copies(parsed_module: ParsedModule) -> Iterator[DispatchCopySite]:
        imported_from = {
            alias.asname or alias.name: node.module
            for node in parsed_module.module.body
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module
            for alias in node.names
        }
        for function in parsed_module.module.body:
            if not isinstance(function, ast.FunctionDef):
                continue
            arms = sum(
                1
                for statement in function.body
                if isinstance(statement, ast.If) and isinstance(statement.body[-1], ast.Return)
            )
            if arms < _MIN_LADDER_ARMS:
                continue
            words = frozenset(function.name.strip("_").split("_"))
            for node in ast.walk(function):
                match node:
                    case ast.Call(func=ast.Attribute(value=ast.Name(id=owner), attr=method)) if (
                        owner in imported_from and method in words
                    ):
                        symbol = f"{parsed_module.module_name}.{function.name}"
                        yield DispatchCopySite(
                            file_path=parsed_module.file_path,
                            lineno=function.lineno,
                            symbol=symbol,
                            group=symbol,
                            detail=(owner, method),
                            owner_module=imported_from[owner],
                            owner=owner,
                            method=method,
                            arms=arms,
                        )
                        break

    @classmethod
    def class_sites(
        cls, parsed_module: ParsedModule, node: ast.ClassDef, qualname: tuple[str, ...]
    ) -> Iterator[ClassContractSite]:
        symbol = f"{parsed_module.module_name}.{'.'.join(qualname)}"
        functions = [
            member for member in node.body if isinstance(member, ast.FunctionDef | ast.AsyncFunctionDef)
        ]
        yield ClassContractSite(
            file_path=parsed_module.file_path,
            lineno=node.lineno,
            symbol=symbol,
            group=symbol,
            detail=(node.name,),
            abstract=tuple(sorted({f.name for f in functions if _is_abstract_method(f)})),
            declared=tuple(sorted({f.name for f in functions if not _is_abstract_method(f)})),
            read=tuple(
                sorted(
                    {
                        attribute.attr
                        for attribute in ast.walk(node)
                        if isinstance(attribute, ast.Attribute) and isinstance(attribute.ctx, ast.Load)
                    }
                )
            ),
        )


@dataclass(frozen=True)
class ParallelContractSite:
    """A repo class re-declaring the contract of a same-named class it never inherits."""

    repo: ClassContractSite
    foreign: ClassContractSite


def _foreign_classes(module_name: str) -> tuple[ClassContractSite, ...]:
    found = InstalledModule.family_items(module_name, ClassContractProjectionFamily)
    if found is None:
        return ()
    return tuple(site for module in found for site in module.sites)


def _parallel_contracts(
    class_index: CompactClassFamilyIndex, contract_modules: Sequence[ClassContractModule]
) -> Iterator[ParallelContractSite]:
    scanned = frozenset(module.module_name for module in contract_modules)
    repo_sites = {
        site.class_symbol: site
        for module in contract_modules
        for site in module.sites
    }
    authority = class_index.declared_mro_authority
    abstract_by_imported: dict[str, tuple[ClassContractSite, ...]] = {}
    for module in contract_modules:
        if not module.sites:
            continue
        foreign_by_name: dict[str, list[ClassContractSite]] = {}
        for imported in module.imported_modules:
            if imported in scanned:
                continue
            abstract_foreign = abstract_by_imported.get(imported)
            if abstract_foreign is None:
                abstract_foreign = tuple(
                    foreign for foreign in _foreign_classes(imported) if foreign.abstract
                )
                abstract_by_imported[imported] = abstract_foreign
            for foreign in abstract_foreign:
                foreign_by_name.setdefault(foreign.name, []).append(foreign)
        if not foreign_by_name:
            continue
        for site in module.sites:
            if site.name not in foreign_by_name:
                continue
            family = (site.class_symbol, *class_index.descendant_symbols(site.class_symbol))
            stated = frozenset().union(*(repo_sites[symbol].states for symbol in family if symbol in repo_sites))
            ancestors = frozenset(declaration.symbol for declaration in authority.lookup_prefix(site.class_symbol))
            for foreign in foreign_by_name[site.name]:
                if foreign.class_symbol not in ancestors and frozenset(foreign.abstract) <= stated:
                    yield ParallelContractSite(site, foreign)


def _dispatch_copies(contract_modules: Sequence[ClassContractModule]) -> Iterator[DispatchCopySite]:
    scanned = frozenset(module.module_name for module in contract_modules)
    for module in contract_modules:
        for copy in module.dispatch_copies:
            if copy.owner_module not in scanned:
                yield copy


class ParallelForeignContractDetector(CompactClassIndexMultiProjectionDetector):
    """Detect a repo class re-declaring the contract of a same-named imported class."""

    detector_id = "parallel_foreign_contract"
    module_projection_families = (
        ClassContractProjectionFamily,
        CompactModuleClassProjectionFamily,
    )
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_contracts = scope_context.target_items_by_family.get(
            ClassContractProjectionFamily, ()
        )
        if not target_contracts:
            return {}
        scanned = frozenset(scope_context.sources_by_mod)
        class_index = scope_context.class_index
        classes = class_index.classes_by_symbol
        extra_mods: set[str] = set()
        has_match = False
        for module in target_contracts:
            if any(
                copy.owner_module not in scanned
                for copy in module.dispatch_copies  # type: ignore[attr-defined]
            ):
                has_match = True
            foreign_names: set[str] = set()
            for imported in module.imported_modules:  # type: ignore[attr-defined]
                if imported in scanned:
                    continue
                for foreign in _foreign_classes(imported):
                    if foreign.abstract:
                        foreign_names.add(foreign.name)
            if not foreign_names:
                continue
            for site in module.sites:  # type: ignore[attr-defined]
                if site.name not in foreign_names:
                    continue
                has_match = True
                for desc in class_index.descendant_symbols(site.class_symbol):
                    desc_cls = classes.get(desc)
                    if desc_cls is not None:
                        extra_mods.add(desc_cls.module_name)
        if not has_match:
            return {}
        return {
            ClassContractProjectionFamily: scope_context.target_module_names | extra_mods
        }
    finding_spec = finding_spec_template(
        PatternId.PARALLEL_FOREIGN_CONTRACT,
        "Repo class re-declares a contract an imported package owns (IDEN-3)",
        "A class takes the name of a class in a package its module imports and states that "
        "class's whole abstract contract, by defining it, leaving it to subclasses or calling it, "
        "without inheriting it. Two declarations of one contract mean two codecs, two registries "
        "and hand-written conversions between them.",
        "inherit the imported class and delete the repo declaration, rebasing its subclasses "
        "onto the owner",
        "repo class with the name and abstract-member contract of a class in an imported package",
        (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.MRO_ORDERING),
        (ObservationTag.CLASS_FAMILY,),
    )

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(m for m in modules if includes_path(m.path))
        if not target_modules:
            return []
        scanned = frozenset(m.module_name for m in modules)
        class_index = CompactClassFamilyIndex.from_modules(tuple(modules))
        target_contracts = [
            item
            for m in target_modules
            for item in collect_family_items(m, ClassContractProjectionFamily)
        ]
        # Collect `ClassContractProjectionFamily` on descendants of any target class
        # whose name collides with a foreign imported class.
        mod_by_file = {m.file_path: m for m in modules}
        extra_paths: set[str] = set()
        target_paths = frozenset(m.file_path for m in target_modules)
        authority = class_index.declared_mro_authority
        repo_sites = {
            site.class_symbol: site
            for module in target_contracts
            for site in module.sites
        }
        matched_foreign_by_mod: dict[str, dict[str, list[ClassContractSite]]] = {}
        for module in target_contracts:
            foreign_by_name: dict[str, list[ClassContractSite]] = {}
            for imported in module.imported_modules:
                if imported in scanned:
                    continue
                for foreign in _foreign_classes(imported):
                    if foreign.abstract:
                        foreign_by_name.setdefault(foreign.name, []).append(foreign)
            if not foreign_by_name:
                continue
            matched_foreign_by_mod[module.module_name] = foreign_by_name
            for site in module.sites:
                if site.name not in foreign_by_name:
                    continue
                for desc in class_index.descendant_symbols(site.class_symbol):
                    desc_cls = class_index.classes_by_symbol.get(desc)
                    if desc_cls is not None and desc_cls.file_path not in target_paths:
                        extra_paths.add(desc_cls.file_path)
        for path in extra_paths:
            mod = mod_by_file.get(path)
            if mod is not None:
                for item in collect_family_items(mod, ClassContractProjectionFamily):
                    for site in item.sites:
                        repo_sites[site.class_symbol] = site

        parallel_sites: list[ParallelContractSite] = []
        for module in target_contracts:
            matched_foreign = matched_foreign_by_mod.get(module.module_name)
            if not matched_foreign:
                continue
            for site in module.sites:
                if site.name not in matched_foreign:
                    continue
                family = (
                    site.class_symbol,
                    *class_index.descendant_symbols(site.class_symbol),
                )
                stated = frozenset().union(
                    *(repo_sites[symbol].states for symbol in family if symbol in repo_sites)
                )
                ancestors = frozenset(
                    declaration.symbol
                    for declaration in authority.lookup_prefix(site.class_symbol)
                )
                for foreign in matched_foreign[site.name]:
                    if (
                        foreign.class_symbol not in ancestors
                        and frozenset(foreign.abstract) <= stated
                    ):
                        parallel_sites.append(ParallelContractSite(site, foreign))

        dispatch_copies = [
            copy
            for module in target_contracts
            for copy in module.dispatch_copies
            if copy.owner_module not in scanned
        ]
        return [
            self.build_finding(
                f"`{site.repo.class_symbol}` takes the name of `{site.foreign.class_symbol}`, "
                f"which its module imports from, and states its whole abstract contract "
                f"({', '.join(f'`{name}`' for name in site.foreign.abstract)}) without "
                "inheriting it: one contract, two declarations.",
                (site.repo.location, site.foreign.location),
            )
            for site in parallel_sites
        ] + [
            self.build_finding(
                f"`{copy.symbol}` dispatches on the type of its argument in {copy.arms} arms and "
                f"hands one of them to `{copy.foreign_owner()}`, the imported owner of that "
                "dispatch: the other arms restate cases the owner already encodes.",
                (copy.location,),
            )
            for copy in dispatch_copies
        ]

    def _findings_from_compact_projection_groups_context(
        self,
        projections_by_family: CompactProjectionGroups,
        context: object | None,
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        class_index = CompactClassFamilyIndex.require(context)
        contract_modules = ClassContractProjectionFamily.modules_in(projections_by_family)
        return [
            self.build_finding(
                f"`{site.repo.class_symbol}` takes the name of `{site.foreign.class_symbol}`, "
                f"which its module imports from, and states its whole abstract contract "
                f"({', '.join(f'`{name}`' for name in site.foreign.abstract)}) without "
                "inheriting it: one contract, two declarations.",
                (site.repo.location, site.foreign.location),
            )
            for site in _parallel_contracts(class_index, contract_modules)
        ] + [
            self.build_finding(
                f"`{copy.symbol}` dispatches on the type of its argument in {copy.arms} arms and "
                f"hands one of them to `{copy.foreign_owner()}`, the imported owner of that "
                "dispatch: the other arms restate cases the owner already encodes.",
                (copy.location,),
            )
            for copy in _dispatch_copies(contract_modules)
        ]


__all__ = (
    "ClassContractModule",
    "ClassContractProjectionFamily",
    "ClassContractSite",
    "DispatchCopySite",
    "ParallelContractSite",
    "ParallelForeignContractDetector",
)
