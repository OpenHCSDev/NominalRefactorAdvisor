"""Escapes: a finding closed by respelling the fact where it stood.

Each detector names one such spelling, observed on repositories whose finding
counts fell while the restated facts stayed: definitions numbered beside the
one whose name they wanted, class families built and asked at one site, and
methods that rename an attribute of their receiver. No codemod performs these
factorings; each finding carries the prescription.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path, PurePath
from typing import ClassVar, Generic

from nominal_refactor_advisor.ast_tools import (
    CollectedFamily,
    CollectedFamilyCacheContext,
    ParsedModuleSet,
    collect_family_items,
    suspend_cyclic_gc,
)
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.detectors._base import (
    CompactModuleProjectionDetectorMixin,
    CompactProjectionGroups,
    DetectorConfig,
    FocusedCompactScopeContext,
)
from nominal_refactor_advisor.detectors._restated_facts import (
    ContextT,
    RestatedFact,
    RestatedFactDetector,
    _listed,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_escape_observations import (
    AttributeAliasSiteFamily,
    ClassMethods,
    DefinitionNames,
    ModuleDefinitionNames,
    NumberedDefinitionSite,
    NumberedDefinitionSiteFamily,
    ScanFactsT,
    ScanModule,
    ScanSiteFamily,
    ScanSiteT,
    SingleSiteFamilySite,
    SingleSiteFamilySiteFamily,
    SingleSiteModuleUses,
)
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_overlap import FoldSharedDeclarationsIntoBaseOperation
from nominal_refactor_advisor.refactors.function_operations import InlineForwarderOperation
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.refactors.finding_recipes import PrewarmTypeCheckerMixin
from nominal_refactor_advisor.codemod_runtime import RefactorRecipe
from nominal_refactor_advisor.refactors.sibling_overrides import SiblingOverrideFindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.sibling_overrides import sibling_override_candidates
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept


class ScanJoinedEscapeDetector(
    CompactModuleProjectionDetectorMixin[ScanModule[ScanSiteT, ScanFactsT]],
    RestatedFactDetector[ContextT, ScanSiteT],
    Generic[ScanSiteT, ScanFactsT, ContextT],
):
    """An escape whose sites come from one family and whose join is what that
    family's module records say across the whole scan."""

    module_projection_family: ClassVar[type[ScanSiteFamily]]

    @abstractmethod
    def joined(self, modules: Sequence[ScanModule[ScanSiteT, ScanFactsT]]) -> ContextT:
        """What the scan's module records add to each module's sites."""

    def _findings_from_compact_projections(
        self,
        projections: Sequence[ScanModule[ScanSiteT, ScanFactsT]],
        config: DetectorConfig,
    ) -> list[RefactorFinding]:
        del config
        return self.findings_from_sites(
            (site for module in projections for site in module.sites),
            self.joined(projections),
        )


class FileScopedEscapeDetector(
    ScanJoinedEscapeDetector[ScanSiteT, ScanFactsT, ContextT],
):
    """Scan-joined escape detector grouping findings one per declaring file."""

    @classmethod
    def has_required_target_projections(
        cls,
        families: tuple[type[CollectedFamily], ...],
        target_projections_by_family: CompactProjectionGroups,
    ) -> bool:
        """Every evidence location belongs to a recorded site's declaring file."""
        del families
        return any(
            module.sites
            for module in cls.module_projection_family.modules_in(
                target_projections_by_family
            )
        )

    def restater_of(
        self, site: ScanSiteT, context: ContextT
    ) -> tuple[str, str, str]:
        del context
        return (site.file_path, "", "")


class GroupMembershipEscapeDetector(
    FileScopedEscapeDetector[RestatingSite, ScanFactsT, frozenset[str]],
):
    """File-scoped escape detector admitting sites whose `group` is in the joined set."""

    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool:
        return site.group in context


def is_test_module_path(file_path: str) -> bool:
    """True when `file_path` belongs to a test module or `tests/` subtree."""

    pure = PurePath(file_path)
    return pure.name.startswith("test_") or any(
        part in {"tests", "test"} for part in pure.parts
    )


class NumberedSiblingDetector(
    ScanJoinedEscapeDetector[NumberedDefinitionSite, ModuleDefinitionNames, DefinitionNames],
):
    """A definition named as an existing one plus a counter, and not its member."""

    module_projection_family = NumberedDefinitionSiteFamily
    supports_focused_report_scope = True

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
        target_sites = [
            site
            for module in target_modules
            for site in NumberedDefinitionSiteFamily.sites(module)
        ]
        if not target_sites:
            return []
        target_class_stems = frozenset(
            site.group for site in target_sites if site.is_class_site
        )
        function_names_by_module = {
            module.module_name: frozenset(
                NumberedDefinitionSiteFamily.facts(module).function_names
            )
            for module in target_modules
        }
        class_names: set[str] = set()
        all_sites: list[NumberedDefinitionSite] = list(target_sites)
        if target_class_stems:
            target_paths = frozenset(module.path for module in target_modules)
            for module in modules:
                if "class " not in module.source:
                    continue
                if not any(stem in module.source for stem in target_class_stems):
                    continue
                batch = module.in_memory_family_batch(NumberedDefinitionSiteFamily)
                if batch is not None and batch.items:
                    mod_rec = batch.items[0]
                    class_names.update(
                        name
                        for name in mod_rec.facts.class_names
                        if name in target_class_stems
                    )
                    if module.path not in target_paths:
                        all_sites.extend(
                            site
                            for site in mod_rec.sites
                            if site.is_class_site
                            and site.group in target_class_stems
                        )
                else:
                    facts = NumberedDefinitionSiteFamily.facts(module)
                    class_names.update(
                        name for name in facts.class_names if name in target_class_stems
                    )
                    if module.path not in target_paths:
                        all_sites.extend(
                            site
                            for site in NumberedDefinitionSiteFamily.sites(module)
                            if site.is_class_site
                            and site.group in target_class_stems
                        )
        context = DefinitionNames(
            class_names=frozenset(class_names),
            function_names_by_module=function_names_by_module,
        )
        return [
            finding
            for finding in self.findings_from_sites(all_sites, context)
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]

    def joined(
        self, modules: Sequence[ScanModule[NumberedDefinitionSite, ModuleDefinitionNames]]
    ) -> DefinitionNames:
        return DefinitionNames(
            class_names=frozenset(
                name for module in modules for name in module.facts.class_names
            ),
            function_names_by_module={
                module.module_name: frozenset(module.facts.function_names) for module in modules
            },
        )

    restated = RestatedFact(
        fact="The counter says the name was already taken: a second declaration stands beside the first under the same words, so the name no longer tells a reader or a consumer which one answers, and whatever the two share is declared twice.",
        owner="The owner is the existing declaration. The numbered one is the same thing (use the first), a member of its family (derive from it, named for what differs), or a different thing (named for what it is).",
        factoring="Compare each numbered definition with the one it numbers. Identical bodies fold into the first. Bodies that differ in one value become one definition with that value declared per member. A generator that would emit a taken name asks for an owner instead of counting.",
    )
    finding_spec = restated.spec(
        PatternId.NUMBERED_SIBLING,
        "Definition numbered beside an existing one",
        "one declaration per name: the numbered definition folded into, derived from, or named apart from the one it numbers",
        "a class named as a class the scan declares plus a counter of two or more that does not derive from it, or a function so named in the module that declares the unnumbered one",
        (CapabilityTag.NOMINAL_IDENTITY,),
        (ObservationTag.CLASS_FAMILY,),
    )

    def restates(self, site: NumberedDefinitionSite, context: DefinitionNames) -> bool:
        return site.numbers_existing(context)

    def restater_of(
        self, site: NumberedDefinitionSite, context: DefinitionNames
    ) -> tuple[str, str, str]:
        return site.restater()

    def describe(self, sites: Sequence[NumberedDefinitionSite], context: DefinitionNames) -> str:
        files = len({site.file_path for site in sites})
        return (
            f"`{sites[0].group}` is declared, and {len(sites)} more definition(s) in "
            f"{files} file(s) take its name with a counter: "
            f"{_listed(f'`{site.detail[0]}`' for site in sites)}."
        )


@dataclass(frozen=True)
class NamedElsewhere:
    """For each name, the modules that import it by name or read it as an attribute,
    plus repo-wide attribute read counts."""

    modules_by_name: dict[str, frozenset[str]]
    attr_reads_by_name: dict[str, int]

    def admits(self, site: SingleSiteFamilySite) -> bool:
        """Whether this site is confined / low-use enough to report as a single-site family."""

        return site.admitted_by(self.modules_by_name, self.attr_reads_by_name)


class SingleSiteFamilyDetector(
    ScanJoinedEscapeDetector[SingleSiteFamilySite, SingleSiteModuleUses, NamedElsewhere],
):
    """A class family built and queried at 1–2 sites (direct, registry-backed, or `from_optional` wrapper)."""

    module_projection_family = SingleSiteFamilySiteFamily
    supports_focused_report_scope = True

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_sites = [
            site
            for module in modules
            if includes_path(module.path) and "class " in module.source
            for site in SingleSiteFamilySiteFamily.sites(module)
        ]
        if not target_sites:
            return []
        needed_confined: set[str] = set()
        needed_attr_counts: set[str] = set()
        for site in target_sites:
            site.record_focused_needs(needed_confined, needed_attr_counts)
        needed_all = frozenset(needed_confined | needed_attr_counts)
        modules_by_name: dict[str, set[str]] = defaultdict(set)
        attr_reads_by_name: dict[str, int] = defaultdict(int)
        for module in modules:
            source = module.source
            if not any(name in source for name in needed_all):
                continue
            batch = module.in_memory_family_batch(SingleSiteFamilySiteFamily)
            if batch is not None and batch.items:
                uses = batch.items[0].facts
            else:
                uses = SingleSiteFamilySiteFamily.facts(module)
            if needed_confined:
                for name in uses.named:
                    if name in needed_confined:
                        modules_by_name[name].add(module.module_name)
            if needed_attr_counts:
                for attr, count in uses.attr_read_counts:
                    if attr in needed_attr_counts:
                        attr_reads_by_name[attr] += count
        context = NamedElsewhere(
            {name: frozenset(named_in) for name, named_in in modules_by_name.items()},
            dict(attr_reads_by_name),
        )
        return self.findings_from_sites(target_sites, context)

    def joined(
        self, modules: Sequence[ScanModule[SingleSiteFamilySite, SingleSiteModuleUses]]
    ) -> NamedElsewhere:
        modules_by_name: dict[str, set[str]] = defaultdict(set)
        attr_reads_by_name: dict[str, int] = defaultdict(int)
        for module in modules:
            for name in module.facts.named:
                modules_by_name[name].add(module.module_name)
            for attr, count in module.facts.attr_read_counts:
                attr_reads_by_name[attr] += count
        return NamedElsewhere(
            {name: frozenset(named_in) for name, named_in in modules_by_name.items()},
            dict(attr_reads_by_name),
        )

    restated = RestatedFact(
        fact="Every member is built or registered solely for 1–2 call sites, so the family restates a local branch or literal membership set as declarations instead of serving multiple consumers or living on an existing owner.",
        owner="The owner is whatever already holds the decided value: the class that declares the optional or tagged field, or a family the scan already declares for this decision that other sites use.",
        factoring="Move each consumer's work onto the owner of the value the constructing function tests, as a method named for the work, or decode into the existing family. Where no owner exists, the branch or literal set at the consumer is the direct form: delete the family.",
    )
    finding_spec = restated.spec(
        PatternId.SINGLE_SITE_FAMILY,
        "Class family built and asked at one site",
        "the decision on the owner of the decided value, or a family that more than one site asks",
        "a module-level family constructed and asked at one site, a module-local `AutoRegisterMeta`/`__registry__` dispatch family queried at 1–2 sites or carrying 2+ empty key-only siblings, or a 2-member `from_optional` wrapper whose interface is read at most twice repo-wide",
        (CapabilityTag.CLOSED_FAMILY_DISPATCH,),
        (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH),
    )

    def restates(self, site: SingleSiteFamilySite, context: NamedElsewhere) -> bool:
        return context.admits(site)

    def describe(self, sites: Sequence[SingleSiteFamilySite], context: NamedElsewhere) -> str:
        del context
        site = sites[0]
        return site.summary_sentence(
            _listed(f"`{member}`" for member in site.detail),
            _listed(f"`{method}`" for method in site.asked),
            _listed(f"`{consumer}`" for consumer in site.consumers),
        )


@dataclass(frozen=True)
class MethodDeclarations:
    """The scan's classes by simple name: their bases, the method names any class
    declares by computing or as a stub, and the attributes each method aliases."""

    bases_by_class: dict[str, frozenset[str]]
    declared_otherwise: frozenset[str]
    declared_otherwise_by_class: dict[str, frozenset[str]]
    classes_by_alias: dict[tuple[str, str], frozenset[str]]
    _ancestors_cache: dict[str, frozenset[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _mi_contract_cache: dict[tuple[str, str], frozenset[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    NEUTRAL_BASES: ClassVar[frozenset[str]] = frozenset(
        {object.__name__, ABC.__name__, Generic.__name__}
    )

    @cached_property
    def attributes_by_method(self) -> dict[str, frozenset[str]]:
        attributes: dict[str, set[str]] = defaultdict(set)
        for attribute, method in self.classes_by_alias:
            attributes[method].add(attribute)
        return {method: frozenset(names) for method, names in attributes.items()}

    def ancestors(self, name: str) -> frozenset[str]:
        cached = self._ancestors_cache.get(name)
        if cached is not None:
            return cached
        seen: set[str] = set()
        pending = [name]
        while pending:
            for base in self.bases_by_class.get(pending.pop(), frozenset()):
                if base not in seen:
                    seen.add(base)
                    pending.append(base)
        result = frozenset(seen)
        self._ancestors_cache[name] = result
        return result

    @cached_property
    def descendants_by_class(self) -> dict[str, tuple[str, ...]]:
        descendants: dict[str, list[str]] = defaultdict(list)
        for cls_name in self.bases_by_class:
            for ancestor in self.ancestors(cls_name):
                descendants[ancestor].append(cls_name)
        return {cls_name: tuple(members) for cls_name, members in descendants.items()}

    def lineage_is_scanned(self, name: str) -> bool:
        """Whether every ancestor is a class the scan declares: an unscanned base
        may declare the method as an interface the scan cannot read."""

        return all(
            ancestor in self.bases_by_class or ancestor in self.NEUTRAL_BASES
            for ancestor in self.ancestors(name)
        )

    def contract_ancestors(self, owner: str, method: str) -> frozenset[str]:
        """Scanned ancestors of `owner` that declare `method` as a contract or non-alias body."""

        return frozenset(
            ancestor
            for ancestor in self.ancestors(owner)
            if method in self.declared_otherwise_by_class.get(ancestor, frozenset())
        )

    def mi_contract_ancestors(self, owner: str, method: str) -> frozenset[str]:
        """Contract ancestors inherited by `owner`, or co-inherited by a scanned descendant via MI."""

        key = (owner, method)
        cached = self._mi_contract_cache.get(key)
        if cached is not None:
            return cached
        direct = self.contract_ancestors(owner, method)
        if direct:
            self._mi_contract_cache[key] = direct
            return direct
        result = frozenset(
            ancestor
            for descendant in self.descendants_by_class.get(owner, ())
            for ancestor in self.contract_ancestors(descendant, method)
        )
        self._mi_contract_cache[key] = result
        return result

    def is_repeated(self, attribute: str, method: str, owner: str) -> bool:
        """Whether two or more compatible classes spell this same alias."""

        owner_contracts = self.mi_contract_ancestors(owner, method)
        if owner_contracts:
            return any(
                other != owner
                and bool(owner_contracts & (self.ancestors(other) | self.mi_contract_ancestors(other, method)))
                for other in self.classes_by_alias[(attribute, method)]
            )
        return any(
            other != owner and not self.mi_contract_ancestors(other, method)
            for other in self.classes_by_alias[(attribute, method)]
        )

    def is_only_answer(self, attribute: str, method: str) -> bool:
        """Whether no class declares the method any other way: none computes it,
        none declares it as a stub, and none aliases another attribute under it."""

        return method not in self.declared_otherwise and self.attributes_by_method[
            method
        ] == frozenset({attribute})


class AttributeAliasMethodDetector(
    ScanJoinedEscapeDetector[RestatingSite, tuple[ClassMethods, ...], MethodDeclarations],
    PrewarmTypeCheckerMixin,
    FindingEvidenceActionKeysMixin,
    FindingRecipeSynthesizer,
    NominalBoundaryConcept,
):
    """A method that only returns one attribute of its receiver under another name,
    either spelled the same way by several classes or declared no other way
    anywhere in the scan."""

    module_projection_family = AttributeAliasSiteFamily
    supports_focused_report_scope = True

    @classmethod
    def focused_context_modules_by_family(
        cls,
        scope_context: FocusedCompactScopeContext,
    ) -> dict[type[CollectedFamily], frozenset[str] | None]:
        target_methods = frozenset(
            site.group
            for item in scope_context.target_items_by_family.get(
                AttributeAliasSiteFamily, ()
            )
            if isinstance(item, ScanModule)
            for site in item.sites
        )
        if not target_methods:
            return {}
        method_mods = frozenset(
            mod_name
            for mod_name, src in scope_context.sources_by_mod.items()
            if "class " in src and any(name in src for name in target_methods)
        )
        method_paths = frozenset(
            scope_context.file_path_by_mod[mod_name]
            for mod_name in method_mods
            if mod_name in scope_context.file_path_by_mod
        )
        class_index = scope_context.class_index
        needed_syms: set[str] = set()
        for sym, indexed in class_index.classes_by_symbol.items():
            if indexed.file_path in method_paths:
                needed_syms.add(sym)
                needed_syms.update(class_index.ancestor_symbols(sym))
        return {
            AttributeAliasSiteFamily: method_mods
            | scope_context.module_names_for_symbols(needed_syms)
        }

    def detect_focused_report_scope(
        self,
        modules: ParsedModuleSet,
        config: DetectorConfig,
        includes_path: Callable[[Path], bool],
    ) -> list[RefactorFinding]:
        del config
        target_modules = tuple(
            module
            for module in modules.modules
            if includes_path(module.path)
            and "class " in module.source
            and "return" in module.source
        )
        if not target_modules:
            return []
        with suspend_cyclic_gc():
            CollectedFamilyCacheContext.preload_family_batches(
                target_modules, AttributeAliasSiteFamily
            )
            target_sites = [
                site
                for module in target_modules
                for mod_rec in collect_family_items(module, AttributeAliasSiteFamily)
                for site in mod_rec.sites
            ]
            if not target_sites:
                return []
            target_methods = frozenset(site.group for site in target_sites)
            method_modules = [
                module
                for module in modules.modules
                if "class " in module.source
                and any(name in module.source for name in target_methods)
            ]
            method_paths = frozenset(module.file_path for module in method_modules)
            class_index = CompactClassFamilyIndex.from_modules(modules.modules)
            needed_paths: set[str] = set(method_paths)
            for sym, indexed in class_index.classes_by_symbol.items():
                if indexed.file_path in method_paths:
                    for anc in class_index.ancestor_symbols(sym):
                        anc_cls = class_index.classes_by_symbol.get(anc)
                        if anc_cls is not None:
                            needed_paths.add(anc_cls.file_path)
            class_modules = tuple(
                module
                for module in modules.modules
                if module.file_path in needed_paths and "class " in module.source
            )
            CollectedFamilyCacheContext.preload_family_batches(
                class_modules, AttributeAliasSiteFamily
            )
            bases: dict[str, set[str]] = defaultdict(set)
            declared_otherwise: set[str] = set()
            declared_otherwise_by_class: dict[str, set[str]] = defaultdict(set)
            classes_by_alias: dict[tuple[str, str], set[str]] = defaultdict(set)
            all_sites: list[RestatingSite] = []
            for module in class_modules:
                for mod_rec in collect_family_items(module, AttributeAliasSiteFamily):
                    for declared in mod_rec.facts:
                        bases[declared.name].update(declared.bases)
                        for name in declared.declared_otherwise:
                            if name in target_methods:
                                declared_otherwise.add(name)
                                declared_otherwise_by_class[declared.name].add(name)
                    for site in mod_rec.sites:
                        if site.group in target_methods:
                            attribute, owner_name = site.detail
                            classes_by_alias[(attribute, site.group)].add(owner_name)
                            all_sites.append(site)
        context = MethodDeclarations(
            {name: frozenset(names) for name, names in bases.items()},
            frozenset(declared_otherwise),
            {
                name: frozenset(names)
                for name, names in declared_otherwise_by_class.items()
            },
            {alias: frozenset(names) for alias, names in classes_by_alias.items()},
        )
        return [
            finding
            for finding in self.findings_from_sites(all_sites, context)
            if any(includes_path(Path(loc.file_path)) for loc in finding.evidence)
        ]

    def joined(
        self, modules: Sequence[ScanModule[RestatingSite, tuple[ClassMethods, ...]]]
    ) -> MethodDeclarations:
        bases: dict[str, set[str]] = defaultdict(set)
        declared_otherwise: set[str] = set()
        declared_otherwise_by_class: dict[str, set[str]] = defaultdict(set)
        classes_by_alias: dict[tuple[str, str], set[str]] = defaultdict(set)
        for module in modules:
            for declared in module.facts:
                bases[declared.name].update(declared.bases)
                declared_otherwise.update(declared.declared_otherwise)
                declared_otherwise_by_class[declared.name].update(
                    declared.declared_otherwise
                )
            for site in module.sites:
                attribute, owner = site.detail
                classes_by_alias[(attribute, site.group)].add(owner)
        return MethodDeclarations(
            {name: frozenset(names) for name, names in bases.items()},
            frozenset(declared_otherwise),
            {
                name: frozenset(names)
                for name, names in declared_otherwise_by_class.items()
            },
            {alias: frozenset(names) for alias, names in classes_by_alias.items()},
        )

    restated = RestatedFact(
        fact="The method only returns a public attribute of its receiver. Where several classes spell that same body, one answer is written once per class; where no class declares the method any other way, two names answer one fact and a reader of the second name restates the first where a detector of that attribute's uses cannot see its spelling.",
        owner="The owner is the attribute's declaration. A consumer that needs the value reads it there; an answer shared by a family is declared once on the family's base.",
        factoring="For a repeated alias, declare the method once on the base the classes share and delete the copies. For a lone alias, replace each read with the attribute it returns, or with a method that does the consumer's work, and delete the alias.",
    )
    finding_spec = restated.spec(
        PatternId.ATTRIBUTE_ALIAS_METHOD,
        "Method renames an attribute of its receiver",
        "one name per fact: the attribute read where it is declared, and a family's shared answer declared once",
        "a public method whose body only returns one public attribute of its own receiver, bare or through str(), under a different name; either two or more classes declare that same alias, or the class's ancestors are all scanned and no class in the scan computes the method, declares it as a stub, or aliases another attribute under it",
        (CapabilityTag.NOMINAL_IDENTITY,),
        (ObservationTag.ATTRIBUTE_PROBE,),
    )

    def restates(self, site: RestatingSite, context: MethodDeclarations) -> bool:
        attribute, owner = site.detail
        return context.is_repeated(attribute, site.group, owner) or (
            context.lineage_is_scanned(owner)
            and not context.mi_contract_ancestors(owner, site.group)
            and context.is_only_answer(attribute, site.group)
        )

    def restater_of(
        self, site: RestatingSite, context: MethodDeclarations
    ) -> tuple[str, str, str]:
        return ("", site.detail[0], site.group)

    def describe(self, sites: Sequence[RestatingSite], context: MethodDeclarations) -> str:
        return (
            f"`{sites[0].group}` only returns the receiver's `{sites[0].detail[0]}` in "
            f"{len(sites)} class(es): {_listed(f'`{site.detail[1]}`' for site in sites)}."
        )

    def evaluate_recipe_for_finding(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext | None = None,
    ) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation(
                "factoring an attribute-alias method requires source context and member evidence",
                (NeededInput.PROOF,),
            )
        if len(finding.evidence) == 1:
            return self._evaluate_lone_alias(finding, context)
        return self._evaluate_repeated_alias(finding, context)

    def _evaluate_lone_alias(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        member = finding.evidence[0]
        operation = InlineForwarderOperation(
            target=SourceRewriteTarget(file_path=member.file_path, qualname=member.symbol),
            rationale=f"Read the receiver attribute directly instead of calling alias `{member.symbol}`.",
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=f"Consumers read the aliased attribute directly; `{member.symbol}` is deleted.",
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    def _evaluate_repeated_alias(
        self,
        finding: RefactorFinding,
        context: CodemodSelectorContext,
    ) -> FindingRecipeEvaluation:
        snapshot = context.execution_snapshot()
        evidence_keys = frozenset(
            (location.file_path, location.symbol) for location in finding.evidence
        )
        override_candidate = next(
            (
                cand
                for cand in sibling_override_candidates(snapshot.class_overlap_verdicts)
                if frozenset(
                    (indexed.file_path, f"{indexed.qualname}.{cand.name}")
                    for indexed, _line in cand.answering
                )
                == evidence_keys
            ),
            None,
        )
        if override_candidate is not None:
            return override_candidate.evaluate_override_recipe(
                finding, context, SiblingOverrideFindingRecipeSynthesizer()
            )
        index = snapshot.overlap_class_index
        member_names = {
            location.symbol.rsplit(".", 1)[-1]
            for location in finding.evidence
            if "." in location.symbol
        }
        if len(member_names) != 1:
            return self.rejected_evaluation(
                "repeated attribute-alias evidence does not name a single member",
                (NeededInput.PROOF,),
            )
        (method_name,) = tuple(member_names)
        declaring_classes = []
        for location in finding.evidence:
            class_qualname = location.symbol.rsplit(".", 1)[0]
            class_symbol = index.symbol_for(
                file_path=location.file_path, qualname=class_qualname
            )
            if class_symbol is None:
                return self.rejected_evaluation(
                    f"`{location.symbol}` left the source",
                    (NeededInput.PROOF,),
                )
            declaring_classes.append(index.classes_by_symbol[class_symbol])
        shared_direct_bases = set.intersection(
            *(
                {
                    base
                    for base in indexed.resolved_base_symbols
                    if base in index.classes_by_symbol
                }
                for indexed in declaring_classes
            )
        )
        if len(shared_direct_bases) != 1:
            names = ", ".join(f"`{indexed.qualname}`" for indexed in declaring_classes)
            return self.rejected_evaluation(
                f"repeated attribute alias `{method_name}` across {names} has no single "
                "shared direct scanned base; declare or pick a shared base",
                (NeededInput.OWNER_PICK,),
            )
        base = index.classes_by_symbol[next(iter(shared_direct_bases))]
        operation = FoldSharedDeclarationsIntoBaseOperation(
            target=SourceRewriteTarget(
                file_path=base.file_path,
                qualname=base.qualname,
            ),
            member_names=(method_name,),
            rationale=(
                f"Declare `{method_name}` once on `{base.qualname}` and delete the "
                "repeated aliases on its subclasses."
            ),
        )
        try:
            recipe = RefactorRecipe(
                recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
                reason=(
                    f"Every subclass of `{base.qualname}` declares `{method_name}` "
                    "identically; hoist it onto the shared base."
                ),
            ).with_proved_operation(operation, context)
        except ValueError as error:
            return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)

    search_nice = 5
