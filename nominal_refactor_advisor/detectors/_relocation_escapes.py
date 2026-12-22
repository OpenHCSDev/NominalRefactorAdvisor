from __future__ import annotations
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import cached_property
import os
from pathlib import Path, PurePath
from typing import ClassVar, Generic
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModuleSet
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactModuleClassProjectionFamily, DefinedOrAbsent
from nominal_refactor_advisor.detectors._base import CompactClassIndexMultiProjectionDetector, CompactModuleProjectionDetectorMixin, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._restated_facts import ContextT, RestatedFact, RestatedFactDetector, _listed
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.restated_fact_recipes import AttributeAliasMethodFindingRecipeSynthesizer
from nominal_refactor_advisor.relocation_escape_observations import AttributeAliasSiteFamily, ClassMethods, DefinitionNames, ModuleDefinitionNames, NumberedDefinitionSite, NumberedDefinitionSiteFamily, ScanFactsT, ScanModule, ScanSiteT, SingleSiteFamilySite, SingleSiteFamilySiteFamily, SingleSiteModuleUses
from nominal_refactor_advisor.resident_store import sheddable_lru_cache
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
ScanJoinedEscapeDetector = declare_member('ScanJoinedEscapeDetector', (CompactModuleProjectionDetectorMixin[ScanModule[ScanSiteT, ScanFactsT]], RestatedFactDetector[ContextT, ScanSiteT], Generic[ScanSiteT, ScanFactsT, ContextT]), _annotations={'module_projection_family': 'ClassVar[type[ScanSiteFamily]]'}, has_required_target_projections=classmethod(lambda cls, families, target_projections_by_family: any((m.sites for m in cls.module_projection_family.modules_in(target_projections_by_family)))), joined=abstractmethod(lambda self, modules: None), _findings_from_compact_projections=lambda self, projections, config: self.findings_from_sites((s for m in projections for s in m.sites), self.joined(projections)))
FileScopedEscapeDetector = declare_member('FileScopedEscapeDetector', (ScanJoinedEscapeDetector[ScanSiteT, ScanFactsT, ContextT],), restater_of=lambda self, site, context: (site.file_path, '', ''))
GroupMembershipEscapeDetector = declare_member('GroupMembershipEscapeDetector', (FileScopedEscapeDetector[RestatingSite, ScanFactsT, frozenset[str]],), restates=lambda self, site, context: site.group in context)

@sheddable_lru_cache(maxsize=16384)
def is_test_module_path(file_path: str | PurePath) -> bool:
    norm = os.fspath(file_path).replace('\\', '/').rstrip('/')
    return (norm[s + 1:] if (s := norm.rfind('/')) != -1 else norm).startswith('test_') or ('test' in norm and any((p in ('tests', 'test') for p in norm.split('/'))))

class NumberedSiblingDetector(ScanJoinedEscapeDetector[NumberedDefinitionSite, ModuleDefinitionNames, DefinitionNames]):
    module_projection_family = NumberedDefinitionSiteFamily
    supports_focused_report_scope = True
    restated = RestatedFact(fact='The counter says the name was already taken: a second declaration stands beside the first under the same words, so the name no longer tells a reader or a consumer which one answers, and whatever the two share is declared twice.', owner='The owner is the existing declaration. The numbered one is the same thing (use the first), a member of its family (derive from it, named for what differs), or a different thing (named for what it is).', factoring='Compare each numbered definition with the one it numbers. Identical bodies fold into the first. Bodies that differ in one value become one definition with that value declared per member. A generator that would emit a taken name asks for an owner instead of counting.')
    finding_spec = restated.spec(PatternId.NUMBERED_SIBLING, 'Definition numbered beside an existing one', 'one declaration per name: the numbered definition folded into, derived from, or named apart from the one it numbers', 'a class named as a class the scan declares plus a counter of two or more that does not derive from it, or a function so named in the module that declares the unnumbered one', (CapabilityTag.NOMINAL_IDENTITY,), (ObservationTag.CLASS_FAMILY,))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        target_mods = tuple((m for m in modules if includes_path(m.path)))
        if not (target_sites := [s for m in target_mods for s in NumberedDefinitionSiteFamily.sites(m)]): return []
        target_stems = frozenset((s.group for s in target_sites if s.is_class_site))
        fn_by_mod = {m.module_name: frozenset(NumberedDefinitionSiteFamily.facts(m).function_names) for m in target_mods}
        class_names, all_sites = (set(), list(target_sites))
        if target_stems:
            target_paths = frozenset((m.path for m in target_mods))
            for m in modules:
                if 'class ' not in m.source or not any((st in m.source for st in target_stems)): continue
                batch = m.in_memory_family_batch(NumberedDefinitionSiteFamily)
                rec = batch.items[0] if batch is not None and batch.items else None
                cnames = rec.facts.class_names if rec is not None else NumberedDefinitionSiteFamily.facts(m).class_names
                class_names.update((n for n in cnames if n in target_stems))
                if m.path not in target_paths:
                    msites = rec.sites if rec is not None else NumberedDefinitionSiteFamily.sites(m)
                    all_sites.extend((s for s in msites if s.is_class_site and s.group in target_stems))
        return [f for f in self.findings_from_sites(all_sites, DefinitionNames(class_names=frozenset(class_names), function_names_by_module=fn_by_mod)) if any((includes_path(Path(loc.file_path)) for loc in f.evidence))]
    def joined(self, modules: Sequence[ScanModule[NumberedDefinitionSite, ModuleDefinitionNames]]) -> DefinitionNames: return DefinitionNames(class_names=frozenset((n for m in modules for n in m.facts.class_names)), function_names_by_module={m.module_name: frozenset(m.facts.function_names) for m in modules})
    def restates(self, site: NumberedDefinitionSite, context: DefinitionNames) -> bool: return site.numbers_existing(context)
    def restater_of(self, site: NumberedDefinitionSite, context: DefinitionNames) -> tuple[str, str, str]: return site.restater()
    def describe(self, sites: Sequence[NumberedDefinitionSite], context: DefinitionNames) -> str: return f"`{sites[0].group}` is declared, and {len(sites)} more definition(s) in {len({s.file_path for s in sites})} file(s) take its name with a counter: {_listed((f'`{s.detail[0]}`' for s in sites))}."

NamedElsewhere = declare_record('NamedElsewhere', [('modules_by_name', 'dict[str, frozenset[str]]'), ('attr_reads_by_name', 'dict[str, int]')], namespace={'admits': lambda self, site: site.admitted_by(self.modules_by_name, self.attr_reads_by_name)})
_CallableFamilyOwner = declare_member('_CallableFamilyOwner', (DefinedOrAbsent[str],), defined=lambda self, owner, declaration: (owner.symbol,))

class SingleSiteFamilyDetector(CompactClassIndexMultiProjectionDetector, RestatedFactDetector[NamedElsewhere, SingleSiteFamilySite]):
    module_projection_family = SingleSiteFamilySiteFamily
    module_projection_families = (SingleSiteFamilySiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    restated = RestatedFact(fact='Every member is built or registered solely for 1–2 call sites, so the family restates a local branch or literal membership set as declarations instead of serving multiple consumers or living on an existing owner.', owner='The owner is whatever already holds the decided value: the class that declares the optional or tagged field, or a family the scan already declares for this decision that other sites use.', factoring="Move each consumer's work onto the owner of the value the constructing function tests, as a method named for the work, or decode into the existing family. Where no owner exists, the branch or literal set at the consumer is the direct form: delete the family.")
    finding_spec = restated.spec(PatternId.SINGLE_SITE_FAMILY, 'Class family built and asked at one site', 'the decision on the owner of the decided value, or a family that more than one site asks', 'a module-level family constructed and asked at one site, a module-local `AutoRegisterMeta`/`__registry__` dispatch family queried at 1–2 sites or carrying 2+ empty key-only siblings, or a 2-member `from_optional` wrapper whose interface is read at most twice repo-wide', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    @staticmethod
    def _interface(site: SingleSiteFamilySite, class_index: CompactClassFamilyIndex) -> frozenset[str]:
        symbols = tuple((f'{site.module_name}.{n}' for n in (site.group, *site.detail)))
        providers: dict[str, set[str]] = defaultdict(set)
        seen: set[str] = set()
        for sym in symbols:
            for decl in class_index.declared_mro_authority.lookup_prefix(sym):
                if decl.symbol in seen: continue
                seen.add(decl.symbol)
                if (owner := class_index.class_for(decl.symbol)) is not None:
                    for n in owner.method_names:
                        if not (n.startswith('__') and n.endswith('__')): providers[n].add(owner.symbol)
        cands = tuple((n for n, owners in providers.items() if len(owners) >= 2))
        selected: dict[str, set[str]] = defaultdict(set)
        answers = _CallableFamilyOwner()
        for sym in symbols:
            for n in cands: selected[n].update(class_index.member_in_mro(sym, n).answer(answers))
        return frozenset((n for n, owners in selected.items() if len(owners) >= 2))
    def _projected_sites(self, modules: Sequence[ScanModule[SingleSiteFamilySite, SingleSiteModuleUses]], class_index: CompactClassFamilyIndex) -> list[SingleSiteFamilySite]:
        return [p for m in modules for s in m.sites if (p := s.projected(self._interface(s, class_index), m.facts)) is not None]
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: object | None, config: DetectorConfig) -> list[RefactorFinding]:
        modules = SingleSiteFamilySiteFamily.modules_in(projections_by_family)
        return self.findings_from_sites(self._projected_sites(modules, CompactClassFamilyIndex.require(context)), self.joined(modules))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_sites := self._projected_sites(tuple((SingleSiteFamilySiteFamily.item_type(module_name=m.module_name, sites=tuple(SingleSiteFamilySiteFamily.sites(m)), facts=SingleSiteFamilySiteFamily.facts(m)) for m in modules if includes_path(m.path) and 'class ' in m.source)), CompactClassFamilyIndex.from_modules(modules.modules))): return []
        needed_confined, needed_attrs = (set(), set())
        for s in target_sites: s.record_focused_needs(needed_confined, needed_attrs)
        needed_all = frozenset(needed_confined | needed_attrs)
        mods_by_name: dict[str, set[str]] = defaultdict(set)
        reads_by_name: dict[str, int] = defaultdict(int)
        for m in modules:
            if not any((n in m.source for n in needed_all)): continue
            batch = m.in_memory_family_batch(SingleSiteFamilySiteFamily)
            uses = batch.items[0].facts if batch is not None and batch.items else SingleSiteFamilySiteFamily.facts(m)
            for n in uses.named:
                if n in needed_confined: mods_by_name[n].add(m.module_name)
            for attr, cnt in uses.attr_read_counts:
                if attr in needed_attrs: reads_by_name[attr] += cnt
        return self.findings_from_sites(target_sites, NamedElsewhere({n: frozenset(ms) for n, ms in mods_by_name.items()}, dict(reads_by_name)))
    def joined(self, modules: Sequence[ScanModule[SingleSiteFamilySite, SingleSiteModuleUses]]) -> NamedElsewhere:
        mods_by_name: dict[str, set[str]] = defaultdict(set)
        reads_by_name: dict[str, int] = defaultdict(int)
        for m in modules:
            for n in m.facts.named: mods_by_name[n].add(m.module_name)
            for attr, cnt in m.facts.attr_read_counts: reads_by_name[attr] += cnt
        return NamedElsewhere({n: frozenset(ms) for n, ms in mods_by_name.items()}, dict(reads_by_name))
    def restates(self, site: SingleSiteFamilySite, context: NamedElsewhere) -> bool: return context.admits(site)
    def describe(self, sites: Sequence[SingleSiteFamilySite], context: NamedElsewhere) -> str: return (s := sites[0]).summary_sentence(_listed((f'`{m}`' for m in s.detail)), _listed((f'`{m}`' for m in s.asked)), _listed((f'`{c}`' for c in s.consumers)))

@dataclass(frozen=True)
class MethodDeclarations:
    bases_by_class: dict[str, frozenset[str]]
    declared_otherwise: frozenset[str]
    declared_otherwise_by_class: dict[str, frozenset[str]]
    classes_by_alias: dict[tuple[str, str], frozenset[str]]
    _ancestors_cache: dict[str, frozenset[str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    _mi_contract_cache: dict[tuple[str, str], frozenset[str]] = field(default_factory=dict, init=False, repr=False, compare=False)
    NEUTRAL_BASES: ClassVar[frozenset[str]] = frozenset({object.__name__, ABC.__name__, Generic.__name__})
    @cached_property
    def attributes_by_method(self) -> dict[str, frozenset[str]]:
        attrs: dict[str, set[str]] = defaultdict(set)
        for a, m in self.classes_by_alias: attrs[m].add(a)
        return {m: frozenset(ns) for m, ns in attrs.items()}
    def ancestors(self, name: str) -> frozenset[str]:
        if (cached := self._ancestors_cache.get(name)) is not None: return cached
        seen, pending = (set(), [name])
        while pending:
            for b in self.bases_by_class.get(pending.pop(), frozenset()):
                if b not in seen:
                    seen.add(b)
                    pending.append(b)
        res = self._ancestors_cache[name] = frozenset(seen)
        return res
    @cached_property
    def descendants_by_class(self) -> dict[str, tuple[str, ...]]:
        descs: dict[str, list[str]] = defaultdict(list)
        for cls_name in self.bases_by_class:
            for anc in self.ancestors(cls_name): descs[anc].append(cls_name)
        return {k: tuple(v) for k, v in descs.items()}
    def lineage_is_scanned(self, name: str) -> bool: return all((a in self.bases_by_class or a in self.NEUTRAL_BASES for a in self.ancestors(name)))
    def contract_ancestors(self, owner: str, method: str) -> frozenset[str]: return frozenset((a for a in self.ancestors(owner) if method in self.declared_otherwise_by_class.get(a, frozenset())))
    def mi_contract_ancestors(self, owner: str, method: str) -> frozenset[str]:
        if (cached := self._mi_contract_cache.get((key := (owner, method)))) is not None: return cached
        res = self.contract_ancestors(owner, method) or frozenset((a for d in self.descendants_by_class.get(owner, ()) for a in self.contract_ancestors(d, method)))
        self._mi_contract_cache[key] = res
        return res
    def is_repeated(self, attribute: str, method: str, owner: str) -> bool:
        oc = self.mi_contract_ancestors(owner, method)
        return any((o != owner and (bool(oc & (self.ancestors(o) | self.mi_contract_ancestors(o, method))) if oc else not self.mi_contract_ancestors(o, method)) for o in self.classes_by_alias[attribute, method]))
    def is_only_answer(self, attribute: str, method: str) -> bool: return method not in self.declared_otherwise and self.attributes_by_method[method] == frozenset({attribute})

class AttributeAliasMethodDetector(ScanJoinedEscapeDetector[RestatingSite, tuple[ClassMethods, ...], MethodDeclarations], AttributeAliasMethodFindingRecipeSynthesizer):
    module_projection_family = AttributeAliasSiteFamily
    supports_focused_report_scope = True
    restated = RestatedFact(fact="The method only returns a public attribute of its receiver. Where several classes spell that same body, one answer is written once per class; where no class declares the method any other way, two names answer one fact and a reader of the second name restates the first where a detector of that attribute's uses cannot see its spelling.", owner="The owner is the attribute's declaration. A consumer that needs the value reads it there; an answer shared by a family is declared once on the family's base.", factoring="For a repeated alias, declare the method once on the base the classes share and delete the copies. For a lone alias, replace each read with the attribute it returns, or with a method that does the consumer's work, and delete the alias.")
    finding_spec = restated.spec(PatternId.ATTRIBUTE_ALIAS_METHOD, 'Method renames an attribute of its receiver', "one name per fact: the attribute read where it is declared, and a family's shared answer declared once", "a public method whose body only returns one public attribute of its own receiver, bare or through str(), under a different name; either two or more classes declare that same alias, or the class's ancestors are all scanned and no class in the scan computes the method, declares it as a stub, or aliases another attribute under it", (CapabilityTag.NOMINAL_IDENTITY,), (ObservationTag.ATTRIBUTE_PROBE,))
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        if not (target_methods := frozenset((s.group for i in scope_context.target_items_by_family.get(AttributeAliasSiteFamily, ()) if isinstance(i, ScanModule) for s in i.sites))): return {}
        method_mods = frozenset((m for m, src in scope_context.sources_by_mod.items() if 'class ' in src and any((n in src for n in target_methods))))
        method_paths = frozenset((scope_context.file_path_by_mod[m] for m in method_mods if m in scope_context.file_path_by_mod))
        ci = scope_context.class_index
        needed = {s for sym, idx in ci.classes_by_symbol.items() if idx.file_path in method_paths for s in (sym, *ci.ancestor_symbols(sym))}
        return {AttributeAliasSiteFamily: method_mods | scope_context.module_names_for_symbols(needed)}
    def joined(self, modules: Sequence[ScanModule[RestatingSite, tuple[ClassMethods, ...]]]) -> MethodDeclarations:
        bases, decl_other, decl_by_cls, by_alias = (defaultdict(set), set(), defaultdict(set), defaultdict(set))
        for m in modules:
            for d in m.facts:
                bases[d.name].update(d.bases)
                decl_other.update(d.declared_otherwise)
                decl_by_cls[d.name].update(d.declared_otherwise)
            for s in m.sites: by_alias[s.detail[0], s.group].add(s.detail[1])
        return MethodDeclarations({n: frozenset(ns) for n, ns in bases.items()}, frozenset(decl_other), {n: frozenset(ns) for n, ns in decl_by_cls.items()}, {a: frozenset(ns) for a, ns in by_alias.items()})
    def restates(self, site: RestatingSite, context: MethodDeclarations) -> bool:
        attr, owner = site.detail
        return context.is_repeated(attr, site.group, owner) or (context.lineage_is_scanned(owner) and not context.mi_contract_ancestors(owner, site.group) and context.is_only_answer(attr, site.group))
    def restater_of(self, site: RestatingSite, context: MethodDeclarations) -> tuple[str, str, str]: return ('', site.detail[0], site.group)
    def describe(self, sites: Sequence[RestatingSite], context: MethodDeclarations) -> str: return f"`{sites[0].group}` only returns the receiver's `{sites[0].detail[0]}` in {len(sites)} class(es): {_listed((f'`{s.detail[1]}`' for s in sites))}."
