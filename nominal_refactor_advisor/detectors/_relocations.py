from __future__ import annotations
from nominal_refactor_advisor.relocation_hints import member_reader_index_relocation_hint_for_members
import ast
import re
from abc import abstractmethod
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cached_property
from operator import attrgetter
from pathlib import Path
from typing import ClassVar, Generic, TypeVar
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModuleSet, collect_family_items
from nominal_refactor_advisor.class_index import NATIVE_METACLASS_BASES, CompactClassFamilyIndex, CompactModuleClassProjectionFamily, CompactRepositoryPublicExposureIndex
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import SourceTextGeometry
from nominal_refactor_advisor.declared_receivers import DeclaredReceiverTyping
from nominal_refactor_advisor.detectors._base import CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext
from nominal_refactor_advisor.detectors._restated_facts import EVIDENCED_CONSUMERS, JoinedRestatedFactDetector, RestatedFact, SingleFamilyRestatedFactDetector, _family_class_symbols_from_index, _listed, family_class_symbols
from nominal_refactor_advisor.detectors._sibling_family_duplication import external_base_qualified_names
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.hidden_imports import HiddenImportModuleFamily
from nominal_refactor_advisor.installed_ancestry import InstalledAncestry, external_method_declares_plural_return, installed_external_ancestry
from nominal_refactor_advisor.models import ConstantSubtypeAnswerMetrics, EmptyFindingMetrics, FindingMetrics, OwnStateBranchAnswerMetrics, RefactorFinding, ThreadedAbsenceMetrics, ZeroOneTupleMetrics
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.constant_subtype_answer import ConstantSubtypeAnswerFindingRecipeSynthesizer, DeleteConstantSubtypeAnswerOperation, PushConstantSubtypeAnswerOperation, find_answer_dispatch_site
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, PrewarmTypeCheckerMixin
from nominal_refactor_advisor.refactors.foreign_absence_branch import PushForeignAbsenceBranchOperation
from nominal_refactor_advisor.refactors.own_state_branch_answer import OwnStateBranchAnswerOperation, OwnStateBranchAnswerProof
from nominal_refactor_advisor.refactors.threaded_absence import ThreadedAbsenceProof, ThreadedAbsenceToFamilyOperation
from nominal_refactor_advisor.refactors.type_test_dispatch import InstanceDispatchKind, TypeTestDispatchProof
from nominal_refactor_advisor.refactors.zero_one_tuple import ZeroOneTupleProof, ZeroOneTupleToFamilyOperation
from nominal_refactor_advisor.relocation_hints import member_reader_index_from_modules
from nominal_refactor_advisor.relocation_observations import (
    BranchRead,
    ChurchDispatchRole,
    ChurchDispatchSiteFamily,
    ChurchFamilySummary,
    ClassShape,
    ClassShapeFamily,
    ConstantAnswerSiteFamily,
    ConsumerMemberObservation,
    ConsumerShapeFamily,
    ConsumerShapesModule,
    IteratedAbsenceSiteFamily,
    LambdaCall,
    LambdaFoldSiteFamily,
    OptionalFieldTrampolineSiteFamily,
    OwnStateBoolSiteFamily,
    RestatingSiteFamily,
    RestatingSiteModule,
    ThreadedAbsenceSiteFamily,
    ZeroOneIterableClassFamily,
    ZeroOneIterableClassInfo,
    ZeroOneTupleSiteFamily,
)
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
UseT = TypeVar('UseT', bound=ConsumerMemberObservation)

@dataclass(frozen=True)
class ReachingUses(Generic[UseT]):
    counted: tuple[UseT, ...]
    uncounted: tuple[UseT, ...]
    def locations(self) -> tuple[SourceLocation, ...]: return tuple((SourceLocation(u.file_path, u.lineno, u.symbol) for u in self.counted[:EVIDENCED_CONSUMERS]))
    def text(self, what: str) -> str:
        if not self.counted: return f'no scanned {what}.'
        shown = ' Not counted, their receiver resolves to no closed class: ' + _listed((f'{u.file_path}:{u.lineno}' for u in self.uncounted)) + '.' if self.uncounted else ''
        return f"{len(self.counted)} {what}: {_listed((f'{u.file_path}:{u.lineno}' for u in self.counted))}.{shown}"

@dataclass
class RelocationIndex:
    class_index: CompactClassFamilyIndex
    shapes: dict[str, ClassShape]
    branch_reads: dict[str, list[BranchRead]]
    lambda_calls: dict[str, list[LambdaCall]]
    typing: DeclaredReceiverTyping
    imported_modules: Mapping[str, tuple[str, ...]]
    _open_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _creates_classes_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _family_cache: dict[tuple[str, str], str] = field(default_factory=dict, init=False, repr=False, compare=False)
    _computed_by_member_cache: dict[str, dict[str, list[str]]] = field(default_factory=dict, init=False, repr=False, compare=False)
    def is_open(self, symbol: str) -> bool:
        if (cached := self._open_cache.get(symbol)) is not None: return cached
        classes = self.class_index.classes_by_symbol
        self._open_cache[symbol] = (res := symbol not in classes or not all((classes[lin].base_references_are_complete for lin in (symbol, *self.class_index.ancestor_symbols(symbol)))))
        return res
    def creates_classes(self, symbol: str) -> bool:
        if (cached := self._creates_classes_cache.get(symbol)) is not None: return cached
        classes = self.class_index.classes_by_symbol
        self._creates_classes_cache[symbol] = (res := any((ref.builtin_qualified_name in NATIVE_METACLASS_BASES for lin in (symbol, *self.class_index.ancestor_symbols(symbol)) if lin in classes for ref in classes[lin].base_references)))
        return res
    def declares(self, symbol: str, member: str) -> bool: return symbol in self.shapes and member in self.shapes[symbol].declared
    def family(self, symbol: str, member: str) -> str:
        if (cached := self._family_cache.get((key := (symbol, member)))) is not None: return cached
        if self.is_open(symbol): res = f'open {symbol}'
        else:
            declaring = [lin for lin in (symbol, *self.class_index.ancestor_symbols(symbol)) if self.declares(lin, member)]
            res = (declaring[0] if declaring else '') if len(declaring) <= 1 else ', '.join(sorted((lin for lin in declaring if not any((self.declares(anc, member) for anc in self.class_index.ancestor_symbols(lin))))))
        self._family_cache[key] = res
        return res
    @cached_property
    def _computed_symbols_by_member(self) -> dict[str, list[str]]:
        by_member: dict[str, list[str]] = defaultdict(list)
        for sym, shape in self.shapes.items():
            for member in shape.computed: by_member[member].append(sym)
        return dict(by_member)
    def computed_in_family(self, family: str, member: str) -> list[str]:
        if (by_family := self._computed_by_member_cache.get(member)) is None:
            grouped: dict[str, list[str]] = defaultdict(list)
            for sym in self._computed_symbols_by_member.get(member, ()): grouped[self.family(sym, member)].append(sym)
            by_family = self._computed_by_member_cache[member] = dict(grouped)
        return by_family.get(family, [])
    def non_church_computed_in_family(self, family: str, member: str) -> list[str]:
        return [sym for sym in self.computed_in_family(family, member) if (shape := self.shapes.get(sym)) is None or member not in shape.church_methods]
    def all_church_in_family(self, sites: Sequence[RestatingSite]) -> bool:
        member = sites[0].group
        return not self.non_church_computed_in_family(self.family(sites[0].detail[0], member), member) and all(((shape := self.shapes.get(s.detail[0])) is not None and member in shape.church_methods for s in sites))
    def imports_reach(self, source: str, target: str) -> bool:
        seen, pending = (set(), [source])
        while pending:
            if (mod := pending.pop()) == target: return True
            if mod not in seen:
                seen.add(mod)
                pending.extend(self.imported_modules.get(mod, ()))
        return False
    def movable(self, read: BranchRead, sites: Sequence[RestatingSite]) -> bool:
        homes = {idx.module_name for s in sites if (idx := self.class_index.classes_by_symbol.get(s.detail[0])) is not None}
        return not any((src not in homes and self.imports_reach(src, home) for src in read.body_sources for home in homes))
    def reaching(self, uses: Iterable[UseT], sites: Sequence[RestatingSite]) -> ReachingUses[UseT]:
        member = sites[0].group
        fam = self.family(sites[0].detail[0], member)
        counted: list[UseT] = []
        unresolved: list[UseT] = []
        for use in uses:
            match use.receiver.resolved(self.typing).class_symbols():
                case [sym] if self.creates_classes(sym): unresolved.append(use)
                case [sym] if sym == sites[0].detail[0]: counted.append(use)
                case [sym] if not self.is_open(sym):
                    if self.family(sym, member) == fam: counted.append(use)
                case _: unresolved.append(use)
        shown = {u.file_path for u in counted} | {s.file_path for s in sites}
        return ReachingUses(tuple(counted), tuple((u for u in unresolved if u.file_path in shown)))

def _relocation_index(projections_by_family: CompactProjectionGroups) -> RelocationIndex:
    reads: dict[str, list[BranchRead]] = defaultdict(list)
    calls: dict[str, list[LambdaCall]] = defaultdict(list)
    imported: dict[str, tuple[str, ...]] = {}
    for mod in ConsumerShapeFamily.modules_in(projections_by_family):
        imported[mod.module_name] = mod.imported_modules
        for r in mod.branch_reads: reads[r.member].append(r)
        for c in mod.lambda_calls: calls[c.member].append(c)
    if HiddenImportModuleFamily in projections_by_family:
        for hmod in HiddenImportModuleFamily.modules_in(projections_by_family): imported[hmod.module_name] = hmod.top_level_imported_modules
    class_index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
    return RelocationIndex(class_index, {s.symbol: s for m in ClassShapeFamily.modules_in(projections_by_family) for s in m.classes}, dict(reads), dict(calls), DeclaredReceiverTyping.from_projections(CompactModuleClassProjectionFamily.modules_in(projections_by_family), class_index), imported)

class RelocationDetector(JoinedRestatedFactDetector[RelocationIndex, RestatingSite]):
    compact_shared_group_context_builder = staticmethod(_relocation_index)
    focused_site_family: ClassVar[type[RestatingSiteFamily[RestatingSiteModule]] | None] = None
    focused_min_sites_per_member: ClassVar[int] = 1
    focused_needs_imported_modules: ClassVar[bool] = False
    @classmethod
    def _focused_consumer_members(cls, item: ConsumerShapesModule) -> Iterable[str]: return (r.member for r in item.branch_reads)
    @classmethod
    def _focused_consumer_source_matches(cls, source: str, pattern: re.Pattern[str]) -> bool: return pattern.search(source) is not None
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if (site_family := cls.focused_site_family) is None: return None
        target_sites = tuple((site for item in scope_context.target_items_by_family.get(site_family, ()) if isinstance(item, RestatingSiteModule) for site in item.sites))
        target_cons = tuple((item for item in scope_context.target_items_by_family.get(ConsumerShapeFamily, ()) if isinstance(item, ConsumerShapesModule)))
        local_counts = Counter((site.group for site in target_sites))
        if not (local_members := frozenset(set(local_counts) | {m for item in target_cons for m in cls._focused_consumer_members(item)})): return {}
        classes = scope_context.class_index.classes_by_symbol
        by_member: dict[str, list[str]] = defaultdict(list)
        for sym, indexed_cls in classes.items():
            for member in indexed_cls.member_binding_names:
                if member in local_members: by_member[member].append(sym)
        if not (surviving := frozenset((m for m in local_members if max(len(by_member.get(m, ())), local_counts.get(m, 0)) >= cls.focused_min_sites_per_member))): return {}
        declaring_mods = set(scope_context.target_module_names)
        for m in surviving: declaring_mods.update((classes[sym].module_name for sym in by_member.get(m, ()) if sym in classes))
        pattern = re.compile('\\.\\s*(?:' + '|'.join((re.escape(m) for m in sorted(surviving))) + ')\\b')
        consumer_mods = set(scope_context.target_module_names) | {mn for mn, src in scope_context.sources_by_mod.items() if mn not in scope_context.target_module_names and cls._focused_consumer_source_matches(src, pattern)}
        declaring_frozen = frozenset(declaring_mods)
        result: dict[type[CollectedFamily], frozenset[str] | None] = {site_family: declaring_frozen, ClassShapeFamily: declaring_frozen, ConsumerShapeFamily: frozenset(consumer_mods)}
        if cls.focused_needs_imported_modules: result[HiddenImportModuleFamily] = None
        return result
    @abstractmethod
    def group_of(self, site: RestatingSite, context: RelocationIndex) -> tuple[str, str, str]: raise NotImplementedError
    def metrics_for(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> FindingMetrics: return EmptyFindingMetrics()
    def findings_from_sites(self, sites: Iterable[RestatingSite], context: RelocationIndex) -> list[RefactorFinding]:
        groups: dict[tuple[str, str, str], list[RestatingSite]] = defaultdict(list)
        for site in sites: groups[self.group_of(site, context)].append(site)
        return [self.build_finding(f'{self.describe(ordered, context)} {self.restated.fact} Owner: {self.owner(ordered, context)} Factoring: {self.restated.factoring} {self.restated.recipe_status}', self.evidence(ordered, context), metrics=self.metrics_for(ordered, context)) for _k, group in sorted(groups.items()) if self.admits((ordered := sorted(group, key=attrgetter('file_path', 'lineno'))), context)]


def _site_is_numeric(site: RestatingSite) -> bool: return len(site.detail) > 2 and bool(site.detail[2])
def _site_interval_tag(site: RestatingSite) -> str: return site.detail[3] if len(site.detail) > 3 else ''
def _site_answer_label(site: RestatingSite) -> str:
    cls_name = site.detail[0].rsplit('.', 1)[-1]
    tag = _site_interval_tag(site)
    return f'{cls_name}={site.detail[1]} ({tag})' if tag else f'{cls_name}={site.detail[1]}'

def _is_disjoint_sign_partition(tags: set[str], lits: Sequence[float]) -> bool:
    if tags == {'>0'}: return bool(lits) and all(v <= 0.0 for v in lits)
    if tags == {'<0'}: return bool(lits) and all(v >= 0.0 for v in lits)
    return tags == {'<0', '>0'} and not lits

def _family_answer_requirements(sites: Sequence[RestatingSite]) -> tuple[bool, bool, bool]:
    if all(not _site_is_numeric(s) for s in sites): return (True, False, False)
    tags = {_site_interval_tag(s) for s in sites if _site_interval_tag(s)}
    if not tags:
        return (len({ast.literal_eval(s.detail[1]) for s in sites}) >= 2, True, False)
    if not all(_site_is_numeric(s) for s in sites): return (False, True, True)
    lits = [float(ast.literal_eval(s.detail[1])) for s in sites if not _site_interval_tag(s)]
    return (_is_disjoint_sign_partition(tags, lits), True, True)

class ConstantSubtypeAnswerDetector(RelocationDetector, ConstantSubtypeAnswerFindingRecipeSynthesizer):
    module_projection_families = (ConstantAnswerSiteFamily, CompactModuleClassProjectionFamily, ClassShapeFamily, ConsumerShapeFamily, HiddenImportModuleFamily)
    supports_focused_report_scope = True
    focused_site_family = ConstantAnswerSiteFamily
    focused_min_sites_per_member = 2
    focused_needs_imported_modules = True
    restated = RestatedFact(fact='Each constant answer restates which member of the family the object is, a second copy of the subtype identity the class already is; a consumer that branches on it re-derives the subtype.', owner='The owner is the family: the work each consumer selects with the answer belongs on the members as an override.', factoring="Replace each consumer's `if x.answer:` with a call of a method named for that consumer's work, declared abstract on the family base and overridden per member with the branch body; then delete the answer.", operations=(PushConstantSubtypeAnswerOperation, DeleteConstantSubtypeAnswerOperation))
    finding_spec = restated.spec(PatternId.CONSTANT_SUBTYPE_ANSWER, "A family's members answer which member they are", "a method per consumer's work, overridden on each member, instead of a constant answer the consumer branches on", 'a zero-argument method, property, class attribute, or ClassVar returning literal constants or disjoint sign/zero numeric intervals across two or more members of one class family, computed by none, and tested in a branch or pattern match', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    def metrics_for(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> FindingMetrics:
        member = sites[0].group
        family = context.family(sites[0].detail[0], member)
        consumer_locs = tuple((SourceLocation(u.file_path, u.lineno, u.symbol) for u in self.consumers(sites, context).counted))
        return ConstantSubtypeAnswerMetrics(member_name=member, declaring_family=family, consumer_symbol=consumer_locs[0].symbol if len(consumer_locs) == 1 else family.rsplit('.', 1)[-1], consumer_locations=consumer_locs)
    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        admitted, _, _ = _family_answer_requirements(sites)
        return len(sites) >= 2 and admitted and not context.computed_in_family(context.family(sites[0].detail[0], sites[0].group), sites[0].group) and bool(self.consumers(sites, context).counted)
    def consumers(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> ReachingUses[BranchRead]:
        admitted, req_pure, req_zero = _family_answer_requirements(sites)
        if not admitted: return ReachingUses((), ())
        candidates = (r for r in context.branch_reads.get(sites[0].group, ()) if (not req_pure or r.pure_discriminator) and (not req_zero or r.zero_sign_test))
        reaching = context.reaching(candidates, sites)
        return ReachingUses(tuple((r for r in reaching.counted if context.movable(r, sites))), reaching.uncounted)
    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        return f"""`{sites[0].group}` is answered by a constant in {len(sites)} members of one family ({_listed((_site_answer_label(s) for s in sites))}); {self.consumers(sites, context).text('branch test(s) read the name')}"""
    def evidence(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> tuple[SourceLocation, ...]: return (*super().evidence(sites, context), *self.consumers(sites, context).locations())

    def group_of(self, site, context): return (context.family(site.detail[0], site.group), site.group, '')

    def owner(self, sites, context): return f'{self.restated.owner} Declared first by: {context.family(sites[0].detail[0], sites[0].group)}.'

class OwnStateBranchAnswerDetector(RelocationDetector, FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    module_projection_families = (OwnStateBoolSiteFamily, CompactModuleClassProjectionFamily, ClassShapeFamily, ConsumerShapeFamily)
    supports_focused_report_scope = True
    focused_site_family = OwnStateBoolSiteFamily
    focused_min_sites_per_member = 1
    restated = RestatedFact(fact='The record is frozen, so the bool is fixed when the record is built; each branch on it restates a state of the record (an optional field present or absent, a kind) that its type does not declare.', owner="The owner is the record's type: its states as subtypes decided once at construction (present/absent subtypes for an optional field, one subtype per kind).", factoring="Decide the state where the record is built and build a subtype; move each caller's branch body onto the subtypes as a method named for the caller's work; delete the bool.", operations=(OwnStateBranchAnswerOperation,))
    finding_spec = restated.spec(PatternId.OWN_STATE_BRANCH_ANSWER, "A frozen record's derived bool selects its callers' branches", "the record's states declared as subtypes, with each caller's branch body as a method on them", "a `-> bool` property or zero-argument method of a frozen dataclass or NamedTuple whose single return probes one of the record's own fields for absence or a kind and calls only pure builtins, read by name in a branch test", (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.BRANCH_DISPATCH, ObservationTag.ATTRIBUTE_PROBE))
    def metrics_for(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> FindingMetrics:
        site = sites[0]
        return OwnStateBranchAnswerMetrics(record_symbol=site.detail[0], record_qualname=site.symbol.rpartition('.')[0], member_name=site.group, accessed_as=site.detail[1], consumer_locations=tuple((SourceLocation(u.file_path, u.lineno, u.symbol) for u in self.consumers(sites, context).counted)))
    def group_of(self, site: RestatingSite, context: RelocationIndex) -> tuple[str, str, str]: return (site.file_path, site.symbol, site.group)
    def consumers(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> ReachingUses[BranchRead]:
        called = sites[0].detail[1] == 'method'
        return context.reaching((r for r in context.branch_reads.get(sites[0].group, ()) if r.called is called), sites)
    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool: return bool(self.consumers(sites, context).counted)
    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        return f"`{sites[0].symbol}` ({sites[0].detail[1]}) {sites[0].detail[2]}; {self.consumers(sites, context).text('branch test(s) select on it')}"
    def evidence(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> tuple[SourceLocation, ...]: return (*super().evidence(sites, context), *self.consumers(sites, context).locations())
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None = None) -> FindingRecipeEvaluation:
        if context is None or not isinstance((metrics := finding.metrics), OwnStateBranchAnswerMetrics):
            return self.rejected_evaluation('splitting an own-state branch answer needs source context and structured metrics', (NeededInput.PROOF,))
        if not metrics.consumer_locations: return self.rejected_evaluation('finding carries no branch-read consumers', (NeededInput.PROOF,))
        classes = (snapshot := context.execution_snapshot()).overlap_class_index.classes_by_symbol
        if (record_indexed := classes.get(metrics.record_symbol)) is None: return self.rejected_evaluation(f'record `{metrics.record_symbol}` left the source', (NeededInput.PROOF,))
        record_target, pick = (source_rewrite_target(record_indexed), metrics.picked_base)
        embedded_indices: list[int] = []
        consumer_entries: list[tuple[SourceRewriteTarget, int, str | None, str | None]] = []
        seen_spans: set[tuple[str, int, int]] = set()
        for consumer in metrics.consumer_locations:
            consumer_target = SourceRewriteTarget(file_path=consumer.file_path, qualname=consumer.symbol)
            try: _path, _enc, function = TypeTestDispatchProof.locate_function(snapshot, consumer_target, test_line=consumer.line)
            except ValueError as error: return self.stopped_evaluation(error)
            if (raw_site := find_answer_dispatch_site(function, consumer.line, metrics.member_name, InstanceDispatchKind())) is None:
                return self.stopped_evaluation(NeedsInput(f'branch on `{metrics.member_name}` at {consumer.file_path}:{consumer.line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE))
            rep_start, rep_end = raw_site.dispatch.replaced_offsets(SourceTextGeometry(snapshot.sources_by_file_path[consumer.file_path]))
            if (span_key := (consumer.file_path, rep_start, rep_end)) in seen_spans: continue
            seen_spans.add(span_key)
            if raw_site.dispatch.is_whole_function and not (function.name.startswith('__') and function.name.endswith('__')):
                consumer_entries.append((consumer_target, consumer.line, function.name, ast.get_docstring(function)))
            else:
                embedded_indices.append(len(consumer_entries))
                consumer_entries.append((consumer_target, consumer.line, None, None))
        needs_method_name = bool(embedded_indices)
        if pick is None or (needs_method_name and not pick.hoisted_name):
            probe_consumers = tuple((PushForeignAbsenceBranchOperation(target=ct, test_line=cl, method_name=cn or f'__nra_own_state_method_{idx}', docstring=cd) for idx, (ct, cl, cn, cd) in enumerate(consumer_entries)))
            try: OwnStateBranchAnswerProof.proved(snapshot, record_target, metrics.member_name, '__NraOwnStateSubtype', 'Nominal state subtype.', probe_consumers)
            except ValueError as error: return self.stopped_evaluation(error)
            return self.stopped_evaluation(NeedsInput(f'`{metrics.record_qualname}.{metrics.member_name}` has {len(embedded_indices)} embedded branch consumers; supply per-consumer method names via JSON replay', NeededInput.OWNER_PICK)) if len(embedded_indices) > 1 else self.stopped_evaluation(NeedsInput(f"own-state predicate `{metrics.record_qualname}.{metrics.member_name}` can split into a subtype; supply `owner` `{metrics.record_qualname}.{metrics.member_name}` with `name` (True-state subtype class), `judgement` (one-line docstring){(' and `hoisted_name` (pushed method name)' if needs_method_name else '')} in `--codemod-owner-picks`", NeededInput.OWNER_PICK))
        used_names = set(record_indexed.member_binding_names) | {n for d in snapshot.overlap_class_index.descendant_symbols(metrics.record_symbol) if d in classes for n in classes[d].member_binding_names} | {cn for _, _, cn, _ in consumer_entries if cn is not None}
        def _alloc(base_name: str) -> str:
            cand = require_fresh_declaration_name(base_name, used_names, kind='method')
            used_names.add(cand)
            return cand
        try:
            resolved_consumers = tuple((PushForeignAbsenceBranchOperation(target=ct, test_line=cl, method_name=cn if cn is not None else _alloc(pick.hoisted_name or ''), docstring=cd if cn is not None else pick.hoisted_judgement) for ct, cl, cn, cd in consumer_entries))
            op = OwnStateBranchAnswerOperation(target=record_target, member_name=metrics.member_name, subtype_name=pick.name, subtype_docstring=pick.judgement, consumers=resolved_consumers)
            return self.prove_operation_for_finding(finding, snapshot, op, OwnStateBranchAnswerProof.proved(snapshot, record_target, metrics.member_name, pick.name, pick.judgement, resolved_consumers).rationale())
        except ValueError as error: return self.stopped_evaluation(error)

class LambdaFoldDetector(RelocationDetector):
    module_projection_families = (LambdaFoldSiteFamily, CompactModuleClassProjectionFamily, ClassShapeFamily, ConsumerShapeFamily)
    supports_focused_report_scope = True
    focused_site_family = LambdaFoldSiteFamily
    focused_min_sites_per_member = 2
    @classmethod
    def _focused_consumer_members(cls, item: ConsumerShapesModule) -> Iterable[str]: return (c.member for c in item.lambda_calls)
    @classmethod
    def _focused_consumer_source_matches(cls, source: str, pattern: re.Pattern[str]) -> bool: return 'lambda' in source and pattern.search(source) is not None
    restated = RestatedFact(fact="The method is an optional encoded as a fold: each member calls exactly one of the callables it is given, so every caller restates the family's members as lambdas at its call site.", owner="The owner is the family: one named method per caller's question, overridden on each member with that member's lambda body.", factoring="Replace each `fold(lambda ..., lambda ...)` call with a method named for the caller's question whose overrides hold the corresponding lambda bodies; delete the fold.")
    finding_spec = restated.spec(PatternId.LAMBDA_FOLD, 'A fold over call-site lambdas selects a family member', "a named method per caller's question, overridden on each member", 'a method declared by two or more members of one family whose overrides each return a call of a different one of its parameters, called with two or more lambdas', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    def calls(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> ReachingUses[LambdaCall]: return context.reaching(context.lambda_calls.get(sites[0].group, ()), sites)
    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool: return len({s.detail[1] for s in sites}) >= 2 and not context.all_church_in_family(sites) and bool(self.calls(sites, context).counted)
    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str: return f"""`{sites[0].group}` folds over its callables ({_listed((f"{s.detail[0].rsplit('.', 1)[-1]} calls `{s.detail[1]}`" for s in sites))}); {self.calls(sites, context).text('call(s) pass lambdas')}"""
    def evidence(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> tuple[SourceLocation, ...]: return (*super().evidence(sites, context), *self.calls(sites, context).locations())

    def group_of(self, site, context): return (context.family(site.detail[0], site.group), site.group, '')

    def owner(self, sites, context): return f'{self.restated.owner} Declared first by: {context.family(sites[0].detail[0], sites[0].group)}.'

@dataclass(frozen=True)
class _ZeroOneOverrideContext:
    index: CompactClassFamilyIndex
    shapes_by_symbol: dict[str, ClassShape]
    module_name_by_file_path: dict[str, str]
    siblings_by_external_base: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    unscanned: CompactRepositoryPublicExposureIndex = field(default_factory=lambda: CompactRepositoryPublicExposureIndex(()))
    @cached_property
    def _ext_ancestry_cache(self) -> dict[str, InstalledAncestry | None]: return {}
    @classmethod
    def from_projection_groups(cls, projections_by_family: CompactProjectionGroups) -> _ZeroOneOverrideContext:
        projections = CompactModuleClassProjectionFamily.modules_in(projections_by_family)
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        by_ext: dict[str, list[str]] = defaultdict(list)
        for sym, decl in index.classes_by_symbol.items():
            for ext_base in external_base_qualified_names(decl, index): by_ext[ext_base].append(sym)
        return cls(index, {s.symbol: s for m in ClassShapeFamily.modules_in(projections_by_family) for s in m.classes}, {p.file_path: p.module_name for p in projections}, {k: tuple(v) for k, v in by_ext.items()}, CompactRepositoryPublicExposureIndex(tuple(projections)))
    def overrides_plural_contract(self, site: RestatingSite) -> bool:
        if '.' not in site.symbol or (mod_name := self.module_name_by_file_path.get(site.file_path)) is None: return False
        cls_qual, method_name = site.symbol.rsplit('.', 1)
        cls_sym = f'{mod_name}.{cls_qual}'
        if (declaring := tuple((anc for anc in self.index.ancestor_symbols(cls_sym) if (sh := self.shapes_by_symbol.get(anc)) is not None and method_name in sh.declared))):
            fam_syms = set(declaring) | {d for anc in declaring for d in self.index.descendant_symbols(anc)}
            if any(((sh := self.shapes_by_symbol.get(m)) is not None and method_name in sh.computed and method_name not in sh.zero_one_methods for m in fam_syms)): return True
        if (cls_decl := self.index.classes_by_symbol.get(cls_sym)) is None: return False
        for ext_base in external_base_qualified_names(cls_decl, self.index):
            if (anc := installed_external_ancestry(ext_base, self.unscanned, self._ext_ancestry_cache)) is not None and (anc.may_declare(method_name) or anc.dispatches(method_name)) and external_method_declares_plural_return(ext_base, method_name, self.unscanned): return True
            if any((sib != cls_sym and (sh := self.shapes_by_symbol.get(sib)) is not None and method_name in sh.computed and method_name not in sh.zero_one_methods for sib in self.siblings_by_external_base.get(ext_base, ()))) : return True
        return False

class ZeroOneTupleDetector(JoinedRestatedFactDetector[_ZeroOneOverrideContext, RestatingSite], FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    module_projection_families = (ZeroOneTupleSiteFamily, ClassShapeFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(_ZeroOneOverrideContext.from_projection_groups)
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (local_sites := tuple((s for item in scope_context.target_items_by_family.get(ZeroOneTupleSiteFamily, ()) if isinstance(item, RestatingSiteModule) for s in item.sites))): return {}
        class_index, classes, mod_by_path = (scope_context.class_index, scope_context.class_index.classes_by_symbol, scope_context.mod_name_by_file_path)
        needed_mods, needed_ext = (set(scope_context.target_module_names), set())
        for site in local_sites:
            if '.' not in site.symbol or (mod_name := mod_by_path.get(site.file_path)) is None: continue
            cls_sym = f"{mod_name}.{site.symbol.rsplit('.', 1)[0]}"
            for anc in class_index.ancestor_symbols(cls_sym):
                if anc in classes: needed_mods.add(classes[anc].module_name)
                needed_mods.update((classes[d].module_name for d in class_index.descendant_symbols(anc) if d in classes))
            if cls_sym in classes: needed_ext.update(external_base_qualified_names(classes[cls_sym], class_index))
        if needed_ext: needed_mods.update((decl.module_name for decl in classes.values() if external_base_qualified_names(decl, class_index) & needed_ext))
        return {ZeroOneTupleSiteFamily: scope_context.target_module_names, ClassShapeFamily: frozenset(needed_mods)}
    restated = RestatedFact(fact='Returning `()` or a one-element tuple spells present and absent as a collection, so each caller that iterates it branches on absence without naming it.', owner='The owner is a family with a present member and an absent member (or a null member) that the function returns instead.', factoring='Return a member of a present/absent family instead of the tuple, and move each `for x in ...:` consumer body onto the present member as a method the absent member answers with nothing.', operations=(ZeroOneTupleToFamilyOperation,))
    finding_spec = restated.spec(PatternId.ZERO_ONE_TUPLE, 'A 0/1 tuple stands for presence and absence', 'a present/absent family returned instead of the tuple', 'a function whose every return is `()` or a one-element tuple, with both', (), (ObservationTag.BRANCH_DISPATCH,))
    def restates(self, site: RestatingSite, context: _ZeroOneOverrideContext) -> bool: return not context.overrides_plural_contract(site)
    def finding_context(self, sites: Sequence[RestatingSite], context: _ZeroOneOverrideContext) -> dict[str, object]: return {'metrics': ZeroOneTupleMetrics(function_symbol=sites[0].symbol)}
    def describe(self, sites: Sequence[RestatingSite], context: _ZeroOneOverrideContext) -> str: return f'`{sites[0].symbol}` encodes absence as a 0/1 tuple: it returns `()` on one path and `(x,)` on another.'
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None = None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence or not isinstance((metrics := finding.metrics), ZeroOneTupleMetrics):
            return self.rejected_evaluation('0/1 tuple refactoring requires source context, evidence, and structured metrics', (NeededInput.PROOF,))
        snapshot, target = (context.execution_snapshot(), self.primary_evidence_target(finding))
        if (pick := metrics.picked_base) is None:
            try: probe_proof = ZeroOneTupleProof.proved(snapshot, target, '_NraZeroOneTupleFamily', 'Nominal held/absent family.', 'apply')
            except ValueError as error: return self.stopped_evaluation(error)
            return self.stopped_evaluation(NeedsInput(f'0/1 tuple return in `{metrics.function_symbol}` can become a held/absent family; supply `owner` `{metrics.function_symbol}` with `name` (family base class) and `judgement` (one-line docstring){probe_proof.pushed_loop_plan.owner_pick_hint()} in `--codemod-owner-picks`', NeededInput.OWNER_PICK))
        try:
            method_name = pick.hoisted_name or 'apply'
            proof = ZeroOneTupleProof.proved(snapshot, target, pick.name, pick.judgement, method_name, pick.hoisted_judgement)
            op = ZeroOneTupleToFamilyOperation(target=target, family_name=pick.name, family_docstring=pick.judgement, method_name=method_name, method_docstring=pick.hoisted_judgement)
            return self.prove_operation_for_finding(finding, snapshot, op, proof.rationale())
        except ValueError as error: return self.stopped_evaluation(error)

class ThreadedAbsenceDetector(JoinedRestatedFactDetector[frozenset[str], RestatingSite], FindingEvidenceActionKeysMixin, PrewarmTypeCheckerMixin, FindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    module_projection_families = (ThreadedAbsenceSiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(family_class_symbols)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        local_sites = [site for m in modules if includes_path(m.path) for item in collect_family_items(m, ThreadedAbsenceSiteFamily) for site in item.sites]
        return [] if not local_sites else self.findings_from_sites(local_sites, _family_class_symbols_from_index(CompactClassFamilyIndex.from_modules(tuple(modules))) if any((s.detail[1] for s in local_sites)) else frozenset())
    restated = RestatedFact(fact='The caller already knows whether the value is there, yet passes it as `X | None` and the callee asks again, so absence is restated at every function the value is threaded through.', owner="The owner is the caller's contract or the value's type: narrow `X | None` to `X` if all callers pass non-optional values, split literal-`None` callers into two non-optional methods, or use a holding family when genuine runtime optionality must cross boundaries.", factoring='First check whether all callers live in an upper-layer package (relocate the optional parameter/field to that consumer layer), or whether callers already pass non-optional `X` (narrow the parameter to `X`) or pass literal `None` (split into two non-optional methods, or read the default from its owner). Only when genuine runtime absence crosses boundaries, pass a member of a held/absent family instead of `X | None` so the callee calls one method on it and deletes the `is None` probes.', operations=(ThreadedAbsenceToFamilyOperation,))
    finding_spec = restated.spec(PatternId.THREADED_ABSENCE, 'Absence is threaded through a parameter and asked again', "check if callers already pass non-optional `X` or literal `None` -> narrow the parameter or split methods first; otherwise pass a held/absent family instead of `X | None` with the callee's branches as its methods", "a parameter annotated `X | None` or `Optional[X]` without a default, compared with None in the function's own body other than to choose between itself and a replacement", (), (ObservationTag.ATTRIBUTE_PROBE,))
    def restates(self, site: RestatingSite, context: frozenset[str]) -> bool: return site.detail[1] not in context
    def finding_context(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> dict[str, object]:
        return {'metrics': ThreadedAbsenceMetrics(function_symbol=sites[0].symbol, parameter_name=sites[0].group, probe_lines=tuple(sorted({s.lineno for s in sites})))}
    def describe(self, sites: Sequence[RestatingSite], context: frozenset[str]) -> str: return f"{sites[0].symbol} takes `{sites[0].group}` as `X | None` and probes it {len(sites)} time(s): {_listed((f'line {s.lineno} `{s.group} {s.detail[0]}`' for s in sites))}."
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None = None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence or not isinstance((metrics := finding.metrics), ThreadedAbsenceMetrics):
            return self.rejected_evaluation('threaded-absence refactoring requires source context, evidence, and structured metrics', (NeededInput.PROOF,))
        snapshot, primary = (context.execution_snapshot(), finding.evidence[0])
        target, probe_line = (SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol), metrics.probe_lines[0] if metrics.probe_lines else primary.line)
        if (pick := metrics.picked_base) is None:
            try: probe_proof = ThreadedAbsenceProof.proved(snapshot, target, metrics.parameter_name, probe_line, '__NraThreadedAbsenceFamily', 'Nominal held/absent family.', '__nra_threaded_absence_method')
            except ValueError as error: return self.stopped_evaluation(error)
            return self.stopped_evaluation(NeedsInput(f"threaded absence on `{metrics.parameter_name}` in `{metrics.function_symbol}` can become a held/absent family; supply `owner` `{metrics.function_symbol}` with `name` (family base class) and `judgement` (one-line docstring){(f' (defaults to `{probe_proof.function.name}` if `hoisted_name` is omitted)' if probe_proof.site.is_whole_function else '; also supply `hoisted_name` for the method name')} in `--codemod-owner-picks`", NeededInput.OWNER_PICK))
        try:
            method_name = pick.hoisted_name or primary.symbol.rsplit('.', 1)[-1]
            proof = ThreadedAbsenceProof.proved(snapshot, target, metrics.parameter_name, probe_line, pick.name, pick.judgement, method_name, pick.hoisted_judgement)
            op = ThreadedAbsenceToFamilyOperation(target=target, parameter_name=metrics.parameter_name, probe_line=probe_line, family_name=pick.name, family_docstring=pick.judgement, method_name=method_name, method_docstring=pick.hoisted_judgement)
            return self.prove_operation_for_finding(finding, snapshot, op, proof.rationale())
        except ValueError as error: return self.stopped_evaluation(error)

class ChurchEncodedDispatchDetector(RelocationDetector):
    module_projection_families = (ChurchDispatchSiteFamily, CompactModuleClassProjectionFamily, ClassShapeFamily, ConsumerShapeFamily)
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> Mapping[type[CollectedFamily], frozenset[str] | None] | None:
        if not (target_sites := tuple((s for item in scope_context.target_items_by_family.get(ChurchDispatchSiteFamily, ()) if isinstance(item, RestatingSiteModule) for s in item.sites))): return {}
        class_index, classes = (scope_context.class_index, scope_context.class_index.classes_by_symbol)
        needed_mods, seen_pairs = (set(scope_context.target_module_names), set())
        for site in target_sites:
            if (pair := (site.detail[0], site.group)) in seen_pairs: continue
            seen_pairs.add(pair)
            cls_sym, member = pair
            for anc in (a for a in (cls_sym, *class_index.ancestor_symbols(cls_sym)) if a in classes and member in classes[a].member_binding_names):
                needed_mods.add(classes[anc].module_name)
                for d in class_index.descendant_symbols(anc):
                    if (dcls := classes.get(d)) is not None and member in dcls.member_binding_names:
                        needed_mods.add(dcls.module_name)
                        needed_mods.update((classes[da].module_name for da in class_index.ancestor_symbols(d) if da in classes and member in classes[da].member_binding_names))
        needed_frozen = frozenset(needed_mods)
        return {ChurchDispatchSiteFamily: needed_frozen, ClassShapeFamily: needed_frozen, ConsumerShapeFamily: frozenset()}
    restated = RestatedFact(fact='The method Church-encodes an `isinstance` branch across the family (`select_*(a, b)` or `when_<Subclass>(action)`): overrides never read receiver state and only pick or invoke caller-supplied branch arguments, so every caller still owns both branches outside the lattice.', owner='The owner is the class family: one domain method per consumer operation, with each subclass owning its actual work instead of selecting caller arguments.', factoring="Delete the branch-selector or `when_<Subclass>` hook and move the caller's domain operation onto the family base and overriding subclasses directly.")
    finding_spec = restated.spec(PatternId.CHURCH_ENCODED_DISPATCH, 'A class family Church-encodes branch selection via caller parameters or no-op hooks', 'domain methods owned by the family subclasses instead of parameter selectors or `when_<Subclass>` callback hooks', 'two or more concrete overrides in one class family with no non-Church computation in the family, where overrides either invoke a caller callback vs no-op/return a parameter, or return distinct parametric (`Any`/unannotated/`TypeVar`/`Callable`) parameters', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    def admits(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> bool:
        if len(sites) < 2 or context.non_church_computed_in_family(context.family(sites[0].detail[0], sites[0].group), sites[0].group): return False
        summary = ChurchFamilySummary()
        for site in sites: ChurchDispatchRole.__registry__[site.detail[1]].record_in(summary, site.detail[2])
        return summary.is_church_encoded()
    def describe(self, sites: Sequence[RestatingSite], context: RelocationIndex) -> str:
        return f"`{sites[0].group}` Church-encodes dispatch across {len(sites)} members of one family ({_listed((ChurchDispatchRole.__registry__[s.detail[1]].describe(s.detail[0].rsplit('.', 1)[-1], s.detail[2]) for s in sites))})."

    def group_of(self, site, context): return (context.family(site.detail[0], site.group), site.group, '')

    def owner(self, sites, context): return f'{self.restated.owner} Declared first by: {context.family(sites[0].detail[0], sites[0].group)}.'

class OptionalFieldTrampolineDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = OptionalFieldTrampolineSiteFamily
    restated = RestatedFact(fact='The class still stores a flat `T | None` attribute and hides the absence check behind a caller-supplied callback parameter (`resolve_*(cb)` / `with_*(fn)` / `render_content(on_a=..., on_b=...)`), relocating the `None` probe without splitting the state.', owner="The owner is either the upper-layer package that exclusively consumes the optional attribute (relocate the field there) or the class's nominal state family (separate present and absent subclasses decided once at construction).", factoring="First check who reads the optional attribute(s): if all external callers live in upper-layer package(s), relocate the field and method there instead of dressing up the lower-layer record. Otherwise split the flat `T | None` class into explicit nominal state subclasses, move the caller's domain operation onto those subclasses as a polymorphic method, and delete the callback trampoline.")
    finding_spec = restated.spec(PatternId.OPTIONAL_FIELD_TRAMPOLINE, 'A flat `T | None` class hides an absence check behind a callback trampoline', 'relocate upper-layer-only fields to their consumer package, or split into explicit present/absent state subclasses owning the domain operation directly', 'an instance method that tests `self.<attr> is [not] None` solely to invoke caller-supplied callback parameters or forward `self.<attr>` to a callback parameter', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.ATTRIBUTE_PROBE, ObservationTag.BRANCH_DISPATCH))
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (local_sites := [s for m in modules if includes_path(m.path) for item in collect_family_items(m, type(self).module_projection_family) for s in item.sites]): return []
        if not (findings := self.findings_from_sites(local_sites, None)): return findings
        reader_index = member_reader_index_from_modules(modules)
        mod_by_path = {str(m.path): m.module_name for m in modules}
        sites_by_key = {(s.file_path, s.lineno, s.symbol): s for s in local_sites}
        enriched: list[RefactorFinding] = []
        for f in findings:
            loc = f.evidence[0] if f.evidence else None
            site = sites_by_key.get((loc.file_path, loc.line, loc.symbol)) if loc is not None else None
            owner_mod = mod_by_path.get(loc.file_path, '') if loc is not None else ''
            if site is not None and owner_mod and (hint := member_reader_index_relocation_hint_for_members(reader_index, (*tuple((p.strip() for p in site.detail[1].split(',') if p.strip())), site.symbol.rpartition('.')[2]), owner_mod, local_fix_label='splitting `T | None` in place or adding a callback trampoline')):
                enriched.append(replace(f, summary=f'{f.summary} {hint}'))
            else: enriched.append(f)
        return enriched
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        return f'`{sites[0].symbol}` probes flat optional attribute(s) `{sites[0].detail[1]}` for `None` to dispatch callback parameter(s) `{sites[0].detail[2]}`.'

@dataclass(frozen=True)
class _IteratedAbsenceContext:
    wrapper_classes: frozenset[str]
    wrapper_factories: frozenset[tuple[str, str]]
    wrapper_producers: dict[str, str]
    @classmethod
    def from_projection_groups(cls, projections_by_family: CompactProjectionGroups) -> _IteratedAbsenceContext:
        index = CompactClassFamilyIndex.from_projection_groups(projections_by_family)
        info_by_sym: dict[str, ZeroOneIterableClassInfo] = {}
        return_types: dict[str, str] = {}
        for mod in ZeroOneIterableClassFamily.modules_in(projections_by_family):
            for info in mod.classes: info_by_sym[info.symbol] = info
            for fn_sym, target_sym in mod.return_types: return_types[fn_sym] = target_sym
        wrapper_classes: set[str] = set()
        wrapper_factories: set[tuple[str, str]] = set()
        seen_roots: set[str] = set()
        for sym in sorted(info_by_sym):
            for root in tuple((anc for anc in index.ancestor_symbols(sym) if anc in info_by_sym)) or (sym,):
                if root in seen_roots: continue
                seen_roots.add(root)
                members = {root} | set(index.descendant_symbols(root))
                infos = [info_by_sym[m] for m in members if m in info_by_sym]
                if {a for info in infos for a in info.iter_arities} != {0, 1}: continue
                if not any((info.has_domain_methods for info in infos)): wrapper_classes.update(members)
                wrapper_factories.update(((info.symbol, fn) for info in infos for fn in info.none_factories))
        return cls(frozenset(wrapper_classes), frozenset(wrapper_factories), {fn_sym: t for fn_sym, t in return_types.items() if t in wrapper_classes})
    def matches(self, site: RestatingSite) -> bool:
        callee_sym, method_name, iter_kind, _disp, _lk = site.detail
        return (callee_sym, method_name) in self.wrapper_factories or callee_sym in self.wrapper_classes if iter_kind == 'factory' else callee_sym in self.wrapper_classes or callee_sym in self.wrapper_producers

class IteratedAbsenceWrapperDetector(JoinedRestatedFactDetector[_IteratedAbsenceContext, RestatingSite]):
    module_projection_families = (IteratedAbsenceSiteFamily, ZeroOneIterableClassFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    compact_shared_group_context_builder = staticmethod(_IteratedAbsenceContext.from_projection_groups)
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        if not (local_sites := [s for item in scope_context.target_items_by_family.get(IteratedAbsenceSiteFamily, ()) for s in item.sites]): return {}  # type: ignore[attr-defined]
        if not (iter_mods := {mn for mn, src in scope_context.sources_by_mod.items() if 'def __iter__' in src}): return {}
        class_index, classes = (scope_context.class_index, scope_context.class_index.classes_by_symbol)
        needed_mods = set(iter_mods) | set(scope_context.target_module_names)
        for sym, idx in classes.items():
            if idx.module_name not in iter_mods: continue
            for anc in class_index.ancestor_symbols(sym):
                if anc in classes: needed_mods.add(classes[anc].module_name)
                needed_mods.update((classes[d].module_name for d in class_index.descendant_symbols(anc) if d in classes))
            needed_mods.update((classes[d].module_name for d in class_index.descendant_symbols(sym) if d in classes))
        for site in local_sites:
            if (callee := site.detail[0] if site.detail else ''):
                parts = callee.split('.')
                needed_mods.update((p for i in range(1, len(parts)) if (p := '.'.join(parts[:i])) in scope_context.sources_by_mod))
        return {IteratedAbsenceSiteFamily: scope_context.target_module_names, ZeroOneIterableClassFamily: frozenset(needed_mods)}
    restated = RestatedFact(fact='Iterating a zero-or-one presence wrapper (`for x in Wrapper.from_optional(v):`) restates `if v is not None:` as a loop while keeping the branch body at every consumer instead of on a domain owner.', owner="The owner is a domain family with present and absent members that own the consumer's operation as polymorphic methods, rather than a generic 0/1 iterable box.", factoring="Delete the zero-or-one presence loop and move the branch body onto a real domain family's present and absent subclasses (or decide absence once at the boundary without wrapping it in a 0/1 iterator).")
    finding_spec = restated.spec(PatternId.ITERATED_ABSENCE_WRAPPER, 'Absence probe disguised as zero-or-one iteration', 'domain methods owned by present/absent subclasses instead of a 0/1-yielding iterable wrapper', 'a `for` loop or comprehension iterating over a zero-or-one iterable wrapper class, an `is None` factory returning zero-or-one iterable members, or a callable annotated to return one', (CapabilityTag.CLOSED_FAMILY_DISPATCH,), (ObservationTag.CLASS_FAMILY, ObservationTag.BRANCH_DISPATCH))
    def restates(self, site: RestatingSite, context: _IteratedAbsenceContext) -> bool: return context.matches(site)
    def describe(self, sites: Sequence[RestatingSite], context: _IteratedAbsenceContext) -> str:
        return f"`{sites[0].symbol}` probes absence by iterating `{sites[0].detail[3]}` at {_listed((f'line {s.lineno} ({s.detail[4]})' for s in sites))}."

__all__ = ('ChurchEncodedDispatchDetector', 'ConstantSubtypeAnswerDetector', 'IteratedAbsenceWrapperDetector', 'LambdaFoldDetector', 'OptionalFieldTrampolineDetector', 'OwnStateBranchAnswerDetector', 'ThreadedAbsenceDetector', 'ZeroOneTupleDetector')
