from __future__ import annotations
from collections.abc import Callable, Hashable, Iterator, Mapping, MutableMapping, Sequence
from dataclasses import fields as dataclass_fields
from pathlib import Path
import re
from typing import ClassVar, TypeVar, cast
from nominal_refactor_advisor.ast_tools import CollectedFamily, CollectedFamilyCacheContext, ParsedModule, ParsedModuleSet, ScanCache, suspend_cyclic_gc
from nominal_refactor_advisor.audit.family import snake_case
from nominal_refactor_advisor.class_body import ClassBodyIndex, ClassBodyOverlap
from nominal_refactor_advisor.class_families.declarative import declare_member
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassHeader, CompactModuleClassProjection, CompactModuleClassProjectionFamily, ModuleClassOverlapProjection, build_compact_class_family_index
from nominal_refactor_advisor.class_overlap import PART_DECLARATIONS, REPORTED, ClassOverlapCandidate, ClassOverlapMetrics, ClassOverlapShape, ClassOverlapVerdicts, ComposeExisting, ExtractMixin, PromoteToSharedBase
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.detectors._base import CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactProjectionContextCacheKey, DetectorConfig, finding_spec_template
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey, ReadOnlyFindingRecipeActionKey
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.owner_candidates import ComposeExistingOwner, ExistingClassOwner, HoistingMixinOwner, HoldSourceOwner, ModuleImportGraph, NewMixinOwner, NewModuleMixinOwner, PickedOwner, SharedBaseOwner, common_package
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassBodyCompositionConcept
from nominal_refactor_advisor.refactors.carrier_fields import CarrierFieldProjection, ReplaceFieldsWithCarrierOperation
from nominal_refactor_advisor.refactors.class_overlap import ComposeExistingClassOperation, ComposeExistingClassesOperation, ComposeMovedOwnerOperation, CreateMixinOperation, CreateMixinsInOrderOperation, ExtendOwnerOperation, FoldSharedDeclarationsIntoBaseOperation, KeywordizeConstructionOperation, MovedClosure, PrewarmSynthesizerMixin, _auto_pick_existing_owner, annotation_modes, source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.twin_classes import MergeTwinClassesOperation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_HEADER_FIELD_NAMES = tuple((d.name for d in dataclass_fields(CompactModuleClassHeader)))
_FIELD_ORDER_TOKENS = ('fields(', 'astuple', 'asdict', '__dataclass_fields__')
_IDENT_RE = re.compile('\\b[A-Za-z_]\\w*\\b')
ModuleClassOverlapProjectionFamily = declare_member('ModuleClassOverlapProjectionFamily', (CollectedFamily[CompactModuleClassProjection],), item_type=CompactModuleClassProjection, cache_payload_max_bytes=CompactModuleClassProjectionFamily.cache_payload_max_bytes, collect=classmethod(lambda cls, parsed_module: [parsed_module.fact(ModuleClassOverlapProjection).projection]))

@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _focused_header_overlap_state(modules: ParsedModuleSet) -> tuple[tuple[CompactModuleClassProjection, ...], CompactClassFamilyIndex, ClassBodyIndex, dict[str, tuple[str, ...]]]:
    with suspend_cyclic_gc():
        mod_tuple = modules.modules
        if all((m.has_family_batch(CompactModuleClassProjectionFamily) for m in mod_tuple)):
            light_projs = CompactModuleClassProjectionFamily.collect_modules(modules)
            class_index = build_compact_class_family_index(light_projs)
            alias_sources: Sequence[CompactModuleClassProjection | CompactModuleClassHeader] = light_projs
        else:
            headers = CompactModuleClassHeader.from_modules(mod_tuple)
            light_projs = tuple((CompactModuleClassProjectionFamily._required_module_projection(m) if m.has_family_batch(CompactModuleClassProjectionFamily) else CompactModuleClassProjection(**{n: getattr(h, n) for n in _HEADER_FIELD_NAMES}) for m, h in zip(mod_tuple, headers)))
            class_index = CompactClassFamilyIndex.from_modules(mod_tuple)
            alias_sources = headers
        bodies = ClassBodyIndex.from_projections(light_projs)
        aliases: dict[str, set[str]] = {}
        for src in alias_sources:
            for local, target in (*src.import_aliases, *src.type_checking_import_aliases):
                if local != (orig := target.rsplit('.', 1)[-1]):
                    aliases.setdefault(target, set()).add(local)
                    aliases.setdefault(orig, set()).add(local)
        return (light_projs, class_index, bodies, {k: tuple(sorted(v)) for k, v in aliases.items()})

@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _warm_full_overlap_verdicts(modules: ParsedModuleSet) -> ClassOverlapVerdicts:
    light_projs, class_index, bodies, _ = _focused_header_overlap_state(modules)
    verdicts = ClassOverlapVerdicts(light_projs, class_index)
    verdicts.__dict__['bodies'] = bodies
    return verdicts

def _hydrate_overlap_verdicts(modules: ParsedModuleSet, seed_symbols: frozenset[str]) -> ClassOverlapVerdicts:
    if all((m.has_family_batch(CompactModuleClassProjectionFamily) for m in modules)): return _warm_full_overlap_verdicts(modules)
    light_projs, class_index, bodies, aliases = _focused_header_overlap_state(modules)
    relevant = set(seed_symbols)
    for sym in seed_symbols: relevant.update(class_index.ancestor_symbols(sym), class_index.descendant_symbols(sym))
    decl_mods, needed_names, has_dc = (set(), set(), False)
    for sym in relevant:
        if (info := class_index.class_for(sym)) is None: continue
        decl_mods.add(info.module_name)
        needed_names.add(info.simple_name)
        if '.' in info.qualname: needed_names.add(info.qualname.split('.', 1)[0])
        if info.dataclass_declaration.declared_by is not None: has_dc = True
        needed_names.update(aliases.get(sym, ()), aliases.get(info.simple_name, ()))
    for name in tuple(needed_names): needed_names.update(aliases.get(name, ()))
    flags = [False if m.has_family_batch(CompactModuleClassProjectionFamily) else (m.module_name in decl_mods or (bool(needed_names) and not needed_names.isdisjoint(_IDENT_RE.findall(m.source))) or (has_dc and any((t in m.source for t in _FIELD_ORDER_TOKENS)))) for m in modules]
    needing = [m for m, flag in zip(modules, flags) if flag]
    with suspend_cyclic_gc():
        if needing: CollectedFamilyCacheContext.preload_family_batches(needing, ModuleClassOverlapProjectionFamily)
        verdicts = ClassOverlapVerdicts(tuple((m.family_batch(ModuleClassOverlapProjectionFamily).items[0] if flag else lp for m, lp, flag in zip(modules, light_projs, flags))), class_index)
        verdicts.__dict__['bodies'] = bodies
        return verdicts

@ScanCache.cached_for_families(ModuleClassOverlapProjectionFamily)
def _focused_reportable_candidates(modules: ParsedModuleSet, target_symbols: frozenset[str]) -> tuple[ClassOverlapCandidate, ...]:
    light_projs, class_index, bodies, _ = _focused_header_overlap_state(modules)
    overlaps = bodies.overlaps_sharing_with(target_symbols)
    lv = ClassOverlapVerdicts(light_projs, class_index)
    lv.__dict__['bodies'] = bodies
    inheritors = lv._inheritors_pairing_with(target_symbols)
    if not overlaps and not inheritors: return ()
    floor_decl, floor_wt = (REPORTED.declarations, REPORTED.weight)
    part_floor = min(floor_decl, PART_DECLARATIONS)
    def _extractable(ov: ClassBodyOverlap) -> tuple[CompactIndexedClass, CompactIndexedClass, frozenset[str], tuple]:
        c1, c2 = (lv.resolved(ov.first), lv.resolved(ov.second))
        members = frozenset((*c1.direct_enum_member_names, *c2.direct_enum_member_names))
        axis = lv.family_axis_names(c1, c2, ov)
        return (c1, c2, members, tuple((s for s in ov.shared if s.name not in members and s.name not in axis)))
    def _passes_floor(ov: ClassBodyOverlap) -> bool:
        _, _, members, ext = _extractable(ov)
        return sum((s.kind.shared_receipt.weight for s in ext)) >= floor_wt and ((not members and (ov.first_is_contained or ov.second_is_contained)) or len(ext) >= floor_decl)
    def _possible_symbols(ov: ClassBodyOverlap) -> set[str]:
        syms = {ov.first.symbol, ov.second.symbol, *(s.first_owner.symbol for s in ov.shared), *(s.second_owner.symbol for s in ov.shared)}
        def _record_existing(sub_ov: ClassBodyOverlap, min_decl: int) -> None:
            c1, c2, _, ext = _extractable(sub_ov)
            if c2.symbol not in class_index.ancestor_symbols(c1.symbol) and c1.symbol not in class_index.ancestor_symbols(c2.symbol) and len(ext) >= min_decl and (ex := lv.existing_owner(c1, c2, ext)) is not None: syms.add(ex.symbol)
        _record_existing(ov, floor_decl)
        agreeing = ov.agreeing_names
        tried: set[frozenset[str]] = {frozenset((s.name for s in ov.shared))}
        for part in (ov.matching_names, agreeing, frozenset((s.name for s in ov.shared if s.name in agreeing and not s.kind.is_field))):
            if not part or part in tried: continue
            tried.add(part)
            sub = lv.declaring(ov, part).restricted(part)
            syms.update((sub.first.symbol, sub.second.symbol))
            _record_existing(sub, part_floor)
        return syms
    surviving_overlaps: list[ClassBodyOverlap] = []
    seed_symbols: set[str] = set()
    for ov in overlaps:
        if (ov.first_is_contained or ov.second_is_contained or len(ov.shared) >= floor_decl) and ov.second.symbol not in class_index.ancestor_symbols(ov.first.symbol) and ov.first.symbol not in class_index.ancestor_symbols(ov.second.symbol) and _passes_floor(ov) and not target_symbols.isdisjoint((pos := _possible_symbols(ov))):
            surviving_overlaps.append(ov)
            seed_symbols.update(pos)
    surviving_pairs: list[tuple[str, str]] = []
    for first, second in sorted(lv._inheriting_pairs_of(inheritors)):
        fres, sres = (lv.resolved_declarations(first), lv.resolved_declarations(second))
        if not (shared := (fres.keys() & sres.keys())) or (len(shared) < floor_decl and not bodies.declarations_of(first).keys() <= shared and not bodies.declarations_of(second).keys() <= shared): continue
        fanc, sanc = (class_index.ancestor_symbols(first), class_index.ancestor_symbols(second))
        if second in fanc or first in sanc: continue
        if not any((fo != so and (fo == first) != (so == second) and fo not in sanc and so not in fanc for n in shared for fo, so in ((fres[n].owner.symbol, sres[n].owner.symbol),))): continue
        iov = bodies.overlap(first, second).with_inherited(fres, sres, first_ancestors=fanc, second_ancestors=sanc)
        if iov.inherited and (iov.first_is_contained or iov.second_is_contained or len(iov.shared) >= floor_decl) and not lv._restated_through_an_ancestor(iov) and _passes_floor(iov) and not target_symbols.isdisjoint((pos := _possible_symbols(iov))):
            surviving_pairs.append((first, second))
            seed_symbols.update(pos)
    if not surviving_overlaps and not surviving_pairs: return ()
    verdicts = _hydrate_overlap_verdicts(modules, frozenset(seed_symbols))
    if 'candidates' not in verdicts.__dict__ and target_symbols not in (touching := verdicts.__dict__.setdefault('_candidates_touching', {})):
        touching[target_symbols] = verdicts.judged(tuple(surviving_overlaps), frozenset(surviving_pairs))
    return verdicts.reportable_candidates_touching(target_symbols)

_OverlapCandidateT = TypeVar('_OverlapCandidateT')

class FocusedClassOverlapDetectorBase(CompactClassRepositoryCandidateDetector[_OverlapCandidateT]):
    compact_class_projection_fact = ModuleClassOverlapProjection
    supports_focused_report_scope = True
    @classmethod
    def prebuild_in_memory_shared_context(cls, projections_by_family: Mapping[type[CollectedFamily], Sequence[object]], shared_contexts: MutableMapping[Hashable, object], config: DetectorConfig) -> None:
        super().prebuild_in_memory_shared_context(projections_by_family, shared_contexts, config)
        builder, family = (cls.compact_shared_context_builder, cls.module_projection_family)
        if builder is not None and family in projections_by_family and (context := cast(CompactClassRepositoryContext, shared_contexts[CompactProjectionContextCacheKey(family, builder)])).focused_class_symbols is None:
            _ = cls._verdicts_for_compact_context(context).candidates
    @staticmethod
    def _verdicts_for_compact_context(context: CompactClassRepositoryContext) -> ClassOverlapVerdicts: return context.cached(ClassOverlapVerdicts, lambda: ClassOverlapVerdicts(tuple(context.projections), context.class_index))
    @staticmethod
    def _focused_target_symbols(modules: ParsedModuleSet, includes_path: Callable[[Path], bool]) -> frozenset[str]:
        return frozenset((c.symbol for m in modules if includes_path(m.path) for c in (CompactModuleClassProjectionFamily._required_module_projection(m) if m.has_family_batch(CompactModuleClassProjectionFamily) else CompactModuleClassHeader.from_module(m)).classes))

class ClassOverlapDetectorABC(FocusedClassOverlapDetectorBase[ClassOverlapCandidate], PrewarmSynthesizerMixin, FindingEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassBodyCompositionConcept):
    shape: ClassVar[ClassOverlapShape]
    missing_context_reason: ClassVar[str] = 'a class overlap needs its verdict and source'
    required_metrics_type = ClassOverlapMetrics
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return [] if not (ts := self._focused_target_symbols(modules, includes_path)) else [self._finding_for_candidate(c) for c in _focused_reportable_candidates(modules, ts) if c.shape is type(self).shape]
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ClassOverlapCandidate, ...]:
        verdicts = self._verdicts_for_compact_context(context)
        cands = verdicts.reportable_candidates_touching(context.focused_class_symbols) if context.focused_class_symbols is not None else verdicts.reportable_candidates
        return tuple((c for c in cands if c.shape is type(self).shape))
    def _finding_for_candidate(self, candidate: ClassOverlapCandidate) -> RefactorFinding:
        concept = '; '.join((f'{r.weight:+.1f} {r.detail}' for r in candidate.receipts if not r.kind.guards))
        refusals = '; '.join((r.detail for r in candidate.refusals))
        restating = ', '.join((f'`{c.qualname}`' for c in candidate.restating_classes))
        if (inherited := tuple((n for n in candidate.shared_names if n in candidate.inherited_names))):
            owned = candidate.owned_shared_names
            decls = f"{len(owned)} direct declaration(s) of `{candidate.owner.qualname}` ({', '.join(owned)}) plus {len(inherited)} inherited ({', '.join(inherited)})" if owned else f"{len(inherited)} inherited declaration(s) of `{candidate.owner.qualname}` ({', '.join(inherited)})"
        else: decls = f"{len(candidate.overlap.shared)} declaration(s) of `{candidate.owner.qualname}` ({', '.join(candidate.shared_names)})"
        owner_note = ' Owner to pick, confidence uncalibrated (see metrics.owner_candidates): ' + '; '.join((f'{o.confidence:.2f} {o.describe()}' + ('' if o.permitted else (' (codemod keyword-cure: ' if o.keyword_cure else ' (codemod-only block: ') + ', '.join(dict.fromkeys((r.kind.value for r in o.refusals))) + ')') for o in candidate.owner_candidates)) + '.' if candidate.owner_candidates else ''
        return self.build_finding(f"{restating} restate {decls}; concept score {candidate.confidence:.2f} (uncalibrated) from: {concept}. Move {candidate.move.value}: {(f'codemod-only block: {refusals} (not a design veto — trace callers; internal signatures can change or be removed).' if refusals else 'permitted.')}{owner_note}", candidate.evidence, metrics=ClassOverlapMetrics.of(candidate))
    @staticmethod
    def preferred_operations(metrics: ClassOverlapMetrics, context: CodemodSelectorContext) -> Iterator[RepositorySourceReprovedOperation]: yield from ()
    def action_keys_for_evaluation(self, finding: RefactorFinding, evaluation: FindingRecipeEvaluation) -> tuple[FindingRecipeActionKey, ...]:
        keys, metrics, recipe = (self.action_keys_for_finding(finding), finding.metrics, evaluation.recipe)
        if not isinstance(metrics, ClassOverlapMetrics) or metrics.move is not ComposeExisting or recipe is None or not recipe.operations or not all((isinstance(op, ComposeExistingClassOperation) for op in recipe.operations)): return keys
        owner_targets = {(op.owner.file_path, op.owner.qualname) for op in recipe.operations if isinstance(op, ComposeExistingClassOperation)}
        return tuple((ReadOnlyFindingRecipeActionKey(detector_id=k.detector_id, file_path=k.file_path, subject_name=k.subject_name) if any((k.file_path == fp and (k.subject_name == qn or k.subject_name.startswith(f'{qn}.')) for fp, qn in owner_targets)) else k for k in keys))
    @classmethod
    def parallel_synthesis_priority(cls, finding: RefactorFinding, snapshot: CodemodSourceSnapshot | None=None) -> int:
        if not isinstance((metrics := finding.metrics), ClassOverlapMetrics) or not metrics.permitted: return 0
        if metrics.move is not ComposeExisting: return 1
        if snapshot is not None and (owner := (ci := snapshot.class_overlap_verdicts.class_index).class_for(metrics.owner_symbol)) is not None:
            graph = snapshot.module_import_graph
            if any(((c := ci.class_for(s)) is not None and graph.import_would_create_cycle(importing_file_path=c.file_path, imported_file_path=owner.file_path) for s in metrics.restating_symbols)): return 3
        return 2
    @staticmethod
    def picked_operations(finding: RefactorFinding, metrics: ClassOverlapMetrics, snapshot: CodemodSourceSnapshot) -> tuple[RepositorySourceReprovedOperation, ...]:
        if (pick := metrics.owner_pick or _auto_pick_existing_owner(metrics.owner_candidates)) is None:
            if not any((o.permitted or o.keyword_cure for o in metrics.owner_candidates)):
                blocking = tuple((r for o in metrics.owner_candidates for r in o.refusals))
                raise NeedsInput('every owner candidate needs: ' + '; '.join(dict.fromkeys((r.detail for r in blocking))), *(tuple(dict.fromkeys((r.kind.needs for r in blocking if r.kind.needs is not NeededInput.OWNER_PICK))) or (NeededInput.PROOF,)))
            raise NeedsInput('an extract-mixin move needs an owner pick (--codemod-owner-picks)', NeededInput.OWNER_PICK)
        owner, verdicts = (pick.candidate, snapshot.class_overlap_verdicts)
        verdicts.field_order_reads.require_unread(owner.reordered)
        if owner.keyword_cure: return ClassOverlapDetectorABC.keywordings(owner.keyword_cure, verdicts)
        composers = tuple((c for s in owner.composers if (c := verdicts.class_index.class_for(s)) is not None))
        match owner:
            case HoistingMixinOwner():
                base, restater = (verdicts.class_index.class_for(owner.base), verdicts.class_index.class_for(owner.restater))
                NeedsInput.fail_if(base is None or restater is None, 'the hoisting base left the source', NeededInput.OWNER_PICK)
                NeedsInput.fail_if(pick.hoisted_name is None or pick.hoisted_judgement is None, "a hoist needs the pick's hoisted_name and hoisted_judgement", NeededInput.OWNER_PICK)
                hoist = CreateMixinOperation(target=source_rewrite_target(base), member_names=owner.hoisted, mixin_name=pick.hoisted_name, docstring=pick.hoisted_judgement[:1].upper() + pick.hoisted_judgement[1:].rstrip('.') + '.', composers=tuple((source_rewrite_target(c) for s in owner.hoist_composers if (c := verdicts.class_index.class_for(s)) is not None)), home_module=owner.hoist_module_name)
                return (CreateMixinsInOrderOperation(target=hoist.target, steps=(hoist, *ClassOverlapDetectorABC.new_mixin(owner, pick, composers, verdicts))),)
            case NewMixinOwner():
                creations = ClassOverlapDetectorABC.new_mixin(owner, pick, composers, verdicts)
                return ClassOverlapDetectorABC.keywordings(cure, verdicts) if (cure := tuple(dict.fromkeys((s for cr in creations for s in cr.keyword_cure(snapshot))))) else creations
            case ExistingClassOwner():
                existing = verdicts.class_index.class_for(owner.symbol)
                missing = tuple((n for n in owner.block if n not in owner.held))
                NeedsInput.fail_if(existing is None or not composers, 'the picked owner left the source', NeededInput.OWNER_PICK)
                return (ComposeExistingClassesOperation(target=source_rewrite_target(composers[0]), owners=(source_rewrite_target(existing),), composers=tuple((source_rewrite_target(i) for i in composers[1:]))),) if not missing else (ExtendOwnerOperation(target=source_rewrite_target(existing), anchor=source_rewrite_target(composers[0]), member_names=missing),)
            case ComposeExistingOwner():
                owners = tuple((c for s in owner.symbols if (c := verdicts.class_index.class_for(s)) is not None))
                NeedsInput.fail_if(len(owners) != len(owner.symbols) or not composers, 'the picked owners left the source', NeededInput.OWNER_PICK)
                return (ComposeExistingClassesOperation(target=source_rewrite_target(composers[0]), owners=tuple((source_rewrite_target(i) for i in owners)), composers=tuple((source_rewrite_target(i) for i in composers[1:]))),)
            case SharedBaseOwner():
                return (FoldSharedDeclarationsIntoBaseOperation(target=source_rewrite_target(NeedsInput.require_some(verdicts.class_index.class_for(owner.symbol), 'the picked base left the source', NeededInput.OWNER_PICK)), member_names=owner.block),)
            case HoldSourceOwner():
                NeedsInput.fail_if((src := verdicts.class_index.class_for(owner.symbol)) is None or not composers, 'the picked source left the source', NeededInput.OWNER_PICK)
                NeedsInput.fail_if(not (pick.name or '').isidentifier(), "a hold-source pick needs the held field's `name`", NeededInput.OWNER_PICK)
                for copier in composers:
                    if src.file_path != copier.file_path and (sh := next((c.symbol for c in verdicts.class_index.classes_by_symbol.values() if c.file_path == copier.file_path and c.qualname == src.qualname and c.symbol != src.symbol), None)) is not None:
                        raise NeedsInput(f'carrier `{src.symbol}` shares local name `{src.qualname}` with `{sh}` in `{copier.file_path}`', NeededInput.SOURCE_CHANGE)
                return tuple((ReplaceFieldsWithCarrierOperation(target=source_rewrite_target(copier), field_projections=tuple((CarrierFieldProjection(source_field=n, carrier_attribute=n) for n in owner.block)), carrier_field_declaration=f'{pick.name}: {src.qualname}') for copier in composers))
        raise NeedsInput(f'`{owner.kind}` owners have no move', NeededInput.OPERATION)
    @staticmethod
    def new_mixin(owner: NewMixinOwner, pick: PickedOwner, composers: tuple[CompactIndexedClass, ...], verdicts: ClassOverlapVerdicts) -> tuple[CreateMixinOperation, ...]:
        if (anchor := next((c for c in composers if c.symbol == owner.anchor), None)) is None or pick.name is None: raise NeedsInput(f'the anchor `{owner.anchor}` left the source', NeededInput.OWNER_PICK)
        home_module = f'{owner.module_name}.{snake_case(pick.name)}' if isinstance(owner, NewModuleMixinOwner) else None if owner.module_name == anchor.module_name else owner.module_name
        NeedsInput.fail_if(isinstance(owner, NewModuleMixinOwner) and home_module in verdicts.module_imports.imports, f'`{home_module}` already exists and does not avoid the cycle: the new module needs another mixin name', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(pick.judgement is None, "a new mixin needs the pick's judgement for its docstring", NeededInput.OWNER_PICK)
        pair = frozenset(owner.composers[:2])
        vm = next((v for v in verdicts.candidates_touching(pair) if v.move is ExtractMixin and frozenset((v.owner.symbol, *v.restating_symbols)) == pair and frozenset(owner.block) <= frozenset(v.shared_names)), None)
        inherited = vm.inherited_names if vm else frozenset()
        NeedsInput.fail_if(not (block := tuple((n for n in owner.block if n not in inherited))), 'every shared declaration is inherited; nothing to extract', NeededInput.OWNER_PICK)
        return (CreateMixinOperation(target=source_rewrite_target(anchor), member_names=block, mixin_name=pick.name, docstring=pick.judgement[:1].upper() + pick.judgement[1:].rstrip('.') + '.', composers=tuple((source_rewrite_target(c) for c in composers)), home_module=home_module, partial=len(composers) >= 3),)
    @staticmethod
    def owner_home(snapshot: CodemodSourceSnapshot, owner: CompactIndexedClass, composers: tuple[CompactIndexedClass, ...]) -> str | None:
        graph = snapshot.module_import_graph
        if not (closing := tuple((c.module_name for c in composers if graph.import_would_create_cycle(importing_file_path=c.file_path, imported_file_path=owner.file_path)))): return None
        users = tuple(dict.fromkeys((owner.module_name, *(c.module_name for c in composers))))
        imports = ModuleImportGraph(graph.import_edges_by_module)
        closure = MovedClosure.of(snapshot, source_rewrite_target(owner))
        if (lower := imports.shared_lower_module(users, closure.reads, homes_among_users=users[1:], modes=annotation_modes(snapshot), source=owner.module_name)) is not None: return lower.module
        closing_s = ', '.join((f'`{m}`' for m in closing))
        users_s = ', '.join((f'`{m}`' for m in users))
        if (pinned := imports.pinning_reads(users, closure.reads)):
            raise NeedsInput(f"`{owner.module_name}` already imports, directly or not, {closing_s}, so `{owner.qualname}` moves first; but {' and '.join((f'`{n}`' for n in closure.qualnames))} read names from {', '.join((f'`{m}`' for m in pinned))}, which no module below {users_s} can import without a cycle", NeededInput.SOURCE_CHANGE)
        if not (package := common_package(users)):
            raise NeedsInput(f'`{owner.module_name}` already imports, directly or not, {closing_s}, so `{owner.qualname}` moves first; but no module that {users_s} all import avoids the cycle, and they share no package to hold a new one', NeededInput.SOURCE_CHANGE)
        if graph.unique_source_file_for_module_name((home_module := f'{package}.{snake_case(owner.qualname)}')) is not None:
            raise NeedsInput(f'`{owner.qualname}` moves first to avoid a cycle, but `{home_module}` already exists and does not avoid it', NeededInput.SOURCE_CHANGE)
        return home_module
    @staticmethod
    def keywordings(symbols: tuple[str, ...], verdicts: ClassOverlapVerdicts) -> tuple[RepositorySourceReprovedOperation, ...]:
        NeedsInput.fail_if(None in (classes := tuple((verdicts.class_index.class_for(s) for s in symbols))), 'a class built by position left the source', NeededInput.SOURCE_CHANGE)
        return tuple((KeywordizeConstructionOperation(target=source_rewrite_target(c)) for c in classes if c is not None))
    def _prove_recipe(self, recipe_id: str, reason: str, operations: Sequence[RepositorySourceReprovedOperation], context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        recipe = RefactorRecipe(recipe_id=recipe_id, reason=reason)
        for op in operations:
            try: recipe = recipe.with_proved_operation(op, context)
            except CodemodOperationPreflightError as error: return self.stopped_evaluation(error)
        return self.executable_evaluation(recipe)
    def keywording_evaluation(self, finding: RefactorFinding, symbols: tuple[str, ...], verdicts: ClassOverlapVerdicts, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        try: ops = self.keywordings(symbols, verdicts)
        except NeedsInput as missing: return self.stopped_evaluation(missing)
        return self._prove_recipe(f'{finding.stable_id}-keywordize', 'Build the classes this move reorders by keyword, so the move can prove.', ops, context)
    def proved_evaluation(self, finding: RefactorFinding, operations: Sequence[RepositorySourceReprovedOperation], context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        return self._prove_recipe(f'{finding.stable_id}-class-overlap', finding.summary, operations, context)
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        metrics, snapshot = (finding.metrics, context.execution_snapshot())
        verdicts = snapshot.class_overlap_verdicts
        if (preferred := tuple(self.preferred_operations(metrics, context))): return self.proved_evaluation(finding, preferred, context)
        if not metrics.permitted:
            return self.rejected_evaluation('the move needs: ' + '; '.join((r.detail for r in metrics.refusals)), tuple((r.kind.needs for r in metrics.refusals))) if not metrics.keyword_cure else self.keywording_evaluation(finding, metrics.keyword_cure, verdicts, context)
        if metrics.move is ComposeExisting:
            owner = verdicts.class_index.class_for(metrics.owner_symbol)
            restating = tuple((verdicts.class_index.class_for(s) for s in metrics.restating_symbols))
            if owner is None or None in restating: return self.rejected_evaluation("the overlap's classes left the source", (NeededInput.PROOF,))
            composers = tuple((c for c in restating if c is not None))
            home = self.owner_home(snapshot, owner, composers)
            ops: tuple[RepositorySourceReprovedOperation, ...] = tuple((ComposeExistingClassOperation(target=source_rewrite_target(c), owner=source_rewrite_target(owner)) for c in composers)) if home is None else (ComposeMovedOwnerOperation(target=source_rewrite_target(composers[0]), owner=source_rewrite_target(owner), home_module=home, composers=tuple((source_rewrite_target(i) for i in composers[1:]))),)
        elif metrics.move is PromoteToSharedBase:
            first, second = (verdicts.class_index.class_for(s) for s in (metrics.owner_symbol, *metrics.restating_symbols))
            if (base := (None if first is None or second is None else verdicts.sole_shared_base(first, second, metrics.shared_declaration_names))) is None:
                return self.rejected_evaluation('the two classes share no sole base', (NeededInput.SOURCE_CHANGE,))
            ops = (FoldSharedDeclarationsIntoBaseOperation(target=source_rewrite_target(base), member_names=metrics.shared_declaration_names),)
        elif metrics.move is ExtractMixin:
            if (pick := metrics.owner_pick) is not None and pick.finding != finding.stable_id: return self.covered_evaluation(f'the owner pick on {pick.finding}', covering_finding_id=pick.finding)
            ops = self.picked_operations(finding, metrics, snapshot)
        else: return self.rejected_evaluation(f'`{metrics.move.value}` changes a class identity; it stays a finding', (NeededInput.SOURCE_CHANGE,))
        return self.proved_evaluation(finding, ops, context)

class DuplicateClassDetector(ClassOverlapDetectorABC):
    shape = ClassOverlapShape.DUPLICATE_CLASS
    finding_spec = finding_spec_template(PatternId.DUPLICATE_CLASS, 'A class restates a class that already exists', 'Every declaration of this class is one another class already makes, with the same syntax and bindings. Either it is that class, or it composes it; keeping both bodies keeps two copies that drift apart.', 'one declaration of the body, composed or referenced by every class that needs it', "a class body contained in another class's body, after normalizing positions and docstrings and resolving every free name", (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST))
    @staticmethod
    def preferred_operations(metrics: ClassOverlapMetrics, context: CodemodSelectorContext) -> Iterator[RepositorySourceReprovedOperation]:
        snapshot = context.execution_snapshot()
        verdicts = snapshot.class_overlap_verdicts
        pair = frozenset((metrics.owner_symbol, *metrics.restating_symbols))
        if not any((c.move.merges_twins and frozenset((c.owner.symbol, *c.restating_symbols)) == pair for c in verdicts.candidates_touching(pair))): return
        twins = tuple((c for s in sorted(pair) if (c := verdicts.class_index.class_for(s)) is not None))
        if len(twins) >= 2 and twins[0].file_path == twins[1].file_path:
            try:
                op = MergeTwinClassesOperation.between(snapshot, twins[0].file_path, twins[0].qualname, twins[1].qualname)
                op.source_edits(context)
                yield op
            except NeedsInput: pass

MissingMixinDetector = declare_member('MissingMixinDetector', (ClassOverlapDetectorABC,), shape=ClassOverlapShape.MISSING_MIXIN, finding_spec=finding_spec_template(PatternId.MISSING_MIXIN, 'Two classes declare the same block', 'Two classes make the same block of declarations and each keeps declarations of its own. The block is one capability declared twice; it belongs in a mixin, or in the base the two alone share.', 'one mixin or shared base declaring the block, composed by both classes', 'three or more identical declarations shared by two classes that each keep differences', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.MRO_ORDERING), (ObservationTag.CLASS_FAMILY, ObservationTag.NORMALIZED_AST)))
__all__ = ('ClassOverlapDetectorABC', 'DuplicateClassDetector', 'FocusedClassOverlapDetectorBase', 'MissingMixinDetector')
