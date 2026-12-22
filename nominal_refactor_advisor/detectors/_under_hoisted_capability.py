from __future__ import annotations
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from nominal_refactor_advisor.ast_tools import CollectedFamilyCacheContext, ParsedModuleSet, collect_family_items, suspend_cyclic_gc
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactModuleClassProjection, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_references import ClassReferenceRole
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, DetectorConfig, high_confidence_spec
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.models import HierarchyCandidateMetrics, RefactorFinding
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
UnderHoistedCapabilityCandidate = declare_record('UnderHoistedCapabilityCandidate', [('base_symbol', 'str'), ('base_name', 'str'), ('capability_symbol', 'str'), ('capability_name', 'str'), ('capability_file_path', 'str'), ('capability_line', 'int'), ('inheriting_names', 'tuple[str, ...]'), ('hand_wired_leaves', 'tuple[tuple[str, str, int], ...]')], namespace={'summary': lambda self: f"Under `{self.base_name}`, sibling(s) `{', '.join(self.inheriting_names[:5])}` inherit `{self.capability_name}` while peer(s) `{', '.join((name for name, _, _ in self.hand_wired_leaves[:5]))}` wire/reference `{self.capability_name}` by hand instead of inheriting it. Template: `class {self.hand_wired_leaves[0][0]}({self.capability_name}, {self.base_name}): ...` (or hoist `{self.capability_name}` onto `{self.base_name}`) and delete the manual wiring.", 'evidence': property(lambda self: tuple((SourceLocation(fp, ln, f'{name} (hand-wires {self.capability_name})') for name, fp, ln in self.hand_wired_leaves[:5])) + (SourceLocation(self.capability_file_path, self.capability_line, self.capability_name),)), 'metrics': lambda self: HierarchyCandidateMetrics(duplicate_group_count=1, class_count=len(self.inheriting_names) + len(self.hand_wired_leaves))})

def _body_referenced_classes_by_owner(projections: Sequence[CompactModuleClassProjection], index: CompactClassFamilyIndex, *, allowed_owners: frozenset[str] | None=None) -> dict[str, set[str]]:
    classes = index.classes_by_symbol
    scoped = tuple((p for p in projections if p.file_path in {classes[s].file_path for s in allowed_owners if s in classes})) if allowed_owners is not None else projections
    if not scoped: return {}
    resolver = CompactClassReferenceResolver.from_index(scoped, index)
    referenced: dict[str, set[str]] = defaultdict(set)
    for proj in scoped:
        if is_test_module_path(proj.file_path): continue
        for ref in proj.class_references:
            if not ref.consumer or ref.role is not ClassReferenceRole.CONSTRUCTION: continue
            owner_sym = f"{proj.module_name}.{ref.consumer.split('.', 1)[0]}"
            if (allowed_owners is not None and owner_sym not in allowed_owners) or (ocls := classes.get(owner_sym)) is None or ref.line <= ocls.line: continue
            if (tsym := resolver.symbol_for(module_name=proj.module_name, reference_parts=ref.reference_parts, allow_unique_unqualified=False)) and tsym != owner_sym: referenced[owner_sym].add(tsym)
    return referenced

def _competes_on_shared_other_family(index: CompactClassFamilyIndex, cap_sym: str, leaf_sym: str, base_ancs: frozenset[str]) -> bool:
    classes = index.classes_by_symbol
    cap_ancs = {a for a in index.ancestor_symbols(cap_sym) if a in classes}
    leaf_ancs = {a for a in index.ancestor_symbols(leaf_sym) if a in classes}
    if not (shared := (cap_ancs & leaf_ancs) - base_ancs): return False
    cap_m = {n for s in ({cap_sym} | cap_ancs) - shared if (c := classes.get(s)) is not None for n in c.method_names if not n.startswith('__')}
    leaf_m = {n for s in ({leaf_sym} | leaf_ancs) - shared if (c := classes.get(s)) is not None for n in c.method_names if not n.startswith('__')}
    return not cap_m.isdisjoint(leaf_m)

def _under_hoisted_capability_candidates_for_index(index: CompactClassFamilyIndex, projections_loader: Callable[[frozenset[str]], Sequence[CompactModuleClassProjection]], *, target_class_symbols: frozenset[str] | None=None) -> tuple[UnderHoistedCapabilityCandidate, ...]:
    classes = index.classes_by_symbol
    relevant_bases: set[str] | None = None
    if target_class_symbols is not None:
        if not target_class_symbols: return ()
        relevant_bases = {a for s in target_class_symbols if s in classes for x in (s, *(d for d in index.descendant_symbols(s) if d in classes)) for a in index.ancestor_symbols(x)}
        if not relevant_bases: return ()
    concrete_descs: dict[str, list[str]] = defaultdict(list)
    direct_children: dict[str, list[str]] = defaultdict(list)
    for sym, idx in classes.items():
        for b in idx.resolved_base_symbols:
            if b in classes: direct_children[b].append(sym)
        if not idx.is_abstract and not is_test_module_path(idx.file_path):
            for a in index.ancestor_symbols(sym):
                if a in classes: concrete_descs[a].append(sym)
    leaves_by_base = {b: ls for b, ds in concrete_descs.items() if len((ls := tuple(sorted((s for s in ds if not concrete_descs.get(s)))))) >= 2}
    base_items = [(b, leaves_by_base[b]) for b in sorted(relevant_bases) if b in leaves_by_base] if relevant_bases is not None else sorted(leaves_by_base.items())
    if not base_items: return ()
    framework_roots = frozenset((a for sym, idx in classes.items() if (idx.declares_autoregister_meta or idx.has_class_creation_hook) and len((subs := [c for c in direct_children.get(sym, ()) if direct_children.get(c)])) >= 3 and len({classes[c].module_name.rsplit('.', 1)[0] for c in subs}) >= 2 for a in (sym, *(x for x in index.ancestor_symbols(sym) if x in classes))))
    planned: list[tuple[str, frozenset[str], tuple[str, ...], list[tuple[str, tuple[str, ...]]]]] = []
    cand_owners: set[str] = set()
    for base_sym, leaves in base_items:
        if base_sym in framework_roots: continue
        base_ancs = frozenset({base_sym, *index.ancestor_symbols(base_sym)})
        by_cap: dict[str, list[str]] = defaultdict(list)
        for leaf in leaves:
            for a in index.ancestor_symbols(leaf):
                if a in classes and a not in base_ancs: by_cap[a].append(leaf)
        cap_entries: list[tuple[str, tuple[str, ...]]] = []
        for cap_sym, inh_leaves in sorted(by_cap.items()):
            ccls = classes[cap_sym]
            if base_sym in index.ancestor_symbols(cap_sym) or ccls.dataclass_declaration.fields or ccls.direct_enum_member_names or ccls.simple_name.startswith('_') or not (ccls.method_names or ccls.abstract_method_names or ccls.body_declarations): continue
            inh_set = frozenset(inh_leaves)
            if not (non_inh := [l for l in leaves if l not in inh_set]) or (target_class_symbols is not None and cap_sym not in target_class_symbols and not any((l in target_class_symbols for l in non_inh))): continue
            cap_entries.append((cap_sym, tuple(inh_leaves)))
            cand_owners.update(non_inh)
        if cap_entries: planned.append((base_sym, base_ancs, leaves, cap_entries))
    if not planned or not (referenced := _body_referenced_classes_by_owner(projections_loader((owner_set := frozenset(cand_owners))), index, allowed_owners=owner_set)): return ()
    ext_cache: dict[str, frozenset[str]] = {}
    def _ext_bases(sym: str) -> frozenset[str]:
        if (cached := ext_cache.get(sym)) is not None: return cached
        ext: set[str] = set()
        for cur in (sym, *index.ancestor_symbols(sym)):
            if (idx := classes.get(cur)) is None: continue
            res = set(idx.resolved_base_symbols)
            res_simple = {classes[b].simple_name for b in res if b in classes}
            ext.update((q for r in idx.base_references if ClassSymbolResolutionAuthority.establishes_nominal_family((q := (r.qualified_name or '.'.join(r.source_parts)))) and q not in classes and q not in res and r.source_parts[-1] not in res_simple))
        ext_cache[sym] = frozenset(ext)
        return ext_cache[sym]
    seen: set[tuple[str, frozenset[str], frozenset[str]]] = set()
    cands: list[UnderHoistedCapabilityCandidate] = []
    for base_sym, base_ancs, leaves, cap_entries in planned:
        bcls = classes[base_sym]
        for cap_sym, inh_leaves in cap_entries:
            ccls, cext, inh_set = (classes[cap_sym], _ext_bases(cap_sym), frozenset(inh_leaves))
            hw = [(classes[l].simple_name, classes[l].file_path, classes[l].line) for l in leaves if l not in inh_set and cap_sym in referenced.get(l, ()) and not (cext - _ext_bases(l)) and not _competes_on_shared_other_family(index, cap_sym, l, base_ancs)]
            hw_syms = frozenset((l for l in leaves if l not in inh_set and cap_sym in referenced.get(l, ()) and not (cext - _ext_bases(l)) and not _competes_on_shared_other_family(index, cap_sym, l, base_ancs)))
            if not hw or (dkey := (cap_sym, inh_set, hw_syms)) in seen: continue
            seen.add(dkey)
            cands.append(UnderHoistedCapabilityCandidate(base_symbol=base_sym, base_name=bcls.simple_name, capability_symbol=cap_sym, capability_name=ccls.simple_name, capability_file_path=ccls.file_path, capability_line=ccls.line, inheriting_names=sorted_tuple((classes[l].simple_name for l in inh_leaves)), hand_wired_leaves=tuple(sorted(hw))))
    return tuple(cands)

class UnderHoistedCapabilityDetector(CompactClassRepositoryCandidateDetector[UnderHoistedCapabilityCandidate]):
    candidate_type = UnderHoistedCapabilityCandidate
    supports_focused_report_scope = True
    finding_spec = high_confidence_spec(PatternId.UNDER_HOISTED_CAPABILITY, 'Capability inherited by some family siblings and hand-wired by peers', "Concrete siblings of one family inherit a capability class in their MRO while peer siblings of the exact same base construct or reference it by hand in their class bodies. Hand-wiring splits the lattice so peers restate wiring and silently drift (Paper 1 Thm 4.3, Thm 4.6; MEMB-2). Template: add the capability to the peer's base list (`class Peer(Capability, Base): ...`) or hoist it onto `Base` if every leaf needs it, and delete the manual wiring.", 'every sibling needing the capability inherits it via the MRO instead of hand-wiring it', 'base family with >= 2 concrete leaves where >= 1 leaf inherits a capability class and >= 1 peer leaf references it in its body without inheriting it', (CapabilityTag.NOMINAL_IDENTITY, CapabilityTag.PROVENANCE), (ObservationTag.PARTIAL_VIEW, ObservationTag.DATAFLOW_ROOT))
    finding_renderer = CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, metrics=lambda c: c.metrics())
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> Sequence[UnderHoistedCapabilityCandidate]: return _under_hoisted_capability_candidates_for_index(context.class_index, lambda _: context.projections)
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (tmods := tuple((m for m in modules if includes_path(m.path)))) or all(('class ' not in m.source for m in tmods)): return []
        ci = CompactClassFamilyIndex.from_modules(tuple(modules))
        if not (tsyms := frozenset((sym for sym, idx in ci.classes_by_symbol.items() if includes_path(Path(idx.file_path))))): return []
        mod_by_path = {m.file_path: m for m in modules}
        def _load(owners: frozenset[str]) -> tuple[CompactModuleClassProjection, ...]:
            needed = tuple((mod for fp in sorted({ci.classes_by_symbol[s].file_path for s in owners if s in ci.classes_by_symbol}) if (mod := mod_by_path.get(fp)) is not None))
            with suspend_cyclic_gc():
                if needed: CollectedFamilyCacheContext.preload_family_batches(needed, CompactModuleClassProjectionFamily)
                return tuple((p for m in needed for p in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return self._normalize_findings([self._finding_for_candidate(c) for c in _under_hoisted_capability_candidates_for_index(ci, _load, target_class_symbols=tsyms) if any((includes_path(Path(loc.file_path)) for loc in c.evidence))], config)

__all__ = ['UnderHoistedCapabilityCandidate', 'UnderHoistedCapabilityDetector']
