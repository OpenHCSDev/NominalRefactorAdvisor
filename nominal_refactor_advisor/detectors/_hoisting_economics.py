from __future__ import annotations
import ast
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet, PythonSourcePathPolicy, collect_family_items
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex, CompactClassReferenceResolver, CompactIndexedClass, CompactModuleClassProjectionFamily
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclaredBases
from nominal_refactor_advisor.codemod_runtime import FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactProjectionGroups, DetectorConfig, IssueDetector, finding_spec_template
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactor_concepts import ClassFamilyAuthorityConcept
from nominal_refactor_advisor.refactors.class_base import PartialSiblingCapabilityFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.forgotten_capability import ForgottenCapabilityCandidate, HoistForgottenCapabilityOperation, forgotten_capability_candidates
from nominal_refactor_advisor.refactors.repeated_leaf_mixin import identity_discriminated_predicate
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteFamily, RestatingSiteModule
from nominal_refactor_advisor.semantic_algebra import ObjectFamilyShape
from nominal_refactor_advisor.semantic_description_length import CompressionCertificate
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MIN_BASE_LEAVES = 2
_MIN_DIRECT_LEAF_MI_SITES = 2
_MIN_DOMINANCE_NUMERATOR = 1
_MIN_DOMINANCE_DENOMINATOR = 2
_MIN_SUITCASE_CLASSES = 2
PartialSiblingCapabilityCandidate = declare_record('PartialSiblingCapabilityCandidate', [('base', 'CompactIndexedClass'), ('mixin', 'CompactIndexedClass'), ('with_mixin_leaves', 'tuple[CompactIndexedClass, ...]'), ('omitted_leaves', 'tuple[CompactIndexedClass, ...]'), ('attachment_sites', 'tuple[CompactIndexedClass, ...]')], namespace={'compression_certificate': property(lambda self: CompressionCertificate.from_object_family(manual_object_count=len(self.attachment_sites), replacement_shape=ObjectFamilyShape(shared_objects=('hoisted_capability_base',)), semantic_axes=(self.mixin.simple_name,))), 'summary': lambda self: f"`{self.base.qualname}` has {len(self.with_mixin_leaves)}/{len(self.with_mixin_leaves) + len(self.omitted_leaves)} concrete leaves directly repeating `{self.mixin.qualname}` in {len(self.attachment_sites)} leaf MI headers (`A_mixin ⊊ A_base`, edit locations > 1), while {len(self.omitted_leaves)} sibling(s) omit it ({', '.join((f'`{leaf.simple_name}`' for leaf in self.omitted_leaves[:4]))}{(f' (+{len(self.omitted_leaves) - 4} more)' if len(self.omitted_leaves) > 4 else '')}); if the omitted sibling(s) should have `{self.mixin.simple_name}`, hoist it onto `{self.base.simple_name}` via `nra codemod hoist-base`; otherwise make `{self.mixin.simple_name}` inherit `{self.base.simple_name}` so the {len(self.attachment_sites)} leaves stop repeating both bases{(f' (note: `{self.base.simple_name}` uses `AutoRegisterMeta`; if it sets a concrete registry key, shadow that key with `None` on an abstract intermediate)' if self.base.declares_autoregister_meta else '')} (Paper1 Prop 4.2, Thm 4.6, Thm 4.14, Cor 6.2).", 'evidence': property(lambda self: (SourceLocation(self.base.file_path, self.base.line, self.base.qualname), SourceLocation(self.mixin.file_path, self.mixin.line, self.mixin.qualname), *tuple((SourceLocation(leaf.file_path, leaf.line, leaf.qualname) for leaf in self.omitted_leaves[:4]))))})

def _is_public_top_level_class(decl: CompactIndexedClass) -> bool:
    return '.' not in decl.qualname and not decl.simple_name.startswith('_') and not PythonSourcePathPolicy.is_test_path(Path(decl.file_path))

def partial_sibling_capability_candidates(class_index: CompactClassFamilyIndex, *, includes_path: Callable[[Path], bool] | None = None, focused_symbols: frozenset[str] | None = None) -> tuple[PartialSiblingCapabilityCandidate, ...]:
    classes = class_index.classes_by_symbol
    unique_paths = {c.file_path for c in classes.values()}
    in_scope_syms: set[str] | None = None
    relevant_bases: set[str] | None = None
    relevant_syms: set[str] | None = None
    if focused_symbols is not None:
        if not (in_scope_syms := {sym for sym in focused_symbols if sym in classes}): return ()
    elif includes_path is not None:
        in_scope_paths = frozenset((p for p in unique_paths if includes_path(Path(p))))
        if not in_scope_paths or not (in_scope_syms := {sym for sym, c in classes.items() if c.file_path in in_scope_paths}): return ()
    if in_scope_syms is not None:
        touching = set(in_scope_syms) | {d for sym in in_scope_syms for d in class_index.descendant_symbols(sym)}
        relevant_bases = touching | {a for sym in touching for a in class_index.ancestor_symbols(sym)}
        relevant_syms = set(relevant_bases)
        for base_sym in tuple(relevant_bases):
            for d in class_index.descendant_symbols(base_sym):
                relevant_syms.add(d)
                if (decl := classes.get(d)) is not None:
                    for b in decl.resolved_base_symbols:
                        if b in classes and b not in relevant_syms:
                            relevant_syms.update((b, *class_index.descendant_symbols(b), *class_index.ancestor_symbols(b)))
    test_paths = frozenset((p for p in unique_paths if PythonSourcePathPolicy.is_test_path(Path(p))))
    authority = ClassMroAuthority(classes, DeclaredBases())
    sym_universe = relevant_syms if relevant_syms is not None else classes.keys()
    mros = {sym: tuple((d.symbol for d in authority.lookup_prefix(sym))) or (sym,) for sym in sym_universe}
    mro_sets = {sym: frozenset(mro) for sym, mro in mros.items()}
    descendants: dict[str, set[str]] = {sym: set() for sym in sym_universe}
    for sub, mro in mros.items():
        for anc in mro[1:]:
            if anc in descendants: descendants[anc].add(sub)
    concrete_leaves = frozenset((sym for sym, desc in descendants.items() if not desc and not classes[sym].is_abstract and classes[sym].file_path not in test_paths))
    behavior_bearing: dict[str, bool] = {}
    def _has_behavior(sym: str) -> bool:
        if (val := behavior_bearing.get(sym)) is None:
            behavior_bearing[sym] = (val := any(((decl := classes.get(a)) is not None and bool(decl.method_names or decl.direct_member_declarations) for a in mros.get(sym, (sym,)))))
        return val
    raw_hits: list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]] = []
    for base_sym in sorted(relevant_bases if relevant_bases is not None else descendants):
        desc = descendants[base_sym]
        if not _is_public_top_level_class(classes[base_sym]) or len((base_leaves := desc & concrete_leaves)) < _MIN_BASE_LEAVES: continue
        if in_scope_syms is not None and base_sym not in in_scope_syms and desc.isdisjoint(in_scope_syms) and not any((b in in_scope_syms for leaf in base_leaves for b in classes[leaf].resolved_base_symbols)): continue
        base_mro = mro_sets[base_sym]
        attach_by_mixin: dict[str, set[str]] = defaultdict(set)
        for sub_sym in base_leaves:
            if len((direct_bases := classes[sub_sym].resolved_base_symbols)) < 2: continue
            for mixin_sym in direct_bases:
                if mixin_sym not in base_mro and mixin_sym in classes and _is_public_top_level_class(classes[mixin_sym]) and _has_behavior(mixin_sym) and base_sym not in (mixin_mro := mro_sets[mixin_sym]) and any((o != mixin_sym and o in mro_sets and base_sym in mro_sets[o] and mixin_sym not in mro_sets[o] and o not in mixin_mro for o in direct_bases)):
                    attach_by_mixin[mixin_sym].add(sub_sym)
        for mixin_sym, attach_sites in sorted(attach_by_mixin.items()):
            if len(attach_sites) < _MIN_DIRECT_LEAF_MI_SITES or sum((1 for s in attach_sites if base_sym in classes[s].resolved_base_symbols)) < _MIN_DIRECT_LEAF_MI_SITES or (descendants[mixin_sym] & concrete_leaves) - base_leaves: continue
            with_m = frozenset((leaf for leaf in base_leaves if mixin_sym in mro_sets[leaf]))
            without_m = frozenset(base_leaves - with_m)
            if not without_m or len(with_m) * _MIN_DOMINANCE_DENOMINATOR < len(base_leaves) * _MIN_DOMINANCE_NUMERATOR: continue
            mixin_ancs = tuple((a for a in mros.get(mixin_sym, (mixin_sym,))[1:] if a in classes and classes[a].simple_name != DeclaredFamily.__name__))
            if any((p in mro_sets[leaf] for p in mixin_ancs for leaf in without_m)) or any((sb != mixin_sym and mixin_sym not in mro_sets[sb] and with_m <= descendants[sb] and without_m.isdisjoint(descendants[sb]) for sb in descendants[base_sym])): continue
            raw_hits.append((base_sym, mixin_sym, with_m, without_m, frozenset(attach_sites)))
    def _filter_hits(hits: list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]], group_idx: int, dominated_fn: Callable[[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]], tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]], bool]) -> list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]:
        grouped: dict[str, list[tuple[str, str, frozenset[str], frozenset[str], frozenset[str]]]] = defaultdict(list)
        for h in hits: grouped[h[group_idx]].append(h)
        return [h for bucket in grouped.values() for h in bucket if not any((dominated_fn(h, o) for o in bucket))]
    filtered = _filter_hits(raw_hits, 1, lambda h, o: o[0] != h[0] and o[0] in descendants[h[0]] and o[2] == h[2])
    filtered = _filter_hits(filtered, 1, lambda h, o: o[0] != h[0] and h[2] < o[2])
    filtered = _filter_hits(filtered, 0, lambda h, o: o[1] != h[1] and o[1] in descendants[h[1]] and o[2] == h[2])
    pair_map = {(h[0], h[1]): h for h in filtered}
    return tuple((PartialSiblingCapabilityCandidate(classes[bs], classes[ms], tuple((classes[s] for s in sorted(h[2]))), tuple((classes[s] for s in sorted(h[3]))), tuple((classes[s] for s in sorted(h[4])))) for (bs, ms), h in sorted(pair_map.items()) if ForgottenCapabilityCandidate.for_pair(class_index, bs, ms) is None and not ((rev := pair_map.get((ms, bs))) and (len(h[2]) + len(h[3]), bs) < (len(rev[2]) + len(rev[3]), ms))))

PartialSiblingCapabilityInheritanceDetector = declare_member('PartialSiblingCapabilityInheritanceDetector', (CompactClassRepositoryCandidateDetector[PartialSiblingCapabilityCandidate], PartialSiblingCapabilityFindingRecipeSynthesizer), finding_spec=finding_spec_template(PatternId.PARTIAL_SIBLING_CAPABILITY_INHERITANCE, 'Dedicated capability mixin repeated directly across >=50% of concrete sibling leaves (IMPL-12)', "A behavior-bearing capability mixin used exclusively under one base (`A_mixin ⊊ A_base`, non-crossing) is manually repeated in `>= 2` direct concrete-leaf MI headers covering `>= 50%` of the base's leaves while sibling(s) omit it. Either the omitted sibling(s) forgot the capability (hoist onto `Base` via `nra codemod hoist-base`), or `Mixin` should inherit `Base` so leaves stop repeating `(Base, Mixin)` (Paper1 Prop 4.2, Thm 4.6, Cor 6.2).", 'hoist the mixin onto the shared base via `nra codemod hoist-base` if omitted siblings should have it, or make the mixin inherit the base so leaves stay at edit locations = 1', 'common base with >= 2 concrete leaves where a dedicated non-crossing capability mixin is repeated directly in >= 2 leaf MI headers covering >= 50% of leaves', (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,)), finding_renderer=CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, compression_certificate=lambda c: c.compression_certificate), supports_focused_report_scope=True, detect_focused_report_scope=lambda self, modules, config, includes_path: self._findings_for_candidates(tuple((c for c in partial_sibling_capability_candidates(CompactClassFamilyIndex.from_modules(tuple(modules)), includes_path=includes_path) if any((includes_path(Path(loc.file_path)) for loc in c.evidence)))), config), _candidates_from_compact_context=lambda self, context, config: partial_sibling_capability_candidates(context.class_index, focused_symbols=context.focused_class_symbols))

class ForgottenCapabilityMixinDetector(CompactClassRepositoryCandidateDetector[ForgottenCapabilityCandidate], PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer, ClassFamilyAuthorityConcept):
    finding_spec = finding_spec_template(PatternId.FORGOTTEN_CAPABILITY_MIXIN, 'A family member forgot the capability mixin its siblings inherit (IMPL-12)', 'At least three concrete members of a family inherit a capability mixin only that family uses, and they are at least two thirds of the members that have not refused it (declared one of its members themselves); each remaining member forgot it. Inheriting a capability at every leaf is a memory test a new member fails silently (Paper1 Thm 4.6, Thm 4.14, Cor 6.2).', 'the family base inheriting the capability once, so every member, future ones included, carries it', 'family base whose concrete members inherit a capability mixin only they use, at >= 3 members and >= 2/3 of the members that do not refuse it', (CapabilityTag.MRO_ORDERING, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.CLASS_FAMILY,))
    finding_renderer = CandidateFindingRenderer(summary=lambda c: c.summary(), evidence=lambda c: c.evidence, compression_certificate=lambda c: c.compression_certificate)
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        return self._findings_for_candidates(tuple((c for c in forgotten_capability_candidates(CompactClassFamilyIndex.from_modules(tuple(modules)), includes_path=includes_path, is_discriminated=identity_discriminated_predicate(modules)) if any((includes_path(Path(loc.file_path)) for loc in c.evidence)))), config)
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> tuple[ForgottenCapabilityCandidate, ...]:
        return forgotten_capability_candidates(context.class_index, projections=context.projections, focused_symbols=context.focused_class_symbols)
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        if len(finding.evidence) < 2: return self.rejected_evaluation('a forgotten capability finding names its family base and capability', (NeededInput.PROOF,))
        snapshot = context.execution_snapshot()
        index = snapshot.overlap_class_index
        base_ev, mixin_ev = (finding.evidence[0], finding.evidence[1])
        base_sym, mixin_sym = (index.symbol_for(file_path=base_ev.file_path, qualname=base_ev.symbol), index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol))
        if base_sym is None or mixin_sym is None or (cand := ForgottenCapabilityCandidate.for_pair(index, base_sym, mixin_sym, is_discriminated=identity_discriminated_predicate(snapshot.parsed_modules))) is None:
            return self.rejected_evaluation(f'`{base_ev.symbol}` no longer has members that forgot `{mixin_ev.symbol}`', (NeededInput.PROOF,))
        op = HoistForgottenCapabilityOperation(target=source_rewrite_target(cand.base), mixin_target=source_rewrite_target(cand.mixin), covered_targets=tuple((source_rewrite_target(l) for l in cand.covered)))
        return self.prove_operation_for_finding(finding, context, op, f"`{cand.base.qualname}` inherits `{cand.mixin.qualname}` once, so {', '.join((f'`{l.qualname}`' for l in cand.forgetters))} get it and no future member can forget it.", recipe_id=f'{finding.stable_id}-{op.operation_key()}')

SubclassImportSuitcaseSite = declare_record('SubclassImportSuitcaseSite', [('module_name', 'str'), ('reference_chains', 'tuple[tuple[str, ...], ...]')], _bases=(RestatingSite,))
SubclassImportSuitcaseModule = declare_record('SubclassImportSuitcaseModule', [('sites', 'tuple[SubclassImportSuitcaseSite, ...]')], _bases=(RestatingSiteModule,))

class SubclassImportSuitcaseSiteFamily(RestatingSiteFamily[SubclassImportSuitcaseModule]):
    item_type = SubclassImportSuitcaseModule
    @classmethod
    def sites(cls, parsed_module: ParsedModule) -> Iterator[SubclassImportSuitcaseSite]:
        if PythonSourcePathPolicy.is_test_path(parsed_module.path): return
        scope_stack: list[str] = []
        found: list[SubclassImportSuitcaseSite] = []
        def _visit(node: ast.AST) -> None:
            match node:
                case ast.ClassDef() | ast.FunctionDef() | ast.AsyncFunctionDef():
                    scope_stack.append(node.name)
                    visit_children(node, _visit)
                    scope_stack.pop()
                case ast.Assign():
                    if len(node.targets) == 1 and ExpressionReference.decoded(node.targets[0]).identifier == '_' and isinstance(node.value, (ast.Tuple, ast.List, ast.Set)) and len(node.value.elts) >= _MIN_SUITCASE_CLASSES:
                        chains = [c for elt in node.value.elts if (c := ExpressionReference.decoded(elt).attribute_chain)]
                        if len(chains) == len(node.value.elts):
                            sym = f"{parsed_module.module_name}.{'.'.join(scope_stack)}" if scope_stack else parsed_module.module_name
                            found.append(SubclassImportSuitcaseSite(parsed_module.file_path, node.lineno, sym, sym, tuple(('.'.join(c) for c in chains)), parsed_module.module_name, tuple(chains)))
                case _: visit_children(node, _visit)
        _visit(parsed_module.module)
        yield from found

class SubclassImportSuitcaseDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    module_projection_families = (SubclassImportSuitcaseSiteFamily, CompactModuleClassProjectionFamily)
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (local_mods := tuple((item for m in modules if includes_path(m.path) for item in collect_family_items(m, SubclassImportSuitcaseSiteFamily) if item.sites))): return []
        class_projs = tuple((item for m in modules for item in collect_family_items(m, CompactModuleClassProjectionFamily)))
        return self._findings_from_compact_projection_groups_context({SubclassImportSuitcaseSiteFamily: local_mods, CompactModuleClassProjectionFamily: class_projs}, CompactClassFamilyIndex.from_projection_groups({CompactModuleClassProjectionFamily: class_projs}), DetectorConfig())
    finding_spec = finding_spec_template(PatternId.SUBCLASS_IMPORT_SUITCASE, 'Hand-maintained `_ = (SubA, SubB, ...)` suitcase pins family subclasses for registration (MEMB-1)', 'Assigning a tuple/list/set of subclass references to `_` solely to keep their imports loaded for `__subclasses__()` or `DeclaredFamily` discovery forces every new subclass to edit two places (edit locations >= 2) and silently drops any omitted subclass (Paper1 Theorem 4.6, Corollary 6.2; MEMB-1).', 'derive subclass discovery from the family owner (package/module discovery or `DeclaredFamily` auto-load) and delete the `_ = (...)` suitcase so adding a subclass stays at edit locations = 1', '`_ = (SubA, SubB, ...)` where >= 2 referenced classes resolve to indexed subclasses of a shared family root', (CapabilityTag.CLASS_LEVEL_REGISTRATION, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.CLASS_FAMILY,))
    def _findings_from_compact_projection_groups_context(self, projections_by_family: CompactProjectionGroups, context: CompactClassFamilyIndex, config: DetectorConfig) -> list[RefactorFinding]:
        resolver = CompactClassReferenceResolver.from_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family), context)
        findings: list[RefactorFinding] = []
        for mod in SubclassImportSuitcaseSiteFamily.modules_in(projections_by_family):
            for site in mod.sites:
                resolved = list(dict.fromkeys((sym for chain in site.reference_chains if (sym := resolver.symbol_for(module_name=site.module_name, reference_parts=chain, allow_unique_unqualified=False)) and sym in context.classes_by_symbol)))
                if len(resolved) < _MIN_SUITCASE_CLASSES: continue
                anc_counts: dict[str, int] = defaultdict(int)
                for sym in resolved:
                    seen = {a for a in context.ancestor_symbols(sym) if a != sym and a in context.classes_by_symbol} | {DeclaredFamily.__name__ for rb in context.classes_by_symbol[sym].declared_base_names if rb.rsplit('.', 1)[-1] == DeclaredFamily.__name__}
                    for a in seen: anc_counts[a] += 1
                if not (shared := sorted(((cnt, a) for a, cnt in anc_counts.items() if cnt >= _MIN_SUITCASE_CLASSES), key=lambda r: (-r[0], r[1]))): continue
                top_anc = shared[0][1]
                shared_root = top_decl.qualname if (top_decl := context.classes_by_symbol.get(top_anc)) else top_anc
                listed = ', '.join((f'`{context.classes_by_symbol[s].simple_name}`' for s in resolved[:6])) + (f' (+{len(resolved) - 6} more)' if len(resolved) > 6 else '')
                findings.append(self.build_finding(f'`{site.symbol}` pins {len(resolved)} `{shared_root}` subclasses in `_ = ({listed})` to keep registration imports alive (MEMB-1, edit locations >= 2); have `{shared_root}` own subclass module discovery and delete the `_ = (...)` suitcase.', (SourceLocation(site.file_path, site.lineno, site.symbol),)))
        return findings

__all__ = ('ForgottenCapabilityMixinDetector', 'PartialSiblingCapabilityCandidate', 'PartialSiblingCapabilityInheritanceDetector', 'SubclassImportSuitcaseDetector', 'SubclassImportSuitcaseModule', 'SubclassImportSuitcaseSite', 'SubclassImportSuitcaseSiteFamily', 'partial_sibling_capability_candidates')
