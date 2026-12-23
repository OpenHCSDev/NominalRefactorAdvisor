from __future__ import annotations
from nominal_refactor_advisor.restated_fact_observations import site_family, restating_site
import ast
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ExpressionReference, visit_children
from nominal_refactor_advisor.ast_tools import CollectedFamily, ParsedModule, ParsedModuleSet, PythonSourcePathPolicy, ScanCache, collect_family_items
from nominal_refactor_advisor.class_index import CompactCallableMemberDeclaration, CompactClassFamilyIndex, CompactIndexedClass, CompactModuleClassProjectionFamily, CompactRepositoryPublicExposureIndex
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.detectors._base import CandidateFindingRenderer, CompactClassIndexMultiProjectionDetector, CompactClassRepositoryCandidateDetector, CompactClassRepositoryContext, CompactProjectionCandidateDetector, CompactProjectionGroups, DetectorConfig, FocusedCompactScopeContext, IssueDetector, finding_spec_template
from nominal_refactor_advisor.detectors._relocation_escapes import is_test_module_path
from nominal_refactor_advisor.detectors._restated_facts import RestatedFact, SingleFamilyRestatedFactDetector
from nominal_refactor_advisor.installed_ancestry import _TRIVIAL_EXTERNAL_BASES, InstalledAncestry, installed_external_ancestry
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.observation_shapes import RestatingSite
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.relocation_observations import scoped_definitions
from nominal_refactor_advisor.restated_fact_observations import RestatingSiteModule
from nominal_refactor_advisor.role_suffixes import EXTERNAL_NON_FAMILY_BASES, GENERIC_CONSTRUCTOR_METHOD_NAMES, VISITOR_BASE_NAMES, is_non_dunder_method, trailing_role_suffix
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import CapabilityTag, ObservationTag
_MIN_SIBLING_METHOD_COUNT = 3
_MIN_SHARED_UNROOTED_METHODS = 2
_MIN_OOM_RETRY_MODULES = 2
_OOM_EXCEPTION_TOKENS = ('OutOfMemoryError', 'DeviceAllocationFailure', 'MemoryError')
_OOM_GUARD_ATTRS = frozenset({'is_cuda_oom', 'recognizes'})
_OOM_BACKOFF_CALLS = frozenset({'empty_cache'})
_BOUNDED_TABLE_ATTR_TOKENS = ('entries', 'cache', 'items', 'store', 'table', 'pixels')
_BYTE_CAP_TOKENS = ('max_', '_max_', 'limit', 'budget')
_HALVING_RHS_BY_OP: dict[type[ast.operator], int | float] = {ast.FloorDiv: 2, ast.Mult: 0.5, ast.RShift: 1}

def external_base_qualified_names(decl: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> frozenset[str]:
    to_check = [decl, *(anc_cls for anc_sym in class_index.ancestor_symbols(decl.symbol) if (anc_cls := class_index.classes_by_symbol.get(anc_sym)) is not None)]
    return frozenset((qualified for current in to_check for base_ref in current.base_references if (qualified := base_ref.qualified_name) and qualified not in class_index.classes_by_symbol and qualified not in _TRIVIAL_EXTERNAL_BASES))

def _method_owned_by_external_ancestor(sub_symbols: Sequence[str], method_name: str, class_index: CompactClassFamilyIndex, *, ext_members_cache: dict[str, InstalledAncestry | None], unscanned: CompactRepositoryPublicExposureIndex) -> bool:
    return any(((ancestry := installed_external_ancestry(ext_name, unscanned, ext_members_cache)) is None or ancestry.may_declare(method_name) or ancestry.dispatches(method_name) for sym in sub_symbols for ext_name in external_base_qualified_names(class_index.classes_by_symbol[sym], class_index)))

def _is_non_test_concrete_class(decl: CompactIndexedClass) -> bool: return not decl.is_abstract and not PythonSourcePathPolicy.is_test_path(Path(decl.file_path))

def _is_visitor_class(decl: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    def _direct(c: CompactIndexedClass) -> bool: return c.simple_name in VISITOR_BASE_NAMES or any((base.rsplit('.', 1)[-1] in VISITOR_BASE_NAMES for base in c.declared_base_names))
    return _direct(decl) or any(((anc_cls := class_index.classes_by_symbol.get(anc)) is not None and _direct(anc_cls) for anc in class_index.ancestor_symbols(decl.symbol)))

def _is_unrooted_concrete_class(decl: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> bool:
    return _is_non_test_concrete_class(decl) and not decl.simple_name.startswith('Test') and not _is_visitor_class(decl, class_index) and not any((base.rsplit('.', 1)[-1] in EXTERNAL_NON_FAMILY_BASES for base in decl.declared_base_names)) and not any((anc in class_index.classes_by_symbol for anc in class_index.ancestor_symbols(decl.symbol))) and not class_index.descendant_symbols(decl.symbol)

def _method_line_for_class(decl: CompactIndexedClass, method_name: str) -> int: return next((member.line for member in decl.callable_member_declarations if member.name == method_name), decl.line)

@ScanCache.cached
def _repeated_sibling_methods_cache() -> dict[tuple[int, str, int], tuple[CompactClassFamilyIndex, tuple[tuple[str, int, str], ...]]]: return {}

@ScanCache.cached
def _unrooted_peers_by_suffix_cache() -> dict[int, tuple[CompactClassFamilyIndex, dict[str, tuple[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]], ...]], dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]]]]: return {}

def _unrooted_peers_index(class_index: CompactClassFamilyIndex) -> tuple[dict[str, tuple[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]], ...]], dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]]]:
    if (cached := (cache := _unrooted_peers_by_suffix_cache()).get((key := id(class_index)))) is not None and cached[0] is class_index: return (cached[1], cached[2])
    grouped: dict[str, list[tuple[CompactIndexedClass, dict[str, CompactCallableMemberDeclaration]]]] = defaultdict(list)
    by_sym: dict[str, tuple[str, dict[str, CompactCallableMemberDeclaration]]] = {}
    for sym, decl in sorted(class_index.classes_by_symbol.items()):
        if (suffix := trailing_role_suffix(decl.simple_name)) is None or not _is_unrooted_concrete_class(decl, class_index) or len((callables := {m.name: m for m in decl.callable_member_declarations if is_non_dunder_method(m.name)})) < _MIN_SHARED_UNROOTED_METHODS: continue
        grouped[suffix].append((decl, callables))
        by_sym[sym] = (suffix, callables)
    by_suffix = {suffix: tuple(entries) for suffix, entries in grouped.items()}
    cache[key] = (class_index, by_suffix, by_sym)
    return (by_suffix, by_sym)

def repeated_sibling_methods_for_base(base_symbol: str, class_index: CompactClassFamilyIndex, *, min_siblings: int=2) -> tuple[tuple[str, int, str], ...]:
    if (cached := (cache := _repeated_sibling_methods_cache()).get((cache_key := (id(class_index), base_symbol, min_siblings)))) is not None and cached[0] is class_index: return cached[1]
    if (base_cls := class_index.classes_by_symbol.get(base_symbol)) is None: return ()
    if len((desc_syms := [sym for sym in class_index.descendant_symbols(base_symbol) if sym in class_index.classes_by_symbol and _is_non_test_concrete_class(class_index.classes_by_symbol[sym])])) < min_siblings:
        cache[cache_key] = (class_index, ())
        return ()
    by_method: dict[str, list[str]] = defaultdict(list)
    for sym in desc_syms:
        for method_name in class_index.classes_by_symbol[sym].method_names:
            if is_non_dunder_method(method_name): by_method[method_name].append(sym)
    ancs = [base_cls, *(c for anc in class_index.ancestor_symbols(base_symbol) if (c := class_index.classes_by_symbol.get(anc)) is not None)]
    ancestor_abstract = {m for c in ancs for m in c.abstract_method_names}
    ancestor_declared = {m for c in ancs for m in c.method_names}
    unscanned = CompactRepositoryPublicExposureIndex(())
    ext_members_cache: dict[str, InstalledAncestry | None] = {}
    rows = [(method_name, len(subs), 'abstract' if method_name in ancestor_abstract else 'override' if method_name in ancestor_declared else 'external' if _method_owned_by_external_ancestor(subs, method_name, class_index, ext_members_cache=ext_members_cache, unscanned=unscanned) else 'unhooked') for method_name, subs in by_method.items() if len(subs) >= min_siblings]
    result = tuple(sorted(rows, key=lambda item: (-item[1], item[0])))
    cache[cache_key] = (class_index, result)
    return result

def find_parallel_unrooted_peers(target: CompactIndexedClass, class_index: CompactClassFamilyIndex) -> tuple[tuple[CompactIndexedClass, tuple[str, ...]], ...]:
    by_suffix, by_sym = _unrooted_peers_index(class_index)
    if (entry := by_sym.get(target.symbol)) is None or len((bucket := by_suffix.get(entry[0], ()))) < 2: return ()
    target_callables = entry[1]
    target_keys = target_callables.keys()
    return tuple(((other, shared) for other, other_callables in bucket if other.symbol != target.symbol and other.module_name != target.module_name and len((overlap := (target_keys & other_callables.keys()))) >= _MIN_SHARED_UNROOTED_METHODS and len((shared := tuple(sorted((name for name in overlap if target_callables[name].signature_compatible_with(other_callables[name])))))) >= _MIN_SHARED_UNROOTED_METHODS))

@dataclass(frozen=True)
class SiblingMethodDuplicationCandidate:
    subclass: CompactIndexedClass
    base: CompactIndexedClass
    method_name: str
    method_line: int
    sibling_count: int
    peer_subclasses: tuple[CompactIndexedClass, ...]
    def summary(self) -> str:
        return f"`{self.subclass.qualname}.{self.method_name}` is one of {self.sibling_count} concrete subclasses of `{self.base.qualname}` independently defining `{self.method_name}` (peers: {', '.join((f'`{peer.simple_name}`' for peer in self.peer_subclasses[:4]))}{(f' (+{len(self.peer_subclasses) - 4} more)' if len(self.peer_subclasses) > 4 else '')}) while neither `{self.base.simple_name}` nor any ancestor declares it — lift the shared template/contract onto `{self.base.simple_name}` instead of restating it on each leaf (Paper1 Thm 4.6, Thm 4.7; IMPL-12)."
    @property
    def evidence(self) -> tuple[SourceLocation, ...]:
        return (SourceLocation(self.subclass.file_path, self.method_line, f'{self.subclass.qualname}.{self.method_name}'), SourceLocation(self.base.file_path, self.base.line, self.base.qualname), *(SourceLocation(peer.file_path, _method_line_for_class(peer, self.method_name), f'{peer.qualname}.{self.method_name}') for peer in self.peer_subclasses[:3]))

def _method_declared_on_any_ancestor(sub_symbols: Sequence[str], method_name: str, class_index: CompactClassFamilyIndex) -> bool:
    return any(((anc_cls := class_index.classes_by_symbol.get(anc)) is not None and (method_name in anc_cls.method_names or method_name in anc_cls.abstract_method_names) for sym in sub_symbols for anc in class_index.ancestor_symbols(sym)))

def _collect_sibling_method_duplication_candidates(class_index: CompactClassFamilyIndex, *, focused_symbols: frozenset[str] | None=None) -> tuple[SiblingMethodDuplicationCandidate, ...]:
    classes = class_index.classes_by_symbol
    if focused_symbols is not None:
        if not focused_symbols: return ()
        seed_bases = set(focused_symbols) | {anc for sym in focused_symbols for anc in class_index.ancestor_symbols(sym) if anc in classes}
        if not (touching_bases := {b for b in seed_bases if b in classes and len(class_index.descendant_symbols(b)) >= _MIN_SIBLING_METHOD_COUNT}): return ()
        seen_subs = {sub for b in touching_bases for sub in class_index.descendant_symbols(b)}
        candidate_bases = sorted(touching_bases | {anc for sub in seen_subs for anc in class_index.ancestor_symbols(sub) if anc in classes and len(class_index.descendant_symbols(anc)) >= _MIN_SIBLING_METHOD_COUNT})
    else: candidate_bases = sorted(classes)
    best_group_by_sub_method: dict[tuple[str, str], tuple[int, str, CompactIndexedClass, tuple[CompactIndexedClass, ...]]] = {}
    unscanned = CompactRepositoryPublicExposureIndex(())
    ext_members_cache: dict[str, InstalledAncestry | None] = {}
    concrete_cache: dict[str, bool] = {}
    def _is_concrete(sym: str) -> bool:
        if (cached := concrete_cache.get(sym)) is not None: return cached
        val = (cls_decl := classes.get(sym)) is not None and _is_non_test_concrete_class(cls_decl)
        concrete_cache[sym] = val
        return val
    for base_sym in candidate_bases:
        if len((raw_desc := class_index.descendant_symbols(base_sym))) < _MIN_SIBLING_METHOD_COUNT or PythonSourcePathPolicy.is_test_path(Path((base_cls := classes[base_sym]).file_path)) or _is_visitor_class(base_cls, class_index) or len((desc_syms := sorted((sym for sym in raw_desc if _is_concrete(sym))))) < _MIN_SIBLING_METHOD_COUNT: continue
        by_method: dict[str, list[str]] = defaultdict(list)
        for sym in desc_syms:
            for method_name in classes[sym].method_names:
                if is_non_dunder_method(method_name) and method_name not in GENERIC_CONSTRUCTOR_METHOD_NAMES: by_method[method_name].append(sym)
        for method_name, sub_syms in sorted(by_method.items()):
            if len(sub_syms) < _MIN_SIBLING_METHOD_COUNT or method_name in base_cls.method_names or method_name in base_cls.abstract_method_names or any((all((other == sym or other in class_index.ancestor_symbols(sym) for sym in sub_syms)) for other in raw_desc if other != base_sym)) or _method_declared_on_any_ancestor(sub_syms, method_name, class_index) or _method_owned_by_external_ancestor(sub_syms, method_name, class_index, ext_members_cache=ext_members_cache, unscanned=unscanned): continue
            sub_classes = tuple((classes[sym] for sym in sub_syms))
            specificity = (len(desc_syms), base_sym)
            for sub_cls in sub_classes:
                if (existing := best_group_by_sub_method.get((key := (sub_cls.symbol, method_name)))) is None or specificity < (existing[0], existing[1]): best_group_by_sub_method[key] = (specificity[0], specificity[1], base_cls, sub_classes)
    return tuple((SiblingMethodDuplicationCandidate(subclass=(sub_cls := classes[sub_sym]), base=base_cls, method_name=method_name, method_line=_method_line_for_class(sub_cls, method_name), sibling_count=len(all_subs), peer_subclasses=tuple((p for p in all_subs if p.symbol != sub_sym))) for (sub_sym, method_name), (_n, _b, base_cls, all_subs) in sorted(best_group_by_sub_method.items())))

class SiblingMethodDuplicationDetector(CompactClassRepositoryCandidateDetector[SiblingMethodDuplicationCandidate]):
    finding_spec = finding_spec_template(PatternId.SIBLING_METHOD_DUPLICATION, 'Sibling subclasses independently repeat an unhooked method', 'Three or more concrete subclasses of a shared base independently define the same method name that no ancestor declares, restating a shared template or contract on every leaf instead of lifting it onto the base (Paper1 Thm 4.6, Thm 4.7; IMPL-12).', 'lift the shared method template or contract onto the common base class', 'three or more concrete subclasses of a shared base defining the same unhooked method', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.METHOD_ROLE, ObservationTag.MRO_HIERARCHY))
    finding_renderer = CandidateFindingRenderer(summary=lambda candidate: candidate.summary(), evidence=lambda candidate: candidate.evidence)
    supports_focused_report_scope = True
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_paths := frozenset((module.file_path for module in modules if includes_path(module.path)))): return []
        class_index = CompactClassFamilyIndex.from_modules(modules.modules)
        return [] if not (focused_symbols := frozenset((sym for sym, cls_decl in class_index.classes_by_symbol.items() if cls_decl.file_path in target_paths))) else [self._finding_for_candidate(candidate) for candidate in _collect_sibling_method_duplication_candidates(class_index, focused_symbols=focused_symbols) if any((loc.file_path in target_paths for loc in candidate.evidence))]
    def _candidates_from_compact_context(self, context: CompactClassRepositoryContext, config: DetectorConfig) -> Sequence[SiblingMethodDuplicationCandidate]: return _collect_sibling_method_duplication_candidates(context.class_index, focused_symbols=context.focused_class_symbols)

def _is_bounded_byte_cache_class(class_node: ast.ClassDef) -> bool:
    has_table = has_byte_counter = has_byte_cap = False
    def _classify(attr_name: str, value_text: str) -> None:
        nonlocal has_table, has_byte_counter, has_byte_cap
        lower = attr_name.lower()
        if any((tok in lower for tok in _BOUNDED_TABLE_ATTR_TOKENS)) and any((m in value_text for m in ('OrderedDict', '{}', 'dict'))): has_table = True
        if 'bytes' in lower:
            if any((tok in lower for tok in _BYTE_CAP_TOKENS)): has_byte_cap = True
            else: has_byte_counter = True
    def _self_attr(expr: ast.expr) -> str:
        return expr.attr if isinstance(expr, ast.Attribute) and (chain := ExpressionReference.decoded(expr).attribute_chain) and chain[0] == 'self' else ''
    def _walk(node: ast.AST) -> None:
        if isinstance(node, ast.ClassDef): return
        if isinstance(node, ast.Assign):
            vtxt = ast.unparse(node.value)
            for t in node.targets:
                if (aname := _self_attr(t)): _classify(aname, vtxt)
        elif isinstance(node, ast.AnnAssign):
            if (aname := _self_attr(node.target) or (ExpressionReference.decoded(node.target).terminal_name or '')):
                _classify(aname, f"{ast.unparse(node.annotation)} {' '.join((ast.unparse(val) for val in optional_values(node)))}")
        visit_children(node, _walk)
    for stmt in class_node.body: _walk(stmt)
    return has_table and has_byte_counter and has_byte_cap

def _bounded_byte_cache_state_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'bytes' not in parsed_module.source.lower():
        return

    def _walk(node: ast.AST, prefix: list[str]) -> Iterator[RestatingSite]:
        if isinstance(node, ast.ClassDef):
            prefix.append(node.name)
            qualname = '.'.join(prefix)
            if _is_bounded_byte_cache_class(node):
                yield RestatingSite(file_path=parsed_module.file_path, lineno=node.lineno, symbol=qualname, group=f'{parsed_module.module_name}.{qualname}', detail=('bounded_byte_cache',))
            for child in node.body:
                yield from _walk(child, prefix)
            prefix.pop()
        else:
            for child in ast.iter_child_nodes(node):
                yield from _walk(child, prefix)
    for root in parsed_module.module.body:
        yield from _walk(root, [])
BoundedByteCacheStateSiteFamily = site_family('BoundedByteCacheStateSiteFamily', _bounded_byte_cache_state_site_family_sites, focused_report_local_only=False)

class ParallelUnrootedFamilyDetector(CompactClassIndexMultiProjectionDetector, IssueDetector):
    module_projection_families = (CompactModuleClassProjectionFamily, BoundedByteCacheStateSiteFamily)
    supports_focused_report_scope = True
    @classmethod
    def focused_context_modules_by_family(cls, scope_context: FocusedCompactScopeContext) -> dict[type[CollectedFamily], frozenset[str] | None]:
        class_index = scope_context.class_index
        if not any((decl.file_path in scope_context.target_file_paths and _is_unrooted_concrete_class(decl, class_index) for decl in class_index.classes_by_symbol.values())): return {}
        if not any((item.sites for item in scope_context.target_items_by_family.get(BoundedByteCacheStateSiteFamily, ()) if isinstance(item, RestatingSiteModule))): return {BoundedByteCacheStateSiteFamily: frozenset()}
        return {BoundedByteCacheStateSiteFamily: frozenset((mod_name for mod_name, src in scope_context.sources_by_mod.items() if 'bytes' in src.lower()))}
    finding_spec = finding_spec_template(PatternId.PARALLEL_UNROOTED_FAMILY, 'Parallel unrooted MRO-1 classes repeat a role suffix or bounded-byte cache state', 'Multiple concrete MRO-1 classes across separate modules independently implement the same domain role methods or bounded-byte cache state without inheriting a shared base class, duplicating lifecycle and policy across standalone owners (Paper1 Thm 4.6; IMPL-12).', 'extract one shared base class owning the common lifecycle or cache policy and inherit it', 'concrete MRO-1 classes across separate modules sharing a role suffix and methods or bounded-byte cache state', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.NOMINAL_IDENTITY), (ObservationTag.MRO_HIERARCHY, ObservationTag.METHOD_ROLE))
    def _findings_from_compact_projection_groups_context(self, projection_groups: CompactProjectionGroups, context: object, config: DetectorConfig) -> list[RefactorFinding]:
        class_index = CompactClassFamilyIndex.require(context)
        unrooted_bounded = [class_index.classes_by_symbol[sym] for sym in sorted(frozenset((site.group for mp in BoundedByteCacheStateSiteFamily.modules_in(projection_groups) for site in mp.sites))) if sym in class_index.classes_by_symbol and _is_unrooted_concrete_class(class_index.classes_by_symbol[sym], class_index)]
        bounded_peer_map = {cls.symbol: peers for cls in unrooted_bounded if len({c.module_name for c in unrooted_bounded}) >= 2 and (peers := tuple((other for other in unrooted_bounded if other.symbol != cls.symbol and other.module_name != cls.module_name)))}
        findings: list[RefactorFinding] = []
        for sym, decl in sorted(class_index.classes_by_symbol.items()):
            if (bounded_peers := bounded_peer_map.get(sym, ())):
                findings.append(self.build_finding(f"`{decl.qualname}` (MRO length 1) implements a standalone bounded-byte cache state shape (table + byte counter + byte cap) alongside unrooted peer(s) {', '.join((f'`{p.qualname}`' for p in bounded_peers[:4]))} — extract one shared bounded-cache base class and inherit it (Paper1 Thm 4.6; IMPL-12).", (SourceLocation(decl.file_path, decl.line, decl.qualname), *(SourceLocation(p.file_path, p.line, p.qualname) for p in bounded_peers[:3]))))
            elif (suffix_peers := find_parallel_unrooted_peers(decl, class_index)):
                suffix = trailing_role_suffix(decl.simple_name) or ''
                findings.append(self.build_finding(f"`{decl.qualname}` (MRO length 1, `*{suffix}`) repeats shared methods beside unrooted peer(s) {', '.join((f'`{peer.qualname}` ({", ".join(shared[:3])})' for peer, shared in suffix_peers[:3]))} with no shared base class — factor a shared `{suffix}` base and inherit it (Paper1 Thm 4.6; IMPL-12).", (SourceLocation(decl.file_path, decl.line, decl.qualname), *(SourceLocation(peer.file_path, peer.line, peer.qualname) for peer, _ in suffix_peers[:3]))))
        return findings

def _oom_handler_body_has_guard_and_backoff(body: Sequence[ast.stmt], func_name: str) -> tuple[bool, bool]:
    has_oom_guard = has_backoff = False
    for stmt in body:
        for node in ast.walk(stmt):
            match node:
                case ast.Call(func=func):
                    if (terminal := (ExpressionReference.decoded(func).terminal_name or '')) in _OOM_GUARD_ATTRS: has_oom_guard = True
                    if terminal in _OOM_BACKOFF_CALLS or (func_name and terminal == func_name): has_backoff = True
                case ast.BinOp(op=op, right=ast.Constant(value=val)) if not isinstance(val, bool) and (expected := _HALVING_RHS_BY_OP.get(type(op))) is not None and val == expected: has_backoff = True
                case ast.Constant(value='out of memory'): has_oom_guard = True
    return (has_oom_guard, has_backoff)

def _oom_retry_loop_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or not any((tok in parsed_module.source for tok in ('OutOfMemoryError', 'DeviceAllocationFailure', 'is_cuda_oom', 'empty_cache'))):
        return
    for definition in scoped_definitions(parsed_module):
        if definition.node.name.startswith('test_'):
            continue
        hits: list[tuple[ast.ExceptHandler, str]] = []

        def _walk(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return
            if isinstance(node, ast.ExceptHandler):
                type_is_oom = bool(node.type) and any((tok in ast.unparse(node.type) for tok in _OOM_EXCEPTION_TOKENS))
                has_guard, has_backoff = _oom_handler_body_has_guard_and_backoff(node.body, definition.node.name)
                if (type_is_oom or has_guard) and has_backoff:
                    hits.append((node, ast.unparse(node.type) if node.type else 'Exception'))
            visit_children(node, _walk)
        for stmt in definition.node.body:
            _walk(stmt)
        if hits:
            yield RestatingSite(file_path=parsed_module.file_path, lineno=hits[0][0].lineno, symbol=definition.qualname, group=parsed_module.module_name, detail=(hits[0][1],))
OomRetryLoopSiteFamily = site_family('OomRetryLoopSiteFamily', _oom_retry_loop_site_family_sites, focused_report_local_only=False, presence_only=True)

class RepeatedOomRetryLoopDetector(CompactProjectionCandidateDetector[RestatingSiteModule, tuple[RestatingSite, tuple[RestatingSite, ...], int]]):
    module_projection_family = OomRetryLoopSiteFamily
    supports_focused_report_scope = True
    finding_spec = finding_spec_template(PatternId.REPEATED_OOM_RETRY_LOOP, 'Repeated hand-rolled OOM backoff / retry handler', 'Multiple modules independently write `except` OOM backoff loops (`empty_cache`, batch halving, or recursive split) instead of reusing one shared OOM-backoff batcher or stage capability (IMPL-12 / IMPL-13).', 'inherit or call one shared OOM-backoff batcher/capability instead of hand-rolling retry loops', 'two or more modules containing hand-rolled OOM `except` backoff/retry handlers', (CapabilityTag.SHARED_ALGORITHM_AUTHORITY, CapabilityTag.FAIL_LOUD_CONTRACTS), (ObservationTag.DATAFLOW_ROOT, ObservationTag.PARTIAL_VIEW))
    finding_renderer = CandidateFindingRenderer(
        summary=lambda c: f"`{c[0].symbol}` hand-rolls an `except {(c[0].detail[0] if c[0].detail else 'OOM')}` OOM backoff/retry handler duplicated across {c[2]} modules (peers: {', '.join((f'`{p.symbol}`' for p in c[1][:4]))}{(f' (+{len(c[1]) - 4} more)' if len(c[1]) > 4 else '')}) — factor one shared OOM-backoff batcher or stage capability instead of repeating halving/retry loops per stage (IMPL-12 / IMPL-13).",
        evidence=lambda c: (SourceLocation(c[0].file_path, c[0].lineno, c[0].symbol), *(SourceLocation(p.file_path, p.lineno, p.symbol) for p in c[1][:3])),
    )
    def detect_focused_report_scope(self, modules: ParsedModuleSet, config: DetectorConfig, includes_path: Callable[[Path], bool]) -> list[RefactorFinding]:
        if not (target_modules := tuple((m for m in modules if includes_path(m.path)))): return []
        target_paths = frozenset((m.file_path for m in target_modules))
        return [] if not any((item.sites for m in target_modules for item in collect_family_items(m, OomRetryLoopSiteFamily))) else [self._finding_for_candidate(c) for c in self._candidates_from_compact_projections(tuple((item for m in modules for item in collect_family_items(m, OomRetryLoopSiteFamily))), config) if any((loc.file_path in target_paths for loc in self.finding_renderer.evidence(c)))]
    def _candidates_from_compact_projections(self, projections: Sequence[RestatingSiteModule], config: DetectorConfig) -> Sequence[tuple[RestatingSite, tuple[RestatingSite, ...], int]]:
        all_sites = sorted_tuple((site for mp in projections for site in mp.sites), key=lambda site: (site.file_path, site.lineno, site.symbol))
        return () if len((module_names := {site.group for site in all_sites})) < _MIN_OOM_RETRY_MODULES else tuple(((site, tuple((o for o in all_sites if (o.file_path, o.lineno, o.symbol) != (site.file_path, site.lineno, site.symbol))), len(module_names)) for site in all_sites))

def _zero_arg_attr_call(node: ast.AST) -> tuple[str, str]:
    match node:
        case ast.Call(func=ast.Attribute(value=recv, attr=attr), args=[], keywords=[]): return (ast.unparse(recv), attr)
        case _: return ('', '')

def _manual_tensor_nbytes_site_family_sites(parsed_module: ParsedModule) -> Iterator[RestatingSite]:
    if is_test_module_path(parsed_module.file_path) or 'numel' not in (source := parsed_module.source) or 'element_size' not in source:
        return
    for definition in scoped_definitions(parsed_module):
        hits: list[tuple[ast.BinOp, str]] = []

        def _walk(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
                lr, la = _zero_arg_attr_call(node.left)
                rr, ra = _zero_arg_attr_call(node.right)
                if lr and lr == rr and ({la, ra} == {'numel', 'element_size'}):
                    hits.append((node, lr))
            visit_children(node, _walk)
        for stmt in definition.node.body:
            _walk(stmt)
        for binop_node, receiver_text in hits:
            yield restating_site(parsed_module, binop_node, definition.qualname, definition.node.name, (receiver_text,))
ManualTensorNbytesSiteFamily = site_family('ManualTensorNbytesSiteFamily', _manual_tensor_nbytes_site_family_sites)

class ManualTensorNbytesDetector(SingleFamilyRestatedFactDetector):
    module_projection_family = ManualTensorNbytesSiteFamily
    restated = RestatedFact(fact="Multiplying `<tensor>.numel() * <tensor>.element_size()` restates PyTorch's built-in `<tensor>.nbytes` property by hand (IMPL-12 / BOUND-2).", owner='Tensor byte size belongs to `Tensor.nbytes`.', factoring='Replace `<tensor>.numel() * <tensor>.element_size()` with `<tensor>.nbytes`.')
    finding_spec = restated.spec(PatternId.MANUAL_TENSOR_NBYTES, 'Manual `numel() * element_size()` restates `Tensor.nbytes`', "use PyTorch's built-in `<tensor>.nbytes` property", 'multiplication of `.numel()` and `.element_size()` on the same tensor receiver', (CapabilityTag.PROVENANCE, CapabilityTag.SHARED_ALGORITHM_AUTHORITY), (ObservationTag.PARTIAL_VIEW,))
    def describe(self, sites: Sequence[RestatingSite], context: None) -> str:
        receiver = sites[0].detail[0] if sites[0].detail else 'tensor'
        return f'`{sites[0].symbol}` computes `{receiver}.numel() * {receiver}.element_size()` by hand — use `{receiver}.nbytes` directly (IMPL-12 / BOUND-2).'

__all__ = ['BoundedByteCacheStateSiteFamily', 'ManualTensorNbytesDetector', 'ManualTensorNbytesSiteFamily', 'OomRetryLoopSiteFamily', 'ParallelUnrootedFamilyDetector', 'RepeatedOomRetryLoopDetector', 'SiblingMethodDuplicationCandidate', 'SiblingMethodDuplicationDetector', 'external_base_qualified_names', 'find_parallel_unrooted_peers', 'repeated_sibling_methods_for_base']
