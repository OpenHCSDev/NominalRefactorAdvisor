from __future__ import annotations
from collections.abc import Mapping, Iterable, Sequence
from nominal_refactor_advisor.stratum_contract import StratumGraph
import ast
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _bare_name_id, _is_property_decorator
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph
from abc import ABC
_SEAM_BASE_NAMES = frozenset({'Protocol', 'ABC', 'ABCMeta'})
_SEAM_SUFFIXES = ('Adapter', 'Hook', 'Bridge', 'Port', 'Protocol', 'Proxy', 'Shim', 'Wrapper')

def _package_of_module(mod_name: str, rel_path: str='') -> str:
    return mod_name if rel_path.endswith('/__init__.py') or rel_path == '__init__.py' else mod_name if '.' not in mod_name else mod_name.rsplit('.', 1)[0]

def _graph_maps(graph: SourceModuleImportGraph, repo_root: Path) -> tuple[dict[str, str], dict[str, str], dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    resolved_root = repo_root.resolve()
    root_prefix = resolved_root.as_posix().rstrip('/') + '/'
    root_prefix_len = len(root_prefix)
    mod_to_path: dict[str, str] = {}
    path_to_mod: dict[str, str] = {}
    for sf in graph.source_index.files:
        if (raw := sf.file_path).startswith(root_prefix) and '..' not in raw:
            rel = raw[root_prefix_len:]
        else:
            p = Path(raw)
            try:
                rel = p.resolve().relative_to(resolved_root).as_posix()
            except ValueError:
                rel = raw
        mod_to_path[sf.module_name] = rel
        path_to_mod[rel] = sf.module_name
    fwd = graph.import_edges_by_module
    rev_sets: dict[str, set[str]] = {m: set() for m in mod_to_path}
    for src, targets in fwd.items():
        for dst in targets:
            if dst != src and dst in rev_sets:
                rev_sets[dst].add(src)
    return (mod_to_path, path_to_mod, fwd, {m: frozenset(callers) for m, callers in rev_sets.items()})

@dataclass(frozen=True)
class CoRelocationCluster(ABC):
    source_package: str
    target_package: str
    moved_count: int
    sibling_paths: tuple[str, ...]
    total_cluster_size: int

    def headline(self):
        return f'Moved {self.moved_count} module(s) to `{self.target_package}/`, leaving {len(self.sibling_paths)} closed sibling(s) in `{self.source_package}/` that depend on `{self.target_package}/` with 0 remaining external/lower callers — relocate the whole {self.total_cluster_size}-module cluster.'

def compute_co_relocation_clusters(*, head_import_graph: SourceModuleImportGraph, base_import_graph: SourceModuleImportGraph, repo_root: Path, changed_files: Sequence[str]) -> tuple[CoRelocationCluster, ...]:
    head_m2p, head_p2m, head_fwd, head_rev = _graph_maps(head_import_graph, repo_root)
    base_m2p, _base_p2m, base_fwd, _base_rev = _graph_maps(base_import_graph, repo_root)
    removed_mods = frozenset(base_m2p) - frozenset(head_m2p)
    moved_into_pkg: dict[str, int] = defaultdict(int)
    for m in frozenset(head_m2p) - frozenset(base_m2p):
        if not (head_m2p[m].endswith('/__init__.py') or head_m2p[m] == '__init__.py'):
            moved_into_pkg[_package_of_module(m, head_m2p[m])] += 1
    pair_sources: set[tuple[str, str]] = set()
    removed_pkgs = {_package_of_module(m, base_m2p[m]) for m in removed_mods if not (base_m2p[m].endswith('/__init__.py') or base_m2p[m] == '__init__.py')}
    for dst_pkg in moved_into_pkg:
        pair_sources.update(((src_pkg, dst_pkg) for src_pkg in removed_pkgs if src_pkg != dst_pkg))
        pair_sources.update(((src_pkg, dst_pkg) for m, deps in head_fwd.items() if (src_pkg := _package_of_module(m)) != dst_pkg if any((_package_of_module(d) == dst_pkg for d in deps))))
    for rel in frozenset(changed_files):
        if (changed_mod := head_p2m.get(rel)) is None or changed_mod not in base_fwd:
            continue
        src_pkg = _package_of_module(changed_mod, rel)
        pair_sources.update(((src_pkg, dst_pkg) for dep in base_fwd[changed_mod] - head_fwd.get(changed_mod, frozenset()) if (dst_pkg := _package_of_module(dep)) != src_pkg))
    clusters: list[CoRelocationCluster] = []
    for src_pkg, dst_pkg in sorted(pair_sources):
        src_mods = {m for m, rp in head_m2p.items() if not (rp.endswith('/__init__.py') or rp == '__init__.py') and _package_of_module(m, rp) == src_pkg}
        dst_mods = {m for m, rp in head_m2p.items() if _package_of_module(m, rp) == dst_pkg}
        if not src_mods or not dst_mods:
            continue
        reaches_dst: set[str] = {m for m in src_mods if head_fwd.get(m, frozenset()) & dst_mods}
        growing = True
        while growing:
            growing = False
            for m in src_mods - reaches_dst:
                if head_fwd.get(m, frozenset()) & reaches_dst:
                    reaches_dst.add(m)
                    growing = True
        closed = set(reaches_dst)
        pruning = True
        while pruning:
            pruning = False
            allowed_callers = dst_mods | closed
            for m in list(closed):
                if head_rev.get(m, frozenset()) - allowed_callers:
                    closed.remove(m)
                    pruning = True
        if not closed:
            continue
        moved_count = moved_into_pkg.get(dst_pkg, 0)
        sibling_paths = tuple(sorted((head_m2p[m] for m in closed)))
        clusters.append(CoRelocationCluster(source_package=src_pkg, target_package=dst_pkg, moved_count=moved_count, sibling_paths=sibling_paths, total_cluster_size=moved_count + len(sibling_paths)))
    clusters.sort(key=lambda c: (-c.total_cluster_size, -len(c.sibling_paths), c.source_package, c.target_package))
    return tuple(clusters)

def parse_layer_rule(raw: str) -> tuple[str, str]:
    for sep in ('!->', '->!', '!>'):
        if sep in raw:
            left, right = raw.split(sep, 1)
            lower = left.strip()
            upper = right.strip()
            if lower and upper:
                return (lower, upper)
    raise ValueError(f"Invalid layer rule {raw!r}; expected format 'LOWER !-> UPPER' (e.g. 'L1 !-> L3')")

@dataclass(frozen=True)
class LayerHubRank:
    hub_module: str
    file_path: str
    lower_label: str
    upper_label: str
    direct_violation_count: int
    downstream_module_count: int
    collapsed_edges: int
    downstream_packages: tuple[str, ...]
    direct_targets: tuple[str, ...]

    def headline(self):
        return f"""moving `{self.file_path}` collapses {self.collapsed_edges} downstream edge(s){(f" across {', '.join((f'{p}/' for p in self.downstream_packages[:4]))}" if self.downstream_packages else '')} ({self.direct_violation_count} direct {self.lower_label} -> {self.upper_label} import(s))"""

def _matches_any_prefix(module_name: str, prefixes: Sequence[str]) -> bool:
    return any((module_name == pref or module_name.startswith(f'{pref}.') for pref in prefixes))

def compute_layer_hub_ranking(sym_graph: SymbolDependencyGraph, *, lower_prefixes: Sequence[str], upper_prefixes: Sequence[str], lower_label: str, upper_label: str, forbidden_externals: frozenset[str]=frozenset()) -> tuple[LayerHubRank, ...]:
    lower_mods = {m for m in sym_graph.module_paths if _matches_any_prefix(m, lower_prefixes)}
    upper_mods = {m for m in sym_graph.module_paths if _matches_any_prefix(m, upper_prefixes)}
    if not lower_mods:
        return ()
    lower_rev: dict[str, set[str]] = {m: set() for m in lower_mods}
    direct_violations: dict[str, set[str]] = defaultdict(set)
    for src_fqn, edges in sym_graph.outgoing_edges.items():
        if (src_sym := sym_graph.nodes.get(src_fqn)) is None or src_sym.module_name not in lower_mods:
            continue
        src_mod = src_sym.module_name
        for edge in edges:
            if not ((dst_sym := sym_graph.nodes.get(edge.target)) is None or (dst_mod := dst_sym.module_name) == src_mod):
                if dst_mod in upper_mods:
                    direct_violations[src_mod].add(dst_mod)
                elif dst_mod in lower_mods:
                    lower_rev[dst_mod].add(src_mod)
    if forbidden_externals:
        for fqn, ext_set in sym_graph.direct_external_roots.items():
            if not ((sym := sym_graph.nodes.get(fqn)) is None or sym.module_name not in lower_mods):
                for ext in ext_set & forbidden_externals:
                    direct_violations[sym.module_name].add(f'ext:{ext}')
    hubs: list[LayerHubRank] = []
    for hub_mod, targets in direct_violations.items():
        visited: set[str] = set()
        queue: deque[str] = deque(lower_rev.get(hub_mod, ()))
        while queue:
            if (cur := queue.popleft()) in visited or cur == hub_mod:
                continue
            visited.add(cur)
            queue.extend((caller for caller in lower_rev.get(cur, ()) if caller not in visited and caller != hub_mod))
        direct_count = len(targets)
        downstream_pkgs = tuple(sorted({_package_of_module(m).rsplit('.', 1)[-1] for m in visited}))
        hubs.append(LayerHubRank(hub_module=hub_mod, file_path=sym_graph.module_paths.get(hub_mod, hub_mod), lower_label=lower_label, upper_label=upper_label, direct_violation_count=direct_count, downstream_module_count=len(visited), collapsed_edges=direct_count * (1 + len(visited)), downstream_packages=downstream_pkgs, direct_targets=tuple(sorted(targets))))
    hubs.sort(key=lambda h: (-h.collapsed_edges, -h.downstream_module_count, -h.direct_violation_count, h.hub_module))
    return tuple(hubs)

def _expr_kind_probe(_roots: Iterable[ast.AST]):
    is_constant = False
    call_nodes: list[ast.Call] = []
    for _node in _roots:
        match _node:
            case ast.Constant():
                is_constant = True
            case ast.Call():
                call_nodes.append(_node)
    return (call_nodes, is_constant)

def _self_attr_read_probe(_root, receiver_name: str):
    _s_reads_receiver_attr = False

    def _visit(_node):
        nonlocal _s_reads_receiver_attr
        match _node:
            case ast.Attribute() as node:
                if _bare_name_id(node.value) == receiver_name:
                    _s_reads_receiver_attr = True
                    return
                visit_children(node, _visit)
            case _:
                visit_children(_node, _visit)
    for _item in _root:
        _visit(_item)
    return _s_reads_receiver_attr

def _is_owner_state_projection(node: ast.FunctionDef | ast.AsyncFunctionDef, call: ast.Call, *, is_method: bool) -> bool:
    if any((_is_property_decorator(dec) for dec in node.decorator_list)):
        return True
    if not is_method or not (pos_args := (*node.args.posonlyargs, *node.args.args)):
        return False
    if len(pos_args) - 1 + len(node.args.kwonlyargs) == 0 and (not bool(node.args.vararg or node.args.kwarg)):
        return True
    _probe_reads_receiver_attr = _self_attr_read_probe((*call.args, *(kw.value for kw in call.keywords)), pos_args[0].arg)
    return _probe_reads_receiver_attr

def _collect_indirection_seams(tree: ast.Module) -> tuple[set[str], set[str]]:
    class_seams: set[str] = set()
    func_seams: set[str] = set()
    non_fwd: set[str] = set()
    cand_methods: list[tuple[str, str]] = []

    def walk(stmts: Sequence[ast.stmt], cls_name: str | None) -> None:
        for node in stmts:
            if isinstance(node, ast.ClassDef):
                if {ast.unparse(b).split('[', 1)[0].rsplit('.', 1)[-1] for b in node.bases} & _SEAM_BASE_NAMES or node.name.endswith(_SEAM_SUFFIXES):
                    class_seams.add(node.name)
                walk(node.body, node.name)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                non_doc = [s for s in node.body if not (isinstance(s, ast.Expr) and _expr_kind_probe((s.value,))[1])]
                calls = tuple(_expr_kind_probe((non_doc[0].value,))[0]) if len(non_doc) == 1 and isinstance(non_doc[0], ast.Expr) else tuple(_expr_kind_probe(optional_values(non_doc[0]))[0]) if len(non_doc) == 1 and isinstance(non_doc[0], ast.Return) else ()
                is_pass = bool(calls) and (not _is_owner_state_projection(node, calls[0], is_method=cls_name is not None))
                if cls_name is not None:
                    if not is_pass:
                        non_fwd.add(node.name)
                    elif not node.name.startswith('__'):
                        cand_methods.append((cls_name, node.name))
                elif is_pass:
                    func_seams.add(node.name)
            else:
                for ch in ast.iter_child_nodes(node):
                    if isinstance(ch, ast.stmt):
                        walk((ch,), cls_name)
                    elif isinstance(ch, (ast.ExceptHandler, ast.match_case)):
                        walk(ch.body, cls_name)
    walk(tree.body, None)
    return (class_seams, func_seams | {f'{cn}.{mn}' for cn, mn in cand_methods if mn not in non_fwd})

@dataclass(frozen=True)
class SeamGrowthComparison(ABC):
    caller_path: str
    cut_edge_count: int
    cut_targets: tuple[str, ...]
    added_seam_count: int
    added_seam_names: tuple[str, ...]

    def headline(self):
        return f"Cut {self.cut_edge_count} import edge(s) by adding {self.added_seam_count} indirection seam(s) ({', '.join(self.added_seam_names[:4])}{(f' (+{len(self.added_seam_names) - 4} more)' if len(self.added_seam_names) > 4 else '')}); relocating `{self.caller_path}` removes the edge(s) with 0 new seams."

def compute_seam_growth_comparisons(*, head_modules: Iterable[ParsedModule], base_modules: Iterable[ParsedModule], head_import_graph: SourceModuleImportGraph, base_import_graph: SourceModuleImportGraph, repo_root: Path, changed_files: Sequence[str]) -> tuple[SeamGrowthComparison, ...]:
    resolved_root = repo_root.resolve()
    root_prefix = resolved_root.as_posix().rstrip('/') + '/'
    root_prefix_len = len(root_prefix)

    def _mod_rel(mod: ParsedModule) -> str:
        if (resolved_text := mod.resolved_file_path).startswith(root_prefix):
            return resolved_text[root_prefix_len:]
        try:
            return Path(resolved_text).relative_to(resolved_root).as_posix()
        except ValueError:
            return mod.file_path
    _head_m2p, head_p2m, head_fwd, _head_rev = _graph_maps(head_import_graph, repo_root)
    _base_m2p, _base_p2m, base_fwd, _base_rev = _graph_maps(base_import_graph, repo_root)
    head_by_rel = {_mod_rel(m): m for m in head_modules}
    base_by_rel = {_mod_rel(m): m for m in base_modules}
    added_seams_by_file: dict[str, set[str]] = {}
    all_added_class_seams: set[str] = set()
    for rel in changed_files:
        if (head_mod := head_by_rel.get(rel)) is None:
            continue
        head_class_seams, head_func_seams = _collect_indirection_seams(head_mod.module)
        if (base_mod := base_by_rel.get(rel)) is not None:
            base_class_seams, base_func_seams = _collect_indirection_seams(base_mod.module)
        else:
            base_class_seams, base_func_seams = (set(), set())
        if (new_seams := ((new_class_seams := (head_class_seams - base_class_seams)) | head_func_seams - base_func_seams)):
            added_seams_by_file[rel] = new_seams
        all_added_class_seams.update(new_class_seams)
    if not added_seams_by_file:
        return ()
    comparisons: list[SeamGrowthComparison] = []
    for rel in sorted(set(changed_files)):
        if (mod_name := head_p2m.get(rel)) is None or mod_name not in base_fwd:
            continue
        src_pkg = _package_of_module(mod_name)
        if not (cut_deps := sorted((dep for dep in base_fwd[mod_name] - head_fwd.get(mod_name, frozenset()) if not (_base_m2p.get(dep, '').endswith('/__init__.py') or _base_m2p.get(dep, '') == '__init__.py') and _package_of_module(dep, _base_m2p.get(dep, '')) != src_pkg))) or not (local_seams := sorted(added_seams_by_file.get(rel, set()) | all_added_class_seams)):
            continue
        comparisons.append(SeamGrowthComparison(caller_path=rel, cut_edge_count=len(cut_deps), cut_targets=tuple(cut_deps), added_seam_count=len(local_seams), added_seam_names=tuple(local_seams)))
    comparisons.sort(key=lambda c: (-c.added_seam_count, -c.cut_edge_count, c.caller_path))
    return tuple(comparisons)

def _extract_finding_classes(finding: RefactorFinding) -> frozenset[str]:
    classes: set[str] = set()
    for loc in finding.evidence:
        if (sym := loc.symbol.strip()):
            for part in sym.split('.'):
                if part and part[0].isupper():
                    classes.add(part)
    return frozenset(classes)


def _extract_finding_callable_symbols(finding: RefactorFinding) -> frozenset[str]:
    funcs: set[str] = set()
    for loc in finding.evidence:
        if (sym := loc.symbol.strip()) and sym != '<module>':
            if not any(part and part[0].isupper() for part in sym.split('.')):
                funcs.add(sym)
    return frozenset(funcs)


_ROOT_HUB_DESCENDANT_CAP: int = 16


def _exceeds_descendant_cap(
    symbol: str,
    children_by: dict[str, tuple[str, ...]],
    cap: int = _ROOT_HUB_DESCENDANT_CAP,
) -> bool:
    seen: set[str] = set()
    stack: list[str] = list(children_by.get(symbol, ()))
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        if len(seen) > cap:
            return True
        stack.extend(children_by.get(cur, ()))
    return False


def _is_framework_root_hub(
    class_index: CompactClassFamilyIndex,
    symbol: str,
    direct_parents_by: dict[str, list[str]],
    children_by: dict[str, tuple[str, ...]],
) -> bool:
    cls_info = class_index.class_for(symbol)
    if cls_info is None:
        return True
    if _exceeds_descendant_cap(symbol, children_by):
        return True
    in_repo_parents = [anc for anc in direct_parents_by.get(symbol, ()) if class_index.class_for(anc) is not None]
    if in_repo_parents:
        return False
    return (
        cls_info.is_registration_authority
        or bool(cls_info.metaclass_names)
        or cls_info.declares_autoregister_meta
    )


def _hierarchy_component_names(class_index: CompactClassFamilyIndex, seed_class_names: Iterable[str]) -> frozenset[str]:
    seed_symbols: frozenset[str] = frozenset(
        _item for name in seed_class_names for _item in class_index.symbols_by_simple_name.get(name, ())
    )
    children_by = class_index.children_by_symbol
    direct_parents_by: dict[str, list[str]] = defaultdict(list)
    for parent_sym, child_syms in children_by.items():
        for child_sym in child_syms:
            direct_parents_by[child_sym].append(parent_sym)
    visited_syms: set[str] = set()
    queue: deque[str] = deque(seed_symbols)
    names: set[str] = {
        name for name in seed_class_names
        if not any(
            _is_framework_root_hub(class_index, sym, direct_parents_by, children_by)
            for sym in class_index.symbols_by_simple_name.get(name, ())
        )
    }
    while queue:
        if (cur := queue.popleft()) in visited_syms:
            continue
        is_hub = _is_framework_root_hub(class_index, cur, direct_parents_by, children_by)
        if is_hub:
            if cur in seed_symbols and (cls_info := class_index.class_for(cur)) is not None:
                names.add(cls_info.qualified_name.rsplit('.', 1)[-1])
            continue
        visited_syms.add(cur)
        for parent in direct_parents_by.get(cur, ()):
            if parent not in visited_syms:
                queue.append(parent)
        for child in children_by.get(cur, ()):
            if child not in visited_syms:
                queue.append(child)
    names.update((cls_info.qualified_name.rsplit('.', 1)[-1] for sym in visited_syms if (cls_info := class_index.class_for(sym)) is not None))
    return frozenset(names)


def partition_partial_class_survivors(*, unchanged_findings: Sequence[RefactorFinding], gone_findings: Sequence[RefactorFinding], changed_file_set: frozenset[str], import_only_changed_files: frozenset[str], head_import_graph: SourceModuleImportGraph, head_class_index: CompactClassFamilyIndex, repo_root: Path) -> tuple[tuple[RefactorFinding, ...], int]:
    if not gone_findings:
        return ((), 0)
    head_m2p, head_p2m, head_fwd, head_rev = _graph_maps(head_import_graph, repo_root)

    def _is_specific_relation_context(ctx: str) -> bool:
        return bool((stripped := ctx.strip())) and len(stripped.split()) <= 2

    gone_by_detector: dict[str, list[RefactorFinding]] = defaultdict(list)
    for f in gone_findings:
        if f.detector_id.endswith('_lead'):
            continue
        primary = f.evidence[:1] if f.pattern_id is PatternId.RESTATED_IDENTITY and f.evidence else f.evidence
        if primary and any(loc.file_path not in head_p2m and not (repo_root / loc.file_path).exists() for loc in primary):
            continue
        gone_by_detector[f.detector_id].append(f)
    if not gone_by_detector:
        return ((), 0)
    rel_ctx_by_det: dict[str, set[str]] = defaultdict(set)
    class_comp_by_det: dict[str, set[str]] = defaultdict(set)
    func_syms_by_det: dict[str, set[str]] = defaultdict(set)
    module_scope_files_by_det: dict[str, set[str]] = defaultdict(set)
    gone_files_by_det: dict[str, set[str]] = defaultdict(set)
    neighbor_files_by_det: dict[str, set[str]] = defaultdict(set)
    for det_id, items in gone_by_detector.items():
        seed_classes: set[str] = set()
        for f in items:
            if _is_specific_relation_context(f.relation_context):
                rel_ctx_by_det[det_id].add(f.relation_context)
            f_classes = _extract_finding_classes(f)
            f_funcs = _extract_finding_callable_symbols(f)
            seed_classes.update(f_classes)
            func_syms_by_det[det_id].update(f_funcs)
            locs = f.evidence[:1] if f.pattern_id is PatternId.RESTATED_IDENTITY and f.evidence else f.evidence
            if not f_classes and not f_funcs:
                for loc in locs:
                    module_scope_files_by_det[det_id].add(loc.file_path)
            for loc in locs:
                gone_files_by_det[det_id].add(loc.file_path)
                neighbor_files_by_det[det_id].add(loc.file_path)
                if (mod := head_p2m.get(loc.file_path)) is not None:
                    for nb in (*head_fwd.get(mod, ()), *head_rev.get(mod, ())):
                        if (nb_path := head_m2p.get(nb)):
                            neighbor_files_by_det[det_id].add(nb_path)
        if seed_classes:
            class_comp_by_det[det_id].update(_hierarchy_component_names(head_class_index, seed_classes))
    scoped: list[RefactorFinding] = []
    unrelated_count = 0
    for finding in unchanged_findings:
        primary_evidence = finding.evidence[:1] if finding.pattern_id is PatternId.RESTATED_IDENTITY and finding.evidence else finding.evidence
        if (det_id := finding.detector_id) not in gone_by_detector or not any((loc.file_path in changed_file_set and (not (finding.pattern_id is PatternId.DEAD_MODULE and loc.file_path in import_only_changed_files)) for loc in primary_evidence)):
            continue
        if _is_specific_relation_context(finding.relation_context) and finding.relation_context in rel_ctx_by_det[det_id]:
            scoped.append(finding)
            continue
        surv_classes = _extract_finding_classes(finding)
        gone_classes = class_comp_by_det[det_id]
        if surv_classes:
            if surv_classes & gone_classes:
                scoped.append(finding)
            else:
                unrelated_count += 1
            continue
        surv_funcs = _extract_finding_callable_symbols(finding)
        gone_funcs = func_syms_by_det[det_id]
        if surv_funcs:
            if surv_funcs & gone_funcs:
                scoped.append(finding)
            else:
                unrelated_count += 1
            continue
        surv_files = {loc.file_path for loc in primary_evidence}
        if surv_files & module_scope_files_by_det[det_id]:
            scoped.append(finding)
            continue
        has_symbol_scope = bool(gone_classes or gone_funcs)
        if not has_symbol_scope and (surv_files & neighbor_files_by_det[det_id]):
            scoped.append(finding)
        else:
            unrelated_count += 1
    return (tuple(scoped), unrelated_count)

@dataclass(frozen=True)
class LayerImportEdge:
    source_module: str
    target_module: str
    via_path: tuple[str, ...]

    def render_edge_line(self):
        return f'{self.source_module} -> {self.target_module}' if len(self.via_path) <= 2 else ' -> '.join(self.via_path)

def _reverse_adjacency(upstream: Mapping[str, Sequence[str] | frozenset[str]]) -> dict[str, list[str]]:
    rev: dict[str, list[str]] = {mod: [] for mod in upstream}
    for src, targets in upstream.items():
        for dst in targets:
            if dst != src:
                rev.setdefault(dst, []).append(src)
    return rev

def _reverse_reachable(rev: Mapping[str, Sequence[str]], seeds: Iterable[str], *, blocked: frozenset[str]=frozenset()) -> set[str]:
    visited: set[str] = set()
    queue: deque[str] = deque()
    for seed in seeds:
        if seed not in blocked and seed not in visited:
            visited.add(seed)
            queue.append(seed)
    while queue:
        for caller in rev.get(queue.popleft(), ()):
            if caller not in blocked and caller not in visited:
                visited.add(caller)
                queue.append(caller)
    return visited

def compute_layer_import_edges(upstream: Mapping[str, Sequence[str] | frozenset[str]], *, from_prefixes: Sequence[str], to_prefixes: Sequence[str], transitive: bool=False) -> tuple[LayerImportEdge, ...]:
    all_modules = sorted(upstream.keys())
    to_nodes = {m for m in all_modules if _matches_any_prefix(m, to_prefixes)}
    from_nodes = [m for m in all_modules if _matches_any_prefix(m, from_prefixes) and m not in to_nodes]
    edges: list[LayerImportEdge] = []
    if not transitive:
        for src in from_nodes:
            edges.extend((LayerImportEdge(source_module=src, target_module=dst, via_path=(src, dst)) for dst in sorted(upstream.get(src, ())) if dst in to_nodes))
        return tuple(edges)
    for src in from_nodes:
        parent: dict[str, str | None] = {src: None}
        queue: deque[str] = deque([src])
        found_target: str | None = None
        while queue:
            cur = queue.popleft()
            for nxt in sorted(upstream.get(cur, ())):
                if nxt in parent:
                    continue
                parent[nxt] = cur
                if nxt in to_nodes:
                    found_target = nxt
                    break
                queue.append(nxt)
            if found_target is not None:
                break
        if found_target is not None:
            path: list[str] = []
            cursor: str | None = found_target
            while cursor is not None:
                path.append(cursor)
                cursor = parent[cursor]
            path.reverse()
            edges.append(LayerImportEdge(source_module=src, target_module=found_target, via_path=tuple(path)))
    return tuple(edges)

@dataclass(frozen=True)
class TransitiveTaintHub:
    hub_module: str
    exclusive_clear_count: int
    passing_source_count: int
    total_tainted_sources: int
    sample_tainted_sources: tuple[str, ...] = ()
    sample_targets: tuple[str, ...] = ()

    def render_hub_line(self, rank: int) -> str:
        targets = ', '.join(self.sample_targets[:3])
        return f"#{rank} `{self.hub_module}` — cutting clears {self.exclusive_clear_count}/{self.total_tainted_sources} tainted file(s) (on paths for {self.passing_source_count}){(f' -> [{targets}]' if targets else '')}"

@dataclass(frozen=True)
class TransitiveTaintReport:
    from_label: str
    to_label: str
    tainted_sources: tuple[str, ...]
    total_from_modules: int
    hubs: tuple[TransitiveTaintHub, ...]

    def render_taint_summary(self) -> str:
        tainted_n = len(self.tainted_sources)
        hub_n = len(self.hubs)
        cleared_total = sum((h.exclusive_clear_count for h in self.hubs))
        return f'TRANSITIVE TAINT: 0 files in `{self.from_label}` transitively depend on `{self.to_label}` (out of {self.total_from_modules}).' if hub_n == 0 or tainted_n == 0 else f'TRANSITIVE TAINT: These {hub_n} hub(s) are the ONLY reason {tainted_n} file(s) in `{self.from_label}` transitively depend on `{self.to_label}` — fix those {hub_n} instead of touching `{self.from_label}`.' if cleared_total >= tainted_n else f'TRANSITIVE TAINT: Top {hub_n} hub(s) clear {cleared_total}/{tainted_n} tainted file(s) in `{self.from_label}` that transitively depend on `{self.to_label}`.'

def compute_transitive_taint(upstream: Mapping[str, Sequence[str] | frozenset[str]], *, from_prefixes: Sequence[str], to_prefixes: Sequence[str], from_label: str, to_label: str, top_hubs: int=5) -> TransitiveTaintReport:
    all_modules = sorted(upstream.keys())
    to_nodes = frozenset((m for m in all_modules if _matches_any_prefix(m, to_prefixes)))
    from_nodes = tuple((m for m in all_modules if _matches_any_prefix(m, from_prefixes) and m not in to_nodes))
    tainted: list[str] = []
    selected_hubs: list[TransitiveTaintHub] = []
    if to_nodes and from_nodes:
        rev = _reverse_adjacency(upstream)
        can_reach_to = _reverse_reachable(rev, to_nodes)
        tainted = sorted((m for m in from_nodes if m in can_reach_to))
    if tainted:
        forward_from_tainted: dict[str, set[str]] = {}
        for src in tainted:
            seen: set[str] = {src}
            q: deque[str] = deque([src])
            while q:
                for nxt in upstream.get(q.popleft(), ()):
                    if nxt not in seen and nxt in can_reach_to:
                        seen.add(nxt)
                        q.append(nxt)
            forward_from_tainted[src] = seen
        pass_sources_by_node: dict[str, list[str]] = defaultdict(list)
        for src, reached in forward_from_tainted.items():
            for node in reached:
                if node not in to_nodes:
                    pass_sources_by_node[node].append(src)
        from_set = frozenset(from_nodes)
        candidate_pool = sorted(pass_sources_by_node.keys(), key=lambda n: (n in from_set, -len(pass_sources_by_node[n]), n))[:40]
        blocked: set[str] = set()
        remaining_tainted = set(tainted)
        for _ in range(max(top_hubs, 1)):
            if not remaining_tainted:
                break
            best_node: str | None = None
            best_score: tuple[int, int, int] = (-1, -1, -1)
            for cand in candidate_pool:
                if cand in blocked:
                    continue
                still_reaching = _reverse_reachable(rev, to_nodes, blocked=frozenset(blocked | {cand}))
                newly_cleared = sum((1 for s in remaining_tainted if s not in still_reaching))
                passing = sum((1 for s in remaining_tainted if cand in forward_from_tainted[s]))
                if newly_cleared <= 0 and passing <= 0:
                    continue
                score = (newly_cleared, 1 if cand not in from_set else 0, passing)
                if best_node is None or (score > best_score if score != best_score else cand < best_node):
                    best_node = cand
                    best_score = score
            if best_node is None or best_score[0] <= 0:
                break
            blocked.add(best_node)
            still_reaching = _reverse_reachable(rev, to_nodes, blocked=frozenset(blocked))
            cleared_now = sorted((s for s in remaining_tainted if s not in still_reaching))
            remaining_tainted -= set(cleared_now)
            direct_targets = tuple(sorted((dst for dst in upstream.get(best_node, ()) if dst in to_nodes))[:4])
            selected_hubs.append(TransitiveTaintHub(hub_module=best_node, exclusive_clear_count=len(cleared_now), passing_source_count=len(pass_sources_by_node[best_node]), total_tainted_sources=len(tainted), sample_tainted_sources=tuple(cleared_now[:5]), sample_targets=direct_targets))
    return TransitiveTaintReport(from_label=from_label, to_label=to_label, tainted_sources=tuple(tainted), total_from_modules=len(from_nodes), hubs=tuple(selected_hubs))

@dataclass(frozen=True)
class CleanSiblingCluster:
    package_prefix: str
    avoid_label: str
    target_stratum: str
    touched_modules: tuple[str, ...]
    clean_sibling_modules: tuple[str, ...]
    tainted_sibling_modules: tuple[str, ...]

    def render_clean_sibling_summary(self) -> str:
        total_clean = len(self.clean_sibling_modules)
        target_clause = f' and legally belong in `{self.target_stratum}`' if self.target_stratum else ''
        return f"You're editing {len(self.touched_modules)} file(s) in `{self.package_prefix}`, while {total_clean} sibling module(s) there already have 0 `{self.avoid_label}` edges{target_clause} ({len(set(self.touched_modules) | set(self.clean_sibling_modules))}-module closed subgraph)." if self.touched_modules else f'`{self.package_prefix}` has {total_clean} clean module(s) with 0 transitive `{self.avoid_label}` edges{target_clause} ({len(self.tainted_sibling_modules)} module(s) still tainted).'

    def suggested_move_command(self) -> str:
        pkg_path = self.package_prefix.replace('.', '/')
        if not self.tainted_sibling_modules and self.clean_sibling_modules:
            return f"""nra move-package {pkg_path} {f"<target_pkg>/{pkg_path.rsplit('/', 1)[-1]}"}"""
        sample = self.clean_sibling_modules[0].replace('.', '/') + '.py'
        return f"nra move {sample} <target_pkg>/{sample.rsplit('/', 1)[-1]}"

def compute_clean_siblings(upstream: Mapping[str, Sequence[str] | frozenset[str]], *, package_prefixes: Sequence[str], avoid_prefixes: Sequence[str], avoid_label: str, target_stratum: str='', touched_modules: Sequence[str]=()) -> CleanSiblingCluster:
    all_modules = sorted(upstream.keys())
    avoid_nodes = frozenset((m for m in all_modules if _matches_any_prefix(m, avoid_prefixes)))
    rev = _reverse_adjacency(upstream)
    tainted_all = _reverse_reachable(rev, avoid_nodes) if avoid_nodes else set()
    touched_set = frozenset(touched_modules)
    pkg_roots = frozenset((p.rstrip('.') for p in package_prefixes))
    pkg_modules = [m for m in all_modules if _matches_any_prefix(m, package_prefixes) and m not in avoid_nodes and (m not in pkg_roots) and (not m.endswith('.__init__'))]
    return CleanSiblingCluster(package_prefix=package_prefixes[0] if package_prefixes else '', avoid_label=avoid_label, target_stratum=target_stratum, touched_modules=tuple(sorted(touched_set)), clean_sibling_modules=tuple((m for m in pkg_modules if m not in tainted_all and m not in touched_set)), tainted_sibling_modules=tuple((m for m in pkg_modules if m in tainted_all)))

def compute_proactive_stratum_nudges(*, head_import_graph: SourceModuleImportGraph, repo_root: Path, changed_files: Sequence[str], stratum_graph: StratumGraph) -> tuple[tuple[CleanSiblingCluster, ...], tuple[TransitiveTaintReport, ...]]:
    if not stratum_graph.has_strata or not changed_files:
        return ((), ())
    mod_to_path, path_to_mod, fwd, _rev = _graph_maps(head_import_graph, repo_root)
    resolved_root = repo_root.resolve()
    normalized_changed: list[str] = []
    for raw in changed_files:
        if (p := Path(raw)).is_absolute():
            try:
                normalized_changed.append(p.resolve().relative_to(resolved_root).as_posix())
            except ValueError:
                normalized_changed.append(p.as_posix())
        else:
            normalized_changed.append(p.as_posix())
    if not (touched_mods := sorted((path_to_mod[rel] for rel in normalized_changed if rel in path_to_mod))):
        return ((), ())
    stratum_prefixes: dict[str, tuple[str, ...]] = {decl.name: decl.modules for decl in stratum_graph.strata}
    touched_by_pkg: dict[str, list[str]] = defaultdict(list)
    for mod in touched_mods:
        if (pkg := _package_of_module(mod, mod_to_path.get(mod, ''))):
            touched_by_pkg[pkg].append(mod)
    clean_clusters: list[CleanSiblingCluster] = []
    for pkg, pkg_touched in sorted(touched_by_pkg.items()):
        if (pkg_stratum := stratum_graph.stratum_for_module(pkg_touched[0])) is None or not (lower_candidates := [other.name for other in stratum_graph.strata if other.name != pkg_stratum and stratum_graph.allows(pkg_stratum, other.name) and (not stratum_graph.allows(other.name, pkg_stratum))]):
            continue
        target_stratum = lower_candidates[0]
        forbidden_strata = [other.name for other in stratum_graph.strata if other.name != target_stratum and (not stratum_graph.allows(target_stratum, other.name))]
        if not (forbidden_prefixes := tuple((p for sname in forbidden_strata for p in stratum_prefixes.get(sname, ())))):
            continue
        external_forbidden_names = [sname for sname in forbidden_strata if sname != pkg_stratum and stratum_graph.allows(pkg_stratum, sname)]
        if not (external_avoid_prefixes := tuple((p for p in forbidden_prefixes if p != pkg and (not pkg.startswith(f'{p}.'))))):
            continue
        if len((cluster := compute_clean_siblings(fwd, package_prefixes=(pkg,), avoid_prefixes=external_avoid_prefixes, avoid_label=external_forbidden_names[0] if external_forbidden_names else forbidden_strata[0] if forbidden_strata else pkg_stratum, target_stratum=target_stratum, touched_modules=pkg_touched)).clean_sibling_modules) >= 2:
            clean_clusters.append(cluster)
    touched_strata = {s for m in touched_mods if (s := stratum_graph.stratum_for_module(m)) is not None}
    taint_reports: list[TransitiveTaintReport] = []
    seen_pairs: set[tuple[str, str]] = set()
    for decl in stratum_graph.strata:
        for other in stratum_graph.strata:
            if decl.name == other.name or stratum_graph.allows(decl.name, other.name) or (decl.name not in touched_strata and other.name not in touched_strata) or ((pair := (decl.name, other.name)) in seen_pairs):
                continue
            seen_pairs.add(pair)
            if (report := compute_transitive_taint(fwd, from_prefixes=decl.modules, to_prefixes=other.modules, from_label=decl.name, to_label=other.name, top_hubs=5)).tainted_sources and report.hubs:
                taint_reports.append(report)
    clean_clusters.sort(key=lambda c: (-len(c.clean_sibling_modules), c.package_prefix))
    taint_reports.sort(key=lambda r: (-len(r.tainted_sources), r.from_label, r.to_label))
    return (tuple(clean_clusters), tuple(taint_reports))
