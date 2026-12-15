"""Graph-level refactor leverage built on NRA's existing SourceModuleImportGraph,
CompactClassFamilyIndex, and SymbolDependencyGraph:
1. Closed-subgraph / co-relocation hints on the import graph
2. First-class layer rules ("L1 !-> L3") + highest-leverage hub ranking
3. Net-seam-growth vs. relocation comparison
4. Hierarchy/subgraph-scoped PARTIAL CLASS FIX
"""

from __future__ import annotations

import ast
from collections import defaultdict, deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph

_SEAM_BASE_NAMES = frozenset({"Protocol", "ABC", "ABCMeta"})
_SEAM_SUFFIXES = ("Adapter", "Hook", "Bridge", "Port", "Protocol", "Proxy", "Shim", "Wrapper")


def _package_of_module(mod_name: str, rel_path: str = "") -> str:
    if rel_path.endswith("/__init__.py") or rel_path == "__init__.py":
        return mod_name
    if "." not in mod_name:
        return mod_name
    return mod_name.rsplit(".", 1)[0]


def _graph_maps(
    graph: SourceModuleImportGraph,
    repo_root: Path,
) -> tuple[dict[str, str], dict[str, str], dict[str, frozenset[str]], dict[str, frozenset[str]]]:
    """Project SourceModuleImportGraph into (mod->rel_path, rel_path->mod, fwd, rev)."""

    resolved_root = repo_root.resolve()
    mod_to_path: dict[str, str] = {}
    path_to_mod: dict[str, str] = {}
    for sf in graph.source_index.files:
        p = Path(sf.file_path)
        try:
            rel = p.resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            rel = sf.file_path
        mod_to_path[sf.module_name] = rel
        path_to_mod[rel] = sf.module_name

    fwd = graph.import_edges_by_module
    rev_sets: dict[str, set[str]] = {m: set() for m in mod_to_path}
    for src, targets in fwd.items():
        for dst in targets:
            if dst != src and dst in rev_sets:
                rev_sets[dst].add(src)
    rev = {m: frozenset(callers) for m, callers in rev_sets.items()}
    return mod_to_path, path_to_mod, fwd, rev


# ---------------------------------------------------------------------------
# 1. Closed-subgraph / co-relocation hints on SourceModuleImportGraph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoRelocationCluster:
    """Closed sibling cluster left behind in source_package after moving modules to target_package."""

    source_package: str
    target_package: str
    moved_count: int
    sibling_paths: tuple[str, ...]
    total_cluster_size: int

    def headline(self) -> str:
        return (
            f"Moved {self.moved_count} module(s) to `{self.target_package}/`, leaving "
            f"{len(self.sibling_paths)} closed sibling(s) in `{self.source_package}/` that depend "
            f"on `{self.target_package}/` with 0 remaining external/lower callers — "
            f"relocate the whole {self.total_cluster_size}-module cluster."
        )


def compute_co_relocation_clusters(
    *,
    head_import_graph: SourceModuleImportGraph,
    base_import_graph: SourceModuleImportGraph,
    repo_root: Path,
    changed_files: Sequence[str],
) -> tuple[CoRelocationCluster, ...]:
    """Find closed sibling subgraphs left behind when a diff moves modules or cuts cross-pkg edges."""

    head_m2p, head_p2m, head_fwd, head_rev = _graph_maps(head_import_graph, repo_root)
    base_m2p, _base_p2m, base_fwd, _base_rev = _graph_maps(base_import_graph, repo_root)

    added_mods = frozenset(head_m2p) - frozenset(base_m2p)
    removed_mods = frozenset(base_m2p) - frozenset(head_m2p)
    changed_set = frozenset(changed_files)

    moved_into_pkg: dict[str, int] = defaultdict(int)
    for m in added_mods:
        if head_m2p[m].endswith("/__init__.py") or head_m2p[m] == "__init__.py":
            continue
        moved_into_pkg[_package_of_module(m, head_m2p[m])] += 1

    pair_sources: set[tuple[str, str]] = set()
    removed_pkgs = {
        _package_of_module(m, base_m2p[m])
        for m in removed_mods
        if not (base_m2p[m].endswith("/__init__.py") or base_m2p[m] == "__init__.py")
    }
    for dst_pkg in moved_into_pkg:
        for src_pkg in removed_pkgs:
            if src_pkg != dst_pkg:
                pair_sources.add((src_pkg, dst_pkg))
        for m, deps in head_fwd.items():
            src_pkg = _package_of_module(m)
            if src_pkg == dst_pkg:
                continue
            if any(_package_of_module(d) == dst_pkg for d in deps):
                pair_sources.add((src_pkg, dst_pkg))

    for rel in changed_set:
        changed_mod = head_p2m.get(rel)
        if changed_mod is None or changed_mod not in base_fwd:
            continue
        src_pkg = _package_of_module(changed_mod, rel)
        cut_deps = base_fwd[changed_mod] - head_fwd.get(changed_mod, frozenset())
        for dep in cut_deps:
            dst_pkg = _package_of_module(dep)
            if dst_pkg != src_pkg:
                pair_sources.add((src_pkg, dst_pkg))

    clusters: list[CoRelocationCluster] = []
    for src_pkg, dst_pkg in sorted(pair_sources):
        src_mods = {
            m for m, rp in head_m2p.items()
            if not (rp.endswith("/__init__.py") or rp == "__init__.py")
            and _package_of_module(m, rp) == src_pkg
        }
        dst_mods = {
            m for m, rp in head_m2p.items()
            if _package_of_module(m, rp) == dst_pkg
        }
        if not src_mods or not dst_mods:
            continue

        reaches_dst: set[str] = {
            m for m in src_mods if head_fwd.get(m, frozenset()) & dst_mods
        }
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
        sibling_paths = tuple(sorted(head_m2p[m] for m in closed))
        clusters.append(
            CoRelocationCluster(
                source_package=src_pkg,
                target_package=dst_pkg,
                moved_count=moved_count,
                sibling_paths=sibling_paths,
                total_cluster_size=moved_count + len(sibling_paths),
            )
        )

    clusters.sort(
        key=lambda c: (
            -c.total_cluster_size,
            -len(c.sibling_paths),
            c.source_package,
            c.target_package,
        )
    )
    return tuple(clusters)


# ---------------------------------------------------------------------------
# 2. First-class layer rules ("L1 !-> L3") + highest-leverage hub ranking
# ---------------------------------------------------------------------------


def parse_layer_rule(raw: str) -> tuple[str, str]:
    """Parse a layer rule such as `L1 !-> L3` or `pkg.kernel !-> pkg.array`."""

    for sep in ("!->", "->!", "!>"):
        if sep in raw:
            left, right = raw.split(sep, 1)
            lower = left.strip()
            upper = right.strip()
            if lower and upper:
                return lower, upper
    raise ValueError(
        f"Invalid layer rule {raw!r}; expected format 'LOWER !-> UPPER' (e.g. 'L1 !-> L3')"
    )


@dataclass(frozen=True)
class LayerHubRank:
    """A violating lower-stratum hub ranked by total downstream edges it collapses."""

    hub_module: str
    file_path: str
    lower_label: str
    upper_label: str
    direct_violation_count: int
    downstream_module_count: int
    collapsed_edges: int
    downstream_packages: tuple[str, ...]
    direct_targets: tuple[str, ...]

    def headline(self) -> str:
        pkg_text = (
            f" across {', '.join(f'{p}/' for p in self.downstream_packages[:4])}"
            if self.downstream_packages
            else ""
        )
        return (
            f"moving `{self.file_path}` collapses {self.collapsed_edges} downstream edge(s){pkg_text} "
            f"({self.direct_violation_count} direct {self.lower_label} -> {self.upper_label} import(s))"
        )


def _matches_any_prefix(module_name: str, prefixes: Sequence[str]) -> bool:
    return any(
        module_name == pref or module_name.startswith(f"{pref}.")
        for pref in prefixes
    )


def compute_layer_hub_ranking(
    sym_graph: SymbolDependencyGraph,
    *,
    lower_prefixes: Sequence[str],
    upper_prefixes: Sequence[str],
    lower_label: str,
    upper_label: str,
    forbidden_externals: frozenset[str] = frozenset(),
) -> tuple[LayerHubRank, ...]:
    """Rank violating lower-layer hub modules by transitive downstream violation edges collapsed."""

    lower_mods = {
        m for m in sym_graph.module_paths if _matches_any_prefix(m, lower_prefixes)
    }
    upper_mods = {
        m for m in sym_graph.module_paths if _matches_any_prefix(m, upper_prefixes)
    }
    if not lower_mods:
        return ()

    lower_rev: dict[str, set[str]] = {m: set() for m in lower_mods}
    direct_violations: dict[str, set[str]] = defaultdict(set)

    for src_fqn, edges in sym_graph.outgoing_edges.items():
        src_sym = sym_graph.nodes.get(src_fqn)
        if src_sym is None or src_sym.module_name not in lower_mods:
            continue
        src_mod = src_sym.module_name
        for edge in edges:
            dst_sym = sym_graph.nodes.get(edge.target)
            if dst_sym is None:
                continue
            dst_mod = dst_sym.module_name
            if dst_mod == src_mod:
                continue
            if dst_mod in upper_mods:
                direct_violations[src_mod].add(dst_mod)
            elif dst_mod in lower_mods:
                lower_rev[dst_mod].add(src_mod)

    if forbidden_externals:
        for fqn, ext_set in sym_graph.direct_external_roots.items():
            sym = sym_graph.nodes.get(fqn)
            if sym is None or sym.module_name not in lower_mods:
                continue
            for ext in ext_set & forbidden_externals:
                direct_violations[sym.module_name].add(f"ext:{ext}")

    hubs: list[LayerHubRank] = []
    for hub_mod, targets in direct_violations.items():
        visited: set[str] = set()
        queue: deque[str] = deque(lower_rev.get(hub_mod, ()))
        while queue:
            cur = queue.popleft()
            if cur in visited or cur == hub_mod:
                continue
            visited.add(cur)
            for caller in lower_rev.get(cur, ()):
                if caller not in visited and caller != hub_mod:
                    queue.append(caller)

        direct_count = len(targets)
        collapsed = direct_count * (1 + len(visited))
        downstream_pkgs = tuple(
            sorted({_package_of_module(m).rsplit(".", 1)[-1] for m in visited})
        )
        hubs.append(
            LayerHubRank(
                hub_module=hub_mod,
                file_path=sym_graph.module_paths.get(hub_mod, hub_mod),
                lower_label=lower_label,
                upper_label=upper_label,
                direct_violation_count=direct_count,
                downstream_module_count=len(visited),
                collapsed_edges=collapsed,
                downstream_packages=downstream_pkgs,
                direct_targets=tuple(sorted(targets)),
            )
        )

    hubs.sort(
        key=lambda h: (
            -h.collapsed_edges,
            -h.downstream_module_count,
            -h.direct_violation_count,
            h.hub_module,
        )
    )
    return tuple(hubs)


# ---------------------------------------------------------------------------
# 3. Net-seam-growth vs. relocation comparison (uses SourceModuleImportGraph)
# ---------------------------------------------------------------------------


def _extract_base_name(expr: ast.expr) -> str:
    return ast.unparse(expr).split("[", 1)[0].rsplit(".", 1)[-1]


class _ExprKindProbe(ast.NodeVisitor):
    """Classify a single top-level expression without isinstance or __class__ switches."""

    def __init__(self) -> None:
        self.is_constant = False
        self.is_call = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_constant = True

    def visit_Call(self, node: ast.Call) -> None:
        self.is_call = True


class _ForwardingBodyCheck(ast.NodeVisitor):
    """Check whether a statement is a docstring constant or a single forwarding call."""

    def __init__(self) -> None:
        self.is_docstring = False
        self.is_forwarding_call = False

    def visit_Expr(self, node: ast.Expr) -> None:
        probe = _ExprKindProbe()
        probe.visit(node.value)
        self.is_docstring = probe.is_constant
        self.is_forwarding_call = probe.is_call

    def visit_Return(self, node: ast.Return) -> None:
        probe = _ExprKindProbe()
        for child in ast.iter_child_nodes(node):
            probe.visit(child)
        self.is_forwarding_call = probe.is_call


def _is_forwarding_body(body: Sequence[ast.stmt]) -> bool:
    non_doc: list[_ForwardingBodyCheck] = []
    for stmt in body:
        chk = _ForwardingBodyCheck()
        chk.visit(stmt)
        if chk.is_docstring:
            continue
        non_doc.append(chk)
    return len(non_doc) == 1 and non_doc[0].is_forwarding_call


class _SeamCollector(ast.NodeVisitor):
    """Collect Protocol/ABC/Adapter classes and 1-line forwarding methods/functions."""

    def __init__(self) -> None:
        self.seams: set[str] = set()
        self._class_stack: list[str] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        base_names = {_extract_base_name(b) for b in node.bases}
        if (base_names & _SEAM_BASE_NAMES) or node.name.endswith(_SEAM_SUFFIXES):
            self.seams.add(node.name)
        self._class_stack.append(node.name)
        for item in node.body:
            self.visit(item)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_func(node.name, node.body)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_func(node.name, node.body)

    def _record_func(self, name: str, body: Sequence[ast.stmt]) -> None:
        if self._class_stack:
            if not name.startswith("__") and _is_forwarding_body(body):
                self.seams.add(f"{self._class_stack[-1]}.{name}")
        elif _is_forwarding_body(body):
            self.seams.add(name)


def _collect_indirection_seams(tree: ast.Module) -> set[str]:
    collector = _SeamCollector()
    for stmt in tree.body:
        collector.visit(stmt)
    return collector.seams


@dataclass(frozen=True)
class SeamGrowthComparison:
    """Flags diffs that cut import edges by adding indirection seams instead of relocating."""

    caller_path: str
    cut_edge_count: int
    cut_targets: tuple[str, ...]
    added_seam_count: int
    added_seam_names: tuple[str, ...]

    def headline(self) -> str:
        seams = ", ".join(self.added_seam_names[:4])
        extra = (
            f" (+{len(self.added_seam_names) - 4} more)"
            if len(self.added_seam_names) > 4
            else ""
        )
        return (
            f"Cut {self.cut_edge_count} import edge(s) by adding {self.added_seam_count} "
            f"indirection seam(s) ({seams}{extra}); relocating `{self.caller_path}` "
            "removes the edge(s) with 0 new seams."
        )


def compute_seam_growth_comparisons(
    *,
    head_modules: Iterable[ParsedModule],
    base_modules: Iterable[ParsedModule],
    head_import_graph: SourceModuleImportGraph,
    base_import_graph: SourceModuleImportGraph,
    repo_root: Path,
    changed_files: Sequence[str],
) -> tuple[SeamGrowthComparison, ...]:
    """Compare cut cross-package import edges against newly added indirection seams."""

    resolved_root = repo_root.resolve()

    def _mod_rel(mod: ParsedModule) -> str:
        try:
            return mod.path.resolve().relative_to(resolved_root).as_posix()
        except ValueError:
            return mod.file_path

    _head_m2p, head_p2m, head_fwd, _head_rev = _graph_maps(head_import_graph, repo_root)
    _base_m2p, _base_p2m, base_fwd, _base_rev = _graph_maps(base_import_graph, repo_root)

    head_by_rel = {_mod_rel(m): m for m in head_modules}
    base_by_rel = {_mod_rel(m): m for m in base_modules}

    added_seams_by_file: dict[str, set[str]] = {}
    all_added_seams: list[str] = []
    for rel in changed_files:
        head_mod = head_by_rel.get(rel)
        if head_mod is None:
            continue
        head_seams = _collect_indirection_seams(head_mod.module)
        base_mod = base_by_rel.get(rel)
        base_seams = _collect_indirection_seams(base_mod.module) if base_mod is not None else set()
        new_seams = head_seams - base_seams
        if new_seams:
            added_seams_by_file[rel] = new_seams
            all_added_seams.extend(sorted(new_seams))

    if not all_added_seams:
        return ()

    comparisons: list[SeamGrowthComparison] = []
    for rel in sorted(set(changed_files)):
        mod_name = head_p2m.get(rel)
        if mod_name is None or mod_name not in base_fwd:
            continue
        src_pkg = _package_of_module(mod_name)
        cut_deps = sorted(
            dep
            for dep in (base_fwd[mod_name] - head_fwd.get(mod_name, frozenset()))
            if not (_base_m2p.get(dep, "").endswith("/__init__.py") or _base_m2p.get(dep, "") == "__init__.py")
            and _package_of_module(dep, _base_m2p.get(dep, "")) != src_pkg
        )
        if not cut_deps:
            continue
        local_seams = sorted(added_seams_by_file.get(rel, set())) or sorted(set(all_added_seams))
        comparisons.append(
            SeamGrowthComparison(
                caller_path=rel,
                cut_edge_count=len(cut_deps),
                cut_targets=tuple(cut_deps),
                added_seam_count=len(local_seams),
                added_seam_names=tuple(local_seams),
            )
        )

    comparisons.sort(key=lambda c: (-c.added_seam_count, -c.cut_edge_count, c.caller_path))
    return tuple(comparisons)


# ---------------------------------------------------------------------------
# 4. Scope PARTIAL CLASS FIX using CompactClassFamilyIndex + SourceModuleImportGraph
# ---------------------------------------------------------------------------


def _extract_finding_classes(finding: RefactorFinding) -> frozenset[str]:
    classes: set[str] = set()
    for loc in finding.evidence:
        sym = loc.symbol.strip()
        if not sym:
            continue
        if "." in sym:
            head = sym.split(".", 1)[0]
            if head and head[0].isupper():
                classes.add(head)
        elif sym[0].isupper():
            classes.add(sym)
    return frozenset(classes)


def _hierarchy_component_names(
    class_index: CompactClassFamilyIndex,
    seed_class_names: Iterable[str],
) -> frozenset[str]:
    """Expand seed class names across their connected inheritance component in CompactClassFamilyIndex."""

    seed_symbols: set[str] = set()
    for name in seed_class_names:
        seed_symbols.update(class_index.symbols_by_simple_name.get(name, ()))

    ancestors_by = class_index.ancestors_by_symbol
    children_by = class_index.children_by_symbol

    visited_syms: set[str] = set()
    queue: deque[str] = deque(seed_symbols)
    while queue:
        cur = queue.popleft()
        if cur in visited_syms:
            continue
        visited_syms.add(cur)
        for nxt in (*ancestors_by.get(cur, ()), *children_by.get(cur, ())):
            if nxt not in visited_syms:
                queue.append(nxt)

    names: set[str] = set(seed_class_names)
    for sym in visited_syms:
        cls_info = class_index.class_for(sym)
        if cls_info is not None:
            names.add(cls_info.qualified_name.rsplit(".", 1)[-1])
    return frozenset(names)


def partition_partial_class_survivors(
    *,
    unchanged_findings: Sequence[RefactorFinding],
    gone_findings: Sequence[RefactorFinding],
    changed_file_set: frozenset[str],
    import_only_changed_files: frozenset[str],
    head_import_graph: SourceModuleImportGraph,
    head_class_index: CompactClassFamilyIndex,
    repo_root: Path,
) -> tuple[tuple[RefactorFinding, ...], int]:
    """Scope PARTIAL CLASS FIX to the touched type hierarchy or 1-hop import neighborhood.

    Returns `(scoped_blocking_survivors, unrelated_skipped_count)`.
    """

    if not gone_findings:
        return (), 0

    head_m2p, head_p2m, head_fwd, head_rev = _graph_maps(head_import_graph, repo_root)

    gone_by_detector: dict[str, list[RefactorFinding]] = defaultdict(list)
    for f in gone_findings:
        gone_by_detector[f.detector_id].append(f)

    rel_ctx_by_det: dict[str, set[str]] = defaultdict(set)
    class_comp_by_det: dict[str, set[str]] = defaultdict(set)
    gone_files_by_det: dict[str, set[str]] = defaultdict(set)
    neighbor_files_by_det: dict[str, set[str]] = defaultdict(set)

    for det_id, items in gone_by_detector.items():
        seed_classes: set[str] = set()
        for f in items:
            if f.relation_context:
                rel_ctx_by_det[det_id].add(f.relation_context)
            seed_classes.update(_extract_finding_classes(f))
            for loc in f.evidence:
                gone_files_by_det[det_id].add(loc.file_path)
                neighbor_files_by_det[det_id].add(loc.file_path)
                mod = head_p2m.get(loc.file_path)
                if mod is not None:
                    for nb in (*head_fwd.get(mod, ()), *head_rev.get(mod, ())):
                        nb_path = head_m2p.get(nb)
                        if nb_path:
                            neighbor_files_by_det[det_id].add(nb_path)
        if seed_classes:
            class_comp_by_det[det_id].update(
                _hierarchy_component_names(head_class_index, seed_classes)
            )

    scoped: list[RefactorFinding] = []
    unrelated_count = 0

    for finding in unchanged_findings:
        det_id = finding.detector_id
        if det_id not in gone_by_detector:
            continue
        if not any(
            loc.file_path in changed_file_set
            and not (
                finding.pattern_id is PatternId.DEAD_MODULE
                and loc.file_path in import_only_changed_files
            )
            for loc in finding.evidence
        ):
            continue

        if finding.relation_context and finding.relation_context in rel_ctx_by_det[det_id]:
            scoped.append(finding)
            continue

        surv_classes = _extract_finding_classes(finding)
        gone_classes = class_comp_by_det[det_id]
        if surv_classes and gone_classes:
            if surv_classes & gone_classes:
                scoped.append(finding)
            else:
                unrelated_count += 1
            continue

        surv_files = {loc.file_path for loc in finding.evidence}
        if surv_files & neighbor_files_by_det[det_id]:
            if (surv_classes or gone_classes) and not (surv_files & gone_files_by_det[det_id]):
                unrelated_count += 1
            else:
                scoped.append(finding)
        else:
            unrelated_count += 1

    return tuple(scoped), unrelated_count
