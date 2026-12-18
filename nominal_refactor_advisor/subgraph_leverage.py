"""Graph-level refactor leverage built on NRA's existing SourceModuleImportGraph,
CompactClassFamilyIndex, and SymbolDependencyGraph:
1. Closed-subgraph / co-relocation hints on the import graph
2. First-class layer rules ("L1 !-> L3") + highest-leverage hub ranking
3. Net-seam-growth vs. relocation comparison
4. Hierarchy/subgraph-scoped PARTIAL CLASS FIX
"""

from __future__ import annotations

from nominal_refactor_advisor.report_text import HeadlineReport

from collections.abc import Mapping
from nominal_refactor_advisor.stratum_contract import StratumGraph

import ast
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import ShallowAstNodeProbe
from nominal_refactor_advisor.class_index import CompactClassFamilyIndex
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.json_reports import DataclassJsonReport
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.query_ast_probes import _bare_name_id, _is_property_decorator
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
    root_prefix = resolved_root.as_posix().rstrip("/") + "/"
    root_prefix_len = len(root_prefix)
    mod_to_path: dict[str, str] = {}
    path_to_mod: dict[str, str] = {}
    for sf in graph.source_index.files:
        raw = sf.file_path
        if raw.startswith(root_prefix) and ".." not in raw:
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
    rev = {m: frozenset(callers) for m, callers in rev_sets.items()}
    return mod_to_path, path_to_mod, fwd, rev


# ---------------------------------------------------------------------------
# 1. Closed-subgraph / co-relocation hints on SourceModuleImportGraph
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CoRelocationCluster(DataclassJsonReport, HeadlineReport):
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


class _ExprKindProbe(ShallowAstNodeProbe):
    """Classify a single top-level expression without descending into nested expressions."""

    def __init__(self) -> None:
        self.is_constant = False
        self.call_nodes: list[ast.Call] = []

    def visit_Constant(self, node: ast.Constant) -> None:
        del node
        self.is_constant = True

    def visit_Call(self, node: ast.Call) -> None:
        self.call_nodes.append(node)


class _SelfAttrReadProbe(ast.NodeVisitor):
    """Detect whether an expression reads attributes off the receiver (`self.<attr>`)."""

    def __init__(self, receiver_name: str) -> None:
        self._receiver_name = receiver_name
        self.reads_receiver_attr = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _bare_name_id(node.value) == self._receiver_name:
            self.reads_receiver_attr = True
            return
        self.generic_visit(node)


class _ForwardingBodyCheck(ShallowAstNodeProbe):
    """Check whether a statement is a docstring constant or a single top-level call."""

    def __init__(self) -> None:
        self.is_docstring = False
        self.call_nodes: list[ast.Call] = []

    def visit_Expr(self, node: ast.Expr) -> None:
        probe = _ExprKindProbe()
        probe.visit(node.value)
        self.is_docstring = probe.is_constant
        self.call_nodes.extend(probe.call_nodes)

    def visit_Return(self, node: ast.Return) -> None:
        probe = _ExprKindProbe()
        for value in optional_values(node):
            probe.visit(value)
        self.call_nodes.extend(probe.call_nodes)


def _single_forwarding_call(body: Sequence[ast.stmt]) -> tuple[ast.Call, ...]:
    non_doc: list[_ForwardingBodyCheck] = []
    for stmt in body:
        chk = _ForwardingBodyCheck()
        chk.visit(stmt)
        if chk.is_docstring:
            continue
        non_doc.append(chk)
    if len(non_doc) != 1:
        return ()
    return tuple(non_doc[0].call_nodes)


def _is_owner_state_projection(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    call: ast.Call,
    *,
    is_method: bool,
) -> bool:
    """Return True when a 1-line method projects receiver state rather than blindly forwarding args."""
    if any(_is_property_decorator(dec) for dec in node.decorator_list):
        return True
    if not is_method:
        return False
    pos_args = (*node.args.posonlyargs, *node.args.args)
    if not pos_args:
        return False
    receiver_name = pos_args[0].arg
    non_receiver_params = len(pos_args) - 1 + len(node.args.kwonlyargs)
    has_varargs = bool(node.args.vararg or node.args.kwarg)
    if non_receiver_params == 0 and not has_varargs:
        return True
    probe = _SelfAttrReadProbe(receiver_name)
    for arg in call.args:
        probe.visit(arg)
    for kw in call.keywords:
        probe.visit(kw.value)
    return probe.reads_receiver_attr


class _SeamCollector(ast.NodeVisitor):
    """Collect Protocol/ABC/Adapter classes and genuine passthrough forwarding methods/functions."""

    def __init__(self) -> None:
        self.class_seams: set[str] = set()
        self.func_seams: set[str] = set()
        self._class_stack: list[str] = []
        self._non_forwarding_methods: set[str] = set()
        self._candidate_method_seams: list[tuple[str, str]] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        base_names = {_extract_base_name(b) for b in node.bases}
        if (base_names & _SEAM_BASE_NAMES) or node.name.endswith(_SEAM_SUFFIXES):
            self.class_seams.add(node.name)
        self._class_stack.append(node.name)
        for item in node.body:
            self.visit(item)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_func(node)

    def _record_func(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        is_method = bool(self._class_stack)
        calls = _single_forwarding_call(node.body)
        is_passthrough = bool(calls) and not _is_owner_state_projection(
            node, calls[0], is_method=is_method
        )
        if is_method:
            if not is_passthrough:
                self._non_forwarding_methods.add(node.name)
            elif not node.name.startswith("__"):
                self._candidate_method_seams.append((self._class_stack[-1], node.name))
        elif is_passthrough:
            self.func_seams.add(node.name)

    def finalized_seams(self) -> tuple[set[str], set[str]]:
        # Polymorphic base defaults overridden by a non-forwarding subclass method
        # in the same module are domain contracts, not indirection seams.
        method_seams = {
            f"{cls_name}.{method_name}"
            for cls_name, method_name in self._candidate_method_seams
            if method_name not in self._non_forwarding_methods
        }
        return set(self.class_seams), self.func_seams | method_seams


def _collect_indirection_seams(tree: ast.Module) -> tuple[set[str], set[str]]:
    collector = _SeamCollector()
    for stmt in tree.body:
        collector.visit(stmt)
    return collector.finalized_seams()


@dataclass(frozen=True)
class SeamGrowthComparison(DataclassJsonReport, HeadlineReport):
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
    root_prefix = resolved_root.as_posix().rstrip("/") + "/"
    root_prefix_len = len(root_prefix)

    def _mod_rel(mod: ParsedModule) -> str:
        resolved_text = mod.resolved_file_path
        if resolved_text.startswith(root_prefix):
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
        head_mod = head_by_rel.get(rel)
        if head_mod is None:
            continue
        head_class_seams, head_func_seams = _collect_indirection_seams(head_mod.module)
        base_mod = base_by_rel.get(rel)
        if base_mod is not None:
            base_class_seams, base_func_seams = _collect_indirection_seams(base_mod.module)
        else:
            base_class_seams, base_func_seams = set(), set()
        new_class_seams = head_class_seams - base_class_seams
        new_func_seams = head_func_seams - base_func_seams
        new_seams = new_class_seams | new_func_seams
        if new_seams:
            added_seams_by_file[rel] = new_seams
        all_added_class_seams.update(new_class_seams)

    if not added_seams_by_file:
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
        local_seams = sorted(added_seams_by_file.get(rel, set()) | all_added_class_seams)
        if not local_seams:
            continue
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

    def _is_specific_relation_context(ctx: str) -> bool:
        stripped = ctx.strip()
        return bool(stripped) and len(stripped.split()) <= 2

    gone_by_detector: dict[str, list[RefactorFinding]] = defaultdict(list)
    for f in gone_findings:
        if f.detector_id.endswith("_lead"):
            continue
        gone_by_detector[f.detector_id].append(f)
    if not gone_by_detector:
        return (), 0

    rel_ctx_by_det: dict[str, set[str]] = defaultdict(set)
    class_comp_by_det: dict[str, set[str]] = defaultdict(set)
    gone_files_by_det: dict[str, set[str]] = defaultdict(set)
    neighbor_files_by_det: dict[str, set[str]] = defaultdict(set)

    for det_id, items in gone_by_detector.items():
        seed_classes: set[str] = set()
        for f in items:
            if _is_specific_relation_context(f.relation_context):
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

        surv_classes = _extract_finding_classes(finding)
        gone_classes = class_comp_by_det[det_id]
        if surv_classes and gone_classes:
            if surv_classes & gone_classes:
                scoped.append(finding)
            else:
                unrelated_count += 1
            continue

        if (
            _is_specific_relation_context(finding.relation_context)
            and finding.relation_context in rel_ctx_by_det[det_id]
        ):
            scoped.append(finding)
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


# ---------------------------------------------------------------------------
# 5. Layer-graph queries: imports, transitive taint hubs, clean siblings
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LayerImportEdge:
    """One direct or transitive import path from a source prefix to a target prefix."""

    source_module: str
    target_module: str
    via_path: tuple[str, ...]

    def render_edge_line(self) -> str:
        if len(self.via_path) <= 2:
            return f"{self.source_module} -> {self.target_module}"
        return " -> ".join(self.via_path)


def _reverse_adjacency(
    upstream: Mapping[str, Sequence[str] | frozenset[str]],
) -> dict[str, list[str]]:
    rev: dict[str, list[str]] = {mod: [] for mod in upstream}
    for src, targets in upstream.items():
        for dst in targets:
            if dst != src:
                rev.setdefault(dst, []).append(src)
    return rev


def _reverse_reachable(
    rev: Mapping[str, Sequence[str]],
    seeds: Iterable[str],
    *,
    blocked: frozenset[str] = frozenset(),
) -> set[str]:
    visited: set[str] = set()
    queue: deque[str] = deque()
    for seed in seeds:
        if seed not in blocked and seed not in visited:
            visited.add(seed)
            queue.append(seed)
    while queue:
        node = queue.popleft()
        for caller in rev.get(node, ()):
            if caller not in blocked and caller not in visited:
                visited.add(caller)
                queue.append(caller)
    return visited


def compute_layer_import_edges(
    upstream: Mapping[str, Sequence[str] | frozenset[str]],
    *,
    from_prefixes: Sequence[str],
    to_prefixes: Sequence[str],
    transitive: bool = False,
) -> tuple[LayerImportEdge, ...]:
    """Find direct or shortest transitive import paths from `from_prefixes` to `to_prefixes`."""

    all_modules = sorted(upstream.keys())
    to_nodes = {m for m in all_modules if _matches_any_prefix(m, to_prefixes)}
    from_nodes = [
        m for m in all_modules
        if _matches_any_prefix(m, from_prefixes) and m not in to_nodes
    ]
    edges: list[LayerImportEdge] = []
    if not transitive:
        for src in from_nodes:
            for dst in sorted(upstream.get(src, ())):
                if dst in to_nodes:
                    edges.append(
                        LayerImportEdge(
                            source_module=src,
                            target_module=dst,
                            via_path=(src, dst),
                        )
                    )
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
            edges.append(
                LayerImportEdge(
                    source_module=src,
                    target_module=found_target,
                    via_path=tuple(path),
                )
            )
    return tuple(edges)


@dataclass(frozen=True)
class TransitiveTaintHub(DataclassJsonReport):
    """One bottleneck hub module explaining transitive taint from `from_label` to `to_label`."""

    hub_module: str
    exclusive_clear_count: int
    passing_source_count: int
    total_tainted_sources: int
    sample_tainted_sources: tuple[str, ...] = ()
    sample_targets: tuple[str, ...] = ()

    def render_hub_line(self, rank: int) -> str:
        targets = ", ".join(self.sample_targets[:3])
        target_note = f" -> [{targets}]" if targets else ""
        return (
            f"#{rank} `{self.hub_module}` — cutting clears {self.exclusive_clear_count}/"
            f"{self.total_tainted_sources} tainted file(s) "
            f"(on paths for {self.passing_source_count}){target_note}"
        )


@dataclass(frozen=True)
class TransitiveTaintReport(DataclassJsonReport):
    """Transitive taint bottleneck summary: which hubs taint `from_label` with `to_label`."""

    from_label: str
    to_label: str
    tainted_sources: tuple[str, ...]
    total_from_modules: int
    hubs: tuple[TransitiveTaintHub, ...]

    def render_taint_summary(self) -> str:
        tainted_n = len(self.tainted_sources)
        hub_n = len(self.hubs)
        cleared_total = sum(h.exclusive_clear_count for h in self.hubs)
        if hub_n == 0 or tainted_n == 0:
            return (
                f"TRANSITIVE TAINT: 0 files in `{self.from_label}` transitively depend on "
                f"`{self.to_label}` (out of {self.total_from_modules})."
            )
        if cleared_total >= tainted_n:
            return (
                f"TRANSITIVE TAINT: These {hub_n} hub(s) are the ONLY reason {tainted_n} "
                f"file(s) in `{self.from_label}` transitively depend on `{self.to_label}` "
                f"— fix those {hub_n} instead of touching `{self.from_label}`."
            )
        return (
            f"TRANSITIVE TAINT: Top {hub_n} hub(s) clear {cleared_total}/{tainted_n} "
            f"tainted file(s) in `{self.from_label}` that transitively depend on `{self.to_label}`."
        )


def _beats_best_hub(
    score: tuple[int, int, int],
    cand: str,
    best_score: tuple[int, int, int],
    best_node: str,
) -> bool:
    if score != best_score:
        return score > best_score
    return cand < best_node


def compute_transitive_taint(
    upstream: Mapping[str, Sequence[str] | frozenset[str]],
    *,
    from_prefixes: Sequence[str],
    to_prefixes: Sequence[str],
    from_label: str,
    to_label: str,
    top_hubs: int = 5,
) -> TransitiveTaintReport:
    """Identify the smallest set of bottleneck hubs tainting `from_prefixes` with `to_prefixes`."""

    all_modules = sorted(upstream.keys())
    to_nodes = frozenset(m for m in all_modules if _matches_any_prefix(m, to_prefixes))
    from_nodes = tuple(
        m for m in all_modules
        if _matches_any_prefix(m, from_prefixes) and m not in to_nodes
    )
    tainted: list[str] = []
    selected_hubs: list[TransitiveTaintHub] = []

    if to_nodes and from_nodes:
        rev = _reverse_adjacency(upstream)
        can_reach_to = _reverse_reachable(rev, to_nodes)
        tainted = sorted(m for m in from_nodes if m in can_reach_to)

    if tainted:
        forward_from_tainted: dict[str, set[str]] = {}
        for src in tainted:
            seen: set[str] = {src}
            q: deque[str] = deque([src])
            while q:
                cur = q.popleft()
                for nxt in upstream.get(cur, ()):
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
        candidate_pool = sorted(
            pass_sources_by_node.keys(),
            key=lambda n: (n in from_set, -len(pass_sources_by_node[n]), n),
        )[:40]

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
                still_reaching = _reverse_reachable(
                    rev, to_nodes, blocked=frozenset(blocked | {cand})
                )
                newly_cleared = sum(1 for s in remaining_tainted if s not in still_reaching)
                passing = sum(1 for s in remaining_tainted if cand in forward_from_tainted[s])
                if newly_cleared <= 0 and passing <= 0:
                    continue
                non_source_bonus = 1 if cand not in from_set else 0
                score = (newly_cleared, non_source_bonus, passing)
                if best_node is None or _beats_best_hub(score, cand, best_score, best_node):
                    best_node = cand
                    best_score = score

            if best_node is None or best_score[0] <= 0:
                break
            blocked.add(best_node)
            still_reaching = _reverse_reachable(rev, to_nodes, blocked=frozenset(blocked))
            cleared_now = sorted(s for s in remaining_tainted if s not in still_reaching)
            remaining_tainted -= set(cleared_now)
            direct_targets = tuple(
                sorted(dst for dst in upstream.get(best_node, ()) if dst in to_nodes)[:4]
            )
            selected_hubs.append(
                TransitiveTaintHub(
                    hub_module=best_node,
                    exclusive_clear_count=len(cleared_now),
                    passing_source_count=len(pass_sources_by_node[best_node]),
                    total_tainted_sources=len(tainted),
                    sample_tainted_sources=tuple(cleared_now[:5]),
                    sample_targets=direct_targets,
                )
            )

    return TransitiveTaintReport(
        from_label=from_label,
        to_label=to_label,
        tainted_sources=tuple(tainted),
        total_from_modules=len(from_nodes),
        hubs=tuple(selected_hubs),
    )


@dataclass(frozen=True)
class CleanSiblingCluster(DataclassJsonReport):
    """Sibling modules in a package that already have 0 transitive edges to a forbidden layer."""

    package_prefix: str
    avoid_label: str
    target_stratum: str
    touched_modules: tuple[str, ...]
    clean_sibling_modules: tuple[str, ...]
    tainted_sibling_modules: tuple[str, ...]

    def render_clean_sibling_summary(self) -> str:
        total_clean = len(self.clean_sibling_modules)
        target_clause = (
            f" and legally belong in `{self.target_stratum}`"
            if self.target_stratum
            else ""
        )
        if self.touched_modules:
            cluster_size = len(set(self.touched_modules) | set(self.clean_sibling_modules))
            return (
                f"You're editing {len(self.touched_modules)} file(s) in `{self.package_prefix}`, "
                f"while {total_clean} sibling module(s) there already have 0 `{self.avoid_label}` "
                f"edges{target_clause} ({cluster_size}-module closed subgraph)."
            )
        return (
            f"`{self.package_prefix}` has {total_clean} clean module(s) with 0 transitive "
            f"`{self.avoid_label}` edges{target_clause} "
            f"({len(self.tainted_sibling_modules)} module(s) still tainted)."
        )

    def suggested_move_command(self) -> str:
        pkg_path = self.package_prefix.replace(".", "/")
        if not self.tainted_sibling_modules and self.clean_sibling_modules:
            dest = f"<target_pkg>/{pkg_path.rsplit('/', 1)[-1]}"
            return f"nra move-package {pkg_path} {dest}"
        sample = self.clean_sibling_modules[0].replace(".", "/") + ".py"
        return f"nra move {sample} <target_pkg>/{sample.rsplit('/', 1)[-1]}"


def compute_clean_siblings(
    upstream: Mapping[str, Sequence[str] | frozenset[str]],
    *,
    package_prefixes: Sequence[str],
    avoid_prefixes: Sequence[str],
    avoid_label: str,
    target_stratum: str = "",
    touched_modules: Sequence[str] = (),
) -> CleanSiblingCluster:
    """Partition modules under `package_prefixes` into clean (0 transitive `avoid` edges) vs tainted."""

    all_modules = sorted(upstream.keys())
    avoid_nodes = frozenset(m for m in all_modules if _matches_any_prefix(m, avoid_prefixes))
    rev = _reverse_adjacency(upstream)
    tainted_all = _reverse_reachable(rev, avoid_nodes) if avoid_nodes else set()
    touched_set = frozenset(touched_modules)

    pkg_roots = frozenset(p.rstrip(".") for p in package_prefixes)
    pkg_modules = [
        m for m in all_modules
        if _matches_any_prefix(m, package_prefixes)
        and m not in avoid_nodes
        and m not in pkg_roots
        and not m.endswith(".__init__")
    ]
    clean = tuple(m for m in pkg_modules if m not in tainted_all and m not in touched_set)
    tainted = tuple(m for m in pkg_modules if m in tainted_all)
    label = package_prefixes[0] if package_prefixes else ""
    return CleanSiblingCluster(
        package_prefix=label,
        avoid_label=avoid_label,
        target_stratum=target_stratum,
        touched_modules=tuple(sorted(touched_set)),
        clean_sibling_modules=clean,
        tainted_sibling_modules=tainted,
    )


def compute_proactive_stratum_nudges(
    *,
    head_import_graph: SourceModuleImportGraph,
    repo_root: Path,
    changed_files: Sequence[str],
    stratum_graph: StratumGraph,
) -> tuple[tuple[CleanSiblingCluster, ...], tuple[TransitiveTaintReport, ...]]:
    """Use declared StratumGraph rules to emit proactive clean-sibling & taint-hub nudges on any diff."""

    if not stratum_graph.has_strata or not changed_files:
        return (), ()

    mod_to_path, path_to_mod, fwd, _rev = _graph_maps(head_import_graph, repo_root)
    resolved_root = repo_root.resolve()
    normalized_changed: list[str] = []
    for raw in changed_files:
        p = Path(raw)
        if p.is_absolute():
            try:
                normalized_changed.append(p.resolve().relative_to(resolved_root).as_posix())
            except ValueError:
                normalized_changed.append(p.as_posix())
        else:
            normalized_changed.append(p.as_posix())
    touched_mods = sorted(
        path_to_mod[rel] for rel in normalized_changed if rel in path_to_mod
    )
    if not touched_mods:
        return (), ()

    # Build stratum -> prefixes lookup
    stratum_prefixes: dict[str, tuple[str, ...]] = {
        decl.name: decl.modules for decl in stratum_graph.strata
    }

    # 1. Proactive clean-sibling clusters in packages touched by this diff
    touched_by_pkg: dict[str, list[str]] = defaultdict(list)
    for mod in touched_mods:
        pkg = _package_of_module(mod, mod_to_path.get(mod, ""))
        if pkg:
            touched_by_pkg[pkg].append(mod)

    clean_clusters: list[CleanSiblingCluster] = []
    for pkg, pkg_touched in sorted(touched_by_pkg.items()):
        pkg_stratum = stratum_graph.stratum_for_module(pkg_touched[0])
        if pkg_stratum is None:
            continue
        # Find lower strata allowed by pkg_stratum that forbid pkg_stratum
        lower_candidates = [
            other.name
            for other in stratum_graph.strata
            if other.name != pkg_stratum
            and stratum_graph.allows(pkg_stratum, other.name)
            and not stratum_graph.allows(other.name, pkg_stratum)
        ]
        if not lower_candidates:
            continue
        target_stratum = lower_candidates[0]
        # Forbidden prefixes for target_stratum: any stratum target_stratum cannot depend on
        forbidden_strata = [
            other.name
            for other in stratum_graph.strata
            if other.name != target_stratum
            and not stratum_graph.allows(target_stratum, other.name)
        ]
        forbidden_prefixes = tuple(
            p for sname in forbidden_strata for p in stratum_prefixes.get(sname, ())
        )
        if not forbidden_prefixes:
            continue
        external_forbidden_names = [
            sname
            for sname in forbidden_strata
            if sname != pkg_stratum and stratum_graph.allows(pkg_stratum, sname)
        ]
        avoid_label = (
            external_forbidden_names[0]
            if external_forbidden_names
            else (forbidden_strata[0] if forbidden_strata else pkg_stratum)
        )
        # Only count modules outside pkg itself as forbidden targets if pkg sits inside pkg_stratum
        external_avoid_prefixes = tuple(
            p for p in forbidden_prefixes if p != pkg and not pkg.startswith(f"{p}.")
        )
        if not external_avoid_prefixes:
            continue
        cluster = compute_clean_siblings(
            fwd,
            package_prefixes=(pkg,),
            avoid_prefixes=external_avoid_prefixes,
            avoid_label=avoid_label,
            target_stratum=target_stratum,
            touched_modules=pkg_touched,
        )
        if len(cluster.clean_sibling_modules) >= 2:
            clean_clusters.append(cluster)

    # 2. Proactive transitive taint hubs for forbidden stratum pairs touched by this diff
    touched_strata = {
        s for m in touched_mods if (s := stratum_graph.stratum_for_module(m)) is not None
    }
    taint_reports: list[TransitiveTaintReport] = []
    seen_pairs: set[tuple[str, str]] = set()
    for decl in stratum_graph.strata:
        for other in stratum_graph.strata:
            if decl.name == other.name or stratum_graph.allows(decl.name, other.name):
                continue
            if decl.name not in touched_strata and other.name not in touched_strata:
                continue
            pair = (decl.name, other.name)
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            report = compute_transitive_taint(
                fwd,
                from_prefixes=decl.modules,
                to_prefixes=other.modules,
                from_label=decl.name,
                to_label=other.name,
                top_hubs=5,
            )
            if report.tainted_sources and report.hubs:
                taint_reports.append(report)

    clean_clusters.sort(key=lambda c: (-len(c.clean_sibling_modules), c.package_prefix))
    taint_reports.sort(key=lambda r: (-len(r.tainted_sources), r.from_label, r.to_label))
    return tuple(clean_clusters), tuple(taint_reports)
