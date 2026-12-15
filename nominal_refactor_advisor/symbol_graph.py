"""Symbol-level dependency graph, co-location vs semantic cycle classifier,
stratum lattice solver, and global min-cut boundary planner.

Single owner for symbol-level graph reasoning across fast queries (`nra boundary`,
`nra query boundary`, `nra query graph`), detectors (`stratum_boundary_violation`),
and diff-base cycle diagnostics (`top_level_import_cycle`).
"""

from __future__ import annotations

import ast
import sys
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.query_ast import _collect_imports, _DeclarationFreeNames
from nominal_refactor_advisor.query_index import RepositoryQueryIndex, _tarjan_sccs
from nominal_refactor_advisor.query_records import ImportEdgeTuple
from nominal_refactor_advisor.stratum_contract import StratumGraph, module_matches_prefix

_STDLIB_ROOTS: frozenset[str] = frozenset(sys.stdlib_module_names) | frozenset(
    sys.builtin_module_names
)


@dataclass(frozen=True, slots=True)
class SymbolNode:
    """One top-level declared symbol (class, function, or binding) in the symbol graph."""

    fqn: str
    module_name: str
    symbol_name: str
    file_path: str
    line: int
    decl_kind: str


@dataclass(frozen=True, slots=True)
class SymbolEdge:
    """One directed dependency edge between two symbols (or from a symbol to a module/external)."""

    source: str
    target: str
    kind: str  # "same_module" | "runtime" | "type_checking" | "local"


@dataclass(frozen=True)
class CycleClassification:
    """Symbol-level classification of a file-level import cycle SCC."""

    file_scc: tuple[str, ...]
    is_colocation_only: bool
    semantic_symbol_sccs: tuple[tuple[str, ...], ...]
    cross_module_symbol_edges: tuple[SymbolEdge, ...]

    def summary_line(self) -> str:
        if self.is_colocation_only:
            return (
                f"co-location cycle ONLY (symbol graph across {len(self.file_scc)} files is a DAG — "
                "split unrelated strata sharing a file or __init__.py)"
            )
        scc_preview = "; ".join(
            " <-> ".join(scc[:4]) + (f" (+{len(scc) - 4})" if len(scc) > 4 else "")
            for scc in self.semantic_symbol_sccs[:3]
        )
        return (
            f"TRUE semantic symbol cycle ({len(self.semantic_symbol_sccs)} symbol SCC(s): {scc_preview})"
        )


@dataclass(frozen=True)
class ModuleBridgeSummary:
    """Partition of one module's top-level symbols into lower-clean vs upper-bound bridge symbols."""

    module_name: str
    file_path: str
    clean_symbols: tuple[str, ...]
    bridge_symbols: tuple[str, ...]
    bridge_reasons: Mapping[str, tuple[str, ...]]

    @property
    def total_symbols(self) -> int:
        return len(self.clean_symbols) + len(self.bridge_symbols)


@dataclass(frozen=True)
class SymbolStratumBounds:
    """Computed stratum lattice bounds for one symbol."""

    symbol: SymbolNode
    declared_stratum: str | None
    min_legal_strata: tuple[str, ...]
    max_caller_strata: tuple[str, ...]
    feasible_strata: tuple[str, ...]
    transitive_dep_strata: frozenset[str]
    transitive_caller_strata: frozenset[str]
    transitive_external_roots: frozenset[str]

    is_inverted: bool
    is_misplaced: bool


@dataclass(frozen=True)
class InversionSeam:
    """One symbol in the globally minimum vertex cut separating lower from upper."""

    symbol: SymbolNode
    crossing_targets: tuple[str, ...]
    forbidden_externals: tuple[str, ...]
    lower_callers: tuple[str, ...]


@dataclass(frozen=True)
class BoundaryPlan:
    """Global three-bucket partition of a lower/upper architectural boundary."""

    lower_label: str
    upper_label: str
    forbid_externals: tuple[str, ...]
    pure_hoists: tuple[ModuleBridgeSummary, ...]
    mixed_file_splits: tuple[ModuleBridgeSummary, ...]
    inversion_seams: tuple[InversionSeam, ...]
    bridge_modules_in_lower: tuple[ModuleBridgeSummary, ...]
    colocation_cycles: tuple[CycleClassification, ...]
    semantic_cycles: tuple[CycleClassification, ...]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "lower": self.lower_label,
            "upper": self.upper_label,
            "forbid_externals": list(self.forbid_externals),
            "pure_hoists": [
                {
                    "module": m.module_name,
                    "file": m.file_path,
                    "symbol_count": m.total_symbols,
                    "symbols": list(m.clean_symbols),
                }
                for m in self.pure_hoists
            ],
            "mixed_file_splits": [
                {
                    "module": m.module_name,
                    "file": m.file_path,
                    "clean_count": len(m.clean_symbols),
                    "total_count": m.total_symbols,
                    "clean_symbols": list(m.clean_symbols),
                    "upper_symbols": list(m.bridge_symbols),
                    "bridge_reasons": {k: list(v) for k, v in m.bridge_reasons.items()},
                }
                for m in self.mixed_file_splits
            ],
            "bridge_modules_in_lower": [
                {
                    "module": m.module_name,
                    "file": m.file_path,
                    "clean_count": len(m.clean_symbols),
                    "total_count": m.total_symbols,
                    "bridge_symbols": list(m.bridge_symbols),
                    "bridge_reasons": {k: list(v) for k, v in m.bridge_reasons.items()},
                }
                for m in self.bridge_modules_in_lower
            ],
            "inversion_seams": [
                {
                    "symbol": s.symbol.fqn,
                    "file": s.symbol.file_path,
                    "line": s.symbol.line,
                    "crossing_targets": list(s.crossing_targets),
                    "forbidden_externals": list(s.forbidden_externals),
                    "lower_callers": list(s.lower_callers),
                }
                for s in self.inversion_seams
            ],
            "colocation_cycles": [list(c.file_scc) for c in self.colocation_cycles],
            "semantic_cycles": [
                {
                    "file_scc": list(c.file_scc),
                    "symbol_sccs": [list(scc) for scc in c.semantic_symbol_sccs],
                }
                for c in self.semantic_cycles
            ],
        }


@dataclass(frozen=True, slots=True)
class _ModuleGraphInput:
    import_name: str
    file_path: str
    import_edges: tuple[ImportEdgeTuple, ...]
    top_import_bindings: tuple[tuple[str, str], ...]
    type_checking_imports: tuple[str, ...]
    symbol_local_imports: tuple[tuple[str, str], ...]
    symbols: tuple[tuple[str, int, str, tuple[str, ...]], ...]  # (local_name, line, kind, free_names)


class SymbolDependencyGraph:
    """Repository-wide symbol-level dependency graph with transitive external & stratum reasoning."""

    def __init__(
        self,
        nodes: Mapping[str, SymbolNode],
        symbols_by_module: Mapping[str, tuple[str, ...]],
        module_paths: Mapping[str, str],
        outgoing_edges: Mapping[str, tuple[SymbolEdge, ...]],
        incoming_edges: Mapping[str, tuple[SymbolEdge, ...]],
        module_deps_by_symbol: Mapping[str, tuple[tuple[str, str], ...]],
        direct_external_roots: Mapping[str, frozenset[str]],
        module_import_edges: Mapping[str, tuple[ImportEdgeTuple, ...]],
        module_type_checking_imports: Mapping[str, frozenset[str]],
    ) -> None:
        self.nodes = nodes
        self.symbols_by_module = symbols_by_module
        self.module_paths = module_paths
        self.outgoing_edges = outgoing_edges
        self.incoming_edges = incoming_edges
        self.module_deps_by_symbol = module_deps_by_symbol
        self.direct_external_roots = direct_external_roots
        self.module_import_edges = module_import_edges
        self.module_type_checking_imports = module_type_checking_imports
        self._transitive_external_cache: dict[str, frozenset[str]] | None = None
        self._transitive_symbols_cache: dict[str, frozenset[str]] | None = None
        self._transitive_callers_cache: dict[str, frozenset[str]] | None = None

    @classmethod
    def from_query_index(cls, index: RepositoryQueryIndex) -> SymbolDependencyGraph:
        """Build the symbol-level dependency graph directly from a cached `RepositoryQueryIndex`."""

        inputs: list[_ModuleGraphInput] = []
        for mod in index.modules:
            top_syms: list[tuple[str, int, str, tuple[str, ...]]] = []
            attached: dict[str, list[tuple[str, ...]]] = defaultdict(list)
            for sym in mod.symbols:
                if sym.registered_owner:
                    attached[sym.registered_owner].append(sym.free_names)
            seen: set[str] = set()
            for sym in mod.symbols:
                if sym.registered_owner or "." in sym.local_qualname:
                    continue
                if sym.local_qualname in seen:
                    continue
                seen.add(sym.local_qualname)
                free = set(sym.free_names)
                for extra in attached.get(sym.local_qualname, ()):
                    free.update(extra)
                top_syms.append(
                    (
                        sym.local_qualname,
                        sym.line_span[0],
                        sym.decl_kind,
                        tuple(sorted(free)),
                    )
                )
            inputs.append(
                _ModuleGraphInput(
                    import_name=mod.import_name,
                    file_path=index.relpath(mod.source_path),
                    import_edges=mod.import_edges,
                    top_import_bindings=mod.top_import_bindings,
                    type_checking_imports=mod.type_checking_imports,
                    symbol_local_imports=mod.symbol_local_imports,
                    symbols=tuple(top_syms),
                )
            )
        repo_roots = frozenset(m.import_name.split(".", 1)[0] for m in inputs if m.import_name)
        return cls._build_from_inputs(inputs, repo_roots)

    @classmethod
    def from_parsed_modules(
        cls,
        modules: Sequence[ParsedModule],
    ) -> SymbolDependencyGraph:
        """Build the exact same symbol-level dependency graph from a `ParsedModuleSet`."""

        inputs: list[_ModuleGraphInput] = []
        for parsed in modules:
            edges, top_bindings, tc_imports, local_imports = _collect_imports(
                parsed.module, parsed.module_path_identity
            )
            free_facts = _DeclarationFreeNames()
            top_syms: list[tuple[str, int, str, tuple[str, ...]]] = []
            seen: set[str] = set()
            for stmt in parsed.module.body:
                names_and_kind = _top_level_stmt_symbols(stmt)
                for sym_name, line, decl_kind in names_and_kind:
                    if sym_name in seen:
                        continue
                    seen.add(sym_name)
                    top_syms.append(
                        (sym_name, line, decl_kind, free_facts.for_node(stmt))
                    )
            inputs.append(
                _ModuleGraphInput(
                    import_name=parsed.module_name,
                    file_path=parsed.file_path,
                    import_edges=edges,
                    top_import_bindings=tuple(sorted(top_bindings.items())),
                    type_checking_imports=tc_imports,
                    symbol_local_imports=local_imports,
                    symbols=tuple(top_syms),
                )
            )
        repo_roots = frozenset(m.import_name.split(".", 1)[0] for m in inputs if m.import_name)
        return cls._build_from_inputs(inputs, repo_roots)

    @classmethod
    def _build_from_inputs(
        cls,
        inputs: Sequence[_ModuleGraphInput],
        repo_roots: frozenset[str],
    ) -> SymbolDependencyGraph:
        nodes: dict[str, SymbolNode] = {}
        symbols_by_module_mut: dict[str, list[str]] = defaultdict(list)
        module_paths: dict[str, str] = {}
        bindings_by_module: dict[str, dict[str, str]] = {}
        tc_by_module: dict[str, frozenset[str]] = {}
        import_edges_by_module: dict[str, tuple[ImportEdgeTuple, ...]] = {}
        local_symbols_by_module: dict[str, set[str]] = defaultdict(set)

        for mod in inputs:
            module_paths[mod.import_name] = mod.file_path
            bindings_by_module[mod.import_name] = dict(mod.top_import_bindings)
            tc_by_module[mod.import_name] = frozenset(mod.type_checking_imports)
            import_edges_by_module[mod.import_name] = mod.import_edges
            for local_name, line, decl_kind, _free in mod.symbols:
                fqn = f"{mod.import_name}.{local_name}"
                nodes[fqn] = SymbolNode(
                    fqn=fqn,
                    module_name=mod.import_name,
                    symbol_name=local_name,
                    file_path=mod.file_path,
                    line=line,
                    decl_kind=decl_kind,
                )
                symbols_by_module_mut[mod.import_name].append(fqn)
                local_symbols_by_module[mod.import_name].add(local_name)

        known_modules = frozenset(module_paths)

        def _resolve_reexport(target: str) -> str:
            seen: set[str] = set()
            current = target
            while current not in nodes and current not in seen:
                seen.add(current)
                if "." not in current:
                    break
                mod_part, attr_part = current.rsplit(".", 1)
                mod_bindings = bindings_by_module.get(mod_part)
                if not mod_bindings:
                    break
                next_target = mod_bindings.get(attr_part)
                if not next_target:
                    break
                current = next_target
            return current

        outgoing_mut: dict[str, dict[str, SymbolEdge]] = defaultdict(dict)
        incoming_mut: dict[str, dict[str, SymbolEdge]] = defaultdict(dict)
        module_deps_mut: dict[str, dict[str, str]] = defaultdict(dict)
        direct_ext_mut: dict[str, set[str]] = defaultdict(set)

        def _record_target(
            source_fqn: str,
            raw_target: str,
            edge_kind: str,
        ) -> None:
            resolved = _resolve_reexport(raw_target)
            if resolved == source_fqn:
                return
            if resolved in nodes:
                existing = outgoing_mut[source_fqn].get(resolved)
                if existing is None or _edge_priority(edge_kind) < _edge_priority(existing.kind):
                    edge = SymbolEdge(source=source_fqn, target=resolved, kind=edge_kind)
                    outgoing_mut[source_fqn][resolved] = edge
                    incoming_mut[resolved][source_fqn] = edge
                return
            if resolved in known_modules:
                prev = module_deps_mut[source_fqn].get(resolved)
                if prev is None or _edge_priority(edge_kind) < _edge_priority(prev):
                    module_deps_mut[source_fqn][resolved] = edge_kind
                return
            # Check parent module for `from pkg.mod import attr` where attr isn't a top-level symbol
            if "." in resolved:
                parent_mod = resolved.rsplit(".", 1)[0]
                if parent_mod in known_modules:
                    prev = module_deps_mut[source_fqn].get(parent_mod)
                    if prev is None or _edge_priority(edge_kind) < _edge_priority(prev):
                        module_deps_mut[source_fqn][parent_mod] = edge_kind
                    return
            root = resolved.split(".", 1)[0]
            if root and root not in (_STDLIB_ROOTS | repo_roots):
                direct_ext_mut[source_fqn].add(root)

        for mod in inputs:
            mod_name = mod.import_name
            mod_bindings = bindings_by_module[mod_name]
            mod_tc = tc_by_module[mod_name]
            mod_local_syms = local_symbols_by_module[mod_name]
            local_imports_by_sym: dict[str, list[str]] = defaultdict(list)
            for sym_local, target in mod.symbol_local_imports:
                local_imports_by_sym[sym_local].append(target)

            for local_name, _line, _kind, free_names in mod.symbols:
                source_fqn = f"{mod_name}.{local_name}"
                for name in free_names:
                    if name == local_name:
                        continue
                    if name in mod_local_syms:
                        target_fqn = f"{mod_name}.{name}"
                        edge = SymbolEdge(source=source_fqn, target=target_fqn, kind="same_module")
                        outgoing_mut[source_fqn][target_fqn] = edge
                        incoming_mut[target_fqn][source_fqn] = edge
                        continue
                    bound = mod_bindings.get(name)
                    if bound is not None:
                        bound_mod = bound if bound in known_modules else bound.rsplit(".", 1)[0]
                        kind = "type_checking" if bound_mod in mod_tc else "runtime"
                        _record_target(source_fqn, bound, kind)
                for local_target in local_imports_by_sym.get(local_name, ()):
                    _record_target(source_fqn, local_target, "local")

        return cls(
            nodes=nodes,
            symbols_by_module={m: tuple(sorted(syms)) for m, syms in symbols_by_module_mut.items()},
            module_paths=module_paths,
            outgoing_edges={
                s: tuple(sorted(edges.values(), key=lambda e: e.target))
                for s, edges in outgoing_mut.items()
            },
            incoming_edges={
                s: tuple(sorted(edges.values(), key=lambda e: e.source))
                for s, edges in incoming_mut.items()
            },
            module_deps_by_symbol={
                s: tuple(sorted(deps.items())) for s, deps in module_deps_mut.items()
            },
            direct_external_roots={s: frozenset(roots) for s, roots in direct_ext_mut.items()},
            module_import_edges=import_edges_by_module,
            module_type_checking_imports=tc_by_module,
        )

    def _compute_transitive_closures(self) -> None:
        if self._transitive_external_cache is not None:
            return
        all_syms = sorted(self.nodes)
        adj = {
            s: tuple(e.target for e in self.outgoing_edges.get(s, ()))
            for s in all_syms
        }
        sccs = _tarjan_sccs(all_syms, adj)
        scc_of: dict[str, int] = {}
        for idx, scc in enumerate(sccs):
            for s in scc:
                scc_of[s] = idx

        # Tarjan returns SCCs in reverse topological order (sinks first!).
        scc_ext: list[set[str]] = []
        scc_reach: list[set[str]] = []
        for idx, scc in enumerate(sccs):
            ext: set[str] = set()
            reach: set[str] = set(scc)
            for s in scc:
                ext.update(self.direct_external_roots.get(s, ()))
                for e in self.outgoing_edges.get(s, ()):
                    dep_scc = scc_of[e.target]
                    if dep_scc != idx:
                        ext.update(scc_ext[dep_scc])
                        reach.update(scc_reach[dep_scc])
            scc_ext.append(ext)
            scc_reach.append(reach)

        # Reverse pass (sources first) for transitive callers.
        scc_callers: list[set[str]] = [set() for _ in sccs]
        for idx in range(len(sccs) - 1, -1, -1):
            scc = sccs[idx]
            callers = scc_callers[idx]
            if len(scc) > 1:
                callers.update(scc)
            for s in scc:
                for e in self.incoming_edges.get(s, ()):
                    src_scc = scc_of[e.source]
                    if src_scc != idx:
                        callers.add(e.source)
                        callers.update(scc_callers[src_scc])

        self._transitive_external_cache = {
            s: frozenset(scc_ext[scc_of[s]]) for s in all_syms
        }
        self._transitive_symbols_cache = {
            s: frozenset(scc_reach[scc_of[s]] - {s}) for s in all_syms
        }
        self._transitive_callers_cache = {
            s: frozenset(scc_callers[scc_of[s]] - {s}) for s in all_syms
        }

    def transitive_external_roots(self, symbol_fqn: str) -> frozenset[str]:
        self._compute_transitive_closures()
        assert self._transitive_external_cache is not None
        return self._transitive_external_cache.get(symbol_fqn, frozenset())

    def transitive_dependencies(self, symbol_fqn: str) -> frozenset[str]:
        self._compute_transitive_closures()
        assert self._transitive_symbols_cache is not None
        return self._transitive_symbols_cache.get(symbol_fqn, frozenset())

    def transitive_callers(self, symbol_fqn: str) -> frozenset[str]:
        self._compute_transitive_closures()
        assert self._transitive_callers_cache is not None
        return self._transitive_callers_cache.get(symbol_fqn, frozenset())

    def classify_file_scc(self, file_scc: Sequence[str]) -> CycleClassification:
        """Separate a file-level import SCC into co-location-only vs true semantic symbol cycles."""

        scc_mods = frozenset(file_scc)
        sub_syms = sorted(
            sym for mod in scc_mods for sym in self.symbols_by_module.get(mod, ())
        )
        sub_set = frozenset(sub_syms)
        sub_adj: dict[str, tuple[str, ...]] = {}
        cross_edges: list[SymbolEdge] = []
        for s in sub_syms:
            targets: list[str] = []
            s_mod = self.nodes[s].module_name
            for edge in self.outgoing_edges.get(s, ()):
                if edge.target in sub_set:
                    targets.append(edge.target)
                    if self.nodes[edge.target].module_name != s_mod:
                        cross_edges.append(edge)
            sub_adj[s] = tuple(targets)
        sym_sccs = tuple(
            scc for scc in _tarjan_sccs(sub_syms, sub_adj) if len(scc) > 1
        )
        return CycleClassification(
            file_scc=tuple(sorted(scc_mods)),
            is_colocation_only=not sym_sccs,
            semantic_symbol_sccs=sym_sccs,
            cross_module_symbol_edges=tuple(
                sorted(cross_edges, key=lambda e: (e.source, e.target))
            ),
        )

    def module_bridge_summary(
        self,
        module_name: str,
        *,
        is_upper_symbol: Callable[[str], bool],
        is_upper_module: Callable[[str], bool],
        forbid_externals: frozenset[str] = frozenset(),
    ) -> ModuleBridgeSummary:
        """Partition one module's top-level symbols into clean vs bridge symbols."""

        clean: list[str] = []
        bridges: list[str] = []
        reasons: dict[str, tuple[str, ...]] = {}
        for sym in self.symbols_by_module.get(module_name, ()):
            sym_reasons: list[str] = []
            ext_hits = sorted(self.transitive_external_roots(sym) & forbid_externals)
            if ext_hits:
                sym_reasons.extend(f"external:{ext}" for ext in ext_hits)
            upper_deps = sorted(
                dep
                for dep in self.transitive_dependencies(sym)
                if is_upper_symbol(dep) and self.nodes[dep].module_name != module_name
            )
            if upper_deps:
                sym_reasons.extend(upper_deps[:4])
            for dep_mod, _kind in self.module_deps_by_symbol.get(sym, ()):
                if is_upper_module(dep_mod) and dep_mod != module_name:
                    sym_reasons.append(f"module:{dep_mod}")
            if sym_reasons:
                bridges.append(sym)
                reasons[sym] = tuple(dict.fromkeys(sym_reasons))
            else:
                clean.append(sym)
        return ModuleBridgeSummary(
            module_name=module_name,
            file_path=self.module_paths.get(module_name, ""),
            clean_symbols=tuple(clean),
            bridge_symbols=tuple(bridges),
            bridge_reasons=reasons,
        )

    def evaluate_strata(
        self,
        stratum_graph: StratumGraph,
    ) -> dict[str, SymbolStratumBounds]:
        """Compute `min_legal_strata`, `max_caller_strata`, and `feasible_strata` for every symbol."""

        if not stratum_graph.has_strata:
            return {}
        self._compute_transitive_closures()
        results: dict[str, SymbolStratumBounds] = {}
        for fqn, node in self.nodes.items():
            declared = stratum_graph.stratum_for_module(node.module_name)
            dep_strata: set[str] = set()
            for dep in self.transitive_dependencies(fqn):
                dep_s = stratum_graph.stratum_for_module(self.nodes[dep].module_name)
                if dep_s is not None:
                    dep_strata.add(dep_s)
            for dep_mod, _kind in self.module_deps_by_symbol.get(fqn, ()):
                dep_s = stratum_graph.stratum_for_module(dep_mod)
                if dep_s is not None:
                    dep_strata.add(dep_s)
            caller_strata: set[str] = set()
            for caller in self.transitive_callers(fqn):
                caller_s = stratum_graph.stratum_for_module(self.nodes[caller].module_name)
                if caller_s is not None:
                    caller_strata.add(caller_s)
            ext_roots = self.transitive_external_roots(fqn)
            dep_frozen = frozenset(dep_strata)
            caller_frozen = frozenset(caller_strata)
            feasible = stratum_graph.feasible_strata(dep_frozen, ext_roots, caller_frozen)
            has_constraints = bool(dep_frozen or ext_roots or caller_frozen)
            inverted = has_constraints and not feasible
            misplaced = (
                not inverted
                and declared is not None
                and bool(feasible)
                and declared not in feasible
            )
            results[fqn] = SymbolStratumBounds(
                symbol=node,
                declared_stratum=declared,
                min_legal_strata=stratum_graph.min_legal_strata(dep_frozen, ext_roots),
                max_caller_strata=stratum_graph.max_caller_strata(caller_frozen),
                feasible_strata=feasible,
                transitive_dep_strata=dep_frozen,
                transitive_caller_strata=caller_frozen,
                transitive_external_roots=ext_roots,
                is_inverted=inverted,
                is_misplaced=misplaced,
            )
        return results

    def plan_boundary(
        self,
        *,
        lower_prefixes: Sequence[str],
        upper_prefixes: Sequence[str],
        forbid_externals: frozenset[str] = frozenset(),
        lower_label: str = "lower",
        upper_label: str = "upper",
    ) -> BoundaryPlan:
        """Partition a lower/upper boundary into pure hoists, mixed-file splits, and min-cut seams."""

        lower_mods = frozenset(
            mod
            for mod in self.module_paths
            if any(module_matches_prefix(mod, p) for p in lower_prefixes)
        )
        upper_mods = frozenset(
            mod
            for mod in self.module_paths
            if mod not in lower_mods
            and any(module_matches_prefix(mod, p) for p in upper_prefixes)
        )

        # Determine which symbols are intrinsically upper-bound vs lower-clean.
        # If forbid_externals is provided, any symbol transitively touching a banned external
        # is upper-bound; otherwise, any symbol in upper_mods that depends on another upper module
        # (or has a non-hoistable upper dep) is upper-bound, while self-contained upper leaves
        # are hoistable!
        def _is_forbidden_tainted(sym: str) -> bool:
            return bool(self.transitive_external_roots(sym) & forbid_externals)

        upper_syms_all = frozenset(
            sym for mod in upper_mods for sym in self.symbols_by_module.get(mod, ())
        )
        lower_syms_all = frozenset(
            sym for mod in lower_mods for sym in self.symbols_by_module.get(mod, ())
        )

        if forbid_externals:
            upper_bound_syms = frozenset(
                sym for sym in self.nodes if _is_forbidden_tainted(sym)
            )
        else:
            # Without external bans, an upper-module symbol is upper-bound if it depends on
            # any symbol in a DIFFERENT upper module (or is part of a cycle in upper).
            upper_bound_mut: set[str] = set()
            for sym in upper_syms_all:
                s_mod = self.nodes[sym].module_name
                has_other_upper = any(
                    dep in upper_syms_all and self.nodes[dep].module_name != s_mod
                    for dep in self.transitive_dependencies(sym)
                ) or any(
                    dep_mod in upper_mods and dep_mod != s_mod
                    for dep_mod, _kind in self.module_deps_by_symbol.get(sym, ())
                )
                if has_other_upper:
                    upper_bound_mut.add(sym)
            upper_bound_syms = frozenset(upper_bound_mut)

        # Classify upper modules into pure hoists vs mixed-file splits.
        # Also detect bridge symbols inside lower modules!
        pure_hoists: list[ModuleBridgeSummary] = []
        mixed_splits: list[ModuleBridgeSummary] = []
        bridge_in_lower: list[ModuleBridgeSummary] = []

        # Which upper modules are actually imported/used by lower (or in upper)?
        lower_touched_upper_mods: set[str] = set()
        for sym in lower_syms_all:
            for dep in self.transitive_dependencies(sym):
                dep_mod = self.nodes[dep].module_name
                if dep_mod in upper_mods:
                    lower_touched_upper_mods.add(dep_mod)
            for dep_mod, _kind in self.module_deps_by_symbol.get(sym, ()):
                if dep_mod in upper_mods:
                    lower_touched_upper_mods.add(dep_mod)

        for mod in sorted(upper_mods):
            syms = self.symbols_by_module.get(mod, ())
            if not syms:
                continue
            summary = self.module_bridge_summary(
                mod,
                is_upper_symbol=lambda s: s in upper_bound_syms,
                is_upper_module=lambda m: (m in upper_mods) if not forbid_externals else False,
                forbid_externals=forbid_externals,
            )
            if not summary.bridge_symbols:
                pure_hoists.append(summary)
            elif summary.clean_symbols:
                mixed_splits.append(summary)

        for mod in sorted(lower_mods):
            syms = self.symbols_by_module.get(mod, ())
            if not syms:
                continue
            summary = self.module_bridge_summary(
                mod,
                is_upper_symbol=lambda s: (s in upper_syms_all) or (s in upper_bound_syms),
                is_upper_module=lambda m: m in upper_mods,
                forbid_externals=forbid_externals,
            )
            if summary.bridge_symbols:
                bridge_in_lower.append(summary)
                if summary.clean_symbols:
                    mixed_splits.append(summary)

        # Bucket 3: Exact minimum vertex cut (Dinic max-flow) between lower-retained
        # callers and direct upper/forbidden-external sinks. Standalone movable bridges
        # (0 callers in lower) belong in Bucket 2 (mixed-file splits / moves), not ABC seams.
        def _is_direct_sink(sym: str) -> bool:
            if sym in upper_syms_all:
                return True
            if self.direct_external_roots.get(sym, frozenset()) & forbid_externals:
                return True
            if any(e.target in upper_syms_all for e in self.outgoing_edges.get(sym, ())):
                return True
            return any(
                dep_mod in upper_mods for dep_mod, _k in self.module_deps_by_symbol.get(sym, ())
            )

        lower_retained = frozenset(
            sym
            for sym in lower_syms_all
            if (not _is_direct_sink(sym))
            and not any(e.source in lower_syms_all for e in self.incoming_edges.get(sym, ()))
        )
        seams = self._min_vertex_cut_seams(
            lower_sources=lower_retained,
            upper_sinks=upper_syms_all,
            upper_mods=upper_mods,
            forbid_externals=forbid_externals,
        )

        # Classify any file-level cycles spanning lower <-> upper.
        file_adj: dict[str, set[str]] = defaultdict(set)
        relevant_mods = lower_mods | upper_mods
        for mod in relevant_mods:
            for target_mod, _names, _line, _top in self.module_import_edges.get(mod, ()):
                if target_mod in relevant_mods and target_mod != mod:
                    file_adj[mod].add(target_mod)
        file_sccs = _tarjan_sccs(
            sorted(relevant_mods),
            {m: tuple(sorted(file_adj.get(m, ()))) for m in relevant_mods},
        )
        coloc: list[CycleClassification] = []
        semantic: list[CycleClassification] = []
        for scc in file_sccs:
            if len(scc) <= 1:
                continue
            scc_set = frozenset(scc)
            if scc_set.isdisjoint(lower_mods) or scc_set.isdisjoint(upper_mods):
                continue
            classified = self.classify_file_scc(scc)
            if classified.is_colocation_only:
                coloc.append(classified)
            else:
                semantic.append(classified)

        # Sort pure_hoists with lower-touched modules first, then by symbol count desc.
        pure_hoists.sort(
            key=lambda m: (m.module_name not in lower_touched_upper_mods, -m.total_symbols, m.module_name)
        )
        mixed_splits.sort(key=lambda m: (-len(m.clean_symbols), m.module_name))
        bridge_in_lower.sort(key=lambda m: (len(m.bridge_symbols), m.module_name))

        return BoundaryPlan(
            lower_label=lower_label,
            upper_label=upper_label,
            forbid_externals=tuple(sorted(forbid_externals)),
            pure_hoists=tuple(pure_hoists),
            mixed_file_splits=tuple(mixed_splits),
            inversion_seams=tuple(seams),
            bridge_modules_in_lower=tuple(bridge_in_lower),
            colocation_cycles=tuple(coloc),
            semantic_cycles=tuple(semantic),
        )

    def _min_vertex_cut_seams(
        self,
        *,
        lower_sources: frozenset[str],
        upper_sinks: frozenset[str],
        upper_mods: frozenset[str],
        forbid_externals: frozenset[str],
    ) -> list[InversionSeam]:
        """Compute the globally minimum set of seam symbols separating lower_sources from upper_sinks."""

        # Active sources: lower symbols that actually reach an upper sink or forbidden external.
        active_sources = sorted(
            s
            for s in lower_sources
            if (self.transitive_dependencies(s) & upper_sinks)
            or (self.direct_external_roots.get(s, frozenset()) & forbid_externals)
            or any(dep_mod in upper_mods for dep_mod, _k in self.module_deps_by_symbol.get(s, ()))
        )
        if not active_sources:
            return []

        # Collect subgraph of nodes on paths from active_sources to upper_sinks.
        fwd_reach: set[str] = set()
        queue: deque[str] = deque(active_sources)
        while queue:
            cur = queue.popleft()
            if cur in fwd_reach:
                continue
            fwd_reach.add(cur)
            for edge in self.outgoing_edges.get(cur, ()):
                if edge.target not in fwd_reach:
                    queue.append(edge.target)

        active_sinks = {
            s
            for s in fwd_reach
            if (s in upper_sinks)
            or (self.direct_external_roots.get(s, frozenset()) & forbid_externals)
            or any(dep_mod in upper_mods for dep_mod, _k in self.module_deps_by_symbol.get(s, ()))
        }
        if not active_sinks:
            return []

        # Backward reachability from active_sinks within fwd_reach.
        sub_nodes_set: set[str] = set()
        bqueue: deque[str] = deque(active_sinks)
        while bqueue:
            cur = bqueue.popleft()
            if cur in sub_nodes_set:
                continue
            sub_nodes_set.add(cur)
            for edge in self.incoming_edges.get(cur, ()):
                if edge.source in fwd_reach and edge.source not in sub_nodes_set:
                    bqueue.append(edge.source)

        sub_nodes = sorted(sub_nodes_set)
        idx_of = {s: i for i, s in enumerate(sub_nodes)}
        n = len(sub_nodes)
        src_id = 2 * n
        snk_id = 2 * n + 1
        inf = n + 5

        dinic = _Dinic(2 * n + 2)
        for i, sym in enumerate(sub_nodes):
            v_in = 2 * i
            v_out = 2 * i + 1
            dinic.add_edge(v_in, v_out, 1)
            if sym in active_sources:
                dinic.add_edge(src_id, v_in, inf)
            if sym in active_sinks:
                dinic.add_edge(v_out, snk_id, inf)
            for edge in self.outgoing_edges.get(sym, ()):
                j = idx_of.get(edge.target)
                if j is not None:
                    dinic.add_edge(v_out, 2 * j, inf)

        dinic.max_flow(src_id, snk_id)
        reachable = dinic.reachable_from(src_id)

        seams: list[InversionSeam] = []
        for i, sym in enumerate(sub_nodes):
            if (2 * i) in reachable and (2 * i + 1) not in reachable:
                crossing = tuple(
                    sorted(
                        e.target
                        for e in self.outgoing_edges.get(sym, ())
                        if e.target in upper_sinks or e.target in sub_nodes_set
                    )
                )
                ext_hits = tuple(sorted(self.transitive_external_roots(sym) & forbid_externals))
                callers = tuple(
                    sorted(
                        c
                        for c in (self.transitive_callers(sym) | ({sym} if sym in lower_sources else set()))
                        if c in lower_sources
                    )
                )
                seams.append(
                    InversionSeam(
                        symbol=self.nodes[sym],
                        crossing_targets=crossing[:8],
                        forbidden_externals=ext_hits,
                        lower_callers=callers[:8],
                    )
                )
        seams.sort(key=lambda s: (s.symbol.file_path, s.symbol.line, s.symbol.fqn))
        return seams


class _Dinic:
    """Compact Dinic max-flow / min-cut solver for unit-capacity vertex-cut seam planning."""

    def __init__(self, n: int) -> None:
        self._n = n
        self._adj: list[list[list[int]]] = [[] for _ in range(n)]

    def add_edge(self, u: int, v: int, cap: int) -> None:
        fwd = [v, cap, len(self._adj[v])]
        rev = [u, 0, len(self._adj[u])]
        self._adj[u].append(fwd)
        self._adj[v].append(rev)

    def _bfs(self, src: int, snk: int) -> list[int]:
        level = [-1] * self._n
        level[src] = 0
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            for v, cap, _rev in self._adj[u]:
                if cap > 0 and level[v] < 0:
                    level[v] = level[u] + 1
                    q.append(v)
        return level

    def _dfs(
        self,
        u: int,
        snk: int,
        pushed: int,
        level: list[int],
        it: list[int],
    ) -> int:
        if u == snk or pushed == 0:
            return pushed
        edges = self._adj[u]
        while it[u] < len(edges):
            edge = edges[it[u]]
            v, cap, rev = edge
            if cap > 0 and level[v] == level[u] + 1:
                tr = self._dfs(v, snk, min(pushed, cap), level, it)
                if tr > 0:
                    edge[1] -= tr
                    self._adj[v][rev][1] += tr
                    return tr
            it[u] += 1
        return 0

    def max_flow(self, src: int, snk: int) -> int:
        flow = 0
        while True:
            level = self._bfs(src, snk)
            if level[snk] < 0:
                break
            it = [0] * self._n
            while True:
                pushed = self._dfs(src, snk, 10**9, level, it)
                if pushed == 0:
                    break
                flow += pushed
        return flow

    def reachable_from(self, src: int) -> set[int]:
        seen: set[int] = {src}
        q: deque[int] = deque([src])
        while q:
            u = q.popleft()
            for v, cap, _rev in self._adj[u]:
                if cap > 0 and v not in seen:
                    seen.add(v)
                    q.append(v)
        return seen


_EDGE_PRIORITY: dict[str, int] = {
    "same_module": 0,
    "runtime": 1,
    "local": 2,
    "type_checking": 3,
}


def _edge_priority(kind: str) -> int:
    return _EDGE_PRIORITY.get(kind, 3)


def _top_level_stmt_symbols(stmt: ast.stmt) -> tuple[tuple[str, int, str], ...]:
    """Extract top-level declared symbol `(name, line, decl_kind)` without isinstance chains."""

    class _Probe(ast.NodeVisitor):
        def __init__(self) -> None:
            self.found: list[tuple[str, int, str]] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self.found.append((node.name, node.lineno, "class"))

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self.found.append((node.name, node.lineno, "function"))

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self.found.append((node.name, node.lineno, "function"))

        def visit_Assign(self, node: ast.Assign) -> None:
            for target in node.targets:
                _collect_target_name(target, node.lineno, "binding", self.found)

        def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
            _collect_target_name(node.target, node.lineno, "binding", self.found)

        def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
            self.found.append((node.name.id, node.lineno, "type_alias"))

    probe = _Probe()
    probe.visit(stmt)
    return tuple(probe.found)


def _collect_target_name(
    target: ast.expr,
    lineno: int,
    decl_kind: str,
    out: list[tuple[str, int, str]],
) -> None:
    class _NameTarget(ast.NodeVisitor):
        def visit_Name(self, node: ast.Name) -> None:
            out.append((node.id, lineno, decl_kind))

    _NameTarget().visit(target)


__all__ = (
    "BoundaryPlan",
    "CycleClassification",
    "InversionSeam",
    "ModuleBridgeSummary",
    "SymbolDependencyGraph",
    "SymbolEdge",
    "SymbolNode",
    "SymbolStratumBounds",
)
