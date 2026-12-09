"""Dependency graph, call-site, slicing, adoption, producer, and file-context verbs for `nra query`."""

from __future__ import annotations

import argparse
import fnmatch
import re
from collections import Counter, defaultdict, deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.adoption_reach import (
    Adoption,
    AdoptionCells,
    AdoptionMatrixPage,
    ClassGraph,
    ConsumerUnit,
    UnitReach,
)
from nominal_refactor_advisor.import_cycle_cuts import (
    CycleCutEdge,
    TopLevelImportEdge,
    rank_scc_cut_edges,
)
from nominal_refactor_advisor.query_index import (
    QueryResult,
    RepositoryQueryIndex,
    _tarjan_sccs,
)
from nominal_refactor_advisor.query_records import (
    QueryClassRecord,
    QueryModuleRecord,
    QuerySymbolRecord,
    _is_receiver_param_name,
    _matches_subtrees,
    _normalize_subtree_prefixes,
    is_public_concrete_callable,
)
from nominal_refactor_advisor.query_report_rows import (
    CapabilityReportRow,
    QueryReportRow,
)
from nominal_refactor_advisor.query_verbs_structure import (
    QueryVerb,
    _BatchTargetQueryVerb,
)
from nominal_refactor_advisor.role_suffixes import (
    EXTERNAL_NON_FAMILY_BASES,
    VISITOR_BASE_NAMES,
    is_non_dunder_method,
    trailing_role_suffix,
)


@dataclass(frozen=True, slots=True)
class _SliceSccRecord:
    """Typed strongly-connected-component summary for `nra query slice`."""

    scc_id: int
    symbols: tuple[str, ...]
    lines: int
    external_refs: int
    deps: tuple[int, ...]
    is_leaf: bool

    def to_payload(self) -> dict[str, object]:
        return {
            "id": self.scc_id,
            "symbols": list(self.symbols),
            "lines": self.lines,
            "external_refs": self.external_refs,
            "deps": list(self.deps),
            "is_leaf": self.is_leaf,
        }


class DepsQueryVerb(QueryVerb):
    verb_name = "deps"
    help_text = "Direct/transitive upstream and downstream module dependencies & cycles"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or path")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        parser.add_argument(
            "--transitive",
            action="store_true",
            help="List full transitive upstream closure",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        upstream, downstream = index.internal_graph(include_local=args.include_local)
        direct_up = upstream.get(mod.import_name, ())
        direct_down = downstream.get(mod.import_name, ())
        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        transitive_up = sorted(k for k in paths if k != mod.import_name)

        sccs = _tarjan_sccs(list(upstream.keys()), upstream)
        cycle_scc: tuple[str, ...] = ()
        for scc in sccs:
            if mod.import_name in scc and len(scc) > 1:
                cycle_scc = scc
                break

        rel_file = index.relpath(mod.source_path)
        lines = [
            f"MODULE {mod.import_name} ({rel_file})",
            f"  direct upstream ({len(direct_up)}): {', '.join(direct_up) if direct_up else '(none)'}",
            f"  direct downstream ({len(direct_down)}): {', '.join(direct_down[:20]) if direct_down else '(none)'}"
            + (f" (+{len(direct_down) - 20} more)" if len(direct_down) > 20 else ""),
            f"  transitive upstream: {len(transitive_up)} modules",
            f"  direct external roots ({len(mod.external_roots)}): {', '.join(mod.external_roots) if mod.external_roots else '(none)'}",
        ]
        cut_edges: tuple[CycleCutEdge, ...] = ()
        if cycle_scc:
            lines.append(
                f"  CYCLE SCC ({len(cycle_scc)} modules): {', '.join(cycle_scc)}"
            )
            scc_set = frozenset(cycle_scc)
            scc_adj = {m: frozenset(upstream.get(m, ())) for m in cycle_scc}
            scc_edge_imports_mut: dict[tuple[str, str], list[TopLevelImportEdge]] = defaultdict(list)
            scc_aliases: dict[str, frozenset[str]] = {}
            scc_markers: dict[str, frozenset[str]] = {}
            by_name = index.modules_by_name
            for m_name in cycle_scc:
                rec = by_name.get(m_name)
                if rec is None:
                    continue
                if rec.type_aliases:
                    scc_aliases[m_name] = frozenset(rec.type_aliases)
                if rec.marker_classes:
                    scc_markers[m_name] = frozenset(rec.marker_classes)
                for target, imported_names, lineno, is_top_level in rec.import_edges:
                    if not args.include_local and not is_top_level:
                        continue
                    if target in scc_set and target != m_name:
                        scc_edge_imports_mut[(m_name, target)].append(
                            TopLevelImportEdge(
                                target=target,
                                lineno=lineno,
                                members=imported_names,
                                is_import_from=bool(imported_names),
                            )
                        )
            cut_edges = rank_scc_cut_edges(
                scc_modules=cycle_scc,
                adj=scc_adj,
                edge_imports={
                    pair: tuple(items) for pair, items in scc_edge_imports_mut.items()
                },
                type_aliases_by_module=scc_aliases,
                marker_classes_by_module=scc_markers,
                limit=5,
            )
            if cut_edges:
                lines.append(f"  cheapest cut edges ({len(cut_edges)}):")
                for edge in cut_edges:
                    lines.append(f"    {edge.format_prescription()}")
        else:
            lines.append("  cycle scc: acyclic")

        if args.transitive and transitive_up:
            lines.append("  transitive upstream paths:")
            for target_mod in transitive_up:
                lines.append(f"    {' -> '.join(paths[target_mod])}")

        payload: dict[str, object] = {
            "module": mod.import_name,
            "file": rel_file,
            "direct_upstream": list(direct_up),
            "direct_downstream": list(direct_down),
            "transitive_upstream": transitive_up,
            "direct_external_roots": list(mod.external_roots),
            "cycle_scc": list(cycle_scc),
            "cheapest_cut_edges": [edge.to_json_dict() for edge in cut_edges],
        }
        return QueryResult.from_lines(lines, payload)


class ExternalDepsQueryVerb(QueryVerb):
    verb_name = "external-deps"
    help_text = "Transitive third-party package roots and shortest import chains"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Module to inspect (omit when using --pkg for reverse lookup)",
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--pkg",
            default="",
            help="Filter to one third-party root (or reverse-find every importer across the repo)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports as well as top-level imports",
        )

    @classmethod
    def _target_is_root_override(cls, args: argparse.Namespace) -> bool:
        if not args.pkg or not args.target:
            return False
        if args.root != ".":
            return False
        return Path(args.target).is_dir()

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if cls._target_is_root_override(args):
            return Path(args.target)
        return Path(args.root)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        if args.pkg and (not args.target or cls._target_is_root_override(args)):
            return cls._reverse_pkg_lookup(index, args)

        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        paths = index.shortest_internal_paths(
            mod.import_name,
            include_local=args.include_local,
        )
        pkg_chains: dict[str, list[tuple[str, ...]]] = defaultdict(list)
        for reachable_mod, chain in paths.items():
            rec = index.modules_by_name.get(reachable_mod)
            if not rec:
                continue
            roots = rec.all_external_roots if args.include_local else rec.external_roots
            for ext in roots:
                if args.pkg and ext != args.pkg:
                    continue
                pkg_chains[ext].append(chain)

        sorted_pkgs = sorted(pkg_chains)
        lines = [
            f"EXTERNAL DEPS {mod.import_name} ({index.relpath(mod.source_path)})",
            f"  reachable internal modules: {len(paths)}",
            f"  transitive external roots ({len(sorted_pkgs)}): {', '.join(sorted_pkgs) if sorted_pkgs else '(none)'}",
        ]
        chains_json: dict[str, list[list[str]]] = {}
        for pkg in sorted_pkgs:
            chains = sorted(pkg_chains[pkg], key=lambda c: (len(c), c))
            shortest = chains[0]
            lines.append(
                f"  {pkg}  (via {len(chains)} module(s); shortest={len(shortest) - 1} hop(s)): {' -> '.join(shortest)}"
            )
            chains_json[pkg] = [list(c) for c in chains[:10]]

        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "reachable_internal_count": len(paths),
                "external_roots": sorted_pkgs,
                "chains": chains_json,
            },
        )

    @classmethod
    def _reverse_pkg_lookup(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        pkg = args.pkg
        direct_importers: list[tuple[str, str, int, bool]] = []
        for mod in index.modules:
            for target_mod, _names, lineno, is_top_level in mod.import_edges:
                if not args.include_local and not is_top_level:
                    continue
                if target_mod.split(".", 1)[0] == pkg:
                    direct_importers.append(
                        (
                            mod.import_name,
                            index.relpath(mod.source_path),
                            lineno,
                            is_top_level,
                        )
                    )
                    break

        _, downstream = index.internal_graph(include_local=args.include_local)
        tainted: set[str] = {m[0] for m in direct_importers}
        queue: deque[str] = deque(tainted)
        while queue:
            cur = queue.popleft()
            for dep in downstream.get(cur, ()):
                if dep not in tainted:
                    tainted.add(dep)
                    queue.append(dep)

        direct_importers.sort()
        lines = [
            f"EXTERNAL PACKAGE {pkg!r} in {index.root}",
            f"  direct importers ({len(direct_importers)}), transitive dependents ({len(tainted)}):",
        ]
        for mod_name, rel_file, lineno, is_top in direct_importers:
            scope_tag = "top-level" if is_top else "local"
            lines.append(f"    {mod_name}  ({rel_file}:{lineno})  [{scope_tag}]")

        return QueryResult.from_lines(
            lines,
            {
                "package": pkg,
                "direct_importers": [
                    {
                        "module": m[0],
                        "file": m[1],
                        "line": m[2],
                        "top_level": m[3],
                    }
                    for m in direct_importers
                ],
                "transitive_dependent_count": len(tainted),
            },
        )


class CallsQueryVerb(QueryVerb):
    verb_name = "calls"
    help_text = (
        "Cross-repo call sites (including external/tensor methods) & dotted attribute "
        "probes with loop-depth ranking"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            help=(
                "Comma-separated call/method names or dotted attribute probes "
                "(e.g. item,tolist,nonzero,cpu or config.hidden_size,config.num_hidden_layers)"
            ),
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict results to relative file/directory prefix (repeatable)",
        )
        parser.add_argument(
            "--in-loop",
            action="store_true",
            help="Only show sites inside for/async for/while/comprehension loops",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=80,
            help="Max matching sites to print (default: 80; 0=all)",
        )

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        if not targets:
            raise ValueError("Verb 'calls' requires at least one call target")
        return [cls.verb_name, ",".join(targets), root]

    @staticmethod
    def _matches_dotted(full_chain: str, token: str) -> bool:
        return full_chain == token or full_chain.endswith(f".{token}")

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        targets = tuple(
            dict.fromkeys(part.strip() for part in args.target.split(",") if part.strip())
        )
        if not targets:
            return QueryResult.not_found("call target", args.target, index.root)

        bare_targets = frozenset(tok for tok in targets if "." not in tok)
        dotted_targets = tuple(tok for tok in targets if "." in tok)
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        in_loop_only = bool(args.in_loop)

        hits: list[tuple[str, int, str, str, str, int, str]] = []
        called_dotted_keys: set[tuple[str, int, str]] = set()
        calls_by_path = index.call_sites_by_path
        fields_by_path = index.field_accesses_by_path if dotted_targets else {}

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if not _matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, callee_dotted, lineno, scope, loop_depth, expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if in_loop_only and loop_depth <= 0:
                    continue
                matched_target = ""
                if callee_leaf in bare_targets:
                    matched_target = callee_leaf
                else:
                    for tok in dotted_targets:
                        if cls._matches_dotted(callee_dotted, tok):
                            matched_target = tok
                            called_dotted_keys.add((rel_path, lineno, callee_dotted))
                            break
                if matched_target:
                    hits.append(
                        (rel_path, lineno, scope, matched_target, "call", loop_depth, expr)
                    )

            if dotted_targets:
                for (
                    fname,
                    lineno,
                    scope,
                    mode,
                    owner_hint,
                    loop_depth,
                    _receiver_type,
                    _receiver_chain,
                ) in fields_by_path.get(mod.source_path, ()):
                    if mode == "declare":
                        continue
                    if in_loop_only and loop_depth <= 0:
                        continue
                    full_chain = f"{owner_hint}.{fname}"
                    if (rel_path, lineno, full_chain) in called_dotted_keys:
                        continue
                    for tok in dotted_targets:
                        if cls._matches_dotted(full_chain, tok):
                            hits.append(
                                (
                                    rel_path,
                                    lineno,
                                    scope,
                                    tok,
                                    f"attr:{mode}",
                                    loop_depth,
                                    full_chain,
                                )
                            )
                            break

        hits.sort(key=lambda item: (-item[5], item[0], item[1], item[3], item[6]))
        in_loop_count = sum(1 for item in hits if item[5] > 0)
        counts_by_target: dict[str, int] = {tok: 0 for tok in targets}
        for item in hits:
            counts_by_target[item[3]] = counts_by_target.get(item[3], 0) + 1

        breakdown = ", ".join(f"{tok}={counts_by_target[tok]}" for tok in targets)
        scope_note = f" --in {','.join(subtrees)}" if subtrees else ""
        loop_note = " --in-loop" if in_loop_only else ""
        lines = [
            f"CALLS {','.join(targets)!r} in {index.root}{scope_note}{loop_note} "
            f"({len(hits)} sites, {in_loop_count} in-loop; {breakdown})"
        ]
        limit = args.limit
        shown = hits if limit <= 0 else hits[:limit]
        for rel_path, lineno, scope, matched_target, kind, loop_depth, expr in shown:
            loop_tag = f"[loop={loop_depth}]"
            lines.append(
                f"  {loop_tag:<8s} {rel_path}:{lineno}  in {scope}  :: {expr}  [{kind}]"
            )
        if limit > 0 and len(hits) > limit:
            lines.append(
                f"  ... +{len(hits) - limit} more (pass --limit 0 to show all)"
            )

        return QueryResult.from_lines(
            lines,
            {
                "targets": list(targets),
                "in_subtrees": list(subtrees),
                "in_loop_only": in_loop_only,
                "total": len(hits),
                "in_loop_count": in_loop_count,
                "counts_by_target": counts_by_target,
                "sites": [
                    {
                        "file": item[0],
                        "line": item[1],
                        "scope": item[2],
                        "target": item[3],
                        "kind": item[4],
                        "loop_depth": item[5],
                        "expr": item[6],
                    }
                    for item in hits
                ],
            },
        )


class SliceQueryVerb(QueryVerb):
    verb_name = "slice"
    help_text = "Intra-module declaration SCCs & extractable closures for monolith carving"

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or file path")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--min-lines",
            type=int,
            default=1,
            help="Only show SCCs with at least this many total lines (default: 1)",
        )
        parser.add_argument(
            "--full-sccs",
            action="store_true",
            help="List every symbol in each SCC instead of truncating after 6",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(args.target)
        if not mod:
            return QueryResult.not_found(
                "module",
                args.target,
                index.root,
                suggestions=index.suggest_modules(args.target),
            )

        sym_by_name: dict[str, QuerySymbolRecord] = {}
        attached_handlers: dict[str, list[QuerySymbolRecord]] = defaultdict(list)
        for sym in mod.symbols:
            if sym.registered_owner:
                attached_handlers[sym.registered_owner].append(sym)
            elif "." not in sym.local_qualname:
                sym_by_name[sym.local_qualname] = sym

        local_names = frozenset(sym_by_name)
        edges: dict[str, set[str]] = {name: set() for name in local_names}
        for name, sym in sym_by_name.items():
            combined_refs = set(sym.free_names)
            for handler in attached_handlers.get(name, ()):
                combined_refs.update(handler.free_names)
            for dep in combined_refs:
                if dep in local_names and dep != name:
                    edges[name].add(dep)

        sccs = _tarjan_sccs(list(local_names), edges)
        scc_index: dict[str, int] = {}
        for idx, scc in enumerate(sccs):
            for name in scc:
                scc_index[name] = idx

        ext_caller_counts: dict[str, int] = defaultdict(int)
        mod_prefix = f"{mod.import_name}."
        refs_by_path = index.references_by_path
        for other in index.modules:
            if other.import_name == mod.import_name:
                continue
            for target_sym, _line, _scope, _role, _expr in refs_by_path.get(
                other.source_path, ()
            ):
                if target_sym.startswith(mod_prefix):
                    top_sym = target_sym[len(mod_prefix) :].split(".", 1)[0]
                    if top_sym in local_names:
                        ext_caller_counts[top_sym] += 1

        rel_file = index.relpath(mod.source_path)
        total_lines = sum(
            s.stop_line - s.start_line + 1
            for s in mod.symbols
            if s.registered_owner or "." not in s.local_qualname
        )
        lines = [
            f"SLICE {mod.import_name} ({rel_file})",
            f"  declarations: {len(sym_by_name)} (+{sum(len(v) for v in attached_handlers.values())} @register handlers), {len(sccs)} SCCs (bottom-up leaf order), ~{total_lines} decl lines",
        ]
        scc_records: list[_SliceSccRecord] = []
        for idx, scc in enumerate(sccs):
            scc_lines = sum(
                sym_by_name[n].stop_line
                - sym_by_name[n].start_line
                + 1
                + sum(
                    h.stop_line - h.start_line + 1
                    for h in attached_handlers.get(n, ())
                )
                for n in scc
            )
            if scc_lines < args.min_lines:
                continue
            dep_sccs = tuple(
                sorted(
                    {
                        scc_index[d]
                        for n in scc
                        for d in edges[n]
                        if scc_index[d] != idx
                    }
                )
            )
            ext_refs = sum(ext_caller_counts.get(n, 0) for n in scc)
            if args.full_sccs or len(scc) <= 6:
                head_names = ", ".join(scc)
            else:
                head_names = f"{', '.join(scc[:6])} (+{len(scc) - 6} more)"
            deps_tag = (
                f"deps=[{','.join(f'#{d}' for d in dep_sccs)}]"
                if dep_sccs
                else "LEAF"
            )
            lines.append(
                f"  #{idx:<2d} ({len(scc):2d} sym, {scc_lines:4d}L, {ext_refs:3d} ext refs, {deps_tag}): {head_names}"
            )
            scc_records.append(
                _SliceSccRecord(
                    scc_id=idx,
                    symbols=tuple(scc),
                    lines=scc_lines,
                    external_refs=ext_refs,
                    deps=dep_sccs,
                    is_leaf=not dep_sccs,
                )
            )

        scc_payloads = [rec.to_payload() for rec in scc_records]
        extract_example: str | None = None
        if scc_records:
            leaf_sccs = [item for item in scc_records if item.is_leaf]
            sample_scc = max(
                leaf_sccs or scc_records,
                key=lambda item: item.lines,
            )
            sample_syms = sample_scc.symbols
            if sample_syms:
                roots_arg = ",".join(sample_syms[:4])
                src_path = Path(rel_file)
                dst_hint = src_path.with_name(f"{src_path.stem}_slice.py").as_posix()
                extract_example = (
                    f"nra codemod extract {rel_file} {dst_hint} "
                    f"--roots {roots_arg} [--stop BaseSym] [--apply]"
                )
                lines.append("")
                lines.append(
                    "Next (dry-run first, add --apply to write; zero TIME-3 re-export shims):"
                )
                lines.append(f"  {extract_example}")
                lines.append(
                    "Python (multi-stage, zero JSON): from nominal_refactor_advisor.codemod import "
                    "extract_symbol_closure, relocate_module, run_codemod"
                )

        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "declaration_count": len(sym_by_name),
                "scc_count": len(sccs),
                "sccs": scc_payloads,
                "extract_example_command": extract_example,
            },
        )


@dataclass(frozen=True)
class ZeroCallerCapabilityMethod(CapabilityReportRow):
    """One public concrete capability method with zero external callers."""

    method: str
    subclass_count: int


@dataclass(frozen=True)
class CapabilityAdoptionRow(CapabilityReportRow):
    """Adoption coverage of one capability class across consumer units."""

    total_units: int
    mro_units: tuple[str, ...]
    ref_units: tuple[str, ...]
    adopted_units: tuple[str, ...]
    missing_units: tuple[str, ...]

    @property
    def adopted_count(self) -> int:
        return len(self.adopted_units)

    def to_payload(self) -> dict[str, object]:
        return {**super().to_payload(), "adopted_count": self.adopted_count}


class AdoptionMatrixQueryVerb(QueryVerb):
    verb_name = "adoption-matrix"
    help_text = (
        "Capability x Consumer adoption skew matrix and 0-caller suitcase capability methods"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--consumers",
            dest="consumer_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help=(
                "Relative path prefix(es) for consumer modules/stages "
                "(repeatable or comma-separated, e.g. train_offbox/stages/)"
            ),
        )
        parser.add_argument(
            "--capabilities",
            default="*Capability,*Policy,*Mixin,*Controller",
            help=(
                "Comma-separated fnmatch globs for capability class names "
                '(default: "*Capability,*Policy,*Mixin,*Controller")'
            ),
        )
        parser.add_argument(
            "--consumer-base",
            dest="consumer_bases",
            action="append",
            default=[],
            metavar="CLASS",
            help=(
                "Use concrete leaf subclasses of the named base class(es) as consumer "
                "columns instead of subpackages under --consumers"
            ),
        )
        parser.add_argument(
            "--consumer-entry",
            dest="consumer_entries",
            action="append",
            default=[],
            metavar="[LABEL=]MODULE_PATH",
            help=(
                "Use one module as a consumer column (repeatable), e.g. "
                "vision=train_offbox/stages/vision/integrated_vision_stage.py. "
                "Takes precedence over --consumer-base and subtree units"
            ),
        )
        parser.add_argument(
            "--hops",
            type=int,
            default=2,
            help=(
                "How far to follow the classes a consumer names when asking whether it "
                "inherits a capability (default: 2; 0 = only the consumer's own classes)"
            ),
        )
        parser.add_argument(
            "--html",
            dest="html_path",
            default="",
            metavar="PATH",
            help="Also write the consumer x capability matrix as one HTML page",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max rows per section to print (default: 40; 0=all)",
        )

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        del targets
        return [cls.verb_name, root]

    @staticmethod
    def _normalize_consumer_prefixes(
        raw_values: Sequence[str],
        root_name: str,
    ) -> tuple[str, ...]:
        parts: list[str] = []
        for raw in raw_values:
            for item in raw.split(","):
                stripped = item.strip().replace("\\", "/").strip("/")
                if stripped:
                    parts.append(stripped)
        if not parts:
            return ()
        normalized: list[str] = []
        root_prefix = f"{root_name}/"
        for item in parts:
            normalized.append(item)
            if item == root_name:
                continue
            if item.startswith(root_prefix):
                tail = item[len(root_prefix) :].strip("/")
                if tail and tail not in normalized:
                    normalized.append(tail)
        return tuple(dict.fromkeys(normalized))

    @staticmethod
    def _matched_consumer_prefix(
        rel_path: str,
        prefixes: tuple[str, ...],
    ) -> str:
        norm = rel_path.replace("\\", "/").lstrip("./")
        for prefix in prefixes:
            if norm == prefix or norm.startswith(f"{prefix}/"):
                return prefix
        return ""

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        cap_globs = tuple(
            dict.fromkeys(
                part.strip()
                for part in str(args.capabilities).split(",")
                if part.strip()
            )
        )
        consumer_prefixes = cls._normalize_consumer_prefixes(
            args.consumer_subtrees,
            index.root.name,
        )
        consumer_base_names = tuple(
            dict.fromkeys(
                part.strip()
                for raw in args.consumer_bases
                for part in raw.split(",")
                if part.strip()
            )
        )

        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        capability_classes = sorted(
            (
                rec
                for rec in classes_by_fqn.values()
                if "." not in rec.local_qualname
                and not rec.short_name.startswith("_")
                and any(fnmatch.fnmatchcase(rec.short_name, pat) for pat in cap_globs)
            ),
            key=lambda rec: (rec.short_name, rec.fqn),
        )

        # Resolve consumer modules.
        consumer_modules: list[tuple[QueryModuleRecord, str]] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if consumer_prefixes:
                matched = cls._matched_consumer_prefix(rel_path, consumer_prefixes)
                if not matched:
                    continue
                consumer_modules.append((mod, matched))
            else:
                consumer_modules.append((mod, ""))

        consumer_source_paths = frozenset(mod.source_path for mod, _ in consumer_modules)

        # Build consumer units: either concrete leaves of --consumer-base or immediate sub-units under --consumers.
        unit_modules: dict[str, set[str]] = defaultdict(set)
        unit_classes: dict[str, set[str]] = defaultdict(set)
        unit_mode = "subtrees"
        consumer_entries = tuple(
            (label or Path(path).stem, path.replace("\\", "/").lstrip("./"))
            for label, _sep, path in (
                raw.rpartition("=") for raw in args.consumer_entries if raw.strip()
            )
        )
        if consumer_entries:
            unit_mode = "consumer-entry"
            modules_by_relpath = {
                index.relpath(mod.source_path).replace("\\", "/").lstrip("./"): mod
                for mod in index.modules
            }
            unknown_entries = [path for _label, path in consumer_entries if path not in modules_by_relpath]
            if unknown_entries:
                raise SystemExit(
                    f"adoption-matrix: no indexed module at {', '.join(unknown_entries)}"
                )
            for label, path in consumer_entries:
                entry_mod = modules_by_relpath[path]
                unit_modules[label].add(entry_mod.source_path)
                unit_classes[label].update(cls_rec.fqn for cls_rec in entry_mod.classes)
        elif consumer_base_names:
            unit_mode = "consumer-base"
            base_fqns: list[str] = []
            for base_name in consumer_base_names:
                for rec in index.find_classes(base_name):
                    if rec.fqn not in base_fqns:
                        base_fqns.append(rec.fqn)
            for base_fqn in base_fqns:
                for sub in index.all_subclasses(base_fqn):
                    if sub.is_abstract:
                        continue
                    if index.all_subclasses(sub.fqn):
                        continue
                    mod_rec = modules_by_name.get(sub.owner_module)
                    if consumer_prefixes and (
                        not mod_rec or mod_rec.source_path not in consumer_source_paths
                    ):
                        continue
                    unit_classes[sub.short_name].add(sub.fqn)
                    if mod_rec:
                        unit_modules[sub.short_name].add(mod_rec.source_path)
        else:
            for mod, matched_prefix in consumer_modules:
                rel_path = index.relpath(mod.source_path).replace("\\", "/").lstrip("./")
                remainder = (
                    rel_path[len(matched_prefix) :].lstrip("/")
                    if matched_prefix
                    else rel_path
                )
                if "/" in remainder:
                    unit_name = remainder.split("/", 1)[0]
                else:
                    stem = Path(remainder).stem
                    if stem == "__init__":
                        continue
                    unit_name = stem
                unit_modules[unit_name].add(mod.source_path)
                for cls_rec in mod.classes:
                    unit_classes[unit_name].add(cls_rec.fqn)

        consumer_unit_names = (
            tuple(label for label, _path in consumer_entries)
            if consumer_entries
            else tuple(sorted(set(unit_modules) | set(unit_classes)))
        )
        calls_by_path = index.call_sites_by_path
        refs_by_path = index.references_by_path
        fields_by_path = index.field_accesses_by_path

        # Precompute repo-wide and consumer-wide method call/reference/attribute indices.
        external_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        consumer_call_scopes_by_name: dict[str, set[tuple[str, str]]] = defaultdict(set)
        for mod in index.modules:
            in_consumers = mod.source_path in consumer_source_paths
            for callee_leaf, _dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                key = (mod.import_name, scope)
                external_call_scopes_by_name[callee_leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[callee_leaf].add(key)
            for target_sym, _ln, scope, _role, _expr in refs_by_path.get(
                mod.source_path, ()
            ):
                leaf = target_sym.rsplit(".", 1)[-1]
                key = (mod.import_name, scope)
                external_call_scopes_by_name[leaf].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[leaf].add(key)
            for (
                fname,
                _ln,
                scope,
                mode,
                _owner_hint,
                _depth,
                _receiver_type,
                _receiver_chain,
            ) in fields_by_path.get(mod.source_path, ()):
                if mode not in {"read", "write"}:
                    continue
                key = (mod.import_name, scope)
                external_call_scopes_by_name[fname].add(key)
                if in_consumers:
                    consumer_call_scopes_by_name[fname].add(key)

        declared_callables_by_fqn: dict[str, frozenset[str]] = {
            cls_fqn: frozenset(
                m_name for m_name, _kind, _ln, _sig, _abs, is_call in cls_rec.members if is_call
            )
            for cls_fqn, cls_rec in classes_by_fqn.items()
        }

        # Precompute per-unit adopted class FQNs (via MRO of unit classes + direct references in unit modules).
        unit_mro_fqns: dict[str, set[str]] = defaultdict(set)
        unit_ref_fqns: dict[str, set[str]] = defaultdict(set)
        for unit_name in consumer_unit_names:
            for cls_fqn in unit_classes.get(unit_name, ()):
                for anc_fqn in index.c3_mro(cls_fqn):
                    unit_mro_fqns[unit_name].add(anc_fqn)
            for src_path in unit_modules.get(unit_name, ()):
                for target_sym, _ln, _scope, _role, _expr in refs_by_path.get(
                    src_path, ()
                ):
                    unit_ref_fqns[unit_name].add(target_sym)

        # 1. 0-caller "suitcase" capability methods.
        zero_caller_rows: list[ZeroCallerCapabilityMethod] = []
        for cap in capability_classes:
            subclasses = index.all_subclasses(cap.fqn)
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            own_scope_prefix = f"{cap.local_qualname}."
            cap_mro_ancestors = index.c3_mro(cap.fqn)[1:]
            for member_name, kind, lineno, _sig, is_abs, is_callable in cap.members:
                if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
                    continue
                if kind == "property":
                    continue
                # Polymorphic leaf override: callers target the declaring base in MRO.
                if any(
                    member_name in declared_callables_by_fqn.get(anc_fqn, ())
                    for anc_fqn in cap_mro_ancestors
                ):
                    continue
                ext_scopes = external_call_scopes_by_name.get(member_name, set())
                non_self_ext = [
                    (mod_name, scope)
                    for mod_name, scope in ext_scopes
                    if not (
                        mod_name == cap.owner_module
                        and (scope == cap.local_qualname or scope.startswith(own_scope_prefix))
                    )
                ]
                if non_self_ext:
                    continue
                zero_caller_rows.append(
                    ZeroCallerCapabilityMethod(
                        capability=cap.short_name,
                        capability_fqn=cap.fqn,
                        method=member_name,
                        location=f"{cap_rel}:{lineno}",
                        subclass_count=len(subclasses),
                    )
                )
        zero_caller_rows.sort(
            key=lambda row: (-row.subclass_count, row.capability, row.method)
        )

        # 2. Partial-adoption skew matrix (Capability x Consumer unit).
        partial_rows: list[CapabilityAdoptionRow] = []
        full_rows: list[CapabilityAdoptionRow] = []
        unadopted_rows: list[CapabilityAdoptionRow] = []
        total_units = len(consumer_unit_names)

        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            mro_units = tuple(
                u for u in consumer_unit_names if cap.fqn in unit_mro_fqns[u]
            )
            ref_units = tuple(
                u
                for u in consumer_unit_names
                if u not in mro_units and cap.fqn in unit_ref_fqns[u]
            )
            adopted = tuple(sorted(set(mro_units) | set(ref_units)))
            missing = tuple(u for u in consumer_unit_names if u not in adopted)
            row = CapabilityAdoptionRow(
                capability=cap.short_name,
                capability_fqn=cap.fqn,
                location=f"{cap_rel}:{cap.line_span[0]}",
                total_units=total_units,
                mro_units=mro_units,
                ref_units=ref_units,
                adopted_units=adopted,
                missing_units=missing,
            )
            if not adopted:
                unadopted_rows.append(row)
            elif len(adopted) == total_units:
                full_rows.append(row)
            else:
                partial_rows.append(row)

        partial_rows.sort(key=lambda row: (-row.adopted_count, row.capability))

        limit = int(args.limit)
        lines = [
            f"ADOPTION-MATRIX root={index.root} mode={unit_mode}",
            (
                f"  capabilities={len(capability_classes)} (globs={','.join(cap_globs)}) "
                f"| consumer_units={total_units} ({', '.join(consumer_unit_names[:12])}"
                f"{' ...' if total_units > 12 else ''})"
            ),
            (
                f"  summary: zero_caller_methods={len(zero_caller_rows)} | "
                f"partial_adoption={len(partial_rows)} | full_adoption={len(full_rows)} | "
                f"unadopted={len(unadopted_rows)}"
            ),
        ]

        lines.append("")
        lines.append(f"ZERO-CALLER CAPABILITY METHODS (SUITCASES) ({len(zero_caller_rows)}):")
        shown_zero = zero_caller_rows if limit <= 0 else zero_caller_rows[:limit]
        for zero_row in shown_zero:
            lines.append(
                f"  {zero_row.capability}.{zero_row.method}  ({zero_row.location}, "
                f"inherited_by={zero_row.subclass_count}, external_callers=0)"
            )
        if limit > 0 and len(zero_caller_rows) > limit:
            lines.append(
                f"  ... +{len(zero_caller_rows) - limit} more (pass --limit 0 to expand)"
            )

        lines.append("")
        lines.append(f"PARTIAL-ADOPTION SKEW ({len(partial_rows)}):")
        shown_partial = partial_rows if limit <= 0 else partial_rows[:limit]
        for adopt_row in shown_partial:
            adopted_str = ", ".join(adopt_row.adopted_units[:6])
            missing_str = ", ".join(adopt_row.missing_units[:6])
            missing_more = (
                f" (+{len(adopt_row.missing_units) - 6})"
                if len(adopt_row.missing_units) > 6
                else ""
            )
            lines.append(
                f"  {adopt_row.adopted_count}/{adopt_row.total_units}  {adopt_row.capability} "
                f"({adopt_row.location})  has=[{adopted_str}]  missing=[{missing_str}{missing_more}]"
            )
        if limit > 0 and len(partial_rows) > limit:
            lines.append(
                f"  ... +{len(partial_rows) - limit} more (pass --limit 0 to expand)"
            )

        # 3. Inherited-versus-hand-wired cells (Capability x Consumer unit, by reach).
        named_in_module: dict[str, set[str]] = defaultdict(set)
        named_in_class: dict[str, set[str]] = defaultdict(set)
        for mod in index.modules:
            scopes = sorted((cls_rec.fqn for cls_rec in mod.classes), key=len, reverse=True)
            for target_sym, _ln, scope, role, _expr in refs_by_path.get(mod.source_path, ()):
                if role == "base" or target_sym not in classes_by_fqn:
                    continue
                named_in_module[mod.source_path].add(target_sym)
                for owner_fqn in scopes:
                    if scope == owner_fqn or scope.startswith(f"{owner_fqn}."):
                        named_in_class[owner_fqn].add(target_sym)
                        break
        mro_cache: dict[str, tuple[str, ...]] = {}

        def _cached_mro(fqn: str) -> tuple[str, ...]:
            cached_mro = mro_cache.get(fqn)
            if cached_mro is None:
                cached_mro = index.c3_mro(fqn)
                mro_cache[fqn] = cached_mro
            return cached_mro

        class_graph = ClassGraph(
            lineage=_cached_mro,
            named_in_class={fqn: frozenset(named) for fqn, named in named_in_class.items()},
            named_in_module={path: frozenset(named) for path, named in named_in_module.items()},
        )
        hops = max(0, int(args.hops))
        reach_by_unit = {
            unit_name: UnitReach.of(
                ConsumerUnit(
                    name=unit_name,
                    classes=frozenset(unit_classes.get(unit_name, ())),
                    modules=frozenset(unit_modules.get(unit_name, ())),
                ),
                class_graph,
                hops,
            )
            for unit_name in consumer_unit_names
        }
        cell_rows: list[AdoptionCells] = []
        for cap in capability_classes:
            cap_mod = modules_by_name.get(cap.owner_module)
            cap_rel = index.relpath(cap_mod.source_path) if cap_mod else cap.owner_module
            cell_rows.append(
                AdoptionCells(
                    capability=cap.short_name,
                    capability_fqn=cap.fqn,
                    location=f"{cap_rel}:{cap.line_span[0]}",
                    units=consumer_unit_names,
                    cells=tuple(
                        Adoption.of(cap.fqn, reach_by_unit[unit_name])
                        for unit_name in consumer_unit_names
                    ),
                )
            )
        hand_wired_rows = sorted(
            (row for row in cell_rows if row.is_hand_wired_beside_inheritors),
            key=lambda row: (-len(row.hand_wired_units), row.capability),
        )
        lines.append("")
        lines.append(
            f"INHERITED BY SOME, WIRED BY HAND BY OTHERS ({len(hand_wired_rows)}, hops={hops}):"
        )
        shown_hand_wired = hand_wired_rows if limit <= 0 else hand_wired_rows[:limit]
        for cell_row in shown_hand_wired:
            lines.append(
                f"  {cell_row.capability} ({cell_row.location})  "
                f"inherits=[{', '.join(cell_row.inheriting_units)}]  "
                f"by_hand=[{', '.join(cell_row.hand_wired_units)}]  "
                f"missing=[{', '.join(cell_row.missing_units)}]"
            )
        if limit > 0 and len(hand_wired_rows) > limit:
            lines.append(
                f"  ... +{len(hand_wired_rows) - limit} more (pass --limit 0 to expand)"
            )
        if args.html_path:
            html_path = Path(args.html_path)
            html_path.write_text(
                AdoptionMatrixPage(
                    root=str(index.root), globs=cap_globs, hops=hops, rows=cell_rows
                ).render(),
                encoding="utf-8",
            )
            lines.append("")
            lines.append(f"matrix page written to {html_path}")

        if unadopted_rows:
            lines.append("")
            lines.append(f"UNADOPTED IN CONSUMERS ({len(unadopted_rows)}):")
            shown_unadopted = (
                unadopted_rows if limit <= 0 else unadopted_rows[: min(limit, 20)]
            )
            for unadopted_row in shown_unadopted:
                lines.append(
                    f"  0/{unadopted_row.total_units}  {unadopted_row.capability} ({unadopted_row.location})"
                )
            if len(unadopted_rows) > len(shown_unadopted):
                lines.append(
                    f"  ... +{len(unadopted_rows) - len(shown_unadopted)} more (pass --limit 0 to expand)"
                )

        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "mode": unit_mode,
                "capability_globs": list(cap_globs),
                "consumer_prefixes": list(consumer_prefixes),
                "consumer_units": list(consumer_unit_names),
                "capability_count": len(capability_classes),
                "zero_caller_methods": [r.to_payload() for r in zero_caller_rows],
                "partial_adoption": [r.to_payload() for r in partial_rows],
                "full_adoption": [r.to_payload() for r in full_rows],
                "unadopted": [r.to_payload() for r in unadopted_rows],
                "hops": hops,
                "adoption_cells": [row.to_payload() for row in cell_rows if row.holders],
                "hand_wired_beside_inheritors": [row.to_payload() for row in hand_wired_rows],
            },
        )


@dataclass(frozen=True)
class ProducerReportRow(QueryReportRow):
    """Shared identity and source location for `nra query producers` report rows."""

    name: str


@dataclass(frozen=True)
class OwnedFactoryRow(ProducerReportRow):
    """One `@classmethod`/`@staticmethod` factory or direct constructor on a target type."""

    kind: str
    owner: str
    signature: str
    caller_count: int
    consumer_modules: tuple[str, ...]


@dataclass(frozen=True)
class ExternalProducerRow(ProducerReportRow):
    """One external function or method returning the target type."""

    signature: str
    called_factories: tuple[str, ...]


def _is_owned_factory_member(
    member_name: str,
    kind: str,
    is_abs: bool,
    is_callable: bool,
) -> bool:
    if not is_public_concrete_callable(member_name, is_abs=is_abs, is_callable=is_callable):
        return False
    return kind in {"classmethod", "staticmethod"}


def _return_annotation_names_type(signature: str, type_short_name: str) -> bool:
    if "->" not in signature:
        return False
    ret_part = signature.rsplit("->", 1)[-1].strip()
    if not ret_part:
        return False
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", ret_part)
    return type_short_name in tokens


class ProducersQueryVerb(QueryVerb):
    verb_name = "producers"
    help_text = (
        "List every factory/sampler producing a domain type and group callers by consumer module"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Target class name or dotted qualname")
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict caller/external-producer reporting to relative subtree prefix(es)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max rows per section to print (default: 40; 0=all)",
        )

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        matches = index.find_classes(args.target)
        if not matches:
            return QueryResult.not_found(
                "class",
                args.target,
                index.root,
                suggestions=index.suggest_classes(args.target),
            )
        if len(matches) > 1:
            return QueryResult.ambiguous_classes(
                index, args.target, matches, exit_code=1
            )

        target = matches[0]
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        classes_by_fqn = index.classes_by_fqn
        modules_by_name = index.modules_by_name
        subclasses = index.all_subclasses(target.fqn)
        family_fqns = frozenset({target.fqn, *(sub.fqn for sub in subclasses)})
        family_short_names = frozenset(
            {target.short_name, *(sub.short_name for sub in subclasses)}
        )

        # 1. Collect owned @classmethod / @staticmethod factories across C3 MRO.
        seen_factory_names: set[str] = set()
        factory_meta: list[tuple[str, str, str, str, str]] = []
        for anc_fqn in index.c3_mro(target.fqn):
            anc_rec = classes_by_fqn.get(anc_fqn)
            if not anc_rec:
                continue
            anc_mod = modules_by_name.get(anc_rec.owner_module)
            anc_rel = index.relpath(anc_mod.source_path) if anc_mod else anc_rec.owner_module
            for m_name, kind, lineno, sig, is_abs, is_callable in anc_rec.members:
                if (
                    m_name in seen_factory_names
                    or not _is_owned_factory_member(m_name, kind, is_abs, is_callable)
                ):
                    continue
                seen_factory_names.add(m_name)
                factory_meta.append(
                    (m_name, kind, anc_rec.short_name, f"{anc_rel}:{lineno}", sig)
                )

        target_mod = modules_by_name.get(target.owner_module)
        target_rel = (
            index.relpath(target_mod.source_path) if target_mod else target.owner_module
        )

        # 2. Scan call sites across the repo to attribute calls to owned factories & direct construction.
        calls_by_path = index.call_sites_by_path
        factory_caller_modules: dict[str, Counter[str]] = defaultdict(Counter)
        consumer_module_factories: dict[str, Counter[str]] = defaultdict(Counter)
        scope_called_factories: dict[tuple[str, str], set[str]] = defaultdict(set)

        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not _matches_subtrees(rel_path, subtrees):
                continue
            for callee_leaf, dotted, _ln, scope, _depth, _expr in calls_by_path.get(
                mod.source_path, ()
            ):
                if callee_leaf in family_short_names:
                    factory_caller_modules["__init__"][rel_path] += 1
                    consumer_module_factories[rel_path][f"{callee_leaf}(...)"] += 1
                    scope_called_factories[(mod.source_path, scope)].add(
                        f"{callee_leaf}(...)"
                    )
                    continue
                if callee_leaf in seen_factory_names:
                    owner_part = dotted.rsplit(".", 1)[0] if "." in dotted else ""
                    owner_tail = owner_part.rsplit(".", 1)[-1] if owner_part else ""
                    if owner_tail in family_short_names or _is_receiver_param_name(owner_tail):
                        if _is_receiver_param_name(owner_tail) and mod.import_name != target.owner_module:
                            continue
                        factory_caller_modules[callee_leaf][rel_path] += 1
                        consumer_module_factories[rel_path][callee_leaf] += 1
                        scope_called_factories[(mod.source_path, scope)].add(
                            f"{target.short_name}.{callee_leaf}"
                        )

        owned_rows: list[OwnedFactoryRow] = [
            OwnedFactoryRow(
                name="__init__",
                location=f"{target_rel}:{target.start_line}",
                kind="constructor",
                owner=target.short_name,
                signature=f"{target.short_name}(...)",
                caller_count=sum(factory_caller_modules["__init__"].values()),
                consumer_modules=tuple(sorted(factory_caller_modules["__init__"])),
            )
        ]
        for m_name, kind, owner_short, loc, sig in factory_meta:
            counts = factory_caller_modules.get(m_name, Counter())
            owned_rows.append(
                OwnedFactoryRow(
                    name=m_name,
                    location=loc,
                    kind=kind,
                    owner=owner_short,
                    signature=sig,
                    caller_count=sum(counts.values()),
                    consumer_modules=tuple(sorted(counts)),
                )
            )
        owned_rows.sort(key=lambda r: (-r.caller_count, r.name))

        # 3. External functions/methods returning -> TargetType.
        external_producers: list[ExternalProducerRow] = []
        for mod in index.modules:
            rel_path = index.relpath(mod.source_path)
            if subtrees and not _matches_subtrees(rel_path, subtrees):
                continue
            for sym in mod.symbols:
                if sym.decl_kind not in {"function", "async_function"}:
                    continue
                if _return_annotation_names_type(sym.call_sig, target.short_name):
                    scope_key = (mod.source_path, f"{mod.import_name}.{sym.local_qualname}")
                    called = tuple(sorted(scope_called_factories.get(scope_key, ())))
                    external_producers.append(
                        ExternalProducerRow(
                            name=sym.fqn,
                            location=f"{rel_path}:{sym.start_line}",
                            signature=sym.call_sig,
                            called_factories=called,
                        )
                    )
            for cls_rec in mod.classes:
                if cls_rec.fqn in family_fqns:
                    continue
                for m_name, _kind, lineno, sig, is_abs, is_callable in cls_rec.members:
                    if not is_callable or is_abs:
                        continue
                    if _return_annotation_names_type(sig, target.short_name):
                        scope_key = (
                            mod.source_path,
                            f"{mod.import_name}.{cls_rec.local_qualname}.{m_name}",
                        )
                        called = tuple(
                            sorted(scope_called_factories.get(scope_key, ()))
                        )
                        external_producers.append(
                            ExternalProducerRow(
                                name=f"{cls_rec.short_name}.{m_name}",
                                location=f"{rel_path}:{lineno}",
                                signature=sig,
                                called_factories=called,
                            )
                        )
        external_producers.sort(key=lambda r: (r.location, r.name))

        limit = int(args.limit)
        lines = [
            f"PRODUCERS {target.fqn}  ({target_rel}:{target.start_line})",
            (
                f"  owned_factories={len(owned_rows)} | "
                f"external_producers={len(external_producers)} | "
                f"consumer_modules={len(consumer_module_factories)}"
            ),
            "",
            f"OWNED FACTORIES ({len(owned_rows)}):",
        ]
        shown_owned = owned_rows if limit <= 0 else owned_rows[:limit]
        for row in shown_owned:
            mods_preview = ", ".join(row.consumer_modules[:4])
            extra = (
                f" (+{len(row.consumer_modules) - 4})"
                if len(row.consumer_modules) > 4
                else ""
            )
            mod_note = f"  callers=[{mods_preview}{extra}]" if row.consumer_modules else ""
            lines.append(
                f"  [{row.kind}] {row.owner}.{row.name}  ({row.location})  "
                f"calls={row.caller_count}{mod_note}"
            )

        lines.append("")
        lines.append(f"EXTERNAL PRODUCERS (-> {target.short_name}) ({len(external_producers)}):")
        shown_ext = external_producers if limit <= 0 else external_producers[:limit]
        for ext_row in shown_ext:
            via = (
                f"  via=[{', '.join(ext_row.called_factories)}]"
                if ext_row.called_factories
                else ""
            )
            lines.append(f"  {ext_row.name}  ({ext_row.location}){via}")
        if limit > 0 and len(external_producers) > limit:
            lines.append(
                f"  ... +{len(external_producers) - limit} more (pass --limit 0 to expand)"
            )

        lines.append("")
        lines.append(f"CONSUMER MODULES ({len(consumer_module_factories)}):")
        consumer_items = sorted(
            consumer_module_factories.items(),
            key=lambda item: (-sum(item[1].values()), item[0]),
        )
        shown_consumers = consumer_items if limit <= 0 else consumer_items[:limit]
        for mod_rel, counter in shown_consumers:
            summary = ", ".join(
                f"{fname} x{cnt}"
                for fname, cnt in sorted(counter.items(), key=lambda x: (-x[1], x[0]))
            )
            lines.append(f"  {mod_rel} -> {summary}")
        if limit > 0 and len(consumer_items) > limit:
            lines.append(
                f"  ... +{len(consumer_items) - limit} more (pass --limit 0 to expand)"
            )

        return QueryResult.from_lines(
            lines,
            {
                "target": target.fqn,
                "location": f"{target_rel}:{target.start_line}",
                "owned_factories": [r.to_payload() for r in owned_rows],
                "external_producers": [r.to_payload() for r in external_producers],
                "consumer_modules": {
                    mod_rel: dict(counter) for mod_rel, counter in consumer_items
                },
            },
        )


def _query_class_non_dunder_methods(cls_rec: QueryClassRecord) -> frozenset[str]:
    return frozenset(
        member[0] for member in cls_rec.members if is_non_dunder_method(member[0])
    )


def _query_class_is_unrooted_concrete(
    cls_rec: QueryClassRecord,
    index: RepositoryQueryIndex,
) -> bool:
    if cls_rec.is_abstract or cls_rec.short_name.startswith("Test"):
        return False
    if any(
        base.rsplit(".", 1)[-1] in EXTERNAL_NON_FAMILY_BASES
        or base.rsplit(".", 1)[-1] in VISITOR_BASE_NAMES
        for base in cls_rec.raw_bases
    ):
        return False
    repo_ancs = [
        anc for anc in index.c3_mro(cls_rec.fqn)[1:] if anc in index.classes_by_fqn
    ]
    if repo_ancs or index.all_subclasses(cls_rec.fqn):
        return False
    return True


class FileContextQueryVerb(_BatchTargetQueryVerb):
    verb_name = "file-context"
    help_text = "Pre-edit family context (MRO, siblings, repeated sibling methods, unrooted peers) for every class in a file"
    target_help = "Python file path or dotted module name"

    @classmethod
    def execute_one(
        cls,
        index: RepositoryQueryIndex,
        target_name: str,
        args: argparse.Namespace,
    ) -> QueryResult:
        mod = index.find_module(target_name)
        if mod is None:
            return QueryResult.not_found("module/file", target_name, index.root)
        rel_file = index.relpath(mod.source_path)
        classes = sorted(mod.classes, key=lambda item: (item.start_line, item.fqn))
        lines = [
            f"FILE CONTEXT {mod.import_name} ({rel_file}) — {len(classes)} class(es)"
        ]
        entries_payload: list[dict[str, object]] = []
        for cls_rec in classes:
            mro = index.c3_mro(cls_rec.fqn)
            repo_ancs = [anc for anc in mro[1:] if anc in index.classes_by_fqn]
            mro_len = 1 + len(repo_ancs)
            primary_base = ""
            concrete_subs: list[QueryClassRecord] = []
            for anc_fqn in repo_ancs:
                subs = [
                    sub
                    for sub in index.all_subclasses(anc_fqn)
                    if not sub.is_abstract
                ]
                if len(subs) >= 2:
                    primary_base = anc_fqn
                    concrete_subs = subs
                    break
            if not primary_base and repo_ancs:
                primary_base = repo_ancs[0]
                concrete_subs = [
                    sub
                    for sub in index.all_subclasses(primary_base)
                    if not sub.is_abstract
                ]
            sibling_count = len(concrete_subs)
            repeated_methods: list[str] = []
            if primary_base and sibling_count >= 2:
                base_abstract: set[str] = set()
                base_declared: set[str] = set()
                for anc_fqn in index.c3_mro(primary_base):
                    anc_rec = index.classes_by_fqn.get(anc_fqn)
                    if anc_rec is None:
                        continue
                    base_abstract.update(
                        member[0] for member in anc_rec.members if member[5]
                    )
                    base_declared.update(member[0] for member in anc_rec.members)
                by_method: dict[str, int] = defaultdict(int)
                for sub in concrete_subs:
                    for mname in _query_class_non_dunder_methods(sub):
                        by_method[mname] += 1
                for mname, count in sorted(
                    by_method.items(), key=lambda kv: (-kv[1], kv[0])
                ):
                    if count < 2:
                        continue
                    status = (
                        "abstract"
                        if mname in base_abstract
                        else ("override" if mname in base_declared else "unhooked")
                    )
                    repeated_methods.append(f"{mname} ({count}, {status})")

            unrooted_peers: list[str] = []
            suffix = trailing_role_suffix(cls_rec.short_name)
            if suffix and _query_class_is_unrooted_concrete(cls_rec, index):
                own_methods = _query_class_non_dunder_methods(cls_rec)
                if len(own_methods) >= 2:
                    for other_fqn, other in sorted(index.classes_by_fqn.items()):
                        if (
                            other_fqn == cls_rec.fqn
                            or other.owner_module == cls_rec.owner_module
                        ):
                            continue
                        if trailing_role_suffix(other.short_name) != suffix:
                            continue
                        if not _query_class_is_unrooted_concrete(other, index):
                            continue
                        shared = sorted(
                            own_methods & _query_class_non_dunder_methods(other)
                        )
                        if len(shared) >= 2:
                            unrooted_peers.append(
                                f"{other.local_qualname} ({', '.join(shared[:3])})"
                            )

            bases_text = ", ".join(cls_rec.raw_bases) if cls_rec.raw_bases else "object"
            parts = [
                f"{cls_rec.local_qualname} ({rel_file}:{cls_rec.start_line}-{cls_rec.stop_line}): "
                f"mro_len={mro_len} | bases=[{bases_text}]"
            ]
            if primary_base:
                parts.append(f"siblings={sibling_count} under {primary_base}")
            if repeated_methods:
                parts.append(
                    f"repeated_sibling_methods=[{', '.join(repeated_methods[:6])}]"
                )
            if unrooted_peers:
                parts.append(f"unrooted_peers=[{', '.join(unrooted_peers[:4])}]")
            lines.append("  " + " | ".join(parts))
            ordered_members = sorted(cls_rec.members, key=lambda m: (m[2], m[0]))
            if ordered_members:
                member_preview = ", ".join(
                    f"{m[0]}:{m[2]}" for m in ordered_members[:16]
                )
                extra_members = (
                    f" (+{len(ordered_members) - 16} more)"
                    if len(ordered_members) > 16
                    else ""
                )
                lines.append(
                    f"    members ({len(ordered_members)}): {member_preview}{extra_members}"
                )
            entries_payload.append(
                {
                    "fqn": cls_rec.fqn,
                    "line": cls_rec.start_line,
                    "end_line": cls_rec.stop_line,
                    "mro_length": mro_len,
                    "direct_bases": list(cls_rec.raw_bases),
                    "primary_base": primary_base,
                    "sibling_count": sibling_count,
                    "repeated_sibling_methods": repeated_methods[:8],
                    "unrooted_peers": unrooted_peers[:4],
                    "members": [
                        {
                            "name": m[0],
                            "kind": m[1],
                            "line": m[2],
                            "signature": m[3],
                        }
                        for m in ordered_members
                    ],
                }
            )
        top_symbols = sorted(
            (sym for sym in mod.symbols if sym.decl_kind != "class"),
            key=lambda s: (s.start_line, s.local_qualname),
        )
        if top_symbols:
            lines.append(f"  top-level symbols ({len(top_symbols)}):")
            for sym in top_symbols[:30]:
                lines.append(
                    f"    {sym.local_qualname} [{sym.decl_kind}] "
                    f"({rel_file}:{sym.start_line}-{sym.stop_line})  :: {sym.call_sig}"
                )
            if len(top_symbols) > 30:
                lines.append(f"    ... +{len(top_symbols) - 30} more")
        return QueryResult.from_lines(
            lines,
            {
                "module": mod.import_name,
                "file": rel_file,
                "classes": entries_payload,
                "top_level_symbols": [
                    {
                        "name": sym.local_qualname,
                        "fqn": sym.fqn,
                        "kind": sym.decl_kind,
                        "line": sym.start_line,
                        "end_line": sym.stop_line,
                        "signature": sym.call_sig,
                    }
                    for sym in top_symbols
                ],
            },
        )


@dataclass(frozen=True)
class _ArgvBuilderHit(QueryReportRow):
    """One matched hand-built CLI argv/command site for `nra query argv-builders`."""

    file: str
    lineno: int
    enclosing_scope: str
    builder_kind: str
    flags: tuple[str, ...]
    refs: tuple[str, ...]
    preview: str
    matched_reasons: tuple[str, ...]


class ArgvBuildersQueryVerb(QueryVerb):
    verb_name = "argv-builders"
    help_text = (
        "Find hand-built CLI argv lists/tuples and shell/f-string commands "
        "restating flags, scripts, or action subcommands"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help=(
                "Optional CLI action family/class (e.g. LiveVmAction), script path, "
                "or subcommand substring; omit to list all builders in repo/subtree"
            ),
        )
        parser.add_argument(
            "root",
            nargs="?",
            default=".",
            help="Repository root to query (default: .)",
        )
        parser.add_argument(
            "--root",
            dest="root_override",
            default="",
            help="Repository root override (unambiguous when target matches a local dir name)",
        )
        parser.add_argument(
            "--in",
            dest="in_subtrees",
            action="append",
            default=[],
            metavar="SUBTREE",
            help="Restrict results to relative file/directory prefix (repeatable)",
        )
        parser.add_argument(
            "--flag",
            dest="flags",
            action="append",
            default=[],
            metavar="FLAG",
            help="Only include builders containing this CLI flag (repeatable; e.g. --direction)",
        )
        parser.add_argument(
            "--min-flags",
            type=int,
            default=0,
            help="Minimum distinct --flags required on a builder site (default: 0)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=40,
            help="Max builder sites to print (default: 40; 0=all)",
        )

    @classmethod
    def _split_target_and_root(cls, args: argparse.Namespace) -> tuple[str, Path]:
        raw_target = str(args.target or "").strip()
        root_override = str(args.root_override or "").strip()
        if root_override:
            return raw_target, Path(root_override)
        raw_root = str(args.root or ".").strip() or "."
        if raw_target and raw_root == ".":
            if Path(raw_target).is_dir():
                return "", Path(raw_target)
        return raw_target, Path(raw_root)

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        _target, root_path = cls._split_target_and_root(args)
        return root_path

    @classmethod
    def build_mcp_argv(cls, *, targets: Sequence[str], root: str) -> list[str]:
        argv = [cls.verb_name]
        if targets:
            argv.append(targets[0])
        argv.extend(("--root", root))
        return argv

    @staticmethod
    def _normalize_flag(raw: str) -> str:
        cleaned = raw.strip()
        if not cleaned:
            return ""
        if cleaned.startswith("-"):
            return cleaned
        return f"--{cleaned}"

    @staticmethod
    def _collect_family_contract(
        index: RepositoryQueryIndex,
        family_cls: QueryClassRecord,
    ) -> tuple[str, str, str, dict[str, str], dict[str, str], dict[str, str], set[str]]:
        owner_rel = index.relpath(index.module_source_path(family_cls.owner_module))
        owner_name = Path(owner_rel).name
        owner_module = family_cls.owner_module
        member_names = index.family_member_names(family_cls)
        member_fqn_to_wire: dict[str, str] = {}
        member_short_to_wire: dict[str, str] = {}
        short_counts: Counter[str] = Counter()
        for wire, fqn in member_names.items():
            member_fqn_to_wire[fqn] = wire
            short = fqn.rsplit(".", 1)[-1]
            short_counts[short] += 1
            member_short_to_wire[short] = wire
        unique_short_to_wire = {
            short: wire
            for short, wire in member_short_to_wire.items()
            if short_counts[short] == 1
        }
        family_flags: set[str] = set()
        family_classes = [family_cls, *index.all_subclasses(family_cls.fqn)]
        for cls_rec in family_classes:
            for dc_field in cls_rec.dataclass_fields:
                fname = dc_field[0]
                if not fname or fname.startswith("_"):
                    continue
                family_flags.add(f"--{fname.replace('_', '-')}")
                family_flags.add(f"--{fname}")
        return (
            owner_rel,
            owner_name,
            owner_module,
            member_names,
            member_fqn_to_wire,
            unique_short_to_wire,
            family_flags,
        )

    @staticmethod
    def _preview_allows_python_subcommand(preview: str) -> bool:
        head = preview.split(None, 1)[0] if preview else ""
        if not head or head.startswith("{"):
            return True
        head_base = head.rsplit("/", 1)[-1]
        return head_base in ("python", "python3", "uv", "cd", "sh", "bash", "env")

    @classmethod
    def _match_family_site(
        cls,
        *,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
        owner_rel: str,
        owner_name: str,
        owner_module: str,
        member_names: dict[str, str],
        member_fqn_to_wire: dict[str, str],
        member_short_to_wire: dict[str, str],
        family_flags: set[str],
    ) -> tuple[str, ...]:
        reasons: list[str] = []
        matched_scripts: list[str] = []
        matched_members: list[str] = []
        for ref in refs:
            if ref.startswith("@member:"):
                raw_ref = ref[len("@member:") :]
                wire = member_fqn_to_wire.get(raw_ref)
                if wire is None:
                    wire = member_short_to_wire.get(raw_ref.rsplit(".", 1)[-1])
                if wire is not None:
                    matched_members.append(f"{wire} (@member)")
                continue
            if ref == owner_rel or ref.endswith(f"/{owner_name}"):
                matched_scripts.append(ref)
            elif ref == owner_name or ref == f"-m {owner_module}":
                matched_scripts.append(ref)
        allow_word_match = bool(matched_scripts) or cls._preview_allows_python_subcommand(
            preview
        )
        if not matched_members and allow_word_match:
            for wire in sorted(member_names):
                if len(wire) < 3:
                    continue
                if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(wire)}(?![A-Za-z0-9_-])", preview):
                    matched_members.append(wire)
        matched_flags = sorted(set(flags) & family_flags)
        if matched_scripts:
            reasons.append(f"script={','.join(dict.fromkeys(matched_scripts))}")
        if matched_members:
            reasons.append(f"member={','.join(dict.fromkeys(matched_members))}")
        if matched_flags:
            reasons.append(f"flags={','.join(matched_flags)}")
        if matched_scripts or matched_members:
            return tuple(reasons)
        if len(matched_flags) >= 2:
            return tuple(reasons)
        if matched_flags and mod_rel == owner_rel:
            return tuple(reasons)
        return ()

    @staticmethod
    def _matches_substring_target(
        *,
        needle: str,
        mod_rel: str,
        flags: tuple[str, ...],
        refs: tuple[str, ...],
        preview: str,
    ) -> bool:
        if needle in preview.lower() or needle in mod_rel.lower():
            return True
        if any(needle in ref.lower() for ref in refs):
            return True
        return any(needle in flag.lower() for flag in flags)

    @staticmethod
    def _cluster_key(hit: _ArgvBuilderHit) -> str:
        for ref in hit.refs:
            if not ref.startswith("@member:"):
                return ref
        if len(hit.flags) >= 2:
            return " ".join(hit.flags[:4])
        return ""

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        target, _root_path = cls._split_target_and_root(args)
        subtrees = _normalize_subtree_prefixes(args.in_subtrees)
        req_flags = tuple(
            norm
            for raw in args.flags
            if (norm := cls._normalize_flag(str(raw)))
        )
        req_flag_set = frozenset(req_flags)
        min_flags = max(0, int(args.min_flags))

        family_cls: QueryClassRecord | None = None
        if target:
            cls_matches = index.find_classes(target)
            if subtrees and len(cls_matches) > 1:
                scoped_cls = tuple(
                    item
                    for item in cls_matches
                    if _matches_subtrees(
                        index.relpath(index.module_source_path(item.owner_module)),
                        subtrees,
                    )
                )
                if scoped_cls:
                    cls_matches = scoped_cls
            if len(cls_matches) > 1:
                return QueryResult.ambiguous_classes(index, target, cls_matches)
            if len(cls_matches) == 1:
                family_cls = cls_matches[0]

        family_contract = (
            cls._collect_family_contract(index, family_cls)
            if family_cls is not None
            else None
        )
        needle = target.lower()

        hits: list[_ArgvBuilderHit] = []
        for mod in index.modules:
            mod_rel = index.relpath(mod.source_path)
            if subtrees and not _matches_subtrees(mod_rel, subtrees):
                continue
            for lineno, scope, kind, flags, refs, preview in mod.argv_builders:
                if len(flags) < min_flags:
                    continue
                if req_flag_set and not req_flag_set.issubset(flags):
                    continue
                matched_reasons: tuple[str, ...] = ()
                if family_contract is not None:
                    (
                        owner_rel,
                        owner_name,
                        owner_module,
                        member_names,
                        member_fqn_to_wire,
                        member_short_to_wire,
                        family_flags,
                    ) = family_contract
                    matched_reasons = cls._match_family_site(
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        owner_rel=owner_rel,
                        owner_name=owner_name,
                        owner_module=owner_module,
                        member_names=member_names,
                        member_fqn_to_wire=member_fqn_to_wire,
                        member_short_to_wire=member_short_to_wire,
                        family_flags=family_flags,
                    )
                    if not matched_reasons:
                        continue
                elif needle:
                    if not cls._matches_substring_target(
                        needle=needle,
                        mod_rel=mod_rel,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                    ):
                        continue
                    matched_reasons = (f"match={target}",)
                hits.append(
                    _ArgvBuilderHit(
                        location=f"{mod_rel}:{lineno}",
                        file=mod_rel,
                        lineno=lineno,
                        enclosing_scope=scope,
                        builder_kind=kind,
                        flags=flags,
                        refs=refs,
                        preview=preview,
                        matched_reasons=matched_reasons,
                    )
                )

        hits.sort(
            key=lambda item: (
                -len(item.matched_reasons),
                -len(item.flags),
                item.file,
                item.lineno,
            )
        )

        clusters_map: dict[str, list[_ArgvBuilderHit]] = defaultdict(list)
        for hit in hits:
            ckey = cls._cluster_key(hit)
            if ckey:
                clusters_map[ckey].append(hit)
        repeated_clusters = sorted(
            ((ckey, rows) for ckey, rows in clusters_map.items() if len(rows) >= 2),
            key=lambda kv: (-len(kv[1]), kv[0]),
        )

        scope_note = f" in {', '.join(subtrees)}" if subtrees else ""
        flag_note = f" flags={','.join(req_flags)}" if req_flags else ""
        if family_cls is not None and family_contract is not None:
            owner_rel = family_contract[0]
            member_count = len(family_contract[3])
            family_flag_count = len(family_contract[6])
            header = (
                f"ARGV BUILDERS for {family_cls.fqn} ({owner_rel}:{family_cls.start_line}) "
                f"— {len(hits)} sites{scope_note}{flag_note} "
                f"(family: {member_count} members, {family_flag_count // 2} dataclass fields)"
            )
        elif target:
            header = f"ARGV BUILDERS matching {target!r} — {len(hits)} sites{scope_note}{flag_note}"
        else:
            header = f"ARGV BUILDERS in {index.root} — {len(hits)} sites{scope_note}{flag_note}"

        lines = [header]
        limit = int(args.limit)
        shown = hits if limit <= 0 else hits[:limit]
        for hit in shown:
            flag_text = ", ".join(hit.flags[:8])
            extra_flags = f" (+{len(hit.flags) - 8})" if len(hit.flags) > 8 else ""
            reason_tag = (
                f"  restates=[{'; '.join(hit.matched_reasons)}]"
                if hit.matched_reasons
                else ""
            )
            flags_part = f"  flags=[{flag_text}{extra_flags}]" if hit.flags else ""
            lines.append(
                f"  {hit.location}  in {hit.enclosing_scope}  "
                f"[{hit.builder_kind}]{reason_tag}{flags_part}"
            )
            lines.append(f"    :: {hit.preview}")
        if limit > 0 and len(hits) > limit:
            lines.append(
                f"  ... +{len(hits) - limit} more (pass --limit 0 to expand)"
            )
        if repeated_clusters:
            lines.append(f"  repeated command clusters ({len(repeated_clusters)}):")
            for ckey, rows in repeated_clusters[:12]:
                locs = ", ".join(r.location for r in rows[:4])
                extra_locs = f", +{len(rows) - 4}" if len(rows) > 4 else ""
                lines.append(f"    {ckey} ({len(rows)} sites): {locs}{extra_locs}")

        payload: dict[str, object] = {
            "target": family_cls.fqn if family_cls is not None else target,
            "in_subtrees": list(subtrees),
            "required_flags": list(req_flags),
            "min_flags": min_flags,
            "count": len(hits),
            "sites": [hit.to_payload() for hit in hits],
            "repeated_clusters": [
                {
                    "key": ckey,
                    "count": len(rows),
                    "sites": [r.location for r in rows],
                }
                for ckey, rows in repeated_clusters
            ],
        }
        return QueryResult.from_lines(lines, payload)
