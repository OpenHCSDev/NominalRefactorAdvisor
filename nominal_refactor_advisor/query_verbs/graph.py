"""Import-graph, external-dependency, call-site, and monolith-slicing verbs for `nra query`."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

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
from nominal_refactor_advisor.codemod_arguments import ExtractArguments, MoveArguments, MovePackageArguments
from nominal_refactor_advisor.query_verbs.base import UnscopedQueryVerb
from nominal_refactor_advisor.query_verbs.slice import SliceQueryVerb
from nominal_refactor_advisor.symbol_graph import SymbolDependencyGraph


class DepsQueryVerb(UnscopedQueryVerb):
    verb_name = "deps"
    help_text = "Direct/transitive upstream and downstream module dependencies & cycles"
    unscoped_because = "One module's import edges: there is no list of sites for a path prefix to narrow."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("target", help="Dotted module name or path")
        cls.add_root_argument(parser)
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
        cycle_class_payload: dict[str, object] | None = None
        if cycle_scc:
            lines.append(
                f"  CYCLE SCC ({len(cycle_scc)} modules): {', '.join(cycle_scc)}"
            )
            sym_graph = SymbolDependencyGraph.from_query_index(index)
            classification = sym_graph.classify_file_scc(cycle_scc)
            lines.append(f"  symbol-level cycle check: {classification.summary_line()}")
            cycle_class_payload = {
                "is_colocation_only": classification.is_colocation_only,
                "semantic_symbol_sccs": [list(s) for s in classification.semantic_symbol_sccs],
            }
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
                    for imported_name in imported_names:
                        if "*" in imported_name:
                            continue
                        submod = f"{target}.{imported_name}"
                        if submod in scc_set and submod != m_name:
                            scc_edge_imports_mut[(m_name, submod)].append(
                                TopLevelImportEdge(
                                    target=submod,
                                    lineno=lineno,
                                    members=(imported_name,),
                                    is_import_from=True,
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

        lines.append("")
        source_path = str(index.module_source_path(mod.import_name))
        if cycle_scc:
            slice_hint = SliceQueryVerb.example_command(
                targets=(mod.import_name,), root_override=str(index.root), min_lines=40,
            )
            extract_hint = ExtractArguments.example_command(source=source_path, root=str(index.root))
            lines.append(f"Next: {slice_hint}  |  {extract_hint}")
        else:
            hints = [MoveArguments.example_command(source=source_path, root=str(index.root))]
            if Path(rel_file).parent.as_posix() != ".":
                hints.append(MovePackageArguments.example_command(
                    source_dir=str(Path(source_path).parent), root=str(index.root),
                ))
            lines.append("Next: " + "  |  ".join(hints))

        payload: dict[str, object] = {
            "module": mod.import_name,
            "file": rel_file,
            "direct_upstream": list(direct_up),
            "direct_downstream": list(direct_down),
            "transitive_upstream": transitive_up,
            "direct_external_roots": list(mod.external_roots),
            "cycle_scc": list(cycle_scc),
            "symbol_cycle_classification": cycle_class_payload,
            "cheapest_cut_edges": [edge.to_json_dict() for edge in cut_edges],
        }
        return QueryResult.from_lines(lines, payload)
