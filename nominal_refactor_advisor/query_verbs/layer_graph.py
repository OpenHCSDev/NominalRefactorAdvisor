"""Fast cached layer-graph query verbs: `imports`, `taint`, and `clean-siblings`."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.base import UnscopedQueryVerb
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.subgraph_leverage import (
    compute_clean_siblings,
    compute_layer_import_edges,
    compute_transitive_taint,
)


def _resolve_prefix_tokens(
    tokens: Sequence[str],
    stratum_graph: StratumGraph,
) -> tuple[tuple[str, ...], str]:
    prefixes: list[str] = []
    labels: list[str] = []
    by_name = {decl.name: decl for decl in stratum_graph.strata}
    for raw in tokens:
        cleaned = raw.strip().replace("/", ".").rstrip(".")
        if cleaned.endswith(".py"):
            cleaned = cleaned[:-3]
        if cleaned in by_name:
            prefixes.extend(by_name[cleaned].modules)
            labels.append(cleaned)
        elif cleaned:
            prefixes.append(cleaned)
            labels.append(cleaned)
    return tuple(dict.fromkeys(prefixes)), ", ".join(labels)


class ImportsQueryVerb(UnscopedQueryVerb):
    verb_name = "imports"
    help_text = "List direct or transitive import edges from one package/stratum to another"
    unscoped_because = "Takes explicit --from and --to package/stratum selectors directly."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--from",
            dest="from_specs",
            action="append",
            required=True,
            help="Source stratum name or module/package prefix (repeatable)",
        )
        parser.add_argument(
            "--to",
            dest="to_specs",
            action="append",
            required=True,
            help="Target stratum name or module/package prefix (repeatable)",
        )
        parser.add_argument(
            "--transitive",
            action="store_true",
            help="Find shortest transitive import paths instead of direct edges only",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=50,
            help="Maximum edges to print (default: 50)",
        )
        cls.add_root_argument(parser)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        from_prefixes, from_label = _resolve_prefix_tokens(args.from_specs, stratum_graph)
        to_prefixes, to_label = _resolve_prefix_tokens(args.to_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        edges = compute_layer_import_edges(
            upstream,
            from_prefixes=from_prefixes,
            to_prefixes=to_prefixes,
            transitive=bool(args.transitive),
        )
        mode = "transitive" if args.transitive else "direct"
        limit = max(int(args.limit), 1)
        lines = [
            f"imports ({mode}): {len(edges)} edge(s) from `{from_label}` -> `{to_label}`"
        ]
        for edge in edges[:limit]:
            lines.append(f"  {edge.render_edge_line()}")
        if len(edges) > limit:
            lines.append(f"  ... ({len(edges) - limit} more; pass --limit to expand)")
        return QueryResult.from_lines(
            lines,
            {
                "mode": mode,
                "from": from_label,
                "to": to_label,
                "count": len(edges),
                "edges": [
                    {
                        "source": e.source_module,
                        "target": e.target_module,
                        "path": list(e.via_path),
                    }
                    for e in edges
                ],
            },
        )


class TaintQueryVerb(UnscopedQueryVerb):
    verb_name = "taint"
    help_text = "Rank the minimal bottleneck hub modules causing transitive taint between layers"
    unscoped_because = "Computes transitive taint dominators between explicit --from and --to selectors."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--from",
            dest="from_specs",
            action="append",
            required=True,
            help="Tainted source stratum name or module/package prefix (repeatable)",
        )
        parser.add_argument(
            "--to",
            dest="to_specs",
            action="append",
            required=True,
            help="Forbidden target stratum name or module/package prefix (repeatable)",
        )
        parser.add_argument(
            "--top-hubs",
            type=int,
            default=5,
            help="Maximum bottleneck hubs to select in greedy hitting-set order (default: 5)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        cls.add_root_argument(parser)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        from_prefixes, from_label = _resolve_prefix_tokens(args.from_specs, stratum_graph)
        to_prefixes, to_label = _resolve_prefix_tokens(args.to_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        report = compute_transitive_taint(
            upstream,
            from_prefixes=from_prefixes,
            to_prefixes=to_prefixes,
            from_label=from_label,
            to_label=to_label,
            top_hubs=max(int(args.top_hubs), 1),
        )
        lines = [report.render_taint_summary()]
        for rank, hub in enumerate(report.hubs, start=1):
            lines.append(f"  {hub.render_hub_line(rank)}")
        return QueryResult.from_lines(
            lines,
            {
                "from": from_label,
                "to": to_label,
                "total_from_modules": report.total_from_modules,
                "tainted_count": len(report.tainted_sources),
                "tainted_sources": list(report.tainted_sources),
                "hubs": [
                    {
                        "hub_module": h.hub_module,
                        "exclusive_clear_count": h.exclusive_clear_count,
                        "passing_source_count": h.passing_source_count,
                        "sample_tainted_sources": list(h.sample_tainted_sources),
                        "sample_targets": list(h.sample_targets),
                    }
                    for h in report.hubs
                ],
            },
        )


class CleanSiblingsQueryVerb(UnscopedQueryVerb):
    verb_name = "clean-siblings"
    help_text = "Find sibling modules in a package with 0 transitive dependencies on a forbidden layer"
    unscoped_because = "Evaluates a single target package prefix against an --avoid layer selector."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "package",
            help="Package prefix or path to scan for clean sibling modules",
        )
        parser.add_argument(
            "--avoid",
            dest="avoid_specs",
            action="append",
            required=True,
            help="Forbidden stratum name or module/package prefix to avoid (repeatable)",
        )
        parser.add_argument(
            "--target-stratum",
            default="",
            help="Optional destination stratum label for display (e.g. L1_kernel)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Include function-local imports in addition to top-level imports",
        )
        cls.add_root_argument(parser)

    @classmethod
    def execute(
        cls,
        index: RepositoryQueryIndex,
        args: argparse.Namespace,
    ) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        pkg_prefixes, pkg_label = _resolve_prefix_tokens((args.package,), stratum_graph)
        avoid_prefixes, avoid_label = _resolve_prefix_tokens(args.avoid_specs, stratum_graph)
        upstream, _downstream = index.internal_graph(include_local=args.include_local)
        cluster = compute_clean_siblings(
            upstream,
            package_prefixes=pkg_prefixes,
            avoid_prefixes=avoid_prefixes,
            avoid_label=avoid_label,
            target_stratum=str(args.target_stratum or ""),
        )
        lines = [cluster.render_clean_sibling_summary()]
        if cluster.clean_sibling_modules:
            lines.append("Clean modules (0 transitive edges):")
            for mod in cluster.clean_sibling_modules:
                lines.append(f"  - {mod}")
            lines.append(f"Move hint: `{cluster.suggested_move_command()}`")
        if cluster.tainted_sibling_modules:
            lines.append(
                f"Tainted modules ({len(cluster.tainted_sibling_modules)}): "
                + ", ".join(cluster.tainted_sibling_modules[:8])
            )
        return QueryResult.from_lines(
            lines,
            {
                "package": cluster.package_prefix,
                "avoid": cluster.avoid_label,
                "target_stratum": cluster.target_stratum,
                "clean_modules": list(cluster.clean_sibling_modules),
                "tainted_modules": list(cluster.tainted_sibling_modules),
                "suggested_move_command": cluster.suggested_move_command(),
            },
        )
