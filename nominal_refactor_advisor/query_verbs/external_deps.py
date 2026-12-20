from __future__ import annotations

import argparse
from collections import defaultdict, deque
from pathlib import Path

from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_root import resolve
from nominal_refactor_advisor.query_verbs.base import UnscopedQueryVerb


class ExternalDepsQueryVerb(UnscopedQueryVerb):
    verb_name = "external-deps"
    help_text = "Transitive third-party package roots and shortest import chains"
    unscoped_because = "Third-party roots and the chains reaching them from one module or package; `--pkg` names what to trace."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "target",
            nargs="?",
            default="",
            help="Module to inspect (omit when using --pkg for reverse lookup)",
        )
        cls.add_root_argument(parser)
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
        if args.root is not None or args.root_override is not None:
            return False
        return ExecutionWorkingDirectory.resolve(args.target).is_dir()

    @classmethod
    def resolve_root(cls, args: argparse.Namespace) -> Path:
        if cls._target_is_root_override(args):
            return resolve(args.target, None)
        return super().resolve_root(args)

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
            include_package_inits=True,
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

        _, downstream = index.internal_graph(
            include_local=args.include_local,
            include_package_inits=True,
        )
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
