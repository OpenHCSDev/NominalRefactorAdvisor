"""The in-repository import closure of modules: what moving or extracting them brings along.

openhcs moves modules between OpenHCS and its arraypipe kernel. Before each move it computed by
hand which modules come along, then searched them for domain vocabulary to find the few hub
modules dragging in the rest. Importing `a.b.c` runs `a/__init__.py` and `a/b/__init__.py` too,
so package `__init__` modules are part of the closure, and they are often the hubs.

A `--stop-at` package is a boundary: its modules are listed as what the closure depends on
there, not walked into.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.structure import _BatchTargetQueryVerb


@dataclass(frozen=True)
class ImportClosure:
    """The modules `starts` import, transitively, with the first importer of each."""

    starts: tuple[str, ...]
    importer: dict[str, str]
    boundary: dict[str, frozenset[str]]
    lines: dict[str, int]

    @classmethod
    def of(
        cls,
        index: RepositoryQueryIndex,
        starts: Sequence[str],
        stop_at: Sequence[str],
        *,
        include_local: bool,
    ) -> ImportClosure:
        upstream, _downstream = index.internal_graph(include_local=include_local)
        known = index.modules_by_name

        def stops(module: str) -> bool:
            return any(module == stop or module.startswith(f"{stop}.") for stop in stop_at)

        def dependencies(module: str) -> list[str]:
            parents = [module.rsplit(".", depth)[0] for depth in range(1, module.count(".") + 1)]
            return [*sorted(upstream.get(module, ())), *(p for p in parents if p in known)]

        importer: dict[str, str] = {start: "" for start in starts}
        boundary: dict[str, set[str]] = defaultdict(set)
        queue = list(starts)
        while queue:
            module = queue.pop(0)
            for dependency in dependencies(module):
                if stops(dependency):
                    boundary[dependency].add(module)
                elif dependency not in importer:
                    importer[dependency] = module
                    queue.append(dependency)
        return cls(
            starts=tuple(starts),
            importer=importer,
            boundary={module: frozenset(by) for module, by in boundary.items()},
            lines={
                module: Path(known[module].source_path).read_text().count("\n")
                for module in importer
            },
        )

    def chain(self, module: str) -> list[str]:
        """The import path from a start module down to `module`."""
        path = [module]
        while self.importer.get(path[-1]):
            path.append(self.importer[path[-1]])
        return path[::-1]

    def pulled_by(self) -> dict[str, set[str]]:
        """Module -> the closure modules reached only through it (its import-tree subtree)."""
        pulled: dict[str, set[str]] = defaultdict(set)
        for module in self.importer:
            for ancestor in self.chain(module)[1:-1]:
                pulled[ancestor].add(module)
        return pulled


class ClosureQueryVerb(_BatchTargetQueryVerb):
    verb_name = "closure"
    help_text = (
        "In-repo transitive import closure of modules, with line counts, package `__init__` "
        "modules and the hub modules that pull each extra module in"
    )
    target_help = "Module(s) whose closure to compute (dotted or path)"

    @classmethod
    def configure_verb_arguments(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "--stop-at",
            action="append",
            default=[],
            metavar="PKG",
            help="Package treated as a boundary: listed as a dependency, not walked (repeatable)",
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Also follow imports inside functions (default: module-level imports only)",
        )
        parser.add_argument(
            "--hubs", type=int, default=10, help="Hub modules to print (default: 10)"
        )

    @classmethod
    def execute_one(
        cls, index: RepositoryQueryIndex, target: str, args: argparse.Namespace
    ) -> QueryResult:
        return cls.closure_result(index, (target,), args)

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        targets, _root = cls._split_targets_and_root(args)
        return cls.closure_result(index, targets, args)

    @classmethod
    def closure_result(
        cls, index: RepositoryQueryIndex, targets: Sequence[str], args: argparse.Namespace
    ) -> QueryResult:
        starts = []
        for target in targets:
            record = index.find_module(target)
            if record is None:
                return QueryResult.not_found(
                    "module", target, index.root, suggestions=index.suggest_modules(target)
                )
            starts.append(record.import_name)
        closure = ImportClosure.of(
            index, starts, tuple(args.stop_at), include_local=bool(args.include_local)
        )
        extra = [module for module in closure.importer if module not in closure.starts]
        by_package: dict[str, list[str]] = defaultdict(list)
        own = {start.split(".")[0] for start in closure.starts}
        for module in closure.importer:
            top = module.split(".")[0]
            by_package[".".join(module.split(".")[: 2 if top in own else 1])].append(module)
        pulled = closure.pulled_by()
        hubs = sorted(
            (hub for hub in pulled if hub not in closure.starts),
            key=lambda hub: sum(closure.lines[m] for m in pulled[hub]),
            reverse=True,
        )[: args.hubs]
        total = sum(closure.lines.values())
        lines = [
            f"CLOSURE of {', '.join(closure.starts)}: {len(closure.importer)} modules, "
            f"{total} lines ({len(extra)} modules beyond the start)",
            "  by package:",
            *(
                f"    {package}: {len(modules)} modules, "
                f"{sum(closure.lines[m] for m in modules)} lines"
                for package, modules in sorted(
                    by_package.items(), key=lambda item: -sum(closure.lines[m] for m in item[1])
                )
            ),
            "  hubs (modules pulling the most code in through themselves):",
            *(
                f"    {hub}: pulls {len(pulled[hub])} modules, "
                f"{sum(closure.lines[m] for m in pulled[hub])} lines; via "
                f"{' -> '.join(closure.chain(hub))}"
                for hub in hubs
            ),
        ]
        if closure.boundary:
            crossing: dict[str, set[str]] = defaultdict(set)
            for module, by in closure.boundary.items():
                crossing[module.split(".")[0]] |= by
            lines.append(
                f"  boundary ({', '.join(args.stop_at)}): {len(closure.boundary)} modules used "
                f"(full list in --json)"
            )
            lines.extend(
                f"    {package}: imported by {len(by)} closure module(s)"
                for package, by in sorted(crossing.items())
            )
        lines.append("  modules:")
        lines.extend(
            f"    {module} ({closure.lines[module]} lines)"
            + (f" <- {closure.importer[module]}" if closure.importer[module] else " [start]")
            for module in closure.importer
        )
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "starts": list(closure.starts),
                "modules": {
                    module: {"lines": closure.lines[module], "imported_by": closure.importer[module]}
                    for module in closure.importer
                },
                "boundary": {module: sorted(by) for module, by in closure.boundary.items()},
                "hubs": [
                    {"module": hub, "pulls": sorted(pulled[hub]), "chain": closure.chain(hub)}
                    for hub in hubs
                ],
            },
        )
