"""Which tests and probes can run the code a diff changed: the proofs worth re-running.

openhcs-arraypipe re-ran every probe and suite after each kernel change because nothing said
which journeys reach `completion_reuse.py`. A test module can execute a changed module only if
its import closure contains it (importing `a.b.c` also runs `a/__init__.py` and
`a/b/__init__.py`) or a `conftest.py` above it does, so the affected set is the changed
modules' importers, transitively, plus the files under an affected `conftest.py`, filtered to
the requested subtrees. Changes inside a vendored submodule are diffed against the
submodule commit the superproject pinned at the base ref.

What this cannot see: code reached by a subprocess, `importlib` with a computed name, or a
plugin entry point. Each reported module carries its import chain to a changed module, so the
reason it was selected can be checked.
"""

from __future__ import annotations

import argparse
import subprocess
from collections import defaultdict
from pathlib import Path

from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.structure import SubtreeScopedQueryVerb
from nominal_refactor_advisor.scan_prediction import changed_python_paths


def _pinned_commit(superproject: Path, ref: str, submodule: Path) -> str:
    """The commit `ref` of `superproject` pins the submodule at, or "" when not a submodule."""
    listed = subprocess.run(
        ("git", "-C", str(superproject), "ls-tree", ref, str(submodule.relative_to(superproject))),
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    return listed[2] if len(listed) >= 3 and listed[1] == "commit" else ""


def changed_source_paths(index: RepositoryQueryIndex, ref: str) -> frozenset[str]:
    """Absolute paths of Python files changed since `ref`, in the root and in every vendored
    submodule (diffed against the commit `ref` pinned it at)."""

    changed = {str((index.root / path).resolve()) for path in changed_python_paths(index.root, ref)}
    for base in index.vendored_import_bases(index.root):
        repository = base.parent if base.name == "src" else base
        pinned = _pinned_commit(index.root, ref, repository)
        if pinned:
            changed |= {
                str((repository / path).resolve())
                for path in changed_python_paths(repository, pinned)
            }
    return frozenset(changed)


class AffectedQueryVerb(SubtreeScopedQueryVerb):
    verb_name = "affected"
    help_text = (
        "Tests and probes (under --in) whose import closure contains a module changed since "
        "--diff-base REF, each with its import chain: the proofs a diff can actually reach"
    )

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        super().configure_parser(parser)
        parser.add_argument(
            "--diff-base", required=True, metavar="REF", help="Git ref the change is measured from"
        )
        parser.add_argument(
            "--include-local",
            action="store_true",
            help="Also follow imports inside functions (default: module-level imports only)",
        )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        changed_paths = changed_source_paths(index, args.diff_base)
        changed = sorted(
            module.import_name
            for module in index.modules
            if str(Path(module.source_path).resolve()) in changed_paths
        )
        _upstream, downstream = index.internal_graph(include_local=bool(args.include_local))
        importers: dict[str, set[str]] = defaultdict(set)
        for module, users in downstream.items():
            importers[module] |= set(users)
            for depth in range(1, module.count(".") + 1):
                importers[module.rsplit(".", depth)[0]] |= set(users)
        reached_from: dict[str, str] = {module: "" for module in changed}
        queue = list(changed)
        while queue:
            module = queue.pop(0)
            for user in sorted(importers.get(module, ())):
                if user not in reached_from:
                    reached_from[user] = module
                    queue.append(user)

        # pytest imports every `conftest.py` above a test file before the file itself.
        affected_conftests = [
            Path(index.modules_by_name[module].source_path).parent
            for module in reached_from
            if module.rsplit(".", 1)[-1] == "conftest"
        ]
        for record in index.modules:
            directory = Path(record.source_path).parent
            conftest = next(
                (
                    folder
                    for folder in affected_conftests
                    if directory.is_relative_to(folder)
                ),
                None,
            )
            if conftest is not None and record.import_name not in reached_from:
                conftest_module = next(
                    module
                    for module in reached_from
                    if Path(index.modules_by_name[module].source_path) == conftest / "conftest.py"
                )
                reached_from[record.import_name] = conftest_module

        def chain(module: str) -> list[str]:
            path = [module]
            while reached_from.get(path[-1]):
                path.append(reached_from[path[-1]])
            return path

        affected = sorted(
            (
                index.relpath(index.modules_by_name[module].source_path),
                module,
            )
            for module in reached_from
            if cls.in_scope(args, index.relpath(index.modules_by_name[module].source_path))
        )
        lines = [
            cls.heading(index, args) + f" since {args.diff_base}",
            f"  changed modules ({len(changed)}): {', '.join(changed) or '(none)'}",
            f"  affected ({len(affected)}):",
            *(f"    {path}  via {' -> '.join(chain(module))}" for path, module in affected),
            "  not seen: code reached by subprocess, a computed importlib name or an entry point",
            *(
                []
                if index.include_tests
                else ["  tests are not indexed: pass --include-tests to select test modules"]
            ),
        ]
        return QueryResult.from_lines(
            lines,
            {
                "root": str(index.root),
                "diff_base": args.diff_base,
                "changed_modules": changed,
                "affected": [
                    {"path": path, "module": module, "chain": chain(module)}
                    for path, module in affected
                ],
            },
        )
