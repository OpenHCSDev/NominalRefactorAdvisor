"""CLI and programmatic entry point for `nra query`.

Dispatches every `QueryVerb` the `query_verbs` package registers over `RepositoryQueryIndex`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Never

from nominal_refactor_advisor.agent_tasks import UNDERSTAND, render_sections
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query_cross_repo import (
    load_sibling_indexes,
    with_sibling_uses,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import _matches_subtrees, _normalize_subtree_prefixes
from nominal_refactor_advisor.query_verbs.structure import QueryVerb

def registered_query_verbs() -> dict[str, type[QueryVerb]]:
    return dict(sorted(QueryVerb.__registry__.items()))


class _ProgrammaticQueryArgumentParser(argparse.ArgumentParser):
    """ArgumentParser variant that raises `ValueError` instead of calling `sys.exit`."""

    def error(self, message: str) -> Never:
        raise ValueError(message)

    def exit(self, status: int = 0, message: str | None = None) -> Never:
        raise ValueError((message or f"Query argument error (exit {status})").strip())


_QUERY_HELP_DESCRIPTION = (
    "Answer questions about Python code from a cached static index: no imports run, so\n"
    "torch/Qt-heavy repos answer in under a second (warm `nra-mcp`: milliseconds).\n"
    "Ask here before opening files or grepping; every verb takes `--json`, batch targets,\n"
    "`--include-tests`, and `--in SUBTREE` where it filters.\n\n"
    + render_sections((UNDERSTAND,))
    + "\n\nEvery verb, with its own --help:"
)


def _build_query_parser(
    *,
    parser_cls: type[argparse.ArgumentParser] = argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    parser = parser_cls(
        prog="nra query",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=_QUERY_HELP_DESCRIPTION,
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        help="Include tests/ and test_*.py modules in the query index",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Bypass the incremental stat-validated disk cache",
    )
    parser.add_argument(
        "--cache-dir",
        default="",
        help="Override the query index cache directory",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of compact text",
    )
    parser.add_argument(
        "--with",
        dest="with_roots",
        action="append",
        default=[],
        metavar="ROOT",
        help="Also report uses of the named declarations inside this sibling repository (repeatable)",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Print cache hit/miss counts and load timing to stderr",
    )

    subparsers = parser.add_subparsers(dest="verb", metavar="VERB")
    for verb_name, verb_cls in registered_query_verbs().items():
        sub = subparsers.add_parser(
            verb_name,
            help=verb_cls.help_text,
            description=verb_cls.help_text,
        )
        sub.add_argument(
            "--include-tests", action="store_true", default=argparse.SUPPRESS
        )
        sub.add_argument("--no-cache", action="store_true", default=argparse.SUPPRESS)
        sub.add_argument("--cache-dir", default=argparse.SUPPRESS)
        sub.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        sub.add_argument("--timing", action="store_true", default=argparse.SUPPRESS)
        sub.add_argument(
            "--with",
            dest="with_roots",
            action="append",
            default=argparse.SUPPRESS,
            metavar="ROOT",
            help="Also report uses of the named declarations inside this sibling repository (repeatable)",
        )
        verb_cls.configure_parser(sub)
    return parser


def parse_query_argv(
    argv: Sequence[str],
) -> tuple[type[QueryVerb], argparse.Namespace]:
    """Parse `nra query` argv without exiting and resolve its `QueryVerb` class."""

    parser = _build_query_parser(parser_cls=_ProgrammaticQueryArgumentParser)
    args = parser.parse_args(list(argv))
    verbs = registered_query_verbs()
    verb_cls = verbs.get(args.verb or "")
    if verb_cls is None:
        raise ValueError(f"Unknown query verb: {args.verb!r}")
    return verb_cls, args


def _scope_matching_nothing(
    index: RepositoryQueryIndex, subtrees: Sequence[str]
) -> QueryResult | None:
    """`--in PREFIX` that names no indexed file, said instead of an empty answer.

    `--in` filters by path from the repository root, so `--in toad` in a `src/` layout matches no
    file and every verb answered "0 sites" as if nothing called the target (agy-toad-ui, #nra
    31261). A prefix matching nothing says so, with the prefixes that end in the same path."""

    paths = [index.relpath(module.source_path) for module in index.modules]
    for prefix in _normalize_subtree_prefixes(subtrees):
        if any(_matches_subtrees(path, (prefix,)) for path in paths):
            continue
        tail = f"/{prefix}/"
        suggestions = sorted(
            {
                rooted[1 : rooted.index(tail) + len(tail) - 1]
                for rooted in (f"/{path}" for path in paths)
                if tail in rooted
            }
        )
        return QueryResult.not_found(
            "indexed file under --in", prefix, index.root, suggestions=suggestions[:5]
        )
    return None


def execute_query_with_index(
    index: RepositoryQueryIndex,
    verb_cls: type[QueryVerb],
    args: argparse.Namespace,
    siblings: Sequence[RepositoryQueryIndex] = (),
) -> QueryResult:
    """Execute one parsed `QueryVerb` against a preloaded `RepositoryQueryIndex`,
    then report the named declarations' uses inside each sibling index."""

    empty_scope = _scope_matching_nothing(index, vars(args).get("in_subtrees", ()))
    if empty_scope is not None:
        return empty_scope
    result = with_sibling_uses(
        verb_cls.execute(index, args), index, siblings, verb_cls.target_tokens(args)
    )
    read = [index.coverage, *(sibling.coverage for sibling in siblings)]
    return result.extended(
        [
            "",
            f"READ: {'; '.join(read)}"
            + ("" if siblings else " (add --with ROOT to count a consumer repository's uses)"),
        ],
        read_roots=read,
    )


def run_query_argv(argv: Sequence[str]) -> int:
    """Execute `nra query ...` from CLI argv and print result to stdout."""

    parser = _build_query_parser()
    if not argv:
        parser.print_help()
        return 0

    args = parser.parse_args(list(argv))
    verbs = registered_query_verbs()
    verb_cls = verbs.get(args.verb or "")
    if not verb_cls:
        parser.print_help()
        return 2

    root_path = verb_cls.resolve_root(args)
    cache_dir_override = Path(args.cache_dir) if args.cache_dir else None
    index = RepositoryQueryIndex.load(
        root_path,
        include_tests=bool(args.include_tests),
        use_cache=not bool(args.no_cache),
        cache_dir=cache_dir_override,
    )
    siblings = load_sibling_indexes(
        args.with_roots,
        include_tests=bool(args.include_tests),
        use_cache=not bool(args.no_cache),
        cache_dir=cache_dir_override,
    )
    # Bases installed outside the scan are read through the repository's venv, as a scan reads them.
    with InstalledModule.cached_if_unset(
        None, scanned=Path(root_path).resolve()
    ):
        result = execute_query_with_index(index, verb_cls, args, siblings)

    if args.timing:
        print(
            f"[nra query] modules={len(index.modules)} "
            f"cached={index.cache_hit_count} parsed={index.parsed_count} "
            f"load={index.load_seconds:.3f}s",
            file=sys.stderr,
        )

    if args.json:
        print(json.dumps(result.json_payload, indent=2, sort_keys=True))
    else:
        print(result.text)
    return result.exit_code


def process_main() -> int:
    """Entry point for the standalone `nra-query` console script."""

    code = run_query_argv(tuple(sys.argv[1:]))
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)


if __name__ == "__main__":
    process_main()
