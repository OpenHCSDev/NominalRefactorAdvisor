"""CLI and programmatic entry point for `nra query`.

Dispatches every `QueryVerb` the `query_verbs` package registers over `RepositoryQueryIndex`.
"""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member

import argparse
import importlib
import json
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Never

from nominal_refactor_advisor.heavy_run_client import heavy_run
from nominal_refactor_advisor.heavy_run_messages import QueryInvocation
from nominal_refactor_advisor.agent_tasks import UNDERSTAND, render_sections
from nominal_refactor_advisor.cli_progress import CliProgress
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.query_cross_repo import (
    load_sibling_indexes,
    with_sibling_uses,
)
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_records import matches_subtrees, normalize_subtree_prefixes
from nominal_refactor_advisor.query_root import add_option, normalize
from nominal_refactor_advisor.query_options import configure
from nominal_refactor_advisor.query_verbs.base import QueryVerb
from nominal_refactor_advisor.resident_store import ExecutionWorkingDirectory
from nominal_refactor_advisor.source_identity import SourceRoot

_VALUE_TAKING_GLOBAL_FLAGS: frozenset[str] = frozenset({"--root", "--cache-dir", "--with"})
_VERB_NAME_PATTERN = re.compile(
    r'^\s*verb_name(?:\s*:[^=]+)?\s*=\s*["\']([^"\']+)["\']',
    re.MULTILINE,
)


@lru_cache(maxsize=1)
def _query_verb_module_index() -> dict[str, str]:
    """Map each `QueryVerb.verb_name` to its module path without importing verb modules."""

    package_name = QueryVerb.__registry_config__.discovery_package
    if not package_name:
        return {}
    verbs_dir = Path(__file__).resolve().parent / "query_verbs"
    mapping: dict[str, str] = {}
    for module_path in sorted(verbs_dir.glob("*.py")):
        source = module_path.read_text(encoding="utf-8")
        for match in _VERB_NAME_PATTERN.finditer(source):
            mapping[match.group(1)] = f"{package_name}.{module_path.stem}"
    return mapping


def resolve_query_verb(verb_name: str) -> type[QueryVerb] | None:
    """Load only the module declaring `verb_name`, avoiding full query-verb discovery."""

    loaded = dict.get(QueryVerb.__registry__, verb_name)
    if loaded is not None:
        return loaded
    module_name = _query_verb_module_index().get(verb_name)
    if module_name is None:
        return None
    importlib.import_module(module_name)
    return dict.get(QueryVerb.__registry__, verb_name)


def _extract_requested_verb(argv: Sequence[str]) -> str | None:
    """Return the first positional verb token in `argv`, or None when top-level help is requested."""

    idx = 0
    while idx < len(argv):
        token = argv[idx]
        if token in ("-h", "--help"):
            return None
        if token in _VALUE_TAKING_GLOBAL_FLAGS:
            idx += 2
            continue
        if token.startswith("-"):
            idx += 1
            continue
        return token
    return None


def _verbs_for_argv(argv: Sequence[str]) -> dict[str, type[QueryVerb]]:
    requested = _extract_requested_verb(argv)
    if requested is not None:
        verb_cls = resolve_query_verb(requested)
        if verb_cls is not None:
            return {verb_cls.verb_name: verb_cls}
    return registered_query_verbs()


def registered_query_verbs() -> dict[str, type[QueryVerb]]:
    return dict(sorted(QueryVerb.__registry__.items()))


QueryProgress = declare_member('QueryProgress', (CliProgress,), command_prefix=QueryVerb.command_prefix)


class _ProgrammaticQueryArgumentParser(argparse.ArgumentParser):
    """ArgumentParser variant that raises `ValueError` instead of calling `sys.exit`."""

    def error(self, message: str) -> Never:
        raise ValueError(message)

    def exit(self, status: int = 0, message: str | None = None) -> Never:
        raise ValueError((message or f"Query argument error (exit {status})").strip())


_QUERY_HELP_DESCRIPTION = (
    "Answer questions about Python code from a cached static index without importing\n"
    "the target code. Cold loads build the index; warm queries reuse it. Use --timing\n"
    "for actual load/cache measurements. Progress goes to stderr; JSON stays on stdout.\n"
    "Ask here before opening files or grepping.\n"
    "Use each verb's --help for its target and scope options.\n\n"
    + render_sections((UNDERSTAND,))
    + "\n\nEvery verb, with its own --help:"
)


def _build_query_parser(
    verbs: Mapping[str, type[QueryVerb]],
    *,
    parser_cls: type[argparse.ArgumentParser] = argparse.ArgumentParser,
) -> argparse.ArgumentParser:
    parser = parser_cls(
        prog=" ".join(QueryVerb.command_prefix),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        description=_QUERY_HELP_DESCRIPTION,
    )
    add_option(parser, dest="root_before_verb")
    parser.set_defaults(root=None, root_override=None)
    configure(parser)

    subparsers = parser.add_subparsers(dest="verb", metavar="VERB")
    for verb_name, verb_cls in verbs.items():
        sub = subparsers.add_parser(
            verb_name,
            help=verb_cls.help_text,
            description=verb_cls.help_text,
        )
        configure(sub, suppress_defaults=True)
        verb_cls.configure_parser(sub)
        add_option(sub, default=argparse.SUPPRESS)
    return parser


def parse_query_argv(
    argv: Sequence[str],
) -> tuple[type[QueryVerb], argparse.Namespace]:
    """Parse `nra query` argv without exiting and resolve its `QueryVerb` class."""

    verbs = _verbs_for_argv(argv)
    parser = _build_query_parser(verbs, parser_cls=_ProgrammaticQueryArgumentParser)
    args = parser.parse_args(list(argv))
    verb_cls = verbs.get(args.verb or "")
    if verb_cls is None:
        raise ValueError(f"Unknown query verb: {args.verb!r}")
    normalize(args)
    verb_cls.resolve_root(args)
    return verb_cls, args


def _scope_matching_nothing(
    index: RepositoryQueryIndex, subtrees: Sequence[str]
) -> QueryResult | None:
    """`--in PREFIX` that names no indexed file, said instead of an empty answer.

    `--in` filters by path from the repository root, so `--in toad` in a `src/` layout matches no
    file and every verb answered "0 sites" as if nothing called the target (agy-toad-ui, #nra
    31261). A prefix matching nothing says so, with the prefixes that end in the same path."""

    paths = [index.relpath(module.source_path) for module in index.modules]
    for prefix in normalize_subtree_prefixes(subtrees):
        if any(matches_subtrees(path, (prefix,)) for path in paths):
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

    empty_scope = _scope_matching_nothing(index, verb_cls.scoped_subtrees(args))
    if empty_scope is not None:
        return empty_scope
    record_ghost_hit(f"nra:query:{verb_cls.verb_name}", repo="NominalRefactorAdvisor")
    # Bases outside the scan are read through the target repository's venv, for CLI and MCP alike.
    with InstalledModule.in_repo(index.root.resolve()):
        direct = verb_cls.execute_for_siblings(index, args, siblings) if siblings else None
        result = (
            direct
            if direct is not None
            else with_sibling_uses(
                verb_cls.execute(index, args), index, siblings, verb_cls.target_tokens(args)
            )
        )
    if verb_cls.suppresses_read_footer(args):
        return result
    read = [index.coverage, *(sibling.coverage for sibling in siblings)]
    return result.extended(
        [
            "",
            f"READ: {'; '.join(read)}"
            + ("" if siblings else " (add --with ROOT to count a consumer repository's uses)"),
        ],
        read_roots=read,
    )


def _run_query_through_heavy_server(
    argv: tuple[str, ...],
    root_path: Path,
    with_roots: tuple[Path, ...],
    local_run: Callable[[], int],
) -> int:
    primary_root = root_path.resolve()
    reader_roots = tuple(dict.fromkeys((primary_root, *(root.resolve() for root in with_roots))))
    print(
        f"nra: query roots (primary first): {shlex.join(str(root) for root in reader_roots)}; "
        f"requested: nra query {shlex.join(argv)}",
        file=sys.stderr,
        flush=True,
    )
    invocation = QueryInvocation(
        query_argv=argv,
        primary_root=primary_root,
        reader_roots=reader_roots,
    )

    @heavy_run
    def _dispatch(_inv: QueryInvocation) -> int:
        return local_run()

    return _dispatch(invocation)


def run_query_argv(argv: Sequence[str], *, use_heavy_run: bool = False) -> int:
    """Execute `nra query ...` from CLI argv and print result to stdout."""

    if not argv:
        _build_query_parser(registered_query_verbs()).print_help()
        return 0

    verbs = _verbs_for_argv(argv)
    parser = _build_query_parser(verbs)
    args = parser.parse_args(list(argv))
    verb_cls = verbs.get(args.verb or "")
    if not verb_cls:
        parser.print_help()
        return 2

    try:
        normalize(args)
        root_path = verb_cls.resolve_root(args)
        resolved_with_roots = tuple(
            ExecutionWorkingDirectory.resolve(root) for root in args.with_roots
        )
        for root in (root_path, *resolved_with_roots):
            SourceRoot.admit(root)
    except (ValueError, OSError) as error:
        parser.error(str(error))

    def _run_local() -> int:
        with QueryProgress.run():
            if not resolved_with_roots:
                fast_t0 = time.perf_counter()
                fast_hit = verb_cls.fast_absent_result(
                    root_path,
                    args,
                    include_tests=bool(args.include_tests),
                )
                if fast_hit is not None:
                    fast_result, coverage = fast_hit
                    record_ghost_hit(
                        f"nra:query:{verb_cls.verb_name}",
                        repo="NominalRefactorAdvisor",
                    )
                    if not verb_cls.suppresses_read_footer(args):
                        fast_result = fast_result.extended(
                            [
                                "",
                                f"READ: {coverage}"
                                " (add --with ROOT to count a consumer repository's uses)",
                            ],
                            read_roots=[coverage],
                        )
                    if args.timing:
                        print(
                            f"[nra query] modules=0 cached=0 parsed=0 "
                            f"load={time.perf_counter() - fast_t0:.3f}s",
                            file=sys.stderr,
                        )
                    if args.json:
                        print(json.dumps(fast_result.json_payload, indent=2, sort_keys=True))
                    else:
                        print(fast_result.text)
                    return fast_result.exit_code
            cache_dir_override = (
                ExecutionWorkingDirectory.resolve(args.cache_dir)
                if args.cache_dir
                else None
            )
            try:
                index = RepositoryQueryIndex.load(
                    root_path,
                    include_tests=bool(args.include_tests),
                    use_cache=not bool(args.no_cache),
                    cache_dir=cache_dir_override,
                )
                siblings = load_sibling_indexes(
                    tuple(str(root) for root in resolved_with_roots),
                    include_tests=bool(args.include_tests),
                    use_cache=not bool(args.no_cache),
                    cache_dir=cache_dir_override,
                )
            except (ValueError, OSError, SyntaxError) as error:
                parser.error(str(error))
            skipped_foreign = (
                *index.skipped_foreign_syntax,
                *(
                    item
                    for sibling in siblings
                    for item in sibling.skipped_foreign_syntax
                ),
            )
            if skipped_foreign:
                print(
                    f"[nra query] skipped {len(skipped_foreign)} non-Python-3 file(s) with foreign syntax "
                    f"(e.g. {skipped_foreign[0].format_notice()}); "
                    "pass --root <owned_file_or_dir> to scope to owned sources",
                    file=sys.stderr,
                )
            QueryProgress.phase(f"Resolving {args.verb} query")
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

    if use_heavy_run:
        return _run_query_through_heavy_server(
            tuple(argv), root_path, resolved_with_roots, _run_local
        )
    return _run_local()

def process_main() -> int:
    """Entry point for the standalone `nra-query` console script."""

    code = run_query_argv(tuple(sys.argv[1:]), use_heavy_run=True)
    sys.stdout.flush()
    sys.stderr.flush()
    raise SystemExit(code)


if __name__ == "__main__":
    process_main()
