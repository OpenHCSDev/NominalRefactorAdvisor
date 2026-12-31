"""CLI runner for ``nra query`` structural inspection verbs."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from nominal_refactor_advisor.graph import ProgramGraph
from nominal_refactor_advisor.queries import (
    QueryResult,
    find_query_verb,
    registered_query_verbs,
)


def execute_query(
    verb_name: str,
    targets: Sequence[str] = (),
    *,
    root: Path | None = None,
    subtrees: Sequence[Path] = (),
    sibling_roots: Sequence[Path] = (),
    include_tests: bool = True,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    include_source: bool = False,
    print_timing: bool = False,
    limit: int = 40,
) -> QueryResult:
    verb_cls = find_query_verb(verb_name)
    if verb_cls is None:
        valid = ", ".join(v.verb_name for v in registered_query_verbs())
        raise ValueError(f"Unknown query verb {verb_name!r}; available verbs: {valid}")

    effective_root = root.resolve() if root is not None else Path.cwd().resolve()
    symbol_targets: list[str] = []
    for tok in targets:
        cand = Path(tok)
        if (
            root is None
            and verb_name not in ("file-context", "slice")
            and (tok == "." or (cand.is_dir() and (cand / "pyproject.toml").is_file()))
        ):
            effective_root = cand.resolve()
        else:
            symbol_targets.append(tok)
    if include_source and "--source" not in symbol_targets:
        symbol_targets.append("--source")

    graph = ProgramGraph.build(
        effective_root,
        subtrees=subtrees,
        sibling_roots=sibling_roots,
        include_tests=include_tests,
        use_cache=use_cache,
        cache_dir=cache_dir,
    )
    if print_timing:
        print(
            f"[nra query timing] loaded {len(graph.modules)} modules "
            f"(hits={graph.cache_hits}, misses={graph.cache_misses}) in {graph.load_seconds:.3f}s",
            file=sys.stderr,
        )
    return verb_cls().execute(graph, symbol_targets, limit=limit)


def run_query_argv(argv: Sequence[str], **kwargs: object) -> int:
    del kwargs
    verb_names = [v.verb_name for v in registered_query_verbs()]
    parser = argparse.ArgumentParser(
        prog="nra query",
        description=f"Run structural queries over ProgramGraph ({', '.join(verb_names)}).",
    )
    parser.add_argument(
        "verb", nargs="?", default="", help=f"Query verb: {', '.join(verb_names)}"
    )
    parser.add_argument(
        "targets", nargs="*", default=[], help="Target symbols, keywords, or paths."
    )
    parser.add_argument(
        "--root", type=Path, default=None, help="Primary repository root."
    )
    parser.add_argument(
        "--in",
        dest="in_subtrees",
        action="append",
        default=[],
        help="Restrict scan to subtree(s).",
    )
    parser.add_argument(
        "--with",
        dest="siblings",
        action="append",
        default=[],
        help="Sibling repo root.",
    )
    parser.add_argument(
        "--limit", type=int, default=40, help="Maximum items to display."
    )
    parser.add_argument(
        "--include-tests",
        action="store_true",
        default=True,
        help="Include test modules.",
    )
    parser.add_argument(
        "--no-tests",
        dest="include_tests",
        action="store_false",
        help="Exclude test modules.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Bypass stat-validated disk cache."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Override persistent cache directory.",
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Print cache hit/miss and load timing to stderr.",
    )
    parser.add_argument(
        "--source", action="store_true", help="Include source lines on symbol queries."
    )
    parser.add_argument("--json", action="store_true", help="Output JSON payload.")
    args, _ = parser.parse_known_args(list(argv))

    if not args.verb:
        parser.print_help()
        return 0

    root = args.root.resolve() if args.root is not None else None
    base_for_in = root if root is not None else Path.cwd().resolve()
    subtrees = [(base_for_in / p).resolve() for p in args.in_subtrees]
    siblings = [Path(s).resolve() for s in args.siblings]

    result = execute_query(
        args.verb,
        args.targets,
        root=root,
        subtrees=subtrees,
        sibling_roots=siblings,
        include_tests=args.include_tests,
        use_cache=not args.no_cache,
        cache_dir=args.cache_dir,
        include_source=args.source,
        print_timing=args.timing,
        limit=args.limit,
    )
    if args.json:
        print(
            json.dumps(
                {"verb": result.verb, "text": result.text, "payload": result.payload},
                indent=2,
            )
        )
    else:
        print(result.text)
    return 0


def process_main() -> None:
    raise SystemExit(run_query_argv(sys.argv[1:]))


if __name__ == "__main__":
    process_main()
