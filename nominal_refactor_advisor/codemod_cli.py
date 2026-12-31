"""CLI runner for ``nra codemod`` C3-sound algebraic transformations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from nominal_refactor_advisor.graph import ProgramGraph
from nominal_refactor_advisor.morphisms import (
    ChainFixpointOperation,
    apply_morphism_plan_to_disk,
    find_operation_by_verb,
    registered_operations,
)


def run_codemod_argv(argv: Sequence[str]) -> int:
    op_names = [op.verb_name for op in registered_operations()]
    parser = argparse.ArgumentParser(
        prog="nra codemod",
        description=f"Execute C3-verified algebraic morphisms ({', '.join(op_names)}).",
    )
    parser.add_argument(
        "verb", nargs="?", default="", help=f"Morphism verb: {', '.join(op_names)}"
    )
    parser.add_argument(
        "targets", nargs="*", default=[], help="Target paths or class symbols."
    )
    parser.add_argument(
        "--root", type=Path, default=Path.cwd(), help="Primary repository root."
    )
    parser.add_argument(
        "--with",
        dest="siblings",
        action="append",
        default=[],
        help="Sibling repo root.",
    )
    parser.add_argument(
        "--mutate-siblings",
        action="store_true",
        help="Permit coordinated edits across --with sibling repos.",
    )
    parser.add_argument(
        "--into-existing",
        action="store_true",
        help="Merge moved module/package into existing destination.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Bypass stat-validated disk cache."
    )
    parser.add_argument(
        "--apply", action="store_true", help="Write verified edits to disk."
    )
    parser.add_argument(
        "--fixpoint", action="store_true", help="Iterate chain to fixpoint."
    )
    parser.add_argument(
        "--normalize-dynamic",
        action="store_true",
        help="Materialize dynamic declare_* calls.",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=6, help="Maximum fixpoint rounds."
    )
    args, _ = parser.parse_known_args(list(argv))

    if not args.verb:
        parser.print_help()
        return 0

    op_cls = find_operation_by_verb(args.verb)
    if op_cls is None:
        print(
            f"Unknown codemod verb {args.verb!r}. Available: {', '.join(op_names)}",
            file=sys.stderr,
        )
        return 2

    root = args.root.resolve()
    siblings = [Path(s).resolve() for s in args.siblings]
    graph = ProgramGraph.build(
        root,
        sibling_roots=siblings,
        mutate_siblings=args.mutate_siblings,
        use_cache=not args.no_cache,
    )

    op_targets = list(args.targets)
    if args.into_existing and "--into-existing" not in op_targets:
        op_targets.append("--into-existing")

    if issubclass(op_cls, ChainFixpointOperation):
        plan = ChainFixpointOperation().plan_fixpoint(
            graph,
            op_targets,
            max_rounds=args.max_rounds if args.fixpoint else 1,
            normalize_dynamic=args.normalize_dynamic,
        )
    else:
        plan = op_cls().plan(graph, op_targets)

    print(plan.summary)
    for note in plan.proof_notes:
        print(f"  - {note}")
    if not plan.edits:
        return 0
    if args.apply:
        apply_morphism_plan_to_disk(plan)
        print(f"Applied {len(plan.edits)} file edit(s).")
    else:
        for edit in plan.edits[:8]:
            diff_txt = edit.unified_diff(graph.owning_repo_root(edit.path))
            if diff_txt:
                print("\n".join(diff_txt.splitlines()[:35]))
        print("Dry-run plan verified (pass --apply to write edits).")
    return 0


def process_main() -> None:
    raise SystemExit(run_codemod_argv(sys.argv[1:]))


if __name__ == "__main__":
    process_main()
