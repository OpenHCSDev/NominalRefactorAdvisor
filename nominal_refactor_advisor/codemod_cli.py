"""CLI runner for ``nra codemod`` C3-sound algebraic transformations."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from python_introspect.program_graph import ProgramGraph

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
        "targets",
        nargs="*",
        default=[],
        help="Target paths, expressions, or class symbols.",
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
        "--diff", action="store_true", help="Print full unified diff of planned edits."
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
    parser.add_argument(
        "--plan",
        default="",
        help="Strict JSON chain plan string, file path, or '-' for stdin.",
    )
    parser.add_argument(
        "--step",
        dest="steps",
        action="append",
        default=[],
        help="Explicit chain step ('verb arg1 arg2' or JSON).",
    )
    args, extra_flags = parser.parse_known_args(list(argv))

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

    op_targets = [*args.targets, *extra_flags]
    if args.verb == "require-param" and "--require" not in op_targets:
        op_targets.append("--require")
    if args.into_existing and "--into-existing" not in op_targets:
        op_targets.append("--into-existing")

    if issubclass(op_cls, ChainFixpointOperation) and (args.plan or args.steps):
        try:
            explicit_steps = ChainFixpointOperation.parse_explicit_steps(
                args.plan, args.steps
            )
            plan = ChainFixpointOperation().plan_steps(graph, explicit_steps)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 2
    elif issubclass(op_cls, ChainFixpointOperation):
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
        if args.diff:
            for edit in plan.edits:
                diff_txt = edit.unified_diff(graph.owning_repo_root(edit.path))
                if diff_txt:
                    print(diff_txt.rstrip())
        print(f"Applied {len(plan.edits)} file edit(s).")
    else:
        shown_edits = plan.edits if args.diff else plan.edits[:8]
        for edit in shown_edits:
            diff_txt = edit.unified_diff(graph.owning_repo_root(edit.path))
            if diff_txt:
                lines = diff_txt.splitlines()
                print("\n".join(lines if args.diff else lines[:35]))
        print("Dry-run plan verified (pass --apply to write edits).")
    return 0


def process_main() -> None:
    raise SystemExit(run_codemod_argv(sys.argv[1:]))


if __name__ == "__main__":
    process_main()
