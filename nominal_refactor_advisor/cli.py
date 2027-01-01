"""Primary CLI and programmatic analysis entrypoint for NominalRefactorAdvisor."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from python_introspect.program_graph import ProgramGraph

from nominal_refactor_advisor.diff_gate import run_diff_gate
from nominal_refactor_advisor.laws import evaluate_all_laws
from nominal_refactor_advisor.model import Finding
from nominal_refactor_advisor.morphisms import (
    ChainFixpointOperation,
    apply_morphism_plan_to_disk,
)


def _infer_root(paths: Sequence[Path]) -> Path:
    anchor = paths[0].resolve() if paths else Path.cwd().resolve()
    if anchor.is_file():
        anchor = anchor.parent
    for anc in (anchor, *anchor.parents):
        if (anc / "pyproject.toml").is_file() or (anc / ".git").exists():
            return anc
    return anchor


def _parse_pattern_classes(raw_entries: Sequence[str]) -> frozenset[str]:
    return frozenset(
        part.strip() for item in raw_entries for part in item.split(",") if part.strip()
    )


def analyze_path(
    path: Path | str,
    *,
    sibling_roots: Sequence[Path] = (),
    include_advisory: bool = False,
) -> list[Finding]:
    """Programmatically analyze ``path`` and return all structural ``Finding`` records."""
    target = Path(path).resolve()
    graph = ProgramGraph.build(target, sibling_roots=sibling_roots)
    return evaluate_all_laws(graph, include_advisory=include_advisory)


def run_fix_argv(argv: Sequence[str]) -> int:
    """Execute ``nra fix`` preview or ``--apply`` fixpoint compression."""
    parser = argparse.ArgumentParser(
        prog="nra fix", description="Preview or apply Rung-5 fixpoint morphisms."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=[],
        help="Target files, FILE:LINE anchors, directories, or symbols.",
    )
    parser.add_argument(
        "--frontier", action="store_true", help="Run repo-wide fixpoint across root."
    )
    parser.add_argument(
        "--root", type=Path, default=None, help="Primary repository root."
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
        "--no-cache", action="store_true", help="Bypass stat-validated disk cache."
    )
    parser.add_argument(
        "--apply", action="store_true", help="Write verified edits to disk."
    )
    parser.add_argument(
        "--normalize-dynamic",
        action="store_true",
        help="Materialize dynamic declare_* classes first.",
    )
    parser.add_argument(
        "--max-rounds", type=int, default=6, help="Maximum fixpoint rounds."
    )
    args, _ = parser.parse_known_args(list(argv))

    raw_targets = (
        ["."]
        if (args.frontier or not args.targets)
        else [str(t).split(":", 1)[0] for t in args.targets]
    )
    root = (
        args.root.resolve()
        if args.root is not None
        else _infer_root([Path(raw_targets[0])])
    )
    siblings = [Path(s).resolve() for s in args.siblings]
    graph = ProgramGraph.build(
        root,
        sibling_roots=siblings,
        mutate_siblings=args.mutate_siblings,
        use_cache=not args.no_cache,
    )
    op = ChainFixpointOperation()
    plan = op.plan_fixpoint(
        graph,
        [] if (args.frontier or raw_targets == ["."]) else raw_targets,
        max_rounds=args.max_rounds,
        normalize_dynamic=args.normalize_dynamic,
    )
    print(plan.summary)
    for note in plan.proof_notes:
        print(f"  - {note}")
    if not plan.edits:
        return 0
    if args.apply:
        apply_morphism_plan_to_disk(plan)
        print(f"Applied {len(plan.edits)} file edit(s).")
    else:
        for edit in plan.edits[:10]:
            diff_txt = edit.unified_diff(graph.owning_repo_root(edit.path))
            if diff_txt:
                print("\n".join(diff_txt.splitlines()[:40]))
        apply_args = shlex.join([a for a in argv if a != "--apply"])
        suffix = f" {apply_args}" if apply_args else ""
        print(f"Apply: nra fix --apply{suffix}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run structural scan or ``--diff-base`` ratchet gate."""
    raw = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="nominal-refactor-advisor",
        description="TOSEM Paper 1 Rung-5 nominal refactoring advisor and C3 quotient verifier.",
    )
    parser.add_argument(
        "paths", nargs="*", default=["."], help="Files or directories to analyze."
    )
    parser.add_argument(
        "--diff-base", default="", help="Git base ref for structural diff gate."
    )
    parser.add_argument(
        "--fail-on-new",
        action="store_true",
        help="Exit non-zero if new blocking findings appear.",
    )
    parser.add_argument(
        "--require-compression",
        action="store_true",
        help="With --diff-base, fail if changed Python files achieve zero net class/LOC reduction.",
    )
    parser.add_argument(
        "--allow-zero-compression",
        action="store_true",
        help="Permit zero net class/LOC deletion even when --require-compression is passed.",
    )
    parser.add_argument(
        "--class",
        dest="pattern_classes",
        action="append",
        default=[],
        help="Filter scan/gate to comma-separated pattern_id(s).",
    )
    parser.add_argument(
        "--expect-zero",
        action="store_true",
        help="Exit non-zero if any finding remains in the selected pattern set.",
    )
    parser.add_argument(
        "--class-complete",
        action="store_true",
        help="With --diff-base, fail if any touched pattern_id still has surviving findings.",
    )
    parser.add_argument(
        "--raw-findings",
        action="store_true",
        help="Emit every individual finding line without truncation.",
    )
    parser.add_argument(
        "--no-economics", action="store_true", help="Accepted for CI CLI compatibility."
    )
    parser.add_argument(
        "--with",
        dest="siblings",
        action="append",
        default=[],
        help="Sibling repo root.",
    )
    parser.add_argument(
        "--no-cache", action="store_true", help="Bypass stat-validated disk cache."
    )
    parser.add_argument(
        "--timing",
        action="store_true",
        help="Print cache hit/miss and load timing to stderr.",
    )
    parser.add_argument(
        "--advisory",
        action="store_true",
        help="Include advisory dynamic-factory observations.",
    )
    parser.add_argument(
        "--json", action="store_true", help="Emit machine-readable JSON findings."
    )
    args, _ = parser.parse_known_args(raw)

    target_paths = [Path(p).resolve() for p in args.paths]
    repo_root = _infer_root(target_paths)
    siblings = [Path(s).resolve() for s in args.siblings]
    selected_classes = _parse_pattern_classes(args.pattern_classes)

    if args.diff_base:
        code, report = run_diff_gate(
            repo_root,
            subtrees=target_paths,
            diff_base=args.diff_base,
            fail_on_new=args.fail_on_new,
            require_compression=args.require_compression,
            allow_zero_compression=args.allow_zero_compression,
            class_complete=args.class_complete,
            pattern_classes=selected_classes,
            expect_zero=args.expect_zero,
            sibling_roots=siblings,
        )
        print(report)
        return code

    graph = ProgramGraph.build(
        repo_root,
        subtrees=target_paths,
        sibling_roots=siblings,
        use_cache=not args.no_cache,
    )
    if args.timing:
        print(
            f"[nra timing] loaded {len(graph.modules)} modules "
            f"(hits={graph.cache_hits}, misses={graph.cache_misses}) in {graph.load_seconds:.3f}s",
            file=sys.stderr,
        )
    findings = [
        f
        for f in evaluate_all_laws(graph, include_advisory=args.advisory)
        if not selected_classes or f.pattern_id in selected_classes
    ]
    blocking_findings = [f for f in findings if f.blocks_gate]
    should_fail = (args.fail_on_new and bool(blocking_findings)) or (
        args.expect_zero and bool(findings)
    )
    if args.json:
        payload = [
            {
                "pattern_id": f.pattern_id,
                "title": f.title,
                "message": f.message,
                "path": str(f.location.path),
                "lineno": f.location.lineno,
                "symbol": f.symbol,
                "removable_classes": f.removable_classes,
                "removable_loc": f.removable_loc,
                "severity": f.severity_label,
            }
            for f in findings
        ]
        print(json.dumps(payload, indent=2))
        return 1 if should_fail else 0

    prod_mods = [m for m in graph.modules if m.is_writable and not m.is_test]
    prod_cls = [q for q in graph.declarations if graph.is_writable_prod_class(q)]
    prod_loc = sum(m.line_count for m in prod_mods)
    rem_cls = len(graph.compute_removable_class_ledger().removable_qualnames)
    rem_loc = sum(f.removable_loc for f in blocking_findings)
    print(
        f"# NominalRefactorAdvisor Clean-Core Scan ({len(prod_mods)} prod modules | "
        f"{prod_loc:,} LOC | {len(prod_cls):,} classes | {len(findings):,} finding(s) | "
        f"{rem_cls:,} removable class(es), ~{rem_loc:,} removable LOC)"
    )
    for finding in findings:
        print(finding.format_line(repo_root))
    return 1 if should_fail else 0


def process_main() -> None:
    raise SystemExit(main())


if __name__ == "__main__":
    process_main()
