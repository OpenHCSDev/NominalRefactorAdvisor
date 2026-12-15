"""Global symbol-level boundary planner & stratum DAG evaluator (`nra boundary` / `nra query boundary`).

Partitions any architectural boundary (declared in `[tool.nominal-refactor-advisor.strata]` or
passed via `--lower` / `--upper` / `--forbid-external`) into three exact buckets over the
symbol-level dependency graph:
  1. Pure hoists (modules with 0 transitive deps on upper/forbidden externals)
  2. Mixed-file splits (modules whose symbol graph cleanly separates lower-clean vs upper-bound)
  3. True min-cut inversion seams (globally minimum vertex cut needing an ABC/hook)
plus symbol-level co-location vs semantic cycle classification and `min_legal_stratum` /
`max_caller_stratum` inversion proofs.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from nominal_refactor_advisor.codemod_cli import (
    CodemodCliVerb,
    CodemodExecutionResult,
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
    RefactorRecipeOperation,
    _parse_chain_step_args,
    run_codemod,
    snapshot_from_paths,
)
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.query_index import QueryResult, RepositoryQueryIndex
from nominal_refactor_advisor.query_root import QueryRoot
from nominal_refactor_advisor.query_verbs.base import PlanEmittingQueryMixin, UnscopedQueryVerb
from nominal_refactor_advisor.stratum_contract import StratumGraph
from nominal_refactor_advisor.subgraph_leverage import (
    LayerHubRank,
    compute_layer_hub_ranking,
    parse_layer_rule,
)
from nominal_refactor_advisor.symbol_graph import (
    BoundaryPlan,
    SymbolDependencyGraph,
    SymbolStratumBounds,
)


def _resolve_layer_spec(
    specs: Sequence[str],
    stratum_graph: StratumGraph,
) -> tuple[tuple[str, ...], frozenset[str], str]:
    """Expand stratum names (if declared) or raw module prefixes into `(prefixes, forbid_ext, label)`."""

    prefixes: list[str] = []
    forbid_ext: set[str] = set()
    labels: list[str] = []
    for raw in specs:
        for item in raw.split(","):
            token = item.strip()
            if not token:
                continue
            labels.append(token)
            decl = stratum_graph.by_name.get(token)
            if decl is not None:
                prefixes.extend(decl.modules)
                forbid_ext.update(decl.forbid_external)
            else:
                prefixes.append(token)
    return (
        tuple(dict.fromkeys(prefixes)),
        frozenset(forbid_ext),
        ",".join(labels) if labels else "",
    )


def _format_plan_lines(
    plan: BoundaryPlan,
    *,
    limit: int,
    dest_dir_label: str = "<dest_dir>",
) -> list[str]:
    lines: list[str] = [
        f"BOUNDARY {plan.lower_label}  <-x-  {plan.upper_label}"
        + (
            f"  [forbid-external: {', '.join(plan.forbid_externals)}]"
            if plan.forbid_externals
            else ""
        ),
        (
            f"  summary: {len(plan.pure_hoists)} pure hoist(s) | "
            f"{len(plan.mixed_file_splits)} mixed-file split(s) | "
            f"{len(plan.inversion_seams)} min-cut inversion seam(s) | "
            f"{len(plan.colocation_cycles)} co-location cycle(s) | "
            f"{len(plan.semantic_cycles)} true semantic cycle(s)"
        ),
    ]

    if plan.pure_hoists:
        lines.append(f"  1. PURE HOISTS ({len(plan.pure_hoists)} modules — 0 upper/forbidden deps, move whole file):")
        for mod in plan.pure_hoists[:limit]:
            dst_name = Path(mod.file_path).name
            lines.append(
                f"     - {mod.module_name} ({mod.file_path}) — {mod.total_symbols} symbol(s) lower-clean"
            )
            lines.append(
                f"       cmd: nra codemod move {mod.file_path} {dest_dir_label}/{dst_name} --apply"
            )
        if len(plan.pure_hoists) > limit:
            lines.append(f"     ... (+{len(plan.pure_hoists) - limit} more)")

    if plan.mixed_file_splits:
        lines.append(f"  2. MIXED-FILE SPLITS ({len(plan.mixed_file_splits)} modules — clean symbol partition, 0 lower->upper edges):")
        for mod in plan.mixed_file_splits[:limit]:
            bridges = ", ".join(s.rsplit(".", 1)[-1] for s in mod.bridge_symbols[:5])
            if len(mod.bridge_symbols) > 5:
                bridges += f" (+{len(mod.bridge_symbols) - 5})"
            lines.append(
                f"     - {mod.module_name} ({mod.file_path}): "
                f"{len(mod.clean_symbols)} of {mod.total_symbols} lower-clean | "
                f"{len(mod.bridge_symbols)} bridge/upper [{bridges}]"
            )
            if mod.clean_symbols:
                clean_roots = ",".join(s.rsplit(".", 1)[-1] for s in mod.clean_symbols)
                stop_suffix = ""
                if mod.bridge_symbols:
                    stop_names = ",".join(s.rsplit(".", 1)[-1] for s in mod.bridge_symbols)
                    stop_suffix = f" --stop {stop_names}"
                dst_stem = Path(mod.file_path).stem
                lines.append(
                    f"       cmd: nra codemod extract {mod.file_path} "
                    f"{dest_dir_label}/{dst_stem}_extracted.py --roots {clean_roots}{stop_suffix} --apply"
                )
        if len(plan.mixed_file_splits) > limit:
            lines.append(f"     ... (+{len(plan.mixed_file_splits) - limit} more)")

    if plan.inversion_seams:
        lines.append(f"  3. TRUE MIN-CUT INVERSION SEAMS ({len(plan.inversion_seams)} symbol(s) — minimum ABC/hook cut set):")
        for seam in plan.inversion_seams[:limit]:
            reasons: list[str] = []
            if seam.forbidden_externals:
                reasons.append("ext:" + ",".join(seam.forbidden_externals))
            if seam.crossing_targets:
                reasons.append("deps:" + ",".join(seam.crossing_targets[:3]))
            caller_note = (
                f" | callers: {', '.join(seam.lower_callers[:3])}"
                if seam.lower_callers
                else ""
            )
            lines.append(
                f"     - {seam.symbol.fqn} ({seam.symbol.file_path}:{seam.symbol.line}) "
                f"[{'; '.join(reasons)}]{caller_note}"
            )
        if len(plan.inversion_seams) > limit:
            lines.append(f"     ... (+{len(plan.inversion_seams) - limit} more)")
    else:
        lines.append("  3. TRUE MIN-CUT INVERSION SEAMS: 0 (boundary is cleanly separable without new ABCs!)")

    if plan.colocation_cycles:
        lines.append(f"  CO-LOCATION CYCLES ({len(plan.colocation_cycles)} — symbol graph is a DAG, split containers):")
        for cyc in plan.colocation_cycles[:limit]:
            lines.append(f"     - {', '.join(cyc.file_scc)}")
    if plan.semantic_cycles:
        lines.append(f"  TRUE SEMANTIC CYCLES ({len(plan.semantic_cycles)}):")
        for cyc in plan.semantic_cycles[:limit]:
            lines.append(f"     - {cyc.summary_line()}")

    if plan.pure_hoists or plan.mixed_file_splits:
        lines.append(
            f"  -> 1-command split: nra boundary --lower {plan.lower_label} "
            f"--upper {plan.upper_label} --dest-dir {dest_dir_label} "
            "--execute-plan [--apply] [--drop-failing]"
        )

    return lines


def _format_stratum_bounds_lines(
    bounds: Sequence[SymbolStratumBounds],
    *,
    limit: int,
) -> list[str]:
    inverted = [b for b in bounds if b.is_inverted]
    misplaced = [b for b in bounds if b.is_misplaced]
    lines: list[str] = [
        f"STRATUM LATTICE AUDIT: {len(inverted)} proved inversion(s) | {len(misplaced)} misplaced symbol(s)",
    ]
    if inverted:
        lines.append("  PROVED INVERSIONS (min_legal_stratum > max_caller_stratum — needs ABC/hook seam):")
        for item in inverted[:limit]:
            min_s = ",".join(item.min_legal_strata) or "(none: incompatible deps)"
            max_s = ",".join(item.max_caller_strata) or "(none)"
            lines.append(
                f"    - {item.symbol.fqn} ({item.symbol.file_path}:{item.symbol.line}) "
                f"[declared={item.declared_stratum or '?'} | min_legal={min_s} | max_caller={max_s}]"
            )
        if len(inverted) > limit:
            lines.append(f"    ... (+{len(inverted) - limit} more)")
    if misplaced:
        lines.append("  MISPLACED SYMBOLS (feasible target stratum exists — move symbol):")
        for item in misplaced[:limit]:
            lines.append(
                f"    - {item.symbol.fqn} ({item.symbol.file_path}:{item.symbol.line}) "
                f"[declared={item.declared_stratum} -> legal={','.join(item.feasible_strata)}]"
            )
        if len(misplaced) > limit:
            lines.append(f"    ... (+{len(misplaced) - limit} more)")
    return lines




def _build_boundary_chain_steps(
    plans: Sequence[BoundaryPlan],
    *,
    root: Path,
    dest_dir: Path,
    limit: int,
) -> list[list[str]]:
    steps: list[list[str]] = []
    seen_sources: set[str] = set()
    for plan in plans:
        for mod in plan.pure_hoists[:limit]:
            src_path = (root / mod.file_path).resolve()
            src_key = str(src_path)
            if src_key in seen_sources:
                continue
            dst_path = (dest_dir / src_path.name).resolve()
            if src_path == dst_path:
                continue
            seen_sources.add(src_key)
            steps.append(["move", str(src_path), str(dst_path)])
        for mod in plan.mixed_file_splits[:limit]:
            if not mod.clean_symbols:
                continue
            src_path = (root / mod.file_path).resolve()
            src_key = str(src_path)
            if src_key in seen_sources:
                continue
            roots = ",".join(sym.rsplit(".", 1)[-1] for sym in mod.clean_symbols)
            dst_path = (dest_dir / f"{src_path.stem}_extracted.py").resolve()
            if src_path == dst_path:
                continue
            seen_sources.add(src_key)
            step = ["extract", str(src_path), str(dst_path), "--roots", roots]
            if mod.bridge_symbols:
                stops = ",".join(sym.rsplit(".", 1)[-1] for sym in mod.bridge_symbols)
                step.extend(["--stop", stops])
            steps.append(step)
    return steps


@dataclass(frozen=True)
class BoundaryStepFailure:
    """One boundary split step that failed preflight when `--drop-failing` is active."""

    step: tuple[str, ...]
    reason: str


@dataclass(frozen=True)
class BoundaryPlanExecutionResult:
    """Result of directly executing a `BoundaryPlan` via NRA's codemod engine."""

    applied: bool
    executed_steps: tuple[tuple[str, ...], ...] = ()
    dropped_steps: tuple[BoundaryStepFailure, ...] = ()
    created_files: tuple[str, ...] = ()
    modified_files: tuple[str, ...] = ()
    deleted_files: tuple[str, ...] = ()

    @classmethod
    def from_codemod(
        cls,
        result: CodemodExecutionResult,
        *,
        applied: bool,
        executed_steps: Sequence[tuple[str, ...]] = (),
        dropped_steps: Sequence[BoundaryStepFailure] = (),
    ) -> BoundaryPlanExecutionResult:
        created = tuple(result.created_file_paths)
        created_set = set(created)
        modified = tuple(
            path for path in result.changed_file_paths if path not in created_set
        )
        return cls(
            applied=applied,
            executed_steps=tuple(executed_steps),
            dropped_steps=tuple(dropped_steps),
            created_files=created,
            modified_files=modified,
            deleted_files=tuple(result.deleted_file_paths),
        )

    def to_json_dict(self) -> dict[str, object]:
        return asdict(self)

    def format_lines(self) -> list[str]:
        mode = "APPLIED" if self.applied else "DRY-RUN"
        lines = [
            f"BOUNDARY SPLIT {mode}: {len(self.executed_steps)} step(s) executed | "
            f"{len(self.dropped_steps)} dropped | "
            f"{len(self.created_files)} created, {len(self.modified_files)} modified, "
            f"{len(self.deleted_files)} deleted",
        ]
        for path in self.created_files:
            lines.append(f"  + {path}")
        for path in self.modified_files:
            lines.append(f"  ~ {path}")
        for path in self.deleted_files:
            lines.append(f"  - {path}")
        for failure in self.dropped_steps:
            lines.append(f"  ! DROPPED {' '.join(failure.step)}: {failure.reason}")
        if not self.applied and self.executed_steps:
            lines.append("  (dry-run preview — re-run with --apply to write changes to disk)")
        return lines


_BOUNDARY_PREFLIGHT_ERRORS = (
    CodemodOperationPreflightError,
    CodemodPlanPreflightError,
    FileNotFoundError,
    ValueError,
)


def _record_step_failure(
    dropped: list[BoundaryStepFailure],
    step: tuple[str, ...],
    exc: Exception,
    *,
    drop_failing: bool,
) -> None:
    if not drop_failing:
        raise exc
    dropped.append(BoundaryStepFailure(step=step, reason=str(exc)))


def execute_boundary_plan_steps(
    steps: Sequence[Sequence[str]],
    *,
    root: Path,
    apply: bool,
    drop_failing: bool,
) -> BoundaryPlanExecutionResult:
    """Execute planned boundary move/extract steps over a single parsed snapshot."""
    if not steps:
        return BoundaryPlanExecutionResult(applied=apply)

    snapshot = snapshot_from_paths(
        (str(root.resolve()),),
        include_tests=True,
        auto_context=True,
    )
    verbs_by_name = {
        verb.verb_name: verb
        for verb in CodemodCliVerb.concrete_members()
    }

    parsed_steps: list[tuple[tuple[str, ...], tuple[RefactorRecipeOperation, ...]]] = []
    dropped: list[BoundaryStepFailure] = []

    for idx, raw_step in enumerate(steps, start=1):
        step_tuple = tuple(raw_step)
        verb_name, *verb_args = step_tuple
        step_verb = verbs_by_name.get(verb_name)
        if step_verb is None:
            _record_step_failure(
                dropped,
                step_tuple,
                ValueError(f"boundary step {idx} references unknown codemod verb `{verb_name}`"),
                drop_failing=drop_failing,
            )
            continue
        try:
            step_args = _parse_chain_step_args(step_verb, verb_args, idx)
            ops = tuple(step_verb.build_operations(step_args, snapshot))
        except _BOUNDARY_PREFLIGHT_ERRORS as exc:
            _record_step_failure(dropped, step_tuple, exc, drop_failing=drop_failing)
            continue
        parsed_steps.append((step_tuple, ops))

    selected_steps = parsed_steps
    result: CodemodExecutionResult | None = None
    if selected_steps:
        combined_ops = tuple(op for _, ops in selected_steps for op in ops)
        try:
            result = run_codemod(combined_ops, apply=apply, snapshot=snapshot)
        except _BOUNDARY_PREFLIGHT_ERRORS:
            if not drop_failing:
                raise
            valid_steps: list[tuple[tuple[str, ...], tuple[RefactorRecipeOperation, ...]]] = []
            for step_tuple, ops in selected_steps:
                try:
                    run_codemod(ops, apply=False, snapshot=snapshot)
                except _BOUNDARY_PREFLIGHT_ERRORS as exc:
                    _record_step_failure(dropped, step_tuple, exc, drop_failing=True)
                    continue
                valid_steps.append((step_tuple, ops))
            selected_steps = valid_steps
            if selected_steps:
                surviving_ops = tuple(op for _, ops in selected_steps for op in ops)
                result = run_codemod(surviving_ops, apply=apply, snapshot=snapshot)

    executed = tuple(step for step, _ in selected_steps)
    if result is None:
        return BoundaryPlanExecutionResult(
            applied=apply,
            executed_steps=executed,
            dropped_steps=tuple(dropped),
        )
    return BoundaryPlanExecutionResult.from_codemod(
        result,
        applied=apply,
        executed_steps=executed,
        dropped_steps=dropped,
    )

class BoundaryQueryVerb(PlanEmittingQueryMixin, UnscopedQueryVerb):
    """Global symbol-level boundary planner & stratum DAG evaluator."""

    verb_name = "boundary"
    help_text = (
        "Global symbol-level boundary planner (pure hoists, mixed-file splits, min-cut inversion seams)"
    )
    unscoped_because = "Computes the global symbol-level min-cut boundary plan across the whole repository."

    @classmethod
    def configure_parser(cls, parser: argparse.ArgumentParser) -> None:
        parser.add_argument(
            "root",
            nargs="?",
            default=None,
            help="Repository root directory (default: current directory)",
        )
        parser.add_argument(
            "--lower",
            action="append",
            default=[],
            help="Lower stratum name (from pyproject.toml) or module prefix (repeatable)",
        )
        parser.add_argument(
            "--upper",
            action="append",
            default=[],
            help="Upper stratum name (from pyproject.toml) or module prefix (repeatable)",
        )
        parser.add_argument(
            "--forbid-external",
            action="append",
            default=[],
            help="External root package banned in --lower (repeatable, comma-separated allowed)",
        )
        parser.add_argument(
            "--layer-rule",
            action="append",
            default=[],
            dest="layer_rules",
            help="First-class forbidden layer rule 'LOWER !-> UPPER' (e.g. 'L1 !-> L3', repeatable)",
        )
        parser.add_argument(
            "--limit",
            type=int,
            default=25,
            help="Maximum items shown per bucket (default: 25)",
        )
        parser.add_argument(
            "--emit-plan",
            action="store_true",
            help="Emit a JSON plan (`{'steps': [...]}`) pipeable into `nra codemod chain --plan -`",
        )
        parser.add_argument(
            "--dest-dir",
            default=None,
            help="Destination package directory for hoisted/extracted modules when --emit-plan or --execute-plan is set",
        )
        parser.add_argument(
            "--execute-plan",
            action="store_true",
            help="Execute planned pure hoists and mixed-file splits directly via NRA's codemod engine (dry-run preview unless --apply is set; requires --dest-dir)",
        )
        parser.add_argument(
            "--apply",
            action="store_true",
            help="Write planned boundary split changes to disk (implies --execute-plan; requires --dest-dir)",
        )
        parser.add_argument(
            "--drop-failing",
            action="store_true",
            help="When used with --execute-plan/--apply, skip steps whose preflight fails and apply remaining valid steps",
        )

    @classmethod
    def execute(cls, index: RepositoryQueryIndex, args: argparse.Namespace) -> QueryResult:
        stratum_graph = DeclaredRoot.stratum_graph_for(index.root)
        sym_graph = SymbolDependencyGraph.from_query_index(index)
        limit = max(1, int(args.limit))

        extra_forbid: set[str] = set()
        for raw in args.forbid_external:
            for tok in raw.split(","):
                tok = tok.strip()
                if tok:
                    extra_forbid.add(tok.split(".", 1)[0])

        plans: list[BoundaryPlan] = []
        hub_sections: list[tuple[str, tuple[LayerHubRank, ...]]] = []

        if args.layer_rules:
            for raw_rule in args.layer_rules:
                low_tok, up_tok = parse_layer_rule(raw_rule)
                low_pref, low_forbid, low_lbl = _resolve_layer_spec((low_tok,), stratum_graph)
                up_pref, _up_forbid, up_lbl = _resolve_layer_spec((up_tok,), stratum_graph)
                forbid_ext = low_forbid | extra_forbid
                plans.append(
                    sym_graph.plan_boundary(
                        lower_prefixes=low_pref,
                        upper_prefixes=up_pref,
                        lower_label=low_lbl,
                        upper_label=up_lbl,
                        forbid_externals=forbid_ext,
                    )
                )
                hubs = compute_layer_hub_ranking(
                    sym_graph,
                    lower_prefixes=low_pref,
                    upper_prefixes=up_pref,
                    lower_label=low_lbl,
                    upper_label=up_lbl,
                    forbidden_externals=forbid_ext,
                )
                hub_sections.append((f"{low_lbl} !-> {up_lbl}", hubs))
        elif args.lower or args.upper:
            lower_prefixes, lower_forbid, lower_label = _resolve_layer_spec(
                args.lower, stratum_graph
            )
            upper_prefixes, _upper_forbid, upper_label = _resolve_layer_spec(
                args.upper, stratum_graph
            )
            if not lower_prefixes:
                return QueryResult.from_lines(
                    ["boundary: --lower matched no stratum or module prefix"],
                    {"error": "missing --lower"},
                )
            if not upper_prefixes:
                # Default upper to all modules outside lower
                upper_prefixes = tuple(
                    sorted(
                        {
                            mod.split(".", 1)[0]
                            for mod in sym_graph.module_paths
                            if not any(
                                mod == lp or mod.startswith(f"{lp}.") for lp in lower_prefixes
                            )
                        }
                    )
                )
                upper_label = "non-" + lower_label
            plans.append(
                sym_graph.plan_boundary(
                    lower_prefixes=lower_prefixes,
                    upper_prefixes=upper_prefixes,
                    forbid_externals=lower_forbid | frozenset(extra_forbid),
                    lower_label=lower_label,
                    upper_label=upper_label,
                )
            )
        elif stratum_graph.has_strata:
            # Plan every illegal lower -> upper stratum pair across the declared DAG!
            for lower_decl in stratum_graph.strata:
                upper_strata = [
                    other
                    for other in stratum_graph.strata
                    if other.name != lower_decl.name
                    and not stratum_graph.allows(lower_decl.name, other.name)
                ]
                upper_prefixes = tuple(
                    dict.fromkeys(p for u in upper_strata for p in u.modules)
                )
                has_constraint = bool(upper_prefixes or lower_decl.forbid_external or extra_forbid)
                if not has_constraint:
                    continue
                upper_label = ",".join(u.name for u in upper_strata) or "(externals)"
                plans.append(
                    sym_graph.plan_boundary(
                        lower_prefixes=lower_decl.modules,
                        upper_prefixes=upper_prefixes,
                        forbid_externals=lower_decl.forbid_external | frozenset(extra_forbid),
                        lower_label=lower_decl.name,
                        upper_label=upper_label,
                    )
                )
        else:
            return QueryResult.from_lines(
                [
                    "No [tool.nominal-refactor-advisor.strata] declared in pyproject.toml and no --lower/--upper supplied.",
                    "Usage: nra boundary --lower <stratum-or-pkg> --upper <stratum-or-pkg> [--forbid-external numpy,torch] [ROOT]",
                ],
                {"plans": [], "stratum_audit": None},
            )

        if not hub_sections:
            for plan in plans:
                low_pref, low_forbid, _ = _resolve_layer_spec((plan.lower_label,), stratum_graph)
                up_pref, _, _ = _resolve_layer_spec((plan.upper_label,), stratum_graph)
                hubs = compute_layer_hub_ranking(
                    sym_graph,
                    lower_prefixes=low_pref,
                    upper_prefixes=up_pref,
                    lower_label=plan.lower_label,
                    upper_label=plan.upper_label,
                    forbidden_externals=low_forbid | extra_forbid,
                )
                if hubs:
                    hub_sections.append((f"{plan.lower_label} !-> {plan.upper_label}", hubs))

        lines: list[str] = []
        for rule_label, hubs in hub_sections:
            lines.append(
                f"HIGHEST-LEVERAGE HUBS ({rule_label}; {len(hubs)} violating hub(s)):"
            )
            if not hubs:
                lines.append("  (0 remaining violations)")
            for rank_idx, hub in enumerate(hubs[:limit], start=1):
                lines.append(f"  {rank_idx}. {hub.headline()}")
            if len(hubs) > limit:
                lines.append(f"  ... (+{len(hubs) - limit} more hubs)")
            lines.append("")

        for plan in plans:
            dest_label = args.dest_dir or "<dest_dir>"
            lines.extend(_format_plan_lines(plan, limit=limit, dest_dir_label=dest_label))
            lines.append("")

        bounds_payload: dict[str, object] | None = None
        if stratum_graph.has_strata:
            bounds_map = sym_graph.evaluate_strata(stratum_graph)
            ordered_bounds = sorted(
                bounds_map.values(),
                key=lambda b: (b.symbol.file_path, b.symbol.line, b.symbol.fqn),
            )
            lines.extend(_format_stratum_bounds_lines(ordered_bounds, limit=limit))
            bounds_payload = {
                "inverted": [
                    {
                        "symbol": b.symbol.fqn,
                        "file": b.symbol.file_path,
                        "line": b.symbol.line,
                        "declared": b.declared_stratum,
                        "min_legal": list(b.min_legal_strata),
                        "max_caller": list(b.max_caller_strata),
                    }
                    for b in ordered_bounds
                    if b.is_inverted
                ],
                "misplaced": [
                    {
                        "symbol": b.symbol.fqn,
                        "file": b.symbol.file_path,
                        "line": b.symbol.line,
                        "declared": b.declared_stratum,
                        "feasible": list(b.feasible_strata),
                    }
                    for b in ordered_bounds
                    if b.is_misplaced
                ],
            }

        should_execute = bool(args.execute_plan or args.apply)
        if args.emit_plan or should_execute:
            if not args.dest_dir:
                flag_name = "--execute-plan/--apply" if should_execute else "--emit-plan"
                raise ValueError(f"{flag_name} requires --dest-dir <dir>")
            dest_path = Path(args.dest_dir)
            if not dest_path.is_absolute():
                dest_path = (index.root / dest_path).resolve()
            steps = _build_boundary_chain_steps(
                plans,
                root=index.root,
                dest_dir=dest_path,
                limit=limit,
            )
            if should_execute:
                outcome = execute_boundary_plan_steps(
                    steps,
                    root=index.root,
                    apply=bool(args.apply),
                    drop_failing=bool(args.drop_failing),
                )
                return QueryResult.from_lines(outcome.format_lines(), outcome.to_json_dict())
            plan_payload: dict[str, object] = {"steps": steps}
            return QueryResult.from_lines([json.dumps(plan_payload, indent=2)], plan_payload)

        payload: dict[str, object] = {
            "plans": [p.to_json_dict() for p in plans],
            "stratum_audit": bounds_payload,
        }
        return QueryResult.from_lines(lines, payload)


__all__ = (
    "BoundaryPlanExecutionResult",
    "BoundaryQueryVerb",
    "BoundaryStepFailure",
    "execute_boundary_plan_steps",
)
