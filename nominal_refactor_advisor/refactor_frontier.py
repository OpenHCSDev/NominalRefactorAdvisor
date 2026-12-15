from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Self

from nominal_refactor_advisor.amortization import IntrospectionSource, NoTrace
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipePlan,
)
from nominal_refactor_advisor.codemod_workflow import CodemodWorkflowScan
from nominal_refactor_advisor.detectors._base import DetectorConfig
from functools import cache

from nominal_refactor_advisor.analysis import default_detector_types_for_analysis
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.runtime_subclasses import runtime_subclasses
from nominal_refactor_advisor.finding_fix import FixAnchor
from nominal_refactor_advisor.json_reports import (
    SemanticRecord,
    json_report_field,
    json_report_property,
)
from nominal_refactor_advisor.models import RefactorFinding, RefactorPlan
from nominal_refactor_advisor.planner import build_refactor_plans
from nominal_refactor_advisor.refactor_search import (
    RefactorSearch,
    SearchBudget,
    SearchTurn,
)
from nominal_refactor_advisor.scan_cache import ScanCache


@cache
def codemod_detector_ids() -> frozenset[str]:
    """The detectors with an executable finding-recipe synthesizer (either by
    subclassing `FindingRecipeSynthesizer` or via a standalone `target_detector_types()`
    synthesizer). Listing the detectors imports their modules first."""

    detectors = default_detector_types_for_analysis()
    synthesizers = frozenset(runtime_subclasses(FindingRecipeSynthesizer))
    standalone_targets = frozenset(
        target
        for synth in synthesizers
        if issubclass(synth, FindingRecipeSynthesizer)
        for target in synth.target_detector_types()
    )
    covered_types = synthesizers | standalone_targets
    return frozenset(
        detector_id
        for detector in detectors
        if detector in covered_types
        and (detector_id := detector.effective_detector_id()) is not None
    )


def build_refactor_search(
    root: Path,
    *,
    config: DetectorConfig,
    cache_dir: Path | None = None,
    use_parse_cache: bool = True,
    budget: SearchBudget = SearchBudget(),
    introspection: IntrospectionSource = NoTrace(),
    analysis_workers: int = 1,
) -> RefactorPlanFrontier:
    """Join native executable recipes and lookahead on the same initial source state.

    The starting scan runs every detector over every module before any play is forked,
    so it takes the scan's own worker count (``--analysis-workers``), as a report scan does.
    """

    search = RefactorSearch((root,), config, budget, introspection)
    with ScanCache.scope():
        scan = CodemodWorkflowScan.parsed(
            (root,),
            config,
            cache_dir=cache_dir,
            use_parse_cache=use_parse_cache,
            analysis_workers=analysis_workers,
        )
        return RefactorPlanFrontier.from_scan(
            scan,
            root,
            lookahead=(search.turn(scan, search.score(scan), budget.depth),),
        )


FRONTIER_ACTION_PREVIEW_LIMIT = 5


@dataclass(frozen=True)
class RefactorFrontierExecution(SemanticRecord):
    """A native synthesis result with the exact source context used to obtain it."""

    snapshot: CodemodSourceSnapshot = json_report_field(
        included=False, repr=False, compare=False
    )
    plan: FindingRecipePlan

    @json_report_property()
    def source_state_id(self) -> str:
        return self.snapshot.source_state_id

    @json_report_property()
    def ready_fix_commands(self) -> tuple[str, ...]:
        """Only recipes selected into the native clean document get apply hints.

        These commands re-evaluate the anchor when run; the retained native plan,
        not the shell text, carries the original synthesis evidence.
        """

        if self.plan.application_blocked:
            return ()
        selected = frozenset(recipe.recipe_id for recipe in self.plan.document.recipes)
        return tuple(
            anchor.command(detector_id=record.detector_id, apply=True)
            for record in self.plan.report.records
            if record.recipe_id in selected
            if (anchor := FixAnchor.of_finding(record.finding)) is not None
        )

    def markdown_summary_lines(self) -> tuple[str, ...]:
        commands = self.ready_fix_commands
        lines = [
            f"   - Native synthesis [{self.source_state_id}]: "
            f"{len(self.plan.document.recipes)} selected recipe(s); "
            "apply hints recheck their file scope."
        ]
        lines.extend(f"     Apply: `{command}`" for command in commands[:FRONTIER_ACTION_PREVIEW_LIMIT])
        if len(commands) > FRONTIER_ACTION_PREVIEW_LIMIT:
            lines.append("     More apply hints and native records are in the JSON.")
        if self.plan.application_blocked:
            lines.append(f"     OPEN: {self.plan.application_block_reason}")
        prompts = tuple(
            prompt
            for record in self.plan.report.records
            if (prompt := record.need_prompt) is not None
        )
        for prompt in prompts[:FRONTIER_ACTION_PREVIEW_LIMIT]:
            lines.extend(prompt.lines())
        if len(prompts) > FRONTIER_ACTION_PREVIEW_LIMIT:
            lines.append("     More input/proof obligations are in the JSON.")
        return tuple(lines)


@dataclass(frozen=True)
class RefactorPlanSlice(SemanticRecord):
    """One disjoint, parallel-claimable connected component of refactor plans."""

    slice_id: str
    plans: tuple[RefactorPlan, ...]
    files: tuple[str, ...]
    certified_mdl_savings: int
    in_frontier: bool

    @cached_property
    def findings(self) -> tuple[RefactorFinding, ...]:
        return tuple(
            {finding.stable_id: finding for plan in self.plans for finding in plan.findings}.values()
        )

    @json_report_property()
    def finding_ids(self) -> tuple[str, ...]:
        return tuple(finding.stable_id for finding in self.findings)

    @json_report_property()
    def preview_fix_commands(self) -> tuple[str, ...]:
        fixable = codemod_detector_ids()
        return tuple(dict.fromkeys(
            anchor.command(detector_id=finding.detector_id)
            for finding in self.findings
            if finding.detector_id in fixable
            if (anchor := FixAnchor.of_finding(finding)) is not None
        ))

    def headline(self) -> str:
        lead = self.plans[0]
        extra = (
            f" (+{len(self.plans) - 1} coupled plan(s))"
            if len(self.plans) > 1
            else ""
        )
        file_label = f"{len(self.files)} file(s)" if self.files else "0 files"
        return f"`{self.slice_id}` [{file_label}] {lead.momentum_headline()}{extra}"


@dataclass(frozen=True)
class RefactorPlanFrontier(SemanticRecord):
    """Bounded leverage frontier separating parallel-claimable wins from long-tail polish."""

    slices: tuple[RefactorPlanSlice, ...]
    total_certified_savings: int
    frontier_savings: int
    executions: tuple[RefactorFrontierExecution, ...] = ()
    lookahead: tuple[SearchTurn, ...] = ()

    @property
    def plans(self) -> tuple[RefactorPlan, ...]:
        return tuple(sorted(
            (plan for item in self.slices for plan in item.plans),
            key=RefactorPlan.leverage_sort_key,
        ))

    @json_report_property()
    def unassessed_finding_ids(self) -> tuple[str, ...]:
        assessed = frozenset(
            record.finding_id
            for execution in self.executions
            for record in execution.plan.report.records
        )
        return tuple(dict.fromkeys(
            finding_id
            for item in self.slices
            for finding_id in item.finding_ids
            if finding_id not in assessed
        ))

    @property
    def frontier_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(item for item in self.slices if item.in_frontier)

    @property
    def long_tail_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(item for item in self.slices if not item.in_frontier)

    def has_high_leverage_moves(self) -> bool:
        return bool(self.frontier_slices)

    @classmethod
    def from_scan(
        cls,
        scan: CodemodWorkflowScan,
        root: Path,
        *,
        lookahead: tuple[SearchTurn, ...] = (),
    ) -> Self:
        """Assess this scan's actual findings against its own source snapshot.

        Lookahead is supplied separately: constructing this frontier never starts
        another scan or search. Its scores are not MDL certificates.
        """

        snapshot = scan.source_snapshot
        return cls.from_plans(
            build_refactor_plans(scan.findings, root),
            executions=(RefactorFrontierExecution(
                snapshot=snapshot,
                plan=snapshot.plan_from_findings(scan.findings),
            ),),
            lookahead=lookahead,
        )

    @classmethod
    def from_plans(
        cls,
        plans: list[RefactorPlan] | tuple[RefactorPlan, ...],
        *,
        executions: tuple[RefactorFrontierExecution, ...] = (),
        lookahead: tuple[SearchTurn, ...] = (),
        target_share: float = 0.80,
        min_slice_savings: int = 2,
        min_single_file_savings: int = 10,
    ) -> Self:
        ranked = sorted(plans, key=RefactorPlan.leverage_sort_key)
        components = cls._partition_disjoint_components(ranked)
        total_savings = sum(
            plan.outcome.description_length_savings for plan in ranked
        )
        raw_slices: list[tuple[int, tuple[RefactorPlan, ...], tuple[str, ...]]] = []
        for component in components:
            ordered = tuple(sorted(component, key=RefactorPlan.leverage_sort_key))
            files = tuple(
                sorted({fp for plan in ordered for fp in plan.touched_files()})
            )
            savings = sum(
                plan.outcome.description_length_savings for plan in ordered
            )
            raw_slices.append((savings, ordered, files))
        raw_slices.sort(key=lambda item: (-item[0], item[1][0].leverage_sort_key()))

        built: list[RefactorPlanSlice] = []
        cumulative = 0
        for idx, (savings, ordered, files) in enumerate(raw_slices, start=1):
            in_frontier = False
            qualifies = savings >= min_slice_savings and (
                len(files) >= 2 or savings >= min_single_file_savings
            )
            if total_savings > 0 and qualifies:
                if cumulative == 0 or cumulative < total_savings * target_share:
                    in_frontier = True
                    cumulative += savings
            built.append(
                RefactorPlanSlice(
                    slice_id=f"S{idx}",
                    plans=ordered,
                    files=files,
                    certified_mdl_savings=savings,
                    in_frontier=in_frontier,
                )
            )
        return cls(
            slices=tuple(built),
            total_certified_savings=total_savings,
            frontier_savings=cumulative,
            executions=executions,
            lookahead=lookahead,
        )

    @staticmethod
    def _partition_disjoint_components(
        plans: list[RefactorPlan],
    ) -> list[list[RefactorPlan]]:
        parent = list(range(len(plans)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        file_owner: dict[str, int] = {}
        for idx, plan in enumerate(plans):
            for file_path in plan.touched_files():
                owner = file_owner.get(file_path)
                if owner is None:
                    file_owner[file_path] = idx
                else:
                    ra, rb = find(owner), find(idx)
                    if ra != rb:
                        parent[rb] = ra

        grouped: dict[int, list[RefactorPlan]] = {}
        for idx, plan in enumerate(plans):
            grouped.setdefault(find(idx), []).append(plan)
        return list(grouped.values())

    def markdown_summary_lines(self) -> tuple[str, ...]:
        frontier = self.frontier_slices
        if frontier:
            pct = round(100 * self.frontier_savings / self.total_certified_savings)
            lines = [
                "   - High-leverage frontier "
                f"({len(frontier)} disjoint claimable slice(s) — "
                f"{self.frontier_savings}/{self.total_certified_savings} certified MDL "
                f"savings [{pct}%]; zero file overlap between slices):"
            ]
        else:
            lines = [
                "   - No certified MDL slice above threshold. "
                "This does not settle executable readiness or OPEN proof obligations."
            ]
        for item in (frontier or self.slices[:FRONTIER_ACTION_PREVIEW_LIMIT]):
            lines.append(f"     {item.headline()}")
            lines.extend(
                f"       Preview (not an executable proof): `{command}`"
                for command in item.preview_fix_commands[:FRONTIER_ACTION_PREVIEW_LIMIT]
            )
        tail = self.long_tail_slices
        if tail:
            tail_plans = sum(len(item.plans) for item in tail)
            tail_savings = sum(item.certified_mdl_savings for item in tail)
            lines.append(
                f"   - Stopping line: {tail_plans} remaining long-tail plan(s) "
                f"({tail_savings} certified savings across {len(tail)} slice(s)) — "
                "outside the MDL frontier, not a proof that their inputs are unnecessary."
            )
        return tuple(lines)
