from __future__ import annotations

from nominal_refactor_advisor.report_text import HeadlineReport

from dataclasses import replace, dataclass
from functools import cached_property
from collections.abc import Callable, Sequence
import gc
import hashlib
from pathlib import Path
import pickle
import shlex
from typing import Self

from nominal_refactor_advisor.amortization import IntrospectionSource, NoTrace
from nominal_refactor_advisor.ast_tools import _replace_atomically, release_process_heap_pages, suspend_cyclic_gc
from nominal_refactor_advisor.query_verbs.family_shared_work import _CallableLocator
from nominal_refactor_advisor.cache_paths import advisor_cache_layout
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipePlan,
)
from nominal_refactor_advisor.codemod_workflow import CodemodWorkflowScan
from nominal_refactor_advisor.detectors._base import (
    DetectorCacheGranularity,
    DetectorConfig,
    IssueDetector,
)
from functools import cache

from nominal_refactor_advisor.analysis import default_detector_types_for_analysis
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.runtime_subclasses import runtime_subclasses
from nominal_refactor_advisor.finding_fix import FixAnchor
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_callers import (
    DirectCallEdge,
    StaticCallers,
    SuperCallEdge,
    TypedReceiverEdge,
)
from nominal_refactor_advisor.query_verbs.analysis import (
    _CrossModuleEdgeScope,
    _extract_scope_motifs,
    _find_parallel_method_contracts,
    parallel_methods_input_digest,
    _find_parallel_motif_clusters,
)
from nominal_refactor_advisor.query_verbs.shared_members import (
    MemberKind,
    SharedDeclarations,
)
from nominal_refactor_advisor.query_verbs.state_shapes import (
    _load_file_ast_facts_batch,
    dto_overlap_hoist_steps,
    find_converter_chains,
    find_dto_overlap_clusters,
    find_state_shape_clusters,
)
from nominal_refactor_advisor.query_records import matches_subtrees
from nominal_refactor_advisor.heavy_run_messages import unification_semantic_identity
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
from nominal_refactor_advisor.resident_store import ResidentRepoStore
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


@cache
def fast_local_codemod_detector_ids() -> frozenset[str]:
    """Codemod-backed detectors that evaluate strictly within the requested report
    scope without full-repo global projection prewarm of unrelated subtrees."""

    covered = codemod_detector_ids()
    selected: set[str] = set()
    for detector in default_detector_types_for_analysis():
        detector_id = detector.effective_detector_id()
        if not detector_id or detector_id not in covered:
            continue
        if detector.cache_granularity is DetectorCacheGranularity.PER_MODULE:
            selected.add(detector_id)
            continue
        if detector.detect_focused_report_scope is not IssueDetector.detect_focused_report_scope:
            families = detector.compact_projection_families()
            if families and all(family.focused_report_local_only for family in families):
                selected.add(detector_id)
    return frozenset(selected)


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

    @property
    def proved_ready_finding_ids(self) -> frozenset[str]:
        """Stable IDs of findings that have a selected, unblocked ready codemod recipe."""
        if self.plan.application_blocked:
            return frozenset()
        selected = frozenset(recipe.recipe_id for recipe in self.plan.document.recipes)
        return frozenset(
            record.finding_id
            for record in self.plan.report.records
            if record.recipe_id in selected
        )

    @property
    def assessed_finding_ids(self) -> frozenset[str]:
        """Stable IDs of all findings evaluated by this execution's codemod planner."""
        return frozenset(record.finding_id for record in self.plan.report.records)

    def refusal_summary_for(self, finding_id: str) -> str:
        """Concise single-line reason when `finding_id` was evaluated and not proved ready."""
        for record in self.plan.report.records:
            if record.finding_id != finding_id:
                continue
            prompt = record.need_prompt
            if prompt is not None:
                if prompt.next_step:
                    return prompt.next_step
                prompt_lines = prompt.lines()
                if prompt_lines:
                    return prompt_lines[0].strip()
            if self.plan.application_blocked and self.plan.application_block_reason:
                return self.plan.application_block_reason
        return ""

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
class RefactorPlanSlice(SemanticRecord, HeadlineReport):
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
class HorizontalUnificationCandidate(SemanticRecord, HeadlineReport):
    """One ranked cross-module or DTO/state-shape horizontal unification opportunity."""

    kind: str
    title: str
    estimated_removable_loc: int
    member_count: int
    command: str
    detail: str

    def is_executable_preview(self) -> bool:
        return self.command.lstrip().startswith("nra codemod ")

    def headline(self) -> str:
        return (
            f"[{self.kind}] {self.title}: ~-{self.estimated_removable_loc} prod LOC "
            f"across {self.member_count} member(s) — {self.detail}"
        )

def _callers_digest_for_scopes(
    index: RepositoryQueryIndex,
    scopes: frozenset[str],
) -> str:
    if not scopes:
        return "empty"
    callers = StaticCallers.callers_for_scopes(
        index,
        scopes,
        (DirectCallEdge, TypedReceiverEdge, SuperCallEdge),
    )
    payload = tuple(
        (scope, tuple(sorted(callers.get(scope, ()))))
        for scope in sorted(scopes)
    )
    return hashlib.blake2s(
        pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL),
        digest_size=16,
    ).hexdigest()


def _converter_facts_digest(
    index: RepositoryQueryIndex,
    subtrees: Sequence[str],
    dto_digest: str,
) -> str:
    scoped = [
        (mod.source_path, mod.import_name)
        for mod in index.modules
        if not subtrees or matches_subtrees(index.relpath(mod.source_path), subtrees)
    ]
    facts_by_path = _load_file_ast_facts_batch(scoped)
    hasher = hashlib.blake2s(digest_size=16)
    hasher.update(dto_digest.encode("ascii"))
    for src_path, _import_name in scoped:
        conv_facts = facts_by_path[src_path][1]
        if conv_facts:
            hasher.update(index.relpath(src_path).encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(
                pickle.dumps(conv_facts, protocol=pickle.HIGHEST_PROTOCOL)
            )
    return hasher.hexdigest()


def _unification_stage_cache_path(
    cache_dir: Path,
    stage: str,
    code: str,
    subtrees_key: tuple[str, ...],
    input_digest: str,
) -> Path:
    token = hashlib.blake2s(
        f"unification-stage-v1\0{stage}\0{code}\0{subtrees_key!r}\0{input_digest}".encode(
            "utf-8"
        ),
        digest_size=16,
    ).hexdigest()
    return cache_dir / "unification-stage-v1" / token[:2] / f"{token}.pkl"


def _rewrite_stage_entries_root(
    entries: tuple[tuple[str, str, int, int, str, str], ...],
    old_root: str,
    new_root: str,
) -> tuple[tuple[str, str, int, int, str, str], ...]:
    if old_root == new_root or not entries:
        return entries
    return tuple(
        (
            entry[0],
            entry[1],
            entry[2],
            entry[3],
            entry[4].replace(old_root, new_root) if old_root in entry[4] else entry[4],
            entry[5],
        )
        for entry in entries
    )


def _cached_unification_stage(
    stage: str,
    root_text: str,
    code: str,
    subtrees_key: tuple[str, ...],
    input_digest: str,
    compute: Callable[[], tuple[tuple[str, str, int, int, str, str], ...]],
    *,
    analysis_cache_dir: Path | None = None,
) -> tuple[tuple[str, str, int, int, str, str], ...]:
    resident = ResidentRepoStore.is_enabled()
    if not resident and (analysis_cache_dir is None or not input_digest):
        return compute()
    if resident:
        cached: tuple[tuple[str, str, int, int, str, str], ...] | None = (
            ResidentRepoStore.get_unification_stage(
                stage, root_text, code, subtrees_key, input_digest
            )
        )
        if cached is not None:
            return cached
    disk_path: Path | None = (
        _unification_stage_cache_path(
            analysis_cache_dir, stage, code, subtrees_key, input_digest
        )
        if analysis_cache_dir is not None and input_digest
        else None
    )
    if disk_path is not None and disk_path.is_file():
        try:
            saved_key, saved_entries = pickle.loads(disk_path.read_bytes())
            if saved_key == (stage, code, subtrees_key, input_digest):
                restored = _rewrite_stage_entries_root(
                    tuple(saved_entries), _UNIFICATION_ROOT_TOKEN, root_text
                )
                if resident:
                    ResidentRepoStore.put_unification_stage(
                        stage, root_text, code, subtrees_key, input_digest, restored
                    )
                return restored
        except (
            OSError,
            EOFError,
            pickle.UnpicklingError,
            AttributeError,
            TypeError,
            ValueError,
        ):
            pass
    computed = compute()
    if resident:
        ResidentRepoStore.put_unification_stage(
            stage, root_text, code, subtrees_key, input_digest, computed
        )
    if disk_path is not None:
        normalized = _rewrite_stage_entries_root(
            computed, root_text, _UNIFICATION_ROOT_TOKEN
        )
        try:
            disk_path.parent.mkdir(parents=True, exist_ok=True)
            _replace_atomically(
                disk_path,
                pickle.dumps(
                    ((stage, code, subtrees_key, input_digest), normalized),
                    protocol=pickle.HIGHEST_PROTOCOL,
                ),
            )
        except OSError:
            pass
    return computed


def collect_horizontal_unification_candidates(
    index: RepositoryQueryIndex,
    *,
    subtrees: Sequence[str] = (),
    limit: int = 5,
    analysis_cache_dir: Path | None = None,
) -> tuple[HorizontalUnificationCandidate, ...]:
    """Collect and rank horizontal unification opportunities by estimated removable prod LOC."""
    if limit <= 0:
        return ()

    candidates: list[HorizontalUnificationCandidate] = []
    seen: set[tuple[str, str]] = set()
    resident = ResidentRepoStore.is_enabled()
    use_stage_cache = resident or analysis_cache_dir is not None
    root_text = str(index.root) if use_stage_cache else ""
    code = unification_semantic_identity() if use_stage_cache else ""
    subtrees_key = tuple(subtrees)
    if use_stage_cache:
        dto_digest = index.dto_digest()
        class_members_digest = index.class_members_digest()
        parallel_methods_digest = parallel_methods_input_digest(index, subtrees)
    else:
        dto_digest = ""
        class_members_digest = ""
        parallel_methods_digest = ""

    def _record(
        kind: str,
        title: str,
        estimated_removable_loc: int,
        member_count: int,
        command: str,
        detail: str,
    ) -> None:
        key = (kind, title)
        if estimated_removable_loc <= 0 or key in seen:
            return
        seen.add(key)
        candidates.append(
            HorizontalUnificationCandidate(
                kind=kind,
                title=title,
                estimated_removable_loc=estimated_removable_loc,
                member_count=member_count,
                command=command,
                detail=detail,
            )
        )

    shared_locator_cache: dict[str, tuple[str, _CallableLocator]] = {}
    precomputed_motif_profiles = (
        _extract_scope_motifs(index, subtrees, min_ops=3) if use_stage_cache else None
    )

    def _motif_entries_with_scopes() -> tuple[
        frozenset[str], tuple[tuple[str, str, int, int, str, str], ...]
    ]:
        with suspend_cyclic_gc():
            motif_rows = _find_parallel_motif_clusters(
                index,
                subtrees,
                target_filter="",
                min_ops=3,
                min_similarity=0.55,
                min_cluster=2,
                convergent_only=False,
                edge_scope=_CrossModuleEdgeScope,
                profiles=precomputed_motif_profiles,
                locator_cache=shared_locator_cache,
                cache_dir=analysis_cache_dir,
            )
        rows_out: list[tuple[str, str, int, int, str, str]] = []
        scopes_out: set[str] = set()
        for row in motif_rows:
            for scope_fqn, _loc, _callers in row.members:
                scopes_out.add(scope_fqn)
            est_loc = row.estimated_removable_loc
            if row.is_local_only and est_loc < 8:
                continue
            first_member = row.members[0][0] if row.members else "motif"
            rows_out.append(
                (
                    "parallel_motif",
                    first_member,
                    est_loc,
                    row.member_count,
                    "nra query parallel-paths .",
                    f"{row.relation} (sim={row.score:.2f}, {row.file_count} file(s))",
                )
            )
        return frozenset(scopes_out), tuple(rows_out)

    if use_stage_cache:
        assert precomputed_motif_profiles is not None
        motif_profiles = precomputed_motif_profiles
        motif_input_digest = hashlib.blake2s(
            pickle.dumps(
                (
                    index.class_hierarchy_digest(),
                    tuple(
                        (
                            p.scope_fqn,
                            p.rel_file,
                            p.enclosing_cls,
                            p.method_name,
                            p.ordered_ops,
                            tuple(sorted(p.loop_ops)),
                        )
                        for p in motif_profiles
                    ),
                ),
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
            digest_size=16,
        ).hexdigest()
        cached_motif: tuple[
            frozenset[str], str, tuple[tuple[str, str, int, int, str, str], ...]
        ] | None = (
            ResidentRepoStore.get_unification_stage(
                "parallel_motif_v2", root_text, code, subtrees_key, motif_input_digest
            )
            if resident
            else None
        )
        motif_disk_path: Path | None = (
            _unification_stage_cache_path(
                analysis_cache_dir,
                "parallel_motif_v2",
                code,
                subtrees_key,
                motif_input_digest,
            )
            if analysis_cache_dir is not None
            else None
        )
        if cached_motif is None and motif_disk_path is not None:
            try:
                saved_key, saved_payload = pickle.loads(motif_disk_path.read_bytes())
                if saved_key == ("parallel_motif_v2", code, subtrees_key, motif_input_digest):
                    saved_scopes, saved_callers_digest, saved_entries = saved_payload
                    restored_entries = _rewrite_stage_entries_root(
                        tuple(saved_entries), _UNIFICATION_ROOT_TOKEN, root_text
                    )
                    cached_motif = (
                        frozenset(saved_scopes),
                        str(saved_callers_digest),
                        restored_entries,
                    )
            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                AttributeError,
                TypeError,
                ValueError,
            ):
                cached_motif = None
        if cached_motif is not None and (
            _callers_digest_for_scopes(index, cached_motif[0]) == cached_motif[1]
        ):
            motif_stage_entries = cached_motif[2]
            if resident:
                ResidentRepoStore.put_unification_stage(
                    "parallel_motif_v2",
                    root_text,
                    code,
                    subtrees_key,
                    motif_input_digest,
                    cached_motif,
                )
        else:
            clustered_scopes, motif_stage_entries = _motif_entries_with_scopes()
            callers_digest = _callers_digest_for_scopes(index, clustered_scopes)
            if resident:
                ResidentRepoStore.put_unification_stage(
                    "parallel_motif_v2",
                    root_text,
                    code,
                    subtrees_key,
                    motif_input_digest,
                    (clustered_scopes, callers_digest, motif_stage_entries),
                )
            if motif_disk_path is not None:
                normalized_motif = _rewrite_stage_entries_root(
                    motif_stage_entries, root_text, _UNIFICATION_ROOT_TOKEN
                )
                try:
                    motif_disk_path.parent.mkdir(parents=True, exist_ok=True)
                    _replace_atomically(
                        motif_disk_path,
                        pickle.dumps(
                            (
                                ("parallel_motif_v2", code, subtrees_key, motif_input_digest),
                                (clustered_scopes, callers_digest, normalized_motif),
                            ),
                            protocol=pickle.HIGHEST_PROTOCOL,
                        ),
                    )
                except OSError:
                    pass
    else:
        _, motif_stage_entries = _motif_entries_with_scopes()

    for entry in motif_stage_entries:
        _record(*entry)

    def _method_entries() -> tuple[tuple[str, str, int, int, str, str], ...]:
        with suspend_cyclic_gc():
            method_rows = _find_parallel_method_contracts(
                index,
                subtrees,
                target_filter="",
                min_cluster=2,
                locator_cache=shared_locator_cache,
            )
        return tuple(
            (
                "parallel_methods",
                f"def {mrow.method}({', '.join(mrow.params)})",
                mrow.estimated_removable_loc,
                mrow.member_count,
                f"nra query parallel-paths {mrow.method} .",
                f"{mrow.module_count} module(s), avg_sim={mrow.avg_body_similarity:.2f}",
            )
            for mrow in method_rows
            if mrow.avg_body_similarity >= 0.25
        )

    try:
        for entry in _cached_unification_stage(
            "parallel_methods_v2",
            root_text,
            code,
            subtrees_key,
            parallel_methods_digest,
            _method_entries,
            analysis_cache_dir=analysis_cache_dir,
        ):
            _record(*entry)
    finally:
        shared_locator_cache.clear()
        index.release_transient_ast_caches()

    def _dto_entries() -> tuple[tuple[str, str, int, int, str, str], ...]:
        dto_rows = find_dto_overlap_clusters(index, subtrees, target_filter="")
        import_cache: dict[str, frozenset[str]] = {}
        used_names = {rec.short_name for rec in index.classes_by_fqn.values()}
        proved_steps = {
            id(dto_item): step
            for dto_item, _verb, step in dto_overlap_hoist_steps(
                index, dto_rows, import_cache=import_cache, used_names=used_names
            )
        }
        return tuple(
            (
                "dto_overlap",
                ", ".join(c.rsplit(".", 1)[-1] for c in dto_row.classes[:3]),
                dto_row.estimated_removable_loc,
                len(dto_row.classes),
                (
                    shlex.join(("nra", "codemod", *proved_steps[id(dto_row)]))
                    if id(dto_row) in proved_steps
                    else "nra query parallel-paths ."
                ),
                f"jaccard={dto_row.jaccard:.2f}, {len(dto_row.shared_fields)} shared typed field(s)",
            )
            for dto_row in dto_rows
        )

    for entry in _cached_unification_stage(
        "dto_overlap_v2",
        root_text,
        code,
        subtrees_key,
        dto_digest,
        _dto_entries,
        analysis_cache_dir=analysis_cache_dir,
    ):
        _record(*entry)

    converter_digest = (
        _converter_facts_digest(index, subtrees, dto_digest) if use_stage_cache else ""
    )

    def _converter_entries() -> tuple[tuple[str, str, int, int, str, str], ...]:
        return tuple(
            (
                "converter_chain",
                conv_row.converter.rsplit(".", 1)[-1],
                conv_row.estimated_removable_loc,
                len(conv_row.copied_fields),
                (
                    f"nra codemod collapse-converter-chain {index.relpath(conv_row.file_path)} {conv_row.local_qualname}"
                    if conv_row.executable and conv_row.file_path and conv_row.local_qualname
                    else (
                        f"nra query symbol {conv_row.local_qualname} ."
                        if conv_row.local_qualname
                        else "nra query parallel-paths ."
                    )
                ),
                f"{conv_row.source_type} -> {conv_row.target_type.rsplit('.', 1)[-1]} ({len(conv_row.copied_fields)} copied fields)",
            )
            for conv_row in find_converter_chains(index, subtrees, target_filter="")
        )

    for entry in _cached_unification_stage(
        "converter_chain_v2",
        root_text,
        code,
        subtrees_key,
        converter_digest,
        _converter_entries,
        analysis_cache_dir=analysis_cache_dir,
    ):
        _record(*entry)

    state_digest = index.state_shape_digest() if use_stage_cache else ""

    def _state_entries() -> tuple[tuple[str, str, int, int, str, str], ...]:
        return tuple(
            (
                "state_shape",
                cluster.token,
                max(cluster.owner_count - 1, 1) * max(len(cluster.shared_words), 2) * 2,
                cluster.owner_count,
                "nra query parallel-paths .",
                f"shared slots: {', '.join(cluster.shared_words[:4])}",
            )
            for cluster, _groups in find_state_shape_clusters(index, subtrees, target_filter="")
        )

    for entry in _cached_unification_stage(
        "state_shape",
        root_text,
        code,
        subtrees_key,
        state_digest,
        _state_entries,
        analysis_cache_dir=analysis_cache_dir,
    ):
        _record(*entry)

    def _shared_entries() -> tuple[tuple[str, str, int, int, str, str], ...]:
        all_classes = list(index.classes_by_fqn.values())
        if len(all_classes) < 2:
            return ()
        blocks = SharedDeclarations(index, MemberKind, all_classes).blocks(2)
        return tuple(
            (
                "shared_members",
                ", ".join(decl.name for decl in block.declarations[:3]) or "shared_block",
                block.weighted_copies * 3,
                len(block.classes),
                block.command or "nra query shared-members .",
                f"{len(block.declarations)} shared decl(s) across {len(block.classes)} class(es)",
            )
            for block in blocks[:limit]
        )

    for entry in _cached_unification_stage(
        f"shared_members_v2:{limit}",
        root_text,
        code,
        subtrees_key,
        class_members_digest,
        _shared_entries,
        analysis_cache_dir=analysis_cache_dir,
    ):
        _record(*entry)

    def _frontier_sort_key(
        item: HorizontalUnificationCandidate,
    ) -> tuple[int, int, int, str]:
        return (
            -item.estimated_removable_loc,
            0 if item.is_executable_preview() else 1,
            -item.member_count,
            item.title,
        )

    candidates.sort(key=_frontier_sort_key)
    top_slice = list(candidates[:limit])
    if len(candidates) > limit and not any(c.is_executable_preview() for c in top_slice):
        first_exec = next((c for c in candidates[limit:] if c.is_executable_preview()), None)
        if first_exec is not None and top_slice:
            top_slice[-1] = first_exec
            top_slice.sort(key=_frontier_sort_key)
    index.release_transient_ast_caches()
    return tuple(top_slice)


_UNIFICATION_ROOT_TOKEN = "\x00NRA_UNIFICATION_ROOT\x00"


def _rewrite_unification_candidates_root(
    candidates: tuple[HorizontalUnificationCandidate, ...],
    old_root: str,
    new_root: str,
) -> tuple[HorizontalUnificationCandidate, ...]:
    if old_root == new_root or not candidates:
        return candidates
    return tuple(
        replace(item, command=item.command.replace(old_root, new_root))
        if old_root in item.command
        else item
        for item in candidates
    )


def _unification_cache_path(
    cache_dir: Path,
    prod_digest: str,
    code: str,
    limit: int,
) -> Path:
    token = hashlib.blake2s(
        f"unification-v2\0{prod_digest}\0{code}\0{limit}".encode("utf-8"),
        digest_size=16,
    ).hexdigest()
    return cache_dir / "unification-frontier-v2" / token[:2] / f"{token}.pkl"


def collect_horizontal_unification_candidates_for_root(
    root: Path,
    *,
    limit: int = 5,
    query_index: RepositoryQueryIndex | None = None,
    analysis_cache_dir: Path | None = None,
) -> tuple[HorizontalUnificationCandidate, ...]:
    """Load or reuse the prod query index for `root` and collect horizontal unification candidates."""
    if not root.is_dir():
        return ()
    prod_index = (
        query_index.without_tests()
        if query_index is not None and query_index.root == root.resolve()
        else RepositoryQueryIndex.load(root, include_tests=False)
    )
    root_text = str(root.resolve())
    prod_digest = prod_index.sources_digest()
    code = unification_semantic_identity()
    cached: tuple[HorizontalUnificationCandidate, ...] | None = (
        ResidentRepoStore.get_unification("", prod_digest, code, limit)
    )
    if cached is not None:
        return _rewrite_unification_candidates_root(cached, _UNIFICATION_ROOT_TOKEN, root_text)
    cache_root = (
        analysis_cache_dir
        if analysis_cache_dir is not None
        else advisor_cache_layout.analysis_cache_dir()
    )
    disk_path = _unification_cache_path(cache_root, prod_digest, code, limit)
    if disk_path.is_file():
        try:
            saved_key, saved_candidates = pickle.loads(disk_path.read_bytes())
            if saved_key == (prod_digest, code, limit):
                normalized = tuple(saved_candidates)
                ResidentRepoStore.put_unification(
                    "", prod_digest, code, limit, normalized
                )
                return _rewrite_unification_candidates_root(normalized, _UNIFICATION_ROOT_TOKEN, root_text)
        except (OSError, EOFError, pickle.UnpicklingError, AttributeError, TypeError, ValueError):
            pass
    try:
        computed = collect_horizontal_unification_candidates(
            prod_index, limit=limit, analysis_cache_dir=cache_root
        )
    finally:
        prod_index.release_transient_ast_caches()
        gc.collect()
        release_process_heap_pages()
    normalized = _rewrite_unification_candidates_root(computed, root_text, _UNIFICATION_ROOT_TOKEN)
    ResidentRepoStore.put_unification("", prod_digest, code, limit, normalized)
    try:
        disk_path.parent.mkdir(parents=True, exist_ok=True)
        _replace_atomically(
            disk_path,
            pickle.dumps(
                ((prod_digest, code, limit), normalized),
                protocol=pickle.HIGHEST_PROTOCOL,
            ),
        )
    except OSError:
        pass
    return computed

@dataclass(frozen=True)
class RefactorPlanFrontier(SemanticRecord):
    """Bounded leverage frontier separating parallel-claimable wins from long-tail polish."""

    slices: tuple[RefactorPlanSlice, ...]
    total_certified_savings: int
    frontier_savings: int
    executions: tuple[RefactorFrontierExecution, ...] = ()
    lookahead: tuple[SearchTurn, ...] = ()
    unification_candidates: tuple[HorizontalUnificationCandidate, ...] = ()

    @property
    def plans(self) -> tuple[RefactorPlan, ...]:
        return tuple(sorted(
            (plan for item in self.slices for plan in item.plans),
            key=RefactorPlan.leverage_sort_key,
        ))

    @json_report_property()
    def redesign_guidance(self) -> tuple[str, ...]:
        notes: list[str] = []
        if any(c.is_executable_preview() for c in self.unification_candidates) or self.executions:
            notes.append(
                "Executable recipes prove they preserve today's wiring (constructors and call sites); "
                "that does not mean today's wiring is required—delete wrappers or calls directly "
                "when an ownership or data-flow redesign is cleaner."
            )
        if any(not c.is_executable_preview() for c in self.unification_candidates):
            notes.append(
                "Large manual unification groups often pay off via an ownership/data-flow redesign "
                "that deletes constructors and call sites outright rather than choosing small automatic folds."
            )
        return tuple(notes)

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

    @property
    def compression_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(
            item for item in self.frontier_slices if item.certified_mdl_savings > 0
        )

    @property
    def hygiene_slices(self) -> tuple[RefactorPlanSlice, ...]:
        return tuple(
            item for item in self.slices if item.certified_mdl_savings <= 0
        )

    @property
    def total_estimated_unification_loc(self) -> int:
        return sum(
            item.estimated_removable_loc for item in self.unification_candidates
        )

    def has_high_leverage_moves(self) -> bool:
        return bool(self.frontier_slices or self.unification_candidates)

    @property
    def proved_ready_finding_ids(self) -> frozenset[str]:
        return frozenset(
            finding_id
            for execution in self.executions
            for finding_id in execution.proved_ready_finding_ids
        )

    @property
    def assessed_finding_ids(self) -> frozenset[str]:
        return frozenset(
            finding_id
            for execution in self.executions
            for finding_id in execution.assessed_finding_ids
        )

    def is_assessed_unproved(self, finding: RefactorFinding) -> bool:
        """True when this frontier's codemod planner evaluated `finding` and proved no ready recipe."""
        return (
            finding.stable_id in self.assessed_finding_ids
            and finding.stable_id not in self.proved_ready_finding_ids
        )

    def refusal_summary_for(self, finding: RefactorFinding) -> str:
        for execution in self.executions:
            summary = execution.refusal_summary_for(finding.stable_id)
            if summary:
                return summary
        return ""

    def has_displayable_content(self) -> bool:
        return bool(self.plans or self.lookahead or self.unification_candidates)

    @classmethod
    def from_scan(
        cls,
        scan: CodemodWorkflowScan,
        root: Path,
        *,
        lookahead: tuple[SearchTurn, ...] = (),
        unification_candidates: tuple[HorizontalUnificationCandidate, ...] = (),
    ) -> Self:
        """Assess this scan's actual findings against its own source snapshot.

        Lookahead is supplied separately: constructing this frontier never starts
        another scan or search. Its scores are not MDL certificates.
        """

        snapshot = scan.source_snapshot
        resolved_unification = (
            unification_candidates
            if unification_candidates
            else collect_horizontal_unification_candidates_for_root(root)
        )
        return cls.from_plans(
            build_refactor_plans(scan.findings, root),
            executions=(RefactorFrontierExecution(
                snapshot=snapshot,
                plan=snapshot.plan_from_findings(scan.findings),
            ),),
            lookahead=lookahead,
            unification_candidates=resolved_unification,
        )

    @classmethod
    def from_source_context(
        cls,
        findings: Sequence[RefactorFinding],
        plans: Sequence[RefactorPlan],
        repo_root: Path,
        *,
        modules: ParsedModuleSet,
        source_snapshot: CodemodSourceSnapshot | None = None,
        query_index: RepositoryQueryIndex | None = None,
        analysis_cache_dir: Path | None = None,
        prove_recipes: bool = True,
        unification_candidates: tuple[HorizontalUnificationCandidate, ...] | None = None,
    ) -> Self:
        """Build a source-backed frontier with codemod assessments and unification leads."""
        unification = (
            collect_horizontal_unification_candidates_for_root(
                repo_root,
                query_index=query_index,
                analysis_cache_dir=analysis_cache_dir,
            )
            if unification_candidates is None
            else unification_candidates
        )
        unique_findings = list(
            {finding.stable_id: finding for finding in findings}.values()
        )
        if not unique_findings or not prove_recipes:
            return cls.from_plans(tuple(plans), unification_candidates=unification)
        covered_ids = codemod_detector_ids()
        codemod_candidates = tuple(
            finding
            for finding in unique_findings
            if finding.detector_id in covered_ids
            and FixAnchor.of_finding(finding) is not None
        )
        executions: tuple[RefactorFrontierExecution, ...] = ()
        if codemod_candidates and modules.modules:
            snapshot = (
                source_snapshot
                if source_snapshot is not None
                else CodemodSourceSnapshot.from_modules(
                    modules,
                    codemod_candidates,
                    writable_roots=(repo_root,),
                )
            )
            executions = (
                RefactorFrontierExecution(
                    snapshot=snapshot,
                    plan=snapshot.plan_from_findings(codemod_candidates),
                ),
            )
        return cls.from_plans(
            tuple(plans),
            executions=executions,
            unification_candidates=unification,
        )

    @classmethod
    def from_plans(
        cls,
        plans: list[RefactorPlan] | tuple[RefactorPlan, ...],
        *,
        executions: tuple[RefactorFrontierExecution, ...] = (),
        lookahead: tuple[SearchTurn, ...] = (),
        unification_candidates: tuple[HorizontalUnificationCandidate, ...] = (),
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
            unification_candidates=unification_candidates,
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
        lines: list[str] = []
        if self.unification_candidates:
            exec_cands = [c for c in self.unification_candidates if c.is_executable_preview()]
            spec_cands = [c for c in self.unification_candidates if not c.is_executable_preview()]
            lines.append(
                "   - Compression / Unification (-LOC) "
                f"({len(self.unification_candidates)} horizontal cluster(s): "
                f"{len(exec_cands)} executable, {len(spec_cands)} speculative; "
                f"~-{self.total_estimated_unification_loc} estimated prod LOC):"
            )
            if exec_cands:
                lines.append(
                    f"     Executable 1-Command Previews ({len(exec_cands)} proved):"
                )
                for candidate in exec_cands:
                    lines.append(f"     - {candidate.headline()}")
                    lines.append(f"       Preview (1-command codemod): `{candidate.command}`")
            if spec_cands:
                lines.append(
                    f"     Speculative Unification Leads ({len(spec_cands)} unproved — inspect manually):"
                )
                for candidate in spec_cands:
                    lines.append(f"     - {candidate.headline()}")
                    lines.append(f"       Inspect/unify: `{candidate.command}`")
            for note in self.redesign_guidance:
                lines.append(f"     Guidance: {note}")
        compression = self.compression_slices
        hygiene = self.hygiene_slices
        if compression:
            pct = round(100 * self.frontier_savings / self.total_certified_savings)
            lines.append(
                "   - High-leverage compression frontier "
                f"({len(compression)} disjoint claimable slice(s) — "
                f"{self.frontier_savings}/{self.total_certified_savings} certified MDL "
                f"savings [{pct}%]; zero file overlap between slices):"
            )
        elif not self.unification_candidates:
            lines.append(
                "   - No certified MDL slice above threshold. "
                "This does not settle executable readiness or OPEN proof obligations."
            )
        preview_slices = (
            compression
            if compression
            else ()
            if self.unification_candidates
            else tuple(s for s in self.slices[:FRONTIER_ACTION_PREVIEW_LIMIT] if s.plans)
        )
        for item in preview_slices:
            lines.append(f"     {item.headline()}")
            lines.extend(
                f"       Preview (not an executable proof): `{command}`"
                for command in item.preview_fix_commands[:FRONTIER_ACTION_PREVIEW_LIMIT]
            )
        if hygiene:
            hygiene_plans = sum(len(item.plans) for item in hygiene)
            lines.append(
                f"   - Hygiene / Re-layering (~0 LOC): {hygiene_plans} plan(s) "
                f"across {len(hygiene)} slice(s) — structural cleanup without net LOC deletion."
            )
        tail = tuple(item for item in self.long_tail_slices if item.certified_mdl_savings > 0)
        if tail:
            tail_plans = sum(len(item.plans) for item in tail)
            tail_savings = sum(item.certified_mdl_savings for item in tail)
            lines.append(
                f"   - Stopping line: {tail_plans} remaining long-tail plan(s) "
                f"({tail_savings} certified savings across {len(tail)} slice(s)) — "
                "outside the MDL frontier, not a proof that their inputs are unnecessary."
            )
        return tuple(lines)
