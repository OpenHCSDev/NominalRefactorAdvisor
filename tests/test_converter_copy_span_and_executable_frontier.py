from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_cli import run_codemod
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.state_shapes import (
    converter_chain_step,
    dto_overlap_hoist_steps,
    find_converter_chains,
    find_dto_overlap_clusters,
    index_has_project_dataclass,
)
from nominal_refactor_advisor.refactor_frontier import (
    RefactorPlanFrontier,
    collect_horizontal_unification_candidates,
)
from nominal_refactor_advisor.refactors.converter_chain import (
    CollapseConverterChainOperation,
)


def _subproc_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": os.pathsep.join(p for p in sys.path if not p.endswith("/tests"))}


def test_converter_chain_rejects_method_calls_ranks_actual_copy_span_and_separates_unproved_source(
    tmp_path: Path,
    capsys,
) -> None:
    """81898: module/method calls (torch.zeros, self.x.item()) and mismatched kw names are not field copies;
    LOC measures the actual copied-field span (not a 60-line enclosing method); untyped sources stay speculative."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["python-introspect"]\n',
        encoding="utf-8",
    )
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "fake_torch.py").write_text(
        "def zeros(shape): return shape\ndef ones(shape): return shape\ndef empty(shape): return shape\n",
        encoding="utf-8",
    )
    (pkg / "models.py").write_text(
        """from dataclasses import dataclass
import pkg.fake_torch as torch


@dataclass(frozen=True)
class SourceConfig:
    lr: float
    batch_size: int
    epochs: int
    seed: int


@dataclass(frozen=True)
class TargetRunSpec:
    lr: float
    batch_size: int
    epochs: int
    seed: int
    tag: str


@dataclass(frozen=True)
class HaltingCache:
    a: object
    b: object
    c: object


class BigTrainer:
    def fit(self, cfg: SourceConfig) -> tuple[HaltingCache, TargetRunSpec]:
        step_01 = 1
        step_02 = step_01 + 1
        step_03 = step_02 + 1
        step_04 = step_03 + 1
        step_05 = step_04 + 1
        step_06 = step_05 + 1
        step_07 = step_06 + 1
        step_08 = step_07 + 1
        step_09 = step_08 + 1
        step_10 = step_09 + 1
        step_11 = step_10 + 1
        step_12 = step_11 + 1
        step_13 = step_12 + 1
        step_14 = step_13 + 1
        step_15 = step_14 + 1
        cache = HaltingCache(
            a=torch.zeros((2, 2)),
            b=torch.ones((2, 2)),
            c=torch.empty((2, 2)),
        )
        spec = TargetRunSpec(
            lr=cfg.lr,
            batch_size=cfg.batch_size,
            epochs=cfg.epochs,
            seed=cfg.seed,
            tag=f"s{step_15}",
        )
        return cache, spec


def phantom_only(x: SourceConfig) -> HaltingCache:
    return HaltingCache(a=x.lr, b=x.epochs, c=x.seed)


def curate_untyped(raw_source) -> TargetRunSpec:
    return TargetRunSpec(
        lr=raw_source.lr,
        batch_size=raw_source.batch_size,
        epochs=raw_source.epochs,
        seed=raw_source.seed,
        tag="raw",
    )
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    has_proj = index_has_project_dataclass(index)
    assert has_proj

    chains = find_converter_chains(index)
    by_name = {row.local_qualname: row for row in chains}

    assert "phantom_only" not in by_name
    assert all(row.source_type != "torch" for row in chains)

    proved = by_name["BigTrainer.fit"]
    assert proved.executable is True
    assert proved.estimated_removable_loc == 3
    assert converter_chain_step(index, proved, has_project_dataclass=has_proj) == (
        "collapse-converter-chain",
        str(pkg / "models.py"),
        "BigTrainer.fit",
    )

    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    op = CollapseConverterChainOperation(
        target=SourceRewriteTarget(
            file_path=str(pkg / "models.py"),
            qualname="BigTrainer.fit",
        )
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert edits, "Proved converter chain must actually pass CollapseConverterChainOperation!"

    speculative = by_name["curate_untyped"]
    assert speculative.executable is False
    assert speculative.estimated_removable_loc == 3
    assert converter_chain_step(index, speculative, has_project_dataclass=has_proj) is None
    assert chains[0].local_qualname == "BigTrainer.fit"

    cands = collect_horizontal_unification_candidates(index, limit=10)
    frontier = RefactorPlanFrontier(
        slices=(),
        total_certified_savings=0,
        frontier_savings=0,
        unification_candidates=cands,
    )
    md = "\n".join(frontier.markdown_summary_lines())
    assert "Executable 1-Command Previews" in md
    assert "Preview (1-command codemod): `nra codemod " in md
    assert "Speculative Unification Leads" in md
    assert "nra codemod collapse-converter-chain pkg/models.py curate_untyped" not in md

    assert run_query_argv(["leverage", str(tmp_path)]) == 0
    text_out = capsys.readouterr().out
    assert "[preview proved] [converter_chain]" in text_out
    assert "[needs design] [converter_chain]" in text_out
    needs_design_lines = [
        ln for ln in text_out.splitlines() if "[needs design]" in ln or "curate_untyped" in ln
    ]
    assert all("net LOC" not in ln for ln in needs_design_lines)
    assert "collapse-converter-chain pkg/models.py curate_untyped" not in text_out

    assert run_query_argv(["leverage", "--json", str(tmp_path)]) == 0
    json_out = capsys.readouterr().out
    payload = json.loads(json_out)
    targets = payload["collapse_targets"]
    fit_target = next(t for t in targets if t["title"] == "fit")
    curate_target = next(t for t in targets if t["title"] == "curate_untyped")
    assert fit_target["executable"] is True
    assert fit_target["next_command"].startswith("nra codemod collapse-converter-chain ")
    assert curate_target["executable"] is False
    assert curate_target["next_command"].startswith("nra query symbol ")


def test_converter_chain_infers_sequence_loop_element_and_preserves_omitted_inherited_defaults(
    tmp_path: Path,
) -> None:
    """82362 (part 1): `for row in rows:` (`rows: Sequence[RenderedRow]`) resolves `row -> RenderedRow`,
    collapses the 7 copied fields into `project_dataclass(_DistillEntry, row, ...)`, preserves the 2 omitted
    inherited defaulted fields (`abstains=False, menu_abstentions=MenuAbstentions()`), and imports `MenuAbstentions`."""
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["python-introspect"]\n',
        encoding="utf-8",
    )
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "choice_menu.py").write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class MenuAbstentions:
    labels: tuple[str, ...] = ()
""",
        encoding="utf-8",
    )
    (pkg / "epistemic_targets.py").write_text(
        """from dataclasses import dataclass, field
from pkg.choice_menu import MenuAbstentions


@dataclass(frozen=True)
class EpistemicRowMetadata:
    epistemic_target: float = field(default=0.0, kw_only=True)
    dual_targets: tuple[float, float] = field(default=(0.0, 0.0), kw_only=True)
    abstains: bool = field(default=False, kw_only=True)
    menu_abstentions: MenuAbstentions = field(default=MenuAbstentions(), kw_only=True)
    epistemic_twin_group: str = field(default="", kw_only=True)
    epistemic_twin_is_high: bool = field(default=False, kw_only=True)
""",
        encoding="utf-8",
    )
    (pkg / "rendering.py").write_text(
        """from dataclasses import dataclass, field
from pkg.epistemic_targets import EpistemicRowMetadata


@dataclass(frozen=True)
class DistillRowMetadata(EpistemicRowMetadata):
    data_source: str = field(kw_only=True)
    twin_group_id: str = field(default="", kw_only=True)
    sample_weight: float = field(default=1.0, kw_only=True)


@dataclass(frozen=True)
class RenderedRow(DistillRowMetadata):
    tokens: tuple[int, ...] = ()
""",
        encoding="utf-8",
    )
    packing_file = pkg / "packing.py"
    packing_file.write_text(
        """from __future__ import annotations
from collections.abc import Sequence
from dataclasses import dataclass
from pkg.rendering import DistillRowMetadata, RenderedRow


@dataclass(frozen=True)
class _DistillEntry(DistillRowMetadata):
    ids: tuple[int, ...]
    weights: tuple[float, ...]
    vision: object
    assistant_positions: int


def _row_aligned_entries(rows: Sequence[RenderedRow]) -> list[_DistillEntry]:
    entries: list[_DistillEntry] = []
    for row in rows:
        w = tuple(1.0 for _ in row.tokens)
        entries.append(
            _DistillEntry(
                ids=row.tokens,
                weights=w,
                vision=None,
                assistant_positions=len(row.tokens),
                data_source=row.data_source,
                epistemic_target=row.epistemic_target,
                twin_group_id=row.twin_group_id,
                dual_targets=row.dual_targets,
                sample_weight=row.sample_weight,
                epistemic_twin_group=row.epistemic_twin_group,
                epistemic_twin_is_high=row.epistemic_twin_is_high,
            )
        )
    return entries
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    chains = find_converter_chains(index)
    assert len(chains) == 1
    row = chains[0]
    assert row.local_qualname == "_row_aligned_entries"
    assert row.source_type == "RenderedRow"
    assert row.executable is True
    assert len(row.copied_fields) == 7

    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    op = CollapseConverterChainOperation(
        target=SourceRewriteTarget(file_path=str(packing_file), qualname=None)
    )
    edits = op.source_edits_from_snapshot(snapshot)
    assert len(edits) >= 3
    result = run_codemod(op, tmp_path, apply=True)
    assert result.applied
    rewritten = packing_file.read_text(encoding="utf-8")
    assert "project_dataclass(" in rewritten
    assert "abstains=False" in rewritten
    assert "menu_abstentions=MenuAbstentions()" in rewritten
    assert "from python_introspect import project_dataclass" in rewritten
    assert "MenuAbstentions" in rewritten.split("def _row_aligned_entries", 1)[0]

    # Behavioral execution equivalence check: input row has NON-default `abstains=True` and
    # `menu_abstentions=MenuAbstentions(('X',))`; rewritten code must keep `_DistillEntry` defaults!
    verify_run = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                f"import sys; sys.path.insert(0, {str(tmp_path)!r}); "
                "from pkg.choice_menu import MenuAbstentions; "
                "from pkg.rendering import RenderedRow; "
                "from pkg.packing import _row_aligned_entries; "
                "r = RenderedRow(tokens=(1, 2), data_source='sft', epistemic_target=0.75, "
                "twin_group_id='g1', dual_targets=(0.5, 0.25), sample_weight=2.0, "
                "epistemic_twin_group='tg', epistemic_twin_is_high=True, "
                "abstains=True, menu_abstentions=MenuAbstentions(('A',))); "
                "out = _row_aligned_entries([r])[0]; "
                "assert out.data_source == 'sft' and out.epistemic_target == 0.75; "
                "assert out.twin_group_id == 'g1' and out.sample_weight == 2.0; "
                "assert out.abstains is False; "
                "assert out.menu_abstentions == MenuAbstentions(())"
            ),
        ],
        capture_output=True,
        text=True,
        check=True,
        env=_subproc_env(),
    )
    assert verify_run.returncode == 0


def test_dto_overlap_hoist_steps_skips_differing_field_defaults_and_narrows_to_identical_subset(
    tmp_path: Path,
) -> None:
    """82097: BabyPattern vs _RaceReadingRecord share (options, answer, question) by (name, type)
    only, with differing defaults/wire_decoder metadata — never emit broken `extract-mixin`; when
    >=3 fields match identically and 1 differs, narrow `--members` to the identical subset."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "curators.py").write_text(
        """from dataclasses import dataclass, field


def _as_clean_text(x: str) -> str:
    return x.strip()


def _as_upper_text(x: str) -> str:
    return x.strip().upper()


def _as_text_tuple(xs: tuple[str, ...]) -> tuple[str, ...]:
    return xs


@dataclass(frozen=True)
class BabyPattern:
    shown: tuple[str, ...]
    options: tuple[str, ...]
    answer: str
    reason: str
    question: str = "What comes next?"


@dataclass(frozen=True)
class _RaceReadingRecord:
    question: str = field(default="", metadata={"wire_decoder": _as_clean_text})
    answer: str = field(default="", metadata={"wire_decoder": _as_upper_text})
    article: str = field(default="", metadata={"wire_decoder": _as_clean_text})
    options: tuple[str, ...] = field(default=(), metadata={"wire_decoder": _as_text_tuple})


@dataclass(frozen=True)
class AlphaCard:
    prompt: str
    choices: tuple[str, ...]
    difficulty: int
    answer: str = ""


@dataclass(frozen=True)
class BetaCard:
    prompt: str
    choices: tuple[str, ...]
    difficulty: int
    answer: str = field(default="", metadata={"wire_decoder": _as_upper_text})
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    clusters = find_dto_overlap_clusters(index)
    steps = dto_overlap_hoist_steps(
        index,
        clusters,
        import_cache={},
        used_names={rec.short_name for rec in index.classes_by_fqn.values()},
    )
    # BabyPattern vs _RaceReadingRecord must NOT produce an unprovable step.
    for _dto, _verb, step in steps:
        joined = " ".join(step)
        assert "BabyPattern" not in joined
        assert "_RaceReadingRecord" not in joined

    # AlphaCard vs BetaCard share 3 identical fields (choices, difficulty, prompt) and differ on `answer`:
    # hoist step must narrow `--members` strictly to `choices,difficulty,prompt`!
    alpha_steps = [step for _dto, _verb, step in steps if "AlphaCard" in " ".join(step)]
    assert len(alpha_steps) == 1
    step = alpha_steps[0]
    members_arg = step[step.index("--members") + 1]
    assert members_arg == "choices,difficulty,prompt"



def test_leverage_emit_chain_excludes_non_copy_converters_82874(tmp_path: Path) -> None:
    """82874: `query leverage --emit-chain` must only emit proved `collapse-converter-chain`
    steps, excluding non-copy/renamed builders in 2-hop chains like `RunningAttempt.advance`
    (1 copy + method calls) and `_TelemetryAccumulator.build` (0 verbatim copies, renamed kwargs).
    """
    from nominal_refactor_advisor.query_verbs.leverage import LeverageQueryVerb
    from nominal_refactor_advisor.query_verbs.state_shapes import find_converter_chains

    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["python-introspect"]\n',
        encoding="utf-8",
    )
    (tmp_path / "runner.py").write_text(
        """from dataclasses import dataclass


@dataclass(frozen=True)
class FinalSummary:
    continuation: str
    score: float
    passed: bool
    elapsed_ms: float


@dataclass(frozen=True)
class AttemptOutcome:
    continuation: str
    score: float
    passed: bool
    elapsed_ms: float


@dataclass(frozen=True)
class RunningAttempt:
    continuation: str
    raw_score: float

    def _compute_score(self) -> float:
        return self.raw_score * 2.0

    def _is_passed(self) -> bool:
        return self.raw_score > 0.5

    def _elapsed(self) -> float:
        return 12.5

    def advance(self) -> AttemptOutcome:
        return AttemptOutcome(
            continuation=self.continuation,
            score=self._compute_score(),
            passed=self._is_passed(),
            elapsed_ms=self._elapsed(),
        )


def start_attempt(seed: FinalSummary) -> RunningAttempt:
    return RunningAttempt(
        continuation=seed.continuation,
        raw_score=seed.score,
    )


def summarize_outcome(out: AttemptOutcome) -> FinalSummary:
    return FinalSummary(
        continuation=out.continuation,
        score=out.score,
        passed=out.passed,
        elapsed_ms=out.elapsed_ms,
    )


@dataclass(frozen=True)
class TelemetryArchive:
    max_fixed_passes: int
    clm_edit_count: int
    total_tokens: int
    wall_ms: float


@dataclass(frozen=True)
class TelemetryReport:
    max_fixed_passes: int
    clm_edit_count: int
    total_tokens: int
    wall_ms: float


@dataclass
class _TelemetryAccumulator:
    max_passes: int = 0
    clm_edits: int = 0
    tokens: int = 0
    started_ms: float = 0.0

    def build(self, now_ms: float) -> TelemetryReport:
        return TelemetryReport(
            max_fixed_passes=self.max_passes,
            clm_edit_count=self.clm_edits,
            total_tokens=self.tokens,
            wall_ms=now_ms - self.started_ms,
        )


def archive_telemetry(rep: TelemetryReport) -> TelemetryArchive:
    return TelemetryArchive(
        max_fixed_passes=rep.max_fixed_passes + 1,
        clm_edit_count=rep.clm_edit_count,
        total_tokens=0,
        wall_ms=0.0,
    )
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)
    chains = find_converter_chains(index)
    by_fn = {row.converter: row for row in chains}
    # Speculative chain discovery sees `RunningAttempt.advance`, `_TelemetryAccumulator.build`,
    # and `summarize_outcome`, but ONLY `summarize_outcome` has >=3 proved verbatim field copies!
    assert "runner.summarize_outcome" in by_fn
    assert by_fn["runner.summarize_outcome"].executable is True
    for non_exec in ("runner.RunningAttempt.advance", "runner._TelemetryAccumulator.build"):
        if non_exec in by_fn:
            assert by_fn[non_exec].executable is False

    plan = LeverageQueryVerb.collect_chain_plan(
        index,
        min_net_loc=1,
        verbs=frozenset({"collapse-converter-chain"}),
    )
    steps_joined = [" ".join(step) for step in plan.steps]
    assert any("summarize_outcome" in s for s in steps_joined)
    assert not any("RunningAttempt.advance" in s for s in steps_joined)
    assert not any("_TelemetryAccumulator.build" in s for s in steps_joined)
