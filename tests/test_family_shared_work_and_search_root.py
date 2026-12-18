from __future__ import annotations

import json
from pathlib import Path
import pytest

from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.refactors.converter_chain import CollapseConverterChainOperation
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_verbs.family_shared_work import (
    find_singledispatch_matrices,
    match_cluster_statement_region,
)


def test_search_refactors_validates_report_roots_before_admission_not_expanded_analysis_roots(
    tmp_path: Path,
) -> None:
    """83462: `nra train_offbox --search-refactors` has 1 selected report root even when
    sibling source packages (`data`, `eval`, `practice`) expand `analysis_roots` to 4 roots;
    meanwhile `nra train_offbox practice --search-refactors` must fail immediately before admission.
    """
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "demo"\n', encoding="utf-8")
    for pkg in ("train_offbox", "data", "eval", "practice"):
        d = tmp_path / pkg
        d.mkdir()
        (d / "__init__.py").write_text("", encoding="utf-8")
        (d / "core.py").write_text("def run() -> int:\n    return 1\n", encoding="utf-8")

    # 83462 + 83552: Single selected subdirectory root neither rejects single-root mode nor inflates
    # `analysis_roots` across unrequested sibling packages during pre-admission forecast.
    inv_ok = CliArguments.from_argv((str(tmp_path / "train_offbox"), "--search-refactors", "--json"))
    assert inv_ok.path_scope.selected_report_roots == ((tmp_path / "train_offbox").resolve(),)
    assert inv_ok.path_scope.analysis_roots == ((tmp_path / "train_offbox").resolve(),)
    resolved_opts = inv_ok.execution_options
    assert resolved_opts is not None
    cmd = inv_ok.selected_command_type.request_invocation(inv_ok)  # type: ignore[union-attr]
    assert cmd.root == (tmp_path / "train_offbox").resolve()

    # Repo-root invocation (where `report_roots == ()`) also resolves `selected_report_roots` to 1 root!
    inv_repo = CliArguments.from_argv((str(tmp_path), "--search-refactors", "--json"))
    assert inv_repo.path_scope.report_roots == ()
    assert inv_repo.path_scope.selected_report_roots == (tmp_path.resolve(),)
    assert inv_repo.execution_options is not None
    cmd_repo = inv_repo.selected_command_type.request_invocation(inv_repo)  # type: ignore[union-attr]
    assert cmd_repo.root == tmp_path.resolve()

    # Two explicit report roots must fail immediately during `CliArguments.from_argv` (`require_valid`), pre-admission!
    with pytest.raises(SystemExit) as exc_info:
        CliArguments.from_argv(
            (str(tmp_path / "train_offbox"), str(tmp_path / "practice"), "--search-refactors")
        )
    assert exc_info.value.code == 2


def test_converter_chain_proves_constant_defaulted_inherited_dataclass_fields_83178(
    tmp_path: Path,
) -> None:
    """83178 (Part A): annotated dataclass fields defaulted to module constants
    (`assistant_weight: float = DEFAULT_WEIGHT`, `routing_execution: Exec = EMPTY_ROUTING`)
    must be recognized as standard dataclass init fields on both source and inherited generic target.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["python-introspect"]\n',
        encoding="utf-8",
    )
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "waves.py").write_text(
        """from dataclasses import dataclass
from typing import ClassVar

EMPTY_ROUTING = "none"
DEFAULT_ASST_WEIGHT = 1.0
DEFAULT_PROMPT_WEIGHT = 0.1


@dataclass(frozen=True, kw_only=True)
class _RoutedBase:
    hidden: object
    executed: int
    step_states: list[object]
    routing_execution: str = EMPTY_ROUTING


@dataclass(frozen=True, kw_only=True)
class _AlignedStepResult[T](_RoutedBase):
    steps_taken: int
    total_logprobs: T


@dataclass(frozen=True)
class ReplayRow:
    hidden: object
    executed: int
    step_states: list[object]
    routing_tag: str = "live"

    def finish(self, logprobs: float) -> _AlignedStepResult[float]:
        return _AlignedStepResult(
            hidden=self.hidden,
            executed=self.executed,
            step_states=self.step_states,
            routing_execution=self.routing_tag,
            steps_taken=1,
            total_logprobs=logprobs,
        )


@dataclass(frozen=True)
class CorpusInputs:
    text_paths: tuple[str, ...]
    sequence: int
    assistant_weight: float
    prompt_weight: float


@dataclass(frozen=True)
class CorpusArgs:
    sequence_default: ClassVar[int] = 512
    text_paths: tuple[str, ...] = ()
    sequence: int = 512
    assistant_weight: float = DEFAULT_ASST_WEIGHT
    prompt_weight: float = DEFAULT_PROMPT_WEIGHT

    def build_inputs(self) -> CorpusInputs:
        return CorpusInputs(
            text_paths=self.text_paths,
            sequence=self.sequence,
            assistant_weight=self.assistant_weight,
            prompt_weight=self.prompt_weight,
        )
""",
        encoding="utf-8",
    )

    snapshot = CodemodSourceSnapshot.from_modules(parse_python_modules(tmp_path))
    edits_finish = CollapseConverterChainOperation(
        target=SourceRewriteTarget(file_path=str(pkg / "waves.py"), qualname="ReplayRow.finish")
    ).source_edits_from_snapshot(snapshot)
    assert edits_finish
    assert "project_dataclass" in "\n".join(edits_finish[0].replacement_lines)

    edits_corpus = CollapseConverterChainOperation(
        target=SourceRewriteTarget(file_path=str(pkg / "waves.py"), qualname="CorpusArgs.build_inputs")
    ).source_edits_from_snapshot(snapshot)
    assert edits_corpus
    assert "project_dataclass" in "\n".join(edits_corpus[0].replacement_lines)


def test_family_shared_work_suppresses_literal_tables_ranks_singledispatch_matrix_and_matches_loop_regions(
    tmp_path: Path,
    capsys,
) -> None:
    """82149 + 82264 + 82758 + 83416 + 83431:
    - Literal constant tuple tables (`IntrinsicBoundary.entries` vs `HonestBoundary.entries`) produce 0 shared logic.
    - `@singledispatch` functions repeatedly registering foreign types (`DynamicLayer`, `LinearAttentionLayer`)
      surface an `operation x receiver_type` matrix ranked by impact as `[needs design]` (without fake `net LOC`)
      ABOVE a smaller `[preview proved]` 1-command edit.
    - Nested loop procedures (`_forward_greedy` vs `_run_aligned_step`) report full shared statement-region LOC,
      live-ins, live-outs, and divergent hooks, while unrelated CUDA touchers without a shared statement region
      do NOT claim Thm 4.7 role identity.
    """
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["python-introspect"]\n',
        encoding="utf-8",
    )
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")

    # 1. Negative fixture: literal data tables
    (pkg / "boundaries.py").write_text(
        """class BoundaryBase:
    pass

class IntrinsicBoundary(BoundaryBase):
    @classmethod
    def entries(cls) -> tuple[tuple[str, str, str], ...]:
        return (
            ("q1", "chosen1", "rejected1"),
            ("q2", "chosen2", "rejected2"),
            ("q3", "chosen3", "rejected3"),
            ("q4", "chosen4", "rejected4"),
        )

class HonestBoundary(BoundaryBase):
    @classmethod
    def entries(cls) -> tuple[tuple[str, str, str], ...]:
        return (
            ("p1", "good1", "bad1"),
            ("p2", "good2", "bad2"),
            ("p3", "good3", "bad3"),
            ("p4", "good4", "bad4"),
        )
""",
        encoding="utf-8",
    )

    # 2. Positive fixture: @singledispatch matrix over foreign types
    (pkg / "layer_cache.py").write_text(
        """import functools
from external_transformers import DynamicLayer, LinearAttentionLayer

def _nbytes(x: object) -> int:
    return 1

@functools.singledispatch
def _layer_bytes(layer: object) -> int:
    return 0

@_layer_bytes.register(DynamicLayer)
def _layer_bytes_dyn(layer: DynamicLayer) -> int:
    a = _nbytes(layer.keys)
    b = _nbytes(layer.values)
    return a + b

@_layer_bytes.register(LinearAttentionLayer)
def _layer_bytes_lin(layer: LinearAttentionLayer) -> int:
    total = 0
    for k in layer.conv_states:
        total += _nbytes(k)
    return total

@functools.singledispatch
def _gather_layer(layer: object) -> object:
    return layer

@_gather_layer.register(DynamicLayer)
def _gather_dyn(layer: DynamicLayer) -> object:
    k = _nbytes(layer.keys)
    v = _nbytes(layer.values)
    return (k, v)

@_gather_layer.register(LinearAttentionLayer)
def _gather_lin(layer: LinearAttentionLayer) -> object:
    items = [_nbytes(s) for s in layer.conv_states]
    return tuple(items)

@functools.singledispatch
def _scatter_layer(layer: object) -> int:
    return 0

@_scatter_layer.register(DynamicLayer)
def _scatter_dyn(layer: DynamicLayer) -> int:
    return _nbytes(layer.keys) * 2

@_scatter_layer.register(LinearAttentionLayer)
def _scatter_lin(layer: LinearAttentionLayer) -> int:
    return sum(_nbytes(s) for s in layer.conv_states)

@functools.singledispatch
def _evict_layer(layer: object) -> int:
    return 0

@_evict_layer.register(DynamicLayer)
def _evict_dyn(layer: DynamicLayer) -> int:
    return _nbytes(layer.values)

def total_cache_work(layers: list[object]) -> int:
    acc = 0
    for lyr in layers:
        _gather_layer(lyr)
        acc += _layer_bytes(lyr) + _scatter_layer(lyr) + _evict_layer(lyr)
    return acc
""",
        encoding="utf-8",
    )

    # 3. Positive fixture: nested layer/row loop region match + tiny runnable converter edit
    (pkg / "router.py").write_text(
        """from dataclasses import dataclass

@dataclass(frozen=True)
class TinySrc:
    a: int
    b: int
    c: int
    extra: int = 0

@dataclass(frozen=True)
class TinyMid:
    a: int
    b: int
    c: int

@dataclass(frozen=True)
class TinyDst:
    a: int
    b: int
    c: int

def to_mid(s: TinySrc) -> TinyMid:
    return TinyMid(
        a=s.a,
        b=s.b,
        c=s.c,
    )

def to_dst(m: TinyMid) -> TinyDst:
    return TinyDst(
        a=m.a,
        b=m.b,
        c=m.c,
    )

class LoopRunner:
    def _forward_greedy(self, hidden_states, nest_cache, num_layers: int, batch: int, valid_counts: list[int]):
        hidden = hidden_states
        bank = self.open_bank(hidden_states, nest_cache)
        steps_taken = self.zero_steps(batch)
        histories = [self.make_row() for _ in range(batch)]
        for layer_idx in range(num_layers):
            step_in = bank.apply_depth(hidden)
            step_cache = nest_cache.cache_for(layer_idx)
            hidden = self.run_slot(layer_idx, step_in, step_cache)
            bank.record_depth(hidden)
            steps_taken = steps_taken + 1
            for row_idx in range(batch):
                if valid_counts[row_idx] > 0:
                    histories[row_idx].visit(layer_idx)
            if self.should_halt_greedy(hidden, layer_idx):
                self.record_greedy_halt(layer_idx)
                break
        bank.close_bank()
        return hidden, steps_taken, histories

    def _run_aligned_step(self, hidden_states, nest_cache, start_layer: int, num_layers: int, batch: int, valid_counts: list[int]):
        hidden = hidden_states
        bank = self.open_bank(hidden_states, nest_cache)
        steps_taken = self.zero_steps(batch)
        histories = [self.make_row() for _ in range(batch)]
        for layer_idx in range(start_layer, num_layers):
            step_in = bank.apply_depth(hidden)
            step_cache = nest_cache.cache_for(layer_idx)
            hidden = self.run_slot(layer_idx, step_in, step_cache)
            bank.record_depth(hidden)
            steps_taken = steps_taken + 1
            for row_idx in range(batch):
                if valid_counts[row_idx] > 0:
                    histories[row_idx].visit(layer_idx)
        bank.close_bank()
        summary = self.summarize_histories(histories)
        return hidden, steps_taken, summary
""",
        encoding="utf-8",
    )

    index = RepositoryQueryIndex.load(tmp_path, include_tests=False)

    # Literal data table pair must produce empty region match
    lit_match = match_cluster_statement_region(
        index,
        [
            "pkg.boundaries.IntrinsicBoundary.entries",
            "pkg.boundaries.HonestBoundary.entries",
        ],
    )
    assert not lit_match

    # Singledispatch matrix discovers the 4 operations x {DynamicLayer, LinearAttentionLayer}
    sd_matrices = find_singledispatch_matrices(index)
    assert len(sd_matrices) == 1
    sd = sd_matrices[0]
    assert sd.operations == ("_layer_bytes", "_gather_layer", "_scatter_layer", "_evict_layer")
    assert set(sd.receiver_types) == {"DynamicLayer", "LinearAttentionLayer"}
    assert set(sd.foreign_types) == {"DynamicLayer", "LinearAttentionLayer"}
    assert sd.caller_count >= 1

    # Nested loop region match finds >= 14 shared lines, live-ins, live-outs, and divergent branch
    loop_match = match_cluster_statement_region(
        index,
        [
            "pkg.router.LoopRunner._forward_greedy",
            "pkg.router.LoopRunner._run_aligned_step",
        ],
    )
    assert loop_match
    assert loop_match.shared_loc >= 14
    assert "hidden_states" in loop_match.live_ins
    assert "nest_cache" in loop_match.live_ins
    assert "hidden" in loop_match.live_outs
    assert "histories" in loop_match.live_outs
    assert any("loop header" in d or "only _forward_greedy" in d for d in loop_match.divergent_branches)

    # `query leverage` ranks by estimated -net LOC first (so high-LOC `[needs design]` architectural
    # targets rank above smaller `[preview proved]` codemods), while emitting measured_net_loc /
    # estimated_net_loc ONLY on proved items.
    assert run_query_argv(["leverage", "--json", str(tmp_path)]) == 0
    lev_payload = json.loads(capsys.readouterr().out)
    targets = lev_payload["collapse_targets"]
    sd_idx = next(i for i, t in enumerate(targets) if t["kind"] == "singledispatch_matrix")
    conv_idx = next(i for i, t in enumerate(targets) if t["kind"] == "converter_chain" and t["executable"])
    assert sd_idx < conv_idx
    assert targets[sd_idx]["estimated_net_loc"] == -targets[sd_idx]["shared_work_loc"]
    assert targets[sd_idx]["gross_shared_work_loc"] > 0
    assert targets[sd_idx]["readiness"] == "needs design"
    assert targets[sd_idx]["measured_net_loc"] is None
    assert targets[sd_idx]["shared_work_loc"] >= 20
    assert targets[conv_idx]["readiness"] == "preview proved"
    assert targets[conv_idx]["measured_net_loc"] < 0

    # `query parallel-paths` reports the region match & Thm 4.7 candidate shared statement region on LoopRunner
    assert run_query_argv(["parallel-paths", "--json", str(tmp_path)]) == 0
    pp_payload = json.loads(capsys.readouterr().out)
    loop_motifs = [
        m for m in pp_payload["motif_clusters"]
        if any("_forward_greedy" in mem[0] for mem in m["members"])
    ]
    assert len(loop_motifs) == 1
    assert loop_motifs[0]["estimated_removable_loc"] >= 14
    assert loop_motifs[0]["region_match"] is not None
    assert "candidate shared statement region" in loop_motifs[0]["downstream"]
