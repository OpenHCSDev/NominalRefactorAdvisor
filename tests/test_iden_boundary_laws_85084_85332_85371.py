from __future__ import annotations

from pathlib import Path

from nominal_refactor_advisor.analysis import analyze_path


def _detector_findings(root: Path, detector_id: str) -> list:
    findings = analyze_path(root)
    return [f for f in findings if f.detector_id == detector_id]


def test_85084_replace_populates_optional_record_fields(tmp_path: Path) -> None:
    """Case C: dataclasses.replace(...) / replace(self, ...) populates optional = None fields."""
    (tmp_path / "outcomes.py").write_text(
        "from dataclasses import dataclass, replace\n"
        "import dataclasses\n\n"
        "@dataclass(frozen=True)\n"
        "class StepOutcome:\n"
        "    step_index: int\n"
        "    reward_mean: float\n"
        "    loss_value: float\n"
        "    grad_norm: float\n"
        "    token_count: int\n"
        "    val_loss_score: float | None = None\n"
        "    eval_reward_score: float | None = None\n"
        "    unpopulated_extra_score: float | None = None\n\n"
        "    def with_validation(self, val_loss_score: float) -> 'StepOutcome':\n"
        "        return replace(self, val_loss_score=val_loss_score)\n\n"
        "def run_step(val_loss_score: float, eval_reward_score: float) -> StepOutcome:\n"
        "    base_outcome = StepOutcome(\n"
        "        step_index=1,\n"
        "        reward_mean=0.5,\n"
        "        loss_value=0.1,\n"
        "        grad_norm=1.0,\n"
        "        token_count=128,\n"
        "    )\n"
        "    updated = dataclasses.replace(base_outcome, eval_reward_score=eval_reward_score)\n"
        "    return updated.with_validation(val_loss_score)\n\n"
        "def emit_without_extra(computed_unpopulated_extra_score: float) -> StepOutcome:\n"
        "    _ = computed_unpopulated_extra_score\n"
        "    return StepOutcome(\n"
        "        step_index=2,\n"
        "        reward_mean=0.6,\n"
        "        loss_value=0.2,\n"
        "        grad_norm=0.9,\n"
        "        token_count=256,\n"
        "    )\n"
    )
    findings = _detector_findings(tmp_path, "dropped_carrier_field")
    summaries = [f.summary for f in findings]
    assert not any("val_loss_score" in s for s in summaries), summaries
    assert not any("eval_reward_score" in s for s in summaries), summaries
    assert any("unpopulated_extra_score" in s for s in summaries), summaries


def test_85332_recursive_asdict_propagates_through_nested_field_types(tmp_path: Path) -> None:
    """Case A: dataclasses.asdict(self) on a base class recursively observes nested dataclass fields."""
    (tmp_path / "attempts.py").write_text(
        "from dataclasses import asdict, dataclass\n\n"
        "@dataclass\n"
        "class PartialEpisode:\n"
        "    prompt: str\n"
        "    verification: str = ''\n\n"
        "    def attach_verification(self, value: str) -> None:\n"
        "        self.verification = value\n\n"
        "@dataclass\n"
        "class RecordedAttempt:\n"
        "    attempt_id: str\n"
        "    status: str\n\n"
        "    def to_record(self) -> dict:\n"
        "        return asdict(self)\n\n"
        "@dataclass\n"
        "class IncompleteAttempt(RecordedAttempt):\n"
        "    partial: PartialEpisode\n\n"
        "@dataclass\n"
        "class UnreflectedCarrier:\n"
        "    visible_count: int = 0\n"
        "    dropped_metric: int = 0\n\n"
        "    def accumulate(self) -> None:\n"
        "        self.visible_count += 1\n"
        "        self.dropped_metric += 2\n\n"
        "def consume(ep: PartialEpisode, c: UnreflectedCarrier) -> tuple[str, int]:\n"
        "    return ep.prompt, c.visible_count\n"
    )
    findings = _detector_findings(tmp_path, "dropped_carrier_field")
    summaries = [f.summary for f in findings]
    assert not any("PartialEpisode" in s for s in summaries), summaries
    assert any("UnreflectedCarrier" in s and "dropped_metric" in s for s in summaries), summaries


def test_85371_boolean_capability_patch_scopes_to_family_receivers(tmp_path: Path) -> None:
    """P147: unrelated classes with the same attribute name (e.g. dry_run) must not trigger."""
    (tmp_path / "policies.py").write_text(
        "from argparse import ArgumentParser\n"
        "from dataclasses import dataclass\n"
        "from typing import ClassVar\n\n"
        "class PillarExecutionPolicy:\n"
        "    dry_run: ClassVar[bool] = False\n\n"
        "class DryRunPolicy(PillarExecutionPolicy):\n"
        "    dry_run: ClassVar[bool] = True\n\n"
        "@dataclass\n"
        "class BenchmarkRunContext:\n"
        "    dry_run: bool = False\n\n"
        "    def should_skip(self) -> bool:\n"
        "        if self.dry_run:\n"
        "            return True\n"
        "        return False\n\n"
        "@dataclass\n"
        "class PillarExecutionReceipt:\n"
        "    dry_run: bool = False\n\n"
        "def run_benchmark(ctx: BenchmarkRunContext, receipt: PillarExecutionReceipt) -> int:\n"
        "    parser = ArgumentParser()\n"
        "    args = parser.parse_args([])\n"
        "    if ctx.dry_run or receipt.dry_run or args.dry_run:\n"
        "        return 0\n"
        "    return 1\n"
    )
    findings = _detector_findings(tmp_path, "boolean_capability_patch")
    assert findings == [], [f.summary for f in findings]

    # Positive case: branching on a proved family receiver DOES fire.
    (tmp_path / "consumer.py").write_text(
        "from policies import PillarExecutionPolicy\n\n"
        "def execute(policy: PillarExecutionPolicy) -> str:\n"
        "    if policy.dry_run:\n"
        "        return 'dry'\n"
        "    return 'live'\n"
    )
    findings_pos = _detector_findings(tmp_path, "boolean_capability_patch")
    assert len(findings_pos) == 1, [f.summary for f in findings_pos]
    assert "PillarExecutionPolicy" in findings_pos[0].summary
    assert "dry_run" in findings_pos[0].summary
