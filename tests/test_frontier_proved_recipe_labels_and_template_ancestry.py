from __future__ import annotations

import textwrap
from pathlib import Path

from nominal_refactor_advisor.analysis import (
    DetectorConfig,
    analyze_detector_types,
    parse_python_module_roots,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.detectors._sibling_steps import (
    SiblingOverrideStepDetector,
)
from nominal_refactor_advisor.diff_base import (
    DiffBaseReport,
    PythonModuleInputs,
    _HeadClassFamilyIndexHolder,
    _build_diff_refactor_frontier,
    _build_partial_template_helper_callouts,
    _fix_line,
    _touched_file_recipes_callout,
)


def _write_file(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")


def test_unproved_sibling_override_step_renders_design_lead_not_1_command(
    tmp_path: Path,
) -> None:
    """82516 / 82576: when the frontier planner proves 0 ready recipes (e.g. divergent
    override signatures as in `_PackedCpuLinear.from_linear`), diff-base must render
    `[design lead — ...]` and omit it from `TOUCHED-FILE RECIPES` instead of
    advertising a failing `[1-command refactor]`."""

    target = tmp_path / "pkg" / "pack_targets.py"
    _write_file(
        target,
        """
        from abc import ABC, abstractmethod


        class _PackedBase(ABC):
            @classmethod
            @abstractmethod
            def from_linear(cls, layer: object) -> object:
                ...

            @classmethod
            def _validate_layer(cls, layer: object) -> object:
                return layer


        class PackedTernary(_PackedBase):
            @classmethod
            def from_linear(cls, layer: object, *, scale: float = 1.0) -> object:
                checked = cls._validate_layer(layer)
                return (checked, scale, "ternary")


        class PackedInt8(_PackedBase):
            @classmethod
            def from_linear(cls, layer: object, *, bits: int = 8) -> object:
                checked = cls._validate_layer(layer)
                return (checked, bits, "int8")
        """,
    )
    _write_file(tmp_path / "pkg" / "__init__.py", "")
    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        modules,
        DetectorConfig(),
        detector_types=(SiblingOverrideStepDetector,),
    )
    assert findings, "expected sibling_override_step finding on divergent from_linear overrides"
    finding = findings[0]

    frontier = _build_diff_refactor_frontier(
        (finding,),
        tmp_path,
        head_modules=modules,
    )
    assert frontier.is_assessed_unproved(finding)
    assert finding.stable_id not in frontier.proved_ready_finding_ids

    fix_text = _fix_line(finding, frontier=frontier)
    assert "fix [design lead" in fix_text
    assert "fix [1-command" not in fix_text
    assert _touched_file_recipes_callout((finding,), frontier=frontier) is None

    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root=tmp_path,
        changed_files=("pkg/pack_targets.py",),
        new_findings=(finding,),
        gone_findings=(),
        touched_symbol_existing=(),
        unchanged_count=0,
        head_finding_count=1,
        base_finding_count=0,
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=PythonModuleInputs.current(),
        refactor_frontier=frontier,
    )
    md = report.format_markdown()
    assert "TOUCHED-FILE RECIPES:" not in md
    assert "fix [design lead" in md
    assert "manual overhaul required — 1-command codemod skipped, not a design veto" in md
    assert "internal signatures/call sites can change or be removed" in md
    assert "fix [1-command" not in md


def test_partial_template_helper_callout_requires_shared_structure_and_ancestry(
    tmp_path: Path,
) -> None:
    """82985 (part 1 / gate795): adding a template method on one replay class in a
    package must NOT block on unrelated classes in the same package that happen to
    contain different multi-clause f-strings, while STILL blocking when an untouched
    sibling in the same family holds an inline duplicate of the added template."""

    _write_file(tmp_path / "practice" / "__init__.py", "")
    _write_file(tmp_path / "practice" / "visual_replay" / "__init__.py", "")
    _write_file(
        tmp_path / "practice" / "visual_replay" / "base.py",
        """
        class ReplayQuestion:
            pass


        class UnrelatedAudioQuestion:
            pass
        """,
    )
    _write_file(
        tmp_path / "practice" / "visual_replay" / "nethack.py",
        """
        from practice.visual_replay.base import ReplayQuestion


        class HudReadReplayQuestion(ReplayQuestion):
            def compose(self, dungeon_level: int, hp: int, ac: int, turns: int) -> str:
                return (
                    f"Inspect the NetHack dungeon HUD on level {dungeon_level}.\\n"
                    f"Read the current hit points {hp} and armor class {ac}.\\n"
                    f"Verify the status line at turn {turns} before choosing the next dungeon move.\\n"
                    "Report the exact numeric HUD fields without inventing unseen tiles."
                )
        """,
    )
    _write_file(
        tmp_path / "practice" / "visual_replay" / "stereo_audio.py",
        """
        from practice.visual_replay.base import UnrelatedAudioQuestion


        class StereoAudioPanTimingReplayQuestion(UnrelatedAudioQuestion):
            def compose(self, left_db: float, right_db: float, onset_ms: int) -> str:
                return (
                    f"Listen to the stereo waveform with left channel {left_db} dB.\\n"
                    f"Compare against right channel {right_db} dB around onset {onset_ms} ms.\\n"
                    "Identify whether the acoustic pan sweeps leftward or rightward across frames.\\n"
                    "Answer strictly with the timestamped stereo trajectory."
                )
        """,
    )
    _write_file(
        tmp_path / "practice" / "visual_replay" / "sf3_sibling.py",
        """
        from practice.visual_replay.base import ReplayQuestion


        class Sf3MirrorReplayQuestion(ReplayQuestion):
            def describe_clip(self, fighter_a: str, fighter_b: str, round_no: int) -> str:
                return (
                    f"Review the Street Fighter 3 combat clip between {fighter_a} and {fighter_b}.\\n"
                    f"Track super meter gauges and health bars throughout round {round_no}.\\n"
                    "Identify every parry, throw tech, and whiff punish in frame order.\\n"
                    "Summarize the decisive exchange that ends the round."
                )
        """,
    )

    base_modules = parse_python_module_roots((tmp_path,))

    # Diff 1: adds an SF3 template method whose clauses do NOT match NetHack or StereoAudio,
    # and DOES match Sf3MirrorReplayQuestion (same ReplayQuestion family + shared clauses).
    _write_file(
        tmp_path / "practice" / "visual_replay" / "sf3.py",
        """
        from practice.visual_replay.base import ReplayQuestion


        class Sf3CombatVideoReplayQuestion(ReplayQuestion):
            def describe_clip(self, fighter_a: str, fighter_b: str, round_no: int) -> str:
                return (
                    f"Review the Street Fighter 3 combat clip between {fighter_a} and {fighter_b}.\\n"
                    f"Track super meter gauges and health bars throughout round {round_no}.\\n"
                    "Identify every parry, throw tech, and whiff punish in frame order.\\n"
                    "Summarize the decisive exchange that ends the round."
                )
        """,
    )
    head_modules = parse_python_module_roots((tmp_path,))
    callouts = _build_partial_template_helper_callouts(
        head_modules,
        base_modules,
        repo_root=tmp_path,
        changed_file_set=frozenset({"practice/visual_replay/sf3.py"}),
        class_index_holder=_HeadClassFamilyIndexHolder(head_modules),
    )
    assert len(callouts) == 1
    untouched = callouts[0].untouched_template_sites
    assert any("Sf3MirrorReplayQuestion.describe_clip" in site for site in untouched)
    assert not any("HudReadReplayQuestion" in site for site in untouched)
    assert not any("StereoAudioPanTimingReplayQuestion" in site for site in untouched)

    # Diff 2: if the matching sibling is NOT present (only unrelated NetHack & StereoAudio),
    # zero callouts should fire!
    filtered_head = ParsedModuleSet(
        modules=tuple(
            mod for mod in head_modules.modules if not mod.file_path.endswith("sf3_sibling.py")
        )
    )
    callouts_clean = _build_partial_template_helper_callouts(
        filtered_head,
        base_modules,
        repo_root=tmp_path,
        changed_file_set=frozenset({"practice/visual_replay/sf3.py"}),
        class_index_holder=_HeadClassFamilyIndexHolder(filtered_head),
    )
    assert callouts_clean == ()


def test_proved_sibling_override_step_keeps_1_command_refactor_and_touched_recipes(
    tmp_path: Path,
) -> None:
    """Positive control: when the frontier planner proves a ready codemod recipe for
    a sibling_override_step finding, diff-base keeps `[1-command ...]` and
    `TOUCHED-FILE RECIPES:`."""

    target = tmp_path / "pkg" / "uniform_targets.py"
    _write_file(
        target,
        """
        from abc import ABC, abstractmethod


        class _UniformBase(ABC):
            @abstractmethod
            def pack(self, value: int) -> int:
                ...

            def _prepare(self, value: int) -> int:
                return value + 1


        class UniformA(_UniformBase):
            def pack(self, value: int) -> int:
                ready = self._prepare(value)
                return ready * 2


        class UniformB(_UniformBase):
            def pack(self, value: int) -> int:
                ready = self._prepare(value)
                return ready * 3
        """,
    )
    _write_file(tmp_path / "pkg" / "__init__.py", "")
    modules = parse_python_module_roots((tmp_path,))
    findings = analyze_detector_types(
        modules,
        DetectorConfig(),
        detector_types=(SiblingOverrideStepDetector,),
    )
    assert findings, "expected sibling_override_step finding on uniform overrides"
    finding = findings[0]

    frontier = _build_diff_refactor_frontier(
        (finding,),
        tmp_path,
        head_modules=modules,
    )
    assert finding.stable_id in frontier.proved_ready_finding_ids
    assert not frontier.is_assessed_unproved(finding)

    fix_text = _fix_line(finding, frontier=frontier)
    assert "fix [1-command" in fix_text
    assert "design lead" not in fix_text
    callout = _touched_file_recipes_callout((finding,), frontier=frontier)
    assert callout is not None
    assert "TOUCHED-FILE RECIPES:" in callout


def test_source_change_action_challenges_internal_signature_preservation() -> None:
    from nominal_refactor_advisor.needed_input import NeededInput

    action = NeededInput.SOURCE_CHANGE.action
    assert "internal constructor signatures or call sites" in action
    assert "migrate or delete internal calls" in action
