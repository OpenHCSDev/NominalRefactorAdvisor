from __future__ import annotations

from pathlib import Path

import pytest

from nominal_refactor_advisor.analysis import CollectedFamily, IssueDetector, _family_retirement_schedule
from nominal_refactor_advisor.cli import CliArguments, run_fix_argv
from nominal_refactor_advisor.codemod_cli import _build_codemod_parser
from nominal_refactor_advisor.query_verbs.base import _FileTargetQueryVerb


class _SoloFamily(CollectedFamily):
    pass


class _SharedFamily(CollectedFamily):
    pass


class _PinnedFamily(CollectedFamily):
    pass


class _SoloDetector(IssueDetector):
    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (_SoloFamily,)


class _SharedDetectorA(IssueDetector):
    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (_SharedFamily, _PinnedFamily)


class _SharedDetectorB(IssueDetector):
    @classmethod
    def compact_projection_families(cls) -> tuple[type[CollectedFamily], ...]:
        return (_SharedFamily,)


def test_family_retirement_schedule_groups_and_retires_unpinned_families() -> None:
    ordered, retire_by_index = _family_retirement_schedule(
        [_SharedDetectorA, _SoloDetector, _SharedDetectorB],
        lambda det: det,
        frozenset({_PinnedFamily}),
    )

    assert ordered[0] is _SoloDetector
    assert set(ordered[1:]) == {_SharedDetectorA, _SharedDetectorB}
    assert retire_by_index[0] == [_SoloFamily]
    assert retire_by_index[2] == [_SharedFamily]
    for families in retire_by_index.values():
        assert _PinnedFamily not in families


def test_help_advertises_skip_unproved_for_codemod_chain() -> None:
    root_help = CliArguments.from_argv((".",)).parser.format_help()
    codemod_help = _build_codemod_parser().format_help()

    assert "codemod chain --plan plan.json --apply --drop-failing" not in root_help
    assert "codemod chain --plan plan.json --apply --skip-unproved" in root_help
    assert "codemod chain --plan plan.json --apply --drop-failing" not in codemod_help
    assert "codemod chain --fixpoint --apply --drop-failing" not in codemod_help
    assert "codemod chain --plan plan.json --apply --skip-unproved" in codemod_help
    assert "codemod chain --fixpoint --apply --skip-unproved" in codemod_help


def test_run_fix_argv_forwards_parse_and_analysis_workers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "sample.py"
    target.write_text("x = 1\n", encoding="utf-8")
    captured: list[CliArguments] = []

    def _fake_main_without_deadline(invocation: CliArguments) -> int:
        captured.append(invocation)
        return 0

    monkeypatch.setattr("nominal_refactor_advisor.cli._main_without_deadline", _fake_main_without_deadline)
    rc = run_fix_argv(
        (
            str(target),
            "--fast",
            "--parse-workers",
            "1",
            "--analysis-workers",
            "0",
            "--json",
        )
    )

    assert rc == 0
    assert len(captured) == 1
    assert captured[0].args.parse_workers == 1
    assert captured[0].execution_options.analysis_workers == 0


def test_file_target_query_verb_rejects_outside_absolute_file_without_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cwd_dir = tmp_path / "cwd_repo"
    other_dir = tmp_path / "other_repo"
    cwd_dir.mkdir()
    other_dir.mkdir()
    inside_file = cwd_dir / "inside.py"
    outside_file = other_dir / "outside.py"
    inside_file.write_text("x = 1\n", encoding="utf-8")
    outside_file.write_text("y = 2\n", encoding="utf-8")

    monkeypatch.chdir(cwd_dir)

    _FileTargetQueryVerb.require_implicit_root_targets((str(inside_file),))
    with pytest.raises(ValueError, match="--root"):
        _FileTargetQueryVerb.require_implicit_root_targets((str(outside_file),))
