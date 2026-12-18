"""Regression tests for #83178 ptB (extract811): side-effect imports & noqa comment duplication."""

from __future__ import annotations

import ast
from pathlib import Path

from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.codemod_cli import (
    CodemodInvocation,
    _build_codemod_parser,
    _execute_codemod_argv,
    _registered_codemod_verbs,
)
from nominal_refactor_advisor.refactors.module_move_redirects import _RunOnlyImports


def _run_extract_cli(argv: list[str]) -> int:
    parser = _build_codemod_parser()
    args = parser.parse_args(argv)
    verb_cls = _registered_codemod_verbs()[args.verb]
    inv = CodemodInvocation(argv=("codemod", *argv), args=args, verb_cls=verb_cls)
    return _execute_codemod_argv.__wrapped__(inv)


def test_extract_side_effect_free_classes_leaves_run_only_consumer_untouched(
    tmp_path: Path,
) -> None:
    """Extracting plain dataclasses must not add a side-effect import or duplicate comments."""
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "clip_store.py").write_text("CLIP_STORE = True\n", encoding="utf-8")
    video_clips = pkg / "video_clips.py"
    video_clips.write_text(
        '''from dataclasses import dataclass

@dataclass(frozen=True)
class ReplayReading:
    label: str
    value: str

@dataclass(frozen=True)
class ReplayDescription:
    readings: tuple[ReplayReading, ...]

class ReplayReport:
    def render(self, desc: ReplayDescription) -> str:
        return ", ".join(r.label for r in desc.readings)

class StayingHelper:
    pass
''',
        encoding="utf-8",
    )
    qa = pkg / "visual_replay_qa.py"
    original_qa = (
        "import pkg.video_clips, pkg.clip_store  "
        "# noqa: F401  # registers video clip capabilities & questions\n"
    )
    qa.write_text(original_qa, encoding="utf-8")
    report = pkg / "report.py"

    code = _run_extract_cli(
        [
            "extract",
            str(video_clips),
            str(report),
            "--root",
            str(tmp_path),
            "--roots",
            "ReplayReading,ReplayDescription,ReplayReport",
            "--apply",
        ]
    )
    assert code == 0
    assert qa.read_text(encoding="utf-8") == original_qa
    assert "class ReplayReport:" in report.read_text(encoding="utf-8")


def test_run_only_import_split_keeps_registration_comment_once_and_preserves_noqa(
    tmp_path: Path,
) -> None:
    """When a run-only import genuinely splits, keep prose comment once and noqa on split lines."""
    qa = tmp_path / "visual_replay_qa.py"
    source = (
        "import pkg.video_clips, pkg.clip_store  "
        "# noqa: F401  # registers video clip capabilities & questions\n"
    )
    qa.write_text(source, encoding="utf-8")
    parsed = ParsedModule(
        path=qa,
        module_name="visual_replay_qa",
        source=source,
        module=ast.parse(source, filename=str(qa)),
    )
    run_only = _RunOnlyImports.of(parsed, str(qa), "pkg.video_clips")
    edit = run_only.edit(source, "pkg.video_clips", ("pkg.video_clips", "pkg.report"))
    updated = source
    for rep in sorted(edit.replacements, key=lambda r: r.start_offset, reverse=True):
        updated = updated[: rep.start_offset] + rep.replacement_source + updated[rep.end_offset :]

    assert updated == (
        "import pkg.video_clips  # noqa: F401  # registers video clip capabilities & questions\n"
        "import pkg.report  # noqa: F401\n"
        "import pkg.clip_store  # noqa: F401\n"
    )
