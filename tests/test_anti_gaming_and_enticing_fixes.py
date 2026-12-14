"""Regression tests proving gaming CLI/MCP flags are removed and diff-base fixes surface blast radius."""

from __future__ import annotations

import pytest

from nominal_refactor_advisor.cli import CliArguments
from nominal_refactor_advisor.codemod_cli import _build_codemod_parser
from nominal_refactor_advisor.diff_base import ClassCompleteAuditReport, _fix_line, codemod_detector_ids
from nominal_refactor_advisor.mcp_server import (
    _NraCheckToolHandler,
    _NraCodemodToolHandler,
)
from nominal_refactor_advisor.models import PatternId, RefactorFinding, SourceLocation


@pytest.mark.parametrize(
    "flag",
    [
        ["--exclude-pattern", "1"],
        ["--class-complete-allow", "P37:foo.py:1"],
        ["--no-auto-context-root"],
        ["--min-duplicate-statements", "999"],
        ["--min-family-consumers", "999"],
        ["--min-string-cases", "999"],
    ],
)
def test_cli_rejects_gaming_flags(flag: list[str]) -> None:
    with pytest.raises(SystemExit):
        CliArguments.from_argv(tuple(flag))


def test_codemod_cli_rejects_no_auto_context() -> None:
    parser = _build_codemod_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(["delete-unused-base", "Foo", "--no-auto-context"])


def test_mcp_schemas_omit_gaming_parameters() -> None:
    codemod_schema = _NraCodemodToolHandler.descriptor()["inputSchema"]
    check_schema = _NraCheckToolHandler.descriptor()["inputSchema"]
    assert isinstance(codemod_schema, dict)
    assert isinstance(check_schema, dict)
    assert "no_auto_context" not in codemod_schema["properties"]
    assert "class_complete_allow" not in check_schema["properties"]


def test_fix_line_and_class_complete_surface_blast_radius_and_command() -> None:
    finding = RefactorFinding(
        pattern_id=PatternId(1),
        detector_id=sorted(codemod_detector_ids())[0],
        title="Redundant override",
        summary="Child restates Base.run",
        why="Duplicates base method across subclasses.",
        capability_gap="Base already provides run().",
        relation_context="ChildA..ChildC inherit Base",
        evidence=(
            SourceLocation(file_path="pkg/a.py", line=10, symbol="ChildA.run"),
            SourceLocation(file_path="pkg/b.py", line=20, symbol="ChildB.run"),
            SourceLocation(file_path="pkg/b.py", line=40, symbol="ChildC.run"),
        ),
    )
    line = _fix_line(finding)
    assert "3 sites across 2 file(s)" in line
    assert "nra fix pkg/a.py:10" in line

    report = ClassCompleteAuditReport(
        checked_detector_ids=(finding.detector_id,),
        survivors=(finding,),
        audit_seconds=0.12,
    )
    md = report.format_standalone_markdown()
    assert "Allowed:" not in md
    assert "nra fix pkg/a.py:10" in md
    assert "3 sites across 2 file(s)" in md
