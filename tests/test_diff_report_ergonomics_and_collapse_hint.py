from __future__ import annotations

from typing import Any, cast

from nominal_refactor_advisor.diff_base import DiffBaseReport, UncompressedHierarchySplit
from nominal_refactor_advisor.diff_compression_gate import (
    ChangedCodeSizeDelta,
    detect_uncompressed_hierarchy_split,
    touched_file_collapse_commands,
)
from nominal_refactor_advisor.models import (
    ConfidenceLevel,
    FindingMetrics,
    PatternId,
    RefactorFinding,
    SourceLocation,
)


def _mk_finding(
    detector_id: str,
    file_path: str,
    line: int,
    symbol: str,
    summary: str,
    *,
    removable_loc: int = 2,
) -> RefactorFinding:
    return RefactorFinding(
        detector_id=detector_id,
        pattern_id=next(iter(PatternId)),
        title=f"{detector_id} title",
        summary=summary,
        why="test why",
        relation_context="test context",
        capability_gap="test gap",
        confidence=ConfidenceLevel.HIGH,
        evidence=(SourceLocation(file_path, line, symbol),),
        metrics=FindingMetrics(),
    )


def test_uncompressed_hierarchy_split_attaches_touched_file_collapse_command() -> None:
    size_delta = ChangedCodeSizeDelta(
        loc_delta=18,
        ast_node_delta=90,
        class_delta=1,
        added_classes=(("pkg/projected_image_output.py", "PlaneContextualizedArtifactKind", 12),),
    )
    gone = (
        _mk_finding(
            "small_noop",
            "pkg/projected_image_output.py",
            5,
            "Helper",
            "tiny finding",
        ),
    )
    head = (
        _mk_finding(
            "single_consumer_mixin",
            "pkg/projected_image_output.py",
            47,
            "SourcePlaneSelectionImageOutput",
            "Mixin has a single consumer",
        ),
        _mk_finding(
            "single_consumer_mixin",
            "pkg/untouched_other.py",
            10,
            "UnrelatedMixin",
            "Mixin in untouched file",
        ),
    )
    cmds = touched_file_collapse_commands(head, ("pkg/projected_image_output.py",))
    assert len(cmds) == 1
    assert (
        "collapse-mixin pkg/projected_image_output.py --class SourcePlaneSelectionImageOutput --apply"
        in cmds[0]
    )
    assert "SourcePlaneSelectionImageOutput (pkg/projected_image_output.py:47)" in cmds[0]

    record = detect_uncompressed_hierarchy_split(
        size_delta,
        gone,
        head_findings=head,
        changed_files=("pkg/projected_image_output.py",),
    )
    assert record is not None
    finding = UncompressedHierarchySplit(
        location=SourceLocation(record.rel_path, record.line, record.symbol),
        record=record,
    ).finding()
    assert "Touched-file collapse move(s):" in finding.summary
    assert "SourcePlaneSelectionImageOutput" in finding.summary
    assert (
        "nra codemod collapse-mixin pkg/projected_image_output.py --class SourcePlaneSelectionImageOutput --apply"
        in finding.summary
    )
    assert "UnrelatedMixin" not in finding.summary


def test_diff_report_places_new_at_bottom_structural_before_grouped_mypy_cascades() -> None:
    gone = (_mk_finding("gone_det", "pkg/a.py", 10, "OldCls", "old finding"),)
    touched_existing = (
        _mk_finding("existing_det", "pkg/a.py", 20, "ExistingCls", "existing finding"),
    )
    structural_new = _mk_finding(
        "uncompressed_hierarchy_split",
        "pkg/a.py",
        30,
        "PlaneContextualizedArtifactKind",
        "Added class without compressing codebase",
    )
    mypy_cascades = (
        _mk_finding(
            "new_type_error_written",
            "pkg/a.py",
            40,
            "f1",
            'Name "Any" is not defined  [name-defined]',
        ),
        _mk_finding(
            "new_type_error_written",
            "pkg/a.py",
            45,
            "f2",
            'Name "Any" is not defined  [name-defined]',
        ),
        _mk_finding(
            "unresolved_name_written",
            "pkg/a.py",
            50,
            "f3",
            "Undefined name `Any`",
        ),
    )
    report = DiffBaseReport(
        base_ref="origin/main",
        base_commit="deadbeef",
        repo_root="/tmp/repo",
        changed_files=("pkg/a.py",),
        head_finding_count=5,
        base_finding_count=2,
        unchanged_count=1,
        new_findings=(*mypy_cascades, structural_new),
        gone_findings=gone,
        head_seconds=0.1,
        base_seconds=0.1,
        total_seconds=0.2,
        inputs=cast(Any, None),
        touched_symbol_existing=touched_existing,
    )
    md = report.format_markdown()

    # 1. ## NEW is at the bottom, AFTER TOUCHED-SYMBOL EXISTING and ## GONE
    assert md.index("## TOUCHED-SYMBOL EXISTING") < md.index("## NEW (4)")
    assert md.index("## GONE (1)") < md.index("## NEW (4)")

    # 2. Structural NEW comes BEFORE Root-Cause Type/Name Errors
    assert md.index("### Structural NEW (1)") < md.index("### Root-Cause Type/Name Errors")
    assert md.index("uncompressed_hierarchy_split") < md.index("### Root-Cause Type/Name Errors")

    # 3. Cascading `Any` errors grouped under 1 root cause from 3 diagnostics
    assert "1 root cause(s) from 3 diagnostic(s)" in md

    # 4. Compact 1-line-per-finding SUMMARY is at the very tail
    assert md.index("### Root-Cause Type/Name Errors") < md.index(
        "## SUMMARY (Structural NEW: 1 | Type/Name Root Causes: 1 from 3 diagnostic(s))"
    )
