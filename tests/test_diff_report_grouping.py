"""Tests for root-cause mypy/ruff cascade grouping and tail-first summary formatting."""

from __future__ import annotations

from nominal_refactor_advisor.diff_report_grouping import (
    format_compact_new_summary,
    format_grouped_type_errors,
    group_type_and_name_cascades,
    partition_new_findings,
)
from nominal_refactor_advisor.models import (
    CapabilityTag,
    ObservationTag,
    RefactorFinding,
    SourceLocation,
)
from nominal_refactor_advisor.patterns import PatternId


def _make_finding(
    detector_id: str,
    file_path: str,
    line: int,
    summary: str,
    symbol: str = "",
    pattern_id: PatternId = PatternId.NEW_TYPE_ERROR_WRITTEN,
) -> RefactorFinding:
    return RefactorFinding(
        pattern_id=pattern_id,
        detector_id=detector_id,
        title=detector_id,
        why="test",
        relation_context="test",
        capability_gap="test",
        capability_tags=(CapabilityTag.FAIL_LOUD_CONTRACTS,),
        observation_tags=(ObservationTag.PARTIAL_VIEW,),
        summary=summary,
        evidence=(SourceLocation(file_path, line, symbol),),
    )


def test_missing_import_cascades_collapse_into_one_root_cause() -> None:
    findings = (
        _make_finding("new_type_error_written", "pkg/a.py", 10, 'Name "Any" is not defined  [name-defined]'),
        _make_finding("new_type_error_written", "pkg/a.py", 20, 'Name "Any" is not defined  [name-defined]'),
        _make_finding(
            "unresolved_name_written",
            "pkg/a.py",
            10,
            "Undefined name `Any`: `x: Any`",
            pattern_id=PatternId.UNRESOLVED_NAME_WRITTEN,
        ),
        _make_finding(
            "unresolved_name_written",
            "pkg/a.py",
            20,
            "Undefined name `Any`: `y: Any`",
            pattern_id=PatternId.UNRESOLVED_NAME_WRITTEN,
        ),
    )
    groups = group_type_and_name_cascades(findings)
    assert len(groups) == 1
    assert groups[0].kind == "missing_name"
    assert groups[0].count == 4
    rendered = "\n".join(format_grouped_type_errors(findings))
    assert "1 root cause(s) from 4 diagnostic(s)" in rendered
    assert "Missing/undefined name `Any` in `pkg/a.py`" in rendered


def test_override_cascades_collapse_across_files() -> None:
    findings = (
        _make_finding(
            "new_type_error_written",
            "pkg/sub1.py",
            15,
            'Argument 1 of "contextualize_output" is incompatible with supertype "ArtifactType"  [override]',
        ),
        _make_finding(
            "new_type_error_written",
            "pkg/sub2.py",
            32,
            'Signature of "contextualize_output" incompatible with supertype "ArtifactType"  [override]',
        ),
        _make_finding(
            "new_type_error_written",
            "pkg/sub3.py",
            48,
            'Return type "int" of "contextualize_output" incompatible with return type "str" in supertype "ArtifactType"  [override]',
        ),
    )
    groups = group_type_and_name_cascades(findings)
    assert len(groups) == 1
    assert groups[0].kind == "override_mismatch"
    assert groups[0].count == 3
    assert "ArtifactType.contextualize_output" in groups[0].root_label


def test_partition_and_compact_summary_puts_structural_first() -> None:
    structural = _make_finding(
        "uncompressed_hierarchy_split",
        "pkg/models.py",
        47,
        "Added class without net compression",
        symbol="PlaneContextualizedArtifactKind",
        pattern_id=PatternId.UNCOMPRESSED_HIERARCHY_SPLIT,
    )
    err1 = _make_finding("new_type_error_written", "pkg/a.py", 10, 'Name "Any" is not defined  [name-defined]')
    err2 = _make_finding(
        "unresolved_name_written",
        "pkg/a.py",
        10,
        "Undefined name `Any`: `x: Any`",
        pattern_id=PatternId.UNRESOLVED_NAME_WRITTEN,
    )

    s_items, t_items = partition_new_findings((err1, structural, err2))
    assert s_items == (structural,)
    assert t_items == (err1, err2)

    groups = group_type_and_name_cascades(t_items)
    summary_lines = format_compact_new_summary(s_items, groups)
    joined = "\n".join(summary_lines)
    assert "Structural NEW: 1 | Type/Name Root Causes: 1 from 2 diagnostic(s)" in joined
    assert joined.index("[structural:uncompressed_hierarchy_split]") < joined.index("[missing_name]")
