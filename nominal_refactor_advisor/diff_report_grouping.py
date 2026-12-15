"""Root-cause cascade grouping and tail-first summary helpers for diff reports."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .models import RefactorFinding

_TYPE_AND_NAME_DETECTORS: frozenset[str] = frozenset(
    {"new_type_error_written", "unresolved_name_written"}
)

_MYPY_MISSING_NAME_RE = re.compile(r'Name "([^"]+)" is not defined')
_RUFF_UNDEFINED_NAME_RE = re.compile(r"Undefined name `([^`]+)`")
_MYPY_OVERRIDE_RE = re.compile(
    r'of "([^"]+)" (?:is )?incompatible with (?:return type .*? in )?supertype "([^"]+)"'
)


def _finding_loc(finding: RefactorFinding) -> tuple[str, int, str]:
    primary = finding.primary_evidence
    if primary is None:
        return ("", 0, "")
    return (primary.file_path, primary.line, primary.symbol)


@dataclass(frozen=True, slots=True)
class RootCauseErrorGroup:
    """One root cause collapsing one or more cascading type/name diagnostics."""

    kind: str
    root_label: str
    findings: tuple[RefactorFinding, ...]

    @property
    def count(self) -> int:
        return len(self.findings)

    def compact_summary_line(self) -> str:
        first = self.findings[0]
        file_path, line, _symbol = _finding_loc(first)
        if len(self.findings) == 1:
            return f"  - [{first.detector_id}] {file_path}:{line} — {self.root_label}"
        locations = ", ".join(
            f"{_finding_loc(f)[0]}:{_finding_loc(f)[1]}" for f in self.findings[:4]
        )
        suffix = f" (+{len(self.findings) - 4} more)" if len(self.findings) > 4 else ""
        return (
            f"  - [{self.kind}] {self.root_label} "
            f"({len(self.findings)} diagnostics: {locations}{suffix})"
        )


def is_type_or_name_cascade(finding: RefactorFinding) -> bool:
    """Return True when a finding is a mypy type error or ruff unresolved-name error."""
    return finding.detector_id in _TYPE_AND_NAME_DETECTORS


def partition_new_findings(
    findings: Sequence[RefactorFinding],
) -> tuple[tuple[RefactorFinding, ...], tuple[RefactorFinding, ...]]:
    """Split NEW findings into (structural_findings, type_and_name_findings)."""
    structural: list[RefactorFinding] = []
    type_and_name: list[RefactorFinding] = []
    for finding in findings:
        if is_type_or_name_cascade(finding):
            type_and_name.append(finding)
        else:
            structural.append(finding)
    return tuple(structural), tuple(type_and_name)


def _extract_root_cause_key(finding: RefactorFinding) -> tuple[str, str, str]:
    file_path, line, symbol = _finding_loc(finding)
    text = f"{finding.summary} {symbol}"
    missing_match = _MYPY_MISSING_NAME_RE.search(text) or _RUFF_UNDEFINED_NAME_RE.search(text)
    if missing_match is not None:
        name = missing_match.group(1)
        return (
            "missing_name",
            f"{file_path}::{name}",
            f"Missing/undefined name `{name}` in `{file_path}`",
        )
    override_match = _MYPY_OVERRIDE_RE.search(text)
    if override_match is not None:
        method_name, supertype_name = override_match.group(1), override_match.group(2)
        return (
            "override_mismatch",
            f"{supertype_name}.{method_name}",
            f"Override signature mismatch against `{supertype_name}.{method_name}`",
        )
    return (
        finding.detector_id,
        f"{file_path}:{line}:{finding.summary}",
        finding.summary,
    )


def group_type_and_name_cascades(
    findings: Sequence[RefactorFinding],
) -> tuple[RootCauseErrorGroup, ...]:
    """Group cascading mypy/ruff diagnostics under their single root cause."""
    buckets: dict[tuple[str, str], tuple[str, list[RefactorFinding]]] = {}
    for finding in findings:
        kind, key, label = _extract_root_cause_key(finding)
        bucket_key = (kind, key)
        if bucket_key not in buckets:
            buckets[bucket_key] = (label, [finding])
        else:
            buckets[bucket_key][1].append(finding)
    return tuple(
        RootCauseErrorGroup(
            kind=kind,
            root_label=label,
            findings=tuple(items),
        )
        for (kind, _key), (label, items) in buckets.items()
    )


def format_grouped_type_errors(findings: Sequence[RefactorFinding]) -> tuple[str, ...]:
    """Format grouped root-cause type/name errors for the diff report."""
    if not findings:
        return ()
    groups = group_type_and_name_cascades(findings)
    header = (
        f"### Root-Cause Type/Name Errors ({len(groups)} root cause(s) "
        f"from {len(findings)} diagnostic(s))"
        if len(groups) < len(findings)
        else f"### Type/Name Errors ({len(findings)})"
    )
    lines: list[str] = [header]
    for group in groups:
        lines.append(group.compact_summary_line())
        if group.count > 1:
            for item in group.findings:
                file_path, line, _sym = _finding_loc(item)
                lines.append(
                    f"      {file_path}:{line} [{item.detector_id}]: {item.summary}"
                )
    return tuple(lines)


def format_compact_new_summary(
    structural: Sequence[RefactorFinding],
    type_groups: Sequence[RootCauseErrorGroup],
) -> tuple[str, ...]:
    """Format a 1-line-per-finding summary for the very bottom of stdout."""
    total_structural = len(structural)
    total_type_raw = sum(group.count for group in type_groups)
    if total_structural == 0 and total_type_raw == 0:
        return ()
    lines: list[str] = [
        "",
        (
            f"## SUMMARY (Structural NEW: {total_structural} | "
            f"Type/Name Root Causes: {len(type_groups)} from {total_type_raw} diagnostic(s))"
        ),
    ]
    for finding in structural:
        file_path, line, symbol = _finding_loc(finding)
        lines.append(
            f"  - [structural:{finding.detector_id}] {file_path}:{line} "
            f"({symbol or finding.title})"
        )
    for group in type_groups:
        lines.append(group.compact_summary_line())
    return tuple(lines)
