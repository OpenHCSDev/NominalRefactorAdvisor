"""Captured diff inputs: source identities and environment metadata, not a replay archive."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_record

import sys
from dataclasses import dataclass, field
from importlib.metadata import distributions

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.heavy_run_messages import code_identity
from nominal_refactor_advisor.json_reports import DataclassJsonReport, json_report_property
from nominal_refactor_advisor.submission_inputs import (
    _DiscoveredDiffScope,
    SubmittedDiffSelectionFields,
    SubmittedGitRef,
)


DistributionReceipt = declare_record('DistributionReceipt', [('name', 'str'), ('version', 'str'), ('location', 'str')], _bases=(DataclassJsonReport,))


@dataclass(frozen=True)
class ReportEnvironment(DataclassJsonReport):
    """The process producing the report, including its visible type-checker distribution."""

    executable: str
    prefix: str
    python_version: str
    implementation: str
    search_path: tuple[str, ...]
    distributions: tuple[DistributionReceipt, ...]
    nra_code_identity: str
    nra_package_directory: str

    @classmethod
    def capture(cls) -> ReportEnvironment:
        return cls(
            executable=sys.executable,
            prefix=sys.prefix,
            python_version=sys.version,
            implementation=sys.implementation.name,
            search_path=tuple(sys.path),
            distributions=tuple(sorted(
                (DistributionReceipt(item.name, item.version, str(item.locate_file("")))
                 for item in distributions()),
                key=lambda item: (item.name, item.version, item.location),
            )),
            nra_code_identity=code_identity(),
            nra_package_directory=str(ChildSearchPath.package_directory()),
        )


DiffModuleInput = declare_record('DiffModuleInput', [('file_path', 'str'), ('resolved_file_path', 'str'), ('module_name', 'str'), ('source_signature', 'str')], _bases=(DataclassJsonReport,))


@dataclass(frozen=True)
class DiffSourceInput(DataclassJsonReport):
    """Captured parsed sources; the aggregate uses the existing diff-cache identity."""

    identity: str
    modules: tuple[DiffModuleInput, ...]

    @classmethod
    def captured(cls, modules: ParsedModuleSet, identity: str) -> DiffSourceInput:
        return cls(identity, tuple(sorted(
            (DiffModuleInput(module.file_path, module.resolved_file_path, module.module_name, module.source_signature)
             for module in modules),
            key=lambda item: (item.file_path, item.module_name),
        )))


DiffCaptureProvenance = declare_record('DiffCaptureProvenance', [('requested_git_ref', 'str', 'submitted_git_ref records the requested spelling, exact tip, HEAD and merge-base.'), ('execution_fork_point', 'str', 'Report base_commit is the captured merge-base consumed by execution, not the requested ref tip.'), ('execution_sources', 'str', 'Head and base identify sources parsed during execution; signatures do not contain source bytes.'), ('submission_capture', 'str', 'Heavy CLI captures Git facts and consumer sources before enqueue; direct API captures Git facts at entry. The report does not embed the consumer corpus.'), ('replay_archive', 'str', 'Not recorded: source and dependency bytes are not embedded; environment is report-process metadata.')], _bases=(DataclassJsonReport,))


AnalysisTargetFields = declare_record('AnalysisTargetFields', [('analysis_roots', 'tuple[str, ...]'), ('config', 'DetectorConfig')], kw_only=True)


@dataclass(frozen=True, kw_only=True)
class DiffReportContext(
    SubmittedDiffSelectionFields,
    _DiscoveredDiffScope,
    AnalysisTargetFields,
):
    """Actual invocation, source/report boundaries and config shared with reuse identity.

    Untracked paths are the captured Git roster; head/base files are submitted report
    boundaries, distinct from the broader parsed-source and retained reader inputs.
    """

    environment: ReportEnvironment
    submitted_git_ref: SubmittedGitRef

    @json_report_property()
    def selected_untracked_paths(self) -> tuple[str, ...]:
        """Captured Git-untracked paths selected for the head report, not reader inputs."""
        selected = frozenset(self.head_files)
        return tuple(path for path in self.untracked_paths if path in selected)

    @json_report_property()
    def excluded_untracked_paths(self) -> tuple[str, ...]:
        """Captured Git-untracked paths outside the submitted head report boundary."""
        selected = frozenset(self.selected_untracked_paths)
        return tuple(path for path in self.untracked_paths if path not in selected)


DiffInputReceipt = declare_record('DiffInputReceipt', [('head', 'DiffSourceInput | None'), ('base', 'DiffSourceInput | None'), ('project_declarations_identity', 'str | None'), ('capture_provenance', 'DiffCaptureProvenance', field(default_factory=DiffCaptureProvenance, init=False))], _bases=(DiffReportContext, DataclassJsonReport))
