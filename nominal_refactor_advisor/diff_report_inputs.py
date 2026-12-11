"""Captured diff inputs: source identities and environment metadata, not a replay archive."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from importlib.metadata import distributions

from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_messages import code_identity
from nominal_refactor_advisor.json_reports import DataclassJsonReport


@dataclass(frozen=True)
class DistributionReceipt(DataclassJsonReport):
    """Installed distribution metadata; neither its files nor an import-resolution proof."""

    name: str
    version: str
    location: str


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


@dataclass(frozen=True)
class DiffInvocation(DataclassJsonReport):
    """The public diff API's actual selectors and scope options, before scope expansion."""

    requested_paths: tuple[str, ...]
    working_directory: str
    context_roots: tuple[str, ...]
    auto_context_root: bool
    class_complete: bool
    class_complete_allow: tuple[str, ...]
    target_class_tokens: tuple[str, ...]
    use_parse_cache: bool
    cache_dir: str | None
    analysis_workers: int


@dataclass(frozen=True)
class DiffModuleInput(DataclassJsonReport):
    """One parsed module's exact UTF-8 source signature, with its compiler module name."""

    file_path: str
    resolved_file_path: str
    module_name: str
    source_signature: str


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


@dataclass(frozen=True)
class DiffCaptureProvenance(DataclassJsonReport):
    """What the diff API records, and when; no submission snapshot enters this API."""

    requested_git_ref: str = (
        "Report base_ref is the requested ref, not a pinned submission commit."
    )
    execution_fork_point: str = (
        "Report base_commit is the merge-base resolved during execution, "
        "not the requested ref tip."
    )
    execution_sources: str = (
        "Head and base identify sources parsed during execution; "
        "signatures do not contain source bytes."
    )
    submission_capture: str = (
        "Not supplied or recorded: submission-time sources and requested ref tip are unknown."
    )
    replay_archive: str = (
        "Not recorded: source and dependency bytes are not embedded; "
        "environment is report-process metadata."
    )


@dataclass(frozen=True)
class DiffInputReceipt(DataclassJsonReport):
    """Sources actually parsed, not files reread later. None means no diff scan ran.

    Signatures identify UTF-8 source text; they do not contain that text. Distribution
    versions describe the report process, not frozen dependency bytes or a replayable
    compiler session. Paths are the public API inputs, not an inferred CLI invocation.
    """

    invocation: DiffInvocation
    environment: ReportEnvironment
    analysis_roots: tuple[str, ...]
    head: DiffSourceInput | None
    base: DiffSourceInput | None
    project_declarations_identity: str | None
    capture_provenance: DiffCaptureProvenance = field(
        default_factory=DiffCaptureProvenance, init=False,
    )
