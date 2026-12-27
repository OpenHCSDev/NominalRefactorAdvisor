from __future__ import annotations
from nominal_refactor_advisor.detectors._base import DetectorConfig
import sys
from dataclasses import dataclass, field
from importlib.metadata import distributions
from nominal_refactor_advisor.child_search_path import ChildSearchPath
from nominal_refactor_advisor.heavy_run_messages import code_identity
from nominal_refactor_advisor.submission_inputs import DiffInvocation
from nominal_refactor_advisor.source_identity import PythonSourcePathPolicy
from nominal_refactor_advisor.submission_inputs import _DiscoveredDiffScope, SubmittedGitRef

@dataclass(frozen=True)
class DistributionReceipt:
    name: str
    version: str
    location: str

@dataclass(frozen=True)
class ReportEnvironment:
    executable: str
    prefix: str
    python_version: str
    implementation: str
    search_path: tuple[str, ...]
    distributions: tuple[DistributionReceipt, ...]
    nra_code_identity: str
    nra_package_directory: str

    @classmethod
    def capture(cls):
        return cls(executable=sys.executable, prefix=sys.prefix, python_version=sys.version, implementation=sys.implementation.name, search_path=tuple(sys.path), distributions=tuple(sorted((DistributionReceipt(item.name, item.version, str(item.locate_file(''))) for item in distributions()), key=lambda item: (item.name, item.version, item.location))), nra_code_identity=code_identity(), nra_package_directory=str(ChildSearchPath.package_directory()))

@dataclass(frozen=True)
class DiffModuleInput:
    file_path: str
    resolved_file_path: str
    module_name: str
    source_signature: str

@dataclass(frozen=True)
class DiffSourceInput:
    identity: str
    modules: tuple[DiffModuleInput, ...]

    @classmethod
    def captured(cls, modules, identity):
        return cls(identity, tuple(sorted((DiffModuleInput(module.file_path, module.resolved_file_path, module.module_name, module.source_signature) for module in modules), key=lambda item: (item.file_path, item.module_name))))

@dataclass(frozen=True)
class DiffCaptureProvenance:
    requested_git_ref: str = 'submitted_git_ref records the requested spelling, exact tip, HEAD and merge-base.'
    execution_fork_point: str = 'Report base_commit is the captured merge-base consumed by execution, not the requested ref tip.'
    execution_sources: str = 'Head and base identify sources parsed during execution; signatures do not contain source bytes.'
    submission_capture: str = 'Heavy CLI captures Git facts and consumer sources before enqueue; direct API captures Git facts at entry. The report does not embed the consumer corpus.'
    replay_archive: str = 'Not recorded: source and dependency bytes are not embedded; environment is report-process metadata.'


@dataclass(frozen=True)
class DiffInputReceipt(_DiscoveredDiffScope):
    invocation: DiffInvocation = field(kw_only=True)
    source_policy: PythonSourcePathPolicy = field(kw_only=True)
    untracked_paths: tuple[str, ...] = field(kw_only=True)
    analysis_roots: tuple[str, ...] = field(kw_only=True)
    config: DetectorConfig = field(kw_only=True)
    environment: ReportEnvironment = field(kw_only=True)
    submitted_git_ref: SubmittedGitRef = field(kw_only=True)
    head: DiffSourceInput | None
    base: DiffSourceInput | None
    project_declarations_identity: str | None
    capture_provenance: DiffCaptureProvenance = field(default_factory=DiffCaptureProvenance, init=False)
