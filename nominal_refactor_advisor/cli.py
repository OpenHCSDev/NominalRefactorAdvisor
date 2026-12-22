from __future__ import annotations
import argparse
import ast
import gc
import inspect
import json
import multiprocessing
import os
import shlex
import sys
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import Field, dataclass, field, fields, replace
from enum import Enum, StrEnum
from functools import cache, cached_property
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.agent_tasks import CHANGE, GATE, UNDERSTAND, render_sections
from nominal_refactor_advisor.amortization import IntrospectionSource
from nominal_refactor_advisor.analysis import AnalysisResultQuestion, CachedGraphDemand, CachedPathAnalysisRequest, CompactPathAnalysisResult, DetectorTypePartition, EvidenceLocalPartialDetectorSelection, ExactCacheHit, FastCacheQuestion, FastCacheReusePolicy, FastCachedPathAnalysisAuthority, HeldSemanticDescentGraph, NO_GRAPH_DEMAND, NO_HELD_GRAPH, PartialCacheReuse, PersistedAnalysisResult, ReusedCacheResult, SemanticDescentGraphAnalysisSource, SemanticDescentGraphCacheContext, SemanticDescentGraphHolding, SemanticDescentGraphQuestion, UnpersistedAnalysisResult, analyze_compact_roots_with_cache, analyze_lean_export, analyze_module_detector_types_with_cache, analyze_modules, analyze_modules_with_cache, default_detector_types_for_analysis, sort
from nominal_refactor_advisor.analysis_cache import AnalysisCacheIdentity, AnalysisCacheStatus, AnalysisCacheStorage, AnalysisExecutionPlanCacheIdentity, AnalysisFindingCache, AnalysisFindingSummaryCachePayload, Disabled, Hit, Miss
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, InvocationScope
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet, PythonModuleInputs, PythonSourcePathPolicy, SourceModule, flush_family_sqlite_stores, parse_python_module_roots, parse_python_modules, python_source_paths_for_roots, release_process_heap_pages, suspend_cyclic_gc
from nominal_refactor_advisor.heavy_run_client import heavy_run
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory, ParseCachePolicy, default_parse_cache_dir, maintain_default_cache
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.cli_diff_specs import CliArgumentSpec, DIFF_BASE_CLI_SPECS, DiffRequestInvocation
from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardReport, ArchitectureGuardRule, evaluate_architecture_guards
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.codemod_import_graph import SourceModuleImportGraph
from nominal_refactor_advisor.codemod_paths import SourcePathCandidateAuthority, SourcePathCandidateSet
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodPlanPreflightReport
from nominal_refactor_advisor.codemod_runtime import CodemodPlanDocument, CodemodPlanRoot, CodemodPlanSequence, CodemodPlanSequenceSimulation, CodemodSimulationReport, CodemodSourceSnapshot, FindingRecipeEvaluator, FindingRecipeFrontierBudget, FindingRecipePlan, FindingRecipePlanPreflight, FindingRecipePlanSimulation, FindingRecipeSynthesisReport, RefactorRecipe
from nominal_refactor_advisor.codemod_target_selectors import CodemodTargetSelector
from nominal_refactor_advisor.codemod_workflow import CodemodProjectedFindingReport, CodemodRefactorGoalReport, CodemodRefactorGoalRunner, CodemodRefactorTrajectoryBudget, CodemodSimulationFindingProjection, CodemodWorkflowScan
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.deadline import ScanDeadline, ScanDeadlineExceeded, enforce_scan_deadline
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.detectors._base import DetectorCacheGranularity, DetectorConfig, IssueDetector, SemanticMirrorIssueDetector, SsotAuthorityBoundaryDetector
from nominal_refactor_advisor.diff_base import ClassCompleteAuditReport, DiffBaseArgumentError, DiffBaseReport, _batch_fix_banner, _fix_line, codemod_detector_ids, finding_leverage_sort_key, run_class_zero_audit, run_diff_base_analysis, write_clean_diff_base_receipt
from nominal_refactor_advisor.diff_compression_gate import RepoCompressionDefaults, is_low_leverage_micro_finding, resolve_diff_base_policy
from nominal_refactor_advisor.economics import EconomicsProofReport, RefactorEvidenceEconomics, RepositoryChangeBudget, ScanEconomicsProof, TimedScan, build_economics_proof_report
from nominal_refactor_advisor.finding_counts import FindingPatternCount, FindingSummary
from nominal_refactor_advisor.finding_fix import FixAnchor, display_path, findings_matching_stable_id
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.git_changes import changed_python_paths
from nominal_refactor_advisor.heavy_run_messages import AnalysisInvocation, ExecutionOptions, NativeExecutionOptions, ParsedAnalysisInvocation
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.json_reports import DataclassJsonReport, JsonObject, JsonReport, JsonValue, SemanticRecord, json_report_cached_property, json_report_field, json_report_object, json_report_property
from nominal_refactor_advisor.lean_export import LeanExportError
from nominal_refactor_advisor.member_census import MemberAwarenessCensus, build_member_awareness_census
from nominal_refactor_advisor.models import NominalDeclarationIdentity, RefactorFinding, RefactorPlan, RequiredRelationIdentity
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.owner_picks import OwnerPicks
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.planner import RefactorExecutionPlanReport, build_refactor_execution_plan, build_refactor_plans
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.refactor_concepts import RefactorConcept
from nominal_refactor_advisor.refactor_frontier import RefactorPlanFrontier, build_refactor_search, fast_local_codemod_detector_ids
from nominal_refactor_advisor.refactor_search import ScoredMove, SearchBudget, SearchTurn
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeClassPlanReport, FindingRecipeSynthesizer, codemod_class_plan_from_findings
from nominal_refactor_advisor.resident_store import ExecutionArgv, ExecutionWorkingDirectory
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_descent import SemanticDescentGraph, SemanticDescentGraphPayloadReport, build_finding_backed_semantic_descent_graph
from nominal_refactor_advisor.source_index import AstTargetDigestFamily, AstTargetNodeIndex, IndexedSourceAuthority, build_lazy_source_index_artifacts, build_source_index
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
from nominal_refactor_advisor.type_checker_session import TypeCheckerTiming, TypeCheckerTimingLedger
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Iterable, Self, TypeAlias, cast
from nominal_refactor_advisor.class_families.declarative import declare_record
from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, field, fields
from typing import Generic, TypeVar, cast
from nominal_refactor_advisor.analysis import analyze_modules
from nominal_refactor_advisor.ast_tools import parse_python_modules
from nominal_refactor_advisor.detectors._base import DetectorConfig
from nominal_refactor_advisor.economics import ScanEconomicsProof
from nominal_refactor_advisor.finding_counts import FindingDetectorCount, FindingSummary
from nominal_refactor_advisor.planner import build_refactor_plans
from nominal_refactor_advisor.json_reports import SemanticRecord, DataclassJsonReport, json_report_field, json_report_property
import hashlib
from collections import defaultdict
from collections.abc import Iterable
from typing import ClassVar
from nominal_refactor_advisor.detectors._base import IssueDetector
from nominal_refactor_advisor.detectors._semantic_descent import SemanticMirrorWithoutDescentDetector
from nominal_refactor_advisor.json_reports import DataclassJsonReport, JsonReport, SemanticRecord, json_report_alias, json_report_field, json_report_property
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.semantic_descent import AuthorityClaimResolution, AuthorityDiscoveryRequired, FindingDescentCertificateAuthority, PresentationProjectionKind, RepositoryBackedDescentCertificateSelection, ResolvedDescentCertificate, SemanticAuthorityKind, SemanticDescentGraph, build_finding_backed_semantic_descent_graph
from nominal_refactor_advisor.taxonomy import CertificationLevel, ConfidenceLevel
from collections.abc import Callable, Iterable
from dataclasses import field
from enum import StrEnum
from functools import cache, cached_property
from typing import TypeAlias
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.models import FindingMetrics, RefactorFinding
from nominal_refactor_advisor.source_index import SourceIndex
from nominal_refactor_advisor.json_reports import SemanticRecord, DataclassJsonReport, json_report_property

_DEFAULT_CALIBRATION_SCAN_BUDGET_SECONDS = 20.0
ManifestT = TypeVar('ManifestT')
@dataclass(frozen=True)
class TypedManifestDecoder(Generic[ManifestT]):
    expected_types: tuple[type[object], ...]
    type_label: str
    projection: Callable[[object], ManifestT]
    reject_bool: bool = False
    allow_none: bool = False
    none_value: ManifestT | None = None
    validation_error: Callable[[ManifestT], str | None] = lambda value: None
    def __call__(self, value: object, context: str) -> ManifestT: return self.decode(value, context)
    def decode(self, value: object, context: str) -> ManifestT:
        if value is None and self.allow_none: return cast(ManifestT, self.none_value)
        if self.reject_bool and isinstance(value, bool): raise TypeError(f'{context} must be {self.type_label}')
        if not isinstance(value, self.expected_types): raise TypeError(f'{context} must be {self.type_label}')
        if (error := self.validation_error((result := self.projection(value)))): raise ValueError(f'{context} must be {error}')
        return result
MANIFEST_MAPPING = TypedManifestDecoder[Mapping[str, object]](expected_types=(Mapping,), type_label='an object', projection=lambda value: cast(Mapping[str, object], value))
MANIFEST_SEQUENCE = TypedManifestDecoder[tuple[object, ...]](expected_types=(list, tuple), type_label='a sequence', projection=lambda value: tuple(cast(Iterable[object], value)), allow_none=True, none_value=())
MANIFEST_STRING = TypedManifestDecoder[str](expected_types=(str,), type_label='a non-empty string', projection=lambda value: cast(str, value), validation_error=lambda value: None if value else 'a non-empty string')
MANIFEST_INT = TypedManifestDecoder[int](expected_types=(int,), type_label='an integer', projection=lambda value: cast(int, value), reject_bool=True)
MANIFEST_FLOAT = TypedManifestDecoder[float](expected_types=(int, float), type_label='a number', projection=float, reject_bool=True, validation_error=lambda value: None if value >= 0 else 'non-negative')
MANIFEST_BOOL = TypedManifestDecoder[bool](expected_types=(bool,), type_label='a boolean', projection=lambda value: cast(bool, value))
def _non_negative_int(value: object, context: str) -> int:
    if (number := MANIFEST_INT(value, context)) < 0: raise ValueError(f'{context} must be non-negative')
    return number
def _optional_non_negative_int(value: object | None, context: str) -> int | None: return None if value is None else _non_negative_int(value, context)
@dataclass(frozen=True)
class DetectorExpectation(SemanticRecord):
    detector_id: str
    min_count: int = 1
    max_count: int | None = None
    @classmethod
    def from_manifest(cls, value: object) -> DetectorExpectation:
        if isinstance(value, str): return cls(detector_id=value)
        row = MANIFEST_MAPPING(value, 'detector expectation')
        detector_id = MANIFEST_STRING(row.get('detector_id'), 'detector_id')
        min_count = _non_negative_int(row.get('min_count', 1), 'min_count')
        if (max_count := _optional_non_negative_int(row.get('max_count'), 'max_count')) is not None and max_count < min_count: raise ValueError('max_count must be greater than or equal to min_count')
        return cls(detector_id=detector_id, min_count=min_count, max_count=max_count)
    def underflow_reason(self, observed_count: int) -> str | None: return f'missing_detector:{self.detector_id}' if observed_count == 0 and self.min_count > 0 else f'under_min:{self.detector_id}:{observed_count}<{self.min_count}' if observed_count < self.min_count else None
    def overflow_reason(self, observed_count: int) -> str | None: return f'over_max:{self.detector_id}:{observed_count}>{self.max_count}' if self.max_count is not None and observed_count > self.max_count else None
def _manifest_path(value: object, context: str, manifest_dir: Path) -> str:
    if not (path := Path(MANIFEST_STRING(value, context))).is_absolute(): path = manifest_dir / path
    return str(path)
def _manifest_expected_detectors(value: object, context: str, _manifest_dir: Path) -> tuple[DetectorExpectation, ...]: return tuple((DetectorExpectation.from_manifest(item) for item in MANIFEST_SEQUENCE(value, context)))
def _manifest_forbidden_detectors(value: object, context: str, _manifest_dir: Path) -> tuple[str, ...]: return sorted_tuple((MANIFEST_STRING(item, f'{context} item') for item in MANIFEST_SEQUENCE(value, context)))
def _manifest_decoder(decoder: Callable[[object, str], ManifestT], *, context: str | None=None) -> dict[str, object]:
    metadata: dict[str, object] = {'manifest_decoder': lambda value, ctx, _manifest_dir: decoder(value, ctx)}
    if context is not None: metadata['manifest_context'] = context
    return metadata
@dataclass(frozen=True)
class CalibrationTarget(SemanticRecord):
    name: str = field(metadata=_manifest_decoder(MANIFEST_STRING, context="target.name"))
    path: str = field(metadata={'manifest_decoder': _manifest_path, 'manifest_context': 'target.path'})
    expected_detectors: tuple[DetectorExpectation, ...] = field(default_factory=tuple, metadata={'manifest_decoder': _manifest_expected_detectors})
    forbidden_detectors: tuple[str, ...] = field(default_factory=tuple, metadata={'manifest_decoder': _manifest_forbidden_detectors})
    max_production_findings: int | None = field(default=None, metadata=_manifest_decoder(_optional_non_negative_int))
    max_test_only_findings: int | None = field(default=None, metadata=_manifest_decoder(_optional_non_negative_int))
    require_payoff_guard: bool = field(default=True, metadata=_manifest_decoder(MANIFEST_BOOL))
    max_scan_seconds: float = field(default=_DEFAULT_CALIBRATION_SCAN_BUDGET_SECONDS, metadata=_manifest_decoder(MANIFEST_FLOAT))
    min_certified_description_length_savings: int = field(default=0, metadata=_manifest_decoder(_non_negative_int))
    min_backend_lower_bound_removable_loc: int = field(default=0, metadata=_manifest_decoder(_non_negative_int))
    @classmethod
    def from_manifest(
        cls,
        value: object,
        *,
        manifest_dir: Path,
    ) -> CalibrationTarget:
        row = MANIFEST_MAPPING(value, "calibration target")
        decoded: dict[str, object] = {}
        for target_field in fields(cls):
            decoder = cast(
                Callable[[object, str, Path], object],
                target_field.metadata["manifest_decoder"],
            )
            context = cast(
                str,
                target_field.metadata.get("manifest_context", target_field.name),
            )
            raw = (
                row.get(target_field.name, target_field.default)
                if target_field.default is not MISSING
                else row.get(target_field.name)
            )
            decoded[target_field.name] = decoder(raw, context, manifest_dir)
        return cls(**decoded)  # type: ignore[arg-type]
CalibrationManifest = declare_record('CalibrationManifest', [('targets', 'tuple[CalibrationTarget, ...]')], _bases=(SemanticRecord,), namespace={'from_file': classmethod(lambda cls, manifest_path: cls(targets=tuple((CalibrationTarget.from_manifest(item, manifest_dir=manifest_path.resolve().parent) for item in MANIFEST_SEQUENCE(MANIFEST_MAPPING(json.loads(manifest_path.read_text(encoding='utf-8')), 'calibration manifest').get('targets'), 'targets')))))})
@dataclass(frozen=True)
class CalibrationTargetResult(DataclassJsonReport):
    target: CalibrationTarget
    scan: ScanEconomicsProof
    finding_summary: FindingSummary = json_report_field(included=False, default_factory=FindingSummary.empty)
    unavailable_reason: str | None = None
    def detector_count(self, detector_id: str) -> int: return self.finding_summary.detector_count(detector_id)
    @json_report_property()
    def regression_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self.unavailable_reason is not None: reasons.append(f'target_unavailable:{self.target.name}')
        for expectation in self.target.expected_detectors:
            observed_count = self.detector_count(expectation.detector_id)
            reasons.extend((reason for reason in (expectation.underflow_reason(observed_count), expectation.overflow_reason(observed_count)) if reason is not None))
        reasons.extend((f'forbidden_detector:{detector_id}:{observed_count}' for detector_id in self.target.forbidden_detectors for observed_count in (self.detector_count(detector_id),) if observed_count))
        if not self.scan.scan_budget_passes: reasons.append(f'scan_budget:{self.scan.elapsed_seconds:.3f}>{self.scan.scan_budget_seconds:.3f}')
        if self.target.max_production_findings is not None and self.scan.production_finding_count > self.target.max_production_findings:
            reasons.append(f'production_finding_budget:{self.scan.production_finding_count}>{self.target.max_production_findings}')
        if self.target.max_test_only_findings is not None and self.scan.test_only_finding_count > self.target.max_test_only_findings:
            reasons.append(f'test_only_finding_budget:{self.scan.test_only_finding_count}>{self.target.max_test_only_findings}')
        if self.target.require_payoff_guard and (not self.scan.economics.evidence_guard_passes): reasons.append('payoff_guard')
        if self.scan.economics.certified_description_length_savings < self.target.min_certified_description_length_savings:
            reasons.append(f'semantic_savings:{self.scan.economics.certified_description_length_savings}<{self.target.min_certified_description_length_savings}')
        if self.scan.economics.backend_lower_bound_removable_loc < self.target.min_backend_lower_bound_removable_loc:
            reasons.append(f'backend_loc_savings:{self.scan.economics.backend_lower_bound_removable_loc}<{self.target.min_backend_lower_bound_removable_loc}')
        return tuple(reasons)
    @json_report_property()
    def passes(self) -> bool: return not self.regression_reasons
    @json_report_property()
    def detector_counts(self) -> tuple[FindingDetectorCount, ...]: return self.finding_summary.detector_counts
    def append_unavailable_reason(self, lines):
        if self.unavailable_reason is not None: lines.append(f'     unavailable: {self.unavailable_reason}')
CalibrationReport = declare_record('CalibrationReport', [('manifest_path', 'str'), ('target_results', 'tuple[CalibrationTargetResult, ...]')], _bases=(DataclassJsonReport,), namespace={'passes': json_report_property()(lambda self: all((target_result.passes for target_result in self.target_results))), 'regression_reasons': json_report_property()(lambda self: tuple((f'{target_result.target.name}:{reason}' for target_result in self.target_results for reason in target_result.regression_reasons)))})
def empty_calibration_scan_authority_target_result(target: CalibrationTarget, unavailable_reason: str) -> CalibrationTargetResult:
    return CalibrationTargetResult(target=target, scan=ScanEconomicsProof.from_findings_and_plans(label=target.name, path=Path(target.path), elapsed_seconds=0.0, scan_budget_seconds=target.max_scan_seconds, findings=(), plans=()), unavailable_reason=unavailable_reason)
def run_calibration_target(target: CalibrationTarget, *, config: DetectorConfig | None=None, cache_dir: Path | None=None, use_parse_cache: bool=True) -> CalibrationTargetResult:
    if not (path := Path(target.path)).exists(): return empty_calibration_scan_authority_target_result(target, f'path does not exist: {path}')
    started = perf_counter()
    findings = analyze_modules(parse_python_modules(path, cache_dir=cache_dir, use_parse_cache=use_parse_cache), config)
    return CalibrationTargetResult(target=target, scan=ScanEconomicsProof.from_findings_and_plans(label=target.name, path=path, elapsed_seconds=perf_counter() - started, scan_budget_seconds=target.max_scan_seconds, findings=findings, plans=build_refactor_plans(findings, path)), finding_summary=FindingSummary.from_findings(findings))
def run_calibration_manifest(manifest_path: Path, *, config: DetectorConfig | None=None, cache_dir: Path | None=None, use_parse_cache: bool=True) -> CalibrationReport:
    manifest = CalibrationManifest.from_file(manifest_path)
    detector_config = config or DetectorConfig()
    return CalibrationReport(manifest_path=str(manifest_path), target_results=tuple((run_calibration_target(target, config=detector_config, cache_dir=cache_dir, use_parse_cache=use_parse_cache) for target in manifest.targets)))
def format_calibration_markdown(report: CalibrationReport) -> str:
    lines = ['Calibration:', f"   - Overall: {('pass' if report.passes else 'fail')}"]
    if report.regression_reasons: lines.append('   - Regression reasons: ' + ', '.join(report.regression_reasons))
    for target_result in report.target_results:
        scan = target_result.scan
        economics = scan.economics
        counts = target_result.finding_summary.detector_counts_text()
        lines.append(f"   - {target_result.target.name}: {('pass' if target_result.passes else 'fail')}; {scan.finding_count} finding(s), {scan.production_finding_count} production, {scan.test_only_finding_count} test-only; {scan.elapsed_seconds:.3f}s/{scan.scan_budget_seconds:.3f}s")
        lines.append(f"     evidence: {('pass' if economics.evidence_guard_passes else 'fail')}; semantic savings {economics.certified_description_length_savings}; backend LOC {economics.backend_lower_bound_removable_loc}-{economics.backend_upper_bound_removable_loc}")
        if counts: lines.append(f'     detectors: {counts}')
        target_result.append_unavailable_reason(lines)
        if target_result.regression_reasons: lines.append('     target reasons: ' + ', '.join(target_result.regression_reasons))
    return '\n'.join(lines)

UNRESOLVED_AUTHORITY_CLAIM_DETECTOR_ID = 'unresolved_authority_claim'
def ssot_authority_findings(findings: tuple[RefactorFinding, ...]) -> tuple[RefactorFinding, ...]: return tuple((finding for finding in findings if finding.detector_id in IssueDetector.ssot_authority_detector_ids()))
@dataclass(frozen=True)
class DescentCertificateFindingAuthority(FindingDescentCertificateAuthority):
    def group_key_for_finding(self, finding: RefactorFinding) -> SemanticRefactorFindingGroupKey: return self.group_key_for_certificate(self.resolved_certificate_for_finding(finding))
    @staticmethod
    def group_key_for_certificate(resolved: ResolvedDescentCertificate) -> SemanticRefactorFindingGroupKey: return SemanticRefactorFindingGroupKey(authority_label=resolved.authority.name, descent_path=resolved.certificate.missing_derivation_path)
    def finding_groups(self, findings: tuple[RefactorFinding, ...]) -> tuple[tuple[RefactorFinding, ...], ...]:
        groups: dict[SemanticRefactorFindingGroupKey, list[RefactorFinding]] = defaultdict(list)
        for finding in findings: groups[self.group_key_for_finding(finding)].append(finding)
        return tuple((tuple(group) for group in groups.values()))
RepositoryBackedDescentAuthority = declare_record('RepositoryBackedDescentAuthority', [('repository_graph', 'SemanticDescentGraph')], _bases=(DescentCertificateFindingAuthority,), namespace={'_selection': lambda self, certificates: RepositoryBackedDescentCertificateSelection(graph=self.graph, certificates=certificates, repository_graph=self.repository_graph)})
FindingCoverage = declare_record('FindingCoverage', [('target_count', 'int'), ('finding_count', 'int', json_report_field(field_name='covered_finding_count'))], _bases=(DataclassJsonReport,))
SemanticRefactorFindingGroupKey = declare_record('SemanticRefactorFindingGroupKey', [('authority_label', 'str'), ('descent_path', 'str')])
@dataclass(frozen=True)
class SemanticRefactorBoundaryEvidence(SemanticRecord):
    group_key: SemanticRefactorFindingGroupKey = json_report_field(included=False)
    label: str
    authority_candidates: tuple[str, ...]
    detector_ids: tuple[str, ...]
    finding_ids: tuple[str, ...]
    finding_coverage: FindingCoverage = json_report_field(flattened=True)
    certificate_count: int
    matched_fact_count: int
    authority_kinds: tuple[SemanticAuthorityKind, ...]
    projection_kinds: tuple[PresentationProjectionKind, ...]
    authority_claims: tuple[AuthorityClaimResolution, ...]
    evidence_symbols: tuple[str, ...]
    evidence_locations: tuple[SourceLocation, ...] = json_report_field(included=False, default=())
    @classmethod
    def from_ssot_finding_group(cls, findings: tuple[RefactorFinding, ...], *, certificate_authority: DescentCertificateFindingAuthority) -> SemanticRefactorBoundaryEvidence:
        certificate_selection = certificate_authority.resolved_selection_for_findings(findings)
        authority_candidates = certificate_selection.authority_names
        evidence_symbols = _unique_strings((location.symbol for finding in findings for location in finding.evidence))
        evidence_locations = tuple(dict.fromkeys((location for finding in findings for location in finding.evidence)))
        detector_ids = _unique_strings((finding.detector_id for finding in findings))
        group_key = certificate_authority.group_key_for_certificate(certificate_selection.certificates[0])
        label = findings[0].title
        if len(findings) > 1: label = f'{label} ({len(findings)} raw signals)'
        if len(authority_candidates) == 1: label = f'{authority_candidates[0]} semantic descent boundary'
        return cls(group_key=group_key, label=label, authority_candidates=authority_candidates, detector_ids=detector_ids, finding_ids=tuple((finding.stable_id for finding in findings)), finding_coverage=FindingCoverage(target_count=max(1, len(evidence_symbols)), finding_count=len(findings)), certificate_count=len(certificate_selection.certificates), matched_fact_count=certificate_selection.matched_fact_count, authority_kinds=certificate_selection.authority_kinds, projection_kinds=certificate_selection.projection_kinds, authority_claims=certificate_selection.authority_claims, evidence_symbols=evidence_symbols, evidence_locations=evidence_locations)
    @json_report_property()
    def stable_id(self) -> str: return hashlib.blake2s('|'.join((self.primary_detector_id, self.group_key.authority_label, self.group_key.descent_path, *self.detector_ids, *self.finding_ids)).encode('utf-8'), digest_size=5).hexdigest()
    @json_report_property(field_name='detector_id')
    def primary_detector_id(self) -> str:
        if (detector_id := SemanticMirrorWithoutDescentDetector.effective_detector_id()) is None: raise TypeError('SemanticMirrorWithoutDescentDetector has no detector id')
        return detector_id
    @json_report_property()
    def summary(self) -> str: return f"`{self.group_key.authority_label}` has {self.finding_coverage.finding_count} raw mirror signal(s) from {', '.join(self.detector_ids)}; missing derivation path: {self.group_key.descent_path}."
    @json_report_property(field_name='relation_context')
    def relation_context(self) -> str: return self.group_key.descent_path
    @json_report_property(field_name='authority_candidate')
    def authority_candidate(self) -> str: return self.group_key.authority_label
    @json_report_property(field_name='authority_discovery_required')
    def discovery_required(self) -> bool: return any((not claim.is_actionable for claim in self.authority_claims))
synthetic_file_path: str = '<semantic-refactor-gate>'
def findings_for_boundary_evidence(boundary_evidence: tuple[SemanticRefactorBoundaryEvidence, ...]) -> tuple[RefactorFinding, ...]: return tuple((finding_for_resolution(item, resolution) for item in boundary_evidence for resolution in item.authority_claims if not resolution.is_actionable))
def finding_for_resolution(item: SemanticRefactorBoundaryEvidence, resolution: AuthorityClaimResolution) -> RefactorFinding:
    discovery = discovery_for_resolution(resolution)
    return RefactorFinding(pattern_id=PatternId.AUTHORITATIVE_SCHEMA, title='Authority discovery required', why='Unknown authority is acceptable, but fabricated authority is not. A refactor gate evidence group that names an authority must carry a unique proof path or explicitly ask for discovery.', capability_gap='resolved AuthorityClaim with source/graph proof edge, or an explicit DeclareAuthority operation', relation_context='semantic refactor gate encountered an authority claim without a unique source-backed proof path', confidence=ConfidenceLevel.HIGH, certification=CertificationLevel.CERTIFIED, detector_id=UNRESOLVED_AUTHORITY_CLAIM_DETECTOR_ID, summary=f'You claimed `{resolution.claim.claimed_symbol}`, but NRA found {discovery.candidate_count} candidate authority proof path(s) after searching {discovery.searched_symbols}: {discovery.reason}.', evidence=evidence_for_resolution(item, resolution))
def discovery_for_resolution(resolution: AuthorityClaimResolution) -> AuthorityDiscoveryRequired:
    if resolution.discovery_required is None: raise ValueError('non-actionable authority claim resolution must carry AuthorityDiscoveryRequired evidence')
    return resolution.discovery_required
def evidence_for_resolution(item: SemanticRefactorBoundaryEvidence, resolution: AuthorityClaimResolution) -> tuple[SourceLocation, ...]:
    return proof_evidence if (proof_evidence := tuple((SourceLocation(edge.file_path, edge.line, edge.symbol) for edge in resolution.proof_edges if edge.file_path))) else item.evidence_locations[:6] if item.evidence_locations else (SourceLocation(synthetic_file_path, 0, resolution.claim.claimed_symbol),)
@dataclass(frozen=True)
class SemanticRefactorGateReport(SemanticRecord):
    policy: ClassVar[str] = 'authority_boundary_proof'
    raw_findings_default: ClassVar[str] = 'suppressed_when_active'
    boundary_evidence: tuple[SemanticRefactorBoundaryEvidence, ...]
    authority_discovery_findings: tuple[RefactorFinding, ...]
    @json_report_property()
    def active(self) -> bool: return bool(self.boundary_evidence)
    @json_report_property()
    def ssot_authority_finding_count(self) -> int: return sum((item.finding_coverage.finding_count for item in self.boundary_evidence))
    @classmethod
    def from_certificate_authority(cls, ssot_findings: tuple[RefactorFinding, ...], authority: DescentCertificateFindingAuthority) -> SemanticRefactorGateReport:
        return cls(boundary_evidence=(boundary_evidence := cls._boundary_evidence(ssot_findings, authority)), authority_discovery_findings=findings_for_boundary_evidence(boundary_evidence))
    @classmethod
    def from_findings(cls, findings: tuple[RefactorFinding, ...]=()) -> SemanticRefactorGateReport: return cls.from_certificate_authority((ssot_findings := ssot_authority_findings(findings)), DescentCertificateFindingAuthority(build_finding_backed_semantic_descent_graph(ssot_findings)))
    @classmethod
    def from_repository_graph(cls, findings: tuple[RefactorFinding, ...], repository_graph: SemanticDescentGraph) -> SemanticRefactorGateReport:
        return cls.from_certificate_authority((ssot_findings := ssot_authority_findings(findings)), RepositoryBackedDescentAuthority(graph=build_finding_backed_semantic_descent_graph(ssot_findings), repository_graph=repository_graph))
    @classmethod
    def inactive(cls) -> SemanticRefactorGateReport: return cls(boundary_evidence=(), authority_discovery_findings=())
    report_policy = json_report_alias('policy', field_name='policy')
    report_raw_findings_default = json_report_alias('raw_findings_default', field_name='raw_findings_default')
    @staticmethod
    def _boundary_evidence(ssot_findings: tuple[RefactorFinding, ...], certificate_authority: DescentCertificateFindingAuthority) -> tuple[SemanticRefactorBoundaryEvidence, ...]:
        return tuple(sorted((SemanticRefactorBoundaryEvidence.from_ssot_finding_group(group, certificate_authority=certificate_authority) for group in certificate_authority.finding_groups(ssot_findings)), key=lambda item: (item.group_key.authority_label, item.group_key.descent_path, item.finding_ids)))
    @property
    def finding_reports(self) -> tuple[JsonReport, ...]: return (*self.boundary_evidence, *self.authority_discovery_findings)
    @property
    def count_line(self) -> str: return f'   - Gate counts: {len(self.boundary_evidence)} graph-backed boundary group(s); {len(self.authority_discovery_findings)} requiring authority discovery.'
    def markdown(self) -> str: return '\n'.join(self.markdown_lines())
    def markdown_lines(self) -> tuple[str, ...]:
        return () if not self.active else (*('Semantic refactor gate:', '   - Status: ACTIVE. Raw findings are supporting evidence only.', '   - Application gate: each touched projection requires a proved descent from its load-bearing authority.', '   - Ownership rule: own shared state on a base, subclass, or mixin (hoist-base, adopt-mixin, bind-leading-arg) rather than threading `= None` parameters or pass-through wrappers.', '   - A boundary evidence group is not an application order or a trajectory recommendation.', self.count_line, *self._evidence_context_lines()), *self._boundary_evidence_lines(), *self._authority_discovery_lines(), *('   - Raw findings: suppressed by default under this gate; use --raw-findings to inspect the evidence supporting these groups.',))
    def _evidence_context_lines(self) -> tuple[str, ...]:
        lines = []
        if self.ssot_authority_finding_count: lines.append(f'   - SSOT-critical signals: {self.ssot_authority_finding_count}.')
        if self.ssot_authority_finding_count: lines.append('   - Boundary groups come only from the semantic-descent graph; structural-overlap evidence does not order these groups.')
        return tuple(lines)
    def _boundary_evidence_lines(self) -> tuple[str, ...]:
        if not self.boundary_evidence: return ()
        lines = ['   - Boundary evidence groups:']
        for item in self.boundary_evidence[:5]:
            lines.append(f'     - {item.label}')
            lines.append(f'        authority candidate: {item.group_key.authority_label}')
            lines.append(f'        missing descent: {item.group_key.descent_path}')
            if item.certificate_count: lines.append(f'        descent certificates: {item.certificate_count}, matched facts: {item.matched_fact_count}')
        return tuple(lines)
    def _authority_discovery_lines(self) -> tuple[str, ...]:
        if not self.authority_discovery_findings: return ()
        lines = ['   - Authority discovery required:']
        lines.extend((f'     {index}. {finding.summary}' for index, finding in enumerate(self.authority_discovery_findings[:5], start=1)))
        return tuple(lines)
def _unique_strings(values: Iterable[str]) -> tuple[str, ...]: return tuple(dict.fromkeys(values))

MetricCoordinateProjection: TypeAlias = Callable[[FindingMetrics], tuple[str, ...]]
class MetricStructuralOverlapAxis(AttributedStrEnum):
    CLASS_FAMILY = ('class-family', lambda metrics: metrics.plan_class_names)
    FIELD_FAMILY = ('field-family', lambda metrics: metrics.plan_field_names)
    IDENTITY_FIELD_FAMILY = ('identity-field-family', lambda metrics: metrics.plan_identity_field_names)
    CLASS_KEY_FAMILY = ('class-key-family', lambda metrics: metrics.plan_class_key_pairs)
    MAPPING = ('mapping', lambda metrics: _optional_coordinate(metrics.plan_mapping_name))
    SOURCE_AUTHORITY = ('source-authority', lambda metrics: _optional_coordinate(metrics.plan_source_name))
    DISPATCH_AXIS = ('dispatch-axis', lambda metrics: _optional_coordinate(metrics.plan_dispatch_axis))
    DISPATCH_CASE_FAMILY = ('dispatch-case-family', lambda metrics: (metrics.plan_dispatch_axis, *metrics.plan_literal_cases) if metrics.plan_dispatch_axis and metrics.plan_literal_cases else ())
    _coordinate_projection: MetricCoordinateProjection
    def coordinate_values(self, metrics: FindingMetrics) -> tuple[str, ...]: return self._coordinate_projection(metrics)
class SourceStructuralOverlapAxis(StrEnum):
    AST_TARGET = 'ast-target'
StructuralOverlapAxis: TypeAlias = MetricStructuralOverlapAxis | SourceStructuralOverlapAxis
class StructuralOverlapActionability(StrEnum):
    EVIDENCE_ONLY = 'structural_evidence_only'
def _optional_coordinate(value: str | None) -> tuple[str, ...]: return (value,) if value else ()
StructuralOverlapReportLimits = declare_record('StructuralOverlapReportLimits', [('maximum_group_count', 'int', 25), ('minimum_finding_count', 'int', 2)], _bases=(SemanticRecord,))
StructuralOverlapKey = declare_record('StructuralOverlapKey', [('axis', 'StructuralOverlapAxis'), ('value', 'str'), ('label', 'str')], _bases=(SemanticRecord,))
StructuralOverlapGroup = declare_record('StructuralOverlapGroup', [('key', 'StructuralOverlapKey'), ('covered_finding_ids', 'tuple[str, ...]'), ('detector_ids', 'tuple[str, ...]'), ('pattern_ids', 'tuple[int, ...]'), ('confidence_levels', 'tuple[str, ...]'), ('certification_levels', 'tuple[str, ...]'), ('file_paths', 'tuple[str, ...]'), ('symbols', 'tuple[str, ...]'), ('evidence_count', 'int')], _bases=(DataclassJsonReport,), namespace={'finding_count': json_report_property()(lambda self: len(self.covered_finding_ids)), 'detector_count': json_report_property()(lambda self: len(self.detector_ids)), 'file_count': json_report_property()(lambda self: len(self.file_paths))})
StructuralOverlapReport = declare_record('StructuralOverlapReport', [('groups', 'tuple[StructuralOverlapGroup, ...]'), ('limits', 'StructuralOverlapReportLimits', field(default_factory=StructuralOverlapReportLimits)), ('observed_key_count', 'int', 0), ('actionability', 'StructuralOverlapActionability', StructuralOverlapActionability.EVIDENCE_ONLY)], _bases=(DataclassJsonReport,), namespace={'group_count': json_report_property()(lambda self: len(self.groups))})
@dataclass(frozen=True)
class StructuralOverlapRequest:
    findings: tuple[RefactorFinding, ...]
    source_index: SourceIndex
    limits: StructuralOverlapReportLimits = field(default_factory=StructuralOverlapReportLimits)
    def report(self) -> StructuralOverlapReport: return StructuralOverlapReport(groups=self._groups[:self.limits.maximum_group_count], limits=self.limits, observed_key_count=len(self._finding_ids_by_key))
    @cached_property
    def _findings_by_id(self) -> dict[str, RefactorFinding]: return UniqueIdentityIndexAuthority.declarations_by_handle(self.findings, lambda finding: finding.stable_id)
    @cached_property
    def _keys_by_finding_id(self) -> dict[str, tuple[StructuralOverlapKey, ...]]: return {finding.stable_id: self._keys_for_finding(finding) for finding in self.findings}
    @cached_property
    def _finding_ids_by_key(self) -> dict[StructuralOverlapKey, frozenset[str]]:
        grouped: dict[StructuralOverlapKey, set[str]] = {}
        for finding in self.findings:
            finding_id = finding.stable_id
            for key in self._keys_by_finding_id[finding_id]: grouped.setdefault(key, set()).add(finding_id)
        return {key: frozenset(finding_ids) for key, finding_ids in grouped.items()}
    @cached_property
    def _groups(self) -> tuple[StructuralOverlapGroup, ...]:
        minimum_finding_count = max(self.limits.minimum_finding_count, 1)
        return tuple(sorted((self._group(key, tuple((self._findings_by_id[finding_id] for finding_id in sorted(indexed_finding_ids)))) for key, indexed_finding_ids in self._finding_ids_by_key.items() if len(indexed_finding_ids) >= minimum_finding_count), key=lambda item: (item.key.axis.value, item.key.value)))
    def _keys_for_finding(self, finding: RefactorFinding) -> tuple[StructuralOverlapKey, ...]:
        return tuple(sorted(set([*self._metric_keys(finding), *tuple((StructuralOverlapKey(axis=SourceStructuralOverlapAxis.AST_TARGET, value=target.target_id, label=target.label) for target in self.source_index.source_target_keys_for_finding(finding)))]), key=lambda item: (item.axis.value, item.value)))
    @staticmethod
    def _metric_keys(finding: RefactorFinding) -> tuple[StructuralOverlapKey, ...]:
        keys = []
        for axis in MetricStructuralOverlapAxis:
            if (values := axis.coordinate_values(finding.metrics)):
                value = '|'.join(values)
                keys.append(StructuralOverlapKey(axis=axis, value=value, label=value))
        return tuple(keys)
    @staticmethod
    def _group(key: StructuralOverlapKey, findings: tuple[RefactorFinding, ...]) -> StructuralOverlapGroup:
        evidence = tuple((source_location for finding in findings for source_location in finding.evidence))
        return StructuralOverlapGroup(key=key, covered_finding_ids=tuple((finding.stable_id for finding in findings)), detector_ids=tuple(sorted({finding.detector_id for finding in findings})), pattern_ids=tuple(sorted({finding.pattern_id.value for finding in findings})), confidence_levels=tuple(sorted({finding.confidence.value for finding in findings})), certification_levels=tuple(sorted({finding.certification.value for finding in findings})), file_paths=tuple(sorted({source_location.file_path for source_location in evidence})), symbols=tuple(sorted({source_location.symbol for source_location in evidence})), evidence_count=len({(source_location.file_path, source_location.line, source_location.symbol) for source_location in evidence}))
def build_structural_overlap_report(findings: Iterable[RefactorFinding], source_index: SourceIndex, *, limits: StructuralOverlapReportLimits | None=None) -> StructuralOverlapReport: return StructuralOverlapRequest(findings=tuple(findings), source_index=source_index, limits=limits or StructuralOverlapReportLimits()).report()

class DetectorContributionRole(AttributedStrEnum):
    REQUIRED_RELATION_OBSERVATION = ('required_relation_observation', IssueDetector, 'Executes one declaration-owned required-relation observation.')
    AUTHORITY_BOUNDARY_EVIDENCE = ('authority_boundary_evidence', SsotAuthorityBoundaryDetector, 'Requires projection evidence at an SSOT boundary; authority may remain unknown.')
    SEMANTIC_MIRROR_EVIDENCE = ('semantic_mirror_evidence', SemanticMirrorIssueDetector, 'Identifies a semantic mirror while preserving unknown authority.')
    RECIPE_EVALUATION_CAPABILITY = ('recipe_evaluation_capability', FindingRecipeEvaluator, 'Can prove or reject a finding-backed recipe from current evidence.')
    RECIPE_SYNTHESIS_CAPABILITY = ('recipe_synthesis_capability', FindingRecipeSynthesizer, 'Can produce an executable recipe after runtime proof succeeds; membership alone is not success evidence.')
    _contract_type: type[ABC]
    _description: str
    contract_type = AliasProperty('_contract_type')
    description = AliasProperty('_description')
    def applies_to(self, detector_type: type[IssueDetector]) -> bool: return issubclass(detector_type, self.contract_type)
    def evidence_for(self, detector_type: type[IssueDetector]) -> DetectorContributionEvidence | None:
        if not self.applies_to(detector_type): return None
        abstract_member_names = self.contract_type.__abstractmethods__
        return DetectorContributionEvidence(role=self, contract=NominalDeclarationIdentity.from_declaration(self.contract_type), mro_resolution_path=tuple((NominalDeclarationIdentity.from_declaration(candidate) for candidate in detector_type.__mro__[:detector_type.__mro__.index(self.contract_type) + 1])), member_evidence=tuple((NominalContractMemberEvidence.from_mro(detector_type, self.contract_type, member_name) for member_name in sorted(abstract_member_names))))
@dataclass(frozen=True)
class NominalContractMemberEvidence(DataclassJsonReport):
    member_name: str
    requirement: NominalDeclarationIdentity
    implementation: NominalDeclarationIdentity
    implementation_source: SourceLocation
    @classmethod
    def from_mro(cls, declaration_type: type[ABC], requirement_type: type[ABC], member_name: str) -> NominalContractMemberEvidence:
        if requirement_type not in declaration_type.__mro__ or member_name not in requirement_type.__abstractmethods__:
            raise TypeError(f'{member_name!r} is not a nominal contract obligation of {declaration_type.__qualname__} through {requirement_type.__qualname__}')
        implementation_type = next((candidate for candidate in declaration_type.__mro__ if member_name in vars(candidate)))
        if member_name in declaration_type.__abstractmethods__: raise TypeError(f'{declaration_type.__qualname__} does not fulfill abstract member {member_name!r} through its MRO')
        return cls(member_name=member_name, requirement=NominalDeclarationIdentity.from_declaration(requirement_type), implementation=NominalDeclarationIdentity.from_declaration(implementation_type), implementation_source=_declaration_member_source(implementation_type, member_name))
@cache
def _declaration_member_source(declaration_type: type[ABC], member_name: str) -> SourceLocation:
    if isinstance((member := vars(declaration_type)[member_name]), (classmethod, staticmethod)): member = member.__func__
    if (source_path := inspect.getsourcefile(member)) is None: raise TypeError(f'Cannot recover source for {declaration_type.__qualname__}.{member_name}')
    _source_lines, first_line = inspect.getsourcelines(member)
    return SourceLocation(source_path, first_line, f'{declaration_type.__qualname__}.{member_name}')
DetectorContributionEvidence = declare_record('DetectorContributionEvidence', [('role', 'DetectorContributionRole'), ('contract', 'NominalDeclarationIdentity'), ('mro_resolution_path', 'tuple[NominalDeclarationIdentity, ...]'), ('member_evidence', 'tuple[NominalContractMemberEvidence, ...]')], _bases=(DataclassJsonReport,))
DetectorContributionSummary = declare_record('DetectorContributionSummary', [('role', 'DetectorContributionRole'), ('description', 'str'), ('contract', 'NominalDeclarationIdentity'), ('detector_count', 'int')], _bases=(DataclassJsonReport,))
@dataclass(frozen=True)
class DetectorRefactorCapability(DataclassJsonReport):
    detector_type: type[IssueDetector] = json_report_field(included=False)
    @json_report_property()
    def detector(self) -> NominalDeclarationIdentity: return NominalDeclarationIdentity.from_declaration(self.detector_type)
    @json_report_property()
    def detector_id(self) -> str:
        if (detector_id := self.detector_type.effective_detector_id()) is None: raise TypeError(f'{self.detector_type.__name__} is not a concrete detector declaration')
        return detector_id
    @json_report_property()
    def required_relation(self) -> RequiredRelationIdentity: return self.detector_type.required_relation_declaration_type().required_relation_identity()
    @json_report_property()
    def required_relation_source(self) -> SourceLocation: return self.detector_type.required_relation_source()
    @json_report_cached_property()
    def contributions(self) -> tuple[DetectorContributionEvidence, ...]: return tuple((evidence for role in DetectorContributionRole for evidence in (role.evidence_for(self.detector_type),) if evidence is not None))
    def contribution_for(self, role: DetectorContributionRole) -> DetectorContributionEvidence | None: return next((contribution for contribution in self.contributions if contribution.role is role), None)
    @json_report_property(omit_none=True)
    def recipe_synthesis_concept(self) -> NominalDeclarationIdentity | None: return None if not DetectorContributionRole.RECIPE_SYNTHESIS_CAPABILITY.applies_to(self.detector_type) else NominalDeclarationIdentity.from_declaration(RefactorConcept.leaf_concept_for_declaration(self.detector_type))
DetectorRefactorCapabilityReport = declare_record('DetectorRefactorCapabilityReport', [('capabilities', 'tuple[DetectorRefactorCapability, ...]')], _bases=(DataclassJsonReport,), namespace={'from_registered_detectors': classmethod(lambda cls: cls(tuple((DetectorRefactorCapability(detector_type) for detector_type in IssueDetector.registered_detector_types())))), 'contribution_count': lambda self, role: sum((capability.contribution_for(role) is not None for capability in self.capabilities)), 'contribution_summary': json_report_cached_property()(lambda self: tuple((DetectorContributionSummary(role=role, description=role.description, contract=NominalDeclarationIdentity.from_declaration(role.contract_type), detector_count=self.contribution_count(role)) for role in DetectorContributionRole)))})
def finding_recipe_plan_summary_recipe_line(recipe: RefactorRecipe) -> str:
    targets: dict[str, list[str]] = {}
    for operation in recipe.operations:
        for target in operation.referenced_source_targets():
            names = targets.setdefault(target.file_path or '', [])
            if target.qualname and target.qualname not in names: names.append(target.qualname)
    return f"""  {'; '.join((f"{display_path(path)} ({', '.join(names)})" if names else display_path(path) for path, names in targets.items() if path)) or recipe.recipe_id}: {recipe.reason or next((operation.rationale for operation in recipe.operations if operation.rationale), recipe.recipe_id)}"""
def finding_recipe_plan_summary_capped(lines: Iterable[str], count: int, limit: int, noun: str) -> tuple[str, ...]:
    shown = tuple(lines)
    return shown if count <= limit else (*shown, f'  ... and {count - limit} more {noun} (see the JSON)')
def finding_recipe_plan_summary_lines(plan: FindingRecipePlan, apply_command: str, applying: bool, record_limit: int) -> tuple[str, ...]:
    report = plan.report
    recipes = plan.document.recipes
    prompts = tuple((prompt for record in report.records if (prompt := record.need_prompt)))
    changes = ('Would change:' if not applying else 'Changing:', *finding_recipe_plan_summary_capped((finding_recipe_plan_summary_recipe_line(recipe) for recipe in recipes[:record_limit]), len(recipes), record_limit, 'recipe(s)')) if recipes else ('Would change: nothing yet; every finding below still needs input.',)
    needs = ('Needs from you:', *finding_recipe_plan_summary_capped((line for prompt in prompts[:record_limit] for line in prompt.lines()), len(prompts), record_limit, 'finding(s)')) if prompts else ('Needs from you: nothing.',)
    histogram = plan.report.refusal_histogram
    refusals: tuple[str, ...] = ()
    if histogram:
        refusals = ('Top refusal buckets (by lost LOC):', *finding_recipe_plan_summary_capped((f"  - [~{bucket.lost_loc} LOC | {bucket.count} finding(s) | {', '.join(bucket.detectors)}] {bucket.reason_pattern}" for bucket in histogram[:8]), len(histogram), 8, 'refusal bucket(s)'))
    return (f'Plan: {report.candidate_count} ready, {report.rejected_count} need input, {report.unsupported_count} need NRA, of {len(report.records)} finding(s).', *changes, *needs, *refusals, 'Applying now.' if applying else f'Cannot apply yet: {plan.application_block_reason}.' if plan.application_blocked else f'Apply: {apply_command}' if recipes else 'Apply: nothing to apply until the needs above are met.')
def finding_recipe_plan_summary_render(plan: FindingRecipePlan, apply_command: str, applying: bool, record_limit: int) -> str: return '\n'.join((*finding_recipe_plan_summary_lines(plan, apply_command, applying, record_limit), '--- plan JSON follows (pass --json for the JSON alone) ---'))
@dataclass(frozen=True)
class CodemodSourceContext(IndexedSourceAuthority):
    class_family_index: ClassFamilyIndex
    imported_modules_by_module: Mapping[str, frozenset[str]]
    @classmethod
    def from_modules(cls, modules: ParsedModuleSet, findings: Iterable[RefactorFinding]=()) -> CodemodSourceContext:
        module_tuple = modules.modules
        return cls(source_index=build_lazy_source_index_artifacts(module_tuple, tuple(findings)).source_index, sources_by_file_path={module.file_path: module.source for module in module_tuple}, class_family_index=modules.fact(ClassFamilyIndex), imported_modules_by_module=SourceModuleImportGraph.of_modules(module_tuple).import_edges_by_module)
    @property
    def module_import_graph(self) -> SourceModuleImportGraph: return SourceModuleImportGraph(source_index=self.source_index, imported_modules_by_module=self.imported_modules_by_module)
    def snapshot_for_findings(self, findings: Iterable[RefactorFinding], *, preloaded_modules: Sequence[ParsedModule]=(), collected_family_cache_dir: Path | None=None) -> CodemodSourceSnapshot:
        preloaded_by_path = {module.file_path: module for module in preloaded_modules if module.file_path in self.sources_by_file_path}
        effective_cache_dir = collected_family_cache_dir
        finding_paths = self.source_paths_for_findings(findings)
        missing_paths = tuple((file_path for file_path in finding_paths if file_path not in preloaded_by_path))
        parsed_missing = {module.file_path: module for module in self._parsed_modules_for_paths(missing_paths, collected_family_cache_dir=effective_cache_dir)} if missing_paths else {}
        module_tuple = tuple((preloaded_by_path[file_path] if file_path in preloaded_by_path else parsed_missing[file_path] for file_path in finding_paths))
        node_cache = {file_path: module.module for file_path, module in preloaded_by_path.items()}
        for module in module_tuple: node_cache.setdefault(module.file_path, module.module)
        snapshot = CodemodSourceSnapshot(source_index=self.source_index, sources_by_file_path=dict(self.sources_by_file_path), class_family_index=self.class_family_index, module_node_cache=node_cache, ast_target_node_cache=AstTargetNodeIndex.from_modules(self.source_index, module_tuple).nodes_by_target_id, module_import_graph_cache=self.module_import_graph, collected_family_cache_dir=effective_cache_dir, ast_target_node_cache_is_partial=len(module_tuple) < len(self.sources_by_file_path))
        if preloaded_by_path: snapshot._parsed_modules_by_file_path.update(preloaded_by_path)
        for module in module_tuple: snapshot._parsed_modules_by_file_path.setdefault(module.file_path, module)
        return snapshot
    def _parsed_modules_for_paths(self, file_paths: Sequence[str], *, collected_family_cache_dir: Path | None=None) -> tuple[ParsedModule, ...]:
        return source_module_batch_parser_parsed_modules(tuple((SourceModule.from_path_identity(self.source_index.module_path_authority.identity_for_path(Path(file_path)), self.sources_by_file_path[file_path], family_cache_dir=collected_family_cache_dir) for file_path in file_paths)))
    def source_paths_for_findings(self, findings: Iterable[RefactorFinding]) -> tuple[str, ...]:
        source_paths: set[str] = set()
        finding_ids: list[str] = []
        for finding in findings:
            finding_ids.append(finding.stable_id)
            source_paths.update((evidence.file_path for evidence in finding.evidence if evidence.file_path in self.sources_by_file_path))
        source_paths.update((self.source_index.target_by_id[target_id].file_path for target_id in self.source_index.target_ids_for_finding_ids(finding_ids) if target_id in self.source_index.target_by_id))
        return tuple(sorted(source_paths))
    def covers_identity(self, identity: AnalysisCacheIdentity) -> bool: return not identity.source_files or bool(self.sources_by_file_path)
CodemodSourceContextCacheSchema = declare_record('CodemodSourceContextCacheSchema', [('version', 'int', 2)])
codemod_source_context_cache_schema = CodemodSourceContextCacheSchema()
CodemodSourceContextCacheEntry = declare_record('CodemodSourceContextCacheEntry', [('identity', 'AnalysisCacheIdentity'), ('schema', 'CodemodSourceContextCacheSchema'), ('context', 'CodemodSourceContext')], namespace={'current': classmethod(lambda cls, identity, context: cls(identity, codemod_source_context_cache_schema, context)), 'context_for': lambda self, identity: self.context if self.identity == identity and self.schema == codemod_source_context_cache_schema and self.context.covers_identity(identity) else None})
CodemodSourceContextCacheLookup = declare_record('CodemodSourceContextCacheLookup', [('status', 'type[AnalysisCacheStatus]'), ('context', 'CodemodSourceContext | None', None)])
def source_module_batch_parser_parsed_modules(source_modules: tuple[SourceModule, ...]) -> tuple[ParsedModule, ...]:
    with suspend_cyclic_gc(): return tuple((module.parse() for module in source_modules))
ScanTiming = declare_record('ScanTiming', [('parse_seconds', 'float', 0.0), ('analysis_seconds', 'float', 0.0), ('planning_seconds', 'float', 0.0), ('source_index_seconds', 'float', 0.0), ('analysis_cache_status', 'type[AnalysisCacheStatus] | None', None), ('type_checker', 'TypeCheckerTiming', TypeCheckerTiming())], _bases=(DataclassJsonReport,), namespace={'total_seconds': json_report_property()(lambda self: round(self.parse_seconds + self.analysis_seconds + self.planning_seconds + self.source_index_seconds, 3))})
ScanBranchPrediction = declare_record('ScanBranchPrediction', [('module_count', 'int'), ('estimated_repository_seconds', 'float'), ('source_file_count', 'int'), ('ast_target_count', 'int'), ('evidence_count', 'int')], _bases=(TimedScan, SemanticRecord), kw_only=True)
ScanPredictionReport = declare_record('ScanPredictionReport', [('compare_ref', 'str'), ('changed_python_paths', 'tuple[str, ...]'), ('total_module_count', 'int'), ('branches', 'tuple[ScanBranchPrediction, ...]')], _bases=(SemanticRecord,))
def modules_paths_authority_changed_absolute_paths(root: Path, paths: Iterable[str]) -> frozenset[Path]: return frozenset(((root / path).resolve() for path in paths if path.endswith('.py')))
def modules_paths_authority_modules_for_paths(modules: Iterable[ParsedModule], root: Path, paths: Iterable[str]) -> tuple[ParsedModule, ...]:
    changed_absolute_paths = modules_paths_authority_changed_absolute_paths(root, paths)
    return tuple((module for module in modules if module.path.resolve() in changed_absolute_paths))
def prediction_branch_authority_branch(label: str, modules: tuple[ParsedModule, ...], total_module_count: int, config: DetectorConfig) -> ScanBranchPrediction:
    started = perf_counter()
    findings = prediction_branch_authority_findings(modules, config)
    elapsed = round(perf_counter() - started, 3)
    source_index = build_source_index(modules, findings)
    elapsed_seconds, module_count = (elapsed, len(modules))
    return ScanBranchPrediction(label=label, module_count=len(modules), finding_count=len(findings), elapsed_seconds=elapsed, estimated_repository_seconds=0.0 if not module_count or not total_module_count else round(elapsed_seconds * (total_module_count / module_count), 3), source_file_count=len(source_index.files), ast_target_count=len(source_index.ast_targets), evidence_count=len(source_index.evidence))
def prediction_branch_authority_findings(modules: tuple[ParsedModule, ...], config: DetectorConfig) -> list[RefactorFinding]: return [] if not modules else analyze_modules(ParsedModuleSet(tuple(modules)), config)
def build_scan_prediction_report(root: Path, *, config: DetectorConfig | None=None, compare_ref: str='HEAD', changed_paths: Iterable[str] | None=None, cache_dir: Path | None=None, use_parse_cache: bool=True) -> ScanPredictionReport:
    config = config or DetectorConfig()
    module_tuple = tuple(parse_python_modules(root, cache_dir=cache_dir, use_parse_cache=use_parse_cache))
    changed_path_tuple = sorted_tuple(changed_paths if changed_paths is not None else changed_python_paths(root, compare_ref))
    changed_branch = prediction_branch_authority_branch('changed_only', modules_paths_authority_modules_for_paths(module_tuple, root, changed_path_tuple), len(module_tuple), config)
    repository_projection = ScanBranchPrediction(label='repository_projection', module_count=len(module_tuple), finding_count=changed_branch.finding_count, elapsed_seconds=changed_branch.estimated_repository_seconds, estimated_repository_seconds=changed_branch.estimated_repository_seconds, source_file_count=len(module_tuple), ast_target_count=0, evidence_count=changed_branch.evidence_count)
    return ScanPredictionReport(compare_ref=compare_ref, changed_python_paths=changed_path_tuple, total_module_count=len(module_tuple), branches=(changed_branch, repository_projection))
MEMBER_AWARENESS_LISTING_LIMIT = 20
MEMBER_AWARENESS_BYPASS_LIMIT = 3
CodemodSelectorReportFactory: TypeAlias = Callable[[CodemodSourceSnapshot, CodemodTargetSelector], JsonReport]
def flag(budget_field: Field[object]) -> str: return f"--search-{budget_field.name.replace('_', '-')}"
def specs() -> tuple[CliArgumentSpec, ...]: return tuple((CliArgumentSpec(flags=(flag(budget_field),), value_type=int, help=f"With --search-refactors: {budget_field.metadata['cli_help']} (default {budget_field.default}).") for budget_field in fields(SearchBudget)))
def search_budget_arguments_supplied(args: argparse.Namespace) -> dict[str, int]: return {budget_field.name: value for budget_field in fields(SearchBudget) if (value := getattr(args, f'search_{budget_field.name}')) is not None}
def require_search(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if (supplied := search_budget_arguments_supplied(args)) and (not args.search_refactors):
        parser.error(f"{', '.join((flag(budget_field) for budget_field in fields(SearchBudget) if budget_field.name in supplied))} require --search-refactors")
def budget(args: argparse.Namespace) -> SearchBudget: return SearchBudget(**search_budget_arguments_supplied(args))
def destination_table_text(path: str) -> str: return Path(path).read_text(encoding='utf-8')
_CLI_ARGUMENT_SPECS = (*DIFF_BASE_CLI_SPECS, CliArgumentSpec(flags=('--include-change-budget',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--include-structural-overlap',), action='store_true', dest='include_structural_overlap', default=None, default_supplied=True, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--prove-economics',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--predict-scan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--count-member-awareness',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--introspection-trace',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--search-refactors',), action='store_true', help="Play every refactor concept's goal search in memory, score each end state on slop removed per token of its diff, add-member edits removed and members made derived, and keep the moves no other move beats, looking --search-depth moves ahead."), *specs(), CliArgumentSpec(flags=('--detector-capabilities',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--fail-on-proof-regression',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--calibrate',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--fail-on-calibration-regression',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--scan-budget-seconds',), value_type=float, default=None, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--compare-ref',), default='HEAD', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--structural-overlap-max-groups',), value_type=int, default=25, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--import-lean-export',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-plan',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-validate-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-compose-plans',), value_type=Path, nargs='+', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-compose-sequence',), value_type=Path, nargs='+', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-synthesize-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-synthesize-class-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-plan-out', '--plan-out'), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-source-index',), action='store_true', dest='codemod_source_index', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-resolve-selector',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-target-source',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-preflight',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-simulate',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-project-findings',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-project-source-index',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-continuation-plan-out',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-apply',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--drop-failing',), action='store_true', default=False, help='With --codemod-apply or --codemod-simulate, transactionally keep every passing recipe/operation and automatically drop/revert only failing ones (reporting Kept X/Y ops, dropped Z).'), CliArgumentSpec(flags=('--mutate-siblings',), action='store_true', default=False, help='Opt-in: allow codemod execution to modify, create, or delete files inside --with/--context-root sibling repositories (default: sibling roots are read-only consumer verification).'), CliArgumentSpec(flags=('--codemod-refactor-goal',), value_type=str, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-detector',), action='append', dest='codemod_goal_detectors', default=[], help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fast',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-owner-picks',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--emit-owner-picks-template',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fix-at',), value_type=str, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fix-pick',), action='append', dest='codemod_fix_picks', default=[], help=argparse.SUPPRESS), CliArgumentSpec(flags=('--require-owner-picks',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-stages',), value_type=int, default=8, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-states',), value_type=int, default=512, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-branches',), value_type=int, default=256, help=argparse.SUPPRESS)) + (CliArgumentSpec(flags=('--package-destination-table',), action='append', dest='package_destination_tables', value_type=destination_table_text, default=[], help=argparse.SUPPRESS),)
JsonFindingPatternCount = declare_record('JsonFindingPatternCount', _bases=(FindingPatternCount,), namespace={'pattern_name': json_report_property()(lambda self: PatternId(self.pattern_id).display_name)})
JsonFindingCounts = declare_record('JsonFindingCounts', [('summary', 'FindingSummary', json_report_field(included=False))], _bases=(DataclassJsonReport,), namespace={'by_pattern': json_report_property()(lambda self: tuple((JsonFindingPatternCount(item.pattern_id, item.count) for item in self.summary.pattern_counts))), 'by_detector': json_report_property()(lambda self: self.summary.detector_counts)})
class JsonFindingPayloadMode(StrEnum):
    full = 'full'
    counts_only = 'counts_only'
    semantic_boundary_evidence = 'semantic_boundary_evidence'
    def json_finding_payload_projection_payload(self, findings: list[RefactorFinding]) -> list[JsonObject]: return [json_report_object(finding) for finding in findings] if self is JsonFindingPayloadMode.full else []
def json_finding_payload_projection_payload(findings: list[RefactorFinding], mode: JsonFindingPayloadMode) -> list[JsonObject]: return mode.json_finding_payload_projection_payload(findings)
def _count_only_execution_plan_payload(report: RefactorExecutionPlanReport) -> JsonObject: return {**json_report_object(report), 'edges': (), 'edge_payload_mode': 'count_only', 'edge_count': len(report.edges)}
class JsonExecutionPlanPayloadMode(Enum):
    FULL = ('full', json_report_object)
    COUNT_ONLY = ('count_only', _count_only_execution_plan_payload)
    def __new__(cls, value: str, payload_builder: Callable[[RefactorExecutionPlanReport], JsonObject]) -> JsonExecutionPlanPayloadMode:
        member = object.__new__(cls)
        member._value_ = value
        member._payload_builder = payload_builder
        return member
    def payload(self, report: RefactorExecutionPlanReport) -> JsonObject: return self._payload_builder(report)
JsonPayloadSections = declare_record('JsonPayloadSections', [('finding_payload_mode', 'JsonFindingPayloadMode', JsonFindingPayloadMode.full), ('source_index', 'bool', True), ('observation_graph', 'bool', True), ('observation_fibers', 'bool', True), ('semantic_descent_graph', 'bool', True), ('semantic_refactor_gate', 'bool', True), ('finding_recipe_plan', 'bool', True), ('payload_timing', 'bool', False), ('default_structural_overlap', 'bool', False), ('allows_focused_loop_cold_analysis', 'bool', False), ('always_emit_raw_findings', 'bool', False), ('execution_plan_payload_mode', 'JsonExecutionPlanPayloadMode', JsonExecutionPlanPayloadMode.FULL)], namespace={'needs_observation_graph': property(lambda self: self.observation_graph or self.observation_fibers), 'lightweight_status_payload': property(lambda self: not self.source_index and (not self.needs_observation_graph) and (not self.semantic_descent_graph) and (not self.semantic_refactor_gate) and (not self.finding_recipe_plan) and (not self.default_structural_overlap)), 'compact_analysis_compatible': property(lambda self: not self.source_index and (not self.needs_observation_graph) and (not self.finding_recipe_plan))})
def json_payload_source_snapshot_demand_needs_source_snapshot(sections: JsonPayloadSections) -> bool: return sections.source_index or sections.finding_recipe_plan
class JsonPayloadProfile(Enum):
    full = JsonPayloadSections(always_emit_raw_findings=True)
    agent = JsonPayloadSections(source_index=False, observation_graph=False, observation_fibers=False, finding_recipe_plan=False, payload_timing=True, default_structural_overlap=False, execution_plan_payload_mode=JsonExecutionPlanPayloadMode.COUNT_ONLY)
    summary = JsonPayloadSections(source_index=False, observation_graph=False, observation_fibers=False, semantic_descent_graph=False, semantic_refactor_gate=False, finding_recipe_plan=False, payload_timing=True, default_structural_overlap=False, execution_plan_payload_mode=JsonExecutionPlanPayloadMode.COUNT_ONLY)
    loop = JsonPayloadSections(finding_payload_mode=JsonFindingPayloadMode.counts_only, source_index=False, observation_graph=False, observation_fibers=False, semantic_descent_graph=False, semantic_refactor_gate=False, finding_recipe_plan=False, payload_timing=True, default_structural_overlap=False, allows_focused_loop_cold_analysis=True, execution_plan_payload_mode=JsonExecutionPlanPayloadMode.COUNT_ONLY)
    @classmethod
    def from_cli_value(cls, raw_value: str) -> JsonPayloadProfile:
        try: return cls[raw_value]
        except KeyError as error: raise ValueError(f"unknown JSON payload profile {raw_value!r}; choose one of {', '.join((profile.name for profile in cls))}") from error
    sections = AliasProperty('value')
FocusedLoopColdAnalysisPolicy = declare_record('FocusedLoopColdAnalysisPolicy', [('json_enabled', 'bool'), ('payload_profile', 'JsonPayloadProfile'), ('has_report_filter', 'bool'), ('auto_context_enabled', 'bool'), ('explicit_context_roots', 'bool'), ('requires_full_analysis', 'bool')], namespace={'enabled': property(lambda self: self.json_enabled and self.payload_profile.sections.allows_focused_loop_cold_analysis and self.has_report_filter and self.auto_context_enabled and (not self.explicit_context_roots) and (not self.requires_full_analysis))})
JsonPayloadStructuralOverlapPolicy = declare_record('JsonPayloadStructuralOverlapPolicy', [('explicit_request', 'bool | None'), ('json_enabled', 'bool'), ('payload_profile', 'JsonPayloadProfile')], namespace={'include_structural_overlap': property(lambda self: self.explicit_request if self.explicit_request is not None else self.payload_profile.sections.default_structural_overlap if self.json_enabled else False)})
class JsonPreparseCachePayloadMode(Enum):
    DISABLED = ('disabled', False, False, False)
    EXACT_FINDINGS = ('exact_findings', False, False, True)
    LOOP_SUMMARY = ('loop_summary', True, False, False)
    SEMANTIC_GRAPH_PAYLOAD = ('semantic_graph_payload', False, True, True)
    def __new__(cls, value: str, evidence_local_partial: bool, focused_evidence_local_partial: bool, requires_semantic_descent_cache: bool) -> JsonPreparseCachePayloadMode:
        member = object.__new__(cls)
        member._value_ = value
        return member
    def __init__(self, value: str, evidence_local_partial: bool, focused_evidence_local_partial: bool, requires_semantic_descent_cache: bool) -> None:
        self._evidence_local_partial = evidence_local_partial
        self._focused_evidence_local_partial = focused_evidence_local_partial
        self._requires_semantic_descent_cache = requires_semantic_descent_cache
    @property
    def enabled(self) -> bool: return self is not type(self).DISABLED
    requires_semantic_descent_cache = AliasProperty('_requires_semantic_descent_cache')
    def reuse_policy(self, *, focused_report_filter: bool) -> FastCacheReusePolicy: return FastCacheReusePolicy.EVIDENCE_LOCAL_PARTIAL if self._evidence_local_partial or (focused_report_filter and self._focused_evidence_local_partial) else FastCacheReusePolicy.EXACT_ONLY
JsonSummaryPreparseCachePolicy = declare_record('JsonSummaryPreparseCachePolicy', [('json_enabled', 'bool'), ('payload_profile', 'JsonPayloadProfile'), ('structural_overlap_enabled', 'bool'), ('parsed_modules_required', 'bool'), ('analysis_cache_dir', 'Path | None'), ('focused_report_filter', 'bool', False)], namespace={'enabled': AliasProperty[bool]('mode.enabled'), 'mode': property(lambda self: JsonPreparseCachePayloadMode.DISABLED if self.analysis_cache_dir is None or not self.compact_analysis_compatible else JsonPreparseCachePayloadMode.EXACT_FINDINGS if not self.json_enabled else JsonPreparseCachePayloadMode.LOOP_SUMMARY if (sections := self.payload_profile.sections).lightweight_status_payload else JsonPreparseCachePayloadMode.SEMANTIC_GRAPH_PAYLOAD if sections.semantic_descent_graph else JsonPreparseCachePayloadMode.DISABLED), 'graph_demand': lambda self, cache_context, latest: NO_GRAPH_DEMAND if not self.mode.requires_semantic_descent_cache else CachedGraphDemand(cache_context, latest), 'compact_analysis_compatible': property(lambda self: False if self.structural_overlap_enabled or self.parsed_modules_required else True if not self.json_enabled else self.payload_profile.sections.compact_analysis_compatible), 'uses_evidence_local_partial_reuse': property(lambda self: self.mode.reuse_policy(focused_report_filter=self.focused_report_filter) is FastCacheReusePolicy.EVIDENCE_LOCAL_PARTIAL)})
FastPreparseSemanticDescentContext = declare_record('FastPreparseSemanticDescentContext', [('analysis_source', 'SemanticDescentGraphAnalysisSource'), ('latest_graph', 'SemanticDescentGraphHolding')])
def fast_preparse_semantic_descent_source_authority_context(preparse_cache_policy: JsonSummaryPreparseCachePolicy, base_source: SemanticDescentGraphAnalysisSource, cache_context: SemanticDescentGraphCacheContext) -> FastPreparseSemanticDescentContext:
    return FastPreparseSemanticDescentContext((latest_graph := fast_preparse_semantic_descent_source_authority_latest_graph(preparse_cache_policy, cache_context)).analysis_source(base_source, cache_context), latest_graph=latest_graph)
def fast_preparse_semantic_descent_source_authority_latest_graph(preparse_cache_policy: JsonSummaryPreparseCachePolicy, cache_context: SemanticDescentGraphCacheContext) -> SemanticDescentGraphHolding:
    return NO_HELD_GRAPH if not preparse_cache_policy.uses_evidence_local_partial_reuse or not preparse_cache_policy.mode.requires_semantic_descent_cache else cache_context.latest_held_graph()
SourceSnapshotCacheEligibility = declare_record('SourceSnapshotCacheEligibility', [('include_structural_overlap', 'bool'), ('codemod_plan_sequence', 'CodemodPlanSequence'), ('codemod_command_type', 'type[CliCommand] | None')], namespace={'needs_source_snapshot': property(lambda self: self.include_structural_overlap or self.codemod_plan_sequence.requires_source_snapshot or (self.codemod_command_type is not None and self.codemod_command_type.requires_source_snapshot())), 'requires_parsed_modules': property(lambda self: self.codemod_plan_sequence.requires_source_snapshot or (self.codemod_command_type is not None and self.codemod_command_type.requires_parsed_modules())), 'can_use_cached_source_context': property(lambda self: self.needs_source_snapshot and (not self.requires_parsed_modules))})
JsonPayloadBuildTiming = declare_record('JsonPayloadBuildTiming', [('observation_graph_seconds', 'float', 0.0), ('semantic_descent_graph_seconds', 'float', 0.0), ('source_snapshot_seconds', 'float', 0.0), ('source_index_payload_seconds', 'float', 0.0), ('semantic_refactor_gate_seconds', 'float', 0.0), ('finding_recipe_plan_seconds', 'float', 0.0), ('total_seconds', 'float', 0.0)], _bases=(DataclassJsonReport,))
JsonFindingPayloadEnvelope = declare_record('JsonFindingPayloadEnvelope', [('summary', 'FindingSummary', json_report_field(included=False)), ('section_policy', 'JsonPayloadSections', json_report_field(included=False)), ('finding_payload', 'list[JsonObject]', json_report_field(field_name='findings')), ('plan_payload', 'tuple[RefactorPlan, ...]', json_report_field(field_name='plans', default=())), ('plan_frontier', 'RefactorPlanFrontier', json_report_field(field_name='plan_frontier', default_factory=lambda: RefactorPlanFrontier.from_plans(())))], _bases=(DataclassJsonReport,), namespace={'finding_payload_mode': json_report_property()(lambda self: self.section_policy.finding_payload_mode), 'finding_count': json_report_property()(lambda self: self.summary.finding_count), 'finding_counts': json_report_property()(lambda self: JsonFindingCounts(self.summary))})
class JsonScanMode(AttributedStrEnum):
    exact_cache = ('exact_cache', True, 'validated_cache_covers_the_complete_requested_detector_roster')
    _complete: bool
    _reason: str
    exact_compact_global = ('exact_compact_global', True, 'all_context_detectors_use_compact_global_projections')
    focused_cache_partial = ('focused_cache_partial', False, 'changed_files_reuse_evidence_local_detectors')
    focused_local_partial = ('focused_local_partial', False, 'cold_auto_context_omits_context_dependent_detectors')
    empty_target = ('empty_target', True, 'the_scan_roots_hold_no_python_source')
    unparsed_target = ('unparsed_target', False, 'the_scan_roots_hold_python_source_the_result_does_not_cover')
    complete = AliasProperty('_complete')
    reason = AliasProperty('_reason')
ScanTarget = declare_record('ScanTarget', [('roots', 'tuple[Path, ...]'), ('source_policy', 'PythonSourcePathPolicy')], namespace={'covering': lambda self, mode, identity: mode if identity.source_files else JsonScanMode.unparsed_target if python_source_paths_for_roots(self.roots, source_policy=self.source_policy) else JsonScanMode.empty_target})
JsonScanStatus = declare_record('JsonScanStatus', [('mode', 'JsonScanMode'), ('analyzed_detector_count', 'int'), ('omitted_detector_count', 'int'), ('source_file_count', 'int')], _bases=(DataclassJsonReport,), namespace={'exact_cache': classmethod(lambda cls, identity, target: cls(mode=target.covering(JsonScanMode.exact_cache, identity), analyzed_detector_count=len(identity.detector_registry.detector_types), omitted_detector_count=0, source_file_count=len(identity.source_files))), 'complete': json_report_property()(lambda self: self.mode.complete), 'reason': json_report_property()(lambda self: self.mode.reason), 'exact_compact_global': classmethod(lambda cls, detector_count, identity, target: cls(mode=target.covering(JsonScanMode.exact_compact_global, identity), analyzed_detector_count=detector_count, omitted_detector_count=0, source_file_count=len(identity.source_files)))})
def json_loop_cache_payload_builder_build(cached: AnalysisFindingSummaryCachePayload, timing: ScanTiming, target: ScanTarget) -> JsonObject:
    payload_started = perf_counter()
    payload = json_report_object(JsonFindingPayloadEnvelope(summary=cached.summary, section_policy=JsonPayloadProfile.loop.sections, finding_payload=[]))
    payload['scan_status'] = json_report_object(JsonScanStatus.exact_cache(cached.identity, target))
    payload['active_finding_surface'] = 'raw_findings'
    payload['timing'] = json_report_object(timing)
    payload['payload_timing'] = json_report_object(JsonPayloadBuildTiming(total_seconds=round(perf_counter() - payload_started, 3)))
    return payload
JsonSemanticDescentPayloadSource = declare_record('JsonSemanticDescentPayloadSource', [('modules', 'ParsedModuleSet'), ('graph_source', 'SemanticDescentGraphAnalysisSource', field(default_factory=SemanticDescentGraphAnalysisSource)), ('held_graph', 'SemanticDescentGraphHolding', NO_HELD_GRAPH)], kw_only=True, namespace={'semantic_refactor_gate': lambda self, findings: self.held_graph.answer(SourceBackedSemanticRefactorGateQuestion(findings=findings, source=self))})
@dataclass(frozen=True)
class RepositoryGraphPayload(SemanticDescentGraphQuestion[None]):
    source: JsonSemanticDescentPayloadSource
    finding_tuple: tuple[RefactorFinding, ...]
    payload: JsonObject
    def held(self, graph: SemanticDescentGraph) -> None: self.payload['semantic_descent_graph'] = json_report_object(SemanticDescentGraphPayloadReport.from_graphs(graph, finding_backed_graph=build_finding_backed_semantic_descent_graph(ssot_authority_findings(self.finding_tuple))))
    def absent(self) -> None:
        if self.source.modules: self.held(self.source.graph_source.graph_for_modules(self.source.modules))
SourceBackedSemanticRefactorGateQuestion = declare_record('SourceBackedSemanticRefactorGateQuestion', [('findings', 'tuple[RefactorFinding, ...]'), ('source', 'JsonSemanticDescentPayloadSource')], _bases=(SemanticDescentGraphQuestion[SemanticRefactorGateReport],), namespace={'held': lambda self, graph: SemanticRefactorGateReport.from_repository_graph(self.findings, graph), 'absent': lambda self: self.held(self.source.graph_source.graph_for_modules(self.source.modules)) if self.source.modules else SemanticRefactorGateReport.from_findings(self.findings)})
@dataclass(frozen=True)
class JsonPayloadBuilder:
    findings: list[RefactorFinding]
    plans: list[RefactorPlan]
    modules: ParsedModuleSet
    economics: RefactorEvidenceEconomics | None = None
    change_budget: RepositoryChangeBudget | None = None
    timing: ScanTiming | None = None
    structural_overlap: StructuralOverlapReport | None = None
    execution_plan: RefactorExecutionPlanReport | None = None
    scan_guard_report: ArchitectureGuardReport | None = None
    source_snapshot: CodemodSourceSnapshot | None = None
    semantic_descent_source: JsonSemanticDescentPayloadSource | None = None
    payload_sections: JsonPayloadSections = JsonPayloadProfile.full.sections
    raw_findings: bool = False
    scan_status: JsonScanStatus | None = None
    repo_root: Path | None = None
    def build(self) -> JsonObject:
        payload_started = perf_counter()
        sections = self.payload_sections
        finding_tuple = tuple(self.findings)
        summary = FindingSummary.from_findings(finding_tuple)
        if (frontier_root := self.repo_root) is None and self.modules.modules: frontier_root = Path(os.path.commonpath([str(Path(module.file_path).resolve().parent) for module in self.modules.modules]))
        frontier = RefactorPlanFrontier.from_source_context(finding_tuple, self.plans, frontier_root, modules=self.modules, source_snapshot=self.source_snapshot) if frontier_root is not None and (finding_tuple or self.plans) else RefactorPlanFrontier.from_plans(tuple(self.plans))
        payload = json_report_object(JsonFindingPayloadEnvelope(summary=summary, section_policy=sections, finding_payload=json_finding_payload_projection_payload(self.findings, sections.finding_payload_mode), plan_payload=tuple(self.plans), plan_frontier=frontier))
        if summary.pattern_counts: payload['top_pattern_histogram'] = summary.top_pattern_histogram()
        if self.scan_status is not None: payload['scan_status'] = json_report_object(self.scan_status)
        observation_graph_seconds = 0.0
        if sections.needs_observation_graph:
            started = perf_counter()
            graph = self.modules.observation_graph
            observation_graph_seconds = round(perf_counter() - started, 3)
            if sections.observation_graph: payload['observations'] = [json_report_object(item) for item in graph.observations]
            if sections.observation_fibers: payload['fibers'] = [json_report_object(item) for item in graph.fibers]
        semantic_descent_graph_seconds = 0.0
        semantic_descent_source = self.semantic_descent_source if self.semantic_descent_source is not None else JsonSemanticDescentPayloadSource(modules=self.modules)
        if sections.semantic_descent_graph and finding_tuple:
            started = perf_counter()
            semantic_descent_source.held_graph.answer(RepositoryGraphPayload(semantic_descent_source, finding_tuple, payload))
            semantic_descent_graph_seconds = round(perf_counter() - started, 3)
        source_snapshot = self.source_snapshot
        built_source_index_seconds = 0.0
        if source_snapshot is None and json_payload_source_snapshot_demand_needs_source_snapshot(sections):
            started = perf_counter()
            source_snapshot = CodemodSourceSnapshot.from_modules(self.modules, self.findings)
            built_source_index_seconds = round(perf_counter() - started, 3)
        source_index_payload_seconds = 0.0
        if sections.source_index and source_snapshot is not None:
            started = perf_counter()
            payload['source_index'] = json_report_object(source_snapshot.source_index)
            source_index_payload_seconds = round(perf_counter() - started, 3)
        if (timing := self.timing) is not None and built_source_index_seconds:
            timing = ScanTiming(parse_seconds=timing.parse_seconds, analysis_seconds=timing.analysis_seconds, planning_seconds=timing.planning_seconds, source_index_seconds=built_source_index_seconds, analysis_cache_status=timing.analysis_cache_status, type_checker=timing.type_checker)
        if timing is not None: payload['timing'] = json_report_object(timing)
        if self.economics is not None: payload['economics'] = json_report_object(self.economics)
        if self.change_budget is not None: payload['change_budget'] = json_report_object(self.change_budget)
        if self.execution_plan is not None: payload['execution_plan'] = sections.execution_plan_payload_mode.payload(self.execution_plan)
        if self.structural_overlap is not None: payload['structural_overlap'] = json_report_object(self.structural_overlap)
        semantic_refactor_gate_seconds = 0.0
        semantic_gate_report = SemanticRefactorGateReport.inactive()
        emit_raw_findings = self.raw_findings or sections.always_emit_raw_findings
        if sections.semantic_refactor_gate:
            started = perf_counter()
            semantic_gate_report = semantic_descent_source.semantic_refactor_gate(tuple(self.findings))
            payload['semantic_refactor_gate'] = json_report_object(semantic_gate_report)
            if semantic_gate_report.active:
                gate_finding_payload = [json_report_object(report) for report in semantic_gate_report.finding_reports]
                if emit_raw_findings:
                    payload['active_finding_surface'] = 'raw_findings'
                    payload['semantic_gate_findings'] = gate_finding_payload
                else:
                    payload['findings'] = gate_finding_payload
                    payload['finding_payload_mode'] = JsonFindingPayloadMode.semantic_boundary_evidence.value
                    payload['active_finding_surface'] = 'semantic_refactor_boundary_evidence'
                    payload['raw_findings_default'] = semantic_gate_report.raw_findings_default
                    payload['supporting_raw_finding_count'] = len(self.findings)
            semantic_refactor_gate_seconds = round(perf_counter() - started, 3)
        if not semantic_gate_report.active: payload['active_finding_surface'] = 'raw_findings'
        finding_recipe_plan_seconds = 0.0
        if sections.finding_recipe_plan and source_snapshot is not None:
            started = perf_counter()
            payload['finding_recipe_plan'] = json_report_object(source_snapshot.plan_from_findings(self.findings))
            finding_recipe_plan_seconds = round(perf_counter() - started, 3)
        if self.scan_guard_report is not None: payload['architecture_guard_report'] = json_report_object(self.scan_guard_report)
        if sections.payload_timing:
            payload['payload_timing'] = json_report_object(JsonPayloadBuildTiming(observation_graph_seconds=observation_graph_seconds, semantic_descent_graph_seconds=semantic_descent_graph_seconds, source_snapshot_seconds=built_source_index_seconds, source_index_payload_seconds=source_index_payload_seconds, semantic_refactor_gate_seconds=semantic_refactor_gate_seconds, finding_recipe_plan_seconds=finding_recipe_plan_seconds, total_seconds=round(perf_counter() - payload_started, 3)))
        return payload
STDIN_JSON_DOCUMENT_TOKEN = '-'
JsonDocumentSource = declare_record('JsonDocumentSource', [('path', 'Path')], namespace={'reads_stdin': property(lambda self: self.path.as_posix() == STDIN_JSON_DOCUMENT_TOKEN), 'load': lambda self: cast(JsonValue, json.loads(sys.stdin.read())) if self.reads_stdin else cast(JsonValue, json.loads(self.path.read_text(encoding='utf-8')))})
JsonDocumentInput = declare_record('JsonDocumentInput', [('option_name', 'str'), ('path', 'Path')], namespace={'reads_stdin': property(lambda self: JsonDocumentSource(self.path).reads_stdin)})
@dataclass(frozen=True)
class JsonDocumentInputSet:
    inputs: tuple[JsonDocumentInput, ...]
    @classmethod
    def from_option_paths(cls, option_paths: tuple[tuple[str, tuple[Path | None, ...]], ...]) -> JsonDocumentInputSet: return cls(tuple((JsonDocumentInput(option_name, path) for option_name, paths in option_paths for path in paths if path is not None)))
    @property
    def stdin_inputs(self) -> tuple[JsonDocumentInput, ...]: return tuple((item for item in self.inputs if item.reads_stdin))
    def require_at_most_one_stdin(self, parser: argparse.ArgumentParser) -> None:
        if len(self.stdin_inputs) <= 1: return
        parser.error(f"stdin JSON document token '-' can be used by only one codemod document option per invocation: {', '.join((item.option_name for item in self.stdin_inputs))}")
def load_codemod_plan_document(path: Path) -> CodemodPlanDocument: return CodemodPlanDocument.from_json_value(cast(JsonObject, JsonDocumentSource(path).load()))
def load_codemod_plan_sequence(path: Path) -> CodemodPlanSequence: return CodemodPlanRoot.from_json_value(JsonDocumentSource(path).load()).as_sequence()
def load_codemod_plan_validation_payload(path: Path) -> JsonObject: return json_report_object(CodemodPlanRoot.from_json_value(JsonDocumentSource(path).load()))
def load_codemod_target_selector(path: Path) -> CodemodTargetSelector: return CodemodTargetSelector.from_json_value(JsonDocumentSource(path).load())
def write_cli_json_artifact(path: Path, payload: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
CodemodSimulationPayload = declare_record('CodemodSimulationPayload', [('simulation', 'CodemodSimulationReport', json_report_field(flattened=True)), ('applied', 'bool', False), ('post_guard_report', 'ArchitectureGuardReport | None', json_report_field(field_name='architecture_guard_report', omit_none=True, default=None)), ('unified_diff', 'str | None', json_report_field(omit_none=True, default=None))], _bases=(DataclassJsonReport,))
CodemodPreflightFailurePayload = declare_record('CodemodPreflightFailurePayload', [('report', 'JsonReport', json_report_field(field_name='preflight_report'))], _bases=(DataclassJsonReport,), namespace={'preflight_failed': json_report_property()(lambda self: True), 'applied': json_report_property()(lambda self: False)})
CodemodPlanPreflightPayload = declare_record('CodemodPlanPreflightPayload', [('report', 'CodemodPlanPreflightReport', json_report_field(flattened=True))], _bases=(DataclassJsonReport,), namespace={'applied': json_report_property()(lambda self: False)})
@dataclass(frozen=True)
class CodemodContinuationPlanArtifact:
    path: Path | None = None
    @property
    def requested(self) -> bool: return self.path is not None
    def write(self, report: CodemodProjectedFindingReport) -> None:
        if self.path is None: return
        write_cli_json_artifact(self.path, json_report_object(report.continuation_report.continuation_sequence))
@dataclass(frozen=True)
class CodemodFindingProjectionAuthority:
    config: DetectorConfig
    scope: AnalysisPathScope
    analysis_workers: int
    semantic_descent_source: SemanticDescentGraphAnalysisSource
    include_source_index: bool = False
    continuation_artifact: CodemodContinuationPlanArtifact = field(default_factory=CodemodContinuationPlanArtifact)
    def project(self, workflow_scan: CodemodWorkflowScan, simulation: CodemodSimulationReport, *, source_sequence: CodemodPlanSequence | None=None, expected_removed_finding_ids: tuple[str, ...]=()) -> CodemodProjectedFindingReport:
        report = CodemodSimulationFindingProjection(modules=tuple(workflow_scan.modules), findings=tuple(workflow_scan.findings), simulation=simulation, config=self.config, roots=self.scope.analysis_roots, report_roots=self.scope.report_roots, analysis_workers=self.analysis_workers, semantic_descent_source=self.semantic_descent_source, source_sequence=source_sequence, expected_removed_finding_ids=expected_removed_finding_ids, include_source_index=self.include_source_index, include_continuation=self.continuation_artifact.requested).report()
        self.continuation_artifact.write(report)
        return report
def format_codemod_refactor_goal_markdown(report: CodemodRefactorGoalReport) -> str: return report.to_markdown()
def codemod_refactor_concept_from_args(args: argparse.Namespace) -> type[RefactorConcept]:
    try: concept_type = RefactorConcept.declaration_for_key(args.codemod_refactor_goal)
    except ValueError as error:
        raise ValueError(f"unknown codemod refactor goal {args.codemod_refactor_goal!r}; choose one of {', '.join((declaration.concept_key() for declaration in RefactorConcept.declaration_types()))}") from error
    return concept_type
def format_architecture_guard_markdown(report: ArchitectureGuardReport) -> str:
    lines = ['Architecture guard report:', f'   - Rules: {len(report.rules)}', f'   - Violations: {report.violation_count}']
    if report.is_clean:
        lines.append('   - Status: clean')
        return '\n'.join(lines)
    for index, violation in enumerate(report.violations, start=1):
        lines.append(f'   - {index}. {violation.rule_id} {violation.violation_kind} at {violation.location.file_path}:{violation.location.line} `{violation.location.symbol}`')
        lines.append(f'     context: {violation.target_context.qualname}')
        if violation.detail: lines.append(f'     detail: {violation.detail}')
    return '\n'.join(lines)
def format_plans_markdown(frontier: RefactorPlanFrontier) -> str:
    if not (plans := frontier.plans) and (not frontier.executions) and (not frontier.lookahead): return 'No refactor plans.'
    total_before = sum((plan.outcome.description_length_before for plan in plans))
    total_after = sum((plan.outcome.description_length_after for plan in plans))
    total_savings = sum((plan.outcome.description_length_savings for plan in plans))
    lines = ['Refactor plans (ranked by compounding leverage — certified MDL savings & choke-point factorization first):']
    if total_before: lines.append(f'   - Total certified MDL payoff: {total_before} -> {total_after} (saves {total_savings} across {len(plans)} plan(s))')
    lines.extend(frontier.markdown_summary_lines())
    if frontier.unassessed_finding_ids: lines.append(f'   - {len(frontier.unassessed_finding_ids)} finding(s) have no native recipe assessment in this report; preview commands do not certify them.')
    for execution in frontier.executions: lines.extend(execution.markdown_summary_lines())
    lines.extend((MARKDOWN_RENDERER.refactor_search(turn) for turn in frontier.lookahead))
    if not frontier.lookahead and (frontier.has_high_leverage_moves() or len(plans) >= 2):
        lines.append('   - Multi-step lookahead search (ranks compounding refactors across files): `nra --search-refactors .` | apply top frontier in 1 command: `nra fix --frontier .` (preview, then add `--apply`)')
    for index, plan in enumerate(plans, start=1):
        observed_patterns = ', '.join((f'Pattern {pattern_id.value}: {pattern_id.display_name}' for pattern_id in plan.pattern_evidence.pattern_ids))
        lines.append(f'{index}. {plan.subsystem} [{plan.certification}]')
        lines.append(f'   - Summary: {plan.summary}')
        if plan.outcome.description_length_before:
            lines.append(f'   - Semantic description length: {plan.outcome.description_length_before} -> {plan.outcome.description_length_after}; certified savings {plan.outcome.description_length_savings}')
        lines.extend((f'   - {line}' for line in plan.factorization_prescription_lines()))
        lines.extend((f'   - Supporting finding: {title}' for title in plan.supporting_findings[:5]))
        lines.extend((f'   - Evidence: {item.file_path}:{item.line} `{item.symbol}`' for item in plan.evidence))
        lines.append(f'   - Observed patterns: {observed_patterns}')
        if plan.missing_capabilities: lines.append(f"   - Missing capabilities: {', '.join(plan.missing_capabilities)}")
    return '\n'.join(lines)
def format_execution_plan_markdown(execution_plan: RefactorExecutionPlanReport) -> str:
    if not execution_plan.classes: return 'No graph evidence classes.'
    lines = ['Graph evidence classes (structural evidence only):', f'   - Summary: {execution_plan.total_finding_count} finding(s), {execution_plan.connected_component_count} connected component(s)']
    for index, execution_class in enumerate(execution_plan.classes, start=1):
        observed_patterns = ', '.join((f'Pattern {pattern_id.value}: {pattern_id.display_name}' for pattern_id in execution_class.pattern_evidence.pattern_ids))
        lines.append(f'{index}. {execution_class.subsystem}')
        lines.append(f'   - Class id: {execution_class.class_id}')
        lines.append(f'   - Graph: {execution_class.finding_count} finding(s), {execution_class.internal_edge_count} internal edge(s), weight {execution_class.internal_edge_weight}, density {execution_class.graph_density}')
        lines.append(f'   - Surface: {execution_class.evidence_file_count} file(s), {execution_class.evidence_site_count} evidence site(s), {execution_class.symbol_root_count} symbol root(s)')
        lines.append(f'   - Observed patterns: {observed_patterns}')
        lines.extend((f'   - Supporting finding: {title}' for title in execution_class.supporting_findings[:5]))
        lines.extend((f'   - Evidence: {item.file_path}:{item.line} `{item.symbol}`' for item in execution_class.evidence[:5]))
    if execution_plan.edges:
        lines.append('   - Strongest graph edges:')
        lines.extend((f"   - Edge: {edge.left_finding_id} <-> {edge.right_finding_id}; weight {edge.weight}; {'; '.join(edge.reasons)}" for edge in sorted(execution_plan.edges, key=lambda edge: (-edge.weight, edge.left_finding_id, edge.right_finding_id))[:5]))
    return '\n'.join(lines)
def format_timing_markdown(timing: ScanTiming) -> str: return '\n'.join(('Timing:', f'   - Parse: {timing.parse_seconds:.3f}s', f'   - Analysis: {timing.analysis_seconds:.3f}s', f'   - Planning: {timing.planning_seconds:.3f}s', f'   - Source index: {timing.source_index_seconds:.3f}s', f'   - Total: {timing.total_seconds:.3f}s'))
def format_economics_markdown(economics: RefactorEvidenceEconomics, change_budget: RepositoryChangeBudget | None=None) -> str:
    lines = ['Evidence economics:']
    lines.append(f'   - Observed backend LOC savings: {economics.backend_lower_bound_removable_loc}-{economics.backend_upper_bound_removable_loc}')
    lines.append(f'   - Semantic description length: {economics.description_length_before} -> {economics.description_length_after}; certified savings {economics.certified_description_length_savings}')
    lines.append(f"   - Evidence guard: {('pass' if economics.evidence_guard_passes else 'fail')}; {economics.proven_finding_count}/{economics.finding_count} findings carry LOC or semantic proof")
    if economics.unproved_detector_ids: lines.append(f"   - Detectors without payoff proof: {', '.join(economics.unproved_detector_ids)}")
    if change_budget is not None: lines.append(change_budget.markdown_line())
    return '\n'.join(lines)
def format_structural_overlap_markdown(structural_overlap: StructuralOverlapReport) -> str:
    lines = ['Structural-overlap evidence (non-actionable):', f'   - Observed keys: {structural_overlap.observed_key_count}; groups: {structural_overlap.group_count}', '   - These groups share a current-snapshot coordinate. They do not prove an authority choice, finding removal, or trajectory.']
    for group in structural_overlap.groups[:10]:
        lines.append(f'   - {group.key.axis.value} `{group.key.label}` -> {group.finding_count} finding(s), {group.detector_count} detector(s), {group.file_count} file(s)')
        lines.append('     detectors: ' + ', '.join(group.detector_ids))
    return '\n'.join(lines)
def format_raw_findings_suppressed_markdown(findings: list[RefactorFinding]) -> str:
    histogram = FindingSummary.from_findings(findings).top_pattern_histogram()
    lines = ['Raw finding evidence suppressed:', '   - Full finding details are hidden because semantic refactor gate is active.', '   - Use --raw-findings (or --raw-findings --json) to emit all raw findings directly.', f'   - Suppressed finding count: {len(findings)}']
    if histogram:
        lines.append(f'   - Top patterns: {histogram}')
        lines.append(f"   - Zero a class across this scope: nra <paths> --class {histogram.split(' ', 1)[0]} --expect-zero")
    return '\n'.join(lines)
class MarkdownReportRenderer:
    section_separator: str = '\n\n'
    def join_sections(self, sections: list[str]) -> str: return self.section_separator.join((section for section in sections if section))
    def semantic_gate_report(self, findings: list[RefactorFinding]) -> SemanticRefactorGateReport: return SemanticRefactorGateReport.from_findings(tuple(findings))
    def report(self, findings: list[RefactorFinding], plans: list[RefactorPlan] | None=None, execution_plan: RefactorExecutionPlanReport | None=None, economics: RefactorEvidenceEconomics | None=None, change_budget: RepositoryChangeBudget | None=None, timing: ScanTiming | None=None, structural_overlap: StructuralOverlapReport | None=None, architecture_guard_report: ArchitectureGuardReport | None=None, raw_findings: bool=False) -> str:
        sections: list[str] = []
        if findings:
            sections.append('\n'.join(('## Execution directives (execute now — do not hedge, defer, or hand-nibble)', f'- {len(findings)} finding(s) detected. Goal: couple real shared states at their owning type or mixin so they cannot diverge — the finding count is only a proxy.', '- Start with the biggest cross-file collapses (`nra query leverage .`, `nra query parallel-paths .`, `nra query shared-members .`, `nra boundary .`) and verify cleanup PRs with `--diff-base origin/main --fail-on-new --require-compression` (or set `require-compression = true` under `[tool.nominal-refactor-advisor]` in pyproject.toml).', '- Never game the finding count by minting per-site `*Presence` wrappers, negative-MDL intermediate base splits, local `_helper` salami-slicing, numbered sibling copies, Church-encoded `when_*`/`select_*` callbacks, flat optional-field trampolines, or cross-package attribute-coincidence mixins. If a finding names an unrelated coincidence, report it instead of wiring a fake coupling.', '- 1. Apply proved codemods in one batch: re-run with `--codemod-synthesize-plan --codemod-apply --json` instead of hand-editing those sites.', '- 2. Supply remaining `owner_pick` findings in one pass: run `--codemod-synthesize-plan --emit-owner-picks-template picks.json`, fill real domain names/docstrings, and re-run with `--codemod-owner-picks picks.json --codemod-apply`.', '- 3. Widen NRA on `proof` / `operation` / `untyped` gaps using the failing site as its fixture, then apply across the repo in one batch.', '- 4. Fix `source_change` findings in one coherent overhaul: declare the owning ABC/family/mixin and delete every restated copy, compatibility shim, silent fallback, and dead path — no micro-PRs.', '- Prefer owning/inheriting shared state on a base, subclass, or mixin (`hoist-base`, `adopt-mixin`, `bind-leading-arg`) over threading `= None` parameters across callers or adding pass-through wrappers.')))
        if (semantic_gate_report := self.semantic_gate_report(findings)).active: sections.append(semantic_gate_report.markdown())
        if plans is not None and plans: sections.append(format_plans_markdown(RefactorPlanFrontier.from_plans(plans)))
        if not semantic_gate_report.active:
            if findings: sections.append(self.findings(findings))
            elif not plans: sections.append('No refactoring findings.')
        if execution_plan is not None: sections.append(format_execution_plan_markdown(execution_plan))
        if plans is not None and (not plans): sections.append(format_plans_markdown(RefactorPlanFrontier.from_plans(plans)))
        if economics is not None: sections.append(format_economics_markdown(economics, change_budget))
        if structural_overlap is not None: sections.append(format_structural_overlap_markdown(structural_overlap))
        if architecture_guard_report is not None: sections.append(format_architecture_guard_markdown(architecture_guard_report))
        if semantic_gate_report.active:
            if raw_findings and findings: sections.append('Raw finding evidence (supporting only):\n' + self.findings(findings))
            elif findings: sections.append(format_raw_findings_suppressed_markdown(findings))
        if timing is not None: sections.append(format_timing_markdown(timing))
        return self.join_sections(sections)
    def findings(self, findings: list[RefactorFinding]) -> str:
        if not findings: return 'No refactoring findings.'
        ordered = sorted(findings, key=finding_leverage_sort_key)
        lines: list[str] = []
        if (batch_banner := _batch_fix_banner(ordered)) is not None: lines.append(batch_banner)
        for index, finding in enumerate(ordered, start=1):
            pattern = finding.pattern_id
            est_loc = finding.metrics.estimated_removable_loc()
            demote_suffix = ' [demoted: low-leverage micro-finding]' if is_low_leverage_micro_finding(finding) else ''
            lines.append(f"{index}. {finding.title}{(f' (~{est_loc} removable LOC)' if est_loc > 0 else '')}{demote_suffix}")
            lines.append(f'   - Stable id: {finding.stable_id}')
            lines.append(f'   - Pattern {pattern.value}: {pattern.display_name}')
            lines.append(f'   - {_fix_line(finding).strip()}')
            lines.append(f'   - Summary: {finding.summary}')
            lines.append(f'   - Capability gap: {finding.capability_gap}')
            lines.append(f'   - Required relation: {pattern.required_relation}')
            lines.append(f'   - Why: {finding.why}')
            lines.append(f'   - Relation: {finding.relation_context}')
            lines.append(f'   - Confidence: {finding.confidence}')
            lines.append(f'   - Certification: {finding.certification}')
            if (description_line := finding.semantic_description_length_line()) is not None: lines.append(description_line)
            lines.extend((f'   - Evidence: {item.file_path}:{item.line} `{item.symbol}`' for item in finding.evidence))
        return '\n'.join(lines)
    def scan_prediction(self, report: ScanPredictionReport) -> str:
        lines = ['Scan prediction:', f'   - Compare ref: {report.compare_ref}', f'   - Changed Python paths: {len(report.changed_python_paths)}', f'   - Total modules: {report.total_module_count}']
        lines.extend((f'   - {branch.label}: {branch.module_count} module(s), {branch.finding_count} finding(s), {branch.elapsed_seconds:.3f}s observed/projected, {branch.estimated_repository_seconds:.3f}s repository estimate, {branch.ast_target_count} AST target(s)' for branch in report.branches))
        return '\n'.join(lines)
    def refactor_search(self, turn: SearchTurn) -> str:
        lines = ['Refactor search:', f'   - Start: {turn.start.findings} finding(s), {turn.start.derived} derived, {turn.start.add_member_edits} add-member edit(s)']
        front = turn.front
        lines.extend(self.search_moves(front, '   '))
        lines.extend((f'   - {said}' for move in turn.moves for said in move.off_front(front)))
        return '\n'.join(lines)
    def search_moves(self, moves: tuple[ScoredMove, ...], indent: str) -> list[str]:
        lines: list[str] = []
        for move in moves:
            lines.append(f'{indent}- {move.concept} ({move.stages} stage(s), {move.tokens} token(s)): -{move.findings_removed} finding(s), -{move.add_member_edits_removed} add-member edit(s), +{move.derived_gained} derived; line {move.slop_per_kilotoken:.1f} finding(s) per 1k tokens, -{move.line_add_member_edits_removed} add-member, +{move.line_derived_gained} derived')
            lines.extend(self.search_moves(move.following, indent + '   '))
        return lines
    def member_awareness(self, report: MemberAwarenessCensus) -> str:
        lines = ['Member awareness census:', f'   - Modules scanned: {report.scanned_module_count}', f'   - Consumers naming two or more members: {report.branching_consumers}', f'   - Consumers naming one member: {report.single_member_consumers}', f'   - Distinct member sets: {report.distinct_member_sets}']
        for group in report.groups[:MEMBER_AWARENESS_LISTING_LIMIT]:
            owners = ', '.join(group.covering_owners) or 'none declared'
            lines.append(f"   - [{group.kind.value}] {group.family}: {' | '.join(group.members)}: {group.consumer_count} consumer(s), {group.owner_using_count} using an owner, {group.bypassing_count} bypassing (owners: {owners})")
            lines.extend((f'       bypass: {consumer.file_path}::{consumer.qualname}' for consumer in group.bypassing[:MEMBER_AWARENESS_BYPASS_LIMIT]))
        lines.extend((f'   - owner {item.owner}: {item.consumers} consumer(s) name its members, {item.owner_using} use it' for item in report.owners[:MEMBER_AWARENESS_LISTING_LIMIT]))
        lines.append(f'   - Add-member cost: {report.add_member_edits} edit(s) outside declarations across {len(report.add_member_costs)} famil(ies); correct maintenance is 0')
        for cost in report.add_member_costs[:MEMBER_AWARENESS_LISTING_LIMIT]:
            lines.append(f'   - add to [{cost.kind.value}] {cost.family}: {cost.edits} edit(s)')
            lines.extend((f'       edit: {consumer.file_path}::{consumer.qualname}' for consumer in cost.consumers[:MEMBER_AWARENESS_BYPASS_LIMIT]))
        inherited = report.inherited
        lines.append(f'   - Inherited pairs reached by resolved calls: {inherited.derived_pairs} ({inherited.derived_pairs_per_kloc:.1f}/KLOC over {inherited.scanned_line_count} lines); {inherited.receiver_typed_calls} of {inherited.attribute_calls} method calls have a receiver resolved to a scanned class, {inherited.calls_reaching_inherited} reach an inherited method')
        lines.append(f'   - Receiver types: {inherited.type_checker}')
        introspected = report.introspected
        lines.append(f'   - Generic introspection: {introspected.derived_field_uses} derived field use(s) by {len(introspected.generic)} function(s) reading two or more of {introspected.classes} class(es); {introspected.trace}')
        lines.extend((f'   - introspects {item.classes} class(es), {item.fields} field(s): {item.consumer}' for item in introspected.generic[:MEMBER_AWARENESS_LISTING_LIMIT]))
        lines.append(f'   - Derived by declarations: {report.derived_total} (inherited pairs {inherited.derived_pairs} + generic field uses {introspected.derived_field_uses}); add-member cost {report.add_member_edits}')
        lines.extend((f'   - inherited from {owner.owner}: {owner.derived_pairs} pair(s) across {owner.members} class(es), called from {owner.consumers} function(s)' for owner in inherited.owners[:MEMBER_AWARENESS_LISTING_LIMIT]))
        return '\n'.join(lines)
    def scan_proof(self, scan: ScanEconomicsProof) -> list[str]:
        lines = [f'   - {scan.label}: {scan.finding_count} finding(s), {scan.production_finding_count} production, {scan.test_only_finding_count} test-only; {scan.elapsed_seconds:.3f}s/{scan.scan_budget_seconds:.3f}s', f"     proof: {('pass' if scan.proof_passes else 'fail')}; evidence guard: {('pass' if scan.economics.evidence_guard_passes else 'fail')}"]
        if scan.production_detector_ids: lines.append('     production detectors: ' + ', '.join(scan.production_detector_ids))
        if scan.detector_ids: lines.append('     all detectors: ' + ', '.join(scan.detector_ids))
        return lines
    def economics_proof(self, report: EconomicsProofReport) -> str:
        lines = ['Economics proof:', f"   - Overall: {('pass' if report.proof_passes else 'fail')}"]
        if report.regression_reasons: lines.append('   - Regression reasons: ' + ', '.join(report.regression_reasons))
        lines.extend(self.scan_proof(report.package_scan))
        lines.extend(self.scan_proof(report.repository_scan))
        lines.append(report.change_budget.markdown_line())
        return '\n'.join(lines)
SourceBackedMarkdownReportRenderer = declare_record('SourceBackedMarkdownReportRenderer', [('semantic_descent_source', 'JsonSemanticDescentPayloadSource')], _bases=(MarkdownReportRenderer,), namespace={'semantic_gate_report': lambda self, findings: self.semantic_descent_source.semantic_refactor_gate(tuple(findings))})
MARKDOWN_RENDERER = MarkdownReportRenderer()
def proof_exit_code_authority_exit_code(report: EconomicsProofReport, fail_on_proof_regression: bool) -> int: return 1 if fail_on_proof_regression and (not report.proof_passes) else 0
def calibration_exit_code_authority_exit_code(report: CalibrationReport, fail_on_calibration_regression: bool) -> int: return 1 if fail_on_calibration_regression and (not report.passes) else 0
def single_root_mode_authority_require(parser: argparse.ArgumentParser, roots: tuple[Path, ...], option_name: str) -> None:
    if len(roots) > 1: parser.error(f'{option_name} accepts exactly one path root')
CliExecutionOptions = declare_member('CliExecutionOptions', (ABC,), resolve=abstractmethod(lambda self, invocation: None), select_command=abstractmethod(lambda self, invocation: None))
NativeSourceCliCommand = declare_member('NativeSourceCliCommand', execution_options_type=classmethod(lambda cls: SubmittedNativeCliExecutionOptions))
@dataclass(frozen=True)
class ParsedCliExecutionOptions(CliExecutionOptions):
    def select_command(self, invocation: CliArguments) -> type[CliCommand] | None: return CliCommand.selected_type(invocation.parser, invocation.args)
    def resolve(self, invocation: CliArguments) -> SubmittedCliExecutionOptions:
        parser, args = (invocation.parser, invocation.args)
        JsonDocumentInputSet.from_option_paths((('--codemod-plan', (args.codemod_plan,)), ('--codemod-resolve-selector', (args.codemod_resolve_selector,)), ('--codemod-target-source', (args.codemod_target_source,)))).require_at_most_one_stdin(parser)
        try: profile = JsonPayloadProfile.from_cli_value(args.json_payload)
        except ValueError as error: parser.error(str(error))
        overlap = JsonPayloadStructuralOverlapPolicy(explicit_request=args.include_structural_overlap, json_enabled=args.json, payload_profile=profile)
        mode = CodemodExecutionMode.from_namespace(args, parser)
        selected_cmd = invocation.selected_command_type or CliCommand
        selected_cmd.validate_invocation(invocation)
        sequence = selected_cmd.scan_plan_sequence(args)
        config = DetectorConfig.from_namespace(args)
        policy = PythonSourcePathPolicy.for_roots((*invocation.requested_paths, *args.context_roots), include_tests=args.include_tests or (invocation.selected_command_type is None and mode.exact_recipe_execution(sequence, projects_findings=args.codemod_project_findings)))
        if (selected := invocation.selected_command_type) is not None:
            config = selected.scan_detector_config(args, config)
            policy = selected.scan_policy(args, policy, invocation.analysis_roots, config)
        root = invocation.cache_root
        return (selected or NativeSourceCliCommand).execution_options_type()(config, policy, mode, sequence, profile, overlap, ParseCacheDirectory(parse_cache_dir=ParseCacheDirAuthority(root=root, requested_parse_cache_dir=args.cache_dir, use_parse_cache=args.use_parse_cache).parse_cache_dir(), use_parse_cache=args.use_parse_cache), args.analysis_workers, selected, RepositoryChangeBudget.from_git_diff(root, compare_ref=args.compare_ref) if args.include_change_budget else None, None if args.codemod_owner_picks is None else OwnerPicks.read(args.codemod_owner_picks))
SubmittedCliExecutionOptions = declare_record('SubmittedCliExecutionOptions', [('detector_config', 'DetectorConfig'), ('source_policy', 'PythonSourcePathPolicy'), ('execution_mode', 'CodemodExecutionMode'), ('codemod_plan_sequence', 'CodemodPlanSequence'), ('json_payload_profile', 'JsonPayloadProfile'), ('structural_overlap_policy', 'JsonPayloadStructuralOverlapPolicy'), ('parse_cache', 'ParseCacheDirectory'), ('analysis_workers', 'int'), ('command', 'type[CliCommand] | None'), ('change_budget', 'RepositoryChangeBudget | None'), ('owner_picks', 'OwnerPicks | None')], _bases=(CliExecutionOptions, ExecutionOptions), namespace={'resolve': lambda self, invocation: self, 'select_command': lambda self, invocation: self.command, 'mutates_workspace': AliasProperty[bool]('execution_mode.applies_changes'), 'invoke': lambda self: main(execution_options=self)})
SubmittedNativeCliExecutionOptions = declare_member('SubmittedNativeCliExecutionOptions', (NativeExecutionOptions, SubmittedCliExecutionOptions))
@dataclass(frozen=True)
class CliArguments(ParsedAnalysisInvocation):
    parser: argparse.ArgumentParser
    options: CliExecutionOptions = field(default_factory=ParsedCliExecutionOptions, kw_only=True)
    @classmethod
    def from_argv(cls, argv: tuple[str, ...], *, execution_options: CliExecutionOptions=ParsedCliExecutionOptions()) -> Self:
        parser = argparse.ArgumentParser(usage='nra query <verb> [TARGET] [ROOT] | nra fix [--frontier] [--apply] [--drop-failing] [FILE:LINE|PATH] | nra codemod <verb> ... | nra [OPTIONS] PATH [PATH ...]', formatter_class=argparse.RawDescriptionHelpFormatter, description='NominalRefactorAdvisor — prove structural collapses and delete code at scale.\n  1. FIND THE BIGGEST -LOC LEVERS (static, cached, sub-second; <15ms via nra-mcp):\n     nra query leverage . --emit-chain | nra codemod chain --plan -   # rank top -LOC collapses & run chain\n     nra query parallel-paths . --emit-chain [--with SIBLING]         # hole diffs, DTO overlaps, converter chains\n     nra query shared-members . [--with SIBLING]             # duplicate member blocks -> extract-mixin\n     nra query symbol <Name> . --source                      # declaration, callers, member coverage\n     nra query mro <Class> . | stale-members .               # full MRO/overrides | instant dead reads\n  2. COLLAPSE & REFACTOR ATOMICALLY (proved across every caller/importer, zero shims):\n     nra fix --frontier --apply --drop-failing .             # apply whole-repo refactor frontier in one shot\n     nra codemod chain --plan plan.json --apply --skip-unproved\n     nra codemod <collapse-converter-chain|collapse-hollow-to-enum|push-enum-switch|delete-member> ... --apply\n     nra codemod <collapse-*|extract-mixin|move|extract|merge-parallel-classes> ... --apply\n  3. VERIFY STRUCTURAL COMPRESSION BEFORE MERGE:\n     nra --diff-base origin/main --fail-on-new --require-compression .\nAttached as MCP? `nra-mcp` exposes `nra_query`, `nra_query_batch`, `nra_codemod`, `nra_check`.\n\n' + render_sections((UNDERSTAND, CHANGE, GATE)) + '\n\nMore: `nra query --help`, `nra codemod --help`, `nra fix --help`, or VERB --help.')
        for spec in _CLI_ARGUMENT_SPECS: spec.add_to_parser(parser)
        if (args := parser.parse_args(argv)).scan_budget_seconds is not None and any((args.fail_on_new, args.fail_on_partial_sweep, args.expect_zero, args.class_complete)):
            parser.error('--scan-budget-seconds cannot be combined with --fail-on-new, --fail-on-partial-sweep, --expect-zero, or --class-complete')
        require_search(parser, args)
        invocation = cls(parser=parser, args=args, argv=argv, options=execution_options)
        invocation.require_valid()
        return invocation
    def require_valid(self) -> None:
        selected = self.selected_command_type
        if self.args.codemod_plan_out is not None and (not (selected is not None and selected.supports_plan_output())): self.parser.error('--codemod-plan-out requires a plan-producing codemod command')
        mode = self.execution_mode
        mode.require_valid(self.parser, projection_requested=self.args.codemod_project_findings)
        if selected is not None:
            selected.require_execution_mode(self.parser, mode)
            selected.require_plan_input(self.parser, self.args)
    @cached_property
    def selected_command_type(self) -> type[CliCommand] | None: return self.options.select_command(self)
    @property
    def request_owner(self) -> AnalysisInvocation: return self if (owner := self.selected_command_type) is None else owner.request_invocation(self)
    @cached_property
    def execution_options(self) -> SubmittedCliExecutionOptions:
        options = self.options.resolve(self)
        self.args.include_structural_overlap = options.structural_overlap_policy.include_structural_overlap
        self.args.json = options.structural_overlap_policy.json_enabled
        self.args.use_parse_cache = options.parse_cache.use_parse_cache
        self.args.analysis_workers = options.analysis_workers
        return options
    execution_mode = AliasProperty('execution_options.execution_mode')
    detector_config = AliasProperty[DetectorConfig]('execution_options.detector_config')
    codemod_plan_sequence = AliasProperty[CodemodPlanSequence]('execution_options.codemod_plan_sequence')
    @cached_property
    def requested_paths(self) -> tuple[Path, ...]:
        return tuple((ExecutionWorkingDirectory.resolve(path) for path in self.args.paths)) if self.args.paths else (ExecutionWorkingDirectory.resolve('nominal_refactor_advisor'),) if self.args.diff_base is None and ExecutionWorkingDirectory.resolve('nominal_refactor_advisor').is_dir() else (ExecutionWorkingDirectory.current(),)
    @cached_property
    def path_scope(self) -> AnalysisPathScope: return InvocationScope.current().resolve(self._live_path_scope)
    def _live_path_scope(self) -> AnalysisPathScope:
        if (missing := [str(path) for path in self.requested_paths if not path.exists()]): self.parser.error(f"scan paths do not exist: {', '.join(missing)}")
        selected = CliCommand.selected_type(self.parser, self.args)
        return AnalysisPathScope.from_requested_roots(self.requested_paths, tuple((ExecutionWorkingDirectory.resolve(path) for path in self.args.context_roots)), auto_context=True if selected is None else selected.expands_sibling_context)
    source_policy = AliasProperty[PythonSourcePathPolicy]('execution_options.source_policy')
    configured_parse_cache_dir = AliasProperty[Path | None]('execution_options.parse_cache.parse_cache_dir')
    @property
    def installed_family_cache_dir(self) -> Path | None: return ParseCacheDirectory(parse_cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache).collected_family_cache_dir
    def installed_module_cache(self) -> AbstractContextManager[None]: return InstalledModule.cached_in(self.installed_family_cache_dir, scanned=self.cache_root)
    @property
    def scan_deadline_request(self) -> CliScanDeadlineRequest | None: return (self.selected_command_type or self.execution_mode.strategy).scan_deadline_request(self)
@dataclass(frozen=True)
class CliCommand(CliArguments, metaclass=AutoRegisterMeta):
    __registry_key__ = 'command_id'
    __skip_if_no_key__ = True
    command_prefix: ClassVar[tuple[str, ...]] = ('nra', 'cli')
    command_id: ClassVar[str | None] = None
    selection_error_message: ClassVar[str] = 'CLI commands are mutually exclusive'
    @classmethod
    def execution_options_type(cls) -> type[SubmittedCliExecutionOptions]: return SubmittedCliExecutionOptions
    @classmethod
    def scan_deadline_request(cls, invocation: CliArguments) -> CliScanDeadlineRequest | None: return CliScanDeadlineRequest.from_namespace(invocation.args)
    @classmethod
    def selected_type(cls, parser: argparse.ArgumentParser, args: argparse.Namespace) -> type[Self] | None:
        if len((selected_types := tuple((cast(type[Self], command_type) for command_type in CliCommand.__registry__.values() if issubclass(command_type, cls) and command_type.requested(args))))) > 1:
            parser.error(cls.selection_error_message)
        return selected_types[0] if selected_types else None
    @classmethod
    @abstractmethod
    def requested(cls, args: argparse.Namespace) -> bool: raise NotImplementedError
    @classmethod
    def require_execution_mode(cls, parser: argparse.ArgumentParser, mode: CodemodExecutionMode) -> None:
        if not mode.accepted_by(cls): parser.error('selected CLI command does not accept codemod execution modes')
    @classmethod
    def require_plan_input(cls, parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
        if args.codemod_plan is not None: cls.reject_unexpected_plan_input(parser)
    @classmethod
    def scan_plan_sequence(cls, args: argparse.Namespace) -> CodemodPlanSequence: return load_codemod_plan_sequence(args.codemod_plan) if args.codemod_plan is not None else CodemodPlanSequence.from_operations(())
    @classmethod
    def request_invocation(cls, invocation: CliArguments) -> AnalysisInvocation: return invocation
    @classmethod
    def run_before_scan(cls, invocation: CliArguments) -> int | None: return None
    @classmethod
    def requires_analysis(cls) -> bool: return True
    @classmethod
    def requires_parsed_modules(cls) -> bool: return False
    @classmethod
    def scan_detector_config(cls, args: argparse.Namespace, config: DetectorConfig) -> DetectorConfig: return config
    @classmethod
    def scan_policy(cls, args: argparse.Namespace, policy: PythonSourcePathPolicy, roots: tuple[Path, ...], config: DetectorConfig) -> PythonSourcePathPolicy: return policy
    @classmethod
    def requires_source_snapshot(cls) -> bool: return False
    @classmethod
    def resolve_scan_outcome(cls, args: argparse.Namespace, cold_scan_analysis: ColdScanAnalysis, default_outcome: Callable[[], ScanAnalysisOutcome]) -> ScanAnalysisOutcome: return default_outcome()
    @abstractmethod
    def run(self) -> int: raise NotImplementedError
    @classmethod
    def reject_unexpected_plan_input(cls, parser: argparse.ArgumentParser) -> None: parser.error('selected CLI command does not consume --codemod-plan')
    @classmethod
    def accepts_codemod_execution_mode(cls) -> bool: return False
    @classmethod
    def accepts_apply_execution_mode(cls) -> bool: return False
    @classmethod
    def supports_plan_output(cls) -> bool: return False
    expands_sibling_context: ClassVar[bool] = True
    @classmethod
    def validate_invocation(cls, invocation: CliArguments) -> None: pass
CliEarlyExitCommand = declare_record('CliEarlyExitCommand', _bases=(CliCommand,), namespace={'scan_deadline_request': classmethod(lambda cls, invocation: None), 'scan_plan_sequence': classmethod(lambda cls, args: CodemodPlanSequence.from_operations(())), 'request_invocation': classmethod(lambda cls, invocation: cls(parser=invocation.parser, args=invocation.args, argv=invocation.argv, options=invocation.execution_options)), 'run_before_scan': classmethod(lambda cls, invocation: cls.request_invocation(invocation).run())})
class CliReportCommand(CliEarlyExitCommand):
    @property
    @abstractmethod
    def report(self) -> JsonReport: raise NotImplementedError
    @property
    @abstractmethod
    def markdown(self) -> str: raise NotImplementedError
    exit_code = ConstantProperty[int](0)
    def run(self) -> int:
        with self.installed_module_cache():
            print(json.dumps(json_report_object(self.report), indent=2) if self.args.json else self.markdown)
            return self.exit_code
CalibrationCliCommand = declare_member('CalibrationCliCommand', (CliReportCommand,), command_id='calibrate', requested=classmethod(lambda cls, args: args.calibrate is not None), cache_root=AliasProperty[Path]('args.calibrate.parent'), report=cached_property(lambda self: run_calibration_manifest(self.args.calibrate, config=self.detector_config, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache)), markdown=property(lambda self: format_calibration_markdown(self.report)), exit_code=property(lambda self: calibration_exit_code_authority_exit_code(self.report, self.args.fail_on_calibration_regression)))
class DiffBaseCliCommand(NativeSourceCliCommand, CliReportCommand, DiffRequestInvocation):
    command_id = 'diff_base'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.diff_base is not None
    @cached_property
    def effective_policy(self) -> RepoCompressionDefaults:
        return resolve_diff_base_policy(start_path=requested_paths[0] if (requested_paths := self.requested_paths) else ExecutionWorkingDirectory.current(), require_compression=self.args.require_compression, min_net_reduction=self.args.min_net_reduction or 0, allow_zero_compression=self.args.allow_zero_compression, min_gone=self.args.min_gone or 0, drain_plan=self.args.drain_plan, fail_on_new=self.args.fail_on_new, fail_on_partial_sweep=self.args.fail_on_partial_sweep, allow_partial_sweep=self.args.allow_partial_sweep)
    @cached_property
    def report(self) -> DiffBaseReport:
        policy = self.effective_policy
        try:
            return run_diff_base_analysis(self.requested_paths, context_roots=tuple(self.args.context_roots), base_ref=self.args.diff_base, config=self.detector_config, source_policy=self.source_policy, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache, analysis_workers=self.args.analysis_workers, auto_context_root=True, class_complete=self.args.class_complete, target_class_tokens=tuple(self.args.target_classes or ()), require_compression=policy.require_compression, min_net_reduction=policy.optional_min_net_reduction, prove_recipes=self.args.prove_recipes, min_gone=policy.optional_min_gone, drain_plan=policy.drain_plan)
        except DiffBaseArgumentError as error: self.parser.error(str(error))
    @property
    def markdown(self) -> str: return self.report.format_markdown()
    @property
    def exit_code(self) -> int:
        return 1 if (policy := self.effective_policy).fail_on_new and any((self.report.new_findings, self.report.omitted_changed_files, () if policy.allow_partial_sweep else self.report.partial_class_survivors, () if policy.allow_partial_sweep else self.report.blocking_partial_family_callouts)) or (policy.fail_on_partial_sweep and (not policy.allow_partial_sweep) and self.report.partial_family_callouts) or (self.report.class_complete is not None and self.report.class_complete.survivors) or (self.report.compression_gate is not None and (not self.report.compression_gate.passed)) else 1 if self.report.yield_gate is not None and (not self.report.yield_gate.passed) else 0
    def run(self) -> int:
        if (code := super().run()) == 0 and self.effective_policy.fail_on_new: write_clean_diff_base_receipt(self.report, self.requested_paths)
        return code
class ClassZeroCliCommand(CliReportCommand):
    command_id = 'class_zero'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.diff_base is None and (args.expect_zero or bool(args.target_classes) or args.class_complete)
    @cached_property
    def report(self) -> ClassCompleteAuditReport:
        if self.args.class_complete: self.parser.error('--class-complete requires --diff-base (or use --class PATTERNS --expect-zero for a standalone scan)')
        if not self.args.target_classes: self.parser.error('--expect-zero without --diff-base requires --class PATTERNS')
        try:
            return run_class_zero_audit(self.requested_paths, context_roots=tuple(self.args.context_roots), target_class_tokens=tuple(self.args.target_classes), config=self.detector_config, source_policy=self.source_policy, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache, auto_context_root=True)
        except DiffBaseArgumentError as error: self.parser.error(str(error))
    @property
    def markdown(self) -> str: return self.report.format_standalone_markdown()
    @property
    def exit_code(self) -> int: return 1 if self.args.expect_zero and self.report.survivors else 0
class SingleRootReportCliCommand(CliReportCommand):
    command_id: ClassVar[str]
    expands_sibling_context: ClassVar[bool] = False
    @classmethod
    def validate_invocation(cls, invocation: CliArguments) -> None: single_root_mode_authority_require(invocation.parser, invocation.path_scope.selected_report_roots, '--' + cls.command_id.replace('_', '-'))
    @property
    def root(self) -> Path:
        selected_roots = self.path_scope.selected_report_roots
        single_root_mode_authority_require(self.parser, selected_roots, '--' + self.command_id.replace('_', '-'))
        return selected_roots[0]
ScanPredictionCliCommand = declare_member('ScanPredictionCliCommand', (SingleRootReportCliCommand,), command_id='predict_scan', requested=classmethod(lambda cls, args: args.predict_scan), report=cached_property(lambda self: build_scan_prediction_report(self.root, config=self.detector_config, compare_ref=self.args.compare_ref, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache)), markdown=property(lambda self: MARKDOWN_RENDERER.scan_prediction(self.report)))
MemberAwarenessCliCommand = declare_member('MemberAwarenessCliCommand', (SingleRootReportCliCommand,), command_id='count_member_awareness', requested=classmethod(lambda cls, args: args.count_member_awareness), report=cached_property(lambda self: build_member_awareness_census(self.root, config=self.detector_config, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache, introspection=IntrospectionSource.from_argument(self.args.introspection_trace))), markdown=property(lambda self: MARKDOWN_RENDERER.member_awareness(self.report)))
RefactorSearchCliCommand = declare_member('RefactorSearchCliCommand', (SingleRootReportCliCommand,), command_id='search_refactors', requested=classmethod(lambda cls, args: args.search_refactors), report=cached_property(lambda self: build_refactor_search(self.root, config=self.detector_config, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache, budget=budget(self.args), introspection=IntrospectionSource.from_argument(self.args.introspection_trace), analysis_workers=self.args.analysis_workers)), markdown=property(lambda self: format_plans_markdown(self.report)))
EconomicsProofCliCommand = declare_member('EconomicsProofCliCommand', (SingleRootReportCliCommand,), command_id='prove_economics', requested=classmethod(lambda cls, args: args.prove_economics), report=cached_property(lambda self: build_economics_proof_report(self.root, config=self.detector_config, compare_ref=self.args.compare_ref, scan_budget_seconds=self.args.scan_budget_seconds, cache_dir=self.configured_parse_cache_dir, use_parse_cache=self.args.use_parse_cache)), markdown=property(lambda self: MARKDOWN_RENDERER.economics_proof(self.report)), exit_code=property(lambda self: proof_exit_code_authority_exit_code(self.report, self.args.fail_on_proof_regression)))
class DetectorCapabilitiesCliCommand(CliEarlyExitCommand):
    command_id = 'detector_capabilities'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.detector_capabilities
    def run(self) -> int:
        print(json.dumps(json_report_object(DetectorRefactorCapabilityReport.from_registered_detectors()), indent=2))
        return 0
CodemodPlanProducingCliCommand = declare_member('CodemodPlanProducingCliCommand', (ABC,), supports_plan_output=classmethod(lambda cls: True))
CodemodPlanConsumingCliCommand = declare_member('CodemodPlanConsumingCliCommand', (ABC,), reject_unexpected_plan_input=classmethod(lambda cls, parser: None))
@dataclass(frozen=True)
class CodemodScanCliCommand(CliCommand):
    source_snapshot: CodemodSourceSnapshot | None
    findings: list[RefactorFinding]
    modules: ParsedModuleSet
    config: DetectorConfig
    roots: tuple[Path, ...]
    report_roots: tuple[Path, ...]
    parse_cache_dir: Path | None
    semantic_descent_source: SemanticDescentGraphAnalysisSource
    execution_request: CodemodPlanExecutionRequest
    snapshot_builder: DeferredSourceSnapshotBuilder | None = field(default=None, kw_only=True)
    def _existing_declared_names(self) -> set[str]:
        if self.source_snapshot is not None: return {target.name for target in self.source_snapshot.source_index.ast_targets if target.name}
        names: set[str] = set()
        for module in self.modules:
            for stmt in module.module.body:
                match stmt:
                    case ast.ClassDef(name=class_name, body=class_body):
                        names.add(class_name)
                        for member in class_body:
                            match member:
                                case ast.FunctionDef(name=method_name) | ast.AsyncFunctionDef(name=method_name): names.add(method_name)
                    case ast.FunctionDef(name=func_name) | ast.AsyncFunctionDef(name=func_name): names.add(func_name)
        return names
class CodemodValidatePlanCliCommand(CodemodPlanConsumingCliCommand, CodemodPlanProducingCliCommand, CliEarlyExitCommand):
    command_id = 'codemod_validate_plan'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_validate_plan
    def run(self) -> int:
        payload = load_codemod_plan_validation_payload(self.plan_path)
        if self.args.codemod_plan_out is not None: write_cli_json_artifact(self.args.codemod_plan_out, payload)
        print(json.dumps(payload, indent=2))
        return 0
    @property
    def plan_path(self) -> Path:
        if self.args.codemod_plan is None: self.parser.error('--codemod-validate-plan requires --codemod-plan')
        return self.args.codemod_plan
class CodemodComposePlansCliCommand(CodemodPlanProducingCliCommand, CliEarlyExitCommand):
    command_id = 'codemod_compose_plans'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_compose_plans is not None
    def run(self) -> int:
        if self.args.codemod_compose_sequence is not None: self.parser.error('--codemod-compose-plans cannot be combined with --codemod-compose-sequence')
        paths = tuple(self.args.codemod_compose_plans)
        JsonDocumentInputSet.from_option_paths((('--codemod-compose-plans', paths),)).require_at_most_one_stdin(self.parser)
        try: document = CodemodPlanDocument.compose((load_codemod_plan_document(path) for path in paths))
        except (OSError, json.JSONDecodeError, ValueError) as error: self.parser.error(str(error))
        payload = json_report_object(document)
        if self.args.codemod_plan_out is not None: write_cli_json_artifact(self.args.codemod_plan_out, payload)
        print(json.dumps(payload, indent=2))
        return 0
class CodemodComposeSequenceCliCommand(CodemodPlanProducingCliCommand, CliEarlyExitCommand):
    command_id = 'codemod_compose_sequence'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_compose_sequence is not None
    def run(self) -> int:
        paths = tuple(self.args.codemod_compose_sequence)
        JsonDocumentInputSet.from_option_paths((('--codemod-compose-sequence', paths),)).require_at_most_one_stdin(self.parser)
        try: sequence = CodemodPlanSequence.compose((load_codemod_plan_sequence(path) for path in paths))
        except (OSError, json.JSONDecodeError, ValueError) as error: self.parser.error(str(error))
        payload = json_report_object(sequence)
        if self.args.codemod_plan_out is not None: write_cli_json_artifact(self.args.codemod_plan_out, payload)
        print(json.dumps(payload, indent=2))
        return 0
ParseCacheDirAuthority = declare_record('ParseCacheDirAuthority', [('root', 'Path'), ('requested_parse_cache_dir', 'Path | None')], _bases=(ParseCachePolicy,), namespace={'parse_cache_dir': lambda self: None if not self.use_parse_cache else self.requested_parse_cache_dir if self.requested_parse_cache_dir is not None else default_parse_cache_dir()})
def architecture_guard_source_evaluator_report_for_snapshot(rules: tuple[ArchitectureGuardRule, ...], snapshot: CodemodSourceSnapshot) -> ArchitectureGuardReport | None: return None if not rules else evaluate_architecture_guards(snapshot.source_index, snapshot.sources_by_file_path, rules)
class CodemodSourceSnapshotRequired(ABC):
    parser: argparse.ArgumentParser
    source_snapshot: CodemodSourceSnapshot | None
    snapshot_builder: DeferredSourceSnapshotBuilder | None = None
    source_snapshot_error_message: ClassVar[str] = 'codemod command requires a source snapshot'
    def required_source_snapshot(self) -> CodemodSourceSnapshot:
        if self.source_snapshot is not None: return self.source_snapshot
        if self.snapshot_builder is not None: return self.snapshot_builder.build_for_all()
        self.parser.error(self.source_snapshot_error_message)
        raise RuntimeError('argparse.error should have exited')
class CodemodPlanExecutionPresenter(ABC):
    @abstractmethod
    def present_preflight(self, report: CodemodPlanPreflightReport) -> None: raise NotImplementedError
    @abstractmethod
    def present_simulation(self, simulation: CodemodPlanSequenceSimulation, *, applied: bool) -> None: raise NotImplementedError
    @abstractmethod
    def present_operation_preflight_failure(self, error: CodemodOperationPreflightError) -> None: raise NotImplementedError
class CodemodExecutionStrategy(ABC):
    requested: ClassVar[bool] = True
    applies_changes: ClassVar[bool] = False
    unified_diff_requested: ClassVar[bool] = False
    requires_json_report: ClassVar[bool] = False
    allows_projected_findings: ClassVar[bool] = False
    @classmethod
    def scan_deadline_request(cls, invocation: CliArguments) -> CliScanDeadlineRequest | None: return None if invocation.execution_mode.exact_recipe_execution(invocation.codemod_plan_sequence, projects_findings=invocation.args.codemod_project_findings) else CliScanDeadlineRequest.from_namespace(invocation.args)
    @classmethod
    def accepted_by(cls, command_type: type[CliCommand]) -> bool: return command_type.accepts_codemod_execution_mode()
    @classmethod
    def require_valid(cls, parser: argparse.ArgumentParser, *, projection_requested: bool) -> None:
        if projection_requested: parser.error('--codemod-project-findings requires --codemod-simulate')
    @classmethod
    @abstractmethod
    def execute(cls, sequence: CodemodPlanSequence, snapshot: CodemodSourceSnapshot, presenter: CodemodPlanExecutionPresenter, *, drop_failing: bool=False) -> int | None: raise NotImplementedError
NoCodemodExecutionStrategy = declare_member('NoCodemodExecutionStrategy', (CodemodExecutionStrategy,), requested=False, accepted_by=classmethod(lambda cls, command_type: True), execute=classmethod(lambda cls, sequence, snapshot, presenter, *, drop_failing=False: None))
class PreflightCodemodExecutionStrategy(CodemodExecutionStrategy):
    requires_json_report = True
    @classmethod
    def execute(cls, sequence: CodemodPlanSequence, snapshot: CodemodSourceSnapshot, presenter: CodemodPlanExecutionPresenter, *, drop_failing: bool=False) -> int:
        report = sequence.preflight_snapshot(snapshot)
        presenter.present_preflight(report)
        return 0 if report.is_clean else 1
class ApplyCodemodExecutionStrategy(CodemodExecutionStrategy):
    applies_changes = True
    unified_diff_requested = False
    requires_json_report = False
    allows_projected_findings = False
    @classmethod
    def require_valid(cls, parser: argparse.ArgumentParser, *, projection_requested: bool) -> None:
        if projection_requested: parser.error('--codemod-project-findings requires --codemod-simulate')
    @classmethod
    def accepted_by(cls, command_type: type[CliCommand]) -> bool: return super().accepted_by(command_type) or command_type.accepts_apply_execution_mode()
    @classmethod
    def execute(cls, sequence: CodemodPlanSequence, snapshot: CodemodSourceSnapshot, presenter: CodemodPlanExecutionPresenter, *, drop_failing: bool=False) -> int:
        try: simulation = sequence.simulate_transactional(snapshot) if drop_failing else sequence.simulate(snapshot)
        except CodemodOperationPreflightError as error:
            presenter.present_operation_preflight_failure(error)
            return 1
        nothing_kept = simulation.is_empty_transactional_drop()
        if (applied := (cls.applies_changes and simulation.is_clean and (not nothing_kept))): simulation.apply()
        presenter.present_simulation(simulation, applied=applied)
        return 0 if simulation.is_clean and (not nothing_kept) else 1
@dataclass(frozen=True)
class CodemodCliExecution(CodemodSourceSnapshotRequired, CodemodPlanExecutionPresenter):
    source_snapshot_error_message: ClassVar[str] = '--codemod-preflight/--codemod-simulate/--codemod-apply require a codemod plan'
    parser: argparse.ArgumentParser
    args: argparse.Namespace
    source_snapshot: CodemodSourceSnapshot | None
    execution_request: CodemodPlanExecutionRequest
    workflow_scan: CodemodWorkflowScan | None = None
    def run(self) -> int | None: return None if not self.execution_request.mode.requested else self.execution_request.execute(self.required_source_snapshot(), self)
    def present_preflight(self, report: CodemodPlanPreflightReport) -> None: self.emit_preflight_report(report)
    def present_simulation(self, sequence_simulation: CodemodPlanSequenceSimulation, *, applied: bool) -> None:
        simulation = sequence_simulation.simulation
        snapshot = self.required_source_snapshot()
        architecture_guard_report = sequence_simulation.architecture_guard_report if self.execution_request.sequence.has_architecture_guards else None
        if not sequence_simulation.is_clean:
            if architecture_guard_report is None: raise RuntimeError('dirty codemod simulation requires architecture guards')
            self.emit_guard_failure(snapshot, simulation, architecture_guard_report)
        else: self.emit_success(snapshot, simulation, applied, architecture_guard_report, sequence_simulation)
    def present_operation_preflight_failure(self, error: CodemodOperationPreflightError) -> None: self.emit_preflight_failure(error)
    def emit_preflight_failure(self, error: CodemodOperationPreflightError) -> None:
        if self.execution_request.json_report_requested(self.args.json): print(json.dumps(json_report_object(CodemodPreflightFailurePayload(error.presented)), indent=2))
        else:
            for report in error.reports: print(f'Codemod preflight failed: {report.message}', file=sys.stderr)
    def emit_preflight_report(self, report: CodemodPlanPreflightReport) -> None: print(json.dumps(json_report_object(CodemodPlanPreflightPayload(report)), indent=2))
    def emit_guard_failure(self, snapshot: CodemodSourceSnapshot, simulation: CodemodSimulationReport, architecture_guard_report: ArchitectureGuardReport) -> None:
        if self.execution_request.json_report_requested(self.args.json):
            print(json.dumps(json_report_object(CodemodSimulationPayload(simulation, applied=False, post_guard_report=architecture_guard_report, unified_diff=self.unified_diff(snapshot, simulation))), indent=2))
        else: print(format_architecture_guard_markdown(architecture_guard_report))
    def emit_success(self, snapshot: CodemodSourceSnapshot, simulation: CodemodSimulationReport, applied: bool, architecture_guard_report: ArchitectureGuardReport | None, plan_sequence_simulation: CodemodPlanSequenceSimulation) -> None:
        if self.execution_request.json_report_requested(self.args.json):
            payload = json_report_object(CodemodSimulationPayload(simulation, applied=applied, post_guard_report=architecture_guard_report, unified_diff=self.optional_unified_diff(snapshot, simulation)))
            payload['plan_sequence_simulation'] = plan_sequence_simulation.execution_payload()
            if self.execution_request.finding_projection is not None:
                if self.workflow_scan is None: raise RuntimeError('projected findings require a completed workflow scan')
                if (projected_findings := self.execution_request.projected_finding_report(self.workflow_scan, simulation, source_sequence=plan_sequence_simulation.sequence)) is not None:
                    payload['projected_findings'] = json_report_object(projected_findings)
            print(json.dumps(payload, indent=2))
        else:
            print(f'Codemod apply complete: {simulation.applied_rewrite_count} rewrite(s), {len(simulation.changed_file_paths)} file(s).')
            for line in plan_sequence_simulation.transactional_detail_lines(): print(line)
    def optional_unified_diff(self, snapshot: CodemodSourceSnapshot, simulation: CodemodSimulationReport) -> str | None: return None if not self.execution_request.mode.unified_diff_requested else self.unified_diff(snapshot, simulation)
    @staticmethod
    def unified_diff(snapshot: CodemodSourceSnapshot, simulation: CodemodSimulationReport) -> str: return snapshot.unified_diff(simulation)
class CodemodExecutionMode(Enum):
    NONE = NoCodemodExecutionStrategy
    PREFLIGHT = PreflightCodemodExecutionStrategy
    SIMULATE = ApplyCodemodExecutionStrategy
    APPLY = ApplyCodemodExecutionStrategy
    def exact_recipe_execution(self, sequence: CodemodPlanSequence, *, projects_findings: bool) -> bool: return self.requested and (not projects_findings) and sequence.has_recipes and (not sequence.has_architecture_guards)
    strategy = AliasProperty('value')
    def accepted_by(self, command_type: type[CliCommand]) -> bool: return self.strategy.accepted_by(command_type)
    @classmethod
    def from_namespace(cls, args: argparse.Namespace, parser: argparse.ArgumentParser) -> CodemodExecutionMode:
        if len((selected := tuple((mode for mode, supplied in ((cls.PREFLIGHT, args.codemod_preflight), (cls.SIMULATE, args.codemod_simulate), (cls.APPLY, args.codemod_apply)) if supplied)))) > 1:
            parser.error('--codemod-preflight, --codemod-simulate, and --codemod-apply are mutually exclusive')
        return selected[0] if selected else cls.NONE
    requested = AliasProperty('strategy.requested')
    applies_changes = AliasProperty('strategy.applies_changes')
    unified_diff_requested = AliasProperty('strategy.unified_diff_requested')
    requires_json_report = AliasProperty('strategy.requires_json_report')
    def require_valid(self, parser: argparse.ArgumentParser, *, projection_requested: bool) -> None: self.strategy.require_valid(parser, projection_requested=projection_requested)
    def execute(self, sequence: CodemodPlanSequence, snapshot: CodemodSourceSnapshot, presenter: CodemodPlanExecutionPresenter, *, drop_failing: bool=False) -> int | None: return self.strategy.execute(sequence, snapshot, presenter, drop_failing=drop_failing)
CodemodPlanExecutionRequest = declare_record('CodemodPlanExecutionRequest', [('sequence', 'CodemodPlanSequence'), ('mode', 'CodemodExecutionMode'), ('finding_projection', 'CodemodFindingProjectionAuthority | None', None), ('drop_failing', 'bool', False)], namespace={'execute': lambda self, snapshot, presenter: self.mode.execute(self.sequence, snapshot, presenter, drop_failing=self.drop_failing), 'for_sequence': lambda self, sequence: replace(self, sequence=sequence), 'requires_finding_analysis': property(lambda self: not self.mode.requested or self.finding_projection is not None), 'json_report_requested': lambda self, json_flag: json_flag or self.mode.requires_json_report or self.finding_projection is not None, 'projected_finding_report': lambda self, workflow_scan, simulation, *, source_sequence=None, expected_removed_finding_ids=(): None if self.finding_projection is None else self.finding_projection.project(workflow_scan, simulation, source_sequence=source_sequence, expected_removed_finding_ids=expected_removed_finding_ids), 'exact_recipe_execution': property(lambda self: self.mode.exact_recipe_execution(self.sequence, projects_findings=self.finding_projection is not None))})
@dataclass(frozen=True)
class CodemodRecipePlanSourceFile(SourcePathCandidateAuthority):
    @classmethod
    def from_roots(cls, requested_path: str, roots: tuple[Path, ...], cwd: Path) -> CodemodRecipePlanSourceFile: return cls(requested_path=requested_path, candidate_set=SourcePathCandidateSet.from_paths(cls.candidate_paths_for(requested_path, roots, cwd)))
    def source_mapping_entry(self) -> tuple[str, str] | None: return None if (file_path := self.unique_existing_file_path()) is None else (self.requested_path, PythonModuleInputs.current().read_text(Path(file_path)))
    def unique_existing_file_path(self) -> str | None:
        inputs = PythonModuleInputs.current()
        paths_by_resolved_path: dict[Path, str] = {}
        for file_path in self.candidate_set.paths:
            if inputs.is_file((expanded_path := Path(file_path).expanduser())): paths_by_resolved_path.setdefault(inputs.normalized_path(expanded_path), expanded_path.as_posix())
        return None if len(paths_by_resolved_path) != 1 else tuple(paths_by_resolved_path.values())[0]
    @staticmethod
    def candidate_paths_for(requested_path: str, roots: tuple[Path, ...], cwd: Path) -> tuple[str, ...]: return (requested.as_posix(),) if (requested := Path(requested_path)).is_absolute() else tuple((path.as_posix() for path in dict.fromkeys((cwd / requested, *(root / requested for root in roots), requested))))
def codemod_recipe_plan_fast_source_snapshot_optional_snapshot(sequence: CodemodPlanSequence, roots: tuple[Path, ...], cwd: Path) -> CodemodSourceSnapshot | None:
    return None if sequence.requires_complete_source_snapshot else None if (source_by_path := codemod_recipe_plan_fast_source_snapshot_source_mapping(sequence, roots, cwd)) is None else CodemodSourceSnapshot.from_source_mapping(source_by_path, analysis_roots=roots)
def codemod_recipe_plan_fast_source_snapshot_source_mapping(sequence: CodemodPlanSequence, roots: tuple[Path, ...], cwd: Path) -> dict[str, str] | None: return None if len((entries := tuple(codemod_recipe_plan_fast_source_snapshot_source_mapping_entries(sequence, roots, cwd)))) != len(sequence.explicit_source_paths()) else dict(entries)
def codemod_recipe_plan_fast_source_snapshot_source_mapping_entries(sequence: CodemodPlanSequence, roots: tuple[Path, ...], cwd: Path) -> tuple[tuple[str, str], ...]:
    return tuple((entry for requested_path in sequence.explicit_source_paths() for entry in (CodemodRecipePlanSourceFile.from_roots(requested_path=requested_path, roots=roots, cwd=cwd).source_mapping_entry(),) if entry is not None))
CodemodScanQueryCliCommand = declare_record('CodemodScanQueryCliCommand', [('source_snapshot_error_message', 'ClassVar[str]', 'codemod scan query requires a source snapshot')], _bases=(CodemodScanCliCommand, CodemodSourceSnapshotRequired), namespace={'requires_source_snapshot': classmethod(lambda cls: True)})
class CodemodSynthesisExecutionCliCommand(NativeSourceCliCommand, CodemodPlanProducingCliCommand, CodemodScanQueryCliCommand):
    @classmethod
    def scan_detector_config(cls, args: argparse.Namespace, config: DetectorConfig) -> DetectorConfig:
        return replace(config, included_detector_ids=tuple(sorted(set(args.codemod_goal_detectors)))) if args.codemod_goal_detectors else replace(config, included_detector_ids=tuple(sorted(fast_local_codemod_detector_ids()))) if args.codemod_fast else config
    apply_flag: ClassVar[str] = '--codemod-apply'
    def explicit_owner_picks(self, findings: tuple[RefactorFinding, ...]) -> OwnerPicks | None: return self.execution_options.owner_picks
    def picked_findings(self, findings: tuple[RefactorFinding, ...]) -> tuple[RefactorFinding, ...]:
        explicit = self.explicit_owner_picks(findings)
        if self.args.require_owner_picks:
            if explicit is None: return findings
            picked, _report = explicit.applied(findings)
            return tuple(picked)
        picked, _report = OwnerPicks.with_defaults(findings, explicit=explicit, used_names=self._existing_declared_names()).applied(findings)
        return tuple(picked)
    @property
    def apply_command(self) -> str: return shlex.join(('nra', *ExecutionArgv.current(), self.apply_flag))
    def run(self) -> int: return self.synthesis_execution(self.required_source_snapshot(), self.picked_findings(tuple(self.findings))).run()
    def synthesis_execution(self, snapshot: CodemodSourceSnapshot, findings: tuple[RefactorFinding, ...]) -> CodemodSynthesisExecution:
        workflow_scan = CodemodWorkflowScan(modules=self.modules, findings=findings)
        return replace((execution := self.build_synthesis_execution(snapshot=snapshot, findings=findings, detector_ids=tuple(self.args.codemod_goal_detectors), workflow_scan=workflow_scan)), execution_request=self.execution_request.for_sequence(CodemodPlanSequence.from_document(execution.finding_plan.document)), summary_apply_command=None if self.args.json else self.apply_command)
    @abstractmethod
    def build_synthesis_execution(self, *, snapshot: CodemodSourceSnapshot, findings: tuple[RefactorFinding, ...], detector_ids: tuple[str, ...], workflow_scan: CodemodWorkflowScan) -> CodemodSynthesisExecution: raise NotImplementedError
    @classmethod
    def accepts_codemod_execution_mode(cls) -> bool: return True
CodemodSynthesizePlanCliCommand = declare_member('CodemodSynthesizePlanCliCommand', (CodemodSynthesisExecutionCliCommand,), command_id='codemod_synthesize_plan', requested=classmethod(lambda cls, args: args.codemod_synthesize_plan), build_synthesis_execution=lambda self, *, snapshot, findings, detector_ids, workflow_scan: FindingRecipePlanSynthesisExecution(snapshot=snapshot, execution_request=self.execution_request, plan_out=self.args.codemod_plan_out, workflow_scan=workflow_scan, plan=snapshot.plan_from_findings(findings, detector_ids=detector_ids), owner_picks_template_out=self.args.emit_owner_picks_template))
class CodemodFixCliCommand(CodemodSynthesizePlanCliCommand):
    command_id = 'codemod_fix'
    apply_flag = '--apply'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_fix_at is not None
    @classmethod
    def resolve_scan_outcome(cls, args: argparse.Namespace, cold_scan_analysis: ColdScanAnalysis, default_outcome: Callable[[], ScanAnalysisOutcome]) -> ScanAnalysisOutcome:
        return local_outcome if args.codemod_fix_at is not None and (parsed_anchor := _try_parse_fix_anchor(args.codemod_fix_at)) is not None and ((local_outcome := cold_scan_analysis.local_fix_anchor_outcome(parsed_anchor)) is not None) else default_outcome()
    def snapshot_for_targets(self, targets: tuple[RefactorFinding, ...]) -> CodemodSourceSnapshot: return self.source_snapshot if self.source_snapshot is not None else self.snapshot_builder.build_for_findings(targets) if self.snapshot_builder is not None else self.required_source_snapshot()
    def explicit_owner_picks(self, findings: tuple[RefactorFinding, ...]) -> OwnerPicks | None:
        if not self.args.codemod_fix_picks: return super().explicit_owner_picks(findings)
        named = {name: value for name, _equals, value in (pair.partition('=') for pair in self.args.codemod_fix_picks)}
        try: return OwnerPicks.from_named_values(findings, named)
        except ValueError as error: self.parser.error(str(error))
    @staticmethod
    def finding_line(finding: RefactorFinding) -> str: return f'  [{finding.detector_id}] P{finding.pattern_id.value} {finding.title}: {finding.summary}'
    def run(self) -> int:
        if (raw_target := self.args.codemod_fix_at) is None: self.parser.error('--codemod-fix-at requires a FILE:LINE anchor or finding stable_id')
        if (parsed_anchor := _try_parse_fix_anchor(raw_target)) is not None:
            anchor_label = str(parsed_anchor)
            if not (at_anchor := parsed_anchor.findings_at(self.findings)):
                print(f'No finding at {parsed_anchor}. Findings in this file: `nra {display_path(parsed_anchor.file_path)} --raw-findings`.')
                return 1
        else:
            anchor_label = raw_target
            if not (at_anchor := findings_matching_stable_id(self.findings, raw_target)):
                print(f'No finding matching stable_id `{raw_target}`. List findings with `nra {display_path(self.roots[0])} --raw-findings`.')
                return 1
            if len(at_anchor) > 1 and all((f.stable_id != raw_target for f in at_anchor)):
                print(f'{len(at_anchor)} findings match prefix `{raw_target}`; pass a longer stable_id:')
                for finding in at_anchor: print(f'  {finding.stable_id}  {self.finding_line(finding).strip()}')
                return 2
        fixable = codemod_detector_ids()
        if not (detector_ids := tuple(dict.fromkeys((finding.detector_id for finding in at_anchor if finding.detector_id in fixable)))):
            print(f'No codemod fixes the finding(s) at {anchor_label}; fix at the owner:')
            for finding in at_anchor: print(self.finding_line(finding))
            return 1
        if len(detector_ids) > 1:
            print(f'{len(at_anchor)} findings at {anchor_label}; pick one:')
            for finding in at_anchor:
                print(self.finding_line(finding))
                print('      fix: ' + ((parsed_anchor.command(detector_id=finding.detector_id) if parsed_anchor is not None else f'nra fix --finding-id {finding.stable_id}') if finding.detector_id in fixable else 'no codemod; fix at the owner'))
            return 2
        targets = tuple((finding for finding in at_anchor if finding.detector_id == detector_ids[0]))
        execution = self.synthesis_execution(self.snapshot_for_targets(targets), self.picked_findings(targets))
        return 1 if (exit_code := execution.run()) == 0 and (not execution.finding_plan.document.has_recipes) else exit_code
CodemodSynthesizeClassPlanCliCommand = declare_member('CodemodSynthesizeClassPlanCliCommand', (CodemodSynthesisExecutionCliCommand,), command_id='codemod_synthesize_class_plan', requested=classmethod(lambda cls, args: args.codemod_synthesize_class_plan), build_synthesis_execution=lambda self, *, snapshot, findings, detector_ids, workflow_scan: FindingRecipeClassPlanSynthesisExecution(snapshot=snapshot, execution_request=self.execution_request, plan_out=self.args.codemod_plan_out, workflow_scan=workflow_scan, report=codemod_class_plan_from_findings(findings, root=self.roots[0], selector_context=snapshot, detector_ids=detector_ids), owner_picks_template_out=self.args.emit_owner_picks_template))
@dataclass(frozen=True, kw_only=True)
class CodemodSynthesisExecution(CodemodPlanExecutionPresenter):
    snapshot: CodemodSourceSnapshot
    execution_request: CodemodPlanExecutionRequest
    plan_out: Path | None
    workflow_scan: CodemodWorkflowScan
    owner_picks_template_out: Path | None = None
    summary_apply_command: str | None = None
    @property
    @abstractmethod
    def finding_plan(self) -> FindingRecipePlan: raise NotImplementedError
    @abstractmethod
    def unexecuted_payload(self) -> JsonObject: raise NotImplementedError
    @abstractmethod
    def preflight_payload(self, report: CodemodPlanPreflightReport) -> JsonObject: raise NotImplementedError
    @abstractmethod
    def simulation_result_payload(self, simulation: FindingRecipePlanSimulation) -> JsonObject: raise NotImplementedError
    def simulation_payload(self, simulation: FindingRecipePlanSimulation, *, applied: bool) -> JsonObject: return {**self.simulation_result_payload(simulation), 'applied': applied, 'unified_diff': self.snapshot.unified_diff(simulation.simulation)}
    def operation_preflight_failure_payload(self, error: CodemodOperationPreflightError) -> JsonObject: return {**self.unexecuted_payload(), **json_report_object(CodemodPreflightFailurePayload(error.presented))}
    def with_projected_findings(self, payload: JsonObject, report: CodemodProjectedFindingReport) -> JsonObject: return {**payload, 'projected_findings': json_report_object(report)}
    def _emit_application_blocked(self, synthesis_report: FindingRecipeSynthesisReport) -> int:
        print(json.dumps({**self.unexecuted_payload(), 'application_blocked': True, 'application_block_reason': synthesis_report.application_block_reason}, indent=2))
        return 1
    def run(self) -> int:
        synthesis_report = self.finding_plan.report
        if self.summary_apply_command is not None: print(finding_recipe_plan_summary_render(self.finding_plan, self.summary_apply_command, self.execution_request.mode.applies_changes, 20))
        if self.owner_picks_template_out is not None:
            write_cli_json_artifact(self.owner_picks_template_out, OwnerPicks.template_payload(self.workflow_scan.findings, {record.finding_id: record.reason for record in synthesis_report.records if NeededInput.OWNER_PICK in record.needs}))
        if self.execution_request.mode.applies_changes and self.finding_plan.application_blocked: return self._emit_application_blocked(synthesis_report)
        if self.plan_out is not None:
            if (exportable := self.finding_plan.exportable_plan_document) is None: return self._emit_application_blocked(synthesis_report)
            write_cli_json_artifact(self.plan_out, json_report_object(exportable))
        if not self.execution_request.mode.requested:
            print(json.dumps(self.unexecuted_payload(), indent=2))
            return 0
        if not self.finding_plan.document.has_recipes:
            print(json.dumps({**self.unexecuted_payload(), 'applied': False, 'unified_diff': ''}, indent=2))
            if self.summary_apply_command is not None: print('Nothing applied: 0 executable recipe(s) proved (see synthesis_report refusal reasons above).')
            return 1
        if (exit_code := self.execution_request.execute(self.snapshot, self)) is None: raise RuntimeError('requested synthesized execution returned no exit code')
        return exit_code
    def present_preflight(self, report: CodemodPlanPreflightReport) -> None: print(json.dumps(self.preflight_payload(report), indent=2))
    def present_simulation(self, sequence_simulation: CodemodPlanSequenceSimulation, *, applied: bool) -> None:
        simulation = FindingRecipePlanSimulation.from_sequence_simulation(self.finding_plan, sequence_simulation)
        payload = self.simulation_payload(simulation, applied=applied)
        if (projected_findings := self.execution_request.projected_finding_report(self.workflow_scan, simulation.simulation, source_sequence=sequence_simulation.sequence, expected_removed_finding_ids=simulation.plan.expected_removed_finding_ids)) is not None:
            payload = self.with_projected_findings(payload, projected_findings)
        print(json.dumps(payload, indent=2))
        if self.summary_apply_command is not None and applied:
            written = sorted((display_path(path) for path in simulation.simulation.changed_file_paths))
            print(f"Applied: wrote {', '.join(written) or 'no files'}.")
        if self.summary_apply_command is not None:
            for line in sequence_simulation.transactional_detail_lines(): print(line)
    def present_operation_preflight_failure(self, error: CodemodOperationPreflightError) -> None: print(json.dumps(self.operation_preflight_failure_payload(error), indent=2))
FindingRecipePlanSynthesisExecution = declare_record('FindingRecipePlanSynthesisExecution', [('plan', 'FindingRecipePlan')], _bases=(CodemodSynthesisExecution,), namespace={'finding_plan': AliasProperty[FindingRecipePlan]('plan'), 'unexecuted_payload': lambda self: self.plan.resilient_json_payload(), 'preflight_payload': lambda self, report: json_report_object(FindingRecipePlanPreflight(plan=self.plan, preflight_report=report)), 'simulation_result_payload': lambda self, simulation: json_report_object(simulation)})
@dataclass(frozen=True)
class FindingRecipeClassPlanSynthesisExecution(CodemodSynthesisExecution):
    report: FindingRecipeClassPlanReport
    finding_plan = AliasProperty[FindingRecipePlan]('report.finding_plan')
    def unexecuted_payload(self) -> JsonObject: return json_report_object(self.report)
    def preflight_payload(self, report: CodemodPlanPreflightReport) -> JsonObject: return {**json_report_object(self.report), 'preflight_report': json_report_object(report), 'is_clean': report.is_clean}
    def simulation_result_payload(self, simulation: FindingRecipePlanSimulation) -> JsonObject: return {**json_report_object(self.report), 'simulation_result': json_report_object(simulation)}
    def with_projected_findings(self, payload: JsonObject, report: CodemodProjectedFindingReport) -> JsonObject: return {**super().with_projected_findings(payload, report), 'class_plan_projected_deltas': json_report_object(report.class_plan_delta_report(self.report))}
class CodemodSourceIndexCliCommand(CodemodScanQueryCliCommand):
    command_id = 'codemod_source_index'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_source_index
    @classmethod
    def requires_analysis(cls) -> bool: return False
    def run(self) -> int:
        print(json.dumps(json_report_object(self.required_source_snapshot().source_index_report()), indent=2))
        return 0
class CodemodSelectorQueryCliCommand(CodemodScanQueryCliCommand):
    report_factory: ClassVar[CodemodSelectorReportFactory | None] = None
    def run(self) -> int:
        snapshot = self.required_source_snapshot()
        try: selector = load_codemod_target_selector(self.selector_path)
        except (OSError, json.JSONDecodeError, ValueError) as error: self.parser.error(str(error))
        print(json.dumps(self.payload_for_selector(snapshot, selector), indent=2))
        return 0
    @property
    @abstractmethod
    def selector_path(self) -> Path: raise NotImplementedError
    def payload_for_selector(self, snapshot: CodemodSourceSnapshot, selector: CodemodTargetSelector) -> JsonObject:
        if self.report_factory is None: raise NotImplementedError(f'{type(self).__name__} must declare a report factory or override payload_for_selector')
        return json_report_object(self.report_factory(snapshot, selector))
CodemodResolveSelectorCliCommand = declare_member('CodemodResolveSelectorCliCommand', (CodemodSelectorQueryCliCommand,), command_id='codemod_resolve_selector', report_factory=staticmethod(CodemodSourceSnapshot.resolve_selector), requested=classmethod(lambda cls, args: args.codemod_resolve_selector is not None), selector_path=AliasProperty[Path]('args.codemod_resolve_selector'))
CodemodTargetSourceCliCommand = declare_member('CodemodTargetSourceCliCommand', (CodemodSelectorQueryCliCommand,), command_id='codemod_target_source', report_factory=staticmethod(CodemodSourceSnapshot.target_source_report), requested=classmethod(lambda cls, args: args.codemod_target_source is not None), selector_path=AliasProperty[Path]('args.codemod_target_source'))
class CodemodRefactorGoalCliCommand(CodemodPlanConsumingCliCommand, CodemodPlanProducingCliCommand, CodemodScanCliCommand):
    command_id = 'codemod_refactor_goal'
    @classmethod
    def requested(cls, args: argparse.Namespace) -> bool: return args.codemod_refactor_goal is not None
    @classmethod
    def requires_parsed_modules(cls) -> bool: return True
    @classmethod
    def scan_policy(cls, args: argparse.Namespace, policy: PythonSourcePathPolicy, roots: tuple[Path, ...], config: DetectorConfig) -> PythonSourcePathPolicy: return FindingRecipeSynthesizer.scan_policy_for_concept(codemod_refactor_concept_from_args(args), policy, roots, config)
    def run(self) -> int:
        if self.execution_request.sequence.has_recipes: self.parser.error('--codemod-refactor-goal accepts guard-only --codemod-plan input')
        try: migration_type = codemod_refactor_concept_from_args(self.args)
        except ValueError as error: self.parser.error(str(error))
        report = CodemodRefactorGoalRunner(resolved_dir=self.parse_cache_dir, enabled=self.args.use_parse_cache, roots=self.roots, report_roots=self.report_roots, config=self.config, analysis_workers=self.args.analysis_workers, guard_suite=self.execution_request.sequence.guard_suite, dry_run=not self.execution_request.mode.applies_changes, initial_scan=CodemodWorkflowScan(modules=self.modules, findings=self.findings), migration_type=migration_type, trajectory_budget=CodemodRefactorTrajectoryBudget(max_depth=self.args.codemod_goal_max_stages, max_states=self.args.codemod_goal_max_states, recipe_frontier=FindingRecipeFrontierBudget(max_candidate_batches=self.args.codemod_goal_max_branches)), owner_picks=(None if self.args.codemod_owner_picks is None else OwnerPicks.read(self.args.codemod_owner_picks)) if self.args.require_owner_picks else OwnerPicks.with_defaults(self.findings, explicit=None if self.args.codemod_owner_picks is None else OwnerPicks.read(self.args.codemod_owner_picks), used_names=self._existing_declared_names())).run()
        replay_plan_payload = json_report_object(report.replay_sequence)
        if report.stop_reason.completed and self.args.codemod_plan_out is not None: write_cli_json_artifact(self.args.codemod_plan_out, replay_plan_payload)
        if self.args.json: print(json.dumps(json_report_object(report), indent=2))
        else: print(format_codemod_refactor_goal_markdown(report))
        return 0 if report.stop_reason.completed else 1
    @classmethod
    def accepts_apply_execution_mode(cls) -> bool: return True
ScanAnalysisOutcome = declare_record('ScanAnalysisOutcome', [('modules', 'ParsedModuleSet'), ('findings', 'list[RefactorFinding]'), ('parse_seconds', 'float'), ('analysis_seconds', 'float'), ('semantic_descent_graph', 'SemanticDescentGraphHolding')], _bases=(ABC,), namespace={'timing': lambda self, timing: timing, 'reporting': lambda self, builder: builder, 'execution_plan': lambda self, root, report_roots, cache: build_refactor_execution_plan(self.findings, root), 'source_snapshot': lambda self, eligibility, analysis_cache_dir, *, collected_family_cache_dir=None: self.source_snapshot_for_findings(self.findings, eligibility, analysis_cache_dir, collected_family_cache_dir=collected_family_cache_dir), 'source_snapshot_for_findings': lambda self, findings, eligibility, analysis_cache_dir, *, collected_family_cache_dir=None: CodemodSourceSnapshot.from_modules(self.modules, findings)})
CacheStatusOutcome = declare_record('CacheStatusOutcome', [('analysis_cache_status', 'type[AnalysisCacheStatus]')], _bases=(ScanAnalysisOutcome,), namespace={'timing': lambda self, timing: replace(timing, analysis_cache_status=self.analysis_cache_status)})
IdentifiedOutcome = declare_record('IdentifiedOutcome', [('cache_identity', 'AnalysisCacheIdentity')], _bases=(ScanAnalysisOutcome,), namespace={'execution_plan': lambda self, root, report_roots, cache: cache.load_execution_plan((identity := AnalysisExecutionPlanCacheIdentity.from_analysis_identity(self.cache_identity, root, report_roots))).cached_or_build_plan(root, identity, self, cache)})
@dataclass(frozen=True)
class ReportedScanStatusOutcome(ScanAnalysisOutcome):
    scan_status: JsonScanStatus
    def reporting(self, builder: JsonPayloadBuilder) -> JsonPayloadBuilder: return replace(builder, scan_status=self.scan_status)
    def source_snapshot_for_findings(self, findings: Sequence[RefactorFinding], eligibility: SourceSnapshotCacheEligibility, analysis_cache_dir: Path | None, *, collected_family_cache_dir: Path | None=None) -> CodemodSourceSnapshot: raise RuntimeError(f'{type(self).__name__} retains no parsed modules for a source snapshot')
ServedScan = declare_record('ServedScan', _bases=(CacheStatusOutcome, IdentifiedOutcome, ReportedScanStatusOutcome))
@dataclass(frozen=True)
class ServedScanWithSourceContext(ServedScan):
    source_context: CodemodSourceContext
    def source_snapshot_for_findings(self, findings: Sequence[RefactorFinding], eligibility: SourceSnapshotCacheEligibility, analysis_cache_dir: Path | None, *, collected_family_cache_dir: Path | None=None) -> CodemodSourceSnapshot:
        return self.source_context.snapshot_for_findings(findings, collected_family_cache_dir=collected_family_cache_dir) if eligibility.can_use_cached_source_context else super().source_snapshot_for_findings(findings, eligibility, analysis_cache_dir, collected_family_cache_dir=collected_family_cache_dir)
@dataclass(frozen=True)
class LocalTargetFirstScanOutcome(CacheStatusOutcome):
    cold_scan: ColdScanAnalysis
    def source_snapshot_for_findings(self, findings: Sequence[RefactorFinding], eligibility: SourceSnapshotCacheEligibility, analysis_cache_dir: Path | None, *, collected_family_cache_dir: Path | None=None) -> CodemodSourceSnapshot:
        StructuralProgress(f'Parsing repository modules for target fix ({len(findings)} finding(s))').publish()
        return CodemodSourceSnapshot.from_modules(self.cold_scan.parsed().modules, findings)
@dataclass(frozen=True)
class DeferredSourceSnapshotBuilder:
    scan_outcome: ScanAnalysisOutcome
    eligibility: SourceSnapshotCacheEligibility
    analysis_cache_dir: Path | None
    collected_family_cache_dir: Path | None
    writable_roots: tuple[Path, ...]
    def build_for_all(self) -> CodemodSourceSnapshot: return self.build_for_findings(self.scan_outcome.findings)
    def build_for_findings(self, findings: Sequence[RefactorFinding]) -> CodemodSourceSnapshot:
        if len((modules := self.scan_outcome.modules).modules) >= 128:
            for module in modules.modules:
                module.release_transient_ast_caches()
                module.release_family_batches(keep=(AstTargetDigestFamily,))
            gc.collect()
            release_process_heap_pages()
        StructuralProgress(f'Building source snapshot ({len(modules.modules)} modules, {len(findings)} target finding(s))').publish()
        snapshot = self.scan_outcome.source_snapshot_for_findings(findings, self.eligibility, self.analysis_cache_dir, collected_family_cache_dir=self.collected_family_cache_dir)
        return snapshot.with_writable_roots(self.writable_roots) if self.writable_roots else snapshot
FocusedLocalScan = declare_record('FocusedLocalScan', _bases=(CacheStatusOutcome, ReportedScanStatusOutcome))
CompactGlobalScan = declare_record('CompactGlobalScan', _bases=(CacheStatusOutcome, IdentifiedOutcome, ReportedScanStatusOutcome))
FullScan = declare_record('FullScan', _bases=(CacheStatusOutcome, IdentifiedOutcome))
UnpersistedFullScan = declare_record('UnpersistedFullScan', _bases=(CacheStatusOutcome,))
UnanalysedScan = declare_record('UnanalysedScan', _bases=(ScanAnalysisOutcome,))
@dataclass(frozen=True)
class ColdScanAnalysis:
    args: argparse.Namespace
    roots: tuple[Path, ...]
    config: DetectorConfig
    path_scope: AnalysisPathScope
    parse_cache_dir: Path | None
    source_policy: PythonSourcePathPolicy
    analysis_cache_dir: Path | None
    json_sections: JsonPayloadSections
    preparse_cache_policy: JsonSummaryPreparseCachePolicy
    cold_outcome_method: Callable[[ColdScanAnalysis], ScanAnalysisOutcome]
    focused_loop_cold_policy: FocusedLoopColdAnalysisPolicy
    semantic_descent_cache_context: SemanticDescentGraphCacheContext
    semantic_descent_analysis_source: SemanticDescentGraphAnalysisSource
    @property
    def target(self) -> ScanTarget: return ScanTarget(self.roots, self.source_policy)
    def outcome(self) -> ScanAnalysisOutcome: return self._focused_local() if self.focused_loop_cold_policy.enabled else self.cold_outcome_method(self)
    def compact_or_full(self) -> ScanAnalysisOutcome:
        if self.preparse_cache_policy.compact_analysis_compatible and DetectorTypePartition(default_detector_types_for_analysis()).compact_global_complete:
            held: SemanticDescentGraphHolding = NO_HELD_GRAPH
            if self.args.json and self.json_sections.semantic_descent_graph: held = self.semantic_descent_cache_context.held_graph()
            return held.answer(CompactGlobalAnalysis(self))
        return self.full()
    def local_fix_anchor_outcome(self, parsed_anchor: FixAnchor) -> ScanAnalysisOutcome | None:
        if not parsed_anchor.file_path.is_file(): return None
        local_detector_types = DetectorTypePartition(default_detector_types_for_analysis()).detector_types_for(DetectorCacheGranularity.PER_MODULE)
        local_detector_ids = {detector_type.detector_id for detector_type in local_detector_types}
        requested_ids = self.config.included_detector_ids
        local_only_request = bool(requested_ids) and set(requested_ids).issubset(local_detector_ids)
        if requested_ids and (not set(requested_ids) & local_detector_ids): return None
        parse_started = perf_counter()
        local_modules = parse_python_module_roots((parsed_anchor.file_path,), cache_dir=self.parse_cache_dir, use_parse_cache=self.args.use_parse_cache, source_policy=self.source_policy)
        parse_seconds = round(perf_counter() - parse_started, 3)
        if not local_modules.modules: return None
        analysis_started = perf_counter()
        findings: list[RefactorFinding] = []
        module_cache_statuses: list[type[AnalysisCacheStatus]] = []
        for local_module in local_modules:
            module_result = analyze_module_detector_types_with_cache(local_module, self.config, detector_types=local_detector_types, presentation_roots=self.roots, analysis_cache_dir=self.analysis_cache_dir)
            findings.extend(module_result.findings)
            module_cache_statuses.append(module_result.cache_status)
        analysis_seconds = round(perf_counter() - analysis_started, 3)
        at_anchor = parsed_anchor.findings_at(findings)
        fixable = codemod_detector_ids()
        return None if not local_only_request and (not any((finding.detector_id in fixable for finding in at_anchor))) else LocalTargetFirstScanOutcome(modules=local_modules, findings=findings, parse_seconds=parse_seconds, analysis_seconds=analysis_seconds, semantic_descent_graph=NO_HELD_GRAPH, analysis_cache_status=AnalysisCacheStatus.combine(module_cache_statuses), cold_scan=self)
    def _focused_local(self) -> ScanAnalysisOutcome:
        detector_types = default_detector_types_for_analysis()
        local_detector_types = DetectorTypePartition(detector_types).detector_types_for(DetectorCacheGranularity.PER_MODULE)
        parse_elapsed = 0.0
        analysis_elapsed = 0.0
        findings = []
        module_cache_statuses: list[type[AnalysisCacheStatus]] = []
        source_file_count = 0
        seen_report_paths: set[Path] = set()
        for report_root in self.path_scope.report_roots:
            if (normalized_report_path := report_root.resolve()) in seen_report_paths: continue
            seen_report_paths.add(normalized_report_path)
            started = perf_counter()
            local_modules = parse_python_module_roots((report_root,), cache_dir=self.parse_cache_dir, use_parse_cache=self.args.use_parse_cache, source_policy=self.source_policy)
            parse_elapsed += perf_counter() - started
            source_file_count += len(local_modules)
            started = perf_counter()
            for local_module in local_modules:
                module_result = analyze_module_detector_types_with_cache(local_module, self.config, detector_types=local_detector_types, presentation_roots=self.roots, analysis_cache_dir=self.analysis_cache_dir)
                findings.extend(module_result.findings)
                module_cache_statuses.append(module_result.cache_status)
            analysis_elapsed += perf_counter() - started
            del local_modules
        return FocusedLocalScan(modules=ParsedModuleSet(()), findings=sort(findings), parse_seconds=round(parse_elapsed, 3), analysis_seconds=round(analysis_elapsed, 3), semantic_descent_graph=NO_HELD_GRAPH, analysis_cache_status=AnalysisCacheStatus.combine(module_cache_statuses), scan_status=JsonScanStatus(mode=JsonScanMode.focused_local_partial, analyzed_detector_count=len(local_detector_types), omitted_detector_count=len(detector_types) - len(local_detector_types), source_file_count=source_file_count))
    def compact_global(self, include_semantic_descent_graph: bool) -> CompactPathAnalysisResult:
        return analyze_compact_roots_with_cache(self.roots, self.config, cache_dir=self.parse_cache_dir, analysis_cache_dir=self.analysis_cache_dir, use_parse_cache=self.args.use_parse_cache, parse_workers=self.args.parse_workers, source_policy=self.source_policy, report_scope=self.path_scope, include_semantic_descent_graph=include_semantic_descent_graph)
    def parsed(self) -> UnanalysedScan:
        return UnanalysedScan(modules=parse_python_module_roots(self.roots, cache_dir=self.parse_cache_dir, use_parse_cache=self.args.use_parse_cache, source_policy=self.source_policy), findings=[], parse_seconds=round(perf_counter() - perf_counter(), 3), analysis_seconds=0.0, semantic_descent_graph=NO_HELD_GRAPH)
    def full(self) -> ScanAnalysisOutcome:
        parsed = self.parsed()
        started = perf_counter()
        analysis_result = analyze_modules_with_cache(self.roots, parsed.modules, self.config, analysis_cache_dir=self.analysis_cache_dir, analysis_workers=self.args.analysis_workers, source_policy=self.source_policy, semantic_descent_source=self.semantic_descent_analysis_source, report_scope=self.path_scope)
        for module in parsed.modules.modules:
            module.release_transient_ast_caches()
            module.release_family_batches(keep=(CompactModuleClassProjectionFamily,))
        if len(parsed.modules.modules) >= 64:
            flush_family_sqlite_stores()
            gc.collect()
            release_process_heap_pages()
        return analysis_result.answer(FullScanOutcome(replace(parsed, analysis_seconds=round(perf_counter() - started, 3)), self.path_scope))
@dataclass(frozen=True)
class FullScanOutcome(AnalysisResultQuestion[ScanAnalysisOutcome]):
    parsed: UnanalysedScan
    path_scope: AnalysisPathScope
    def _full_scan(self, findings: list[RefactorFinding], cache_status: type[AnalysisCacheStatus], cache_identity: AnalysisCacheIdentity) -> ScanAnalysisOutcome:
        return FullScan(modules=(parsed := self.parsed).modules, findings=self.path_scope.filter_findings(findings), parse_seconds=parsed.parse_seconds, analysis_seconds=parsed.analysis_seconds, semantic_descent_graph=parsed.semantic_descent_graph, analysis_cache_status=cache_status, cache_identity=cache_identity)
    def persisted(self, result: PersistedAnalysisResult) -> ScanAnalysisOutcome: return self._full_scan(result.findings, result.cache_status, result.cache_identity)
    def reused(self, result: ReusedCacheResult) -> ScanAnalysisOutcome: return self._full_scan(result.findings, result.cache_status, result.cache_identity)
    def unpersisted(self, result: UnpersistedAnalysisResult) -> ScanAnalysisOutcome:
        return UnpersistedFullScan(modules=(parsed := self.parsed).modules, findings=self.path_scope.filter_findings(result.findings), parse_seconds=parsed.parse_seconds, analysis_seconds=parsed.analysis_seconds, semantic_descent_graph=parsed.semantic_descent_graph, analysis_cache_status=result.cache_status)
@dataclass(frozen=True)
class CompactGlobalAnalysis(SemanticDescentGraphQuestion[ScanAnalysisOutcome]):
    cold: ColdScanAnalysis
    def held(self, graph: SemanticDescentGraph) -> ScanAnalysisOutcome: return self._outcome(self.cold.compact_global(False), HeldSemanticDescentGraph(graph))
    def absent(self) -> ScanAnalysisOutcome:
        compact_result = self.cold.compact_global(self.cold.args.json and self.cold.json_sections.semantic_descent_graph)
        compact_result.semantic_descent_graph.store_into(self.cold.semantic_descent_cache_context)
        return self._outcome(compact_result, compact_result.semantic_descent_graph)
    def _outcome(self, compact_result: CompactPathAnalysisResult, graph: SemanticDescentGraphHolding) -> ScanAnalysisOutcome:
        return CompactGlobalScan(modules=ParsedModuleSet(()), findings=compact_result.findings, parse_seconds=round(compact_result.preparation_seconds, 3), analysis_seconds=round(compact_result.analysis_seconds, 3), semantic_descent_graph=graph, analysis_cache_status=compact_result.cache_status, cache_identity=compact_result.cache_identity, scan_status=JsonScanStatus.exact_compact_global(len(default_detector_types_for_analysis()), compact_result.cache_identity, self.cold.target))
@dataclass(frozen=True)
class FastCacheScan(FastCacheQuestion[ScanAnalysisOutcome]):
    cold: ColdScanAnalysis
    started: float
    source_context_cache_lookup_enabled: bool
    def exact(self, result: ExactCacheHit) -> ScanAnalysisOutcome: return self._served(result, JsonScanStatus.exact_cache(result.cache_identity, self.cold.target))
    def partial(self, result: PartialCacheReuse) -> ScanAnalysisOutcome:
        detector_types = default_detector_types_for_analysis()
        analyzed_detector_count = len(EvidenceLocalPartialDetectorSelection.from_detector_types(detector_types).rerun_detector_family)
        return self._served(result, JsonScanStatus(mode=JsonScanMode.focused_cache_partial, analyzed_detector_count=analyzed_detector_count, omitted_detector_count=len(detector_types) - analyzed_detector_count, source_file_count=len(result.cache_identity.source_files)))
    def miss(self) -> ScanAnalysisOutcome: return self.cold.outcome()
    def _served(self, result: ReusedCacheResult, scan_status: JsonScanStatus) -> ScanAnalysisOutcome:
        served = ServedScan(modules=ParsedModuleSet(()), findings=self.cold.path_scope.filter_findings(result.findings), parse_seconds=0.0, analysis_seconds=0.0, semantic_descent_graph=result.semantic_descent_graph, analysis_cache_status=result.cache_status, cache_identity=result.cache_identity, scan_status=scan_status)
        if not self.source_context_cache_lookup_enabled: return replace(served, analysis_seconds=round(perf_counter() - self.started, 3))
        lookup = codemod_source_context_cache_load(self.cold.analysis_cache_dir, result.cache_identity)
        return ServedScanWithSourceContext(modules=served.modules, findings=served.findings, parse_seconds=0.0, analysis_seconds=round(perf_counter() - self.started, 3), semantic_descent_graph=served.semantic_descent_graph, analysis_cache_status=served.analysis_cache_status, cache_identity=served.cache_identity, scan_status=scan_status, source_context=source_context) if (source_context := lookup.status.cached_execution_plan(lookup.context)) is not None else FullScanOutcome(replace(self.cold.parsed(), analysis_seconds=round(perf_counter() - self.started, 3), semantic_descent_graph=served.semantic_descent_graph), self.cold.path_scope).reused(result)
@TypeCheckerTimingLedger.scope()
@heavy_run
def _main_without_deadline(invocation: CliArguments) -> int:
    selected_command_type = invocation.selected_command_type
    codemod_execution_mode = invocation.execution_mode
    if selected_command_type is not None and (early_exit_code := selected_command_type.run_before_scan(invocation)) is not None: return early_exit_code
    with invocation.installed_module_cache(): return _scan_main(invocation, selected_command_type, codemod_execution_mode)
def _scan_main(invocation: CliArguments, selected_command_type: type[CliCommand] | None, codemod_execution_mode: CodemodExecutionMode) -> int:
    parser, args = (invocation.parser, invocation.args)
    config = invocation.detector_config
    json_payload_profile = invocation.execution_options.json_payload_profile
    codemod_requested = args.codemod_plan is not None or codemod_execution_mode.requested or selected_command_type is not None
    if args.codemod_continuation_plan_out is not None and (not args.codemod_project_findings): parser.error('--codemod-continuation-plan-out requires --codemod-project-findings')
    if args.codemod_project_source_index and (not args.codemod_project_findings): parser.error('--codemod-project-source-index requires --codemod-project-findings')
    codemod_plan_sequence = invocation.codemod_plan_sequence
    if codemod_execution_mode.requested and selected_command_type is None and (not codemod_plan_sequence.requires_source_snapshot): parser.error('codemod execution requires --codemod-plan')
    if codemod_requested and args.import_lean_export is not None: parser.error('--codemod-* options require parsed Python source paths')
    path_scope = invocation.path_scope
    roots = path_scope.analysis_roots
    root = path_scope.primary_analysis_root
    parse_cache_dir = invocation.configured_parse_cache_dir
    if args.use_parse_cache and args.cache_dir is None: maintain_default_cache()
    parse_cache = invocation.execution_options.parse_cache
    analysis_cache_dir = parse_cache.analysis_cache_dir
    source_policy = invocation.source_policy
    semantic_descent_cache_context = SemanticDescentGraphCacheContext.from_parse_cache(roots, parse_cache, source_policy)
    semantic_descent_analysis_source = SemanticDescentGraphAnalysisSource(cache_context=semantic_descent_cache_context)
    codemod_execution_request = CodemodPlanExecutionRequest(sequence=codemod_plan_sequence, mode=codemod_execution_mode, finding_projection=CodemodFindingProjectionAuthority(config=config, scope=path_scope, analysis_workers=args.analysis_workers, semantic_descent_source=semantic_descent_analysis_source, include_source_index=args.codemod_project_source_index, continuation_artifact=CodemodContinuationPlanArtifact(args.codemod_continuation_plan_out)) if args.codemod_project_findings else None, drop_failing=args.drop_failing)
    if selected_command_type is not None:
        scan_analysis_required = selected_command_type.requires_analysis()
        resolve_command_scan = selected_command_type.resolve_scan_outcome
    else:
        scan_analysis_required = codemod_execution_request.requires_finding_analysis
        resolve_command_scan = CliCommand.resolve_scan_outcome
    cold_outcome_method: Callable[[ColdScanAnalysis], ScanAnalysisOutcome] = ColdScanAnalysis.compact_or_full
    if not scan_analysis_required: cold_outcome_method = ColdScanAnalysis.parsed
    elif codemod_requested: cold_outcome_method = ColdScanAnalysis.full
    writable_roots = AnalysisPathScope.writable_roots_for(invocation.requested_paths, tuple((ExecutionWorkingDirectory.resolve(path) for path in args.context_roots)), auto_context=True, mutate_siblings=bool(args.mutate_siblings))
    fast_codemod_source_snapshot = None
    if codemod_execution_request.exact_recipe_execution and (not args.include_structural_overlap) and (args.import_lean_export is None) and (selected_command_type is None) and ((fast_codemod_source_snapshot := codemod_recipe_plan_fast_source_snapshot_optional_snapshot(codemod_execution_request.sequence, roots, ExecutionWorkingDirectory.current())) is not None) and writable_roots:
        fast_codemod_source_snapshot = fast_codemod_source_snapshot.with_writable_roots(writable_roots)
    if fast_codemod_source_snapshot is not None and (fast_codemod_execution_result := CodemodCliExecution(parser=parser, args=args, source_snapshot=fast_codemod_source_snapshot, execution_request=codemod_execution_request).run()) is not None:
        return fast_codemod_execution_result
    source_snapshot_cache_eligibility = SourceSnapshotCacheEligibility(include_structural_overlap=args.include_structural_overlap, codemod_plan_sequence=codemod_plan_sequence, codemod_command_type=selected_command_type)
    if args.import_lean_export is None:
        preparse_cache_policy = JsonSummaryPreparseCachePolicy(json_enabled=args.json, payload_profile=json_payload_profile, structural_overlap_enabled=args.include_structural_overlap, parsed_modules_required=source_snapshot_cache_eligibility.requires_parsed_modules, analysis_cache_dir=analysis_cache_dir, focused_report_filter=path_scope.has_report_filter)
        preparse_cache_mode = preparse_cache_policy.mode
        focused_loop_cold_policy = FocusedLoopColdAnalysisPolicy(json_enabled=args.json, payload_profile=json_payload_profile, has_report_filter=path_scope.has_report_filter, auto_context_enabled=True, explicit_context_roots=bool(args.context_roots), requires_full_analysis=args.include_structural_overlap or preparse_cache_policy.parsed_modules_required or args.include_execution_plan or args.include_plans or args.plans_only or codemod_requested)
        source_context_cache_lookup_enabled = source_snapshot_cache_eligibility.can_use_cached_source_context and analysis_cache_dir is not None and args.use_parse_cache and (not args.include_structural_overlap)
        cold_scan_analysis = ColdScanAnalysis(args=args, roots=roots, config=config, path_scope=path_scope, parse_cache_dir=parse_cache_dir, source_policy=source_policy, analysis_cache_dir=analysis_cache_dir, json_sections=json_payload_profile.sections, preparse_cache_policy=preparse_cache_policy, cold_outcome_method=cold_outcome_method, focused_loop_cold_policy=focused_loop_cold_policy, semantic_descent_cache_context=semantic_descent_cache_context, semantic_descent_analysis_source=semantic_descent_analysis_source)
        cache_lookup_enabled = preparse_cache_mode.enabled or source_context_cache_lookup_enabled
        def _build_fast_cache_authority() -> FastCachedPathAnalysisAuthority:
            fast_semantic_descent_context = fast_preparse_semantic_descent_source_authority_context(preparse_cache_policy, semantic_descent_analysis_source, semantic_descent_cache_context)
            return FastCachedPathAnalysisAuthority(CachedPathAnalysisRequest(roots=roots, config=config, parse_cache_dir=parse_cache_dir, use_parse_cache=args.use_parse_cache, analysis_workers=args.analysis_workers, source_policy=source_policy, report_roots=path_scope.report_roots, reuse_policy=preparse_cache_mode.reuse_policy(focused_report_filter=path_scope.has_report_filter) if preparse_cache_mode.enabled else FastCacheReusePolicy.EXACT_ONLY, semantic_descent_source=fast_semantic_descent_context.analysis_source, graph_demand=preparse_cache_policy.graph_demand(semantic_descent_cache_context, fast_semantic_descent_context.latest_graph)))
        def _run_default_scan() -> ScanAnalysisOutcome:
            if not (scan_analysis_required and cache_lookup_enabled): return cold_scan_analysis.outcome()
            started = perf_counter()
            return _build_fast_cache_authority().result().answer(FastCacheScan(cold=cold_scan_analysis, started=started, source_context_cache_lookup_enabled=source_context_cache_lookup_enabled))
        if scan_analysis_required and preparse_cache_mode.enabled and args.json and (json_payload_profile is JsonPayloadProfile.loop) and (not path_scope.has_report_filter) and (not args.include_execution_plan) and (not args.plans_only):
            started = perf_counter()
            if (summary_cache_result := (fast_cache_authority := _build_fast_cache_authority()).summary_result()) is not None:
                timing = ScanTiming(parse_seconds=0.0, analysis_seconds=round(perf_counter() - started, 3), analysis_cache_status=Hit)
                print(json.dumps(json_loop_cache_payload_builder_build(summary_cache_result, timing, cold_scan_analysis.target), indent=2))
                return 0
            scan_outcome = fast_cache_authority.result().answer(FastCacheScan(cold=cold_scan_analysis, started=started, source_context_cache_lookup_enabled=source_context_cache_lookup_enabled))
        else: scan_outcome = resolve_command_scan(args, cold_scan_analysis, _run_default_scan) if scan_analysis_required else _run_default_scan()
    else:
        try: lean_findings = analyze_lean_export(args.import_lean_export)
        except (OSError, json.JSONDecodeError, LeanExportError) as error: parser.error(str(error))
        scan_outcome = UnanalysedScan(modules=ParsedModuleSet(()), findings=lean_findings, parse_seconds=0.0, analysis_seconds=0.0, semantic_descent_graph=NO_HELD_GRAPH)
    modules = scan_outcome.modules
    findings = scan_outcome.findings
    plans = None
    execution_plan = None
    planning_seconds = 0.0
    source_index_seconds = 0.0
    collected_family_cache_dir = invocation.execution_options.parse_cache.collected_family_cache_dir
    if selected_command_type is not None:
        command_snapshot_builder = DeferredSourceSnapshotBuilder(scan_outcome=scan_outcome, eligibility=source_snapshot_cache_eligibility, analysis_cache_dir=analysis_cache_dir, collected_family_cache_dir=collected_family_cache_dir, writable_roots=writable_roots) if source_snapshot_cache_eligibility.needs_source_snapshot else None
        return cast(type[CodemodScanCliCommand], selected_command_type)(parser, None, findings, modules, config, roots, path_scope.report_roots, parse_cache_dir, semantic_descent_analysis_source, codemod_execution_request, args=args, argv=invocation.argv, options=invocation.execution_options, snapshot_builder=command_snapshot_builder).run()
    if args.include_plans or args.plans_only or args.include_execution_plan:
        StructuralProgress(f'Building refactor plans ({len(findings)} findings)').publish()
        started = perf_counter()
        if args.include_plans or args.plans_only: plans = build_refactor_plans(findings, root)
        if args.include_execution_plan or args.plans_only: execution_plan = scan_outcome.execution_plan(root, path_scope.report_roots, AnalysisFindingCache(analysis_cache_dir))
        planning_seconds = round(perf_counter() - started, 3)
    economics = RefactorEvidenceEconomics.from_findings_and_plans(findings, plans or []) if args.include_economics or args.include_change_budget else None
    change_budget = invocation.execution_options.change_budget
    architecture_guard_rules = codemod_plan_sequence.guard_suite.to_tuple()
    structural_overlap = None
    architecture_guard_report = None
    source_snapshot = None
    if source_snapshot_cache_eligibility.needs_source_snapshot:
        started = perf_counter()
        source_snapshot = DeferredSourceSnapshotBuilder(scan_outcome=scan_outcome, eligibility=source_snapshot_cache_eligibility, analysis_cache_dir=analysis_cache_dir, collected_family_cache_dir=collected_family_cache_dir, writable_roots=writable_roots).build_for_all()
        source_index_seconds = round(perf_counter() - started, 3)
    if args.include_structural_overlap:
        structural_overlap = build_structural_overlap_report(findings, source_snapshot.source_index, limits=StructuralOverlapReportLimits(maximum_group_count=args.structural_overlap_max_groups, minimum_finding_count=2))
    if architecture_guard_rules: architecture_guard_report = architecture_guard_source_evaluator_report_for_snapshot(architecture_guard_rules, source_snapshot)
    if not args.include_structural_overlap and (not codemod_plan_sequence.requires_source_snapshot): source_snapshot = None
    timing = scan_outcome.timing(ScanTiming(parse_seconds=scan_outcome.parse_seconds, analysis_seconds=scan_outcome.analysis_seconds, planning_seconds=planning_seconds, source_index_seconds=source_index_seconds, type_checker=TypeCheckerTimingLedger.active().timing))
    if (codemod_execution_result := CodemodCliExecution(parser=parser, args=args, source_snapshot=source_snapshot, execution_request=codemod_execution_request, workflow_scan=CodemodWorkflowScan(modules=modules, findings=findings)).run()) is not None:
        return codemod_execution_result
    semantic_descent_source = JsonSemanticDescentPayloadSource(modules=modules, graph_source=semantic_descent_analysis_source, held_graph=scan_outcome.semantic_descent_graph)
    if args.json:
        print(json.dumps(scan_outcome.reporting(JsonPayloadBuilder(findings=[] if args.plans_only else findings, plans=plans or [], modules=modules, economics=economics, change_budget=change_budget, timing=timing, structural_overlap=structural_overlap, execution_plan=execution_plan, scan_guard_report=architecture_guard_report, source_snapshot=source_snapshot, semantic_descent_source=semantic_descent_source, payload_sections=json_payload_profile.sections, raw_findings=args.raw_findings, repo_root=root)).build(), indent=2))
    elif args.plans_only:
        sections = []
        if (semantic_gate_report := semantic_descent_source.semantic_refactor_gate(tuple(findings))).active: sections.append(semantic_gate_report.markdown())
        sections.extend((format_execution_plan_markdown(execution_plan or build_refactor_execution_plan(findings, root)), format_plans_markdown(RefactorPlanFrontier.from_plans(plans or []))))
        if economics is not None: sections.append(format_economics_markdown(economics, change_budget))
        if structural_overlap is not None: sections.append(format_structural_overlap_markdown(structural_overlap))
        if architecture_guard_report is not None: sections.append(format_architecture_guard_markdown(architecture_guard_report))
        sections.append(format_timing_markdown(timing))
        print('\n\n'.join(sections))
    else:
        print(SourceBackedMarkdownReportRenderer(semantic_descent_source=semantic_descent_source).report(findings, plans, execution_plan=execution_plan, economics=economics, change_budget=change_budget, timing=timing, structural_overlap=structural_overlap, architecture_guard_report=architecture_guard_report, raw_findings=args.raw_findings))
    return 0
@dataclass(frozen=True)
class CliScanDeadlineRequest:
    budget_seconds: float
    json_enabled: bool
    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> CliScanDeadlineRequest | None: return None if args.scan_budget_seconds is None or args.scan_budget_seconds <= 0.0 else cls(budget_seconds=args.scan_budget_seconds, json_enabled=args.json)
    def timeout_payload(self, error: ScanDeadlineExceeded) -> JsonObject:
        return {'findings': [], 'plans': [], 'finding_payload_mode': 'deadline_incomplete', 'finding_count': None, 'finding_counts': None, 'scan_status': {'complete': False, 'deadline_exceeded': True, 'stage': error.stage, 'budget_seconds': round(error.budget_seconds, 3), 'elapsed_seconds': round(error.elapsed_seconds, 3)}}
    def emit_timeout(self, error: ScanDeadlineExceeded) -> None:
        print(f'nominal-refactor-advisor: SCAN INCOMPLETE: {error} (--scan-budget-seconds); its findings are not reported', file=sys.stderr)
        if self.json_enabled: print(json.dumps(self.timeout_payload(error), indent=2))
    def terminate_process(self, error: ScanDeadlineExceeded) -> None:
        for child in multiprocessing.active_children(): child.terminate()
        self.emit_timeout(error)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(124)
def _try_parse_fix_anchor(raw: str) -> FixAnchor | None:
    if ':' not in raw: return None
    try: return FixAnchor.parse(raw)
    except ValueError: return None
def run_fix_argv(argv: tuple[str, ...]) -> int:
    parser = argparse.ArgumentParser(prog='nra fix', description='Synthesize and apply proved structural refactors in one shot across a repo (`nra fix --frontier --apply --drop-failing .`), one or more PATH targets, or a single finding anchor (`nra fix FILE:LINE --apply`). Dry run by default; zero compatibility shims.')
    parser.add_argument('targets', nargs='*', metavar='FILE:LINE|PATH', help='Single finding anchor (FILE:LINE), one or more file/directory PATHs for one-shot bulk fix, or optional ROOT path(s) when --frontier is set.')
    parser.add_argument('--frontier', action='store_true', help='Synthesize and optionally apply the top multi-finding refactor frontier plan across ROOT in one pass.')
    parser.add_argument('--fast', action='store_true', help='Fast scoped mode: run only report-local codemod detectors without full-repo global projection prewarm of unrelated subtrees.')
    parser.add_argument('--apply', action='store_true', help='Write the fix to disk.')
    parser.add_argument('--drop-failing', action='store_true', help='With --apply, transactionally keep passing ops and drop only ops that fail verification.')
    parser.add_argument('--detector', metavar='ID', help="Fix this detector's finding when several sit at FILE:LINE (or focus bulk/--frontier on one detector).")
    parser.add_argument('--pick', action='append', default=[], metavar='NAME=VALUE', help='An owner pick the fix asks for (owner, because, name, judgement, ...).')
    parser.add_argument('--with', dest='with_roots', action='append', default=[], metavar='ROOT', help='Additional sibling repository root for read-only cross-repo consumer verification (repeatable; pass --mutate-siblings to also rewrite sibling callers).')
    parser.add_argument('--mutate-siblings', action='store_true', help='Opt-in: allow nra fix to modify, create, or delete files inside --with sibling repositories for lockstep cross-repo migrations.')
    parser.add_argument('--finding-id', dest='finding_id', default='', help='Target a specific gate/report finding by its stable_id (or unambiguous >=8-char prefix).')
    parser.add_argument('--parse-workers', type=int, default=None, help='Worker processes for parsing Python modules (forwarded to scan).')
    parser.add_argument('--analysis-workers', type=int, default=None, help='Worker processes for detector analysis (0 runs serially; forwarded to scan).')
    parser.add_argument('--json', action='store_true', help='Print the plan JSON alone.')
    if (args := parser.parse_args(argv)).finding_id:
        if args.frontier: parser.error('--finding-id cannot be combined with --frontier')
        if (malformed := [pick for pick in args.pick if '=' not in pick]): parser.error(f"--pick takes NAME=VALUE, got {', '.join(malformed)}")
        root_targets = list(args.targets) if args.targets else ['.']
        scan_argv = [*root_targets, '--codemod-fix-at', args.finding_id]
        for pick in args.pick: scan_argv.extend(('--codemod-fix-pick', pick))
    elif args.frontier:
        if args.pick: parser.error('--pick only applies to a single FILE:LINE anchor, not --frontier')
        root_targets = list(args.targets) if args.targets else ['.']
        scan_argv = [*root_targets, '--codemod-synthesize-plan']
    elif not args.targets: parser.error('FILE:LINE anchor, --finding-id, or PATH target(s) required unless --frontier is set')
    elif len(args.targets) == 1 and _try_parse_fix_anchor(args.targets[0]) is not None:
        anchor = FixAnchor.parse(args.targets[0])
        if (malformed := [pick for pick in args.pick if '=' not in pick]): parser.error(f"--pick takes NAME=VALUE, got {', '.join(malformed)}")
        scan_argv = [str(anchor.file_path), '--codemod-fix-at', args.targets[0]]
        for pick in args.pick: scan_argv.extend(('--codemod-fix-pick', pick))
    else:
        if args.pick: parser.error('--pick only applies to a single FILE:LINE anchor, not bulk PATH targets')
        scan_argv = [*args.targets, '--codemod-synthesize-plan']
    if args.detector is not None: scan_argv.extend(('--codemod-goal-detector', args.detector))
    if args.fast: scan_argv.append('--codemod-fast')
    for extra_root in args.with_roots: scan_argv.extend(('--with', extra_root))
    if args.mutate_siblings: scan_argv.append('--mutate-siblings')
    if args.apply: scan_argv.append('--codemod-apply')
    if args.drop_failing: scan_argv.append('--drop-failing')
    if args.parse_workers is not None: scan_argv.extend(('--parse-workers', str(args.parse_workers)))
    if args.analysis_workers is not None: scan_argv.extend(('--analysis-workers', str(args.analysis_workers)))
    if args.json: scan_argv.append('--json')
    with ScanCache.scope(): return _main_without_deadline(CliArguments.from_argv(tuple(scan_argv)))
@ScanCache.scope()
def main(*, hard_exit_on_deadline: bool=False, execution_options: CliExecutionOptions=ParsedCliExecutionOptions()) -> int:
    if (query_argv := ExecutionArgv.subcommand_tail('query')) is not None: return run_query_argv(query_argv, use_heavy_run=True)
    if (codemod_argv := ExecutionArgv.subcommand_tail('codemod')) is not None:
        record_ghost_hit(f"nra:codemod:{(codemod_argv[0] if codemod_argv and (not codemod_argv[0].startswith('-')) else 'help')}", repo='NominalRefactorAdvisor')
        return run_codemod_argv(codemod_argv)
    invocation = CliArguments.from_argv(ExecutionArgv.current(), execution_options=execution_options)
    cmd_cls = invocation.selected_command_type
    record_ghost_hit(f"nra:cli:{(cmd_cls.command_id or cmd_cls.__name__ if cmd_cls else 'scan')}", repo='NominalRefactorAdvisor')
    if (request := invocation.scan_deadline_request) is None: return _main_without_deadline(invocation)
    deadline = ScanDeadline.start(request.budget_seconds)
    try:
        with enforce_scan_deadline(deadline, hard_timeout=request.terminate_process if hard_exit_on_deadline else None): return _main_without_deadline(invocation)
    except ScanDeadlineExceeded as error:
        if hard_exit_on_deadline: request.terminate_process(error)
        request.emit_timeout(error)
        return 124
def process_main() -> int:
    code = main(hard_exit_on_deadline=True)
    flush_family_sqlite_stores()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
if __name__ == '__main__': raise SystemExit(process_main())
def codemod_source_context_cache_load(storage_root: Path | None, identity: AnalysisCacheIdentity | None) -> CodemodSourceContextCacheLookup:
    return CodemodSourceContextCacheLookup(Disabled) if identity is None or (storage := codemod_source_context_cache_storage(storage_root)) is None else CodemodSourceContextCacheLookup(Miss) if (entry := storage.load_typed_payload(codemod_source_context_cache_context_path(storage, identity), CodemodSourceContextCacheEntry)) is None else CodemodSourceContextCacheLookup(Miss) if (context := entry.context_for(identity)) is None else CodemodSourceContextCacheLookup(Hit, context)
def codemod_source_context_cache_storage(storage_root: Path | None) -> AnalysisCacheStorage | None: return None if storage_root is None else AnalysisCacheStorage(storage_root)
def codemod_source_context_cache_context_path(storage: AnalysisCacheStorage, identity: AnalysisCacheIdentity) -> Path: return storage.cache_file_path(f'{identity.cache_token}.codemod-source.pickle')
