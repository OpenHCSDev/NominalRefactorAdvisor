from __future__ import annotations
import argparse
import gc
import hashlib
import inspect
import json
import multiprocessing
import os
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from contextlib import AbstractContextManager
from dataclasses import Field, dataclass, field, fields, replace
from enum import Enum, StrEnum
from functools import cache, cached_property
from pathlib import Path
from time import perf_counter
from typing import ClassVar, Self, TypeAlias, cast
from metaclass_registry import AutoRegisterMeta
from nominal_refactor_advisor.agent_tasks import CHANGE, GATE, UNDERSTAND, render_sections
from nominal_refactor_advisor.analysis import CachedPathAnalysisRequest, CompactPathAnalysisResult, DetectorTypePartition, EvidenceLocalPartialDetectorSelection, FastCacheReusePolicy, FastCachedPathAnalysisAuthority, PersistedAnalysisResult, SemanticDescentGraphAnalysisSource, SemanticDescentGraphCacheContext, analyze_compact_roots_with_cache, analyze_lean_export, analyze_module_detector_types_with_cache, analyze_modules_with_cache, default_detector_types_for_analysis, sort
from nominal_refactor_advisor.analysis_cache import AnalysisCacheIdentity, AnalysisCacheStatus, AnalysisExecutionPlanCacheIdentity, AnalysisFindingCache, AnalysisFindingSummaryCachePayload, Hit
from nominal_refactor_advisor.analysis_scope import AnalysisPathScope, InvocationScope
from nominal_refactor_advisor.ast_tools import ParsedModuleSet, PythonModuleInputs, PythonSourcePathPolicy, flush_family_sqlite_stores, parse_python_module_roots, python_source_paths_for_roots, release_process_heap_pages
from nominal_refactor_advisor.heavy_run_client import heavy_run
from nominal_refactor_advisor.cache_paths import ParseCacheDirectory, default_parse_cache_dir, maintain_default_cache
from nominal_refactor_advisor.class_index import CompactModuleClassProjectionFamily
from nominal_refactor_advisor.cli_diff_specs import CliArgumentSpec, DIFF_BASE_CLI_SPECS
from nominal_refactor_advisor.codemod_architecture_guards import ArchitectureGuardReport, evaluate_architecture_guards
from nominal_refactor_advisor.codemod_cli import run_codemod_argv
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodPlanPreflightReport
from nominal_refactor_advisor.codemod_runtime import CodemodPlanRoot, CodemodPlanSequence, CodemodPlanSequenceSimulation, CodemodSimulationReport, CodemodSourceSnapshot, FindingRecipeEvaluator, FindingRecipePlan, FindingRecipePlanSimulation, FindingRecipeSynthesisReport, RefactorRecipe
from nominal_refactor_advisor.codemod_target_selectors import CodemodTargetSelector
from nominal_refactor_advisor.codemod_workflow import CodemodProjectedFindingReport, CodemodSimulationFindingProjection, CodemodWorkflowScan
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.deadline import ScanDeadline, ScanDeadlineExceeded, enforce_scan_deadline
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.detectors._base import DetectorCacheGranularity, DetectorConfig, IssueDetector, SemanticMirrorIssueDetector, SsotAuthorityBoundaryDetector
from nominal_refactor_advisor.detectors._semantic_descent import SemanticMirrorWithoutDescentDetector
from nominal_refactor_advisor.diff_base import _batch_fix_banner, _fix_line, finding_leverage_sort_key
from nominal_refactor_advisor.diff_compression_gate import is_low_leverage_micro_finding
from nominal_refactor_advisor.economics import RefactorEvidenceEconomics, RepositoryChangeBudget
from nominal_refactor_advisor.finding_counts import FindingPatternCount, FindingSummary
from nominal_refactor_advisor.finding_fix import FixAnchor, display_path
from nominal_refactor_advisor.ghost_telemetry import record_ghost_hit
from nominal_refactor_advisor.heavy_run_messages import AnalysisInvocation, ExecutionOptions, NativeExecutionOptions, ParsedAnalysisInvocation
from nominal_refactor_advisor.heavy_run_progress import StructuralProgress
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.json_reports import DataclassJsonReport, JsonObject, JsonReport, JsonValue, SemanticRecord, json_report_alias, json_report_field, json_report_object, json_report_property
from nominal_refactor_advisor.lean_export import LeanExportError
from nominal_refactor_advisor.models import FindingMetrics, NominalDeclarationIdentity, RefactorFinding, RefactorPlan
from nominal_refactor_advisor.needed_input import NeededInput
from nominal_refactor_advisor.owner_picks import OwnerPicks
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.planner import RefactorExecutionPlanReport, build_refactor_execution_plan, build_refactor_plans
from nominal_refactor_advisor.query import run_query_argv
from nominal_refactor_advisor.refactor_frontier import RefactorPlanFrontier
from nominal_refactor_advisor.refactor_search import ScoredMove, SearchBudget, SearchTurn
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.resident_store import ExecutionArgv, ExecutionWorkingDirectory
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_descent import AuthorityClaimResolution, AuthorityDiscoveryRequired, FindingDescentCertificateAuthority, PresentationProjectionKind, ResolvedDescentCertificate, SemanticAuthorityKind, SemanticDescentGraph, SemanticDescentGraphPayloadReport, build_finding_backed_semantic_descent_graph
from nominal_refactor_advisor.source_index import AstTargetDigestFamily, SourceIndex
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import AttributedStrEnum, CertificationLevel, ConfidenceLevel
from nominal_refactor_advisor.type_checker_session import TypeCheckerTiming, TypeCheckerTimingLedger

_DEFAULT_CALIBRATION_SCAN_BUDGET_SECONDS = 20.0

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
@dataclass(frozen=True)
class RepositoryBackedDescentAuthority(DescentCertificateFindingAuthority):
    repository_graph: SemanticDescentGraph
@dataclass(frozen=True)
class FindingCoverage(DataclassJsonReport):
    target_count: int
    finding_count: int = json_report_field(field_name='covered_finding_count')
@dataclass(frozen=True)
class SemanticRefactorFindingGroupKey:
    authority_label: str
    descent_path: str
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
@dataclass(frozen=True)
class StructuralOverlapReportLimits(SemanticRecord):
    maximum_group_count: int = 25
    minimum_finding_count: int = 2
@dataclass(frozen=True)
class StructuralOverlapKey(SemanticRecord):
    axis: StructuralOverlapAxis
    value: str
    label: str
@dataclass(frozen=True)
class StructuralOverlapGroup(DataclassJsonReport):
    key: StructuralOverlapKey
    covered_finding_ids: tuple[str, ...]
    detector_ids: tuple[str, ...]
    pattern_ids: tuple[int, ...]
    confidence_levels: tuple[str, ...]
    certification_levels: tuple[str, ...]
    file_paths: tuple[str, ...]
    symbols: tuple[str, ...]
    evidence_count: int
    finding_count = json_report_property()(lambda self: len(self.covered_finding_ids))
    detector_count = json_report_property()(lambda self: len(self.detector_ids))
    file_count = json_report_property()(lambda self: len(self.file_paths))
@dataclass(frozen=True)
class StructuralOverlapReport(DataclassJsonReport):
    groups: tuple[StructuralOverlapGroup, ...]
    limits: StructuralOverlapReportLimits = field(default_factory=StructuralOverlapReportLimits)
    observed_key_count: int = 0
    actionability: StructuralOverlapActionability = StructuralOverlapActionability.EVIDENCE_ONLY
    group_count = json_report_property()(lambda self: len(self.groups))
def build_structural_overlap_report(findings: Iterable[RefactorFinding], source_index: SourceIndex, *, limits: StructuralOverlapReportLimits | None=None) -> StructuralOverlapReport:
    finding_tuple = tuple(findings)
    active_limits = limits or StructuralOverlapReportLimits()
    findings_by_id = UniqueIdentityIndexAuthority.declarations_by_handle(finding_tuple, lambda f: f.stable_id)
    grouped: dict[StructuralOverlapKey, set[str]] = {}
    for finding in finding_tuple:
        keys = {StructuralOverlapKey(axis=axis, value=(val := '|'.join(vals)), label=val) for axis in MetricStructuralOverlapAxis if (vals := axis.coordinate_values(finding.metrics))}
        keys.update(StructuralOverlapKey(axis=SourceStructuralOverlapAxis.AST_TARGET, value=t.target_id, label=t.label) for t in source_index.source_target_keys_for_finding(finding))
        for key in keys: grouped.setdefault(key, set()).add(finding.stable_id)
    min_count = max(active_limits.minimum_finding_count, 1)
    groups: list[StructuralOverlapGroup] = []
    for key, fids in grouped.items():
        if len(fids) < min_count: continue
        group_findings = tuple(findings_by_id[fid] for fid in sorted(fids))
        evidence = tuple(loc for f in group_findings for loc in f.evidence)
        groups.append(StructuralOverlapGroup(key=key, covered_finding_ids=tuple(f.stable_id for f in group_findings), detector_ids=tuple(sorted({f.detector_id for f in group_findings})), pattern_ids=tuple(sorted({f.pattern_id.value for f in group_findings})), confidence_levels=tuple(sorted({f.confidence.value for f in group_findings})), certification_levels=tuple(sorted({f.certification.value for f in group_findings})), file_paths=tuple(sorted({loc.file_path for loc in evidence})), symbols=tuple(sorted({loc.symbol for loc in evidence})), evidence_count=len({(loc.file_path, loc.line, loc.symbol) for loc in evidence})))
    groups.sort(key=lambda item: (item.key.axis.value, item.key.value))
    return StructuralOverlapReport(groups=tuple(groups[:active_limits.maximum_group_count]), limits=active_limits, observed_key_count=len(grouped))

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
@dataclass(frozen=True)
class DetectorContributionEvidence(DataclassJsonReport):
    role: DetectorContributionRole
    contract: NominalDeclarationIdentity
    mro_resolution_path: tuple[NominalDeclarationIdentity, ...]
    member_evidence: tuple[NominalContractMemberEvidence, ...]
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
class ScanTiming(DataclassJsonReport):
    parse_seconds: float = 0.0
    analysis_seconds: float = 0.0
    planning_seconds: float = 0.0
    source_index_seconds: float = 0.0
    analysis_cache_status: type[AnalysisCacheStatus] | None = None
    type_checker: TypeCheckerTiming = TypeCheckerTiming()
    total_seconds = json_report_property()(lambda self: round(self.parse_seconds + self.analysis_seconds + self.planning_seconds + self.source_index_seconds, 3))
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
_CLI_ARGUMENT_SPECS = (*DIFF_BASE_CLI_SPECS, CliArgumentSpec(flags=('--include-change-budget',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--include-structural-overlap',), action='store_true', dest='include_structural_overlap', default=None, default_supplied=True, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--prove-economics',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--predict-scan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--count-member-awareness',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--introspection-trace',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--search-refactors',), action='store_true', help="Play every refactor concept's goal search in memory, score each end state on slop removed per token of its diff, add-member edits removed and members made derived, and keep the moves no other move beats, looking --search-depth moves ahead."), *specs(), CliArgumentSpec(flags=('--detector-capabilities',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--fail-on-proof-regression',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--calibrate',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--fail-on-calibration-regression',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--scan-budget-seconds',), value_type=float, default=None, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--compare-ref',), default='HEAD', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--structural-overlap-max-groups',), value_type=int, default=25, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--import-lean-export',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-plan',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-validate-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-compose-plans',), value_type=Path, nargs='+', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-compose-sequence',), value_type=Path, nargs='+', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-synthesize-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-synthesize-class-plan',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-plan-out', '--plan-out'), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-source-index',), action='store_true', dest='codemod_source_index', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-resolve-selector',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-target-source',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-preflight',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-simulate',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-project-findings',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-project-source-index',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-continuation-plan-out',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-apply',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--drop-failing',), action='store_true', default=False, help='With --codemod-apply or --codemod-simulate, transactionally keep every passing recipe/operation and automatically drop/revert only failing ones (reporting Kept X/Y ops, dropped Z).'), CliArgumentSpec(flags=('--mutate-siblings',), action='store_true', default=False, help='Opt-in: allow codemod execution to modify, create, or delete files inside --with/--context-root sibling repositories (default: sibling roots are read-only consumer verification).'), CliArgumentSpec(flags=('--read-only-path',), dest='read_only_paths', action='append', default=[], help='File or directory path inside the primary root that codemod execution must treat as read-only consumer context (repeatable).'), CliArgumentSpec(flags=('--codemod-refactor-goal',), value_type=str, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-detector',), action='append', dest='codemod_goal_detectors', default=[], help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fast',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-owner-picks',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--emit-owner-picks-template',), value_type=Path, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fix-at',), value_type=str, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-fix-pick',), action='append', dest='codemod_fix_picks', default=[], help=argparse.SUPPRESS), CliArgumentSpec(flags=('--require-owner-picks',), action='store_true', help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-stages',), value_type=int, default=8, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-states',), value_type=int, default=512, help=argparse.SUPPRESS), CliArgumentSpec(flags=('--codemod-goal-max-branches',), value_type=int, default=256, help=argparse.SUPPRESS)) + (CliArgumentSpec(flags=('--package-destination-table',), action='append', dest='package_destination_tables', value_type=destination_table_text, default=[], help=argparse.SUPPRESS),)
@dataclass(frozen=True)
class JsonFindingPatternCount(FindingPatternCount):
    @json_report_property()
    def pattern_name(self): return PatternId(self.pattern_id).display_name

@dataclass(frozen=True)
class JsonFindingCounts(DataclassJsonReport):
    summary: FindingSummary = json_report_field(included=False)
    @json_report_property()
    def by_pattern(self): return tuple((JsonFindingPatternCount(item.pattern_id, item.count) for item in self.summary.pattern_counts))
    @json_report_property()
    def by_detector(self): return self.summary.detector_counts
class JsonFindingPayloadMode(StrEnum):
    full = 'full'
    counts_only = 'counts_only'
    semantic_boundary_evidence = 'semantic_boundary_evidence'
    def payload(self, findings: list[RefactorFinding]) -> list[JsonObject]: return [json_report_object(finding) for finding in findings] if self is JsonFindingPayloadMode.full else []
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
@dataclass(frozen=True)
class JsonPayloadSections:
    finding_payload_mode: JsonFindingPayloadMode = JsonFindingPayloadMode.full
    source_index: bool = True
    observation_graph: bool = True
    observation_fibers: bool = True
    semantic_descent_graph: bool = True
    semantic_refactor_gate: bool = True
    finding_recipe_plan: bool = True
    payload_timing: bool = False
    default_structural_overlap: bool = False
    allows_focused_loop_cold_analysis: bool = False
    always_emit_raw_findings: bool = False
    execution_plan_payload_mode: JsonExecutionPlanPayloadMode = JsonExecutionPlanPayloadMode.FULL
    @property
    def needs_observation_graph(self): return self.observation_graph or self.observation_fibers
    @property
    def needs_source_snapshot(self): return self.source_index or self.finding_recipe_plan
    @property
    def lightweight_status_payload(self): return not self.source_index and (not self.needs_observation_graph) and (not self.semantic_descent_graph) and (not self.semantic_refactor_gate) and (not self.finding_recipe_plan) and (not self.default_structural_overlap)
    @property
    def compact_analysis_compatible(self): return not self.source_index and (not self.needs_observation_graph) and (not self.finding_recipe_plan)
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
@dataclass(frozen=True)
class JsonSummaryPreparseCachePolicy:
    json_enabled: bool
    payload_profile: JsonPayloadProfile
    structural_overlap_enabled: bool
    parsed_modules_required: bool
    analysis_cache_dir: Path | None
    focused_report_filter: bool = False
    enabled = AliasProperty[bool]('mode.enabled')
    @property
    def mode(self): return JsonPreparseCachePayloadMode.DISABLED if self.analysis_cache_dir is None or not self.compact_analysis_compatible else JsonPreparseCachePayloadMode.EXACT_FINDINGS if not self.json_enabled else JsonPreparseCachePayloadMode.LOOP_SUMMARY if (sections := self.payload_profile.sections).lightweight_status_payload else JsonPreparseCachePayloadMode.SEMANTIC_GRAPH_PAYLOAD if sections.semantic_descent_graph else JsonPreparseCachePayloadMode.DISABLED
    @property
    def compact_analysis_compatible(self): return False if self.structural_overlap_enabled or self.parsed_modules_required else True if not self.json_enabled else self.payload_profile.sections.compact_analysis_compatible
    @property
    def uses_evidence_local_partial_reuse(self): return self.mode.reuse_policy(focused_report_filter=self.focused_report_filter) is FastCacheReusePolicy.EVIDENCE_LOCAL_PARTIAL
@dataclass(frozen=True)
class JsonPayloadBuildTiming(DataclassJsonReport):
    observation_graph_seconds: float = 0.0
    semantic_descent_graph_seconds: float = 0.0
    source_snapshot_seconds: float = 0.0
    source_index_payload_seconds: float = 0.0
    semantic_refactor_gate_seconds: float = 0.0
    finding_recipe_plan_seconds: float = 0.0
    total_seconds: float = 0.0
@dataclass(frozen=True)
class JsonFindingPayloadEnvelope(DataclassJsonReport):
    summary: FindingSummary = json_report_field(included=False)
    section_policy: JsonPayloadSections = json_report_field(included=False)
    finding_payload: list[JsonObject] = json_report_field(field_name='findings')
    plan_payload: tuple[RefactorPlan, ...] = json_report_field(field_name='plans', default=())
    plan_frontier: RefactorPlanFrontier = json_report_field(field_name='plan_frontier', default_factory=lambda: RefactorPlanFrontier.from_plans(()))
    finding_payload_mode = json_report_property()(lambda self: self.section_policy.finding_payload_mode)
    finding_count = json_report_property()(lambda self: self.summary.finding_count)
    finding_counts = json_report_property()(lambda self: JsonFindingCounts(self.summary))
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
def _covering_scan_mode(roots: tuple[Path, ...], source_policy: PythonSourcePathPolicy, mode: JsonScanMode, identity: AnalysisCacheIdentity) -> JsonScanMode:
    return mode if identity.source_files else JsonScanMode.unparsed_target if python_source_paths_for_roots(roots, source_policy=source_policy) else JsonScanMode.empty_target
@dataclass(frozen=True)
class JsonScanStatus(DataclassJsonReport):
    mode: JsonScanMode
    analyzed_detector_count: int
    omitted_detector_count: int
    source_file_count: int
    @classmethod
    def exact_cache(cls, identity, roots, source_policy): return cls(mode=_covering_scan_mode(roots, source_policy, JsonScanMode.exact_cache, identity), analyzed_detector_count=len(identity.detector_registry.detector_types), omitted_detector_count=0, source_file_count=len(identity.source_files))
    complete = json_report_property()(lambda self: self.mode.complete)
    reason = json_report_property()(lambda self: self.mode.reason)
    @classmethod
    def exact_compact_global(cls, detector_count, identity, roots, source_policy): return cls(mode=_covering_scan_mode(roots, source_policy, JsonScanMode.exact_compact_global, identity), analyzed_detector_count=detector_count, omitted_detector_count=0, source_file_count=len(identity.source_files))
def json_loop_cache_payload_builder_build(cached: AnalysisFindingSummaryCachePayload, timing: ScanTiming, roots: tuple[Path, ...], source_policy: PythonSourcePathPolicy) -> JsonObject:
    payload_started = perf_counter()
    payload = json_report_object(JsonFindingPayloadEnvelope(summary=cached.summary, section_policy=JsonPayloadProfile.loop.sections, finding_payload=[]))
    payload['scan_status'] = json_report_object(JsonScanStatus.exact_cache(cached.identity, roots, source_policy))
    payload['active_finding_surface'] = 'raw_findings'
    payload['timing'] = json_report_object(timing)
    payload['payload_timing'] = json_report_object(JsonPayloadBuildTiming(total_seconds=round(perf_counter() - payload_started, 3)))
    return payload
@dataclass(frozen=True, kw_only=True)
class JsonSemanticDescentPayloadSource:
    modules: ParsedModuleSet
    graph_source: SemanticDescentGraphAnalysisSource = field(default_factory=SemanticDescentGraphAnalysisSource)
    held_graph: SemanticDescentGraph | None = None
    def resolved_graph(self) -> SemanticDescentGraph | None:
        return self.held_graph if self.held_graph is not None else self.graph_source.graph_for_modules(self.modules) if self.modules else None
    def semantic_refactor_gate(self, findings: tuple[RefactorFinding, ...]) -> SemanticRefactorGateReport:
        return SemanticRefactorGateReport.from_repository_graph(findings, graph) if (graph := self.resolved_graph()) is not None else SemanticRefactorGateReport.from_findings(findings)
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
        payload = json_report_object(JsonFindingPayloadEnvelope(summary=summary, section_policy=sections, finding_payload=sections.finding_payload_mode.payload(self.findings), plan_payload=tuple(self.plans), plan_frontier=frontier))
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
            if (repo_graph := semantic_descent_source.resolved_graph()) is not None:
                payload['semantic_descent_graph'] = json_report_object(SemanticDescentGraphPayloadReport.from_graphs(repo_graph, finding_backed_graph=build_finding_backed_semantic_descent_graph(ssot_authority_findings(finding_tuple))))
            semantic_descent_graph_seconds = round(perf_counter() - started, 3)
        source_snapshot = self.source_snapshot
        built_source_index_seconds = 0.0
        if source_snapshot is None and sections.needs_source_snapshot:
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
def _load_json_document(path: Path) -> JsonValue: return cast(JsonValue, json.loads(sys.stdin.read() if path.as_posix() == STDIN_JSON_DOCUMENT_TOKEN else path.read_text(encoding='utf-8')))
def _require_at_most_one_stdin(parser: argparse.ArgumentParser, option_paths: tuple[tuple[str, tuple[Path | None, ...]], ...]) -> None:
    if len((stdin_opts := tuple((opt for opt, paths in option_paths for path in paths if path is not None and path.as_posix() == STDIN_JSON_DOCUMENT_TOKEN)))) > 1:
        parser.error(f"stdin JSON document token '-' can be used by only one codemod document option per invocation: {', '.join(stdin_opts)}")
def load_codemod_plan_sequence(path: Path) -> CodemodPlanSequence: return CodemodPlanRoot.from_json_value(_load_json_document(path)).as_sequence()
def write_cli_json_artifact(path: Path, payload: JsonObject) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
@dataclass(frozen=True)
class CodemodSimulationPayload(DataclassJsonReport):
    simulation: CodemodSimulationReport = json_report_field(flattened=True)
    applied: bool = False
    post_guard_report: ArchitectureGuardReport | None = json_report_field(field_name='architecture_guard_report', omit_none=True, default=None)
    unified_diff: str | None = json_report_field(omit_none=True, default=None)
@dataclass(frozen=True)
class CodemodPreflightFailurePayload(DataclassJsonReport):
    report: JsonReport = json_report_field(field_name='preflight_report')
    preflight_failed = json_report_property()(lambda self: True)
    applied = json_report_property()(lambda self: False)
@dataclass(frozen=True)
class CodemodPlanPreflightPayload(DataclassJsonReport):
    report: CodemodPlanPreflightReport = json_report_field(flattened=True)
    applied = json_report_property()(lambda self: False)
@dataclass(frozen=True)
class CodemodFindingProjectionAuthority:
    config: DetectorConfig
    scope: AnalysisPathScope
    analysis_workers: int
    semantic_descent_source: SemanticDescentGraphAnalysisSource
    include_source_index: bool = False
    continuation_plan_out: Path | None = None
    def project(self, workflow_scan: CodemodWorkflowScan, simulation: CodemodSimulationReport, *, source_sequence: CodemodPlanSequence | None=None, expected_removed_finding_ids: tuple[str, ...]=()) -> CodemodProjectedFindingReport:
        report = CodemodSimulationFindingProjection(modules=tuple(workflow_scan.modules), findings=tuple(workflow_scan.findings), simulation=simulation, config=self.config, roots=self.scope.analysis_roots, report_roots=self.scope.report_roots, analysis_workers=self.analysis_workers, semantic_descent_source=self.semantic_descent_source, source_sequence=source_sequence, expected_removed_finding_ids=expected_removed_finding_ids, include_source_index=self.include_source_index, include_continuation=self.continuation_plan_out is not None).report()
        if self.continuation_plan_out is not None: write_cli_json_artifact(self.continuation_plan_out, json_report_object(report.continuation_report.continuation_sequence))
        return report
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
    def __init__(self, semantic_descent_source: JsonSemanticDescentPayloadSource | None=None) -> None: self.semantic_descent_source = semantic_descent_source
    def join_sections(self, sections: list[str]) -> str: return self.section_separator.join((section for section in sections if section))
    def semantic_gate_report(self, findings: list[RefactorFinding]) -> SemanticRefactorGateReport: return self.semantic_descent_source.semantic_refactor_gate(tuple(findings)) if self.semantic_descent_source is not None else SemanticRefactorGateReport.from_findings(tuple(findings))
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
            lines.append(f"{index}. {finding.title}{(f' (~{est_loc} removable LOC)' if est_loc > 0 else '')}{(' [demoted: low-leverage micro-finding]' if is_low_leverage_micro_finding(finding) else '')}")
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
MARKDOWN_RENDERER = MarkdownReportRenderer()
class CliExecutionOptions(ABC):
    @abstractmethod
    def resolve(self, invocation): return None
    @abstractmethod
    def select_command(self, invocation): return None
class NativeSourceCliCommand:
    @classmethod
    def execution_options_type(cls): return SubmittedNativeCliExecutionOptions
@dataclass(frozen=True)
class ParsedCliExecutionOptions(CliExecutionOptions):
    def select_command(self, invocation: CliCommand) -> type[CliCommand] | None: return CliCommand.selected_type(invocation.parser, invocation.args)
    def resolve(self, invocation: CliCommand) -> SubmittedCliExecutionOptions:
        parser, args = (invocation.parser, invocation.args)
        _require_at_most_one_stdin(parser, (('--codemod-plan', (args.codemod_plan,)), ('--codemod-resolve-selector', (args.codemod_resolve_selector,)), ('--codemod-target-source', (args.codemod_target_source,))))
        try: profile = JsonPayloadProfile.from_cli_value(args.json_payload)
        except ValueError as error: parser.error(str(error))
        include_overlap = args.include_structural_overlap if args.include_structural_overlap is not None else (profile.sections.default_structural_overlap if args.json else False)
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
        resolved_cache_dir = None if not args.use_parse_cache else (args.cache_dir if args.cache_dir is not None else default_parse_cache_dir())
        return (selected or NativeSourceCliCommand).execution_options_type()(config, policy, mode, sequence, profile, include_overlap, args.json, ParseCacheDirectory(parse_cache_dir=resolved_cache_dir, use_parse_cache=args.use_parse_cache), args.analysis_workers, selected, RepositoryChangeBudget.from_git_diff(root, compare_ref=args.compare_ref) if args.include_change_budget else None, None if args.codemod_owner_picks is None else OwnerPicks.read(args.codemod_owner_picks))
@dataclass(frozen=True)
class SubmittedCliExecutionOptions(CliExecutionOptions, ExecutionOptions):
    detector_config: DetectorConfig
    source_policy: PythonSourcePathPolicy
    execution_mode: CodemodExecutionMode
    codemod_plan_sequence: CodemodPlanSequence
    json_payload_profile: JsonPayloadProfile
    include_structural_overlap: bool
    json_enabled: bool
    parse_cache: ParseCacheDirectory
    analysis_workers: int
    command: type[CliCommand] | None
    change_budget: RepositoryChangeBudget | None
    owner_picks: OwnerPicks | None
    def resolve(self, invocation): return self
    def select_command(self, invocation): return self.command
    mutates_workspace = AliasProperty[bool]('execution_mode.applies_changes')
    def invoke(self): return main(execution_options=self)
class SubmittedNativeCliExecutionOptions(NativeExecutionOptions, SubmittedCliExecutionOptions): pass
@dataclass(frozen=True)
class CliCommand(ParsedAnalysisInvocation, metaclass=AutoRegisterMeta):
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
        self.args.include_structural_overlap = options.include_structural_overlap
        self.args.json = options.json_enabled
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
    __registry_key__ = 'command_id'
    __skip_if_no_key__ = True
    command_prefix: ClassVar[tuple[str, ...]] = ('nra', 'cli')
    command_id: ClassVar[str | None] = None
    selection_error_message: ClassVar[str] = 'CLI commands are mutually exclusive'
    @classmethod
    def execution_options_type(cls) -> type[SubmittedCliExecutionOptions]: return SubmittedCliExecutionOptions
    @classmethod
    def scan_deadline_request(cls, invocation: CliCommand) -> CliScanDeadlineRequest | None: return CliScanDeadlineRequest.from_namespace(invocation.args)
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
    def request_invocation(cls, invocation: CliCommand) -> AnalysisInvocation: return invocation
    @classmethod
    def run_before_scan(cls, invocation: CliCommand) -> int | None: return None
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
    def validate_invocation(cls, invocation: CliCommand) -> None: pass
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
class CodemodExecutionMode(Enum):
    NONE = (False, False, False, False, False)
    PREFLIGHT = (True, False, False, True, False)
    SIMULATE = (True, False, True, True, True)
    APPLY = (True, True, False, False, False)
    requested = property(lambda self: self.value[0])
    applies_changes = property(lambda self: self.value[1])
    unified_diff_requested = property(lambda self: self.value[2])
    requires_json_report = property(lambda self: self.value[3])
    allows_projected_findings = property(lambda self: self.value[4])
    @property
    def strategy(self) -> CodemodExecutionMode: return self
    def scan_deadline_request(self, invocation: CliCommand) -> CliScanDeadlineRequest | None: return None if self.exact_recipe_execution(invocation.codemod_plan_sequence, projects_findings=invocation.args.codemod_project_findings) else CliScanDeadlineRequest.from_namespace(invocation.args)
    def exact_recipe_execution(self, sequence: CodemodPlanSequence, *, projects_findings: bool) -> bool: return self.requested and (not projects_findings) and sequence.has_recipes and (not sequence.has_architecture_guards)
    def accepted_by(self, command_type: type[CliCommand]) -> bool: return True if not self.requested else command_type.accepts_codemod_execution_mode() or (self is CodemodExecutionMode.APPLY and command_type.accepts_apply_execution_mode())
    def require_valid(self, parser: argparse.ArgumentParser, *, projection_requested: bool) -> None:
        if projection_requested and not self.allows_projected_findings: parser.error('--codemod-project-findings requires --codemod-simulate')
    @classmethod
    def from_namespace(cls, args: argparse.Namespace, parser: argparse.ArgumentParser) -> CodemodExecutionMode:
        if len((selected := tuple((mode for mode, supplied in ((cls.PREFLIGHT, args.codemod_preflight), (cls.SIMULATE, args.codemod_simulate), (cls.APPLY, args.codemod_apply)) if supplied)))) > 1:
            parser.error('--codemod-preflight, --codemod-simulate, and --codemod-apply are mutually exclusive')
        return selected[0] if selected else cls.NONE
    def execute(self, sequence: CodemodPlanSequence, snapshot: CodemodSourceSnapshot, presenter: CodemodCliExecution | CodemodSynthesisExecution, *, drop_failing: bool=False) -> int | None:
        if not self.requested: return None
        if self is CodemodExecutionMode.PREFLIGHT:
            report = sequence.preflight_snapshot(snapshot)
            presenter.present_preflight(report)
            return 0 if report.is_clean else 1
        try: simulation = sequence.simulate_transactional(snapshot) if drop_failing else sequence.simulate(snapshot)
        except CodemodOperationPreflightError as error:
            presenter.present_operation_preflight_failure(error)
            return 1
        nothing_kept = simulation.is_empty_transactional_drop()
        if (applied := (self.applies_changes and simulation.is_clean and (not nothing_kept))): simulation.apply()
        presenter.present_simulation(simulation, applied=applied)
        return 0 if simulation.is_clean and (not nothing_kept) else 1
@dataclass(frozen=True)
class CodemodCliExecution(CodemodSourceSnapshotRequired):
    source_snapshot_error_message: ClassVar[str] = '--codemod-preflight/--codemod-simulate/--codemod-apply require a codemod plan'
    parser: argparse.ArgumentParser
    args: argparse.Namespace
    source_snapshot: CodemodSourceSnapshot | None
    execution_request: CodemodPlanExecutionRequest
    workflow_scan: CodemodWorkflowScan | None = None
    def run(self) -> int | None: return None if not self.execution_request.mode.requested else self.execution_request.execute(self.required_source_snapshot(), self)
    def present_preflight(self, report: CodemodPlanPreflightReport) -> None: print(json.dumps(json_report_object(CodemodPlanPreflightPayload(report)), indent=2))
    def present_simulation(self, sequence_simulation: CodemodPlanSequenceSimulation, *, applied: bool) -> None:
        simulation = sequence_simulation.simulation
        snapshot = self.required_source_snapshot()
        architecture_guard_report = sequence_simulation.architecture_guard_report if self.execution_request.sequence.has_architecture_guards else None
        if not sequence_simulation.is_clean:
            if architecture_guard_report is None: raise RuntimeError('dirty codemod simulation requires architecture guards')
            if self.execution_request.json_report_requested(self.args.json):
                print(json.dumps(json_report_object(CodemodSimulationPayload(simulation, applied=False, post_guard_report=architecture_guard_report, unified_diff=snapshot.unified_diff(simulation))), indent=2))
            else: print(format_architecture_guard_markdown(architecture_guard_report))
            return
        if self.execution_request.json_report_requested(self.args.json):
            payload = json_report_object(CodemodSimulationPayload(simulation, applied=applied, post_guard_report=architecture_guard_report, unified_diff=snapshot.unified_diff(simulation) if self.execution_request.mode.unified_diff_requested else None))
            payload['plan_sequence_simulation'] = sequence_simulation.execution_payload()
            if self.execution_request.finding_projection is not None:
                if self.workflow_scan is None: raise RuntimeError('projected findings require a completed workflow scan')
                if (projected_findings := self.execution_request.projected_finding_report(self.workflow_scan, simulation, source_sequence=sequence_simulation.sequence)) is not None:
                    payload['projected_findings'] = json_report_object(projected_findings)
            print(json.dumps(payload, indent=2))
        else:
            print(f'Codemod apply complete: {simulation.applied_rewrite_count} rewrite(s), {len(simulation.changed_file_paths)} file(s).')
            for line in sequence_simulation.transactional_detail_lines(): print(line)
    def present_operation_preflight_failure(self, error: CodemodOperationPreflightError) -> None:
        if self.execution_request.json_report_requested(self.args.json): print(json.dumps(json_report_object(CodemodPreflightFailurePayload(error.presented)), indent=2))
        else:
            for report in error.reports: print(f'Codemod preflight failed: {report.message}', file=sys.stderr)
@dataclass(frozen=True)
class CodemodPlanExecutionRequest:
    sequence: CodemodPlanSequence
    mode: CodemodExecutionMode
    finding_projection: CodemodFindingProjectionAuthority | None = None
    drop_failing: bool = False
    def execute(self, snapshot, presenter): return self.mode.execute(self.sequence, snapshot, presenter, drop_failing=self.drop_failing)
    @property
    def requires_finding_analysis(self): return not self.mode.requested or self.finding_projection is not None
    def json_report_requested(self, json_flag): return json_flag or self.mode.requires_json_report or self.finding_projection is not None
    def projected_finding_report(self, workflow_scan, simulation, *, source_sequence=None, expected_removed_finding_ids=()): return None if self.finding_projection is None else self.finding_projection.project(workflow_scan, simulation, source_sequence=source_sequence, expected_removed_finding_ids=expected_removed_finding_ids)
    @property
    def exact_recipe_execution(self): return self.mode.exact_recipe_execution(self.sequence, projects_findings=self.finding_projection is not None)
def codemod_recipe_plan_fast_source_snapshot_optional_snapshot(sequence: CodemodPlanSequence, roots: tuple[Path, ...], cwd: Path) -> CodemodSourceSnapshot | None:
    if sequence.requires_complete_source_snapshot: return None
    inputs = PythonModuleInputs.current()
    source_by_path: dict[str, str] = {}
    for requested_path in sequence.explicit_source_paths():
        requested = Path(requested_path)
        candidates = (requested.as_posix(),) if requested.is_absolute() else tuple((p.as_posix() for p in dict.fromkeys((cwd / requested, *(root / requested for root in roots), requested))))
        paths_by_resolved = {inputs.normalized_path(expanded): expanded.as_posix() for fp in candidates if inputs.is_file((expanded := Path(fp).expanduser()))}
        if len(paths_by_resolved) != 1: return None
        source_by_path[requested_path] = inputs.read_text(Path(next(iter(paths_by_resolved.values()))))
    return CodemodSourceSnapshot.from_source_mapping(source_by_path, analysis_roots=roots)
@dataclass(frozen=True, kw_only=True)
class CodemodSynthesisExecution(ABC):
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
            print(f"Applied: wrote {', '.join(sorted((display_path(path) for path in simulation.simulation.changed_file_paths))) or 'no files'}.")
        if self.summary_apply_command is not None:
            for line in sequence_simulation.transactional_detail_lines(): print(line)
    def present_operation_preflight_failure(self, error: CodemodOperationPreflightError) -> None: print(json.dumps(self.operation_preflight_failure_payload(error), indent=2))
@dataclass(frozen=True)
class ScanAnalysisOutcome:
    modules: ParsedModuleSet
    findings: list[RefactorFinding]
    parse_seconds: float
    analysis_seconds: float
    semantic_descent_graph: SemanticDescentGraph | None = None
    analysis_cache_status: type[AnalysisCacheStatus] | None = None
    cache_identity: AnalysisCacheIdentity | None = None
    scan_status: JsonScanStatus | None = None
    cold_scan: ColdScanAnalysis | None = None
    retains_modules: bool = True
    def timing(self, timing: ScanTiming) -> ScanTiming: return replace(timing, analysis_cache_status=self.analysis_cache_status) if self.analysis_cache_status is not None else timing
    def reporting(self, builder: JsonPayloadBuilder) -> JsonPayloadBuilder: return replace(builder, scan_status=self.scan_status) if self.scan_status is not None else builder
    def execution_plan(self, root: Path, report_roots: tuple[Path, ...], cache: AnalysisFindingCache) -> RefactorExecutionPlanReport:
        if self.cache_identity is None: return build_refactor_execution_plan(self.findings, root)
        identity = AnalysisExecutionPlanCacheIdentity.from_analysis_identity(self.cache_identity, root, report_roots)
        return cache.load_execution_plan(identity).cached_or_build_plan(root, identity, self, cache)
    def source_snapshot_for_findings(self, findings: Sequence[RefactorFinding]) -> CodemodSourceSnapshot:
        if self.cold_scan is not None:
            StructuralProgress(f'Parsing repository modules for target fix ({len(findings)} finding(s))').publish()
            return CodemodSourceSnapshot.from_modules(self.cold_scan.parsed().modules, findings)
        if not self.retains_modules: raise RuntimeError('scan outcome retains no parsed modules for a source snapshot')
        return CodemodSourceSnapshot.from_modules(self.modules, findings)
@dataclass(frozen=True)
class DeferredSourceSnapshotBuilder:
    scan_outcome: ScanAnalysisOutcome
    writable_roots: tuple[Path, ...]
    read_only_paths: tuple[str, ...] = ()
    def build_for_all(self) -> CodemodSourceSnapshot: return self.build_for_findings(self.scan_outcome.findings)
    def build_for_findings(self, findings: Sequence[RefactorFinding]) -> CodemodSourceSnapshot:
        if len((modules := self.scan_outcome.modules).modules) >= 128:
            for module in modules.modules:
                module.release_transient_ast_caches()
                module.release_family_batches(keep=(AstTargetDigestFamily,))
            gc.collect()
            release_process_heap_pages()
        StructuralProgress(f'Building source snapshot ({len(modules.modules)} modules, {len(findings)} target finding(s))').publish()
        snapshot = self.scan_outcome.source_snapshot_for_findings(findings)
        return snapshot.with_writable_roots(self.writable_roots, read_only_paths=self.read_only_paths) if (self.writable_roots or self.read_only_paths) else snapshot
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
    focused_loop_cold_enabled: bool
    semantic_descent_cache_context: SemanticDescentGraphCacheContext
    semantic_descent_analysis_source: SemanticDescentGraphAnalysisSource
    def outcome(self) -> ScanAnalysisOutcome: return self._focused_local() if self.focused_loop_cold_enabled else self.cold_outcome_method(self)
    def compact_or_full(self) -> ScanAnalysisOutcome:
        if self.preparse_cache_policy.compact_analysis_compatible and DetectorTypePartition(default_detector_types_for_analysis()).compact_global_complete:
            need_graph = self.args.json and self.json_sections.semantic_descent_graph
            held = self.semantic_descent_cache_context.cached_graph() if need_graph else None
            compact_result = self.compact_global(need_graph and held is None)
            if held is None and compact_result.semantic_descent_graph is not None:
                self.semantic_descent_cache_context.store_exact_graph(compact_result.semantic_descent_graph)
            return ScanAnalysisOutcome(modules=ParsedModuleSet(()), findings=compact_result.findings, parse_seconds=round(compact_result.preparation_seconds, 3), analysis_seconds=round(compact_result.analysis_seconds, 3), semantic_descent_graph=held or compact_result.semantic_descent_graph, analysis_cache_status=compact_result.cache_status, cache_identity=compact_result.cache_identity, scan_status=JsonScanStatus.exact_compact_global(len(default_detector_types_for_analysis()), compact_result.cache_identity, self.roots, self.source_policy), retains_modules=False)
        return self.full()
    def from_fast_cache(self, result: PersistedAnalysisResult | None, *, started: float, parse_modules_if_needed: bool) -> ScanAnalysisOutcome:
        if result is None: return self.outcome()
        if result.cache_status is Hit:
            scan_status = JsonScanStatus.exact_cache(result.cache_identity, self.roots, self.source_policy)
        else:
            detector_types = default_detector_types_for_analysis()
            analyzed = len(EvidenceLocalPartialDetectorSelection.from_detector_types(detector_types).rerun_detector_family)
            scan_status = JsonScanStatus(mode=JsonScanMode.focused_cache_partial, analyzed_detector_count=analyzed, omitted_detector_count=len(detector_types) - analyzed, source_file_count=len(result.cache_identity.source_files))
        filtered = self.path_scope.filter_findings(result.findings)
        if parse_modules_if_needed:
            parsed = self.parsed()
            return ScanAnalysisOutcome(modules=parsed.modules, findings=filtered, parse_seconds=parsed.parse_seconds, analysis_seconds=round(perf_counter() - started, 3), semantic_descent_graph=result.semantic_descent_graph, analysis_cache_status=result.cache_status, cache_identity=result.cache_identity)
        return ScanAnalysisOutcome(modules=ParsedModuleSet(()), findings=filtered, parse_seconds=0.0, analysis_seconds=round(perf_counter() - started, 3), semantic_descent_graph=result.semantic_descent_graph, analysis_cache_status=result.cache_status, cache_identity=result.cache_identity, scan_status=scan_status, retains_modules=False)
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
        return ScanAnalysisOutcome(modules=ParsedModuleSet(()), findings=sort(findings), parse_seconds=round(parse_elapsed, 3), analysis_seconds=round(analysis_elapsed, 3), analysis_cache_status=AnalysisCacheStatus.combine(module_cache_statuses), scan_status=JsonScanStatus(mode=JsonScanMode.focused_local_partial, analyzed_detector_count=len(local_detector_types), omitted_detector_count=len(detector_types) - len(local_detector_types), source_file_count=source_file_count), retains_modules=False)
    def compact_global(self, include_semantic_descent_graph: bool) -> CompactPathAnalysisResult:
        return analyze_compact_roots_with_cache(self.roots, self.config, cache_dir=self.parse_cache_dir, analysis_cache_dir=self.analysis_cache_dir, use_parse_cache=self.args.use_parse_cache, parse_workers=self.args.parse_workers, source_policy=self.source_policy, report_scope=self.path_scope, include_semantic_descent_graph=include_semantic_descent_graph)
    def parsed(self) -> ScanAnalysisOutcome:
        started = perf_counter()
        return ScanAnalysisOutcome(modules=parse_python_module_roots(self.roots, cache_dir=self.parse_cache_dir, use_parse_cache=self.args.use_parse_cache, source_policy=self.source_policy), findings=[], parse_seconds=round(perf_counter() - started, 3), analysis_seconds=0.0)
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
        return ScanAnalysisOutcome(modules=parsed.modules, findings=self.path_scope.filter_findings(analysis_result.findings), parse_seconds=parsed.parse_seconds, analysis_seconds=round(perf_counter() - started, 3), analysis_cache_status=analysis_result.cache_status, cache_identity=analysis_result.cache_identity if isinstance(analysis_result, PersistedAnalysisResult) else None)
@TypeCheckerTimingLedger.scope()
@heavy_run
def _main_without_deadline(invocation: CliCommand) -> int:
    selected_command_type = invocation.selected_command_type
    codemod_execution_mode = invocation.execution_mode
    if selected_command_type is not None and (early_exit_code := selected_command_type.run_before_scan(invocation)) is not None: return early_exit_code
    with invocation.installed_module_cache(): return _scan_main(invocation, selected_command_type, codemod_execution_mode)
def _scan_main(invocation: CliCommand, selected_command_type: type[CliCommand] | None, codemod_execution_mode: CodemodExecutionMode) -> int:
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
    codemod_execution_request = CodemodPlanExecutionRequest(sequence=codemod_plan_sequence, mode=codemod_execution_mode, finding_projection=CodemodFindingProjectionAuthority(config=config, scope=path_scope, analysis_workers=args.analysis_workers, semantic_descent_source=semantic_descent_analysis_source, include_source_index=args.codemod_project_source_index, continuation_plan_out=args.codemod_continuation_plan_out) if args.codemod_project_findings else None, drop_failing=args.drop_failing)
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
    read_only_paths = tuple(dict.fromkeys((str(ExecutionWorkingDirectory.resolve(Path(path)).resolve()) for path in getattr(args, 'read_only_paths', ()))))
    fast_codemod_source_snapshot = None
    if codemod_execution_request.exact_recipe_execution and (not args.include_structural_overlap) and (args.import_lean_export is None) and (selected_command_type is None) and ((fast_codemod_source_snapshot := codemod_recipe_plan_fast_source_snapshot_optional_snapshot(codemod_execution_request.sequence, roots, ExecutionWorkingDirectory.current())) is not None) and (writable_roots or read_only_paths):
        fast_codemod_source_snapshot = fast_codemod_source_snapshot.with_writable_roots(writable_roots, read_only_paths=read_only_paths)
    if fast_codemod_source_snapshot is not None and (fast_codemod_execution_result := CodemodCliExecution(parser=parser, args=args, source_snapshot=fast_codemod_source_snapshot, execution_request=codemod_execution_request).run()) is not None:
        return fast_codemod_execution_result
    needs_source_snapshot = args.include_structural_overlap or codemod_plan_sequence.requires_source_snapshot or (selected_command_type is not None and selected_command_type.requires_source_snapshot())
    requires_parsed_modules = codemod_plan_sequence.requires_source_snapshot or (selected_command_type is not None and selected_command_type.requires_parsed_modules())
    if args.import_lean_export is None:
        preparse_cache_policy = JsonSummaryPreparseCachePolicy(json_enabled=args.json, payload_profile=json_payload_profile, structural_overlap_enabled=args.include_structural_overlap, parsed_modules_required=requires_parsed_modules, analysis_cache_dir=analysis_cache_dir, focused_report_filter=path_scope.has_report_filter)
        preparse_cache_mode = preparse_cache_policy.mode
        focused_loop_cold_enabled = args.json and json_payload_profile.sections.allows_focused_loop_cold_analysis and path_scope.has_report_filter and (not args.context_roots) and not (args.include_structural_overlap or requires_parsed_modules or args.include_execution_plan or args.include_plans or args.plans_only or codemod_requested)
        parse_modules_on_cache_hit = needs_source_snapshot and (not requires_parsed_modules) and analysis_cache_dir is not None and args.use_parse_cache and (not args.include_structural_overlap)
        cold_scan_analysis = ColdScanAnalysis(args=args, roots=roots, config=config, path_scope=path_scope, parse_cache_dir=parse_cache_dir, source_policy=source_policy, analysis_cache_dir=analysis_cache_dir, json_sections=json_payload_profile.sections, preparse_cache_policy=preparse_cache_policy, cold_outcome_method=cold_outcome_method, focused_loop_cold_enabled=focused_loop_cold_enabled, semantic_descent_cache_context=semantic_descent_cache_context, semantic_descent_analysis_source=semantic_descent_analysis_source)
        cache_lookup_enabled = preparse_cache_mode.enabled or parse_modules_on_cache_hit
        def _build_fast_cache_authority() -> FastCachedPathAnalysisAuthority:
            latest_graph = semantic_descent_cache_context.latest_graph() if preparse_cache_policy.uses_evidence_local_partial_reuse and preparse_cache_mode.requires_semantic_descent_cache else None
            fast_source = SemanticDescentGraphAnalysisSource(cached_graph=latest_graph, cache_context=semantic_descent_cache_context) if latest_graph is not None else semantic_descent_analysis_source
            return FastCachedPathAnalysisAuthority(CachedPathAnalysisRequest(roots=roots, config=config, parse_cache_dir=parse_cache_dir, use_parse_cache=args.use_parse_cache, analysis_workers=args.analysis_workers, source_policy=source_policy, report_roots=path_scope.report_roots, reuse_policy=preparse_cache_mode.reuse_policy(focused_report_filter=path_scope.has_report_filter) if preparse_cache_mode.enabled else FastCacheReusePolicy.EXACT_ONLY, semantic_descent_source=fast_source, require_semantic_descent_graph=preparse_cache_mode.requires_semantic_descent_cache, semantic_descent_cache_context=semantic_descent_cache_context, fallback_semantic_descent_graph=latest_graph))
        def _run_default_scan() -> ScanAnalysisOutcome:
            if not (scan_analysis_required and cache_lookup_enabled): return cold_scan_analysis.outcome()
            started = perf_counter()
            return cold_scan_analysis.from_fast_cache(_build_fast_cache_authority().result(), started=started, parse_modules_if_needed=parse_modules_on_cache_hit)
        if scan_analysis_required and preparse_cache_mode.enabled and args.json and (json_payload_profile is JsonPayloadProfile.loop) and (not path_scope.has_report_filter) and (not args.include_execution_plan) and (not args.plans_only):
            started = perf_counter()
            if (summary_cache_result := (fast_cache_authority := _build_fast_cache_authority()).summary_result()) is not None:
                timing = ScanTiming(parse_seconds=0.0, analysis_seconds=round(perf_counter() - started, 3), analysis_cache_status=Hit)
                print(json.dumps(json_loop_cache_payload_builder_build(summary_cache_result, timing, roots, source_policy), indent=2))
                return 0
            scan_outcome = cold_scan_analysis.from_fast_cache(fast_cache_authority.result(), started=started, parse_modules_if_needed=parse_modules_on_cache_hit)
        else: scan_outcome = resolve_command_scan(args, cold_scan_analysis, _run_default_scan) if scan_analysis_required else _run_default_scan()
    else:
        try: lean_findings = analyze_lean_export(args.import_lean_export)
        except (OSError, json.JSONDecodeError, LeanExportError) as error: parser.error(str(error))
        scan_outcome = ScanAnalysisOutcome(modules=ParsedModuleSet(()), findings=lean_findings, parse_seconds=0.0, analysis_seconds=0.0)
    modules = scan_outcome.modules
    findings = scan_outcome.findings
    plans = None
    execution_plan = None
    planning_seconds = 0.0
    source_index_seconds = 0.0
    if selected_command_type is not None:
        command_snapshot_builder = DeferredSourceSnapshotBuilder(scan_outcome=scan_outcome, writable_roots=writable_roots, read_only_paths=read_only_paths) if needs_source_snapshot else None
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
    if needs_source_snapshot:
        started = perf_counter()
        source_snapshot = DeferredSourceSnapshotBuilder(scan_outcome=scan_outcome, writable_roots=writable_roots, read_only_paths=read_only_paths).build_for_all()
        source_index_seconds = round(perf_counter() - started, 3)
    if args.include_structural_overlap:
        structural_overlap = build_structural_overlap_report(findings, source_snapshot.source_index, limits=StructuralOverlapReportLimits(maximum_group_count=args.structural_overlap_max_groups, minimum_finding_count=2))
    if architecture_guard_rules: architecture_guard_report = evaluate_architecture_guards(source_snapshot.source_index, source_snapshot.sources_by_file_path, architecture_guard_rules)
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
        print(MarkdownReportRenderer(semantic_descent_source=semantic_descent_source).report(findings, plans, execution_plan=execution_plan, economics=economics, change_budget=change_budget, timing=timing, structural_overlap=structural_overlap, architecture_guard_report=architecture_guard_report, raw_findings=args.raw_findings))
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
    parser.add_argument('--read-only-path', dest='read_only_paths', action='append', default=[], metavar='PATH', help='File or directory path inside the primary root that nra fix must treat as read-only consumer context (repeatable).')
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
    for ro_path in args.read_only_paths: scan_argv.extend(('--read-only-path', ro_path))
    if args.apply: scan_argv.append('--codemod-apply')
    if args.drop_failing: scan_argv.append('--drop-failing')
    if args.parse_workers is not None: scan_argv.extend(('--parse-workers', str(args.parse_workers)))
    if args.analysis_workers is not None: scan_argv.extend(('--analysis-workers', str(args.analysis_workers)))
    if args.json: scan_argv.append('--json')
    with ScanCache.scope(): return _main_without_deadline(CliCommand.from_argv(tuple(scan_argv)))
@ScanCache.scope()
def main(*, hard_exit_on_deadline: bool=False, execution_options: CliExecutionOptions=ParsedCliExecutionOptions()) -> int:
    if (query_argv := ExecutionArgv.subcommand_tail('query')) is not None: return run_query_argv(query_argv, use_heavy_run=True)
    if (codemod_argv := ExecutionArgv.subcommand_tail('codemod')) is not None:
        record_ghost_hit(f"nra:codemod:{(codemod_argv[0] if codemod_argv and (not codemod_argv[0].startswith('-')) else 'help')}", repo='NominalRefactorAdvisor')
        return run_codemod_argv(codemod_argv)
    invocation = CliCommand.from_argv(ExecutionArgv.current(), execution_options=execution_options)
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
