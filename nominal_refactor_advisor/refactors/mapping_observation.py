from __future__ import annotations
import ast
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property

from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodDocumentSimulationCarrier, CodemodPlanDocumentSimulation, CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget, SourceRewriteTargetPreflightDetail
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceRetainedSpanIndex, SourceTargetEditor, SourceTextGeometry, SourceTextSpan
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority
from nominal_refactor_advisor.native_call import CopiedNativeNamespace
from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
from nominal_refactor_advisor.product_flow import SourceFlowOperation, SourceProductFlowProjection
from nominal_refactor_advisor.source_geometry import SourceByteSpan

@dataclass(frozen=True)
class SourceReadCorrespondence(CodemodDocumentSimulationCarrier):
    before: SourceProductFlowProjection
    after: SourceProductFlowProjection
    def corresponding_calls(self, operations: Iterable[SourceFlowOperation]) -> tuple[SourceFlowOperation, ...]:
        operations = tuple(operations)
        for operation in operations:
            if not isinstance(operation.node, ast.Call) or self.before.call_operation(SourceByteSpan.require_node(operation.node)) is not operation:
                raise ValueError('Call correspondence requires an original canonical call')
        spans = self.retained_span_index.project((SourceTextSpan(*self.before_geometry.required_node_offsets(operation.node)) for operation in operations))
        corresponding = []
        for span in spans:
            if (operation := self.after_calls_by_span.get(span)) is None: raise ValueError('Retained text has no unique corresponding call')
            if self.after.call_operation(SourceByteSpan.require_node(operation.node)) is not operation: raise ValueError('Retained call has no original operation association')
            corresponding.append(operation)
        return tuple(corresponding)
    @cached_property
    def after_calls_by_span(self) -> dict[SourceTextSpan, SourceFlowOperation]: return UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(self.after.call_operations_by_span.values(), lambda operation: SourceTextSpan(*self.after_geometry.required_node_offsets(operation.node)))
    @cached_property
    def retained_span_index(self) -> SourceRetainedSpanIndex:
        batch = self.document_simulation.edit_batch
        compiler = batch.compiler
        path = self.before.module.file_path
        return SourceRetainedSpanIndex(self.before_geometry, SourceTargetEditor(compiler.sources_by_file_path, compiler.source_index.target_by_id[SourceRewriteTarget(file_path=path).required_target_id(compiler.source_index)]).ordered_windows((window for window in batch.windows if window.physical_edit.file_path == path)))
    def __post_init__(self) -> None:
        if (original := self.before.module).module_path_identity != (rewritten := self.after.module).module_path_identity: raise ValueError('Read correspondence requires the same module identity')
        if not (document := self.document_simulation).simulation.parse_validation.parse_valid: raise ValueError('Read correspondence requires a parsed rendering')
        if not document.simulation.base_revision_by_file_path[original.file_path].matches_source(original.source): raise ValueError('Read correspondence requires the original document revision')
        if rewritten.source != document.required_after_snapshot.sources_by_file_path[rewritten.file_path]: raise ValueError('Read correspondence requires the exact rewritten source')
    @cached_property
    def before_geometry(self) -> SourceTextGeometry: return SourceTextGeometry(self.before.module.source)
    @cached_property
    def after_geometry(self) -> SourceTextGeometry: return SourceTextGeometry(self.after.module.source)


@dataclass(frozen=True, kw_only=True)
class RequireDictionaryCopyMappingOperation(SourceReprovedOperation):
    call_spans: tuple[SourceByteSpan, ...]
    def selected_calls(self, snapshot: CodemodSourceSnapshot) -> tuple[NativeReferenceEnvironment, tuple[SourceFlowOperation, ...]]:
        _, digest = self.target_digest(snapshot)
        module = snapshot.parsed_module_for_source_path(digest.file_path)
        environment = snapshot.product_flow_repository.native_reference_environment(module)
        if not self.call_spans: raise ValueError('Mapping requirement needs at least one selected copy')
        operations = tuple((environment.source.call_operation(span) for span in self.call_spans))
        geometry = SourceTextGeometry(module.source)
        start, end = geometry.target_span_offsets(digest)
        for operation in operations:
            call_start, call_end = geometry.required_node_offsets(operation.node)
            if not start <= call_start < call_end <= end: raise ValueError('Selected dictionary copy is outside the declared target')
        return (environment, operations)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        self.selected_calls(snapshot)
        return ()
    def reproved_simulation_reports(self, simulation: CodemodPlanDocumentSimulation) -> tuple[CodemodOperationPreflightReport, ...]:
        self.require_mapping(simulation)
        return (CodemodOperationPreflightReport(operation=self.operation_key(), status=CodemodPreflightStatus.PASSED, message='Complete unordered copied mappings are preserved', detail=SourceRewriteTargetPreflightDetail(self.target)),)
    def require_mapping(self, simulation: CodemodPlanDocumentSimulation) -> None:
        before, originals = self.selected_calls(simulation.after_snapshot_projection.base_snapshot)
        snapshot = simulation.required_after_snapshot
        after = snapshot.product_flow_repository.native_reference_environment(snapshot.parsed_module_for_source_path(before.source.module.file_path))
        for original, current in zip(originals, SourceReadCorrespondence(simulation, before.source, after.source).corresponding_calls(originals), strict=True):
            CopiedNativeNamespace.from_call(before, original).require_same_mapping(CopiedNativeNamespace.from_call(after, current))
