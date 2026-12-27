from __future__ import annotations
import ast
from abc import abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import AstParentIndex
from nominal_refactor_advisor.codemod_call_source import DeclaredCallAuthority
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_semantics import CodemodPreflightStatus
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from functools import partial
from nominal_refactor_advisor.codemod_selector_models import SelectionCountExpectation, SelectionCountPayloadValueCodec
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind, codemod_payload_field

@dataclass(frozen=True)
class CallRequirementResolution:
    consumer: str
    provider: str
    call_count: int
    _variant: str = ''
DeclaredCallRequirementResolution = partial(CallRequirementResolution, _variant='DeclaredCallRequirementResolution')

@dataclass(frozen=True)
class AbsentDeclarationRequirementResolution:
    scope: str
    absent_qualname: str

@dataclass(frozen=True)
class InheritanceRequirementResolution:
    consumer: str
    provider: str
    inherited: bool
IterationCallRequirementResolution = partial(CallRequirementResolution, _variant='IterationCallRequirementResolution')

@dataclass(frozen=True, kw_only=True)
class MaintenanceRequirementOperation(RepositorySourceReprovedOperation):

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        self.required_resolution(snapshot)
        return ()

    def required_resolution(self, snapshot: CodemodSourceSnapshot) -> object:
        return snapshot.retained_operation_derivation((self, MaintenanceRequirementOperation.required_resolution), lambda: self.requirement_resolution(snapshot))

    def preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        try:
            resolution = self.required_reproof(lambda: self.required_resolution(context.execution_snapshot()))
        except CodemodOperationPreflightError as error:
            return (error.report,)
        return (CodemodOperationPreflightReport(operation=self.operation_key(), status=CodemodPreflightStatus.PASSED, message='Positive maintenance requirement proved', detail=resolution),)

    @abstractmethod
    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> object:
        ...

@dataclass(frozen=True, kw_only=True)
class RequireDeclaredCallOperation(MaintenanceRequirementOperation):

    callee: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(
        kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC,
        record_type=SourceRewriteTarget,
    ))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> CallRequirementResolution:
        _consumer_id, consumer = self.target_digest(snapshot)
        return DeclaredCallRequirementResolution(consumer=consumer.qualname, provider=(provider := snapshot.source_index.target_by_id[self.callee.required_target_id(snapshot.source_index)]).qualname, call_count=len(DeclaredCallAuthority(snapshot, consumer, provider).calls(self.selection_count)))

@dataclass(frozen=True, kw_only=True)
class RequireAbsentDeclarationOperation(MaintenanceRequirementOperation):
    forbidden: SourceRewriteTarget

    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> AbsentDeclarationRequirementResolution:
        _scope_id, scope = self.target_digest(snapshot)
        if not scope.node_kind.is_module:
            raise ValueError('Absent-declaration scope must be a module')
        if (target := self.forbidden.optional_target_id(snapshot.source_index)) is not None:
            raise ValueError(f'Competing declaration still exists: {snapshot.source_index.target_by_id[target].qualname!r}')
        if self.forbidden.candidate_targets(snapshot.source_index, self.forbidden.optional_file_path(snapshot.source_index)):
            raise ValueError('Competing declaration target is ambiguous')
        return AbsentDeclarationRequirementResolution(scope=scope.file_path, absent_qualname=self.forbidden.qualname or '')

@dataclass(frozen=True, kw_only=True)
class InheritanceRequirementOperation(MaintenanceRequirementOperation):
    provider: SourceRewriteTarget

    def resolved_inheritance(self, snapshot: CodemodSourceSnapshot) -> InheritanceRequirementResolution:
        consumer = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        provider = ResolvedClassTarget.from_rewrite_target(snapshot, self.provider)
        return InheritanceRequirementResolution(consumer=consumer.qualname, provider=provider.qualname, inherited=provider.required_symbol(snapshot) in snapshot.required_class_family_index.ancestor_symbols(consumer.required_symbol(snapshot)))

@dataclass(frozen=True, kw_only=True)
class RequireInheritanceOperation(InheritanceRequirementOperation):

    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> InheritanceRequirementResolution:
        if not (resolution := self.resolved_inheritance(snapshot)).inherited:
            raise ValueError(f'{resolution.consumer!r} does not inherit {resolution.provider!r}')
        return resolution

@dataclass(frozen=True, kw_only=True)
class ForbidInheritanceOperation(InheritanceRequirementOperation):

    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> InheritanceRequirementResolution:
        if (resolution := self.resolved_inheritance(snapshot)).inherited:
            raise ValueError(f'{resolution.consumer!r} still inherits {resolution.provider!r}')
        return resolution

@dataclass(frozen=True, kw_only=True)
class RequireCallOutsideIterationOperation(MaintenanceRequirementOperation):

    callee: SourceRewriteTarget = codemod_payload_field(SinglePayloadRecordValueCodecABC(
        kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC,
        record_type=SourceRewriteTarget,
    ))
    selection_count: SelectionCountExpectation = codemod_payload_field(SelectionCountPayloadValueCodec(), default_factory=SelectionCountExpectation)
    def requirement_resolution(self, snapshot: CodemodSourceSnapshot) -> CallRequirementResolution:
        consumer_id, consumer = self.target_digest(snapshot)
        provider = snapshot.source_index.target_by_id[self.callee.required_target_id(snapshot.source_index)]
        calls = DeclaredCallAuthority(snapshot, consumer, provider).calls(self.selection_count)
        consumer_node = snapshot.ast_target_nodes_by_id[consumer_id]
        parents = AstParentIndex.of(consumer_node).parent_by_node
        call_nodes = {SourceByteSpan.require_node(node): node for node in ast.walk(consumer_node) if isinstance(node, ast.Call)}
        if (repeated_lines := tuple(sorted({loop.lineno for call in calls for node in (call_nodes[call.call.source_span],) for loop in self.repeated_ancestors(node, parents)}))):
            raise ValueError(f'Provider call executes inside repeated regions at lines {repeated_lines!r}')
        return IterationCallRequirementResolution(consumer=consumer.qualname, provider=provider.qualname, call_count=len(calls))

    @classmethod
    def repeated_ancestors(cls, node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> tuple[ast.AST, ...]:
        repeated = []
        child = node
        parent = parents.get(child)
        while parent is not None:
            if isinstance(parent, ast.For | ast.AsyncFor):
                if child is not parent.iter:
                    repeated.append(parent)
            elif isinstance(parent, ast.While) or (isinstance(parent, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp) and node is not (outer_iter := parent.generators[0].iter) and (node not in ast.walk(outer_iter))):
                repeated.append(parent)
            child = parent
            parent = parents.get(parent)
        return tuple(repeated)
