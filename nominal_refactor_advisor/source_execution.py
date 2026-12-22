from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import typing_extensions
import ast
import builtins
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from types import CellType, FunctionType, MappingProxyType
from typing import ClassVar, Generic, TypeVar, cast
from nominal_refactor_advisor.ast_projection import explicit_metaclass, require_explicit_metaclass
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.call_binding import CompactCallArgument, CompactCallBinding, CompactFunctionParameter, CompactFunctionSignature
from nominal_refactor_advisor.captured_reference import AdmittedExecutionPrefixABC, CapturedFlowPrefix, CapturedEntryContents, CapturedReferenceEffectsABC, CapturedReferenceKernel, CapturedReferenceResolution, CapturedReferenceViolation, CapturedSlotQuery, ClassArgumentTransportABC, ChildExecutionPrefix, ContextualMutation, CreatedNamespaceDictionary, DefinitionApplicationPrefix, EmptyDictionaryCreation, FunctionInvocationPrefix, InitializerInvocationPrefix, InitialNamespaceContents, InitialNativeFrame, InitialNativeIsland, InstanceProtocolEvidenceABC, ImportQuery, NamespaceContentsABC, NamespaceCreationEvidenceABC, NamespaceEvidenceABC, NamespaceMemberInventory, CapturedNativeObject, NativeTypeCapture, NativeTypePremise, OpaqueCapturedObjectOperations, OpenCapturedReference, RecordedNamespace, SequentialExecutionPrefix, SingleFlowPrefix, SourceActivationAuthorityABC, SourceDefinitionApplicationAuthorityABC, ValueQuery
from nominal_refactor_advisor.class_namespace import SourceExecutionEffectEvidence
from nominal_refactor_advisor.class_mro import DeclarationMroType
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.lexical_bindings import DefaultedParameterSource, FunctionParameterSource, ParameterDefaultQuestion, UndefaultedParameterSource, ImportedNameOrigin, ImportOriginResolverABC
from nominal_refactor_advisor.native_class_mro import NativeClassMroDeclaration
from nominal_refactor_advisor.native_compilation import CPythonClassConstructionField, ExactNativeClassCapture, ExactNativeClassPrologue, ExactNativeFunctionExecution, ModuleNativeFrameOrigin, NativeAttributeValue, NativeAnnotationNamespaceValue, NativeBindingTransfer, NativeBindingTransferResolverABC, NativeCallValue, NativeCaptureSite, NativeClassClosureValue, NativeLocalValue, NativeClassCaptureResolverABC, NativeClassPrologueResolverABC, NativeConstantStore, NativeDefinitionApplication, NativeCompletionResolverABC, NativeCreationBackend, NativeDiscardValue, NativeImportValue, NativeImportMemberValue, NativeItemStoreValue, NativeListValue, NativeEmptyDictionaryValue, NativeFrameOriginResolverABC, NativeFunctionExecution, NativeFunctionValue, NativeNameValue, NativeProducedValue, NativeReadValue, NativeReturn, NativeStackEffectABC, NativeSubscriptionValue, NativeTupleValue, NativeTypedValue, NativeValueResolverABC, NativeValueStore, GeneratedClassNativeFrameOrigin, OpenNativeClassCapture, OpenNativeClassPrologue, OpenNativeFrameOrigin, SourceNativeFrameOrigin
from nominal_refactor_advisor.native_declarations import NativeConstantContentsABC, NativeDeclaration, NativeDeclarationFamily, NativeDictionaryKey, QualifiedDeclaration
from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
from nominal_refactor_advisor.native_call import NativeDecoratorContract, CallAuthority, DefaultObjectConstruction, NativeDefinitionApplicationAuthorityABC, NativeDescriptorArgumentABC, NativeDescriptorResult, NativePythonFunctionSource, SignatureCallAuthorityABC
from nominal_refactor_advisor.product_flow import AttributeResultValue, CompactAttributeTarget, CompactBranchPredicateResolverABC, CompactBindingValueResolverABC, CompactBindingVisit, CompactCallableReferenceUse, CompactClassDeclaration, CompactCompilerOperandUse, CompactDefinitionResolverABC, CompactDefinitionSource, CompactDefinitionTarget, CompactDescriptorAccess, CompactEvaluatedAssignment, CompactEvaluatedResult, CompactFlowContext, CompactFlowPosition, CompactFlowValue, CompactFunctionCall, CompactFunctionDeclaration, CompactFunctionTargetResolutionViolation, CompactImportTarget, CompactItemTarget, CompactLexicalBindingTargetABC, CompactMutation, CompactMutationResolverABC, CompactResultCompletionResolverABC, CompactNativeCapture, CompactPositionedReference, CompactSubscription, CompactTupleValue, CompactValueUse, CompactValueDestinationKind, CompilerOperandValue, CompilerStoredValue, FlowFrameResolverABC, ForwardedResultValue, InitialCompactParameterBinding, SourceFlowEvaluation, SourceFlowEvent, SourceFlowOperation, SourceProductFlowProjection, SubscriptionResultValue, source_product_flow_projection
from nominal_refactor_advisor.registry_identity import AutoRegisterClassAuthority
from nominal_refactor_advisor.source_entry import DeclaredNativeOperationBehavior, DeclaredOperationCompletion, DeclaredOperationCondition, SourceDefinitionAvailabilityABC, ImportedSourceModuleEntryPremise, SourceImportEffects, SourceMemberImportAuthorityABC, SourceExecutionEntryABC, SourceModuleEntryPremise
from nominal_refactor_advisor.source_geometry import SourceByteSpan
from nominal_refactor_advisor.value_expression import FunctionExpression, LexicalValueReference, LiteralExpressionEffects, OpaqueValueExpression
SourceDefinitionNodeT = TypeVar('SourceDefinitionNodeT', bound=ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)

class SourceNativeFrameResolver(NativeFrameOriginResolverABC[CompactFlowContext]):
    execution: SourceExecutionABC
    def require_event_available_in(self, prefix: AdmittedExecutionPrefixABC, event: SourceFlowEvent) -> None:
        if (endpoint := prefix.endpoint).capture_kernel(self.execution.kernel)._admitted_prefix(endpoint.context, endpoint.position) is not prefix:
            raise ValueError('Source event requires the canonical closed source cut')
        prefix.require_event(self.native_frame_context, event, self.native_frame_prefix.endpoint.frame)
    def require_complete_source_cut(self, prefix: AdmittedExecutionPrefixABC) -> None:
        if prefix is not self.execution.required_prefix(self.native_frame_context, None): raise ValueError('Native continuation requires the complete original source cut')
    @property
    @abstractmethod
    def native_frame_context(self) -> CompactFlowContext: raise NotImplementedError
    @property
    @abstractmethod
    def native_frame_prefix(self) -> AdmittedExecutionPrefixABC: raise NotImplementedError
    def _module_frame_origin_resolution(self, origin: ModuleNativeFrameOrigin) -> CompactFlowContext:
        if (context := self.native_frame_context) is not self.execution.source.module_context or origin.compilation is not self.execution.module.native_compilation.identity:
            raise ValueError('Native origin belongs to a different module activation')
        return context
    def _source_frame_origin_resolution(self, origin: SourceNativeFrameOrigin) -> CompactFlowContext:
        if isinstance((namespace := (endpoint := self.native_frame_prefix.endpoint).frame.locals), OpenCapturedReference): namespace.require_closed()
        namespace.require_native_creator(origin.execution)
        return endpoint.context
    def _generated_class_frame_origin_resolution(self, origin: GeneratedClassNativeFrameOrigin) -> CompactFlowContext: raise ValueError('Generated class frame has no matching source entry')
    def _open_frame_origin_resolution(self, origin: OpenNativeFrameOrigin) -> CompactFlowContext: raise ValueError('Native origin has no admitted executing frame')

class SourceCompletedReturnABC(SourceNativeFrameResolver):
    @property
    @abstractmethod
    def operation(self) -> SourceFlowOperation: raise NotImplementedError
    @abstractmethod
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn: raise NotImplementedError
    @abstractmethod
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int: raise NotImplementedError
    @property
    def completion_evaluation(self) -> SourceFlowEvaluation:
        if (source := self.execution.source).event_operation((operation := self.operation).event) is not operation: raise ValueError('Completion evaluation requires its original operation')
        if len((candidates := tuple((evaluation for evaluation in source.evaluation_bounds_by_node.get(operation.node, ()) if evaluation.owner is operation.owner)))) != 1:
            raise ValueError('Completion has no unique original evaluation')
        return candidates[0]

class SourceInstalledReturnABC(SourceCompletedReturnABC):
    @abstractmethod
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer: raise NotImplementedError
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int: return self.require_native_installation(prefix).instruction_offset

class SourceNativeProductionABC(ABC):
    execution: SourceExecutionABC
    @abstractmethod
    def _require_native_production(self, value: NativeProducedValue) -> None: raise NotImplementedError

class SourceNativeOperandInventoryABC(SourceNativeProductionABC):
    @property
    @abstractmethod
    def source_completion_prefix(self) -> AdmittedExecutionPrefixABC: raise NotImplementedError

@dataclass(frozen=True, eq=False)
class SourceDefinitionEntry(SourceActivationAuthorityABC, SourceNativeFrameResolver, Generic[SourceDefinitionNodeT]):
    execution: SourceExecutionABC
    node: SourceDefinitionNodeT
    native_frame_context = AliasProperty[CompactFlowContext]('parent_context')
    parent_prefix = AliasProperty[AdmittedExecutionPrefixABC]('native_frame_prefix')
    environment = AliasProperty[NativeReferenceEnvironment]('execution')
    activation_context = AliasProperty[CompactFlowContext]('parent_context')
    activation_position = AliasProperty[CompactFlowPosition]('definition.target.header_position')
    activation_prefix = AliasProperty[AdmittedExecutionPrefixABC]('parent_prefix')
    @property
    def native_result_store(self) -> NativeValueStore:
        decorators = self.decorator_nodes
        store = self.execution.module.native_compilation.value_store_for(SourceByteSpan.require_node(decorators[0] if decorators else self.node), SourceByteSpan.require_node(self.node), self.definition.target.bound_name)
        store.frame.resolve(self)
        return store
    @property
    def decorator_nodes(self) -> tuple[ast.expr, ...]:
        self.require_original_operation()
        nodes = self.node.decorator_list
        uses = self.definition.target.decorator_uses
        if len(nodes) != len(uses) or any((self.execution.source_operation(self.parent_context, use).node is not node for node, use in zip(nodes, uses))):
            raise ValueError('Definition decorators differ from their original source chain')
        return tuple(nodes)
    def require_operation_kind(self) -> None:
        if self.execution.definition_operation(self.node) is not self.operation or self.definition is not self.operation.event: raise ValueError('Definition requires its original canonical source operation')
    @cached_property
    def native_frame_prefix(self) -> AdmittedExecutionPrefixABC: return self.execution.required_prefix(self.parent_context, self.definition.target.header_position)
    @cached_property
    def operation(self) -> SourceFlowOperation: return self.execution.definition_operation(self.node)
    @cached_property
    def definition(self) -> CompactMutation[CompactDefinitionTarget]: return cast(CompactMutation[CompactDefinitionTarget], self.operation.event)
    @cached_property
    def context(self) -> CompactFlowContext: return self.execution.context_for_owner(self.definition.target.owner)
    @cached_property
    def parent_context(self) -> CompactFlowContext: return self.execution.context_for_owner(self.operation.owner)
    @property
    def creation_results(self) -> tuple[SourceDefinitionResultABC, ...]: raise ValueError('Definition result application chain remains unproved')

class SourceDefinitionResultABC(CapturedReferenceResolution, SourceInstalledReturnABC, SourceDefinitionAvailabilityABC):
    creation: SourceDefinitionEntry
    def native_descriptor_constructor(self) -> NativeDeclaration:
        self.require_closed()
        raise ValueError('Native descriptor construction remains unproved')
    def native_method_descriptor(self) -> SourceNativeDecoratorApplication:
        self.require_closed()
        raise ValueError('Native raw-function descriptor binding remains unproved')
    def require_available_in(self, prefix: AdmittedExecutionPrefixABC) -> None:
        creation = self.creation
        creation.require_original_operation()
        self.require_closed()
        creation.require_event_available_in(prefix, creation.definition)
    def require_available_at(self, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        if isinstance((prefix := resolver._admitted_prefix(context, position)), OpenCapturedReference): prefix.require_closed()
        self.require_available_in(prefix)
        return prefix
    def require_available_for(self, authority: CallAuthority) -> AdmittedExecutionPrefixABC:
        if not isinstance((environment := authority.environment), SourceExecutionABC): raise TypeError('Definition use requires its original source execution')
        prefix = authority.prefix
        environment.entry.require_definition_available(authority, self, prefix)
        return prefix
    def require_installation_name(self, installation: NativeBindingTransfer) -> NativeBindingTransfer:
        if installation.name != self.creation.definition.target.bound_name: raise ValueError('Native installation differs from its original source binding')
        return installation

class SourceDefinitionCapture(SourceDefinitionResultABC):
    def source_definition(self) -> CompactDefinitionSource:
        self.require_closed()
        return (self.creation.parent_context, self.creation.definition)
    def proves_same_object(self, other: CapturedReferenceResolution) -> bool:
        if not isinstance(other, SourceDefinitionCapture): return False
        self.require_closed()
        other.require_closed()
        return self.creation.execution is other.creation.execution and self.creation.node is other.creation.node
    def require_release_from(self, kernel: CapturedReferenceKernel, slot: CapturedSlotQuery) -> None:
        if kernel is not self.creation.execution.kernel: raise ValueError('Source definition belongs to another execution admission')
        slot.require_independent_reference(kernel, self)

class SourceFunctionCreationABC(NativeTypeCapture, NativeDescriptorArgumentABC, OpaqueCapturedObjectOperations, SourceNativeFrameResolver):
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    native_type: ClassVar[type] = FunctionType
    @property
    @abstractmethod
    def native_execution(self) -> NativeFunctionExecution: raise NotImplementedError
    @property
    @abstractmethod
    def creation_position(self) -> CompactFlowPosition: raise NotImplementedError
    def require_descriptor_argument(self) -> None:
        native = self.native_execution
        self.execution.module.native_compilation.execution_outcome.require_function(native)
        native.require_creation().frame.resolve(self)
        if (position := self.creation_position).branch_path or position.evaluation_path: raise ValueError('Conditional or repeated function creation remains unproved')
        _ = self.native_frame_prefix
    def require_native_function_operand(self, value: NativeFunctionValue) -> None:
        self.require_descriptor_argument()
        if value.creation.instruction_offset != self.native_execution.require_creation().instruction_offset: raise ValueError('Native operand has a different original function creation')

@dataclass(frozen=True, eq=False)
class SourceCreatedFunctionCapture(SourceDefinitionEntry[ast.FunctionDef | ast.AsyncFunctionDef], SourceDefinitionCapture, SourceFunctionCreationABC):
    creation_position = AliasProperty[CompactFlowPosition]('definition.position')
    @classmethod
    def from_binding(cls, execution: SourceExecutionABC, binding: CompactMutation) -> SourceCreatedFunctionCapture: return cls(execution, cast(ast.FunctionDef | ast.AsyncFunctionDef, execution.source.event_operation(binding).node))
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_native_installation(prefix)
        self.require_complete_source_cut(prefix)
        return self.execution.module.native_compilation.return_after(self.native_execution)
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer:
        self.require_available_in(prefix)
        return self.require_installation_name(self.native_execution.require_installation())
    @property
    def declaration(self) -> CompactFunctionDeclaration:
        self.require_original_operation()
        if (declaration := self.context.flow.owner.declaration) is None: raise ValueError('Function result requires its actual function declaration')
        return declaration
    @property
    def native_execution(self) -> NativeFunctionExecution:
        if self.declaration.execution is not (native := self.execution.module.native_compilation.execution_for(SourceByteSpan.require_node(self.node))):
            raise ValueError('Function creation remains unproved: different compiler receipt')
        return native
    @cached_property
    def original_class_cell_attachment(self) -> SourceClassCellAttachment: return SourceClassCellAttachment(self)
    def call_authority(self, environment: NativeReferenceEnvironment, context: CompactFlowContext, call: CompactFunctionCall) -> CallAuthority: return SourceFunctionCall.for_call(environment, context, call)
    def definition_application_activation(self, application: SourceDefinitionDecoratorApplicationABC) -> SourceFunctionActivationABC: return SourceDefinitionFunctionActivation(application, self)
    def require_definition_application_argument(self) -> None: self.require_descriptor_argument()
    def require_fresh_function_namespace(self, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_available_in(prefix)
        self.execution.entry.require_external_noninterference(prefix)
        self.execution.module.native_compilation.require_fresh_function_namespace(self.native_execution)
    def require_nonabstract_member(self, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_fresh_function_namespace(prefix)
        NativeCreationBackend.current().require_nonabstract_member_type(self.native_type)
    @property
    def creation(self) -> SourceDefinitionEntry: return self
    def result(self) -> CapturedReferenceResolution:
        result = self.creation_results[-1]
        result.require_closed()
        return result
    @cached_property
    def creation_results(self) -> tuple[SourceCreatedFunctionCapture | SourceNativeDecoratorApplication, ...]: return (self, *(SourceNativeDecoratorApplication(self, index) for index in range(len(self.definition.target.decorator_uses))))
    def require_closed(self) -> None:
        self.require_descriptor_argument()
        if self.definition.target.decorator_uses: raise ValueError('Function decorator result remains unproved')
        self.execution.require_binding_write(self.node)

@dataclass(frozen=True)
class _UnboundEntryParameter(ParameterDefaultQuestion[CapturedReferenceResolution]):
    execution: SourceExecutionABC
    def defaulted(self, source: DefaultedParameterSource) -> CapturedReferenceResolution:
        value = self.execution.capture_value(source.default)
        value.require_closed()
        return value
    def undefaulted(self, source: UndefaultedParameterSource) -> CapturedReferenceResolution: raise ValueError('Function entry has no bound parameter value')

class SourceFunctionActivationABC(ClassArgumentTransportABC):
    environment: NativeReferenceEnvironment
    callee: SourceCreatedFunctionCapture
    caller_prefix: AdmittedExecutionPrefixABC
    @abstractmethod
    def argument_values(self, parameter_name: str) -> tuple[CapturedReferenceResolution, ...] | None: raise NotImplementedError
    def require_argument_value(self, value: CapturedReferenceResolution) -> None: value.require_closed()
    @abstractmethod
    def callee_prefix(self, child: AdmittedExecutionPrefixABC) -> AdmittedExecutionPrefixABC: raise NotImplementedError
    @abstractmethod
    def require_canonical_activation(self) -> None: raise NotImplementedError
    @cached_property
    def initial_entries(self) -> Mapping[NativeDictionaryKey, CapturedReferenceResolution]:
        parameters = FunctionParameterSource.from_arguments(self.callee.node.args)
        declaration = self.callee.declaration
        if len(parameters) != len(declaration.signature.parameters) or any((source.argument.arg != parameter.name or source.kind is not parameter.kind for source, parameter in zip(parameters, declaration.signature.parameters, strict=True))):
            raise ValueError('Function entry parameters differ from their declaration')
        entries: dict[NativeDictionaryKey, CapturedReferenceResolution] = {}
        for source in parameters:
            values = self.argument_values(source.argument.arg)
            if source.kind.variadic: raise ValueError('Variadic function activation remains unproved')
            if values is None: value = source.answer(_UnboundEntryParameter(self.callee.execution))
            else:
                if len(values) != 1: raise ValueError('Function parameter requires one original argument')
                value, = values
                self.require_argument_value(value)
            entries[source.argument.arg] = value
        return MappingProxyType(entries)
    @property
    def entry_continuation(self) -> NativeReturn:
        _ = self.initial_entries
        function = self.callee
        function.native_execution.mode.require_immediate_activation()
        return function.execution.module.native_compilation.return_from(function.native_execution).require_from_entry()
    @cached_property
    def activation(self) -> SourceFunctionExecution: return SourceFunctionExecution(SourceFunctionEntry(self))

class SourceFunctionCall(SignatureCallAuthorityABC, SourceFunctionActivationABC):
    def initializer_signature_projection(self) -> None:
        self.callee.require_closed()
        return None
    @property
    def source_signature_declarations(self) -> tuple[CompactFunctionDeclaration, ...]: return (self.callee.declaration,)
    @cached_property
    def callee(self) -> SourceCreatedFunctionCapture:
        if not isinstance((value := super().callee), SourceCreatedFunctionCapture): raise TypeError('Source call requires its original function capture')
        return value
    @property
    def caller_prefix(self) -> AdmittedExecutionPrefixABC:
        function = self.callee
        prefix = function.require_available_for(self)
        function.execution.entry.require_external_noninterference(prefix)
        return prefix
    @property
    def signature(self) -> CompactFunctionSignature:
        _ = self.caller_prefix
        return self.callee.declaration.signature
    def argument_values(self, parameter_name: str) -> tuple[CapturedReferenceResolution, ...] | None: return None if (argument := self.bound_arguments.argument_for(parameter_name)) is None else tuple((self.environment.kernel._read_use(value, self.context, frozenset()) for value in argument.values))
    def callee_prefix(self, child: AdmittedExecutionPrefixABC) -> AdmittedExecutionPrefixABC: return FunctionInvocationPrefix(self.caller_prefix, self.call, self.callee.declaration, child)
    def require_canonical_activation(self) -> None:
        if self.environment.call_authority(self.context, self.call) is not self: raise ValueError('Function entry requires its canonical invocation')
    def require_closed(self) -> None: self.activation.require_closed()
    def result(self) -> CapturedReferenceResolution: return self.activation.result()

class SourceDefinitionDecoratorApplicationABC(SourceDefinitionResultABC, SourceNativeOperandInventoryABC, SourceDefinitionApplicationAuthorityABC):
    creation: SourceDefinitionEntry
    index: int
    execution = AliasProperty['SourceExecutionABC']('creation.execution')
    environment = AliasProperty[NativeReferenceEnvironment]('creation.execution')
    operation = AliasProperty[SourceFlowOperation]('creation.operation')
    native_frame_context = AliasProperty[CompactFlowContext]('creation.parent_context')
    native_frame_prefix = AliasProperty[AdmittedExecutionPrefixABC]('creation.parent_prefix')
    source_completion_prefix = AliasProperty[AdmittedExecutionPrefixABC]('creation.parent_prefix')
    application_prefix = AliasProperty[AdmittedExecutionPrefixABC]('creation.parent_prefix')
    definition_application = AliasProperty[CompactMutation[CompactDefinitionTarget]]('creation.definition')
    creation_results = AliasProperty[tuple[SourceDefinitionResultABC, ...]]('creation.creation_results')
    production = AliasProperty[NativeValueStore]('creation.native_result_store')
    @property
    @abstractmethod
    def _native_application_path(self) -> tuple[NativeProducedValue, tuple[NativeCallValue, ...]]: raise NotImplementedError
    @abstractmethod
    def _require_native_application_predecessors(self, raw: NativeProducedValue, applications: tuple[NativeCallValue, ...]) -> None: raise NotImplementedError
    @property
    def native_value(self) -> NativeCallValue:
        self.require_original_application()
        return self._native_application_path[1][self.index]
    @property
    def decorator_use(self) -> CompactValueUse: return self.creation.definition.target.decorator_uses[-1 - self.index]
    operand = AliasProperty[CompactValueUse]('decorator_use')
    @property
    def argument(self) -> SourceDefinitionResultABC: return self.creation_results[self.index]
    @property
    def callee(self) -> CapturedReferenceResolution:
        native_value = self.native_value
        context = self.creation.parent_context
        self.execution.source_operation(context, self.decorator_use)
        return SourceNativeOperandJoin(self, CompactFlowValue(context, self.decorator_use)).require_join(native_value.callee)
    def function_activation(self) -> SourceFunctionActivationABC: return self.callee.definition_application_activation(self)
    def native_definition_application_authority(self, callee: CapturedNativeObject) -> NativeDefinitionApplicationAuthorityABC: raise ValueError('Native definition application semantics remain unproved')
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer:
        self.require_available_in(prefix)
        if self is not self.creation.creation_results[-1]: raise ValueError('Only the final definition result has an installation')
        return self.require_installation_name(self.production.binding)
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_native_installation(prefix)
        self.require_complete_source_cut(prefix)
        return self.production.require_return()
    def _require_native_production(self, value: NativeProducedValue) -> None: self.production.require_value(value)
    def require_original_application(self) -> None:
        results = self.creation_results
        decorators = self.creation.decorator_nodes
        if not 0 <= self.index < len(decorators) or len(results) != len(decorators) + 1 or results[self.index + 1] is not self: raise ValueError('Decorator application requires its original creation chain')
        raw, applications = self._native_application_path
        if len(applications) != len(decorators): raise ValueError('Native applications differ from the original source chain')
        for application, decorator in zip(applications, reversed(decorators), strict=True):
            if application.source_span != SourceByteSpan.require_node(decorator): raise ValueError('Native application differs from its original decorator chain')
        self._require_native_application_predecessors(raw, applications)

@dataclass(frozen=True, eq=False)
class SourceNativeDecoratorApplication(NativeDescriptorResult, SourceDefinitionDecoratorApplicationABC):
    creation: SourceCreatedFunctionCapture
    index: int
    native_declarations = NativeDecoratorContract.admitted_native_declarations()
    @property
    def _native_application_path(self) -> tuple[NativeProducedValue, tuple[NativeCallValue, ...]]:
        native = self.creation.native_execution
        if (store := self.production).binding is not native.require_applied_installation() or store.frame is not native.require_creation().frame:
            raise ValueError('Decorator store differs from its original native installation')
        return (store.production_at(native.require_creation().instruction_offset), tuple((application.operand_in(store) for application in native.require_applications())))
    def _require_native_application_predecessors(self, raw: NativeProducedValue, applications: tuple[NativeCallValue, ...]) -> None:
        native = self.creation.native_execution
        creation = native.require_creation()
        creation.require_definition_operand(raw)
        preceding: NativeCaptureSite | NativeDefinitionApplication = creation
        for receipt in native.require_applications():
            if receipt.argument is not preceding: raise ValueError('Native application differs from its compiler predecessor chain')
            preceding = receipt
    @property
    def descriptor_argument(self) -> NativeDescriptorArgumentABC: return cast(NativeDescriptorArgumentABC, self.argument)
    def native_descriptor_constructor(self) -> NativeDeclaration:
        self.require_closed()
        declaration = self.callee.require_native(NativeDescriptorResult.native_declarations)
        NativeCreationBackend.current().require_descriptor_wrapping(declaration)
        return declaration
    def native_method_descriptor(self) -> SourceNativeDecoratorApplication:
        self.native_descriptor_constructor()
        if self.argument is not self.creation: raise ValueError('Native method descriptor does not wrap its original raw function')
        self.creation.require_descriptor_argument()
        return self
    def proves_same_object(self, other: CapturedReferenceResolution) -> bool:
        if not isinstance(other, SourceNativeDecoratorApplication): return False
        self.native_descriptor_constructor()
        other.native_descriptor_constructor()
        return self.creation.execution is other.creation.execution and self.creation.node is other.creation.node and (self.index == other.index)
    def require_closed(self) -> None:
        _ = self.native_value
        self.descriptor_argument.require_descriptor_argument()
        try:
            declaration = self.callee.require_native(self.native_declarations)
            NativeDecoratorContract.select(declaration).require_application(self, declaration)
        except ValueError as error: raise ValueError('Function decorator result remains unproved') from error
        self.execution.require_binding_write(self.creation.node)

@dataclass(frozen=True, eq=False)
class SourceDefinitionFunctionActivation(SourceFunctionActivationABC):
    application: SourceDefinitionDecoratorApplicationABC
    function: SourceCreatedFunctionCapture
    environment = AliasProperty[NativeReferenceEnvironment]('application.execution')
    @property
    def callee(self) -> SourceCreatedFunctionCapture:
        if not self.application.callee.proves_same_object(self.function): raise ValueError('Definition application activation has a different source callee')
        return self.function
    @property
    def caller_prefix(self) -> AdmittedExecutionPrefixABC:
        self.application.require_original_application()
        prefix = self.application.application_prefix
        self.callee.execution.entry.require_external_noninterference(prefix)
        return prefix
    @cached_property
    def bound_arguments(self) -> CompactCallBinding[CapturedReferenceResolution]:
        if not (binding := self.callee.declaration.signature.bind((CompactCallArgument(self.application.argument),), ())).is_exact: raise ValueError(f'Argument binding rejected: {binding.violation}')
        return binding
    def argument_values(self, parameter_name: str) -> tuple[CapturedReferenceResolution, ...] | None: return None if (argument := self.bound_arguments.argument_for(parameter_name)) is None else argument.values
    def require_argument_value(self, value: CapturedReferenceResolution) -> None:
        if value is not self.application.argument: raise ValueError('Definition application binding has a foreign implicit argument')
        value.require_definition_application_argument()
    def callee_prefix(self, child: AdmittedExecutionPrefixABC) -> AdmittedExecutionPrefixABC:
        _ = self.caller_prefix
        return DefinitionApplicationPrefix(self.application, self.callee.declaration, child)
    def require_canonical_activation(self) -> None:
        self.application.require_original_application()
        _ = self.callee
    def require_class_argument_transport(self, creation: SourceClassEntry, argument: SourceCreatedClassCapture, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        if self.application.creation is not creation or self.application.argument is not argument: raise ValueError('Type dictionary has no original class argument transport')
        self.require_argument_transport(argument, kernel, prefix)
    def require_argument_transport(self, value: CapturedReferenceResolution, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_canonical_activation()
        self.require_argument_value(value)
        if kernel is not self.activation.kernel: raise ValueError('Argument transport requires its actual callee kernel')
        prefix.require_definition_argument_frame(self)
        _ = self.caller_prefix
        prefix.require_admitted(kernel.initial)

@dataclass(frozen=True, eq=False)
class SourceCreatedClassCapture(
    SourceDefinitionCapture,
    NativeTypeCapture,
    InstanceProtocolEvidenceABC,
    OpaqueCapturedObjectOperations,
    SourceNativeOperandInventoryABC,
):
    entry: SourceClassEntry
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    native_type: ClassVar[type] = type
    creation = AliasProperty[SourceDefinitionEntry]("entry")
    execution = AliasProperty["SourceExecutionABC"]("entry.execution")
    operation = AliasProperty[SourceFlowOperation]("entry.operation")
    native_frame_context = AliasProperty[CompactFlowContext]("entry.parent_context")
    native_frame_prefix = AliasProperty[AdmittedExecutionPrefixABC]('entry.parent_prefix')
    source_completion_prefix = AliasProperty[AdmittedExecutionPrefixABC]('entry.parent_prefix')
    production = AliasProperty[NativeValueStore]("entry.native_result_store")
    def class_cell_result_check(self, cell: CapturedReferenceResolution) -> SourceClassCellResultCheck:
        check = SourceClassCellResultCheck(self, cell)
        check.require_closed()
        return check
    def _require_native_production(self, value: NativeProducedValue) -> None: self.production.require_value(value)
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer:
        self.require_available_in(prefix)
        if self.entry.definition.target.decorator_uses: raise ValueError('Only the final class definition result has an installation')
        _ = self.native_construction
        return self.require_installation_name(self.production.binding)
    @property
    def native_construction(self) -> NativeCallValue:
        value = self.entry.capture.definition_construction_in(self.production)
        _ = self.entry.builder_value
        if value.arguments[1].require_scalar_store_value().require_native_text() != self.entry.node.name: raise ValueError('Native class call differs from its original source name')
        value.require_argument_shape(len(self.entry.node.bases) + 2, tuple((keyword.arg for keyword in self.entry.node.keywords)))
        for argument, operand in zip((*self.entry.node.bases, *(keyword.value for keyword in self.entry.node.keywords)), value.arguments[2:], strict=True):
            SourceNativeOperandJoin(self, self.execution.source.value_reads_by_node[argument]).require_join(operand)
        return value
    def require_definition_application_argument(self) -> None:
        _ = self.entry.completed
        _ = self.native_construction
    def proves_definition_argument_identity(self, other: CapturedReferenceResolution) -> bool: return other.proves_class_argument_identity(self)
    def proves_class_argument_identity(self, argument: SourceCreatedClassCapture) -> bool:
        # Preserve the original left-then-right admission order. Other capture
        # families leave this identity unproved without admitting either side.
        argument.require_definition_application_argument()
        self.require_definition_application_argument()
        # The entry owns the original native production AND its activation;
        # matching AST, class name, compiler code or namespace shape is not enough.
        return argument.entry is self.entry
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_native_installation(prefix)
        self.require_complete_source_cut(prefix)
        return self.production.require_return()
    def require_inert_instance_hooks(self, hooks: tuple[NativeDeclaration, ...], resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition) -> None:
        self.require_available_at(resolver, context, position)
        self.entry.require_absent_native_hooks(hooks)
    def call_authority(self, environment: NativeReferenceEnvironment, context: CompactFlowContext, call: CompactFunctionCall) -> CallAuthority: return SourceObjectConstruction.for_call(environment, context, call)
    def require_closed(self) -> None: self.entry.execution.require_class_creation(self.entry.node)
    def require_plain_class_base(self, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition) -> type:
        self.require_available_at(resolver, context, position)
        _ = self.entry.plain_subclass_protocol
        return self.entry.mro_type

class SourceObjectConstruction(DefaultObjectConstruction):
    initializer_name: ClassVar[str] = DefaultObjectConstruction.native_constructor.declaration.__init__.__name__
    @cached_property
    def source_initializer(self) -> SourceCreatedFunctionCapture | None:
        self.require_original_operation()
        if not isinstance((constructor := self.callee), SourceCreatedClassCapture): raise TypeError('Initializer selection needs its original source class')
        constructor.require_closed()
        constructor.require_available_for(self)
        constructor.entry.require_absent_native_hooks(self.allocation_hooks)
        for ancestor in constructor.entry.mro_type.declarations:
            if self.initializer_name not in NamespaceMemberInventory(self.environment.kernel, ancestor, ancestor.completion_prefix).names: continue
            if not isinstance((value := ancestor.completion_member(self.initializer_name)), SourceCreatedFunctionCapture): raise ValueError('Initializer signature needs a plain source function')
            value.require_closed()
            return value
        return None
    def require_closed(self) -> None:
        if self.source_initializer is None:
            super().require_closed()
            return
        activation = self.initializer_activation
        activation.require_completion()
        activation.require_caller_operand_cleanup()
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self if self.source_initializer is None else self.initializer_activation.receiver
    @cached_property
    def initializer_activation(self) -> SourceInitializerActivation: return SourceInitializerActivation(self)
    def require_instance_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None: self.constructor.require_inert_instance_hooks(hooks, self.environment.kernel, self.context, self.call.position)
    @cached_property
    def constructor(self) -> InstanceProtocolEvidenceABC:
        if not isinstance(self.callee, InstanceProtocolEvidenceABC): raise ValueError('Callee has no instance protocol evidence')
        return self.callee

class SourceInitializerSignatureCall(SignatureCallAuthorityABC, SourceObjectConstruction):
    @property
    def source_signature_declarations(self) -> tuple[CompactFunctionDeclaration, ...]: return (self.initializer.declaration,)
    def require_instance_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None:
        self.callee.require_available_for(self)
        self.callee.entry.require_absent_native_hooks(hooks)
    @cached_property
    def callee(self) -> SourceCreatedClassCapture:
        if not isinstance((value := super().callee), SourceCreatedClassCapture): raise ValueError('Initializer signature needs its original source class')
        return value
    @cached_property
    def initializer(self) -> SourceCreatedFunctionCapture:
        if (value := self.source_initializer) is None: raise ValueError('Class call has no source initializer declaration')
        return value
    @property
    def receiver_parameter(self) -> CompactFunctionParameter:
        if not (parameters := self.initializer.declaration.signature.parameters): raise ValueError('Initializer entry requires one ordinary positional receiver')
        if not (receiver := parameters[0]).kind.accepts_positional or receiver.kind.variadic: raise ValueError('Initializer entry requires one ordinary positional receiver')
        return receiver
    @property
    def signature(self) -> CompactFunctionSignature:
        if (signature := self.initializer.declaration.signature_for_access(CompactDescriptorAccess.INSTANCE)) is None: raise ValueError('Initializer descriptor does not prove argument binding')
        return signature

@dataclass(frozen=True, eq=False)
class SourceAllocatedInstance(OpaqueCapturedObjectOperations):
    allocation: SourceInitializerActivation
    violation = CapturedReferenceViolation.UNPROVED_BINDING
    def require_closed(self) -> None: self.allocation.require_original_entry()
    def require_release_in(self, frame: InitialNativeFrame) -> None:
        self.require_closed()
        if frame is not self.allocation.activation.entry.frame: raise ValueError('Allocated receiver retention requires its original active initializer frame')
        NativeCreationBackend.current().require_initializer_receiver_retention(NativeDeclaration(type.__call__), NativeDeclaration(object.__new__))
    def proves_same_object(self, other: CapturedReferenceResolution) -> bool: return other.proves_receiver_identity(self)
    def proves_receiver_identity(self, receiver: SourceAllocatedInstance) -> bool:
        receiver.require_closed()
        self.require_closed()
        return receiver.allocation is self.allocation

@dataclass(frozen=True, eq=False)
class SourceInitializerActivation(SourceFunctionActivationABC):
    construction: SourceObjectConstruction
    environment = AliasProperty[NativeReferenceEnvironment]("construction.environment")
    @cached_property
    def signature_call(self) -> SourceInitializerSignatureCall: return SourceInitializerSignatureCall.for_call(self.environment, (construction := self.construction).context, construction.call)
    callee = AliasProperty[SourceCreatedFunctionCapture]("signature_call.initializer")
    @cached_property
    def receiver(self) -> SourceAllocatedInstance: return SourceAllocatedInstance(self)
    caller_prefix = AliasProperty[AdmittedExecutionPrefixABC]("_caller_prefix")
    @cached_property
    def _caller_prefix(self) -> AdmittedExecutionPrefixABC:
        prefix = self.callee.require_available_for(self.construction)
        self.callee.execution.entry.require_external_noninterference(prefix)
        return prefix
    def require_canonical_activation(self) -> None:
        if self.environment.call_authority((construction := self.construction).context, construction.call) is not construction or construction.initializer_activation is not self:
            raise ValueError('Initializer entry requires its canonical class-call activation')
    def require_original_entry(self) -> None:
        self.require_canonical_activation()
        construction = self.construction
        construction.require_original_operation()
        signature = self.signature_call
        _ = signature.receiver_parameter
        _ = signature.require_signature_binding()
        if (mode := self.callee.native_execution.mode) is None: raise ValueError('Initializer entry requires its native execution mode')
        mode.require_immediate_activation()
        if not signature.callee.proves_same_object(construction.callee): raise ValueError('Initializer entry differs from its original allocated class')
        for ancestor in signature.callee.entry.mro_type.declarations:
            if '__abstractmethods__' in NamespaceMemberInventory(self.environment.kernel, ancestor, ancestor.completion_prefix).names: raise ValueError('Initializer entry requires nonabstract default allocation')
        NativeCreationBackend.current().require_default_initializer_entry(NativeDeclaration(type.__call__), NativeDeclaration(object.__new__))
        prefix = self.caller_prefix
        for ancestor in signature.callee.entry.mro_type.declarations: ancestor.created_result.require_native_installation(prefix)
    def require_fresh_callee_interval(self, child: SingleFlowPrefix) -> None:
        if child.context is not (callee := self.callee).context or child.context.flow.owner is not callee.declaration: raise ValueError('Initializer entry requires its original fresh callee frame')
        if child.frame is not self.activation.entry.frame: raise ValueError('Initializer entry requires its original fresh callee frame')
        child.require_fresh_body_interval()
    def argument_values(self, parameter_name: str) -> tuple[CapturedReferenceResolution, ...] | None:
        self.require_original_entry()
        if parameter_name == self.signature_call.receiver_parameter.name: return (self.receiver,)
        return None if (argument := self.signature_call.bound_arguments.argument_for(parameter_name)) is None else tuple((self.environment.kernel._read_use(value, self.construction.context, frozenset()) for value in argument.values))
    def callee_prefix(self, child: AdmittedExecutionPrefixABC) -> AdmittedExecutionPrefixABC: return InitializerInvocationPrefix(self, child)
    def require_completion(self) -> None:
        self.require_original_entry()
        returned = self.activation.result()
        returned.require_constant_contents(None)
        # slot_tp_init consumes the function result. Source function return
        # transfer alone supplies no evidence for that separate release.
        returned.require_release_in(self.activation.entry.frame)
        NativeCreationBackend.current().require_default_initializer_return(
            NativeDeclaration(type.__call__), NativeDeclaration(object.__new__),
        )
    def require_caller_operand_cleanup(self) -> None:
        self.require_original_entry()
        frame = self.caller_prefix.endpoint.frame
        self.construction.callee.require_release_in(frame)
        for use in self.construction.call.arguments.values:
            value = self.environment.kernel._read_use(use, self.construction.context, frozenset())
            value.require_closed()
            value.require_release_in(frame)
    def result(self) -> SourceAllocatedInstance:
        self.require_completion()
        self.require_caller_operand_cleanup()
        return self.receiver

class SourceNativeStorageABC(SourceNativeProductionABC, NativeCompletionResolverABC, NativeValueResolverABC[CapturedReferenceResolution], NativeBindingTransferResolverABC[tuple[str, CapturedReferenceResolution] | None]):
    execution: SourceExecutionABC
    def _native_value_completion(self, value: NativeProducedValue) -> None: self.native_value(value).require_closed()
    def _native_stack_effect_completion(self, effect: NativeStackEffectABC) -> None:
        self._require_native_production(effect)
        raise ValueError('Native stack effect completion remains unproved')
    def _local_native_value_resolution(self, value: NativeLocalValue) -> CapturedReferenceResolution: raise ValueError('Native fast-local read at this source cut remains unproved')
    def _global_store_resolution(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]: raise ValueError('Native global store remains unproved')
    def _local_ensure_resolution(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]: return self._local_store_resolution(binding) if (previous := self._preceding_native_local_value(binding.name, binding.instruction_offset)) is None else (binding.name, previous)
    def _local_store_resolution(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]: return binding._local_store_resolution(self)
    def native_value(self, value: NativeProducedValue) -> CapturedReferenceResolution:
        self.require_native_value(value)
        return value.resolve(self)
    def _unproved_native_value_resolution(self, value: NativeProducedValue) -> CapturedReferenceResolution: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING)
    def _typed_native_value_resolution(self, value: NativeTypedValue) -> CapturedReferenceResolution: return SourceNativeTypeCapture(self, value)
    def _preceding_native_local_value(self, name: NativeDictionaryKey, offset: int) -> CapturedReferenceResolution | None:
        for binding in reversed(self.native_bindings):
            if binding.name == name and binding.instruction_offset < offset and ((result := binding.resolve(self)) is not None): return result[1]
        return self._native_initial_local(name)
    def _name_native_value_resolution(self, value: NativeNameValue) -> CapturedReferenceResolution: return self._global_native_value_resolution(value) if (local := self._preceding_native_local_value(value.name, value.instruction_offset)) is None else local
    def _global_native_value_resolution(self, value: NativeReadValue) -> CapturedReferenceResolution: return self.execution.kernel._namespaces_resolution(self.native_lookup_prefix, self.native_global_namespaces, value.name, frozenset())
    @property
    @abstractmethod
    def native_lookup_prefix(self) -> AdmittedExecutionPrefixABC: raise NotImplementedError
    @property
    @abstractmethod
    def native_bindings(self) -> tuple[NativeBindingTransfer, ...]: raise NotImplementedError
    @property
    @abstractmethod
    def native_global_namespaces(self) -> tuple[NamespaceEvidenceABC | OpenCapturedReference, ...]: raise NotImplementedError
    @abstractmethod
    def _native_initial_local(self, name: NativeDictionaryKey) -> CapturedReferenceResolution | None: raise NotImplementedError
    def require_native_value(self, value: NativeProducedValue) -> None:
        self._require_native_production(value)
        for dependency in value.inputs: self.native_value(dependency).require_closed()
    def _cell_store_resolution(self, binding: NativeBindingTransfer) -> None: raise ValueError('Native cell store at this source cut remains unproved')
    def _cell_creation_resolution(self, binding: NativeBindingTransfer) -> None: raise ValueError('Native cell creation at this source cut remains unproved')

class SourceNativePrefixStorageABC(SourceNativeStorageABC):
    def _fast_local_store_resolution(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]: return self._local_store_resolution(binding)
    def _local_native_value_resolution(self, value: NativeLocalValue) -> CapturedReferenceResolution:
        if (local := self._preceding_native_local_value(value.name, value.instruction_offset)) is None: raise ValueError('Native fast local is absent at the original source cut')
        return local
    def _native_initial_local(self, name: NativeDictionaryKey) -> CapturedReferenceResolution | None:
        endpoint = self.native_lookup_prefix.endpoint
        return self.execution.kernel._slot(endpoint.frame.locals, name, endpoint.context, endpoint.position, frozenset())
    @property
    def native_global_namespaces(self) -> tuple[NamespaceEvidenceABC | OpenCapturedReference, ...]: return ((frame := self.native_lookup_prefix.endpoint.frame).globals, frame.builtins)

class SourceNativeNamespaceABC(SourceNativeStorageABC):
    def _annotation_namespace_native_value_resolution(self, value: NativeAnnotationNamespaceValue) -> CapturedReferenceResolution:
        if (namespace := self.native_class_entry.annotation_namespace).value is not value: raise ValueError('Annotation namespace belongs to another original setup')
        namespace.require_admitted(self.execution.initial)
        return namespace
    def _local_native_value_resolution(self, value: NativeLocalValue) -> CapturedReferenceResolution:
        self.native_class_entry.capture.prologue.require_fresh_cell(value.name, value.operand_index, value.instruction_offset)
        return SourceFreshCellCapture(self, value)
    @property
    @abstractmethod
    def native_class_entry(self) -> SourceClassBodyEntryABC: raise NotImplementedError

SourceNativeCaptureABC = declare_record('SourceNativeCaptureABC', [('entry', 'SourceNativeStorageABC'), ('value', 'NativeProducedValue')], _bases=(NativeTypeCapture, OpaqueCapturedObjectOperations), eq=False, namespace={'violation': CapturedReferenceViolation.UNPROVED_ACCESS, 'require_closed': lambda self: (self.entry.native_value(self.value), None)[1]})
SourceNativeTypeCapture = declare_record('SourceNativeTypeCapture', [('value', 'NativeTypedValue')], _bases=(SourceNativeCaptureABC,), eq=False, namespace={'native_type': AliasProperty[type]('value.native_type'), '_native_scalar_value': lambda self: self.value.require_native_scalar()})

@dataclass(frozen=True, eq=False)
class SourceFreshCellCapture(SourceNativeCaptureABC):
    value: NativeLocalValue
    native_type: ClassVar[type] = CellType
    entry: SourceNativeNamespaceABC
    def require_class_cell_origin(self, creator: NamespaceCreationEvidenceABC) -> None:
        if self.entry.native_class_entry is not creator or self.value.name != "__class__": raise ValueError("Original closure operand has no proved fresh class-cell origin")
        self.require_closed()
    def proves_same_object(self, other: CapturedReferenceResolution) -> bool: return other.proves_cell_identity(self)
    def proves_cell_identity(self, cell: SourceFreshCellCapture) -> bool:
        cell.require_closed()
        self.require_closed()
        # Distinct LOAD_FAST productions can load the same prologue-owned cell.
        # STORE_DEREF changes its contents, not this original cell identity. The
        # native admission/frame is essential; matching names/indexes alone is not.
        return (
            cell.entry.native_class_entry is self.entry.native_class_entry
            and cell.value.name == self.value.name
            and cell.value.operand_index == self.value.operand_index
        )
    def require_class_construction_field(self, field: CPythonClassConstructionField, namespace: NamespaceCreationEvidenceABC) -> None:
        self.require_closed()
        if self.entry.native_class_entry is not namespace: raise ValueError('Construction cell belongs to a foreign native frame')
        if len(tuple((binding for binding in self.entry.native_bindings if binding.name == field.value and binding.value is self.value))) != 1: field.require_default()

@dataclass(frozen=True, eq=False)
class SourceClassCellResultCheck:
    raw_class: SourceCreatedClassCapture
    cell: CapturedReferenceResolution
    def require_closed(self) -> None: self.raw_class.entry.require_class_cell_result_check(self)
    @property
    def checked_contents(self) -> SourceCreatedClassCapture:
        self.require_closed()
        return self.raw_class
    @property
    def native_cell(self) -> NativeProducedValue:
        self.require_closed()
        return self.raw_class.entry.native_tail.receipt.value

@dataclass(frozen=True, eq=False)
class SourceClassCellAttachment:
    function: SourceCreatedFunctionCapture
    @cached_property
    def creator(self) -> SourceClassEntry:
        self.function.require_descriptor_argument()
        return self.function.native_frame_prefix.endpoint.frame.locals.class_cell_creator()
    @cached_property
    def original_cell(self) -> CapturedReferenceResolution:
        creator = self.creator
        self.function.require_closed()
        native = self.function.native_execution
        names = native.require_closure_names()
        operands = self.function.execution.module.native_compilation.function_closure_arguments(native)
        if names.count('__class__') != 1 or len(names) != len(operands): raise ValueError('Original function has no unique native class-cell attachment')
        value = SourceClassCellHeaderStorage(self).native_value(operands[names.index('__class__')])
        value.require_class_cell_origin(creator)
        return value
    @cached_property
    def builder_check(self) -> SourceClassCellResultCheck:
        creator = self.creator
        tail = creator.native_tail
        returned_cell = tail.native_value(tail.receipt.value)
        if not self.original_cell.proves_same_object(returned_cell): raise ValueError('Attached closure cell differs from the original builder cell')
        return creator.created_result.class_cell_result_check(returned_cell)
    def require_closed(self) -> None:
        check = self.builder_check
        self.function.require_closed()
        if not self.original_cell.proves_same_object(check.cell): raise ValueError('Original closure attachment no longer matches its builder receipt')
        check.require_closed()

@dataclass(frozen=True, eq=False)
class SourceClassCellHeaderStorage(SourceNativeNamespaceABC, SourceNativePrefixStorageABC):
    attachment: SourceClassCellAttachment
    execution = AliasProperty['SourceExecutionABC']('attachment.function.execution')
    native_class_entry = AliasProperty['SourceClassBodyEntryABC']('attachment.creator')
    native_lookup_prefix = AliasProperty[AdmittedExecutionPrefixABC]('attachment.function.native_frame_prefix')
    native_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('attachment.creator.native_bindings')
    def _require_native_production(self, value: NativeProducedValue) -> None:
        function = self.attachment.function
        function.require_descriptor_argument()
        function.native_result_store.require_value(value)

@dataclass(frozen=True, eq=False)
class SourceAnnotationNamespace(EmptyDictionaryCreation):
    entry: SourceClassBodyEntryABC
    value: NativeAnnotationNamespaceValue
    initial = AliasProperty[InitialNativeIsland]('entry.execution.initial')
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if initial is not self.initial or self.entry.annotation_namespace is not self: raise ValueError('Annotation namespace requires its original class activation')
        self.entry.require_preparation()
        prologue = self.entry.capture.prologue
        prologue.require_value(self.value)
        if len((bindings := tuple((binding for binding in prologue.bindings if binding.name == self.value.namespace_name and binding.instruction_offset <= self.value.instruction_offset)))) != 1 or bindings[0].value is not self.value:
            raise ValueError('Fresh annotation namespace requires an absent entry key')
    def require_available(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_admitted(kernel.initial)
        if kernel is not self.entry.execution.kernel: raise ValueError('Annotation namespace belongs to another execution kernel')
        if not any((interval.frame.locals is self.entry for interval in prefix.intervals)): prefix.require_event(self.entry.parent_context, self.entry.definition, self.entry.parent_prefix.endpoint.frame)

@dataclass(frozen=True, eq=False)
class SourceModuleAnnotationNamespace(EmptyDictionaryCreation):
    execution: SourceModuleExecution
    initial = AliasProperty[InitialNativeIsland]('execution.initial')
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        contents = self.execution.initial_contents
        contents.require_closed()
        if initial is not self.initial or contents.annotation_namespace is not self: raise ValueError('Module annotation storage belongs to another activation')
        if (setup := contents.setup) is None or self.execution.entry.member(setup.binding.name) is not None: raise ValueError('Fresh module annotation storage requires initial absence')
    def require_available(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_admitted(kernel.initial)
        if kernel is not self.execution.kernel: raise ValueError('Module annotation storage belongs to another kernel')
        self.execution.entry.require_available(kernel, prefix)

@dataclass(frozen=True)
class SourceModuleEntryContents(InitialNamespaceContents):
    execution: SourceModuleExecution
    kernel = AliasProperty[CapturedReferenceKernel]('execution.kernel')
    namespace = AliasProperty[NamespaceEvidenceABC]('execution.entry')
    @cached_property
    def setup(self) -> NativeValueStore | None: return self.execution.module.native_compilation.module_annotation_setup
    def require_closed(self) -> None:
        super().require_closed()
        _ = self.setup
    @cached_property
    def annotation_namespace(self) -> SourceModuleAnnotationNamespace: return SourceModuleAnnotationNamespace(self.execution)
    @property
    def names(self) -> frozenset[NativeDictionaryKey]:
        names = super().names
        return names if self.setup is None else names | {self.setup.binding.name}
    def member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None: return self.annotation_namespace if (value := super().member(key)) is None and self.setup is not None and (key == self.setup.binding.name) else value

@dataclass(frozen=True, eq=False)
class SourceEmptyDictionaryCapture(EmptyDictionaryCreation):
    execution: SourceExecutionABC
    operation: SourceFlowOperation
    initial = AliasProperty[InitialNativeIsland]('execution.initial')
    @property
    def context(self) -> CompactFlowContext: return self.execution.context_for_owner(self.operation.owner)
    @property
    def use(self) -> CompactValueUse:
        if not isinstance((event := self.operation.event), CompactValueUse): raise ValueError('Empty dictionary requires its original value production')
        return event
    @cached_property
    def creation_admission(self) -> None:
        if self.use.position.branch_path or self.use.position.evaluation_path: raise ValueError('Conditional or repeated empty dictionary creation remains unproved')
        self.execution.required_prefix(self.context, self.use.position)
        NativeCreationBackend.current().require_empty_dictionary_creation(cast(ast.Dict, self.operation.node))
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if initial is not self.initial or self.execution.empty_dictionary_creation(CompactFlowValue(self.context, self.use)) is not self: raise ValueError('Empty dictionary has no canonical source creation')
        _ = self.creation_admission
    def require_available(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_admitted(kernel.initial)
        if kernel is not self.execution.kernel: raise ValueError('Empty dictionary belongs to another execution kernel')
        prefix.require_event(self.context, self.use, self.execution.required_prefix(self.context, self.use.position).endpoint.frame)

@dataclass(frozen=True, eq=False)
class SourceTupleCapture(NativeTypeCapture, OpaqueCapturedObjectOperations):
    execution: SourceExecutionABC
    read: CompactFlowValue
    pending: frozenset[CompactBindingVisit[CompactFlowContext]]
    native_type: ClassVar[type] = tuple
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    def _native_constant_value(self) -> object:
        self.require_closed()
        return tuple((value._native_constant_value() for value in self.elements))
    @property
    def production(self) -> CompactTupleValue:
        operation = self.execution.source.value_operation(self.read)
        if not isinstance((use := self.read.use), CompactValueUse) or not isinstance(use.value, CompactTupleValue): raise ValueError('Tuple capture requires its original compact production')
        if use.position.branch_path or use.position.evaluation_path: raise ValueError('Conditional or repeated tuple creation remains unproved')
        node = operation.node
        NativeCreationBackend.current().require_tuple_construction(node)
        if len(use.value.inputs) != len(node.elts): raise ValueError('Tuple production has a different input count')
        previous = None
        for element, input_use in zip(node.elts, use.value.inputs, strict=True):
            if self.execution.source.value_operation(CompactFlowValue(self.read.context, input_use)).node is not element: raise ValueError('Tuple input is not the original element production')
            if not input_use.position.dominates(use.position) or (previous is not None and (not previous.dominates(input_use.position))): raise ValueError('Tuple inputs have no original ordered completion')
            previous = input_use.position
        return use.value
    @cached_property
    def elements(self) -> tuple[CapturedReferenceResolution, ...]:
        values = tuple((self.execution.kernel._read_use(input_use, self.read.context, self.pending) for input_use in self.production.inputs))
        for value in values: value.require_closed()
        return values
    def require_closed(self) -> None:
        _ = self.production
        self.execution.required_prefix(self.read.context, self.read.use.position)
        _ = self.elements

@dataclass(frozen=True, eq=False)
class SourceReadFrame(SourceNativeFrameResolver):
    execution: SourceExecutionABC
    read: CompactFlowValue
    native_frame_context = AliasProperty[CompactFlowContext]('read.context')
    @cached_property
    def native_frame_prefix(self) -> AdmittedExecutionPrefixABC:
        self.execution.source.value_operation(self.read)
        return self.execution.required_prefix(self.read.context, self.read.use.position)

SourceReadCaptureABC = declare_member('SourceReadCaptureABC', (NativeTypeCapture, OpaqueCapturedObjectOperations, SourceReadFrame), violation=CapturedReferenceViolation.UNPROVED_ACCESS)

@dataclass(frozen=True, eq=False)
class SourceLiteralCapture(SourceReadCaptureABC):
    def _native_scalar_value(self) -> object: return self.literal_value
    @cached_property
    def literal_value(self) -> object:
        operation = self.execution.source.value_operation(self.read)
        if not isinstance(cast(CompactValueUse, self.read.use).value, OpaqueValueExpression): raise ValueError('Literal capture requires an original expression value read')
        return LiteralExpressionEffects(cast(ast.expr, operation.node)).value
    @cached_property
    def native_type(self) -> type: return type(self.literal_value)
    def require_closed(self) -> None:
        _ = self.native_type
        _ = self.native_frame_prefix

@dataclass(frozen=True, eq=False)
class SourceFunctionExpressionCapture(SourceReadCaptureABC, SourceFunctionCreationABC):
    creation_position = AliasProperty[CompactFlowPosition]('read.use.position')
    @property
    def native_execution(self) -> NativeFunctionExecution:
        operation = self.execution.source.value_operation(self.read)
        if not isinstance(self.read.use, CompactValueUse) or not isinstance(self.read.use.value, FunctionExpression) or (not isinstance(operation.node, ast.Lambda)):
            raise ValueError('Function creation requires its original expression read')
        return self.execution.module.native_compilation.execution_for(SourceByteSpan.require_node(operation.node))
    def require_closed(self) -> None: self.require_descriptor_argument()

@dataclass(frozen=True, eq=False)
class SourceCompilerStoredCapture(NativeTypeCapture, OpaqueCapturedObjectOperations, SourceReadFrame):
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    native_type = AliasProperty[type]('production.value.native_type')
    def _native_scalar_value(self) -> object: return self.production.value.require_native_scalar()
    @cached_property
    def production(self) -> NativeConstantStore:
        operation = self.execution.source.value_operation(self.read)
        if not isinstance(cast(CompactValueUse, self.read.use).value, CompilerStoredValue): raise ValueError('Compiler value requires its original marked source read')
        if len((results := tuple((result for result in self.read.context.flow.evaluated_results if result.value_use is self.read.use)))) != 1 or results[0].destination.direct_binding_name is None:
            raise ValueError('Compiler value requires one original bound result')
        self.execution.source_operation(self.read.context, results[0])
        production = self.execution.module.native_compilation.constant_store_for(SourceByteSpan.require_node(operation.node), results[0].destination.direct_binding_name)
        production.frame.resolve(self)
        return production
    def require_closed(self) -> None:
        _ = self.production
        _ = self.native_frame_prefix

@dataclass(frozen=True, eq=False)
class SourceCompilerOperandRead(SourceReadFrame, SourceNativePrefixStorageABC):
    native_bindings: ClassVar[tuple[NativeBindingTransfer, ...]] = ()
    native_lookup_prefix = AliasProperty[AdmittedExecutionPrefixABC]('native_frame_prefix')
    @property
    def operation(self) -> SourceFlowOperation:
        operation = self.execution.source.value_operation(self.read)
        if not isinstance(self.read.use, CompactCompilerOperandUse): raise ValueError('Compiler operand requires its original implicit read')
        return operation
    @property
    def receipt(self) -> NativeReturn:
        self.operation
        receipt = self.read.use.native_receipt(self.execution.source, self.read)
        receipt.frame.resolve(self)
        return receipt
    @property
    def operand(self) -> NativeProducedValue:
        self.receipt
        return self.read.use.native_operand(self.execution.source, self.read)
    def _require_native_production(self, value: NativeProducedValue) -> None: self.receipt.require_value(value)
    def result(self) -> CapturedReferenceResolution:
        value = self.native_value(self.operand)
        value.require_closed()
        return value

class SourceEventReturnABC(SourceCompletedReturnABC):
    execution: SourceExecutionABC
    source_completion_prefix = AliasProperty[AdmittedExecutionPrefixABC]('native_frame_prefix')
    @property
    @abstractmethod
    def event(self) -> SourceFlowEvent: raise NotImplementedError
    @property
    def operation(self) -> SourceFlowOperation: return self.execution.source.event_operation(self.event)
    @property
    def native_frame_context(self) -> CompactFlowContext: return self.execution.context_for_owner(self.operation.owner)
    @property
    def native_frame_prefix(self) -> AdmittedExecutionPrefixABC: return self.execution.required_prefix(self.native_frame_context, self.event.position)

SourceBindingReturnABC = declare_record('SourceBindingReturnABC', [('execution', 'SourceExecutionABC'), ('binding', 'CompactMutation')], _bases=(SourceEventReturnABC, SourceInstalledReturnABC), eq=False, namespace={'event': AliasProperty[CompactMutation]('binding')})

class SourceImportStoreABC(SourceBindingReturnABC, SourceActivationAuthorityABC):
    environment = AliasProperty[NativeReferenceEnvironment]('execution')
    activation_context = AliasProperty[CompactFlowContext]('native_frame_context')
    activation_prefix = AliasProperty[AdmittedExecutionPrefixABC]('native_frame_prefix')
    activation_position = AliasProperty[CompactFlowPosition]('binding.position')
    def require_operation_kind(self) -> None: _ = self.origin
    @property
    def origin(self) -> ImportedNameOrigin:
        self.operation
        if not isinstance(self.binding.target, CompactImportTarget): raise ValueError('Import installation requires its original import target')
        return self.binding.target.origin
    @property
    def production(self) -> NativeValueStore:
        span = SourceByteSpan.require_node(self.operation.node)
        store = self.execution.module.native_compilation.value_store_for(span, span, self.origin.bound_name)
        store.frame.resolve(self)
        return store
    @abstractmethod
    def require_original_request(self, store: NativeValueStore) -> NativeImportValue: raise NotImplementedError
    def require_native_importer(self) -> None:
        self.require_original_operation()
        if (importer := self.execution.kernel._slot(self.native_frame_prefix.endpoint.frame.builtins, self.execution.native_import.declaration.__name__, self.native_frame_context, self.activation_position, frozenset())) is None:
            raise ValueError('Native import slot is absent')
        importer.require_native_identity(self.execution.native_import)
    def require_declared_effects(self) -> None:
        self.require_native_importer()
        self.require_original_request(self.production)
        self.execution.entry.require_protocol_behavior(self, SourceImportEffects)
    @property
    def declared_result_namespace(self) -> NamespaceEvidenceABC:
        store = self.production
        request = self.require_original_request(store)
        return self.execution.entry.require_import_namespace(self, request, NativeCaptureSite(store.frame, request.instruction_offset))
    def registered_namespace(self, cut: NativeCaptureSite) -> NamespaceEvidenceABC:
        self.require_native_importer()
        return self.execution.entry.require_import_registration(self, cut)
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer:
        self.require_event_available_in(prefix, self.binding)
        self.execution.require_import_operation(self.operation)
        store = self.production
        self.require_original_request(store)
        return store.binding
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_complete_source_cut(prefix)
        self.native_completion_offset(prefix)
        return self.production.require_return()

class SourceModuleImportStore(SourceImportStoreABC):
    def require_original_request(self, store: NativeValueStore) -> NativeImportValue:
        if not isinstance((value := store.value), NativeImportValue): raise ValueError('Module import has no original native request result')
        for operand in value.inputs: store.require_value(operand)
        value.require_request(self.origin.alias.name, 0, None)
        return value

class SourceMemberImportStore(SourceImportStoreABC, SourceMemberImportAuthorityABC):
    def require_original_member(self, store: NativeValueStore) -> NativeImportMemberValue:
        if not isinstance((value := store.value), NativeImportMemberValue) or value.name != self.origin.alias.name: raise ValueError('Member import differs from its original source alias')
        return value
    @property
    def declared_member_value(self) -> CapturedReferenceResolution:
        self.require_native_importer()
        return self.execution.entry.require_import_member(self)
    def require_original_request(self, store: NativeValueStore) -> NativeImportValue:
        module, = self.require_original_member(store).inputs
        store.require_value(module)
        if not isinstance(module, NativeImportValue): raise ValueError('Member import has no original module request')
        for operand in module.inputs: store.require_value(operand)
        reference, = self.origin.declaration.module_references
        module.require_request(reference.module_name, reference.level, tuple((alias.name for alias in self.origin.declaration.aliases)))
        return module
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int:
        installed = self.require_native_installation(prefix)
        if (origin := self.origin).alias_index != len(origin.declaration.aliases) - 1: raise ValueError('Import cleanup requires the final original alias store')
        store = self.production
        if (release := store.require_return().effect_for(SourceByteSpan.require_node(self.operation.node), NativeDiscardValue)).instruction_offset <= installed.instruction_offset or release.inputs[0] is not self.require_original_request(store):
            raise ValueError('Import cleanup does not release its original module operand')
        self.execution.entry.require_import_cleanup_registration(self, prefix, NativeCaptureSite(store.frame, release.instruction_offset))
        return release.instruction_offset
    def require_initial_registration(self, prefix: AdmittedExecutionPrefixABC) -> None: self.execution.initial.require_registered_module_retention(self.execution.kernel.member_import_module_name(self.origin, (self.native_frame_context, self.binding, frozenset())), prefix)

class SourceDeletionReturn(SourceBindingReturnABC):
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_event_available_in(prefix, self.binding)
        self.require_complete_source_cut(prefix)
        if (name := self.binding.target.bound_name) is None: raise ValueError('Native deletion requires a lexical binding')
        span = SourceByteSpan.require_node(self.operation.node)
        receipt = self.execution.module.native_compilation.return_after_binding(span, name)
        receipt.frame.resolve(self)
        receipt.binding_for(span, name).operation.require_deletion()
        return receipt
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer: return self.return_continuation(prefix).binding_for(SourceByteSpan.require_node(self.operation.node), cast(str, self.binding.target.bound_name))

class SourceNativeExpressionABC(SourceNativePrefixStorageABC, SourceNativeOperandInventoryABC):
    native_bindings: ClassVar[tuple[NativeBindingTransfer, ...]] = ()
    def _call_native_value_resolution(self, value: NativeCallValue) -> CapturedReferenceResolution:
        node = self.source_read.source_operation(self.execution.source).node
        context, call = self.execution.source_call(node)
        result = self.execution.call_result(context, call)
        result.require_closed()
        SourceNativeOperandJoin(self, self.execution.source.reference_reads_by_node[node.func]).require_join(value.callee)
        arguments = call.arguments
        if any((argument.is_unpacked for argument in (*arguments.positional, *arguments.keywords))): raise ValueError('Native call does not prove unpacked arguments')
        value.require_argument_shape(len(arguments.positional), tuple((argument.name for argument in arguments.keywords)))
        for argument, operand in zip(arguments.values, value.arguments, strict=True): SourceNativeOperandJoin(self, CompactFlowValue(context, argument)).require_join(operand)
        return result
    @property
    @abstractmethod
    def source_read(self) -> CompactFlowValue: raise NotImplementedError
    @property
    def source_value(self) -> CapturedReferenceResolution:
        self.source_read.source_operation(self.execution.source)
        return self.execution.kernel._read_use(self.source_read.use, self.source_read.context, frozenset())
    def require_native_value(self, value: NativeProducedValue) -> None:
        self._require_native_production(value)
        for operand in value.graph_children: self._require_native_production(operand)
        self.source_read.use.require_native_origin(self.execution.source, self.source_read, value)
        self.source_value.require_closed()
    def require_join(self, value: NativeProducedValue) -> CapturedReferenceResolution:
        actual = self.native_value(value)
        source = self.source_value
        actual.require_closed()
        if actual is not source and (not actual.proves_same_object(source)): raise ValueError('Native store does not join the original source value')
        return source
    def _subscription_native_value_resolution(self, value: NativeSubscriptionValue) -> CapturedReferenceResolution:
        source = self.execution.source
        operation = source.node_operation(self.source_read.source_operation(source).node, CompactSubscription)
        authority = self.execution.subscription_authority(self.source_read.context, operation.event)
        authority.require_closed()
        for use, operand in zip((authority.invocation.receiver_use, authority.invocation.argument_use), value.inputs, strict=True):
            SourceNativeOperandJoin(self, CompactFlowValue(self.source_read.context, use)).require_join(operand)
        return self.source_value
    def _attribute_native_value_resolution(self, value: NativeAttributeValue) -> CapturedReferenceResolution:
        if not isinstance((node := self.source_read.source_operation((source := self.execution.source)).node), ast.Attribute) or node.attr != value.name:
            raise ValueError('Native attribute differs from its original source read')
        if (read := source.reference_reads_by_node.get(node.value)) is None: raise ValueError('Native attribute has no original receiver read')
        receiver, = value.inputs
        SourceNativeOperandJoin(self, read).require_join(receiver)
        return self.source_value
    def _tuple_native_value_resolution(self, value: NativeTupleValue) -> CapturedReferenceResolution:
        if not isinstance((source := self.source_value), SourceTupleCapture): raise ValueError('Native tuple requires an original source tuple construction')
        if len((inputs := source.production.inputs)) != len(value.inputs): raise ValueError('Native tuple has different original source operands')
        for use, operand in zip(inputs, value.inputs, strict=True): SourceNativeOperandJoin(self, CompactFlowValue(self.source_read.context, use)).require_join(operand)
        return source
    def _list_native_value_resolution(self, value: NativeListValue) -> CapturedReferenceResolution:
        if not isinstance((source := self.source_value), SourceLiteralCapture): raise ValueError('Native list requires its original literal construction')
        for operand in value.productions(): self._require_native_production(operand)
        value.require_literal_contents(source.literal_value)
        return source
    def _empty_dictionary_native_value_resolution(self, value: NativeEmptyDictionaryValue) -> CapturedReferenceResolution:
        capture = self.execution.empty_dictionary_creation(self.source_read)
        capture.require_available(self.execution.kernel, self.source_completion_prefix)
        return capture
    def _function_native_value_resolution(self, value: NativeFunctionValue) -> CapturedReferenceResolution:
        if not isinstance((source := self.source_value), SourceFunctionCreationABC): raise ValueError('Native function requires original source creation evidence')
        source.require_native_function_operand(value)
        return source
    def _typed_native_value_resolution(self, value: NativeTypedValue) -> CapturedReferenceResolution:
        source = self.source_value
        source.require_same_native_constant(value)
        return source
    @property
    def native_lookup_prefix(self) -> AdmittedExecutionPrefixABC: return self.execution.required_prefix(self.source_read.context, self.source_read.use.position)

SourceNativeOperandJoin = declare_record('SourceNativeOperandJoin', [('parent', 'SourceNativeOperandInventoryABC'), ('read', 'CompactFlowValue')], _bases=(SourceNativeExpressionABC,), eq=False, namespace={'source_read': AliasProperty[CompactFlowValue]('read'), 'execution': AliasProperty['SourceExecutionABC']('parent.execution'), 'source_completion_prefix': AliasProperty[AdmittedExecutionPrefixABC]('parent.source_completion_prefix'), '_require_native_production': lambda self, value: (self.parent._require_native_production(value), None)[1]})

class SourceStackEffectReturnABC(SourceEventReturnABC, SourceNativeExpressionABC):
    @property
    @abstractmethod
    def native_effect_type(self) -> type[NativeStackEffectABC]: raise NotImplementedError
    @property
    def receipt(self) -> NativeReturn:
        receipt = self.execution.module.native_compilation.return_after_effect(SourceByteSpan.require_node(self.operation.node), self.native_effect_type)
        receipt.frame.resolve(self)
        return receipt
    @property
    def native_effect(self) -> NativeStackEffectABC: return self.receipt.effect_for(SourceByteSpan.require_node(self.operation.node), self.native_effect_type)
    def _require_native_production(self, value: NativeProducedValue) -> None:
        self.receipt.require_value(value)
        _ = self.native_lookup_prefix
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_complete_source_cut(prefix)
        self.native_completion_offset(prefix)
        return self.receipt

@dataclass(frozen=True, eq=False)
class SourceDiscardReturn(SourceStackEffectReturnABC):
    execution: SourceExecutionABC
    result: CompactEvaluatedResult
    event = AliasProperty[CompactEvaluatedResult]('result')
    native_effect_type: ClassVar[type[NativeStackEffectABC]] = NativeDiscardValue
    @property
    def source_read(self) -> CompactFlowValue:
        self.operation
        return CompactFlowValue(self.native_frame_context, self.result.destination.use.require_discarded_value(self.result.value_use))
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int:
        self.require_event_available_in(prefix, self.result)
        self.source_read
        self.execution.require_discard(cast(ast.Expr, self.operation.node))
        discard = self.native_effect
        self.require_join(discard.inputs[0])
        return discard.instruction_offset

@dataclass(frozen=True, eq=False)
class SourceFunctionReturn(SourceEventReturnABC, SourceNativeExpressionABC):
    execution: SourceFunctionExecution
    returned: CompactEvaluatedResult
    event = AliasProperty[CompactEvaluatedResult]('returned')
    @property
    def source_read(self) -> CompactFlowValue:
        self.operation
        if self.returned.value_use is None: raise ValueError('Bare function return value remains unproved')
        return CompactFlowValue(self.native_frame_context, self.returned.value_use)
    @property
    def receipt(self) -> NativeReturn:
        receipt = self.execution.entry.activation.entry_continuation
        receipt.frame.resolve(self)
        return receipt
    native_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('receipt.bindings')
    def _require_native_production(self, value: NativeProducedValue) -> None:
        self.receipt.require_value(value)
        _ = self.native_lookup_prefix
    def _fast_local_store_resolution(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]: return self.execution.resolve_fast_local_store(binding)
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int:
        self.require_event_available_in(prefix, self.returned)
        self.require_join(self.receipt.value)
        return self.receipt.instruction_offset
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        self.require_complete_source_cut(prefix)
        self.native_completion_offset(prefix)
        return self.receipt
    def result(self, prefix: AdmittedExecutionPrefixABC) -> CapturedReferenceResolution:
        self.return_continuation(prefix)
        return self.require_join(self.receipt.value)

SourceAssignmentValueABC = declare_member('SourceAssignmentValueABC', (SourceNativeExpressionABC,), _annotations={'binding': 'CompactEvaluatedAssignment'}, source_read=property(lambda self: CompactFlowValue(self.native_frame_context, self.binding.value_use)), source_value=property(lambda self: self.execution.kernel.assignment_value(self.native_frame_context, self.binding)))

@dataclass(frozen=True, eq=False)
class SourceItemStoreReturn(SourceStackEffectReturnABC, SourceAssignmentValueABC):
    execution: SourceExecutionABC
    binding: CompactEvaluatedAssignment
    event = AliasProperty[CompactEvaluatedAssignment]('binding')
    native_effect_type: ClassVar[type[NativeStackEffectABC]] = NativeItemStoreValue
    def native_completion_offset(self, prefix: AdmittedExecutionPrefixABC) -> int:
        self.require_event_available_in(prefix, self.binding)
        self.execution.require_item_write(cast(ast.Subscript, self.operation.node))
        target = cast(CompactItemTarget, self.binding.target)
        effect = self.native_effect
        value, receiver, key = effect.inputs
        self.require_join(value)
        for use, operand in ((target.receiver_use, receiver), (target.index_use, key)): SourceNativeOperandJoin(self, CompactFlowValue(self.native_frame_context, use)).require_join(operand)
        return effect.instruction_offset

@dataclass(frozen=True, eq=False)
class SourceAssignmentStore(SourceBindingReturnABC, SourceAssignmentValueABC):
    binding: CompactEvaluatedAssignment
    @property
    def production(self) -> NativeValueStore:
        if (name := self.binding.target.bound_name) is None: raise ValueError('Assignment installation requires a native name binding')
        production = self.execution.source.event_operation(self.binding.value_use)
        receipt = self.execution.module.native_compilation.value_store_for(SourceByteSpan.require_node(production.node), SourceByteSpan.require_node(self.operation.node), name)
        receipt.frame.resolve(self)
        return receipt
    def _require_native_production(self, value: NativeProducedValue) -> None:
        self.production.require_value(value)
        _ = self.native_lookup_prefix
    native_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('execution.fast_local_bindings')
    def require_native_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeBindingTransfer: return self.require_installation(prefix).binding
    def return_continuation(self, prefix: AdmittedExecutionPrefixABC) -> NativeReturn:
        receipt = self.require_installation(prefix)
        self.require_complete_source_cut(prefix)
        return receipt.require_return()
    def require_installation(self, prefix: AdmittedExecutionPrefixABC) -> NativeValueStore:
        self.require_event_available_in(prefix, self.binding)
        self.source_value.require_closed()
        receipt = self.production
        self.require_join(receipt.value)
        return receipt

@dataclass(frozen=True)
class SourceExecutionKernel(CapturedReferenceKernel, CompactDefinitionResolverABC[CapturedReferenceResolution]):
    effects: SourceExecutionABC
    def _member_import_resolution(self, origin: ImportedNameOrigin, context: ImportQuery) -> CapturedReferenceResolution:
        flow_context, binding, _ = context
        if not isinstance((authority := self.effects.import_store(self.effects.source_operation(flow_context, binding))), SourceMemberImportStore): raise ValueError('Member capture requires its original member import')
        if authority.origin is not origin: raise ValueError('Member capture belongs to another original import origin')
        return self.effects.entry.resolve_import_member(authority, super()._member_import_resolution(origin, context))
    def require_interval_frame(self, interval: SingleFlowPrefix) -> None:
        if self.effects.source.compact.flow_contexts_by_identity.get(id((context := interval.context))) is not context: raise ValueError('Interval capture requires its original source context')
        if context.flow.owner.resolve_frame(self.effects, context, interval.position).endpoint.frame is not interval.frame: raise ValueError('Interval capture requires its original activation frame')
    def _subscription_result_value_resolution(self, value: SubscriptionResultValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, _ = context
        operation = self.effects.source.value_operation(read)
        if not isinstance(read.use, CompactValueUse) or read.use.value is not value: raise ValueError('Subscription value does not belong to its original read')
        if not value.invocation.position.dominates(read.use.position): return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING)
        try:
            if (authority := self.effects.subscription_authority(read.context, value.invocation)).node is not operation.node: raise ValueError('Subscription result belongs to a different source invocation')
            return authority.result()
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS, cause=error)
    def _tuple_value_resolution(self, value: CompactTupleValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, pending = context
        self.effects.source_operation(read.context, read.use)
        if not isinstance(read.use, CompactValueUse) or read.use.value is not value: raise ValueError('Tuple value does not belong to its original source read')
        result = SourceTupleCapture(self.effects, read, pending)
        try: result.require_closed()
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS, cause=error)
        return result
    def _compiler_operand_value_resolution(self, value: CompilerOperandValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, _ = context
        self.effects.source_operation(read.context, read.use)
        if not isinstance(read.use, CompactCompilerOperandUse) or read.use.value is not value: raise ValueError('Compiler operand does not belong to its original read')
        try: return SourceCompilerOperandRead(self.effects, read).result()
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING, cause=error)
    def _compiler_stored_value_resolution(self, value: CompilerStoredValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, _ = context
        self.effects.source_operation(read.context, read.use)
        if not isinstance(read.use, CompactValueUse) or read.use.value is not value: raise ValueError('Compiler value does not belong to its original source read')
        result = SourceCompilerStoredCapture(self.effects, read)
        try: result.require_closed()
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING, cause=error)
        return result
    def _forwarded_result_value_resolution(self, value: ForwardedResultValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, pending = context
        self.effects.source_operation(read.context, read.use)
        if not isinstance(read.use, CompactValueUse) or read.use.value is not value: raise ValueError('Forwarded value does not belong to its original read')
        result = value.result
        self.effects.source_operation(read.context, result)
        if result.value_use is None or not result.value_use.position.dominates(result.position) or (not result.position.dominates(read.use.position)):
            return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING)
        self.effects.source_operation(read.context, result.value_use)
        return prefix if isinstance((prefix := self._admitted_prefix(read.context, read.use.position)), OpenCapturedReference) else self._read_use(result.value_use, read.context, pending)
    def _empty_dictionary_resolution(self, context: ValueQuery) -> CapturedReferenceResolution:
        read, _ = context
        try:
            result = self.effects.empty_dictionary_creation(read)
            result.require_closed()
            return result
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS, cause=error)
    def _capture_source_read(self, context: ValueQuery, capture_type: type[SourceReadCaptureABC]) -> CapturedReferenceResolution:
        read, _ = context
        result = capture_type(self.effects, read)
        try: result.require_closed()
        except (ValueError, TypeError, SyntaxError) as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS, cause=error)
        return result
    def _attribute_result_value_resolution(self, value: AttributeResultValue, context: ValueQuery) -> CapturedReferenceResolution:
        read, pending = context
        source = self.effects.source
        operation = source.value_operation(read)
        receiver_operation = source.value_operation(CompactFlowValue(read.context, value.receiver_use))
        read.use.require_value_production(value)
        if not value.matches_receiver_production(operation, receiver_operation, read.use.position): raise ValueError('Attribute access requires its original receiver production')
        return self._read_use(value.receiver_use, read.context, pending).access(self, value.attribute_name, read.context, read.use.position, pending)
    def _evaluated_callable_value_resolution(self, value: CompactValueUse, context: ValueQuery) -> CapturedReferenceResolution:
        read, pending = context
        read.use.require_value_production(value)
        if self.effects.source.source_operation(read.context, read.use).node is not self.effects.source.value_operation(CompactFlowValue(read.context, value)).node or not value.position.dominates(read.use.position):
            raise ValueError('Computed callee evaluation differs from its original reference')
        return self._read_use(value, read.context, pending)
    def _unproved_value_resolution(self, context: ValueQuery) -> CapturedReferenceResolution: return self._capture_source_read(context, SourceLiteralCapture)
    def _function_expression_resolution(self, context: ValueQuery) -> CapturedReferenceResolution: return self._capture_source_read(context, SourceFunctionExpressionCapture)
    @cached_property
    def _value_resolutions(self) -> dict[tuple[SourceFlowOperation, frozenset[CompactBindingVisit[CompactFlowContext]]], CapturedReferenceResolution]: return {}
    def _read_use(self, use: CompactPositionedReference, context: CompactFlowContext, pending: frozenset[CompactBindingVisit[CompactFlowContext]]) -> CapturedReferenceResolution:
        if (key := (self.effects.source_operation(context, use), (pending := frozenset((visit for visit in pending if visit.required_at_read(context, use.position)))))) in self._value_resolutions:
            return self._value_resolutions[key]
        if not isinstance((result := super()._read_use(use, context, pending)), OpenCapturedReference): self._value_resolutions[key] = result
        return result
    def assignment_value(self, context: CompactFlowContext, binding: CompactEvaluatedAssignment, pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]=frozenset()) -> CapturedReferenceResolution:
        self.effects.source_operation(context, binding)
        self.effects.source_operation(context, binding.result)
        self.effects.source_operation(context, binding.value_use)
        return self._read_use(binding.value_use, context, pending_bindings)
    def _evaluated_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactEvaluatedAssignment, pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> CapturedReferenceResolution: return self.assignment_value(context, binding, pending_bindings)
    def _definition_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactMutation[CompactDefinitionTarget], pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> CapturedReferenceResolution:
        self.effects.source_operation(context, binding)
        return binding.target.owner.resolve_definition(self, binding.target.bound_name, binding)
    def _initial_parameter_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: InitialCompactParameterBinding, use_position: CompactFlowPosition | None, pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> CapturedReferenceResolution:
        if isinstance((prefix := self._admitted_prefix(context, use_position)), OpenCapturedReference): return prefix
        endpoint = prefix.endpoint
        return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING) if endpoint.context is not context or reference.attribute_path or binding.parameter.name != reference.root_name else prefix.entry_contents(self, endpoint.frame.locals).member(reference.root_name) or OpenCapturedReference(CapturedReferenceViolation.UNPROVED_BINDING)
    def _selected_class_resolution(self, symbol: str, binding: CompactMutation) -> CapturedReferenceResolution: return self.effects.class_entry(cast(ast.ClassDef, self.effects.source.event_operation(binding).node)).result()
    def _selected_function_resolution(self, symbol: str, binding: CompactMutation) -> CapturedReferenceResolution: return SourceCreatedFunctionCapture.from_binding(self.effects, binding).result()

@dataclass(frozen=True)
class SourceCompletionResolver(CompactMutationResolverABC[CompactFlowContext, SourceCompletedReturnABC], CompactBindingValueResolverABC[SourceInstalledReturnABC], CompactDefinitionResolverABC[SourceInstalledReturnABC], ImportOriginResolverABC[CompactMutation, SourceInstalledReturnABC], CompactResultCompletionResolverABC[SourceCompletedReturnABC]):
    execution: SourceExecutionABC
    def completed_body(self, context: CompactFlowContext) -> SourceCompletedReturnABC | None:
        candidates: list[SourceCompletedReturnABC] = [self.resolve(binding) for binding in context.flow.mutations]
        consumed_results = {id(binding.result) for binding in context.flow.mutations if isinstance(binding, CompactEvaluatedAssignment)}
        candidates.extend((result.destination.use.resolve_completion(self, result) for result in context.flow.evaluated_results if not id(result) in consumed_results))
        selected = None
        for candidate in candidates:
            operation = candidate.operation
            position = operation.position
            if candidate.native_frame_context is not context or position.branch_path or position.evaluation_path: raise ValueError('Native completion requires one original ordered frame')
            if selected is None or selected.operation.position.dominates(position): selected = candidate
            elif operation is not selected.operation and (not position.dominates(selected.operation.position)): raise ValueError('Source completion boundaries have no unique order')
        return selected
    def _returned_result_completion(self, result: CompactEvaluatedResult) -> SourceCompletedReturnABC:
        self.execution.source.event_operation(result)
        if not isinstance(self.execution, SourceFunctionExecution): raise ValueError('Returned completion requires a function activation')
        return SourceFunctionReturn(self.execution, result)
    def _discarded_result_completion(self, result: CompactEvaluatedResult) -> SourceCompletedReturnABC:
        if result.destination.use.expression_operations(result, self.execution.source.operations_by_node[self.execution.source.event_operation(result).node])[0].event is not result:
            raise ValueError('Discard completion requires its original disposition')
        return SourceDiscardReturn(self.execution, result)
    def _deleted_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactMutation, pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> SourceInstalledReturnABC: return SourceDeletionReturn(self.execution, binding)
    def resolve(self, binding: CompactMutation) -> SourceCompletedReturnABC: return binding.resolve(self, self.execution.context_for_owner(self.execution.source.event_operation(binding).owner))
    def _binding_mutation_resolution(self, context: CompactFlowContext, binding: CompactMutation, name: str) -> SourceInstalledReturnABC:
        if (reference := binding.reference) is None: raise ValueError('Native continuation requires an original lexical binding')
        return binding.kind.binding_operation.resolve_source(self, context, reference, binding, frozenset())
    def _item_mutation_resolution(self, context: CompactFlowContext, binding: CompactMutation[CompactItemTarget]) -> SourceCompletedReturnABC:
        if not isinstance(binding, CompactEvaluatedAssignment): raise ValueError('Item completion requires an evaluated source assignment')
        return SourceItemStoreReturn(self.execution, binding)
    def _receiver_mutation_resolution(self, context: CompactFlowContext, mutation: CompactMutation, receiver_use: CompactValueUse) -> SourceCompletedReturnABC: raise ValueError('Native receiver completion remains unproved')
    def _evaluated_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactEvaluatedAssignment, pending: frozenset[CompactBindingVisit[CompactFlowContext]]) -> SourceInstalledReturnABC: return SourceAssignmentStore(self.execution, binding)
    def _definition_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactMutation[CompactDefinitionTarget], pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> SourceInstalledReturnABC:
        return binding.kind.binding_operation.resolve_definition(self, reference.root_name, binding)
    def _selected_function_resolution(self, symbol: str, binding: CompactMutation) -> SourceInstalledReturnABC: return SourceCreatedFunctionCapture.from_binding(self.execution, binding).creation_results[-1]
    def _selected_class_resolution(self, symbol: str, binding: CompactMutation) -> SourceInstalledReturnABC: return self.execution.class_entry(cast(ast.ClassDef, self.execution.source.event_operation(binding).node)).result()
    def _imported_name_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, binding: CompactMutation, pending: frozenset[CompactBindingVisit[CompactFlowContext]]) -> SourceInstalledReturnABC: return cast(CompactImportTarget, binding.target).origin.resolve(self, binding)
    def _module_import_resolution(self, origin: ImportedNameOrigin, binding: CompactMutation) -> SourceInstalledReturnABC: return SourceModuleImportStore(self.execution, binding)
    def _member_import_resolution(self, origin: ImportedNameOrigin, binding: CompactMutation) -> SourceInstalledReturnABC: return SourceMemberImportStore(self.execution, binding)
    def _possible_binding_resolution(self, context: CompactFlowContext, reference: LexicalValueReference, violation: CompactFunctionTargetResolutionViolation, pending_bindings: frozenset[CompactBindingVisit[CompactFlowContext]]) -> SourceInstalledReturnABC: raise ValueError(f'Native store continuation remains unproved: {violation.value}')

_CreatedResultT = typing_extensions.TypeVar('_CreatedResultT', bound=SourceDefinitionResultABC, default=SourceDefinitionResultABC, covariant=True)

@dataclass(frozen=True, eq=False)
class SourceClassBodyEntryABC(
    SourceDefinitionEntry[ast.ClassDef],
    QualifiedDeclaration,
    NamespaceCreationEvidenceABC,
    NativeClassCaptureResolverABC[ExactNativeClassCapture],
    NativeClassPrologueResolverABC[
        dict[NativeDictionaryKey, CapturedReferenceResolution]
    ],
    RecordedNamespace,
    SourceNativeNamespaceABC,
    Generic[_CreatedResultT],
):
    native_builder: ClassVar[NativeDeclaration] = NativeDeclaration(builtins.__build_class__)
    native_lookup_prefix = AliasProperty[AdmittedExecutionPrefixABC]("parent_prefix")
    globals = AliasProperty[NamespaceEvidenceABC | OpenCapturedReference]('parent_prefix.endpoint.frame.globals')
    native_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('capture.prologue.bindings')
    def require_class_cell_result_check(self, check: SourceClassCellResultCheck) -> None: raise ValueError('Source class-cell result check remains unproved')
    def require_construction_inputs(self) -> None:
        tail = self.native_tail
        names = tail.names
        for requirement in NativeCreationBackend.current().class_construction_fields(names): requirement.require_value(tail.require_member(requirement.value), self)
        for name in names: tail.require_member(name).require_class_installation()
    @cached_property
    def annotation_namespace(self) -> SourceAnnotationNamespace:
        if len((values := tuple((value for value in self.capture.prologue.values if isinstance(value, NativeAnnotationNamespaceValue))))) != 1: raise ValueError('Class annotation namespace has no unique original setup')
        return SourceAnnotationNamespace(self, values[0])
    @property
    @abstractmethod
    def construction_admission(self) -> None: raise NotImplementedError
    @property
    def completed(self) -> None:
        _ = self.frame
        _ = self.final_evaluation
        _ = self.construction_admission
    @property
    def native_tail(self) -> PreparedNamespaceContinuationABC:
        _ = self.final_evaluation
        completion = SourceCompletionResolver(self.execution).completed_body(self.context)
        tail = PreparedNamespaceTail(self, completion) if completion is not None else EntryOnlyNamespaceContinuation(self)
        _ = tail.completed
        return tail
    @property
    def native_class_entry(self) -> SourceClassBodyEntryABC: return self
    def _native_initial_local(self, name: NativeDictionaryKey) -> CapturedReferenceResolution | None: return None
    @property
    def native_global_namespaces(self) -> tuple[NamespaceEvidenceABC | OpenCapturedReference, ...]: return (self.globals, self.builtins)
    def _require_native_production(self, value: NativeProducedValue) -> None:
        self.capture.prologue.require_value(value)
        _ = self.parent_prefix
    @property
    def final_evaluation(self) -> SourceFlowEvaluation:
        self.require_original_operation()
        source = self.execution.source
        if not (original_body := tuple((node for node in source.module.syntax_index.children_by_node.get(self.node, ()) if isinstance(node, ast.stmt)))) or len(original_body) != len(self.node.body) or any((original is not current for original, current in zip(original_body, self.node.body, strict=True))):
            raise ValueError('Class completion requires its original body statements')
        if len((evaluations := tuple((evaluation for evaluation in source.evaluation_bounds_by_node.get(original_body[-1], ()) if evaluation.owner is self.context.flow.owner)))) != 1:
            raise ValueError('Final statement has no unique original evaluation')
        evaluation = evaluations[0]
        self.execution.require_terminal_evaluation(evaluation)
        return evaluation
    @abstractmethod
    def require_native_preparation(self) -> None: raise NotImplementedError
    def require_class_installation_at(self, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        if resolver is not self.execution.kernel: raise ValueError('Class installation belongs to another execution admission')
        self.require_installed_result()
        prefix = self.created_result.require_available_at(resolver, context, position)
        self.created_result.require_native_installation(prefix)
        return prefix
    def default_instance_field_at(self, name: str, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> None: raise ValueError('Selected metaclass instance field protocol remains unproved')
    def stored_descriptor_at(self, method: ast.FunctionDef | ast.AsyncFunctionDef, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> SourceDefinitionResultABC: raise ValueError('Selected metaclass descriptor storage remains unproved')
    @classmethod
    def for_definition(cls, execution: SourceExecutionABC, node: ast.ClassDef) -> SourceClassBodyEntryABC:
        execution.definition_operation(node)
        return SourceClassEntry(execution, node) if (operand := explicit_metaclass(node)) is None else NativeSourceClassEntryABC.select_from_capture(execution.capture_value(operand))(execution, node)
    def _member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None: return self.initial_entries.get(key)
    @abstractmethod
    def _created_result(self) -> _CreatedResultT: raise NotImplementedError
    @cached_property
    def created_result(self) -> _CreatedResultT: return self._created_result()
    @cached_property
    def creation_results(self) -> tuple[SourceDefinitionResultABC, ...]: return (self.created_result, *(SourceClassDecoratorApplication(self, index) for index in range(len(self.definition.target.decorator_uses))))
    def result(self) -> SourceDefinitionResultABC:
        self.require_installed_result()
        return self.creation_results[-1]
    def require_installed_result(self) -> None:
        _ = self.completed
        if self.definition.target.decorator_uses: self.creation_results[-1].require_closed()
        self.execution.require_binding_write(self.node)
    def require_preparation(self) -> None:
        _ = self.builtins
        self.require_native_preparation()
    def completion_member(self, name: str) -> CapturedReferenceResolution:
        if (value := self.execution.kernel._namespace_resolution(self, name, self.completion_prefix, frozenset())) is None: raise ValueError('Complete namespace inventory has no member value')
        return value
    def require_native_creator(self, execution: ExactNativeFunctionExecution) -> None:
        self.require_admitted(self.initial)
        if execution is not self.capture.body: raise ValueError("Native creator belongs to a different class body")
    @cached_property
    def completion_prefix(self) -> AdmittedExecutionPrefixABC: return self.execution.required_prefix(self.context, None)
    @property
    def qualified_name(self) -> str: return f"{self.execution.module.module_name}.{self.context.flow.owner.qualname}"
    initial = AliasProperty[InitialNativeIsland]('execution.initial')
    @cached_property
    def capture(self) -> ExactNativeClassCapture: return self.context.flow.owner.capture.resolve(self)
    def _open_class_capture_resolution(self, capture: OpenNativeClassCapture) -> ExactNativeClassCapture: raise ValueError('Native class capture remains unproved')
    def capture_operation(self, native_site: NativeCaptureSite) -> SourceFlowOperation:
        if len((sites := tuple((site for site in self.execution.source.operations if site.node is self.node and site.owner is self.operation.owner and isinstance(site.event, CompactNativeCapture) and (site.event.site is native_site))))) != 1:
            raise ValueError('Native class capture has no unique source operation')
        native_site.frame.resolve(self)
        return sites[0]
    def _generated_class_frame_origin_resolution(self, origin: GeneratedClassNativeFrameOrigin) -> CompactFlowContext:
        if (capture := self.capture).builder.frame is not origin or capture.creation.frame is not origin or origin.execution.source_span != capture.source_span or (origin.activation.frame is not origin.execution.creation.frame) or (origin.activation.instruction_offset <= origin.execution.creation.instruction_offset):
            raise ValueError('Generated class frame differs from its source entry')
        origin.activation.frame.resolve(self)
        return self.parent_context
    def _class_closure_native_value_resolution(self, value: NativeClassClosureValue) -> CapturedReferenceResolution:
        origin = self.capture.creation.frame
        origin.resolve(self)
        self.require_preparation()
        return NativeTypePremise(origin.class_closure_declaration(value).declaration)
    @cached_property
    def builder_value(self) -> CapturedReferenceResolution:
        builder = self.capture_operation(self.capture.builder)
        if (value := self.execution.kernel._slot(self.execution.required_prefix(self.parent_context, builder.position).endpoint.frame.builtins, self.native_builder.declaration.__name__, self.parent_context, builder.position, frozenset())) is None:
            raise ValueError('Native builder slot is absent')
        value.require_native_identity(self.native_builder)
        return value
    @cached_property
    def builtins(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        _ = self.builder_value
        creation = self.capture_operation(self.capture.creation)
        prefix = self.execution.required_prefix(self.parent_context, creation.position)
        return self.execution.kernel._namespaces_resolution(prefix, (prefix.endpoint.frame.globals,), self.execution.entry.bootstrap_binding_name(), frozenset()).as_builtin_namespace(self.initial)
    @cached_property
    def initial_entries(self) -> Mapping[NativeDictionaryKey, CapturedReferenceResolution]: return self.capture_initial_entries(self.capture.prologue.resolve(self))
    def _exact_class_prologue_resolution(self, prologue: ExactNativeClassPrologue) -> dict[NativeDictionaryKey, CapturedReferenceResolution]:
        for value in prologue.values: self.native_value(value).require_closed()
        return dict((resolved for binding in prologue.bindings if (resolved := binding.resolve(self)) is not None))
    def _open_class_prologue_resolution(self, prologue: OpenNativeClassPrologue) -> dict[NativeDictionaryKey, CapturedReferenceResolution]: raise ValueError('Native class prologue remains unproved')
    def _cell_store_resolution(self, binding: NativeBindingTransfer) -> None: self.capture.prologue.require_fresh_cell_store(binding)
    def _cell_creation_resolution(self, binding: NativeBindingTransfer) -> None:
        # The native MAKE_CELL receipt creates frame-owned storage, not a key
        # in the prepared class dictionary. Later stores retain that relation.
        pass
    @cached_property
    def frame(self) -> InitialNativeFrame:
        _ = self.initial_entries
        self.require_preparation()
        return InitialNativeFrame(self, self.globals, self.builtins)
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if initial is not self.initial: raise ValueError("Source class belongs to a foreign native admission")
        if self.execution.class_entry(self.node) is not self:
            self.require_original_operation()
            raise ValueError("Source class namespace requires its canonical entry")
    def prefix(self, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC: return ChildExecutionPrefix(self.parent_prefix, self.definition, CapturedFlowPrefix(self.context, self.frame, position, kernel=self.execution.kernel))

@dataclass(frozen=True, eq=False)
class PreparedNamespaceContinuationABC(SourceNativeNamespaceABC):
    entry: SourceClassBodyEntryABC
    execution = AliasProperty['SourceExecutionABC']('entry.execution')
    native_lookup_prefix = AliasProperty[AdmittedExecutionPrefixABC]('entry.completion_prefix')
    native_global_namespaces = AliasProperty[tuple[NamespaceEvidenceABC | OpenCapturedReference, ...]]('entry.native_global_namespaces')
    native_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('bindings')
    native_class_entry = AliasProperty[SourceClassBodyEntryABC]('entry')
    def require_member(self, name: NativeDictionaryKey) -> CapturedReferenceResolution:
        if (value := self.member(name)) is None: raise ValueError('Complete native namespace inventory has no member value')
        return value
    @property
    def names(self) -> frozenset[NativeDictionaryKey]:
        _ = self.completed
        return NamespaceMemberInventory(self.execution.kernel, self.entry, self.native_lookup_prefix).names | frozenset((binding.name for binding in self.native_bindings))
    def _require_native_production(self, value: NativeProducedValue) -> None:
        self.receipt.require_value(value)
        if not self.follows_source(value.instruction_offset): raise ValueError('Native tail value precedes the completed source store or body boundary')
    @property
    def completed(self) -> None:
        receipt = self.receipt
        for value in receipt.values:
            if self.follows_source(value.instruction_offset): value.require_completion(self)
        for binding in self.native_bindings: binding.resolve(self)
        receipt.value.require_completion(self)
    def _native_initial_local(self, name: NativeDictionaryKey) -> CapturedReferenceResolution | None: return self.execution.kernel._namespace_resolution(self.entry, name, self.native_lookup_prefix, frozenset())
    def member(self, name: NativeDictionaryKey) -> CapturedReferenceResolution | None:
        _ = self.completed
        return self._preceding_native_local_value(name, self.receipt.instruction_offset)
    @property
    @abstractmethod
    def receipt(self) -> NativeReturn: raise NotImplementedError
    @abstractmethod
    def follows_source(self, instruction_offset: int) -> bool: raise NotImplementedError
    @property
    def bindings(self) -> tuple[NativeBindingTransfer, ...]: return tuple((binding for binding in self.receipt.bindings if self.follows_source(binding.instruction_offset)))

@dataclass(frozen=True, eq=False)
class PreparedNamespaceTail(PreparedNamespaceContinuationABC):
    completion: SourceCompletedReturnABC
    def follows_source(self, instruction_offset: int) -> bool: return instruction_offset > self.completion.native_completion_offset(self.native_lookup_prefix)
    @property
    def receipt(self) -> NativeReturn:
        if (completion := self.completion).execution is not (entry := self.entry).execution or completion.native_frame_context is not entry.context:
            raise ValueError('Prepared namespace tail belongs to a different source frame')
        _ = entry.final_evaluation
        prefix = entry.completion_prefix
        receipt = completion.return_continuation(prefix)
        if entry.execution.require_terminal_evaluation(completion.completion_evaluation) is not prefix: raise ValueError('Prepared namespace tail has a different completed source cut')
        return receipt

class EntryOnlyNamespaceContinuation(PreparedNamespaceContinuationABC):
    def native_value(self, value: NativeProducedValue) -> CapturedReferenceResolution: return super().native_value(value) if self.follows_source(value.instruction_offset) else self.entry.native_value(self.execution.module.native_compilation.prologue_return_operand(self.entry.capture, self.receipt, value))
    def follows_source(self, instruction_offset: int) -> bool: return instruction_offset >= self.entry.capture.prologue.require_body_start()
    @property
    def receipt(self) -> NativeReturn:
        entry = self.entry
        _ = entry.final_evaluation
        entry.execution.require_empty_interval(SingleFlowPrefix(entry.context, entry.completion_prefix.endpoint.frame, None))
        receipt = entry.execution.module.native_compilation.return_from(entry.capture.body)
        start = entry.capture.prologue.require_body_start()
        if not any((store.instruction_offset < start for store in receipt.stores)): raise ValueError('Native continuation does not cover the original body boundary')
        return receipt

class SourceClassEntry(SourceClassBodyEntryABC[SourceCreatedClassCapture]):
    @cached_property
    def type_dictionary(self) -> SourceClassDictionaryBirth: return SourceClassDictionaryBirth(self)
    def class_cell_creator(self) -> SourceClassEntry: return self
    def require_class_cell_result_check(self, check: SourceClassCellResultCheck) -> None:
        if check.raw_class.entry is not self: raise ValueError('Class-cell check belongs to another class creation')
        check.raw_class.require_closed()
        _ = check.raw_class.native_construction
        field = CPythonClassConstructionField.CLASS_CELL
        check.cell.require_class_construction_field(field, self)
        tail = self.native_tail
        if len((bindings := tuple((binding for binding in tail.native_bindings if binding.name == field.value)))) != 1: raise ValueError('Class-cell check requires one original field store')
        if bindings[0].value is not tail.receipt.value: raise ValueError('Construction cell differs from original body return')
        NativeCreationBackend.current().require_class_cell_result_check(self.capture.body.compilation)
    def require_native_preparation(self) -> None: _ = self.mro_type
    def stored_descriptor_at(self, method: ast.FunctionDef | ast.AsyncFunctionDef, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> SourceDefinitionResultABC:
        definition = SourceCreatedFunctionCapture(self.execution, method)
        definition.require_original_operation()
        if definition.parent_context.flow.owner is not self.context.flow.owner or method.name != definition.definition.target.bound_name: raise ValueError('Descriptor definition differs from its original class binding')
        self.require_class_installation_at(resolver, context, position)
        result = definition.creation_results[-1]
        constructor = result.native_descriptor_constructor()
        if not result.proves_same_object(self.completion_member(method.name)): raise ValueError('Completed class member differs from its original descriptor')
        NativeCreationBackend.current().require_type_descriptor_storage(method.name, constructor)
        return result
    def default_instance_field_at(self, name: str, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition | None) -> None:
        NativeCreationBackend.current().require_plain_instance_field(name)
        self.require_class_installation_at(resolver, context, position)
        self.require_absent_native_hooks(DefaultObjectConstruction.construction_hooks)
        self.require_absent_native_hooks((NativeDeclaration(object.__getattribute__), NativeDeclaration(object.__setattr__)))
        for ancestor in self.mro_type.declarations:
            names = NamespaceMemberInventory(self.execution.kernel, ancestor, ancestor.completion_prefix).names
            if CPythonClassConstructionField.SLOTS.value in names: raise ValueError('Source instance slot layout remains unproved')
            if name in names: raise ValueError('Source instance field already has a class member')
    def _created_result(self) -> SourceCreatedClassCapture: return SourceCreatedClassCapture(self)
    def require_absent_native_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None:
        names = frozenset((hook.declaration.__name__ for hook in hooks))
        for ancestor in self.mro_type.declarations:
            if (unproved := (names & NamespaceMemberInventory(self.execution.kernel, ancestor, ancestor.completion_prefix).names)):
                raise ValueError(f'Source class {ancestor.qualified_name!r} has unproved native protocol hooks: ' + ', '.join(sorted(unproved)))
    def _exact_class_capture_resolution(self, capture: ExactNativeClassCapture) -> ExactNativeClassCapture:
        if self.node.keywords: raise ValueError(f'Native class entry {self.qualified_name!r} has unproved construction hooks at line {self.node.lineno}')
        return capture
    @cached_property
    def mro_type(self) -> DeclarationMroType[SourceClassEntry]:
        bases = tuple((self.execution.capture(base).require_plain_class_base(self.execution.kernel, self.parent_context, self.definition.target.header_position) for base in self.node.bases))
        try: return DeclarationMroType.from_declaration(self, bases)
        except TypeError as error: raise ValueError('Native source class hierarchy remains unproved') from error
    @cached_property
    def plain_subclass_protocol(self) -> None: self.require_absent_native_hooks((NativeDeclaration(object.__init_subclass__),))
    @cached_property
    def construction_admission(self) -> None: self.require_construction_inputs()

@dataclass(frozen=True, eq=False)
class SourceClassDictionaryBirth(CreatedNamespaceDictionary):
    entry: SourceClassEntry
    initial = AliasProperty[InitialNativeIsland]("entry.initial")
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        self.entry.require_admitted(initial)
        if self.entry.type_dictionary is not self: raise ValueError("Type dictionary requires its canonical class creator")
        self.entry.created_result.require_definition_application_argument()
        NativeCreationBackend.current().require_type_dictionary_copy()
    @cached_property
    def birth_contents(self) -> PreparedNamespaceContinuationABC:
        self.require_admitted(self.initial)
        return self.entry.native_tail
    @property
    def initial_names(self) -> frozenset[NativeDictionaryKey]:
        self.require_admitted(self.initial)
        return self.birth_contents.names
    def _member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None:
        self.require_admitted(self.initial)
        return self.birth_contents.require_member(key) if key in self.initial_names else None
    def require_retained(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_admitted(kernel.initial)
        prefix.require_admitted(kernel.initial)
        created = self.entry.created_result
        if kernel is self.entry.execution.kernel: created.require_available_in(prefix)
        else: prefix.endpoint.frame.locals.require_class_argument_transport(self.entry, created, kernel, prefix)
        for namespace in {id(namespace): namespace for namespace in prefix.endpoint.frame.namespace_values if isinstance(namespace, NamespaceEvidenceABC)}.values():
            contents = NamespaceMemberInventory(kernel, namespace, prefix)
            for key in contents.names:
                if (candidate := contents.member(key)) is not None and created.proves_definition_argument_identity(candidate): return
        raise ValueError('Type dictionary has no proved retained class at this cut')
    @cached_property
    def constructed_contents(self) -> SourceRootClassDictionaryContents: return SourceRootClassDictionaryContents(self)
    def _require_available_in_prefix(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_retained(kernel, prefix)
        self.constructed_contents.require_closed()
    def entry_contents(
        self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC,
    ) -> NamespaceContentsABC:
        # The post-construction view is not CapturedEntryContents over birth.
        self.require_available(kernel, prefix)
        return self.constructed_contents
    def _require_current_dictionary_contents(self) -> None: raise ValueError("Type dictionary contents require their actual execution cut")

@dataclass(frozen=True, eq=False)
class SourceRootClassDictionaryContents(NamespaceContentsABC):
    namespace: SourceClassDictionaryBirth
    kernel = AliasProperty[CapturedReferenceKernel]("namespace.entry.execution.kernel")
    def require_closed(self) -> None:
        self.namespace.require_admitted(self.kernel.initial)
        if (entry := self.namespace.entry).node.bases: raise ValueError('Native inherited type layout remains unproved')
        if entry.definition.target.decorator_uses: raise ValueError('Post-construction class decoration effects remain unproved')
        _ = self.entries
    @cached_property
    def entries(self) -> Mapping[NativeDictionaryKey, CapturedReferenceResolution]:
        self.namespace.require_admitted(self.kernel.initial)
        copied = {}
        fields = {}
        for name in self.namespace.initial_names:
            value = self.namespace.birth_contents.require_member(name)
            value.require_closed()
            copied[name] = value
            fields[name] = value.native_type
        normalization = NativeCreationBackend.current().root_type_dictionary_normalization(fields)
        # An evidence view of the same storage, not a newly invented dictionary.
        result = {
            name: value for name, value in copied.items()
            if name not in normalization.removed_names
        }
        for name in normalization.none_names: result[name] = CapturedNativeObject(None)
        for name in normalization.unproved_names: result[name] = OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS)
        return MappingProxyType(result)
    def _content_names(self) -> frozenset[NativeDictionaryKey]: return frozenset(self.entries)
    def _require_member_key(self, key: NativeDictionaryKey) -> None: self.namespace.require_key(key)
    def _content_member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None: return self.entries.get(key)

@dataclass(frozen=True, eq=False)
class SourceClassDecoratorApplication(SourceDefinitionCapture, OpaqueCapturedObjectOperations, SourceDefinitionDecoratorApplicationABC):
    creation: SourceClassBodyEntryABC
    index: int
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    @property
    def _native_application_path(self) -> tuple[NativeProducedValue, tuple[NativeCallValue, ...]]:
        store = self.production
        return ((raw := self.creation.capture.definition_construction_in(store)), store.applications_after(raw))
    def _require_native_application_predecessors(self, raw: NativeProducedValue, applications: tuple[NativeCallValue, ...]) -> None:
        preceding = raw
        for application in applications:
            if application.require_definition_argument() is not preceding: raise ValueError('Native class application differs from its stored predecessor chain')
            preceding = application
    @cached_property
    def application_authority(self) -> NativeDefinitionApplicationAuthorityABC: return self.callee.definition_application_authority(self)
    def require_closed(self) -> None:
        try: result = self.application_authority.result()
        except ValueError as error: raise ValueError('Class decorator result remains unproved') from error
        if result is not self.argument: raise ValueError('Class decorator returned a different definition object')
    def attribute_namespace(self, initial: InitialNativeIsland, attribute: str) -> NamespaceEvidenceABC | OpenCapturedReference:
        self.require_closed()
        return self.application_authority.attribute_namespace(initial, attribute)
    def native_definition_application_authority(self, callee: CapturedNativeObject) -> NativeDefinitionApplicationAuthorityABC: return NativeDefinitionApplicationAuthorityABC.for_application(self, callee)
    def require_plain_class_base(self, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition) -> type:
        self.require_closed()
        return self.application_authority.require_plain_class_base(resolver, context, position)

class NativeSourceClassEntryABC(SourceClassBodyEntryABC, NativeDeclarationFamily):
    @property
    def constructor_source(self) -> NativePythonFunctionSource: return NativePythonFunctionSource.from_function(NativeClassMroDeclaration(self.metaclass_declaration.declaration).python_constructor())
    @cached_property
    def metaclass_declaration(self) -> NativeDeclaration:
        self.require_original_operation()
        operand = require_explicit_metaclass(self.node)
        if (read := self.execution.source.value_reads_by_node[operand]).context is not self.parent_context or not any((read.use is original for original in self.definition.target.input_uses)):
            raise ValueError('Metaclass requires its original header input')
        return self.execution.capture_value(operand).require_native(self.native_declarations)
    def _exact_class_capture_resolution(self, capture: ExactNativeClassCapture) -> ExactNativeClassCapture:
        if self.node.bases or len(self.node.keywords) != 1: raise ValueError('Native metaclass header binding remains unproved')
        _ = self.metaclass_declaration
        return capture
    def require_native_preparation(self) -> None:
        # Selection is an original header obligation; the exact type_prepare
        # descriptor supplies only fresh native storage, not constructor effects.
        NativeCreationBackend.current().require_fresh_class_namespace(
            NativeClassMroDeclaration(
                cast(type, self.metaclass_declaration.declaration)
            )
        )
    @cached_property
    def construction_admission(self) -> None:
        self.require_construction_inputs()
        _ = self.constructor_source.signature
        raise ValueError('Native class construction over prepared inputs remains unproved')

class AutoRegisterClassEntry(NativeSourceClassEntryABC):
    native_declarations = (AutoRegisterClassAuthority.native_metaclass,)
    def require_concrete_prepared_members(self) -> None:
        tail = self.native_tail
        for name in tail.names: tail.require_member(name).require_nonabstract_member(self.completion_prefix)
    @property
    def construction_admission(self) -> None:
        self.require_concrete_prepared_members()
        return super().construction_admission
    def _created_result(self) -> SourceDefinitionResultABC: raise ValueError('Native registration class result remains unproved')

@dataclass(eq=False)
class SourceExecutionABC(
    NativeReferenceEnvironment,
    FlowFrameResolverABC[AdmittedExecutionPrefixABC],
    CapturedReferenceEffectsABC,
    CompactMutationResolverABC[CompactFlowContext, None],
):
    entry: SourceExecutionEntryABC
    module = AliasProperty[ParsedModule]("entry.source.module")
    source = AliasProperty[SourceProductFlowProjection]("entry.source")
    initial = AliasProperty[InitialNativeIsland]("entry.initial")
    native_import: ClassVar[NativeDeclaration] = SourceImportEffects.native_declarations[0]
    fast_local_bindings = ConstantProperty(())
    def _entry_flow_frame(self, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        self.entry.require_context(context)
        return self.entry.prefix(position, self.kernel)
    _function_flow_frame = _namespace_flow_frame = _entry_flow_frame
    @property
    @abstractmethod
    def initial_contents(self) -> NamespaceContentsABC: raise NotImplementedError
    def _class_flow_frame(self, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        try: parent, binding = self.source.compact.definition_sources_by_owner[context.flow.owner]
        except KeyError as error: raise ValueError('Source activation remains unproved') from error
        if (entry := self.class_entry(self.source.source_operation(parent, binding).node)).context is not context or entry.definition is not binding: raise ValueError('Source activation remains unproved')
        return entry.prefix(position)
    def entry_contents(self, kernel: CapturedReferenceKernel, namespace: NamespaceEvidenceABC, prefix: AdmittedExecutionPrefixABC) -> NamespaceContentsABC:
        if namespace is self.entry:
            if kernel is not self.kernel: raise ValueError('Entry contents require their original kernel')
            self.entry.require_available(kernel, prefix)
            return self.initial_contents
        return super().entry_contents(kernel, namespace, prefix)
    _closed_storage_operations: set[SourceFlowOperation] = field(default_factory=set, init=False, repr=False)
    require_operation_completion = AliasProperty[Callable[[SourceActivationAuthorityABC], None]]('entry.require_operation_completion')
    require_native_behavior = AliasProperty[Callable[[SourceActivationAuthorityABC], None]]('entry.require_native_behavior')
    def require_empty_interval(self, interval: SingleFlowPrefix) -> None:
        owner = interval.context.flow.owner
        if any((operation.owner is owner and interval.contains(operation.event) for operation in self.source.operations_by_owner_identity.get(id(owner), ()))) or tuple(self.effects.occurrences(self.source, interval)):
            raise ValueError('Later original source operations or effects remain')
    def item_installation_value(self, occurrence: ContextualMutation) -> CapturedReferenceResolution:
        context = occurrence.source.context
        mutation = occurrence.mutation
        operation = self.source_operation(context, mutation)
        if not isinstance(mutation, CompactEvaluatedAssignment) or not isinstance(mutation.target, CompactItemTarget): raise TypeError('Item installation requires its original evaluated item store')
        occurrence.source.require_definite(mutation)
        if occurrence.source.frame is not self.required_prefix(context, mutation.position).endpoint.frame: raise ValueError('Item installation belongs to a different activation frame')
        self._require_storage_operation(operation)
        return self.kernel.assignment_value(context, mutation)
    def import_store(self, operation: SourceFlowOperation) -> SourceImportStoreABC:
        if not isinstance((mutation := operation.event), CompactMutation) or not isinstance(mutation.target, CompactImportTarget): raise ValueError('Import proof requires an actual import binding operation')
        if not isinstance((authority := SourceCompletionResolver(self).resolve(mutation)), SourceImportStoreABC) or authority.operation is not operation:
            raise ValueError('Import proof requires the original source operation')
        authority.require_original_operation()
        return authority
    def require_import_operation(self, operation: SourceFlowOperation) -> None:
        authority = self.import_store(operation)
        authority.require_native_importer()
        authority.origin.resolve(self.kernel, (authority.native_frame_context, authority.binding, frozenset())).at_source_mutation(authority.binding).require_closed()
        self._require_binding_operation(operation)
    def _require_binding_operation(self, operation: SourceFlowOperation) -> None:
        if not isinstance((mutation := operation.event), CompactMutation) or not isinstance(mutation.target, CompactLexicalBindingTargetABC): raise ValueError('Binding proof requires a lexical mutation operation')
        self._require_storage_operation(operation)
    def _require_storage_operation(self, operation: SourceFlowOperation) -> None:
        if not isinstance((mutation := operation.event), CompactMutation): raise ValueError('Storage proof requires an actual mutation')
        if self.source_operation((context := self.context_for_owner(operation.owner)), mutation) is not operation: raise ValueError('Storage proof requires the original source operation')
        if operation in self._closed_storage_operations: return
        mutation.resolve(self, context)
        self._closed_storage_operations.add(operation)
    def _binding_mutation_resolution(self, context: CompactFlowContext, mutation: CompactMutation, name: str) -> None:
        if isinstance((namespace := self.required_prefix(context, mutation.position).endpoint.frame.binding_namespace(context, name)), OpenCapturedReference): namespace.require_closed()
        previous = namespace.require_slot_release(self.kernel, name, context, mutation.position)
        mutation.kind.binding_operation.require_previous_binding(previous is not None)
    def _attribute_mutation_resolution(self, context: CompactFlowContext, mutation: CompactMutation[CompactAttributeTarget]) -> None:
        mutation.kind.binding_operation.require_plain_store()
        self.kernel._read_use(mutation.target.receiver_use, context, frozenset()).require_attribute_write(self.kernel, mutation.target.attribute_name, context, mutation.position)
    def _item_mutation_resolution(self, context: CompactFlowContext, mutation: CompactMutation[CompactItemTarget]) -> None:
        if not isinstance(mutation, CompactEvaluatedAssignment): raise ValueError('Source item store requires an actual evaluated item assignment')
        self.kernel.assignment_value(context, mutation).require_closed()
        self.kernel._read_use(mutation.target.receiver_use, context, frozenset()).require_item_write(self.kernel, self.kernel._read_use(mutation.target.index_use, context, frozenset()).require_dictionary_key(), context, mutation.position)
    def _receiver_mutation_resolution(self, context: CompactFlowContext, mutation: CompactMutation, receiver_use: CompactValueUse) -> None: raise ValueError('Source receiver storage protocol remains unproved')
    # Proofs this execution has memoised so far: its own working state, not
    # part of what identifies it, so its repr leaves them out.
    _class_entries: dict[ast.ClassDef, SourceClassBodyEntryABC] = field(default_factory=dict, init=False, repr=False)
    _pending: set[tuple[int, CompactFlowPosition | None]] = field(default_factory=set, init=False, repr=False)
    _admissions: dict[tuple[int, CompactFlowPosition | None], AdmittedExecutionPrefixABC | OpenCapturedReference] = field(default_factory=dict, init=False, repr=False)
    _closed_intervals: set[SingleFlowPrefix] = field(default_factory=set, init=False, repr=False)
    def require_discard(self, node: ast.Expr) -> None:
        if len((operations := tuple((operation for operation in self.source.operations_by_node.get(node, ()) if isinstance(operation.event, CompactEvaluatedResult))))) != 1:
            raise ValueError('Discard has no unique original evaluated result')
        operation = operations[0]
        context = self.context_for_owner(operation.owner)
        result = cast(CompactEvaluatedResult, operation.event)
        self.source_operation(context, result)
        value_use = result.destination.use.require_discarded_value(result.value_use)
        prefix = self.required_prefix(context, result.position)
        try: LiteralExpressionEffects(node.value).require_closed()
        except (ValueError, TypeError, SyntaxError):
            value = self.kernel._read_use(value_use, context, frozenset())
            value.require_closed()
            value.require_release_in(prefix.endpoint.frame)
    def require_call(self, node: ast.Call) -> None:
        context, call = self.source_call(node)
        self.required_prefix(context, call.position)
        self.call_authority(context, call).require_closed()
    def call_result(self, context: CompactFlowContext, call: CompactFunctionCall) -> CapturedReferenceResolution:
        self.call_site(context, call)
        try:
            self.required_prefix(context, call.position)
            authority = self.call_authority(context, call)
            authority.require_closed()
            return authority.captured_result
        except ValueError as error: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS, cause=error)
    def source_call(self, node: ast.Call) -> tuple[CompactFlowContext, CompactFunctionCall]:
        if len((operations := tuple((operation for operation in self.source.operations_by_node.get(node, ()) if isinstance(operation.event, CompactFunctionCall))))) != 1:
            raise ValueError('Call operand has no unique original invocation')
        if self.call_site((context := self.context_for_owner((operation := operations[0]).owner)), (call := cast(CompactFunctionCall, operation.event))) is not node:
            raise ValueError('Call operand is not the original source node')
        return (context, call)
    def call_site(self, context: CompactFlowContext, call: CompactFunctionCall) -> ast.Call:
        if not isinstance((operation := self.source_operation(context, call)).node, ast.Call) or not any((candidate is call for candidate in context.flow.calls)):
            raise ValueError('Call has no original canonical invocation')
        return operation.node
    @cached_property
    def effects(self) -> SourceExecutionEffectEvidence: return SourceExecutionEffectEvidence.from_source(self.module.module)
    @cached_property
    def kernel(self) -> SourceExecutionKernel: return SourceExecutionKernel(self.initial, self)
    @cached_property
    def _empty_dictionary_creations(self) -> dict[SourceFlowOperation, SourceEmptyDictionaryCapture]: return {}
    def empty_dictionary_creation(self, read: CompactFlowValue) -> SourceEmptyDictionaryCapture:
        if (operation := self.source.value_operation(read)) not in self._empty_dictionary_creations: self._empty_dictionary_creations[operation] = SourceEmptyDictionaryCapture(self, operation)
        return self._empty_dictionary_creations[operation]
    def class_entry(self, node: ast.ClassDef) -> SourceClassBodyEntryABC:
        if node not in self._class_entries: self._class_entries[node] = SourceClassBodyEntryABC.for_definition(self, node)
        return self._class_entries[node]
    def require_terminal_evaluation(self, evaluation: SourceFlowEvaluation) -> AdmittedExecutionPrefixABC:
        if not any((original is evaluation for original in self.source.evaluation_bounds_by_node.get(evaluation.node, ()))): raise ValueError('Completion requires its original source evaluation')
        context = self.context_for_owner(evaluation.owner)
        prefix = self.required_prefix(context, None)
        self.require_empty_interval(SingleFlowPrefix(context, prefix.endpoint.frame, None, evaluation.exit))
        return prefix
    def required_prefix(self, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        if isinstance((result := self.admit(context, position)), OpenCapturedReference): result.require_closed()
        return result
    def admit(self, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC | OpenCapturedReference:
        if self.source.compact.flow_contexts_by_identity.get(id(context)) is not context: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS)
        if (key := (id(context), position)) in self._admissions: return self._admissions[key]
        if key in self._pending: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS)
        self._pending.add(key)
        try:
            prefix = self._prefix(context, position)
            for interval in prefix.intervals: interval.capture_kernel(self.kernel).effects.require_interval_effects(interval)
            prefix.require_admitted(self.initial)
            result = prefix
        except ValueError as error: result = OpenCapturedReference(CapturedReferenceViolation.UNPROVED_EFFECTS, cause=error)
        finally: self._pending.remove(key)
        self._admissions[key] = result
        return result
    def _prefix(self, context: CompactFlowContext, position: CompactFlowPosition | None) -> AdmittedExecutionPrefixABC:
        entries = []
        for event in context.flow.mutations:
            if not (isinstance(event.target, CompactDefinitionTarget) and isinstance(event.target.owner, CompactClassDeclaration) and (position is None or event.position.dominates(position))): continue
            if event.position.branch_path or event.position.evaluation_path: raise ValueError('Conditional or repeated source class activation remains unproved')
            entries.append(self.class_entry(self.source_operation(context, event).node))
        completed = tuple(entries)
        for entry in completed: _ = entry.completed
        prefix = context.flow.owner.resolve_frame(self, context, position)
        if completed:
            entry = completed[-1]
            prefix = SequentialExecutionPrefix((entry.completion_prefix, CapturedFlowPrefix(context, prefix.endpoint.frame, position, entry.definition.target.header_position, kernel=self.kernel)))
        return prefix
    def require_interval_effects(self, interval: SingleFlowPrefix) -> None:
        self.kernel.require_interval_frame(interval)
        if interval in self._closed_intervals: return
        for occurrence in self.effects.occurrences(self.source, interval): occurrence.require_closed(self)
        self._closed_intervals.add(interval)
    def require_namespace_write(self, node: ast.Attribute) -> None:
        if not isinstance(cast(CompactMutation, (operation := self.source.mutation_operation(node)).event).target, CompactAttributeTarget): raise ValueError('Source attribute write requires an actual attribute target')
        self._require_storage_operation(operation)
    def require_item_write(self, node: ast.Subscript | ast.AnnAssign) -> None:
        if not isinstance(cast(CompactMutation, (operation := self.source.mutation_operation(node)).event).target, CompactItemTarget): raise ValueError('Source item store requires an actual evaluated item assignment')
        self._require_storage_operation(operation)
    def require_class_creation(self, node: ast.ClassDef) -> None: self.class_entry(node).require_installed_result()
    def require_binding_write(self, node: ast.AST) -> None:
        if not (operations := tuple((site for site in self.source.operations_by_node.get(node, ()) if isinstance(site.event, CompactMutation) and isinstance(site.event.target, CompactLexicalBindingTargetABC)))):
            raise ValueError('Source binding has no actual lexical mutation')
        for operation in operations: self._require_binding_operation(operation)
    def require_import(self, node: ast.Import | ast.ImportFrom) -> None:
        if not (operations := tuple((site for site in self.source.operations_by_node.get(node, ()) if isinstance(site.event, CompactMutation) and isinstance(site.event.target, CompactImportTarget)))):
            raise ValueError('Source import has no actual import binding operation')
        for operation in operations: self.require_import_operation(operation)
    def require_return(self, node: ast.Return) -> None:
        if (result := cast(CompactEvaluatedResult, (operation := self.source.node_operation(node, CompactEvaluatedResult)).event)).destination.use is not CompactValueDestinationKind.RETURNED:
            raise ValueError('Return requires its original value destination')
        if result.value_use is None: return
        self.kernel._read_use(result.value_use, self.context_for_owner(operation.owner), frozenset()).require_closed()

@dataclass(frozen=True, eq=False)
class SourceFunctionEntry(
    NamespaceCreationEvidenceABC,
    RecordedNamespace,
    SourceExecutionEntryABC,
):
    activation: SourceFunctionActivationABC
    def require_class_argument_transport(self, creation: SourceClassEntry, argument: SourceCreatedClassCapture, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None: self.activation.require_class_argument_transport(creation, argument, kernel, prefix)
    # Body observations belong to the defining source, not the caller module.
    # The caller still owns argument capture and the native admission island.
    source = AliasProperty[SourceProductFlowProjection]("activation.callee.execution.source")
    initial = AliasProperty[InitialNativeIsland]('activation.environment.kernel.initial')
    context = AliasProperty[CompactFlowContext]("activation.callee.context")
    @property
    def creator_frame(self) -> InitialNativeFrame:
        prefix = self.activation.callee.native_frame_prefix
        prefix.require_admitted(self.initial)
        return prefix.endpoint.frame
    globals = AliasProperty[NamespaceEvidenceABC | OpenCapturedReference]('creator_frame.globals')
    builtins = AliasProperty[NamespaceEvidenceABC | OpenCapturedReference]('creator_frame.builtins')
    @cached_property
    def initial_entries(self) -> Mapping[NativeDictionaryKey, CapturedReferenceResolution]: return self.activation.initial_entries
    @cached_property
    def frame(self) -> InitialNativeFrame:
        _ = self.initial_entries
        return InitialNativeFrame(self, self.globals, self.builtins)
    def prefix(self, position: CompactFlowPosition | None, kernel: CapturedReferenceKernel) -> AdmittedExecutionPrefixABC:
        self.require_admitted(kernel.initial)
        return self.activation.callee_prefix(CapturedFlowPrefix(self.context, self.frame, position, kernel=kernel))
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if initial is not self.initial: raise ValueError("Source function belongs to a foreign native admission")
        self.activation.require_canonical_activation()
    def require_external_noninterference(self, prefix: AdmittedExecutionPrefixABC) -> None: self.activation.callee.execution.entry.require_external_noninterference(prefix)
    def require_native_behavior(self, authority: SourceActivationAuthorityABC) -> None: self.activation.callee.execution.entry.require_native_behavior(authority)
    def require_operation_completion(self, authority: SourceActivationAuthorityABC) -> None: self.activation.callee.execution.entry.require_operation_completion(authority)
    def require_definition_available(self, authority: SourceActivationAuthorityABC, value: SourceDefinitionAvailabilityABC, prefix: AdmittedExecutionPrefixABC) -> None: self.activation.callee.execution.entry.require_definition_available(authority, value, prefix)
    def require_protocol_behavior(self, authority: SourceActivationAuthorityABC, protocol: type[NativeDeclarationFamily]) -> None: self.activation.callee.execution.entry.require_protocol_behavior(authority, protocol)
    def require_import_namespace(self, authority: SourceActivationAuthorityABC, request: NativeImportValue, cut: NativeCaptureSite) -> NamespaceEvidenceABC: return self.activation.callee.execution.entry.require_import_namespace(authority, request, cut)
    def require_import_registration(self, authority: SourceActivationAuthorityABC, cut: NativeCaptureSite) -> NamespaceEvidenceABC: return self.activation.callee.execution.entry.require_import_registration(authority, cut)
    def require_import_member(self, authority: SourceActivationAuthorityABC) -> CapturedReferenceResolution: return self.activation.callee.execution.entry.require_import_member(authority)
    def resolve_import_member(self, authority: SourceActivationAuthorityABC, native: CapturedReferenceResolution) -> CapturedReferenceResolution: return self.activation.callee.execution.entry.resolve_import_member(authority, native)
    def require_import_cleanup_registration(self, authority: SourceMemberImportAuthorityABC, prefix: AdmittedExecutionPrefixABC, cut: NativeCaptureSite) -> None: self.activation.callee.execution.entry.require_import_cleanup_registration(authority, prefix, cut)
    def require_native_creator(self, execution: ExactNativeFunctionExecution) -> None:
        self.require_admitted(self.initial)
        if execution is not self.activation.callee.native_execution: raise ValueError("Native creator belongs to a different function body")
    def _member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None: return self.initial_entries.get(key)

@dataclass(eq=False)
class ActivationLocalEffectResolver(CompactMutationResolverABC[ContextualMutation, None]):
    entry: SourceExecutionEntryABC
    def require_retained(self, prefix: AdmittedExecutionPrefixABC) -> None:
        for occurrence in prefix.mutation_occurrences():
            if occurrence.source.context is self.entry.context and occurrence.source.frame.locals is self.entry:
                occurrence.source.require_definite(occurrence.mutation)
                occurrence.mutation.resolve(self, occurrence)
    def _binding_mutation_resolution(self, context: ContextualMutation, mutation: CompactMutation, name: str) -> None:
        if context.source.frame.binding_namespace(context.source.context, name) is not self.entry: raise ValueError('External function effect transport remains unproved')
    def _receiver_mutation_resolution(self, context: ContextualMutation, mutation: CompactMutation, receiver_use: CompactValueUse) -> None: raise ValueError('Receiver effect transport remains unproved')

@dataclass(eq=False)
class SourceFunctionExecution(SourceExecutionABC, CompactBranchPredicateResolverABC):
    entry: SourceFunctionEntry
    @cached_property
    def initial_contents(self) -> CapturedEntryContents: return CapturedEntryContents(self.kernel, self.entry)
    fast_local_bindings = AliasProperty[tuple[NativeBindingTransfer, ...]]('entry.activation.entry_continuation.bindings')
    @cached_property
    def completed_return(self) -> SourceFunctionReturn:
        if not isinstance((completion := SourceCompletionResolver(self).completed_body(self.entry.context)), SourceFunctionReturn): raise ValueError('Function body has no unique proved return')
        return completion
    @cached_property
    def completion_prefix(self) -> AdmittedExecutionPrefixABC: return self.require_terminal_evaluation(self.completed_return.completion_evaluation)
    @cached_property
    def completed_result(self) -> CapturedReferenceResolution: return self.completed_return.result(self.completion_prefix)
    @cached_property
    def completed_locals(self) -> NamespaceMemberInventory: return NamespaceMemberInventory(self.kernel, self.entry, self.completion_prefix)
    def require_frame_cleanup(self) -> None:
        returned = self.completed_result
        returned.require_closed()
        for name in self.completed_locals.names:
            value = self.completed_locals.require_member(name)
            value.require_closed()
            if value is returned or value.proves_same_object(returned): continue
            value.require_release_in(self.entry.frame)
    def proves_boolean(self, predicate_use: CompactCallableReferenceUse, expected: bool) -> bool:
        if (binding := self.entry.context.flow.initial_parameter_binding_for_predicate(predicate_use)) is None or binding.parameter.name not in self.entry.initial_entries: return False
        value = self.entry.initial_entries[binding.parameter.name]
        try: value.require_constant_contents(expected)
        except ValueError: return False
        return True
    def require_returned_parameter_identity(self, parameter_name: str) -> CapturedReferenceResolution:
        self.entry.require_admitted(self.initial)
        self.entry.activation.callee.native_execution.mode.require_immediate_activation()
        if parameter_name not in self.entry.initial_entries: raise ValueError('Returned parameter is absent from this activation')
        if self.entry.context.flow.require_returned_parameter_binding(parameter_name, self).parameter.name != parameter_name: raise ValueError('Returned parameter differs from this activation')
        return self.entry.initial_entries[parameter_name]
    def require_closed(self) -> None:
        _ = self.entry.frame
        _ = self.entry.activation.entry_continuation
        _ = self.completed_result
        ActivationLocalEffectResolver(self.entry).require_retained(self.completion_prefix)
        self.require_frame_cleanup()
    def resolve_fast_local_store(self, binding: NativeBindingTransfer) -> tuple[str, CapturedReferenceResolution]:
        resolver = SourceCompletionResolver(self)
        matches = [completion for mutation in self.entry.context.flow.mutations if isinstance((completion := resolver.resolve(mutation)), SourceAssignmentStore) and completion.production.binding is binding]
        if len(matches) != 1: raise ValueError('Native fast-local store has no unique source assignment owner')
        return matches[0]._fast_local_store_resolution(binding)
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self.completed_result
    def __post_init__(self) -> None:
        if not isinstance(self.entry, SourceFunctionEntry): raise TypeError('Function execution requires an actual function entry')

@dataclass(frozen=True, eq=False)
class SourceModuleCompletion(SourceNativeFrameResolver):
    execution: SourceModuleExecution
    native_frame_context = AliasProperty[CompactFlowContext]('execution.entry.context')
    @cached_property
    def native_frame_prefix(self) -> AdmittedExecutionPrefixABC: return self.execution.required_prefix(self.native_frame_context, None)
    @cached_property
    def source_completion(self) -> SourceCompletedReturnABC:
        if (completion := SourceCompletionResolver(self.execution).completed_body(self.native_frame_context)) is None: raise ValueError('Event-free module completion needs its native entry return')
        return completion
    @cached_property
    def receipt(self) -> NativeReturn:
        if self.execution.require_terminal_evaluation((completion := self.source_completion).completion_evaluation) is not (prefix := self.native_frame_prefix):
            raise ValueError('Module completion has a different original source cut')
        receipt = completion.return_continuation(prefix)
        receipt.frame.resolve(self)
        if not isinstance(receipt.value, NativeConstantContentsABC): raise ValueError('Module completion has no proven native terminal value')
        receipt.value.require_constant_contents(None)
        return receipt
    def require_closed(self) -> None: _ = self.receipt
    def member(self, name: str) -> CapturedReferenceResolution:
        self.require_closed()
        if (value := self.execution.kernel._namespace_resolution(self.execution.entry, name, self.native_frame_prefix, frozenset())) is None: raise ValueError('Completed module has no stored member')
        value.require_closed()
        return value

@dataclass(frozen=True)
class DeclaredSourceModuleImportResult(DeclaredOperationCompletion):
    request: NativeImportValue
    completion: SourceModuleCompletion
    validity_cut: NativeCaptureSite
    def require_import_namespace(self, authority: SourceActivationAuthorityABC, request: NativeImportValue, cut: NativeCaptureSite) -> NamespaceEvidenceABC:
        authority.require_original_operation()
        if authority.operation is not self.operation: raise ValueError('Import result condition belongs to another operation')
        if not isinstance((event := self.operation.event), CompactMutation) or not isinstance(event.target, CompactImportTarget): raise ValueError('Import result condition requires an original import')
        if request is not self.request: raise ValueError('Import result condition belongs to another native request')
        if cut.frame is not self.validity_cut.frame or cut.instruction_offset != self.validity_cut.instruction_offset or cut.instruction_offset != request.instruction_offset:
            raise ValueError('Import result condition has a different native validity cut')
        if self.completion.execution.initial is not authority.environment.kernel.initial: raise ValueError('Import result condition belongs to another native island')
        self.completion.require_closed()
        return self.completion.execution.entry

DeclaredSourceModuleImportBehavior = declare_record('DeclaredSourceModuleImportBehavior', _bases=(DeclaredSourceModuleImportResult, DeclaredNativeOperationBehavior))
SourceDefinitionUseInventory = declare_record('SourceDefinitionUseInventory', [('execution', 'SourceExecutionABC'), ('prefix', 'AdmittedExecutionPrefixABC'), ('continuation', 'NativeReturn')], _bases=(SourceNativeOperandInventoryABC, SourceNativeFrameResolver), namespace={'source_completion_prefix': AliasProperty[AdmittedExecutionPrefixABC]('prefix'), 'native_frame_prefix': AliasProperty[AdmittedExecutionPrefixABC]('prefix'), 'native_frame_context': AliasProperty[CompactFlowContext]('source_completion_prefix.endpoint.context'), '_require_native_production': lambda self, value: (self.continuation.require_value(value), None)[1]})

@dataclass(frozen=True)
class DeclaredImportedDefinitionUse(DeclaredOperationCondition):
    import_operation: SourceFlowOperation
    continuation: NativeReturn
    invocation: NativeCallValue
    def require_definition_available(self, authority: SourceActivationAuthorityABC, value: SourceDefinitionAvailabilityABC, prefix: AdmittedExecutionPrefixABC) -> None:
        if not isinstance(authority, CallAuthority) or not isinstance(value, SourceDefinitionResultABC): raise TypeError('Imported definition use requires its original source call')
        if not isinstance((execution := authority.environment), SourceExecutionABC): raise TypeError('Imported definition use requires its source execution')
        authority.require_original_operation()
        if authority.operation is not self.operation or authority.prefix is not prefix: raise ValueError('Imported definition use belongs to another original cut')
        event = self.import_operation.event
        if execution.source.event_operation(event) is not self.import_operation or not isinstance(event, CompactMutation): raise ValueError('Definition retention requires its original import operation')
        if not isinstance((imported := SourceCompletionResolver(execution).resolve(event)), SourceMemberImportStore): raise ValueError('Definition retention requires a member import')
        execution.require_import_operation(imported.operation)
        installed = imported.require_native_installation(prefix)
        imported.native_completion_offset(prefix)
        if imported.production.require_return() is not self.continuation: raise ValueError('Definition use belongs to another native continuation')
        self.continuation.require_value(self.invocation)
        if self.invocation.source_span != SourceByteSpan.require_node(authority.node) or self.invocation.instruction_offset <= installed.instruction_offset:
            raise ValueError('Definition use has a different original native invocation')
        inventory = SourceDefinitionUseInventory(execution, prefix, self.continuation)
        self.continuation.frame.resolve(inventory)
        if not SourceNativeOperandJoin(inventory, execution.source.reference_reads_by_node[authority.node.func]).require_join(self.invocation.callee).proves_same_object(value) or not execution.entry.require_import_member(imported).proves_same_object(value):
            raise ValueError('Retained definition differs from its imported callable')

@dataclass(frozen=True)
class DeclaredSourceModuleImportMemberBehavior(DeclaredSourceModuleImportResult, DeclaredNativeOperationBehavior):
    continuation: NativeReturn
    def resolve_import_member(self, authority: SourceActivationAuthorityABC, native: CapturedReferenceResolution) -> CapturedReferenceResolution:
        if not isinstance(authority, SourceMemberImportStore): raise ValueError('Member capture requires its original member import')
        authority.require_declared_effects()
        return self.require_import_member(authority)
    def require_import_member(self, authority: SourceActivationAuthorityABC) -> CapturedReferenceResolution:
        if not isinstance(authority, SourceMemberImportStore): raise ValueError('Import member read requires its original member store')
        authority.require_native_importer()
        store = authority.production
        member = authority.require_original_member(store)
        request = authority.require_original_request(store)
        self.require_import_namespace(authority, request, NativeCaptureSite(store.frame, request.instruction_offset))
        if member.instruction_offset <= request.instruction_offset: raise ValueError('Import member read must follow its original module request')
        return self.completion.member(member.name)
    def require_import_cleanup_registration(self, authority: SourceMemberImportAuthorityABC, prefix: AdmittedExecutionPrefixABC, cut: NativeCaptureSite) -> None: self.require_import_registration(authority, cut)
    def require_import_registration(self, authority: SourceActivationAuthorityABC, cut: NativeCaptureSite) -> NamespaceEvidenceABC:
        if not isinstance(authority, SourceImportStoreABC): raise ValueError('Import registration requires its original import store')
        authority.require_native_importer()
        store = authority.production
        request = authority.require_original_request(store)
        namespace = self.require_import_namespace(authority, request, NativeCaptureSite(store.frame, request.instruction_offset))
        if (continuation := store.require_return()) is not self.continuation: raise ValueError('Import registration belongs to another native continuation')
        if cut.frame is not continuation.frame or cut.instruction_offset < request.instruction_offset or cut.instruction_offset > continuation.instruction_offset:
            raise ValueError('Import registration cut is outside its native interval')
        if not (cut.instruction_offset == continuation.instruction_offset or any((value.instruction_offset == cut.instruction_offset for value in continuation.values)) or any((binding.instruction_offset == cut.instruction_offset for binding in continuation.stores))):
            raise ValueError('Import registration cut has no original native instruction')
        return namespace

@dataclass(eq=False)
class SourceModuleExecution(SourceExecutionABC):
    entry: SourceModuleEntryPremise
    @cached_property
    def completion(self) -> SourceModuleCompletion: return SourceModuleCompletion(self)
    @cached_property
    def initial_contents(self) -> SourceModuleEntryContents: return SourceModuleEntryContents(self)
    @classmethod
    def from_source(cls, source: SourceProductFlowProjection) -> SourceModuleExecution: return cls(ImportedSourceModuleEntryPremise.from_source(source))
    def __post_init__(self) -> None:
        if not isinstance(self.entry, SourceModuleEntryPremise): raise TypeError('Source execution requires an actual source entry premise')
    @classmethod
    def from_module(cls, module: ParsedModule) -> SourceModuleExecution: return cls.from_source(source_product_flow_projection(module))
