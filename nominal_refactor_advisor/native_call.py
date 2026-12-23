from __future__ import annotations
import ast
import builtins
import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import CodeType, FunctionType
from typing import ClassVar, Self, TYPE_CHECKING, cast
from nominal_refactor_advisor.ast_field_decoders import TYPE_PARAMETERS, declared_annotations, variadic_parameters
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.captured_reference import AdmittedExecutionPrefixABC, CapturedReferenceKernel, CapturedReferenceResolution, CapturedReferenceViolation, CreatedNamespaceDictionary, InitialNativeIsland, NamespaceContentsABC, NamespaceEvidenceABC, NamespaceMemberInventory, NativeTypeCapture, OpaqueCapturedObjectOperations, OpenCapturedReference, CompletedSourceOperation
from nominal_refactor_advisor.call_binding import CompactCallArgument, CompactCallBinding, CompactFunctionParameter, CompactFunctionSignature
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.lexical_bindings import FunctionParameterSource
from nominal_refactor_advisor.native_compilation import CPythonCreationBackend, NativeCreationBackend, NativePythonCompilation
from nominal_refactor_advisor.native_declarations import DataclassRuntimeDeclaration, NativeConstantContentsABC, NativeDeclaration, NativeDeclarationFamily, NativeParameterDefault, NativeDictionaryKey
from nominal_refactor_advisor.product_flow import CompactBranchPredicateResolverABC, CompactCallableReferenceUse, CompactFlowContext, CompactFlowPosition, CompactFunctionFlow, CompactFunctionCall, CompactFunctionDeclaration, compact_function_flow_projection, CompactValueUse, SourceFlowOperation
from nominal_refactor_advisor.scan_cache import ScanCache

if TYPE_CHECKING:
    from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
    from nominal_refactor_advisor.source_execution import SourceDefinitionDecoratorApplicationABC

@dataclass(frozen=True, eq=False)
class CallAuthority(CompletedSourceOperation):
    node = AliasProperty[ast.Call]('operation.node')
    call = AliasProperty[CompactFunctionCall]('operation.event')
    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]: raise ValueError('Original invocation has no proved signature binding')
    def initializer_signature_projection(self) -> None: raise ValueError('Class-call target is not uniquely selected')
    def require_inert_native_binding(self, declaration: NativeDeclaration) -> None:
        if any((argument.is_unpacked for argument in (*self.call.arguments.positional, *self.call.arguments.keywords))): raise ValueError('Native argument expansion remains unproved')
        try: declaration.declaration(*(None for argument in self.call.arguments.positional), **{keyword.name: None for keyword in self.call.arguments.keywords})
        except TypeError as error: raise ValueError('Native argument binding rejected') from error
    @classmethod
    def for_call(cls, environment: NativeReferenceEnvironment, context: CompactFlowContext, call: CompactFunctionCall) -> Self: return cls(environment, environment.source_operation(context, call))
    @cached_property
    def callee(self) -> CapturedReferenceResolution: return self.environment.kernel._read_use(self.call.target_use, self.context, frozenset())
    def require_operation_kind(self) -> None:
        if not isinstance(self.operation.node, ast.Call) or not isinstance(self.operation.event, CompactFunctionCall): raise TypeError('Call requires an actual invocation operation')
        if not any((call is self.call for call in self.context.flow.calls)): raise ValueError('Call is absent from its actual flow')

class SignatureCallAuthorityABC(CallAuthority):
    @property
    @abstractmethod
    def signature(self) -> CompactFunctionSignature: raise NotImplementedError
    @property
    @abstractmethod
    def source_signature_declarations(self) -> tuple[CompactFunctionDeclaration, ...]: raise NotImplementedError
    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]:
        _ = self.bound_arguments
        return self.source_signature_declarations
    @property
    def bound_arguments(self) -> CompactCallBinding[CompactValueUse]:
        self.require_original_operation()
        if not (binding := self.signature.bind(self.call.arguments.positional, self.call.arguments.keywords)).is_exact: raise ValueError(f'Argument binding rejected: {binding.violation}')
        for value in self.call.arguments.values: self.environment.kernel._read_use(value, self.context, frozenset()).require_closed()
        return binding

@dataclass(frozen=True, eq=False)
class NativeCallAuthority(SignatureCallAuthorityABC, NativeDeclarationFamily):
    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]:
        self.require_original_operation()
        self.require_closed()
        return self.source_signature_declarations
    source_signature_declarations = ConstantProperty(())
    @property
    def python_source(self) -> NativePythonFunctionSource: return NativePythonFunctionSource.from_function(self.declaration.declaration)
    signature = AliasProperty[CompactFunctionSignature]('python_source.signature')
    python_defaults = AliasProperty[tuple[NativeParameterDefault, ...]]('python_source.defaults')
    python_definition = AliasProperty[ast.FunctionDef | ast.AsyncFunctionDef]('python_source.definition')
    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.declaration
    @cached_property
    def declaration(self) -> NativeDeclaration: return self.callee.require_native(self.native_declarations)
    @classmethod
    def for_call(cls, environment: NativeReferenceEnvironment, context: CompactFlowContext, call: CompactFunctionCall) -> NativeCallAuthority: return cls.select_from_capture(environment.kernel._read_use(call.target_use, context, frozenset()))(environment, environment.source_operation(context, call))

class DefaultObjectConstruction(CallAuthority):
    native_constructor = NativeDeclaration(object)
    allocation_hooks = (NativeDeclaration(native_constructor.declaration.__new__),)
    construction_hooks = (*allocation_hooks, NativeDeclaration(native_constructor.declaration.__init__))
    installation_hooks = (NativeDeclaration(property.__set_name__),)
    @abstractmethod
    def require_instance_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None: raise NotImplementedError
    def require_closed(self) -> None:
        self.require_instance_hooks(self.construction_hooks)
        self.require_inert_native_binding(self.native_constructor)
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self
    def require_class_installation(self) -> None:
        self.require_closed()
        self.require_instance_hooks(self.installation_hooks)

@dataclass(frozen=True, eq=False)
class NativePythonFunctionSource:
    function: FunctionType
    compilation: NativePythonCompilation
    @property
    def flow(self) -> CompactFunctionFlow:
        if (declaration := (flow := self._flow).owner.declaration) is None or declaration.source_span != self.compilation.function_source_span(self.function):
            raise ValueError('Native function body changed after source-flow capture')
        return flow
    @property
    def signature(self) -> CompactFunctionSignature: return CompactFunctionSignature.from_arguments(self.definition.args).with_default_names(frozenset((default.parameter_name for default in self.defaults)))
    @property
    def defaults(self) -> tuple[NativeParameterDefault, ...]:
        _ = self.definition
        return NativeParameterDefault.from_function(self.function)
    @classmethod
    def from_function(cls, function: FunctionType) -> NativePythonFunctionSource:
        if type(function) is not FunctionType: raise ValueError('Native source flow requires an exact Python function')
        return cls._from_current_function(function, NativePythonCompilation.from_function(function), NativeCreationBackend.current().code_contents(function.__code__))
    @staticmethod
    @ScanCache.cached
    def _from_current_function(function: FunctionType, compilation: NativePythonCompilation, code_contents: tuple[bytes, tuple[int, ...]]) -> NativePythonFunctionSource:
        if NativeCreationBackend.current().code_contents(function.__code__) != code_contents: raise ValueError('Native function code changed during source capture')
        _ = compilation.function_source_span(function)
        return NativePythonFunctionSource(function, compilation)
    @property
    def definition(self) -> ast.FunctionDef | ast.AsyncFunctionDef: return self.compilation.function_definition(self.function)
    @cached_property
    def _flow(self) -> CompactFunctionFlow: return compact_function_flow_projection(SourceModule.from_source_path(Path(self.compilation.file_path), self.compilation.source).parse(), self.compilation.function_source_span(self.function))

@dataclass(frozen=True)
class NativeReturnedClosureFactorySource:
    source: NativePythonFunctionSource
    function = AliasProperty[FunctionType]('source.function')
    @property
    def definition(self) -> ast.FunctionDef:
        if not isinstance((definition := self.source.definition), ast.FunctionDef): raise ValueError('Native closure factory requires a synchronous function')
        return definition
    @classmethod
    def from_function(cls, function: FunctionType) -> NativeReturnedClosureFactorySource:
        result = cls(NativePythonFunctionSource.from_function(function))
        _ = result.definition
        return result
    @property
    def body(self) -> tuple[ast.stmt, ...]:
        if (statements := tuple(self.definition.body)) and isinstance(statements[0], ast.Expr) and isinstance(statements[0].value, ast.Constant) and (type(statements[0].value.value) is str): statements = statements[1:]
        return statements
    @property
    def closure_definition(self) -> ast.FunctionDef:
        if len(self.body) != 3 or not isinstance(self.body[0], ast.FunctionDef): raise ValueError('Native factory has no unique returned closure declaration')
        if (closure := self.body[0]).decorator_list or closure.args.defaults or any((default is not None for default in closure.args.kw_defaults)) or declared_annotations(closure) or any((bool(declared_annotations(argument)) for argument in (*closure.args.posonlyargs, *closure.args.args, *closure.args.kwonlyargs))) or variadic_parameters(closure.args) or TYPE_PARAMETERS.names(closure):
            raise ValueError('Returned closure creation has executable header inputs')
        return closure
    @property
    def selected_parameter_name(self) -> str:
        if not isinstance((branch := self.body[1]), ast.If) or branch.orelse or len(branch.body) != 1 or (not isinstance(branch.body[0], ast.Return)) or (not isinstance(branch.body[0].value, ast.Name)) or (branch.body[0].value.id != self.closure_definition.name) or (not isinstance(branch.test, ast.Compare)) or (not isinstance(branch.test.left, ast.Name)) or (len(branch.test.ops) != 1) or (not isinstance(branch.test.ops[0], ast.Is)) or (len(branch.test.comparators) != 1) or (not CompactValueExpression.project(branch.test.comparators[0]).value_is_none_literal):
            raise ValueError('Native factory has no inert None-selected return branch')
        return branch.test.left.id
    @property
    def closure_code(self) -> CodeType:
        closure = self.closure_definition
        if len((candidates := tuple((constant for constant in self.function.__code__.co_consts if isinstance(constant, CodeType) and constant.co_name == closure.name and (constant.co_firstlineno == closure.lineno))))) != 1:
            raise ValueError('Returned closure has no unique native code declaration')
        return candidates[0]
    def require_returned_closure(self, parameter_name: str) -> None:
        with ScanCache.scope():
            if parameter_name != self.selected_parameter_name: raise ValueError('Native factory selector differs from its declaration')
            closure = self.closure_definition
            if not isinstance((fallback := self.body[2]), ast.Return) or not isinstance(fallback.value, ast.Call) or fallback.value.keywords or (len(fallback.value.args) != 1) or (not isinstance(fallback.value.func, ast.Name)) or (fallback.value.func.id != closure.name) or (not isinstance(fallback.value.args[0], ast.Name)) or (fallback.value.args[0].id != parameter_name):
                raise ValueError('Native factory fallback differs from its closure protocol')
            parameter_names = frozenset((parameter.argument.arg for parameter in FunctionParameterSource.from_arguments(self.definition.args)))
            retained_parameter_names = parameter_names - {parameter_name}
            if frozenset((code := self.function.__code__).co_cellvars) != retained_parameter_names or frozenset(self.closure_code.co_freevars) != retained_parameter_names or frozenset(code.co_varnames) != parameter_names | {closure.name}:
                raise ValueError('Returned closure does not retain the factory parameters')

@dataclass(frozen=True, eq=False)
class NativeDataclassDefinitionApplication(CompactBranchPredicateResolverABC):
    application: SourceDefinitionDecoratorApplicationABC
    factory: NativeDataclassFactoryCall | None = None
    factory_declaration: ClassVar[NativeDeclaration] = DataclassRuntimeDeclaration.DATACLASS.native_declaration
    processor_declaration: ClassVar[NativeDeclaration] = NativeDeclaration(dataclasses._process_class)
    @classmethod
    def for_application(cls, application: SourceDefinitionDecoratorApplicationABC, callee: CapturedReferenceResolution) -> NativeDataclassDefinitionApplication:
        callee.require_native((cls.factory_declaration,))
        return cls(application)
    def attribute_namespace(self, initial: InitialNativeIsland, attribute: str) -> NamespaceEvidenceABC | OpenCapturedReference: return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS)
    @cached_property
    def factory_source(self) -> NativeReturnedClosureFactorySource: return NativeReturnedClosureFactorySource.from_function(cast(FunctionType, self.factory_declaration.declaration))
    @cached_property
    def processor_source(self) -> NativePythonFunctionSource: return NativePythonFunctionSource.from_function(cast(FunctionType, self.processor_declaration.declaration))
    @property
    def factory_parameters(self) -> tuple[CompactFunctionParameter, ...]: return CompactFunctionSignature.from_arguments(self.factory_source.definition.args).parameters
    @property
    def processor_parameters(self) -> tuple[CompactFunctionParameter, ...]:
        if (declaration := self.processor_source.flow.owner.declaration) is None: raise ValueError('Native dataclass processor has no function declaration')
        return declaration.signature.parameters
    @property
    def selector_parameter(self) -> CompactFunctionParameter:
        name = self.factory_source.selected_parameter_name
        if len((matches := tuple((parameter for parameter in self.factory_parameters if parameter.name == name)))) != 1: raise ValueError('Native dataclass selector has no unique parameter')
        return matches[0]
    def explicit_parameter_value(self, parameter: CompactFunctionParameter) -> NativeConstantContentsABC | None:
        if self.factory is None or (argument := self.factory.bound_arguments.argument_for(parameter.name)) is None: return None
        if len(argument.values) != 1: raise ValueError('Native dataclass option has no unique source argument')
        return self.factory.environment.kernel._read_use(argument.values[0], self.factory.context, frozenset())
    def parameter_value(self, parameter: CompactFunctionParameter) -> NativeConstantContentsABC:
        if parameter.name == self.selector_parameter.name: return self.application.argument
        if (explicit := self.explicit_parameter_value(parameter)) is not None: return explicit
        if len((defaults := tuple((default for default in NativeParameterDefault.from_function(cast(FunctionType, self.factory_declaration.declaration)) if default.parameter_name == parameter.name)))) != 1:
            raise ValueError('Native dataclass parameter has no unique default')
        return defaults[0]
    @staticmethod
    def _require_boolean(value: NativeConstantContentsABC) -> bool:
        for expected in (False, True):
            try: value.require_constant_contents(expected)
            except ValueError: continue
            return expected
        raise ValueError("Native dataclass option is not an exact Boolean")
    def proves_boolean(self, predicate_use: CompactCallableReferenceUse, expected: bool) -> bool:
        if (binding := self.processor_source.flow.initial_parameter_binding_for_predicate(predicate_use)) is None or (parameter := next((candidate for candidate in self.factory_parameters if candidate.name == binding.parameter.name), None)) is None:
            return False
        try: self.parameter_value(parameter).require_constant_contents(expected)
        except ValueError: return False
        return True
    def require_factory_processor_call(self) -> None:
        factory_parameters = self.factory_parameters
        processor_parameters = self.processor_parameters
        source = self.factory_source
        selector = self.selector_parameter
        source.require_returned_closure(selector.name)
        closure = source.closure_definition
        if len((closure_parameters := FunctionParameterSource.from_arguments(closure.args))) != 1 or closure_parameters[0].argument.arg != selector.name or len(closure.body) != 1 or (not isinstance(closure.body[0], ast.Return)) or (not isinstance(closure.body[0].value, ast.Call)):
            raise ValueError('Native dataclass closure has an unproved call body')
        if (call := closure.body[0].value).keywords or not isinstance(call.func, ast.Name) or call.func.id != self.processor_declaration.declaration.__name__ or any((not isinstance(argument, ast.Name) for argument in call.args)):
            raise ValueError('Native dataclass closure calls another processor')
        argument_names = tuple((cast(ast.Name, argument).id for argument in call.args))
        factory_names = tuple((parameter.name for parameter in factory_parameters))
        if argument_names != factory_names or tuple((parameter.name for parameter in processor_parameters)) != factory_names: raise ValueError('Native dataclass processor binding differs from its factory')
        if not (binding := CompactFunctionSignature(processor_parameters).bind(tuple((CompactCallArgument(parameter) for parameter in factory_parameters)), ())).is_exact or any((bound is None or len(bound.values) != 1 or bound.values[0] is not factory_parameter for processor_parameter, factory_parameter in zip(processor_parameters, factory_parameters, strict=True) for bound in (binding.argument_for(processor_parameter.name),))):
            raise ValueError('Native dataclass processor call binding is not exact')
    def require_processor_at_application(self) -> None:
        environment = self.application.environment
        NamespaceMemberInventory(environment.kernel, environment.initial.namespace_for_storage(vars(dataclasses)), self.application.application_prefix).require_member(self.processor_declaration.declaration.__name__).require_native_identity(self.processor_declaration)
    def result(self) -> CapturedReferenceResolution:
        with ScanCache.scope():
            self.application.require_original_application()
            self.application.argument.require_definition_application_argument()
            if self.factory is not None: self.factory.require_closed()
            self.require_factory_processor_call()
            self.require_processor_at_application()
            for parameter in self.factory_parameters:
                if parameter.name != self.selector_parameter.name: self._require_boolean(self.parameter_value(parameter))
            if self.processor_source.flow.require_returned_parameter_binding(self.selector_parameter.name, self).parameter.name != self.selector_parameter.name:
                raise ValueError('Native dataclass processor returned another parameter')
            return self.application.argument
    def require_plain_class_base(self, resolver: CapturedReferenceKernel, context: CompactFlowContext, position: CompactFlowPosition) -> type:
        _ = self.result()
        return self.application.argument.require_plain_class_base(resolver, context, position)

class NativeDataclassFactoryCall(NativeTypeCapture, NativeCallAuthority):
    native_declarations = (DataclassRuntimeDeclaration.DATACLASS.native_declaration,)
    native_type = FunctionType
    def definition_application_authority(self, application: SourceDefinitionDecoratorApplicationABC) -> NativeDataclassDefinitionApplication: return NativeDataclassDefinitionApplication(application, self)
    def require_closed(self) -> None:
        with ScanCache.scope():
            if not isinstance((declaration := self.python_definition), ast.FunctionDef): raise ValueError('Native factory requires a synchronous function declaration')
            parameter = FunctionParameterSource.from_arguments(declaration.args)[0]
            if (argument := self.bound_arguments.argument_for(parameter.argument.arg)) is None:
                if len((defaults := tuple((default for default in self.python_defaults if default.parameter_name == parameter.argument.arg)))) != 1: raise ValueError('Native dataclass factory default remains unproved')
                defaults[0].require_constant_contents(None)
            else: self.environment.kernel._read_use(argument.values[0], self.context, frozenset()).require_constant_contents(None)
            NativeReturnedClosureFactorySource(self.python_source).require_returned_closure(parameter.argument.arg)

class NativeDescriptorArgumentABC(ABC):
    @abstractmethod
    def require_descriptor_argument(self) -> None: raise NotImplementedError

class NativeDescriptorResult(NativeDescriptorArgumentABC, OpaqueCapturedObjectOperations):
    native_declarations = CPythonCreationBackend.descriptor_wrappers
    violation = CapturedReferenceViolation.UNPROVED_ACCESS
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self
    def require_descriptor_argument(self) -> None: self.require_closed()
    def require_class_installation(self) -> None: self.require_closed()

class NativeDecoratorContract(NativeDeclarationFamily):
    @classmethod
    @abstractmethod
    def require_application(cls, application: SourceDefinitionDecoratorApplicationABC, declaration: NativeDeclaration) -> None: raise NotImplementedError

class CopiedNativeNamespace(CreatedNamespaceDictionary, NativeCallAuthority, NamespaceContentsABC):
    native_declarations = (NativeDeclaration(builtins.dict),)
    kernel = AliasProperty[CapturedReferenceKernel]('environment.kernel')
    initial = AliasProperty[InitialNativeIsland]('environment.kernel.initial')
    def _namespace(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        keywords = self.call.arguments.keywords
        if any((argument.is_unpacked for argument in keywords)) or len({argument.name for argument in keywords}) != len(keywords): raise ValueError('Native dict copy requires explicit unique keyword values')
        return self._single_argument().dictionary_namespace(self.environment.kernel.initial)
    @property
    def parent(self) -> NamespaceEvidenceABC: return self.namespace()
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self
    names = AliasProperty[frozenset[NativeDictionaryKey]]('initial_names')
    @classmethod
    def from_call(cls, environment: NativeReferenceEnvironment, operation: SourceFlowOperation) -> CopiedNativeNamespace:
        if not isinstance((authority := environment.call_authority(environment.context_for_owner(operation.owner), operation.event)), cls) or authority.operation is not operation:
            raise ValueError('Selected call is not an admitted native dictionary copy')
        authority.require_closed()
        if not isinstance((result := environment.capture_value(operation.node)), cls): raise ValueError('Selected call has no canonical copied namespace')
        result.require_closed()
        return result
    @cached_property
    def initial_names(self) -> frozenset[NativeDictionaryKey]:
        self.require_admitted(self.initial)
        return self.kernel.namespace_names(self.parent, self.context, self.call.position) | frozenset((argument.name for argument in self.call.arguments.keywords))
    def require_available(self, kernel: CapturedReferenceKernel, prefix: AdmittedExecutionPrefixABC) -> None:
        self.require_admitted(kernel.initial)
        if kernel is not self.kernel: raise ValueError('Copied namespace belongs to another execution kernel')
        prefix.require_event(self.context, self.call, self.prefix.endpoint.frame)
    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if initial is not self.initial or self.environment.call_authority(self.context, self.call) is not self: raise ValueError('Copied namespace has no canonical admitted call activation')
        self.namespace()
    def _member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None:
        for argument in self.call.arguments.keywords:
            if argument.name == key: return self.kernel._read_use(argument.value, self.context, frozenset())
        return self.kernel._slot(self.parent, key, self.context, self.call.position, frozenset())
    def require_closed(self) -> None: self.namespace()
    def namespace(self) -> NamespaceEvidenceABC:
        if isinstance((namespace := self._namespace()), OpenCapturedReference): namespace.require_closed()
        namespace = cast(NamespaceEvidenceABC, namespace)
        namespace.require_admitted(self.environment.kernel.initial)
        return namespace
    def _single_argument(self) -> CapturedReferenceResolution:
        if len((arguments := self.call.arguments.positional)) != 1 or arguments[0].is_unpacked: raise ValueError('Native namespace call requires one explicit object')
        return self.environment.kernel._read_use(arguments[0].value, self.context, frozenset())
