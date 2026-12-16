"""Native call declarations own execution, returned values and installation separately."""

from __future__ import annotations

import ast
import builtins
import dataclasses
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from types import CodeType, FunctionType
from typing import (
    ClassVar,
    Self,
    TYPE_CHECKING,
    cast,
)

from nominal_refactor_advisor.ast_field_decoders import (
    TYPE_PARAMETERS,
    declared_annotations,
    variadic_parameters,
)
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.ast_tools import SourceModule
from nominal_refactor_advisor.captured_reference import (
    AdmittedExecutionPrefixABC,
    CapturedReferenceKernel,
    CapturedNativeObject,
    CapturedReferenceResolution,
    CapturedReferenceViolation,
    CreatedNamespaceDictionary,
    InitialNativeIsland,
    NamespaceContentsABC,
    NamespaceEvidenceABC,
    NamespaceMemberInventory,
    NativeTypeCapture,
    OpaqueCapturedObjectOperations,
    OpenCapturedReference,
    CompletedSourceOperation,
    SourceDefinitionApplicationAuthorityABC,
)
from nominal_refactor_advisor.call_binding import (
    CompactCallArgument,
    CompactCallBinding,
    CompactFunctionParameter,
    CompactFunctionSignature,
)
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.lexical_bindings import FunctionParameterSource
from nominal_refactor_advisor.native_class_mro import NativeClassMroDeclaration
from nominal_refactor_advisor.native_compilation import (
    CPythonClassConstruction,
    NativeCreationBackend,
    NativePythonCompilation,
)
from nominal_refactor_advisor.cached_descriptor import CachedPropertyDescriptor
from nominal_refactor_advisor.native_declarations import (
    DataclassRuntimeDeclaration,
    NativeConstantContentsABC,
    NativeDeclaration,
    NativeDeclarationFamily,
    NativeParameterDefault,
    NativeDictionaryKey,
    OwnerIndependentMethodWrapper,
)
from nominal_refactor_advisor.native_subscription import NativeArgumentInspection
from nominal_refactor_advisor.product_flow import (
    CompactBranchPredicateResolverABC,
    CompactCallableReferenceUse,
    CompactFlowContext,
    CompactFlowPosition,
    CompactFunctionFlow,
    CompactFunctionCall,
    CompactFunctionDeclaration,
    compact_function_flow_projection,
    CompactValueUse,
    SourceFlowOperation,
)
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.registry_identity import mro_registry_value

if TYPE_CHECKING:
    from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
    from nominal_refactor_advisor.source_execution import (
        SourceDefinitionDecoratorApplicationABC,
    )


@dataclass(frozen=True, eq=False)
class CallAuthority(CompletedSourceOperation):
    """One invocation, retaining its original source operation and activation."""

    node = AliasProperty[ast.Call]("operation.node")
    call = AliasProperty[CompactFunctionCall]("operation.event")

    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]:
        """Require binding and retain its source declarations, never body execution."""
        raise ValueError("Original invocation has no proved signature binding")

    def initializer_signature_projection(self) -> None:
        """The invocation family owns exclusion from a source initializer ABI."""
        raise ValueError("Class-call target is not uniquely selected")

    def require_inert_native_binding(self, declaration: NativeDeclaration) -> None:
        """Bind an explicitly proved value-independent native protocol with inert values.

        This never evaluates source arguments or provides returned-object identity.
        Callers must separately prove real argument effects and the chosen protocol.
        """
        if any(
            argument.is_unpacked
            for argument in (
                *self.call.arguments.positional,
                *self.call.arguments.keywords,
            )
        ):
            raise ValueError("Native argument expansion remains unproved")
        try:
            declaration.declaration(
                *(None for argument in self.call.arguments.positional),
                **{keyword.name: None for keyword in self.call.arguments.keywords},
            )
        except TypeError as error:
            raise ValueError("Native argument binding rejected") from error

    @classmethod
    def for_call(
        cls,
        environment: NativeReferenceEnvironment,
        context: CompactFlowContext,
        call: CompactFunctionCall,
    ) -> Self:
        return cls(environment, environment.source_operation(context, call))

    @cached_property
    def callee(self) -> CapturedReferenceResolution:
        return self.environment.kernel._read_use(
            self.call.target_use, self.context, frozenset()
        )

    def require_operation_kind(self) -> None:
        if not isinstance(self.operation.node, ast.Call) or not isinstance(
            self.operation.event, CompactFunctionCall
        ):
            raise TypeError("Call requires an actual invocation operation")
        if not any(call is self.call for call in self.context.flow.calls):
            raise ValueError("Call is absent from its actual flow")


class SignatureCallAuthorityABC(CallAuthority):
    """An original invocation bound by its actual Python signature declaration.

    Exact parameter binding and evaluated arguments are shared obligations.
    They supply neither body execution nor a returned-object identity.
    """

    @property
    @abstractmethod
    def signature(self) -> CompactFunctionSignature:
        raise NotImplementedError

    @property
    @abstractmethod
    def source_signature_declarations(self) -> tuple[CompactFunctionDeclaration, ...]:
        """Source ABI identities established by this actual invocation."""
        raise NotImplementedError

    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]:
        _ = self.bound_arguments
        return self.source_signature_declarations

    @property
    def bound_arguments(self) -> CompactCallBinding[CompactValueUse]:
        self.require_original_operation()
        binding = self.signature.bind(
            self.call.arguments.positional, self.call.arguments.keywords
        )
        if not binding.is_exact:
            raise ValueError(f"Argument binding rejected: {binding.violation}")
        for value in self.call.arguments.values:
            self.environment.kernel._read_use(
                value, self.context, frozenset()
            ).require_closed()
        return binding


@dataclass(frozen=True, eq=False)
class NativeCallAuthority(SignatureCallAuthorityABC, NativeDeclarationFamily):
    """One native invocation, retaining its canonical original operation only."""

    def require_signature_binding(self) -> tuple[CompactFunctionDeclaration, ...]:
        """Close the actual native protocol, not a nonexistent project-source ABI."""
        self.require_original_operation()
        self.require_closed()
        return self.source_signature_declarations

    @property
    def source_signature_declarations(self) -> tuple[CompactFunctionDeclaration, ...]:
        return ()

    @property
    def python_source(self) -> NativePythonFunctionSource:
        return NativePythonFunctionSource.from_function(self.declaration.declaration)

    signature = AliasProperty[CompactFunctionSignature]("python_source.signature")

    @property
    def bound_arguments(self) -> CompactCallBinding[CompactValueUse]:
        inputs = self.python_inputs
        binding = super().bound_arguments
        inputs.require_current()
        return binding

    python_inputs = AliasProperty["NativePythonFunctionInputs"]("python_source.inputs")

    python_definition = AliasProperty[ast.FunctionDef | ast.AsyncFunctionDef](
        "python_source.definition"
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        _ = self.declaration

    @cached_property
    def declaration(self) -> NativeDeclaration:
        return self.callee.require_native(self.native_declarations)

    @classmethod
    def for_call(
        cls,
        environment: NativeReferenceEnvironment,
        context: CompactFlowContext,
        call: CompactFunctionCall,
    ) -> NativeCallAuthority:
        operation = environment.source_operation(context, call)
        callee = environment.kernel._read_use(call.target_use, context, frozenset())
        return cls.select_from_capture(callee)(environment, operation)


class DefaultObjectConstruction(CallAuthority):
    """Default object construction shared by source and native class evidence."""

    native_constructor = NativeDeclaration(object)
    allocation_hooks = (NativeDeclaration(native_constructor.declaration.__new__),)
    construction_hooks = (
        *allocation_hooks,
        NativeDeclaration(native_constructor.declaration.__init__),
    )
    installation_hooks = (NativeDeclaration(property.__set_name__),)

    @abstractmethod
    def require_instance_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None:
        """Require default instance behavior on this invocation's actual class."""
        raise NotImplementedError

    def require_closed(self) -> None:
        self.require_instance_hooks(self.construction_hooks)
        self.require_inert_native_binding(self.native_constructor)

    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self

    def require_class_installation(self) -> None:
        self.require_closed()
        self.require_instance_hooks(self.installation_hooks)


class NativeObjectConstruction(
    NativeTypeCapture, DefaultObjectConstruction, NativeCallAuthority
):
    """Exact builtin object allocation, not a source subclass or analyzer identity."""

    native_declarations = (DefaultObjectConstruction.native_constructor,)
    native_type = DefaultObjectConstruction.native_constructor.declaration

    def require_instance_hooks(self, hooks: tuple[NativeDeclaration, ...]) -> None:
        self.callee.require_native(self.native_declarations)
        NativeCreationBackend.current().require_static_type_mro(self.native_type)
        declaration = NativeClassMroDeclaration(self.native_type)
        for hook in hooks:
            name = hook.declaration.__name__
            owner = declaration.member_owner(name)
            if (
                owner is not None
                and declaration.stored_namespace(owner)[name] is not hook.declaration
            ):
                raise ValueError("Native object hook differs from the default protocol")


class NativeTypeQueryCall(NativeCallAuthority):
    """One original type(x) operation; construction and unknown operands stay open."""

    native_declarations = (NativeDeclaration(type),)

    @property
    def operand(self) -> CapturedReferenceResolution:
        self.require_original_operation()
        if (
            len(self.call.arguments.positional) != 1
            or self.call.arguments.keywords
            or self.call.arguments.positional[0].is_unpacked
        ):
            raise ValueError("Only an exact one-operand type query is supported")
        return self.environment.kernel._read_use(
            self.call.arguments.positional[0].value, self.context, frozenset()
        )

    def require_closed(self) -> None:
        NativeCreationBackend.current().require_type_query(self.declaration)
        operand = self.operand
        operand.require_closed()
        _ = operand.native_type
        # The returned type keeps the class, not the consumed operand alive.
        # Py_TYPE itself has no instance hooks, but argument cleanup may run
        # destructors. Reuse the actual frame's independent-retention/lifetime
        # evidence rather than assuming native dispatch makes cleanup inert.
        operand.require_release_in(self.activation_prefix.endpoint.frame)

    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return CapturedNativeObject(self.operand.native_type)


@dataclass(frozen=True, eq=False)
class NativePythonFunctionSource:
    """Current function code joined to its exact compact source-flow declaration."""

    function: FunctionType
    compilation: NativePythonCompilation

    @property
    def flow(self) -> CompactFunctionFlow:
        """Revalidate current code before using the retained body projection."""
        current_span = self.compilation.function_source_span(self.function)
        flow = self._flow
        declaration = flow.owner.declaration
        if declaration is None or declaration.source_span != current_span:
            raise ValueError("Native function body changed after source-flow capture")
        return flow

    @property
    def inputs(self) -> NativePythonFunctionInputs:
        """Observe current entry inputs separately from cached physical source."""
        function = self.function
        result = NativePythonFunctionInputs(
            self,
            function.__code__,
            function.__defaults__,
            function.__kwdefaults__,
            self.defaults,
        )
        result.require_current()
        return result

    @property
    def signature(self) -> CompactFunctionSignature:
        """Source parameter structure with one current default observation."""
        return self.inputs.signature

    @property
    def defaults(self) -> tuple[NativeParameterDefault, ...]:
        """Current associations, not values reconstructed from source defaults."""
        _ = self.definition
        return NativeParameterDefault.from_function(self.function)

    @classmethod
    def from_function(cls, function: FunctionType) -> NativePythonFunctionSource:
        if type(function) is not FunctionType:
            raise ValueError("Native source flow requires an exact Python function")
        compilation = NativePythonCompilation.from_function(function)
        code_contents = NativeCreationBackend.current().code_contents(function.__code__)
        return cls._from_current_function(function, compilation, code_contents)

    @staticmethod
    @ScanCache.cached
    def _from_current_function(
        function: FunctionType,
        compilation: NativePythonCompilation,
        code_contents: tuple[bytes, tuple[int, ...]],
    ) -> NativePythonFunctionSource:
        if (
            NativeCreationBackend.current().code_contents(function.__code__)
            != code_contents
        ):
            raise ValueError("Native function code changed during source capture")
        _ = compilation.function_source_span(function)
        return NativePythonFunctionSource(function, compilation)

    @property
    def definition(self) -> ast.FunctionDef | ast.AsyncFunctionDef:
        """Expose fresh syntax, never mutable AST stored in a completed proof cache."""
        return self.compilation.function_definition(self.function)

    @cached_property
    def _flow(self) -> CompactFunctionFlow:
        parsed = SourceModule.from_source_path(
            Path(self.compilation.file_path), self.compilation.source
        ).parse()
        source_span = self.compilation.function_source_span(self.function)
        return compact_function_flow_projection(parsed, source_span)

    def require_builtin_at_prefix(
        self,
        kernel: CapturedReferenceKernel,
        prefix: AdmittedExecutionPrefixABC,
        name: str,
        expected: NativeDeclaration,
    ) -> None:
        """Prove the current global/builtin at this cut, not later body execution."""
        _ = self.definition
        code = self.function.__code__
        if name in (*code.co_varnames, *code.co_cellvars, *code.co_freevars):
            raise ValueError("Native body dependency is not a global/builtin lookup")
        initial = kernel.initial
        globals_namespace = initial.namespace_for_storage(self.function.__globals__)
        globals_namespace.require_available(kernel, prefix)
        # Revalidate the relevant mutable binding (including original absence),
        # never a cached validation receipt. Iteration admits keys before lookup.
        globals_namespace.require_current_binding(name)
        captured = kernel._namespace_resolution(
            globals_namespace, name, prefix, frozenset()
        )
        if captured is None:
            builtins_namespace = initial.namespace_for_storage(
                self.function.__builtins__
            )
            builtins_namespace.require_available(kernel, prefix)
            builtins_namespace.require_current_binding(name)
            captured = kernel._namespace_resolution(
                builtins_namespace, name, prefix, frozenset()
            )
        if captured is None:
            raise ValueError("Native function dependency lookup remains unproved")
        captured.require_native((expected,))


@dataclass(frozen=True, eq=False)
class NativePythonFunctionInputs:
    """One current code/default association, not an earlier activation receipt.

    The physical source cache deliberately excludes mutable defaults. Retain their
    real storage and selected values together; a consumer must revalidate after
    inspecting them. This proves neither source-prefix effects nor frame creation,
    closure-cell contents, body completion, or generated-function installation.
    """

    source: NativePythonFunctionSource
    code: CodeType
    positional_storage: tuple[object, ...] | None
    keyword_storage: dict[str, object] | None
    defaults: tuple[NativeParameterDefault, ...]

    def require_current(self) -> None:
        """Detect replacement and in-place reassociation without user equality."""
        function = self.source.function
        if (
            function.__code__ is not self.code
            or function.__defaults__ is not self.positional_storage
            or function.__kwdefaults__ is not self.keyword_storage
        ):
            raise ValueError("Native function entry input storage changed")
        current = {
            default.parameter_name: default.value for default in self.source.defaults
        }
        if len(current) != len(self.defaults) or any(
            default.parameter_name not in current
            or current[default.parameter_name] is not default.value
            for default in self.defaults
        ):
            raise ValueError("Native function default associations changed")

    @property
    def signature(self) -> CompactFunctionSignature:
        self.require_current()
        return CompactFunctionSignature.from_arguments(
            self.source.definition.args
        ).with_default_names(
            frozenset(default.parameter_name for default in self.defaults)
        )

    def default_for(self, parameter_name: str) -> NativeParameterDefault:
        """Select a current associated default, never evaluate source defaults."""
        self.require_current()
        matches = tuple(
            default for default in self.defaults
            if default.parameter_name == parameter_name
        )
        if len(matches) != 1:
            raise ValueError("Native function parameter has no unique current default")
        return matches[0]


class NativeMroRegistryLookupCall(NativeCallAuthority):
    """Current-source nearest-MRO lookup with independently proved mapping operations."""

    native_declarations = (NativeDeclaration(mro_registry_value),)

    def require_lookup_source(self) -> NativePythonFunctionSource:
        source = NativePythonFunctionSource.from_function(self.declaration.declaration)
        definition = source.definition
        if not isinstance(definition, ast.FunctionDef):
            raise ValueError("MRO registry lookup requires synchronous source")
        parameters = definition.args
        if (
            parameters.posonlyargs
            or len(parameters.args) != 2
            or parameters.kwonlyargs
            or parameters.defaults
            or variadic_parameters(parameters)
        ):
            raise ValueError(
                "MRO registry lookup has an unsupported parameter contract"
            )
        body = definition.body
        if (
            isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and type(body[0].value.value) is str
        ):
            body = body[1:]
        if len(body) != 1 or not isinstance(body[0], ast.Return):
            raise ValueError("MRO registry lookup has additional source effects")
        invocation = body[0].value
        if (
            not isinstance(invocation, ast.Call)
            or not isinstance(invocation.func, ast.Name)
            or invocation.keywords
            or len(invocation.args) != 2
            or not CompactValueExpression.project(invocation.args[1]).value_is_none_literal
            or not isinstance(invocation.args[0], ast.GeneratorExp)
        ):
            raise ValueError("MRO registry lookup has an unproved next-result contract")
        generator = invocation.args[0]
        if len(generator.generators) != 1:
            raise ValueError("MRO registry lookup has additional generator effects")
        iteration = generator.generators[0]
        registry_name, declaration_name = (argument.arg for argument in parameters.args)
        if (
            iteration.is_async
            or not isinstance(iteration.target, ast.Name)
            or not isinstance(iteration.iter, ast.Attribute)
            or iteration.iter.attr != "__mro__"
            or not isinstance(iteration.iter.value, ast.Name)
            or iteration.iter.value.id != declaration_name
            or len(iteration.ifs) != 1
        ):
            raise ValueError("MRO registry lookup does not iterate its declaration MRO")
        if iteration.target.id in (registry_name, declaration_name):
            raise ValueError("MRO registry generator has unproved parameter shadowing")
        predicate = iteration.ifs[0]
        element = generator.elt
        if (
            not isinstance(predicate, ast.Compare)
            or not isinstance(predicate.left, ast.Name)
            or predicate.left.id != iteration.target.id
            or len(predicate.ops) != 1
            or not isinstance(predicate.ops[0], ast.In)
            or len(predicate.comparators) != 1
            or not isinstance(predicate.comparators[0], ast.Name)
            or predicate.comparators[0].id != registry_name
            or not isinstance(element, ast.Subscript)
            or not isinstance(element.value, ast.Name)
            or element.value.id != registry_name
            or not isinstance(element.slice, ast.Name)
            or element.slice.id != iteration.target.id
        ):
            raise ValueError(
                "MRO registry lookup has unproved mapping or subscription behavior"
            )
        source.require_builtin_at_prefix(
            self.environment.kernel,
            self.activation_prefix,
            invocation.func.id,
            NativeDeclaration(next),
        )
        return source

    def lookup_result(self) -> CapturedReferenceResolution:
        source = self.require_lookup_source()
        binding = self.bound_arguments
        registry_name, declaration_name = (
            argument.arg for argument in source.definition.args.args
        )
        values = []
        for parameter in (registry_name, declaration_name):
            argument = binding.argument_for(parameter)
            if argument is None or len(argument.values) != 1:
                raise ValueError("MRO registry operands are not exactly bound")
            values.append(
                self.environment.kernel._read_use(
                    argument.values[0], self.context, frozenset()
                )
            )
        registry, declaration = values
        if (
            not isinstance(declaration, CapturedNativeObject)
            or type(declaration.value) is not type
        ):
            raise ValueError(
                "MRO registry declaration has no exact static-type operand"
            )
        NativeCreationBackend.current().require_dictionary_class_lookup(
            declaration.value
        )
        namespace = registry.dictionary_namespace(self.environment.kernel.initial)
        if isinstance(namespace, OpenCapturedReference):
            raise ValueError(
                "MRO registry mapping storage or key protocols remain unproved"
            )
        if registry.native_type is not dict:
            raise ValueError("MRO registry mapping has non-native protocol hooks")
        namespace.require_dictionary_contents_current(self.environment.kernel.initial)
        inventory = NamespaceMemberInventory(
            self.environment.kernel, namespace, self.activation_prefix
        )
        # Validate all resident key protocols before membership/subscription.
        # Native dictionary equality includes boolean/integer aliases, while
        # admitted static classes compare by identity. The actual MRO orders
        # selection, never registry insertion order or analyzer class names.
        keys = inventory.names
        for key in keys:
            namespace.require_key(key)
            inventory.require_member(key).require_release()
        for owner in NativeCreationBackend.current().require_static_type_mro(
            declaration.value
        ):
            if owner in keys:
                return inventory.require_member(owner)
        return CapturedNativeObject(None)

    def require_closed(self) -> None:
        self.lookup_result().require_closed()

    def result(self) -> CapturedReferenceResolution:
        result = self.lookup_result()
        result.require_closed()
        return result


@dataclass(frozen=True)
class NativeReturnedClosureFactorySource:
    """Current-source proof of one inert branch returning a fresh closure.

    This proof admits only an exact synchronous Python function whose selected
    ``parameter is None`` path creates and returns one undecorated closure. All
    other parameters must be captured by that returned closure, so frame cleanup
    cannot destroy an argument. The closure body remains entirely unexecuted.
    """

    source: NativePythonFunctionSource

    function = AliasProperty[FunctionType]("source.function")

    @property
    def definition(self) -> ast.FunctionDef:
        """The source owner rejoins actual code and exposes fresh syntax."""
        definition = self.source.definition
        if not isinstance(definition, ast.FunctionDef):
            raise ValueError("Native closure factory requires a synchronous function")
        return definition

    @classmethod
    def from_function(
        cls, function: FunctionType
    ) -> NativeReturnedClosureFactorySource:
        result = cls(NativePythonFunctionSource.from_function(function))
        _ = result.definition
        return result

    @property
    def body(self) -> tuple[ast.stmt, ...]:
        statements = tuple(self.definition.body)
        if (
            statements
            and isinstance(statements[0], ast.Expr)
            and isinstance(statements[0].value, ast.Constant)
            and type(statements[0].value.value) is str
        ):
            statements = statements[1:]
        return statements

    @property
    def closure_definition(self) -> ast.FunctionDef:
        if len(self.body) != 3 or not isinstance(self.body[0], ast.FunctionDef):
            raise ValueError(
                "Native factory has no unique returned closure declaration"
            )
        closure = self.body[0]
        if (
            closure.decorator_list
            or closure.args.defaults
            or any(default is not None for default in closure.args.kw_defaults)
            or declared_annotations(closure)
            or any(
                bool(declared_annotations(argument))
                for argument in (
                    *closure.args.posonlyargs,
                    *closure.args.args,
                    *closure.args.kwonlyargs,
                )
            )
            or variadic_parameters(closure.args)
            or TYPE_PARAMETERS.names(closure)
        ):
            raise ValueError("Returned closure creation has executable header inputs")
        return closure

    @property
    def selected_parameter_name(self) -> str:
        branch = self.body[1]
        closure = self.closure_definition
        if (
            not isinstance(branch, ast.If)
            or branch.orelse
            or len(branch.body) != 1
            or not isinstance(branch.body[0], ast.Return)
            or not isinstance(branch.body[0].value, ast.Name)
            or branch.body[0].value.id != closure.name
            or not isinstance(branch.test, ast.Compare)
            or not isinstance(branch.test.left, ast.Name)
            or len(branch.test.ops) != 1
            or not isinstance(branch.test.ops[0], ast.Is)
            or len(branch.test.comparators) != 1
            or not CompactValueExpression.project(branch.test.comparators[0]).value_is_none_literal
        ):
            raise ValueError("Native factory has no inert None-selected return branch")
        return branch.test.left.id

    @property
    def closure_code(self) -> CodeType:
        closure = self.closure_definition
        candidates = tuple(
            constant
            for constant in self.function.__code__.co_consts
            if isinstance(constant, CodeType)
            and constant.co_name == closure.name
            and constant.co_firstlineno == closure.lineno
        )
        if len(candidates) != 1:
            raise ValueError("Returned closure has no unique native code declaration")
        return candidates[0]

    def require_returned_closure(self, parameter_name: str) -> None:
        """Prove closure creation/retention for the selected declaration parameter."""
        with ScanCache.scope():
            if parameter_name != self.selected_parameter_name:
                raise ValueError("Native factory selector differs from its declaration")
            closure = self.closure_definition
            fallback = self.body[2]
            if (
                not isinstance(fallback, ast.Return)
                or not isinstance(fallback.value, ast.Call)
                or fallback.value.keywords
                or len(fallback.value.args) != 1
                or not isinstance(fallback.value.func, ast.Name)
                or fallback.value.func.id != closure.name
                or not isinstance(fallback.value.args[0], ast.Name)
                or fallback.value.args[0].id != parameter_name
            ):
                raise ValueError(
                    "Native factory fallback differs from its closure protocol"
                )
            parameters = FunctionParameterSource.from_arguments(self.definition.args)
            parameter_names = frozenset(
                parameter.argument.arg for parameter in parameters
            )
            retained_parameter_names = parameter_names - {parameter_name}
            code = self.function.__code__
            if (
                frozenset(code.co_cellvars) != retained_parameter_names
                or frozenset(self.closure_code.co_freevars) != retained_parameter_names
                or frozenset(code.co_varnames) != parameter_names | {closure.name}
            ):
                raise ValueError(
                    "Returned closure does not retain the factory parameters"
                )


class NativeDefinitionApplicationAuthorityABC(NativeDeclarationFamily, ABC):
    """Nominal native semantics for one original definition application."""

    @classmethod
    def for_application(
        cls,
        application: SourceDefinitionApplicationAuthorityABC,
        callee: CapturedReferenceResolution,
    ) -> NativeDefinitionApplicationAuthorityABC:
        authority = cls.select_from_capture(callee)
        return authority(application)

    @abstractmethod
    def result(self) -> CapturedReferenceResolution:
        raise NotImplementedError

    def attribute_namespace(
        self, initial: InitialNativeIsland, attribute: str
    ) -> NamespaceEvidenceABC | OpenCapturedReference:
        """Require transformed attribute storage, independently of returned identity.

        An admitted native application may preserve its input object while changing
        its dictionary. The selected authority must prove that dictionary's creation
        and initial entries; its namespace then authenticates availability at the
        consumer's admitted prefix and uses the existing mutation inventory.
        """
        return OpenCapturedReference(CapturedReferenceViolation.UNPROVED_ACCESS)

    def require_plain_class_base(
        self,
        resolver: CapturedReferenceKernel,
        context: CompactFlowContext,
        position: CompactFlowPosition,
    ) -> type:
        """Require transformation-specific preservation of the class-base protocol."""
        raise ValueError("Definition application may change the class-base protocol")


@dataclass(frozen=True, eq=False)
class NativeDataclassDefinitionApplicationABC(
    CompactBranchPredicateResolverABC,
    NativeDefinitionApplicationAuthorityABC,
    ABC,
):
    """Current dataclass source proving one in-place class transformation."""

    # Factory-produced closures have no fixed native declaration to select by.
    # Direct applications supply their captured native identity in the member.
    native_declarations: ClassVar[tuple[NativeDeclaration, ...]] = ()
    application: SourceDefinitionApplicationAuthorityABC

    factory_declaration: ClassVar[NativeDeclaration] = (
        DataclassRuntimeDeclaration.DATACLASS.native_declaration
    )
    processor_declaration: ClassVar[NativeDeclaration] = NativeDeclaration(
        dataclasses._process_class
    )

    @cached_property
    def factory_source(self) -> NativeReturnedClosureFactorySource:
        return NativeReturnedClosureFactorySource.from_function(
            cast(FunctionType, self.factory_declaration.declaration)
        )

    @cached_property
    def processor_source(self) -> NativePythonFunctionSource:
        return NativePythonFunctionSource.from_function(
            cast(FunctionType, self.processor_declaration.declaration)
        )

    @property
    def factory_parameters(self) -> tuple[CompactFunctionParameter, ...]:
        return CompactFunctionSignature.from_arguments(
            self.factory_source.definition.args
        ).parameters

    @property
    def processor_parameters(self) -> tuple[CompactFunctionParameter, ...]:
        declaration = self.processor_source.flow.owner.declaration
        if declaration is None:
            raise ValueError("Native dataclass processor has no function declaration")
        return declaration.signature.parameters

    @property
    def selector_parameter(self) -> CompactFunctionParameter:
        name = self.factory_source.selected_parameter_name
        matches = tuple(
            parameter for parameter in self.factory_parameters if parameter.name == name
        )
        if len(matches) != 1:
            raise ValueError("Native dataclass selector has no unique parameter")
        return matches[0]

    @abstractmethod
    def explicit_parameter_value(
        self, parameter: CompactFunctionParameter
    ) -> NativeConstantContentsABC | None:
        """Return an explicitly supplied factory value or no supplied value."""
        raise NotImplementedError

    def parameter_value(
        self, parameter: CompactFunctionParameter
    ) -> NativeConstantContentsABC:
        if parameter.name == self.selector_parameter.name:
            return self.application.argument
        explicit = self.explicit_parameter_value(parameter)
        if explicit is not None:
            return explicit
        return self.factory_source.source.inputs.default_for(parameter.name)

    @staticmethod
    def _require_boolean(value: NativeConstantContentsABC) -> bool:
        for expected in (False, True):
            try:
                value.require_constant_contents(expected)
            except ValueError:
                continue
            return expected
        raise ValueError("Native dataclass option is not an exact Boolean")

    def proves_boolean(
        self,
        predicate_use: CompactCallableReferenceUse,
        expected: bool,
    ) -> bool:
        binding = self.processor_source.flow.initial_parameter_binding_for_predicate(
            predicate_use
        )
        if binding is None:
            return False
        parameter = next(
            (
                candidate
                for candidate in self.factory_parameters
                if candidate.name == binding.parameter.name
            ),
            None,
        )
        if parameter is None:
            return False
        try:
            self.parameter_value(parameter).require_constant_contents(expected)
        except ValueError:
            return False
        return True

    def require_factory_processor_call(self) -> None:
        factory_parameters = self.factory_parameters
        processor_parameters = self.processor_parameters
        source = self.factory_source
        selector = self.selector_parameter
        source.require_returned_closure(selector.name)
        closure = source.closure_definition
        closure_parameters = FunctionParameterSource.from_arguments(closure.args)
        if (
            len(closure_parameters) != 1
            or closure_parameters[0].argument.arg != selector.name
            or len(closure.body) != 1
            or not isinstance(closure.body[0], ast.Return)
            or not isinstance(closure.body[0].value, ast.Call)
        ):
            raise ValueError("Native dataclass closure has an unproved call body")
        call = closure.body[0].value
        if (
            call.keywords
            or not isinstance(call.func, ast.Name)
            or call.func.id != self.processor_declaration.declaration.__name__
            or any(not isinstance(argument, ast.Name) for argument in call.args)
        ):
            raise ValueError("Native dataclass closure calls another processor")
        argument_names = tuple(cast(ast.Name, argument).id for argument in call.args)
        factory_names = tuple(parameter.name for parameter in factory_parameters)
        processor_names = tuple(parameter.name for parameter in processor_parameters)
        if argument_names != factory_names or processor_names != factory_names:
            raise ValueError(
                "Native dataclass processor binding differs from its factory"
            )
        binding = CompactFunctionSignature(processor_parameters).bind(
            tuple(CompactCallArgument(parameter) for parameter in factory_parameters),
            (),
        )
        if not binding.is_exact or any(
            bound is None
            or len(bound.values) != 1
            or bound.values[0] is not factory_parameter
            for processor_parameter, factory_parameter in zip(
                processor_parameters,
                factory_parameters,
                strict=True,
            )
            for bound in (binding.argument_for(processor_parameter.name),)
        ):
            raise ValueError("Native dataclass processor call binding is not exact")

    def require_processor_at_application(self) -> None:
        self.factory_source.source.require_builtin_at_prefix(
            self.application.environment.kernel,
            self.application.application_prefix,
            self.processor_declaration.declaration.__name__,
            self.processor_declaration,
        )

    def require_factory_activation(self) -> None:
        """Require any earlier factory call before using its captured options."""

    def result(self) -> CapturedReferenceResolution:
        with ScanCache.scope():
            self.application.require_original_application()
            self.application.argument.require_definition_application_argument()
            self.require_factory_activation()
            self.require_factory_processor_call()
            self.require_processor_at_application()
            for parameter in self.factory_parameters:
                if parameter.name != self.selector_parameter.name:
                    self._require_boolean(self.parameter_value(parameter))
            binding = self.processor_source.flow.require_returned_parameter_binding(
                self.selector_parameter.name,
                self,
            )
            if binding.parameter.name != self.selector_parameter.name:
                raise ValueError(
                    "Native dataclass processor returned another parameter"
                )
            return self.application.argument

    def require_plain_class_base(
        self,
        resolver: CapturedReferenceKernel,
        context: CompactFlowContext,
        position: CompactFlowPosition,
    ) -> type:
        """Preserve the input class's inheritance protocol for in-place dataclasses."""
        _ = self.result()
        return self.application.argument.require_plain_class_base(
            resolver,
            context,
            position,
        )


@dataclass(frozen=True, eq=False)
class NativeDataclassDefinitionApplication(
    NativeDataclassDefinitionApplicationABC,
):
    """Direct ``@dataclass`` application selected by captured function identity."""

    native_declarations = (DataclassRuntimeDeclaration.DATACLASS.native_declaration,)

    def explicit_parameter_value(self, parameter: CompactFunctionParameter) -> None:
        del parameter
        return None


class NativeDataclassFactoryCall(NativeTypeCapture, NativeCallAuthority):
    """Create a dataclass decorator, without claiming its later application.

    Binding and the returned-closure proof use the current exact declaration,
    never a placeholder call into Python code or an independently maintained
    keyword schema. The later decorator application remains separate.
    """

    native_declarations = (DataclassRuntimeDeclaration.DATACLASS.native_declaration,)
    native_type = FunctionType

    def definition_application_authority(
        self, application: SourceDefinitionApplicationAuthorityABC
    ) -> NativeDefinitionApplicationAuthorityABC:
        return NativeDataclassFactoryDefinitionApplication(application, self)

    def require_closed(self) -> None:
        with ScanCache.scope():
            inputs = self.python_inputs
            binding = self.bound_arguments
            inputs.require_current()
            declaration = self.python_definition
            if not isinstance(declaration, ast.FunctionDef):
                raise ValueError(
                    "Native factory requires a synchronous function declaration"
                )
            # The native protocol distinguishes its first positional input by None.
            # Its spelling, default, and remaining options belong to the declaration.
            parameter = FunctionParameterSource.from_arguments(declaration.args)[0]
            argument = binding.argument_for(parameter.argument.arg)
            if argument is None:
                inputs.default_for(parameter.argument.arg).require_constant_contents(None)
            else:
                self.environment.kernel._read_use(
                    argument.values[0], self.context, frozenset()
                ).require_constant_contents(None)
            NativeReturnedClosureFactorySource(
                self.python_source
            ).require_returned_closure(parameter.argument.arg)
            inputs.require_current()


@dataclass(frozen=True, eq=False)
class NativeDataclassFactoryDefinitionApplication(
    NativeDataclassDefinitionApplicationABC
):
    """Application of the exact decorator returned by a dataclass factory call."""

    factory: NativeDataclassFactoryCall

    def require_factory_activation(self) -> None:
        self.factory.require_closed()

    def explicit_parameter_value(
        self, parameter: CompactFunctionParameter
    ) -> NativeConstantContentsABC | None:
        argument = self.factory.bound_arguments.argument_for(parameter.name)
        if argument is None:
            return None
        if len(argument.values) != 1:
            raise ValueError("Native dataclass option has no unique source argument")
        return self.factory.environment.kernel._read_use(
            argument.values[0], self.factory.context, frozenset()
        )


class NativeDescriptorArgumentABC(ABC):
    """Creation evidence for metadata inspected by native descriptor wrapping."""

    @abstractmethod
    def require_descriptor_argument(self) -> None:
        raise NotImplementedError


class NativeDescriptorResult(
    NativeDescriptorArgumentABC, OpaqueCapturedObjectOperations
):
    """Native descriptor creation and installation, without runtime identity."""

    native_declarations = CPythonClassConstruction.descriptor_wrappers
    violation = CapturedReferenceViolation.UNPROVED_ACCESS

    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self

    def require_descriptor_argument(self) -> None:
        self.require_closed()

    def require_class_installation(self) -> None:
        self.require_closed()


class NativeDecoratorContract(NativeDeclarationFamily):
    """What applying one family of native decorators requires beyond its argument's
    descriptor metadata, which every member's application reads."""

    @classmethod
    @abstractmethod
    def require_application(
        cls, application: SourceDefinitionDecoratorApplicationABC, declaration: NativeDeclaration
    ) -> None:
        raise NotImplementedError


class CachedPropertyDecoratorContract(CachedPropertyDescriptor, NativeDecoratorContract):
    """A fresh cached descriptor installs the same name without reading its owner."""

    @classmethod
    def require_application(
        cls, application: SourceDefinitionDecoratorApplicationABC, declaration: NativeDeclaration
    ) -> None:
        if application.index != 0:
            raise ValueError("Cached descriptor wrapping requires the fresh source function")
        NativeCreationBackend.current().require_cached_property_wrapping(declaration)


class NativeDescriptorDecoratorContract(NativeDecoratorContract):
    """`staticmethod`, `classmethod` and `property`: a native descriptor over the argument."""

    native_declarations = CPythonClassConstruction.descriptor_wrappers

    @classmethod
    def require_application(
        cls, application: SourceDefinitionDecoratorApplicationABC, declaration: NativeDeclaration
    ) -> None:
        NativeCreationBackend.current().require_descriptor_wrapping(declaration)


class OwnerIndependentDecoratorContract(NativeDecoratorContract):
    """A wrapper whose `update_wrapper` call reads the freshly created source function;
    an earlier decorator's result could carry a `__dict__` or attribute hooks of its own."""

    native_declarations = OwnerIndependentMethodWrapper.admitted_native_declarations()

    @classmethod
    def require_application(
        cls, application: SourceDefinitionDecoratorApplicationABC, declaration: NativeDeclaration
    ) -> None:
        # creation_results[0] is the definition itself, so only the innermost decorator
        # (index 0) receives the freshly created source function as its argument.
        if application.index != 0:
            raise ValueError("Owner-independent wrapping requires the fresh source function")
        NativeCreationBackend.current().require_owner_independent_wrapping(declaration)


class NativeDescriptorCall(NativeDescriptorResult, NativeCallAuthority):
    def require_closed(self) -> None:
        NativeCreationBackend.current().require_descriptor_wrapping(self.declaration)
        if any(keyword.is_unpacked for keyword in self.call.arguments.keywords):
            raise ValueError("Native keyword expansion remains unproved")
        inspection = NativeArgumentInspection(self.environment)
        for argument in (
            *self.node.args,
            *(keyword.value for keyword in self.node.keywords),
        ):
            inspection.visit(argument)
        self.require_inert_native_binding(self.declaration)


class NativeDictionaryResultCall(NativeCallAuthority, ABC):

    def require_closed(self) -> None:
        """Admit the input namespace before borrowing or copying its dictionary."""
        self.namespace()

    def namespace(self) -> NamespaceEvidenceABC:
        namespace = self._namespace()
        if isinstance(namespace, OpenCapturedReference):
            namespace.require_closed()
        namespace = cast(NamespaceEvidenceABC, namespace)
        namespace.require_admitted(self.environment.kernel.initial)
        return namespace

    @abstractmethod
    def _namespace(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        """Select the namespace consumed by the exact native call protocol."""
        raise NotImplementedError

    def _single_argument(self) -> CapturedReferenceResolution:
        arguments = self.call.arguments.positional
        if len(arguments) != 1 or arguments[0].is_unpacked:
            raise ValueError("Native namespace call requires one explicit object")
        return self.environment.kernel._read_use(
            arguments[0].value, self.context, frozenset()
        )


class NativeBorrowedNamespaceCall(NativeDictionaryResultCall, ABC):
    """A native call returning an already admitted namespace's dictionary."""

    def result(self) -> CapturedReferenceResolution:
        return self.namespace().captured_dictionary()


class NativeVarsCall(NativeBorrowedNamespaceCall):
    native_declarations = (NativeDeclaration(builtins.vars),)

    def _namespace(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        if self.call.arguments.keywords:
            raise ValueError("Native vars does not accept keyword arguments")
        return self._single_argument().object_namespace(self.environment.kernel.initial)


class NativeGlobalsCall(NativeBorrowedNamespaceCall):
    native_declarations = (NativeDeclaration(builtins.globals),)

    def _namespace(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        if self.call.arguments.positional or self.call.arguments.keywords:
            raise ValueError("Native globals requires no arguments")
        return self.prefix.endpoint.frame.globals


class CopiedNativeNamespace(
    CreatedNamespaceDictionary, NativeDictionaryResultCall, NamespaceContentsABC
):
    """The actual copy invocation owns its fresh dictionary, not a result-table wrapper."""

    kernel = AliasProperty[CapturedReferenceKernel]("environment.kernel")
    initial = AliasProperty[InitialNativeIsland]("environment.kernel.initial")

    @property
    def parent(self) -> NamespaceEvidenceABC:
        return self.namespace()

    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return self

    names = AliasProperty[frozenset[NativeDictionaryKey]]("initial_names")

    @classmethod
    def from_call(
        cls,
        environment: NativeReferenceEnvironment,
        operation: SourceFlowOperation,
    ) -> CopiedNativeNamespace:
        """Require the canonical result of an independently admitted native copy."""
        context = environment.context_for_owner(operation.owner)
        authority = environment.call_authority(context, operation.event)
        if (
            not isinstance(authority, NativeDictCopyCall)
            or authority.operation is not operation
        ):
            raise ValueError("Selected call is not an admitted native dictionary copy")
        authority.require_closed()
        result = environment.capture_value(operation.node)
        if not isinstance(result, cls):
            raise ValueError("Selected call has no canonical copied namespace")
        result.require_closed()
        return result

    @cached_property
    def initial_names(self) -> frozenset[NativeDictionaryKey]:
        self.require_admitted(self.initial)
        return self.kernel.namespace_names(
            self.parent, self.context, self.call.position
        ) | frozenset(argument.name for argument in self.call.arguments.keywords)

    def require_available(
        self,
        kernel: CapturedReferenceKernel,
        prefix: AdmittedExecutionPrefixABC,
    ) -> None:
        self.require_admitted(kernel.initial)
        if kernel is not self.kernel:
            raise ValueError("Copied namespace belongs to another execution kernel")
        prefix.require_event(self.context, self.call, self.prefix.endpoint.frame)

    def require_admitted(self, initial: InitialNativeIsland) -> None:
        if (
            initial is not self.initial
            or self.environment.call_authority(self.context, self.call) is not self
        ):
            raise ValueError(
                "Copied namespace has no canonical admitted call activation"
            )
        self.namespace()

    def _member(self, key: NativeDictionaryKey) -> CapturedReferenceResolution | None:
        for argument in self.call.arguments.keywords:
            if argument.name == key:
                return self.kernel._read_use(argument.value, self.context, frozenset())
        return self.kernel._slot(
            self.parent, key, self.context, self.call.position, frozenset()
        )


class NativeDictCopyCall(CopiedNativeNamespace):
    native_declarations = (NativeDeclaration(builtins.dict),)

    def _namespace(self) -> NamespaceEvidenceABC | OpenCapturedReference:
        keywords = self.call.arguments.keywords
        if any(argument.is_unpacked for argument in keywords) or len(
            {argument.name for argument in keywords}
        ) != len(keywords):
            raise ValueError("Native dict copy requires explicit unique keyword values")
        return self._single_argument().dictionary_namespace(
            self.environment.kernel.initial
        )
