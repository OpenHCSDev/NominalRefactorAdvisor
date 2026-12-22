from __future__ import annotations
from typing import TYPE_CHECKING
from nominal_refactor_advisor.class_families.declarative import declare_record
import ast
import builtins
from abc import abstractmethod
from functools import cached_property
from types import BuiltinFunctionType, GenericAlias
from nominal_refactor_advisor.captured_reference import CapturedReferenceResolution, CapturedReferenceViolation, NativeTypeCapture, OpaqueCapturedObjectOperations, CompletedSourceOperation
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.native_compilation import CPythonCreationBackend, NativeCreationBackend
from nominal_refactor_advisor.native_declarations import NativeDeclaration, NativeDeclarationFamily
from nominal_refactor_advisor.product_flow import CompactFlowContext, CompactFlowValue, CompactSubscription
NATIVE_BUILTIN_DECLARATIONS = tuple((NativeDeclaration(declaration) for declaration in vars(builtins).values() if isinstance(declaration, (type, BuiltinFunctionType))))

if TYPE_CHECKING:
    from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment

InertNativeArgumentWitness = declare_record('InertNativeArgumentWitness', [('environment', 'NativeReferenceEnvironment'), ('read', 'CompactFlowValue')], eq=False, namespace={'value': property(lambda self: NativeArgumentInspection(self.environment).visit(self.environment.source.value_operation(self.read).node))})

class NativeSubscriptionAuthority(NativeDeclarationFamily, CompletedSourceOperation):
    node = AliasProperty[ast.Subscript]('operation.node')
    invocation = AliasProperty[CompactSubscription]('operation.event')
    @cached_property
    def inspected_argument(self) -> InertNativeArgumentWitness: return InertNativeArgumentWitness(self.environment, CompactFlowValue(self.context, self.invocation.argument_use))
    @classmethod
    def for_subscription(cls, environment: NativeReferenceEnvironment, context: CompactFlowContext, invocation: CompactSubscription) -> NativeSubscriptionAuthority: return cls.select_from_capture(environment.kernel._read_use(invocation.receiver_use, context, frozenset()))(environment, environment.source_operation(context, invocation))
    def require_operation_kind(self) -> None:
        if not isinstance(self.operation.node, ast.Subscript) or not isinstance(self.operation.event, CompactSubscription): raise TypeError('Subscription requires an actual load invocation')
        invocation = self.invocation
        if not any((item is invocation for item in self.context.flow.subscriptions)): raise ValueError('Subscription is absent from its actual flow')
        if invocation.position.branch_path or invocation.position.evaluation_path: raise ValueError('Conditional or repeated subscription remains unproved')
        previous = None
        for node, receipt in ((self.node.value, invocation.receiver_use), (self.node.slice, invocation.argument_use)):
            if self.environment.source.value_operation(CompactFlowValue(self.context, receipt)).node is not node: raise ValueError('Subscription operand is not its original production')
            if not receipt.position.dominates(invocation.position) or (previous is not None and (not previous.dominates(receipt.position))): raise ValueError('Subscription operands have no original ordered completion')
            previous = receipt.position
    @cached_property
    def receiver(self) -> CapturedReferenceResolution: return self.environment.kernel._read_use(self.invocation.receiver_use, self.context, frozenset())
    @cached_property
    def argument(self) -> CapturedReferenceResolution: return self.environment.kernel._read_use(self.invocation.argument_use, self.context, frozenset())
    @cached_property
    def declaration(self) -> NativeDeclaration: return self.receiver.require_native(self.native_declarations)
    def require_closed(self) -> None: _ = self.completed
    @cached_property
    def completed(self) -> None:
        _ = self.declaration
        self.argument.require_closed()
        self.require_invocation()
    @abstractmethod
    def require_invocation(self) -> None: raise NotImplementedError
    def require_inspected_result(self) -> object:
        self.require_closed()
        raise ValueError('Subscription result hashing or metadata remains unproved')

class BuiltinGenericAliasSubscription(NativeSubscriptionAuthority):
    native_declarations = CPythonCreationBackend.generic_alias_origins
    def require_invocation(self) -> None: NativeCreationBackend.current().require_generic_alias_construction(self.declaration)
    def result(self) -> CapturedReferenceResolution:
        self.require_closed()
        return BuiltinGenericAliasCapture(self)
    def require_inspected_result(self) -> object:
        self.require_closed()
        return self.declaration.declaration[self.inspected_argument.value]

class ClassVariableSubscription(NativeSubscriptionAuthority):
    native_declarations = (CPythonCreationBackend.class_variable,)
    def require_invocation(self) -> None:
        NativeCreationBackend.current().require_classvar_binding(self.inspected_argument)
        self.environment.kernel.effects.require_native_behavior(self)

BuiltinGenericAliasCapture = declare_record('BuiltinGenericAliasCapture', [('authority', 'BuiltinGenericAliasSubscription'), ('native_type', 'ClassVar[type]', GenericAlias)], _bases=(NativeTypeCapture, OpaqueCapturedObjectOperations), eq=False, namespace={'violation': CapturedReferenceViolation.UNPROVED_ACCESS, 'origin': AliasProperty[CapturedReferenceResolution]('authority.receiver'), 'argument': AliasProperty[CapturedReferenceResolution]('authority.argument'), 'require_closed': lambda self: (self.authority.require_closed(), None)[1]})

class NativeArgumentInspection:
    def __init__(self, environment: NativeReferenceEnvironment) -> None: self.environment = environment
    def visit(self, node: ast.AST) -> object:
        if isinstance(node, (ast.Name, ast.Attribute)): return self.environment.require_native(node, NATIVE_BUILTIN_DECLARATIONS).declaration
        if isinstance(node, ast.Constant): return ast.literal_eval(node)
        if isinstance(node, ast.Lambda): return lambda: None
        if isinstance(node, ast.Tuple): return tuple((self.visit(el) for el in node.elts))
        if isinstance(node, ast.List): return [self.visit(el) for el in node.elts]
        if isinstance(node, ast.Subscript):
            op = self.environment.source.node_operation(node, CompactSubscription)
            return self.environment.subscription_authority(self.environment.context_for_owner(op.owner), op.event).require_inspected_result()
        raise ValueError("Native argument has unproved hashing or metadata effects")
