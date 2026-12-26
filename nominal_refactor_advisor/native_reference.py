from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from collections.abc import Callable
from functools import cached_property
from typing import cast
from nominal_refactor_advisor.captured_reference import CapturedReferenceKernel, CapturedReferenceResolution
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.native_call import CallAuthority, NativeCallAuthority
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.native_subscription import BuiltinGenericAliasSubscription
from nominal_refactor_advisor.product_flow import CompactDefinitionTarget, CompactFlowContext, CompactFlowOwner, CompactFunctionCall, CompactMutation, CompactSubscription, SourceFlowOperation, SourceProductFlowProjection

class NativeReferenceEnvironment(ABC):
    context_for_owner = AliasProperty[Callable[[CompactFlowOwner], CompactFlowContext]]('source.context_for_owner')
    source_operation = AliasProperty[Callable[[CompactFlowContext, object], SourceFlowOperation]]('source.source_operation')
    definition_operation = AliasProperty[Callable[[ast.AST], SourceFlowOperation]]('source.definition_operation')
    def require_subscription(self, node: ast.Subscript) -> None:
        operation = self.source.node_operation(node, CompactSubscription)
        self.subscription_authority(self.context_for_owner(operation.owner), operation.event).require_closed()
    def subscription_authority(self, context: CompactFlowContext, invocation: CompactSubscription) -> BuiltinGenericAliasSubscription: return BuiltinGenericAliasSubscription.for_subscription(self, context, invocation)
    def native_call_authority(self, context: CompactFlowContext, call: CompactFunctionCall) -> NativeCallAuthority: return NativeCallAuthority.for_call(self, context, call)
    @cached_property
    def _call_authorities(self) -> dict[SourceFlowOperation, CallAuthority]: return {}
    def call_authority(self, context: CompactFlowContext, call: CompactFunctionCall) -> CallAuthority:
        if (operation := self.source_operation(context, call)) not in self._call_authorities:
            self._call_authorities[operation] = self.kernel._read_use(call.target_use, context, frozenset()).call_authority(self, context, call)
        return self._call_authorities[operation]
    @abstractmethod
    def require_import_operation(self, operation: SourceFlowOperation) -> None: raise NotImplementedError
    @abstractmethod
    def require_discard(self, node: ast.Expr) -> None: raise NotImplementedError
    @abstractmethod
    def require_call(self, node: ast.Call) -> None: raise NotImplementedError
    def definition_result(self, context: CompactFlowContext, binding: CompactMutation[CompactDefinitionTarget]) -> CapturedReferenceResolution:
        self.source_operation(context, binding)
        if not isinstance(binding.target, CompactDefinitionTarget): raise ValueError('Definition result requires an actual definition binding')
        return self.kernel._definition_binding_resolution(context, binding.target.lexical_reference, binding, frozenset())
    def capture_definition(self, node: ast.AST) -> CapturedReferenceResolution: return self.definition_result(self.context_for_owner((operation := self.definition_operation(node)).owner), cast(CompactMutation[CompactDefinitionTarget], operation.event))
    def capture_value(self, node: ast.expr) -> CapturedReferenceResolution: return self.kernel.read_source_value(self.source, node)
    @property
    @abstractmethod
    def source(self) -> SourceProductFlowProjection: raise NotImplementedError
    @property
    @abstractmethod
    def kernel(self) -> CapturedReferenceKernel: raise NotImplementedError
    @abstractmethod
    def require_namespace_write(self, node: ast.Attribute) -> None: raise NotImplementedError
    def require_item_write(self, node: ast.Subscript | ast.AnnAssign) -> None: raise ValueError('Native item write remains unproved')
    def require_return(self, node: ast.Return) -> None: raise ValueError('Source return remains unproved')
    @abstractmethod
    def require_class_creation(self, node: ast.ClassDef) -> None: raise NotImplementedError
    @abstractmethod
    def require_import(self, node: ast.Import | ast.ImportFrom) -> None: raise NotImplementedError
    @abstractmethod
    def require_binding_write(self, node: ast.AST) -> None: raise NotImplementedError
    def capture(self, node: ast.expr) -> CapturedReferenceResolution: return self.kernel.read_source(self.source, node)
    def require_native(self, node: ast.expr, declarations: tuple[NativeDeclaration, ...]) -> NativeDeclaration: return self.capture(node).require_native(declarations)
