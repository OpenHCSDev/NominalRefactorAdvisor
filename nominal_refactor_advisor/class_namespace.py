from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import ClassVar, cast
from nominal_refactor_advisor.ast_tools import ModuleAnnotationEvaluationMode, ParsedModule
from nominal_refactor_advisor.captured_reference import SingleFlowPrefix
from nominal_refactor_advisor.declaration_dependencies import DeclarationDependencyUse, ModuleBindingResolutionPhase, _DeclarationDependencyCollector
from nominal_refactor_advisor.lexical_scopes import _LexicalScopeGuard, LexicalNameResolution, LexicalScopeABC
from nominal_refactor_advisor.native_compilation import NativeCreationBackend
from nominal_refactor_advisor.native_call import NativeDecoratorContract
from nominal_refactor_advisor.product_flow import CompactCallableReferenceUse, CompactDefinitionTarget, CompactEvaluatedResult, CompactFlowPosition, CompactFunctionCall, CompactMutation, CompactSubscription, CompactValueUse, SourceFlowEvaluation, SourceFlowEvent, SourceFlowOperation, SourceProductFlowProjection
from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
from nominal_refactor_advisor.value_expression import LiteralExpressionEffects as LiteralExpressionEffects
from dataclasses import KW_ONLY
from functools import partial

PROMOTABLE_METHOD_DECORATOR_IDENTITIES = frozenset((native.qualified_name for native in NativeDecoratorContract.admitted_native_declarations()))

"""What a method's decorator may resolve to and still promote: a native whose application
contract the decorator chain proves."""

@dataclass(frozen=True)
class ClassNamespaceEffect(ABC):
    node: ast.AST
    use: DeclarationDependencyUse
    _: KW_ONLY
    application_event_types: tuple[type[SourceFlowEvent], ...] = ()
    _fn_application_operations: object = None
    _fn_require_operation: object = None
    _fn_require_closed: object = None
    def earliest_application(self, source: SourceProductFlowProjection, evaluation: SourceFlowEvaluation) -> CompactFlowPosition: return evaluation.entry
    def require_operation(self, environment: NativeReferenceEnvironment, operation: SourceFlowOperation) -> None:
        if self._fn_require_operation is not None: return self._fn_require_operation(self, environment, operation)
        self.require_closed(environment)
    def application_operations(self, site: SourceEffectSite, source: SourceProductFlowProjection) -> tuple[SourceFlowOperation, ...] | None:
        if self._fn_application_operations is not None: return self._fn_application_operations(self, site, source)
        return tuple((operation for operation in source.operations_by_node.get(site.trigger, ()) if isinstance(operation.event, self.application_event_types))) or None
    def executes_at_definition(self, annotation_mode: type[ModuleAnnotationEvaluationMode]) -> bool: return self.use.binding_phase(ModuleBindingResolutionPhase.SOURCE_POSITION, eager_annotations=annotation_mode.annotations_execute_at_declaration) is ModuleBindingResolutionPhase.SOURCE_POSITION
    def require_closed(self, environment: NativeReferenceEnvironment) -> None:
        if self._fn_require_closed is not None: return self._fn_require_closed(self, environment)
        raise NotImplementedError

class DecoratorClassNamespaceEffect(ClassNamespaceEffect):
    node: ast.expr
    application_event_types = (CompactMutation,)
    native_declarations = NativeDecoratorContract.admitted_native_declarations()
    def require_closed(self, environment): return (environment.require_native(self.node, self.native_declarations), None)[1]
@dataclass(frozen=True)
class CallClassNamespaceEffect(ClassNamespaceEffect):
    node: ast.Call
    application_event_types = (CompactFunctionCall,)
    def require_closed(self, environment): return (environment.require_call(self.node), None)[1]
@dataclass(frozen=True)
class SubscriptionClassNamespaceEffect(ClassNamespaceEffect):
    node: ast.Subscript
    application_event_types = (CompactSubscription,)
    def require_closed(self, environment): return (environment.require_subscription(self.node), None)[1]
class ReferenceAccessEffect(ClassNamespaceEffect):
    node: ast.Attribute
    application_event_types = (CompactCallableReferenceUse,)
    def require_closed(self, environment): return (environment.capture(self.node).require_closed(), None)[1]
class NamespaceWriteEffect(ClassNamespaceEffect):
    node: ast.Attribute
    application_event_types = (CompactMutation,)
    def require_closed(self, environment): return (environment.require_namespace_write(self.node), None)[1]
class ItemWriteEffect(ClassNamespaceEffect):
    node: ast.Subscript
    application_event_types = (CompactMutation,)
    def require_closed(self, environment): return (environment.require_item_write(self.node), None)[1]
BindingSourceEffect = partial(ClassNamespaceEffect, application_event_types=(CompactMutation,), _fn_require_closed=lambda self, environment: (environment.require_binding_write(self.node), None)[1])

def _definitionheadereffect_require_operation(self, environment: NativeReferenceEnvironment, operation: SourceFlowOperation) -> None:
    source = environment.source
    definition = source.definition_operation(self.node)
    target: CompactDefinitionTarget = cast(CompactMutation, definition.event).target
    if not isinstance((use := operation.event), CompactValueUse) or not any((original is use for original in target.header_uses)): raise ValueError('Definition input requires its original header receipt')
    if source.source_operation((context := source.context_for_owner(definition.owner)), use) is not operation: raise ValueError('Definition input requires its original source operation')
    environment.kernel._read_use(use, context, frozenset()).require_closed()
def _definitionheadereffect_require_closed(self, environment: NativeReferenceEnvironment) -> None: raise ValueError('Definition headers require their original input operations')
DefinitionHeaderEffect = partial(ClassNamespaceEffect, _fn_application_operations=lambda self, site, source: tuple((source.event_operation(use) for use in cast(CompactMutation, source.definition_operation(self.node).event).target.header_uses)), _fn_require_operation=_definitionheadereffect_require_operation, _fn_require_closed=_definitionheadereffect_require_closed)
class ExpressionStatementEffect(ClassNamespaceEffect):
    node: ast.Expr
    def result(self, source: SourceProductFlowProjection) -> CompactEvaluatedResult:
        if len((results := tuple((operation.event for operation in source.operations_by_node.get(self.node, ()) if isinstance(operation.event, CompactEvaluatedResult))))) != 1:
            raise ValueError('Expression has no unique original evaluated result')
        return results[0]
    def application_operations(self, site: SourceEffectSite, source: SourceProductFlowProjection) -> tuple[SourceFlowOperation, ...] | None: return (result := self.result(source)).destination.use.expression_operations(result, source.operations_by_node.get(site.trigger, ())) or None
    def require_closed(self, environment: NativeReferenceEnvironment) -> None: self.result(environment.source).destination.use.require_expression(environment, self.node)

class AssignmentSourceEffect(ClassNamespaceEffect):
    node: ast.Assign | ast.AnnAssign | ast.NamedExpr
    application_event_types = (CompactEvaluatedResult,)
    def require_operation(self, environment: NativeReferenceEnvironment, operation: SourceFlowOperation) -> None:
        if operation.node is not self.node or not isinstance(operation.event, CompactEvaluatedResult) or environment.source.event_operation(operation.event) is not operation:
            raise ValueError('Assignment requires its original evaluated result')
    def require_closed(self, environment: NativeReferenceEnvironment) -> None: raise ValueError('Assignment requires its original evaluation operation')

class AugmentedAssignmentSourceEffect(ClassNamespaceEffect):
    node: ast.AugAssign
    def application_operations(self, site: SourceEffectSite, source: SourceProductFlowProjection) -> tuple[SourceFlowOperation, ...]:
        if len((operations := tuple((operation for operation in source.operations_by_node.get(self.node.target, ()) if isinstance(operation.event, CompactMutation))))) != 1:
            raise ValueError('Augmented assignment requires one original target mutation')
        return operations
    def require_closed(self, environment: NativeReferenceEnvironment) -> None: raise ValueError('Augmented assignment execution remains unproved')

class AugmentedTargetReadEffect(ClassNamespaceEffect, ABC):
    application_event_types = (CompactCallableReferenceUse,)
    def application_operations(self, site: SourceEffectSite, source: SourceProductFlowProjection) -> tuple[SourceFlowOperation, ...]:
        if len((operations := tuple((operation for operation in source.operations_by_node.get(self.node, ()) if isinstance(operation.event, self.application_event_types))))) != 1:
            raise ValueError('Augmented target read has no original operation')
        return operations

class AugmentedReferenceAccessEffect(AugmentedTargetReadEffect, ReferenceAccessEffect): pass
class AugmentedSubscriptionEffect(AugmentedTargetReadEffect, SubscriptionClassNamespaceEffect): pass
class ReturnSourceEffect(ClassNamespaceEffect):
    node: ast.Return
    application_event_types = (CompactEvaluatedResult,)
    def require_closed(self, environment): return (environment.require_return(self.node), None)[1]

class AnnotationStorageEffect(ItemWriteEffect):
    node: ast.AnnAssign
    def executes_at_definition(self, annotation_mode: type[ModuleAnnotationEvaluationMode]) -> bool: return annotation_mode.stores_variable_annotations_at_definition and super().executes_at_definition(annotation_mode)

class ImportSourceEffect(ClassNamespaceEffect):
    node: ast.Import | ast.ImportFrom
    application_event_types = (CompactMutation,)
    def require_operation(self, environment, operation): return (environment.require_import_operation(operation), None)[1]
    def require_closed(self, environment): return (environment.require_import(self.node), None)[1]
class ClassCreationEffect(ClassNamespaceEffect):
    node: ast.ClassDef
    application_event_types = (CompactMutation,)
    def require_closed(self, environment): return (environment.require_class_creation(self.node), None)[1]

class DictionaryConstructionEffect(ClassNamespaceEffect):
    node: ast.Dict
    def earliest_application(self, source: SourceProductFlowProjection, evaluation: SourceFlowEvaluation) -> CompactFlowPosition:
        if evaluation.node is not self.node: raise ValueError('Dictionary effect requires its original evaluation')
        return super().earliest_application(source, evaluation) if (operand := NativeCreationBackend.current().dictionary_construction_initial_operand(self.node)) is None else source.evaluation_operand_entry(evaluation, operand)
    def require_closed(self, environment: NativeReferenceEnvironment) -> None: NativeCreationBackend.current().require_dictionary_construction(self.node)

LiteralSourceEffect = partial(ClassNamespaceEffect, _fn_require_closed=lambda self, environment: (LiteralExpressionEffects(self.node).require_closed(), None)[1])
def _literaliterationeffect_require_closed(self, environment: NativeReferenceEnvironment) -> None:
    value = LiteralExpressionEffects(self.node).value
    try: iter(value)
    except TypeError as error: raise ValueError('Literal iterator acquisition remains unproved') from error
LiteralIterationEffect = partial(ClassNamespaceEffect, _fn_require_closed=_literaliterationeffect_require_closed)
@dataclass(frozen=True)
class SourceEffectSite:
    trigger: ast.AST
    effects: tuple[ClassNamespaceEffect, ...]
    scope_path: tuple[LexicalScopeABC, ...]
    binding_phase: ModuleBindingResolutionPhase

@dataclass(frozen=True)
class SourceEffectOccurrence(ABC):
    effect: ClassNamespaceEffect
    interval: SingleFlowPrefix
    _: KW_ONLY
    _state: tuple[object, ...] = ()
    _fn_require_closed: object = None
    def require_closed(self, environment: NativeReferenceEnvironment) -> None: return self._fn_require_closed(self, environment)

def OperationEffectOccurrence(effect, interval, operation: SourceFlowOperation) -> SourceEffectOccurrence: return SourceEffectOccurrence(effect=effect, interval=interval, _state=(operation,), _fn_require_closed=lambda self, environment: (self.effect.require_operation(environment, self._state[0]), None)[1])
def EvaluationEffectOccurrence(effect, interval, evaluation: SourceFlowEvaluation) -> SourceEffectOccurrence: return SourceEffectOccurrence(effect=effect, interval=interval, _state=(evaluation,), _fn_require_closed=lambda self, environment: (self.effect.require_closed(environment), None)[1])

@dataclass(frozen=True)
class SourceExecutionEffectEvidence:
    sites: tuple[SourceEffectSite, ...]
    completed_scopes: tuple[LexicalScopeABC, ...]
    def occurrences(self, source: SourceProductFlowProjection, interval: SingleFlowPrefix) -> Iterator[SourceEffectOccurrence]:
        for site, effect in self.definition_effects(source.source_nodes_by_owner[id(interval.context.flow.owner)], source.module):
            if (operations := effect.application_operations(site, source)) is not None:
                for operation in operations:
                    if operation.owner is interval.context.flow.owner and interval.contains(operation.event): yield OperationEffectOccurrence(effect, interval, operation)
                continue
            if not (evaluations := tuple((evaluation for evaluation in source.evaluation_bounds_by_node.get(site.trigger, ()) if evaluation.owner is interval.context.flow.owner))):
                raise ValueError('Source effect has no actual operation or evaluation bound')
            for evaluation in evaluations:
                if interval.may_overlap_positions(effect.earliest_application(source, evaluation), evaluation.exit): yield EvaluationEffectOccurrence(effect, interval, evaluation)
    def definition_effects(self, owner: ast.AST, module: ParsedModule) -> tuple[tuple[SourceEffectSite, ClassNamespaceEffect], ...]:
        annotation_mode = ModuleAnnotationEvaluationMode.from_module(module.module)
        return tuple(((site, effect) for site in self.sites_by_owner.get(owner, ()) for effect in site.effects if effect.executes_at_definition(annotation_mode)))
    @classmethod
    def from_source(cls, root: ast.Module | ast.ClassDef) -> SourceExecutionEffectEvidence:
        collector = _SourceExecutionEffectCollector()
        collector.visit(root)
        return cls(tuple(collector.effect_sites), tuple(collector.completed_scopes))
    @cached_property
    def sites_by_owner(self) -> dict[ast.AST, tuple[SourceEffectSite, ...]]:
        grouped: dict[ast.AST, list[SourceEffectSite]] = {}
        for site in self.sites: grouped.setdefault(site.scope_path[-1].node, []).append(site)
        return {owner: tuple(sites) for owner, sites in grouped.items()}
    def class_evidence(self, owner: ast.ClassDef) -> ClassNamespaceExecutionEvidence:
        if any((site.trigger is owner and site.binding_phase is ModuleBindingResolutionPhase.FINAL_MODULE for site in self.sites)):
            raise ValueError('Class facade requires a source-position entry, not deferred activation')
        namespaces = tuple((namespace for scope in self.completed_scopes if (namespace := scope.execution_namespace) is not None and namespace.node is owner))
        if len(namespaces) != 1: raise ValueError('Class evidence requires one actual completed class scope')
        namespace = namespaces[0]
        return ClassNamespaceExecutionEvidence(frozenset((name for name, resolution in namespace.bindings.items() if resolution is not LexicalNameResolution.EXTERNAL)), tuple((site for site in self.sites if site.binding_phase is ModuleBindingResolutionPhase.SOURCE_POSITION and any((scope.class_declaration is owner for scope in site.scope_path)))))

@dataclass(frozen=True)
class ClassNamespaceExecutionEvidence:
    binding_names: frozenset[str]
    sites: tuple[SourceEffectSite, ...]
    @property
    def effects(self): return tuple((effect for site in self.sites for effect in site.effects))
    @classmethod
    def from_class(cls, owner): return SourceExecutionEffectEvidence.from_source(owner).class_evidence(owner)
    def require_closed(self, bindings, module, owner): return (bindings.native_reference_environment(module).require_class_creation(owner), None)[1]

def _project_class_namespace_effects(trigger: ast.AST, scope: _DeclarationDependencyCollector) -> tuple[ClassNamespaceEffect, ...]:
    use = scope.use
    match trigger:
        case ast.ClassDef(): return (DefinitionHeaderEffect(trigger, use), ClassCreationEffect(trigger, use))
        case ast.Import() | ast.ImportFrom(): return (ImportSourceEffect(trigger, use),)
        case ast.Attribute(): return (ReferenceAccessEffect(trigger, use) if isinstance(trigger.ctx, ast.Load) else NamespaceWriteEffect(trigger, use),)
        case ast.Expr(): return (ExpressionStatementEffect(trigger, use),)
        case ast.Pass() | ast.Delete() | ast.Lambda() | ast.Tuple() | ast.List() | ast.Global() | ast.Nonlocal(): return ()
        case ast.Name(): return () if isinstance(trigger.ctx, ast.Load) else (BindingSourceEffect(trigger, use),)
        case ast.Call(): return (CallClassNamespaceEffect(trigger, use),)
        case ast.Subscript(): return (SubscriptionClassNamespaceEffect(trigger, use) if isinstance(trigger.ctx, ast.Load) else ItemWriteEffect(trigger, use),)
        case ast.Dict(): return (DictionaryConstructionEffect(trigger, use),)
        case ast.FunctionDef() | ast.AsyncFunctionDef(): return (DefinitionHeaderEffect(trigger, use), BindingSourceEffect(trigger, use), *(DecoratorClassNamespaceEffect(d, use) for d in trigger.decorator_list))
        case ast.Assign() | ast.NamedExpr(): return (AssignmentSourceEffect(trigger, use),)
        case ast.AugAssign():
            target_eff: tuple[ClassNamespaceEffect, ...] = (AugmentedReferenceAccessEffect(trigger.target, use),) if isinstance(trigger.target, ast.Attribute) else (AugmentedSubscriptionEffect(trigger.target, use),) if isinstance(trigger.target, ast.Subscript) else ()
            return (*target_eff, AugmentedAssignmentSourceEffect(trigger, use))
        case ast.AnnAssign():
            out: list[ClassNamespaceEffect] = [AssignmentSourceEffect(trigger, use)] if trigger.value is not None else []
            if trigger.simple and scope.scopes[-1].records_variable_annotations: out.append(AnnotationStorageEffect(trigger, use))
            return tuple(out)
        case ast.Return(): return (ReturnSourceEffect(trigger, use),)
        case ast.If() | ast.IfExp(): return (LiteralSourceEffect(trigger.test, use),)
        case ast.GeneratorExp(): return (LiteralIterationEffect(trigger.generators[0].iter, use),)
        case ast.expr() | ast.stmt(): return (LiteralSourceEffect(trigger, use),)
        case _: return ()

class _SourceExecutionEffectCollector(_DeclarationDependencyCollector):
    def __init__(self) -> None:
        super().__init__()
        self.effect_sites: list[SourceEffectSite] = []
        self.completed_scopes: list[LexicalScopeABC] = []
    def visit(self, node: ast.AST) -> None:
        if self.scopes and (effects := _project_class_namespace_effects(node, self)): self.effect_sites.append(SourceEffectSite(node, effects, tuple(self.scopes), self.binding_phase))
        super().visit(node)
    def _scope(self, scope: LexicalScopeABC) -> _CompletedScopeGuard: return _CompletedScopeGuard(self.scopes, scope, self.completed_scopes)

class _CompletedScopeGuard(_LexicalScopeGuard):
    __slots__ = ('_completed',)
    def __init__(self, scopes: list[LexicalScopeABC], scope: LexicalScopeABC, completed: list[LexicalScopeABC]) -> None:
        super().__init__(scopes, scope)
        self._completed = completed
    def __exit__(self, exc_type: type[BaseException] | None, exc_val: BaseException | None, exc_tb: object) -> None:
        self._scopes.pop()
        if exc_type is None: self._completed.append(self._scope)
