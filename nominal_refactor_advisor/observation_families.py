"""Source-visible observation specs and their collected families."""

from __future__ import annotations
from nominal_refactor_advisor.class_families.declarative import declare_member

import ast
import builtins
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from typing import Callable, ClassVar, Generic, TypeVar

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    optional_values,
)
from nominal_refactor_advisor.ast_projection import (
    ExpressionReference,
    ShallowAstNodeProbe,
)
from nominal_refactor_advisor.ast_tools import ParsedModuleSet
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_index import (
    CompactModuleClassHeader,
    CompactModuleClassProjection,
    ModuleImportBindings,
    ModuleNominalBindingAuthority,
    NominalReferences,
    ModuleNominalBindingSnapshot,
    _module_type_aliases,
    module_import_names,
    import_aliases_map,
)
from nominal_refactor_advisor.declared_family import DECLARED_NAME
from nominal_refactor_advisor.foreign_family import AssignmentStatement, FunctionDefinition
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.lexical_bindings import (
    LEXICAL_SCOPE_BINDING_AUTHORITY,
    ImportBoundNameProjection,
    ScopeBindingCollector,
)
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.export_tools import (
    PublicExportPolicy,
    derive_public_exports,
)
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex

from nominal_refactor_advisor.observation_shapes import (
    BuilderCallShape,
    DynamicMethodInjectionObservation,
    FieldObservation,
    ClassIdentityTestShape,
    DeclaredNameTestShape,
    ForeignSubject,
    BinaryOperandSubject,
    ForeignUnionSubject,
    ForeignObjectProducerSubject,
    NoBranchSubject,
    OwnClassBoundaryCoercerSubject,
    SubjectReading,
    TypeTestModule,
    TypeTestShape,
    LiteralDispatchObservation,
    LiteralKind,
    ModuleExpressionShape,
    RegistrationShape,
    SentinelTypeObservation,
)

from nominal_refactor_advisor.annotation_semantics import (
    NominalAnnotationSourceAuthority,
)
from nominal_refactor_advisor.class_index import (
    CLASS_METHOD_DECORATOR,
    STATIC_METHOD_DECORATOR,
)
from nominal_refactor_advisor.ast_tools import (
    AstNameFamily,
    AssignObservationSpec,
    AutoRegisterMeta,
    AutoRegisteredModuleShapeSpec,
    ClassAstObservation,
    CLASS_OBSERVATION_PROJECTION,
    CollectedFamily,
    ContextHelperShapeSpec,
    FunctionObservationSpec,
    ParsedModule,
    RegisteredSpecCollectedFamily,
    ScopedAstObservation,
    SharedRegistryRootBase,
    ShapeEmission,
    SingleSpecCollectedFamily,
    SourceModule,
    REGISTRATION_CALL_FAMILY,
    REGISTRATION_DECORATOR_FAMILY,
    _builder_call_shape,
    _class_body_field_observation,
    _class_name_from_expr,
    _dynamic_method_injection_observations,
    root_agnostic_expression_fingerprint,
    _init_field_observations,
    _inline_literal_dispatch_observations_for_kind,
    _iter_attribute_family_calls,
    _iter_class_decorator_family_calls,
    _known_class_family,
    _literal_dispatch_observations_for_kind,
    _registration_key_fingerprint,
    _sentinel_type_observation,
    _sentinel_type_usage_observations,
)
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin

FamilyItemT = TypeVar("FamilyItemT")


class ObservationFamily(CollectedFamily[FamilyItemT], Generic[FamilyItemT]):
    """Registry root for observation families derived from observation specs."""

    _registry_root = True


class ShapeFamily(CollectedFamily[FamilyItemT], Generic[FamilyItemT]):
    """Registry root for structural shape families derived from shape specs."""

    _registry_root = True


class _TypedLiteralKindContract:
    """Shared literal-kind discriminator for literal observation families and specs."""

    literal_kind: ClassVar[LiteralKind]


class TypedLiteralObservationFamily(
    _TypedLiteralKindContract,
    ObservationFamily[LiteralDispatchObservation],
):
    """Observation family root specialized by a literal-kind discriminator."""

    _registry_skip = True
    item_type = LiteralDispatchObservation
    spec_root: ClassVar[type[AutoRegisteredModuleShapeSpec[LiteralDispatchObservation]]]

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[LiteralDispatchObservation]:
        return cls.spec_root().collect(parsed_module)


class BuilderCallShapeSpec(ContextHelperShapeSpec[BuilderCallShape]):
    """Collect builder-call shapes through the canonical AST helper."""

    node_type = ast.Call
    shape_helper = staticmethod(_builder_call_shape)


_BUILDER_CALL_SHAPE_SPEC = BuilderCallShapeSpec()


class ScopeFilteredFunctionObservationSpec(
    FunctionObservationSpec[FamilyItemT], Generic[FamilyItemT]
):
    @abstractmethod
    def build_scoped_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        raise NotImplementedError


class ModuleOnlyFunctionObservationSpec(
    ScopeFilteredFunctionObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_from_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        return observation.emit_module_function(self, parsed_module, function)


class ClassOnlyFunctionObservationSpec(
    ScopeFilteredFunctionObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_from_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        return observation.emit_class_function(self, parsed_module, function)


class ScopeFilteredAssignObservationSpec(
    AssignObservationSpec[FamilyItemT], Generic[FamilyItemT]
):
    @abstractmethod
    def build_scoped_assign(
        self,
        parsed_module: ParsedModule,
        node: ast.Assign,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        raise NotImplementedError


class ModuleOnlyAssignObservationSpec(
    ScopeFilteredAssignObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_from_assign(
        self,
        parsed_module: ParsedModule,
        node: ast.Assign,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        return observation.emit_module_assign(self, parsed_module, node)


class FunctionAcceptanceMixin(ABC):
    def accepts_function(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> bool:
        del function, observation
        return True


class ShapeHelperBackedSpec(Generic[FamilyItemT], ABC):
    shape_helper: ClassVar[Callable[..., ShapeEmission[FamilyItemT] | None]]

    @staticmethod
    def wrap_helper_result(
        value: ShapeEmission[FamilyItemT] | None,
    ) -> ShapeEmission[FamilyItemT] | None:
        return value


class HelperBackedFunctionObservationSpec(
    FunctionAcceptanceMixin,
    ShapeHelperBackedSpec[FamilyItemT],
    FunctionObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_from_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        if not self.accepts_function(function, observation):
            return None
        return type(self).wrap_helper_result(
            type(self).shape_helper(parsed_module, function)
        )


class HelperBackedScopedFunctionObservationSpec(
    FunctionAcceptanceMixin,
    ShapeHelperBackedSpec[FamilyItemT],
    ScopeFilteredFunctionObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_scoped_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        if not self.accepts_function(function, observation):
            return None
        return type(self).wrap_helper_result(
            type(self).shape_helper(parsed_module, function)
        )


class ClassNamedFunctionHelperObservationSpec(
    ShapeHelperBackedSpec[FamilyItemT],
    ClassOnlyFunctionObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_scoped_function(
        self,
        parsed_module: ParsedModule,
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        class_name = observation.class_name
        if class_name is None:
            return None
        return type(self).wrap_helper_result(
            type(self).shape_helper(parsed_module, class_name, function)
        )


class HelperBackedScopedAssignObservationSpec(
    ShapeHelperBackedSpec[FamilyItemT],
    ScopeFilteredAssignObservationSpec[FamilyItemT],
    Generic[FamilyItemT],
):
    def build_scoped_assign(
        self,
        parsed_module: ParsedModule,
        node: ast.Assign,
        observation: ScopedAstObservation,
    ) -> ShapeEmission[FamilyItemT] | None:
        del observation
        return type(self).shape_helper(parsed_module, node)


class SentinelTypeObservationSpec(
    AutoRegisteredModuleShapeSpec[SentinelTypeObservation]
):
    _registry_root = True


class SentinelTypeAssignmentObservationSpec(
    SentinelTypeObservationSpec,
    ModuleOnlyAssignObservationSpec[SentinelTypeObservation],
    HelperBackedScopedAssignObservationSpec[SentinelTypeObservation],
):
    shape_helper = staticmethod(_sentinel_type_observation)


class DynamicMethodInjectionObservationSpec(
    AutoRegisteredModuleShapeSpec[DynamicMethodInjectionObservation],
    FunctionObservationSpec[DynamicMethodInjectionObservation],
):
    _registry_root = True


class StandardDynamicMethodInjectionObservationSpec(
    DynamicMethodInjectionObservationSpec,
    HelperBackedFunctionObservationSpec[DynamicMethodInjectionObservation],
):
    shape_helper = staticmethod(_dynamic_method_injection_observations)


class SentinelTypeUsageObservationSpec(SentinelTypeObservationSpec):
    def collect(self, parsed_module: ParsedModule) -> list[SentinelTypeObservation]:
        return list(_sentinel_type_usage_observations(parsed_module))


class TypedLiteralObservationSpec(
    _TypedLiteralKindContract,
    AutoRegisteredModuleShapeSpec[LiteralDispatchObservation],
):
    _registry_skip = True
    _kind_collector: ClassVar[
        Callable[[ParsedModule, LiteralKind], Sequence[LiteralDispatchObservation]]
    ]

    def collect(self, parsed_module: ParsedModule) -> list[LiteralDispatchObservation]:
        return list(
            type(self)._kind_collector(parsed_module, type(self).literal_kind)
        )

    @classmethod
    def registered_specs_for_literal_type(
        cls, literal_type: type[str] | type[int] | None = None
    ) -> tuple[TypedLiteralObservationSpec, ...]:
        specs = tuple(
            (
                spec
                for spec in cls.registered_specs()
                if isinstance(spec, TypedLiteralObservationSpec)
            )
        )
        if literal_type is None:
            return specs
        return tuple(
            spec
            for spec in specs
            if type(spec).literal_kind.literal_type is literal_type
        )


LiteralDispatchObservationSpec = declare_member('LiteralDispatchObservationSpec', (TypedLiteralObservationSpec,), _registry_root=True, _kind_collector=staticmethod(_literal_dispatch_observations_for_kind))


InlineLiteralDispatchObservationSpec = declare_member('InlineLiteralDispatchObservationSpec', (TypedLiteralObservationSpec,), _registry_root=True, _kind_collector=staticmethod(_inline_literal_dispatch_observations_for_kind))


_NATIVE_REGISTRATION_QUERY = """
(class_definition name: (identifier) @class_name)
(assignment
    left: (subscript) @target
    right: (identifier) @assigned_class) @assignment
((call
    function: (attribute attribute: (identifier) @method)
    arguments: (argument_list . (identifier) @called_class)) @call
    (#any-of? @method "register" "add" "register_class" "register_type"))
((decorated_definition
    (decorator (call function: (identifier) @decorator_method))
    definition: (class_definition)) @decorated
    (#any-of? @decorator_method
        "register" "add" "register_class" "register_type" "auto_register"))
((decorated_definition
    (decorator
        (call function: (attribute attribute: (identifier) @decorator_method)))
    definition: (class_definition)) @decorated
    (#any-of? @decorator_method
        "register" "add" "register_class" "register_type" "auto_register"))
"""


def _native_registration_shapes(
    source_module: SourceModule,
    syntax_index: NativePythonSyntaxIndex,
) -> list[RegistrationShape] | None:
    """Recover registration shapes natively, falling back on any uncertainty."""

    if not syntax_index.is_complete:
        return None
    captures = syntax_index.captures(_NATIVE_REGISTRATION_QUERY)
    try:
        class_names = {
            syntax_index.source_for(node).decode("utf-8")
            for node in captures.get("class_name", ())
        }
        known_class_family = AstNameFamily(frozenset(class_names))
        assignments: list[RegistrationShape] = []
        for syntax_node in sorted(
            captures.get("assignment", ()),
            key=lambda node: node.start_byte,
        ):
            statement = syntax_index.statement_for(syntax_node)
            if not isinstance(statement, ast.Assign) or not isinstance(
                statement.value, ast.Name
            ):
                return None
            if statement.value.id not in class_names:
                continue
            for target in statement.targets:
                registry_name = ExpressionReference.decoded(target).terminal_name
                key_fingerprint = _registration_key_fingerprint(target)
                if registry_name is None or key_fingerprint is None:
                    continue
                assignments.append(
                    RegistrationShape.from_assignment(
                        source_module,  # type: ignore[arg-type]
                        statement,
                        registry_name,
                        key_fingerprint,
                    )
                )

        calls: list[RegistrationShape] = []
        for syntax_node in sorted(
            captures.get("call", ()),
            key=lambda node: (node.start_point.row, node.start_byte),
        ):
            node = syntax_index.expression_for(syntax_node)
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in REGISTRATION_CALL_FAMILY.names
                and node.args
            ):
                return None
            class_name = _class_name_from_expr(node.args[0], known_class_family)
            registry_name = ExpressionReference.decoded(node.func.value).terminal_name
            if class_name is None or registry_name is None:
                continue
            key_source = node.args[1] if len(node.args) >= 2 else node.args[0]
            calls.append(
                RegistrationShape.from_registration_call(
                    source_module,  # type: ignore[arg-type]
                    node,
                    registry_name,
                    class_name,
                    root_agnostic_expression_fingerprint(key_source),
                )
            )

        decorators: list[RegistrationShape] = []
        decorated_nodes = {
            (node.start_byte, node.end_byte): node
            for node in captures.get("decorated", ())
        }
        for syntax_node in sorted(
            decorated_nodes.values(),
            key=lambda node: (node.start_point.row, node.start_byte),
        ):
            statement = syntax_index.statement_for(syntax_node)
            if not isinstance(statement, ast.ClassDef):
                return None
            for decorator in statement.decorator_list:
                if not (
                    isinstance(decorator, ast.Call)
                    and ExpressionReference.decoded(decorator.func).terminal_name
                    in REGISTRATION_DECORATOR_FAMILY.names
                    and decorator.args
                ):
                    continue
                registry_name = ExpressionReference.decoded(
                    decorator.args[0]
                ).terminal_name
                if registry_name is None:
                    continue
                key_expression = (
                    decorator.args[1]
                    if len(decorator.args) >= 2
                    else ast.Constant(value=statement.name)
                )
                decorators.append(
                    RegistrationShape.from_decorator(
                        source_module,  # type: ignore[arg-type]
                        statement,
                        decorator,
                        registry_name,
                        root_agnostic_expression_fingerprint(key_expression),
                    )
                )
        factory_shapes = _factory_decorator_registration_shapes(
            source_module,
            (
                *(
                    syntax_index.statement_for(node)
                    for node in syntax_index.top_level_assignment_statements()
                ),
                *(
                    syntax_index.function_for(node)
                    for node in syntax_index.top_level_functions()
                ),
                *(
                    syntax_index.class_for(node)
                    for node in syntax_index.top_level_classes()
                ),
            ),
        )
        return [*assignments, *calls, *decorators, *factory_shapes]
    except (SyntaxError, UnicodeDecodeError, ValueError, TypeError):
        return None


class StringLiteralDispatchObservationSpec(LiteralDispatchObservationSpec):
    literal_kind = LiteralKind.STRING


class NumericLiteralDispatchObservationSpec(LiteralDispatchObservationSpec):
    literal_kind = LiteralKind.NUMERIC


class InlineStringLiteralDispatchObservationSpec(InlineLiteralDispatchObservationSpec):
    literal_kind = LiteralKind.STRING


class RegistrationShapeSpec(AutoRegisteredModuleShapeSpec[RegistrationShape]):
    _registry_root = True


class KnownClassFamilyShapeSpec(RegistrationShapeSpec):
    def collect(self, parsed_module: ParsedModule) -> list[RegistrationShape]:
        return self.collect_with_known_class_family(
            parsed_module, _known_class_family(parsed_module)
        )

    @abstractmethod
    def collect_with_known_class_family(
        self, parsed_module: ParsedModule, known_class_family: AstNameFamily
    ) -> list[RegistrationShape]:
        raise NotImplementedError


class AssignmentRegistrationShapeSpec(KnownClassFamilyShapeSpec):
    def collect_with_known_class_family(
        self,
        parsed_module: ParsedModule,
        known_class_family: AstNameFamily,
    ) -> list[RegistrationShape]:
        shapes: list[RegistrationShape] = []
        for _node_index, node in parsed_module.syntax_index.indexed_nodes_of_type(ast.Assign):
            if not isinstance(node.value, ast.Name):
                continue
            if known_class_family.matching_name(node.value) is None:
                continue
            for target in node.targets:
                registry_name = ExpressionReference.decoded(target).terminal_name
                if registry_name is None:
                    continue
                key_fingerprint = _registration_key_fingerprint(target)
                if key_fingerprint is None:
                    continue
                shapes.append(
                    RegistrationShape.from_assignment(
                        parsed_module, node, registry_name, key_fingerprint
                    )
                )
        return shapes


class CallRegistrationShapeSpec(KnownClassFamilyShapeSpec):
    def collect_with_known_class_family(
        self,
        parsed_module: ParsedModule,
        known_class_family: AstNameFamily,
    ) -> list[RegistrationShape]:
        shapes: list[RegistrationShape] = []
        for observation in _iter_attribute_family_calls(
            parsed_module, REGISTRATION_CALL_FAMILY
        ):
            node = observation.call
            assert isinstance(node.func, ast.Attribute)
            registry_name = ExpressionReference.decoded(node.func.value).terminal_name
            if registry_name is None:
                continue
            if not node.args:
                continue
            class_name = _class_name_from_expr(node.args[0], known_class_family)
            if class_name is None:
                continue
            key_source = node.args[1] if len(node.args) >= 2 else node.args[0]
            key_fingerprint = root_agnostic_expression_fingerprint(key_source)
            shapes.append(
                RegistrationShape.from_registration_call(
                    parsed_module, node, registry_name, class_name, key_fingerprint
                )
            )
        return shapes


class DecoratorRegistrationShapeSpec(RegistrationShapeSpec):
    def collect(self, parsed_module: ParsedModule) -> list[RegistrationShape]:
        shapes: list[RegistrationShape] = []
        for node, decorator, _matched_name in _iter_class_decorator_family_calls(
            parsed_module, REGISTRATION_DECORATOR_FAMILY
        ):
            if not decorator.args:
                continue
            registry_name = ExpressionReference.decoded(decorator.args[0]).terminal_name
            if registry_name is None:
                continue
            key_expr = (
                decorator.args[1]
                if len(decorator.args) >= 2
                else ast.Constant(value=node.name)
            )
            shapes.append(
                RegistrationShape.from_decorator(
                    parsed_module,
                    node,
                    decorator,
                    registry_name,
                    root_agnostic_expression_fingerprint(key_expr),
                )
            )
        return shapes


@dataclass(frozen=True)
class RegistryMutatingDecoratorFactory:
    """Source-proved decorator factory that writes a class into a registry."""

    function_name: str
    registry_name: str
    key_parameter_index: int

    @classmethod
    def from_function(
        cls,
        function: ast.FunctionDef,
        registry_names: frozenset[str],
    ) -> RegistryMutatingDecoratorFactory | None:
        parameters = (*function.args.posonlyargs, *function.args.args)
        parameter_names = tuple(parameter.arg for parameter in parameters)
        nested_functions = tuple(
            statement
            for statement in function.body
            if isinstance(statement, ast.FunctionDef)
        )
        returned_factory_names = {
            statement.value.id
            for statement in function.body
            if isinstance(statement, ast.Return)
            and isinstance(statement.value, ast.Name)
        }
        nested_function = next(
            (
                candidate
                for candidate in nested_functions
                if candidate.name in returned_factory_names
            ),
            None,
        )
        if nested_function is None:
            return None
        registered_parameters = (
            *nested_function.args.posonlyargs,
            *nested_function.args.args,
        )
        if not registered_parameters:
            return None
        registered_parameter_name = registered_parameters[0].arg
        returns_registered_class = any(
            isinstance(statement, ast.Return)
            and isinstance(statement.value, ast.Name)
            and statement.value.id == registered_parameter_name
            for statement in nested_function.body
        )
        if not returns_registered_class:
            return None
        for statement in nested_function.body:
            if not (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Subscript)
                and isinstance(statement.targets[0].value, ast.Name)
                and statement.targets[0].value.id in registry_names
                and isinstance(statement.targets[0].slice, ast.Name)
                and statement.targets[0].slice.id in parameter_names
                and isinstance(statement.value, ast.Name)
                and statement.value.id == registered_parameter_name
            ):
                continue
            key_parameter_name = statement.targets[0].slice.id
            return cls(
                function_name=function.name,
                registry_name=statement.targets[0].value.id,
                key_parameter_index=parameter_names.index(key_parameter_name),
            )
        return None

    def shape_for_class(
        self,
        parsed_module: ParsedModule | SourceModule,
        node: ast.ClassDef,
    ) -> RegistrationShape | None:
        decorator = next(
            (
                decorator
                for decorator in node.decorator_list
                if isinstance(decorator, ast.Call)
                and ExpressionReference.decoded(decorator.func).terminal_name
                == self.function_name
                and len(decorator.args) > self.key_parameter_index
            ),
            None,
        )
        if decorator is None:
            return None
        key_expression = decorator.args[self.key_parameter_index]
        return RegistrationShape.from_factory_decorator(
            parsed_module,
            node,
            self.registry_name,
            ast.unparse(key_expression),
            root_agnostic_expression_fingerprint(key_expression),
        )


def _factory_decorator_registration_shapes(
    parsed_module: ParsedModule | SourceModule,
    statements: Sequence[ast.stmt],
) -> tuple[RegistrationShape, ...]:
    registry_names = frozenset(
        registry_name
        for statement in statements
        if (
            registry_name := _empty_registry_declaration_name(statement)
        )
        is not None
    )
    factories = tuple(
        factory
        for statement in statements
        if isinstance(statement, ast.FunctionDef)
        and (
            factory := RegistryMutatingDecoratorFactory.from_function(
                statement,
                registry_names,
            )
        )
        is not None
    )
    return tuple(
        shape
        for statement in statements
        if isinstance(statement, ast.ClassDef)
        for factory in factories
        if (shape := factory.shape_for_class(parsed_module, statement)) is not None
    )


def _empty_registry_declaration_name(statement: ast.stmt) -> str | None:
    match statement:
        case ast.Assign(targets=[ast.Name(id=name)], value=ast.Dict(keys=[])):
            return name
        case ast.AnnAssign(target=ast.Name(id=name), value=ast.Dict(keys=[])):
            return name
        case _:
            return None


class FactoryDecoratorRegistrationShapeSpec(RegistrationShapeSpec):
    """Collect registry writes hidden behind a source-proved decorator factory."""

    def collect(self, parsed_module: ParsedModule) -> list[RegistrationShape]:
        return list(
            _factory_decorator_registration_shapes(
                parsed_module,
                parsed_module.module.body,
            )
        )


class FieldObservationSpec(AutoRegisteredModuleShapeSpec[FieldObservation]):
    _registry_root = True


class ClassObservationSpec(FieldObservationSpec):
    def collect(self, parsed_module: ParsedModule) -> list[FieldObservation]:
        observations: list[FieldObservation] = []
        for class_observation in CLASS_OBSERVATION_PROJECTION.project(parsed_module):
            observations.extend(
                self.collect_for_class(parsed_module, class_observation)
            )
        return observations

    @abstractmethod
    def collect_for_class(
        self, parsed_module: ParsedModule, class_observation: ClassAstObservation
    ) -> list[FieldObservation]:
        raise NotImplementedError


class DataclassBodyFieldObservationSpec(ClassObservationSpec):
    def collect_for_class(
        self,
        parsed_module: ParsedModule,
        class_observation: ClassAstObservation,
    ) -> list[FieldObservation]:
        observations: list[FieldObservation] = []
        for stmt in class_observation.node.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                continue
            field_observation = _class_body_field_observation(
                parsed_module,
                class_observation.node.name,
                class_observation.is_dataclass_family,
                stmt,
            )
            if field_observation is not None:
                observations.append(field_observation)
        return observations


class InitAssignmentFieldObservationSpec(ClassObservationSpec):
    def collect_for_class(
        self,
        parsed_module: ParsedModule,
        class_observation: ClassAstObservation,
    ) -> list[FieldObservation]:
        observations: list[FieldObservation] = []
        for stmt in class_observation.node.body:
            if not isinstance(stmt, ast.FunctionDef) or stmt.name != "__init__":
                continue
            observations.extend(
                _init_field_observations(
                    parsed_module,
                    class_observation.node.name,
                    class_observation.is_dataclass_family,
                    stmt,
                )
            )
        return observations


class BuilderCallShapeFamily(
    SingleSpecCollectedFamily[BuilderCallShape], ShapeFamily[BuilderCallShape]
):
    item_type = BuilderCallShape
    spec = _BUILDER_CALL_SHAPE_SPEC


class SentinelTypeObservationFamily(
    RegisteredSpecCollectedFamily[SentinelTypeObservation],
    ObservationFamily[SentinelTypeObservation],
):
    item_type = SentinelTypeObservation
    spec_root = SentinelTypeObservationSpec


class DynamicMethodInjectionObservationFamily(
    RegisteredSpecCollectedFamily[DynamicMethodInjectionObservation],
    ObservationFamily[DynamicMethodInjectionObservation],
):
    item_type = DynamicMethodInjectionObservation
    spec_root = DynamicMethodInjectionObservationSpec


StringLiteralDispatchObservationFamily = declare_member('StringLiteralDispatchObservationFamily', (TypedLiteralObservationFamily,), spec_root=StringLiteralDispatchObservationSpec, literal_kind=StringLiteralDispatchObservationSpec.literal_kind)
NumericLiteralDispatchObservationFamily = declare_member('NumericLiteralDispatchObservationFamily', (TypedLiteralObservationFamily,), spec_root=NumericLiteralDispatchObservationSpec, literal_kind=NumericLiteralDispatchObservationSpec.literal_kind)
InlineStringLiteralDispatchObservationFamily = declare_member('InlineStringLiteralDispatchObservationFamily', (TypedLiteralObservationFamily,), spec_root=InlineStringLiteralDispatchObservationSpec, literal_kind=InlineStringLiteralDispatchObservationSpec.literal_kind)


def _reads_only_modules(node: ast.AST, module_names: frozenset[str]) -> bool:
    """Whether an expression is computed from imported modules and constants only."""

    match node:
        case ast.Constant():
            return True
        case ast.Name(id=name, ctx=ast.Load()):
            return name in module_names
        case ast.Attribute(value=value, ctx=ast.Load()):
            return _reads_only_modules(value, module_names)
        case ast.Subscript(value=value, slice=index, ctx=ast.Load()):
            return _reads_only_modules(value, module_names) and _is_constant_index(
                index
            )
        case ast.Tuple(elts=elements, ctx=ast.Load()):
            return all(_reads_only_modules(item, module_names) for item in elements)
        case ast.Compare(left=left, comparators=comparators):
            return all(
                _reads_only_modules(item, module_names)
                for item in (left, *comparators)
            )
    return False


def _is_constant_index(index: ast.AST) -> bool:
    match index:
        case ast.Constant():
            return True
        case ast.Slice(lower=lower, upper=upper, step=step):
            return all(
                bound is None or isinstance(bound, ast.Constant)
                for bound in (lower, upper, step)
            )
        case ast.Tuple(elts=elements):
            return all(isinstance(item, ast.Constant) for item in elements)
    return False


_RUNTIME_PROCESS_STATE_MODULE_ATTRS: frozenset[tuple[str, str]] = frozenset(
    {
        ("sys", "argv"),
        ("os", "environ"),
        ("os", "environb"),
    }
)
_RUNTIME_PLATFORM_MODULE_ATTRS = frozenset(
    {
        ("sys", "platform"),
        ("sys", "version_info"),
        ("os", "name"),
    }
)


def _is_runtime_platform_compare(
    node: ast.Compare,
    module_targets: Mapping[str, str],
) -> bool:
    """Whether `node` is a stdlib OS/platform predicate like `sys.platform != 'win32'` or `os.name == 'nt'`."""

    reads = [
        (module_targets.get(projection[0]), projection[1])
        for item in ast.walk(node)
        if (projection := ExpressionReference.decoded(item).attribute_projection)
        is not None
    ]
    return bool(reads) and all(
        read in _RUNTIME_PLATFORM_MODULE_ATTRS for read in reads
    )


def _is_runtime_process_state_subscript(
    node: ast.AST,
    module_targets: Mapping[str, str],
) -> bool:
    """Whether `node` indexes live process CLI arguments or environment mappings."""

    match node:
        case ast.Subscript(
            value=ast.Attribute(value=ast.Name(id=local_name), attr=attr)
        ):
            target = module_targets.get(local_name)
            return target is not None and (target, attr) in _RUNTIME_PROCESS_STATE_MODULE_ATTRS
    return False


def _module_expression_shapes(
    parsed_module: ParsedModule,
) -> list[ModuleExpressionShape]:
    """Collect maximal pure composite module-attribute expressions.

    A bare dotted module path (`torch.nn.Module`, `urllib.error.HTTPError`,
    `pytest.mark.asyncio`, `sys.float_info.min`) already references its one
    canonical declaration; live process inputs (`sys.argv[...]`,
    `os.environ[...]`) and stdlib OS/platform guards (`sys.platform != 'win32'`,
    `os.name == 'nt'`) vary per host rather than restating a domain constant.
    Only composite tuples, constant-indexed subscripts over module constants,
    and comparisons over module attributes are collected. Type-position subtrees
    (annotations, explicit aliases and type parameters), callees and subscript
    indices or type arguments (`tuple[ast.expr, ...]`) are not runtime values.
    """

    module_names = module_import_names(parsed_module)
    if not module_names:
        return []
    module_targets = {
        local_name: binding.qualified_name
        for local_name, binding in parsed_module.fact(
            ModuleImportBindings
        ).bindings.items()
        if binding.kind.binds_module
    }
    index = parsed_module.syntax_index
    shapes: list[ModuleExpressionShape] = []
    candidate_nodes = sorted(
        (
            *index.indexed_nodes_of_type(ast.Tuple),
            *(
                (sub_index, sub_node)
                for sub_index, sub_node in index.indexed_nodes_of_type(ast.Subscript)
                if not _is_runtime_process_state_subscript(sub_node, module_targets)
            ),
            *(
                (cmp_index, cmp_node)
                for cmp_index, cmp_node in index.indexed_nodes_of_type(ast.Compare)
                if not _is_runtime_platform_compare(cmp_node, module_targets)
            ),
        )
    )
    for node_index, node in candidate_nodes:
        if node_index in index.type_expression_node_indices:
            continue
        attribute_reads = sum(
            isinstance(item, ast.Attribute) for item in ast.walk(node)
        )
        if attribute_reads < 1:
            continue
        if not _reads_only_modules(node, module_names):
            continue
        parent = index.parent_node(node_index)
        match parent:
            case ast.Call(func=callee) if callee is node:
                continue
            case ast.Subscript(slice=argument) if argument is node:
                continue
        if parent is not None and _reads_only_modules(parent, module_names):
            continue
        shapes.append(
            ModuleExpressionShape(
                file_path=parsed_module.file_path,
                lineno=node.lineno,
                symbol=index.lexical_symbol(node_index),
                expression_key=ast.dump(node, include_attributes=False),
                expression_text=ast.unparse(node),
            )
        )
    return shapes


class ModuleExpressionShapeFamily(ShapeFamily[ModuleExpressionShape]):
    item_type = ModuleExpressionShape
    report_presence_predicate = staticmethod(lambda items, config: bool(items))

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[ModuleExpressionShape]:
        return _module_expression_shapes(parsed_module)


@dataclass(frozen=True)
class TypeArgumentResolver:
    """Resolve an `isinstance` type argument to qualified class names, fail closed.

    Names resolve through the module's final import and builtin bindings; a
    tuple, a `|` union, or a once-assigned module-level alias of either expands
    to its members. Anything unresolved or shadowed in an enclosing function
    makes the whole site unresolved.
    """

    parsed_module: ParsedModule
    _scope_cache: dict[tuple[int, ...], EnclosingScope] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _function_bindings_cache: dict[
        int, tuple[frozenset[str], dict[str, tuple[str | None, ...]]]
    ] = field(default_factory=dict, init=False, repr=False, compare=False)

    _subject_bindings: dict[int, ScopeBindingCollector] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def subject_bindings(
        self, function: FunctionDefinition
    ) -> ScopeBindingCollector:
        """The lexical authority's bindings, collected once per enclosing function."""

        key = id(function)
        if key not in self._subject_bindings:
            collector = ScopeBindingCollector()
            for statement in function.body:
                collector.visit(statement)
            self._subject_bindings[key] = collector
        return self._subject_bindings[key]

    def expression_ancestors(self, expression: ast.expr) -> tuple[ast.AST, ...]:
        """An expression's exact lexical path in this module's existing syntax tree."""

        return tuple(reversed(tuple(self._ancestors(
            self.parsed_module.syntax_index.parent_by_node, expression
        ))))

    def local_assignment_at(
        self, read: ast.Name, ancestors: Sequence[ast.AST]
    ) -> AssignmentStatement | None:
        """The sole simple local assignment reaching this read, when proved unique.

        `bound_once` owns loop-carried bindings, deferred reads and nonlocal
        mutation. Its unique reaching binding must also precede this read; a
        later annotation is not evidence for the earlier value.
        """

        if not LEXICAL_SCOPE_BINDING_AUTHORITY.bound_once(read, ancestors):
            return None
        functions = tuple(FunctionDefinition.within(ancestors))
        if not functions:
            return None
        function = functions[-1]
        if read.id in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(function):
            return None
        bindings = self.subject_bindings(function).binding_nodes.get(read.id, ())
        preceding = tuple(
            node for node in bindings
            if LEXICAL_SCOPE_BINDING_AUTHORITY.reaches(node, read, ())
        )
        if len(preceding) != 1:
            return None
        return self.simple_assignment_for(preceding[0])

    def simple_assignment_for(
        self, binding: ast.AST
    ) -> AssignmentStatement | None:
        """Decode a simple name binding; destructuring and other bindings stay open."""

        parent = self.parsed_module.syntax_index.parent_by_node.get(binding)
        assignment = AssignmentStatement.decoded(parent)
        if assignment is not None and assignment.targets == (binding,):
            return assignment
        return None

    @cached_property
    def module_bindings(self) -> ScopeBindingCollector:
        """One lexical declaration map for module-level callable provenance."""

        collector = ScopeBindingCollector()
        for statement in self.parsed_module.module.body:
            collector.visit(statement)
        return collector

    @cached_property
    def snapshot(self) -> ModuleNominalBindingSnapshot:
        return ModuleNominalBindingAuthority(self.parsed_module).snapshot_before(None)

    @cached_property
    def aliases(self) -> dict[str, ast.expr]:
        """Once-assigned module-level names whose value is a collection of types:
        `A = (B, C)`, `A = B | C`, `A: TypeAlias = Union[B, C]`, or a quoted form
        of the last two."""

        assignments = [
            (assigned[0].id, self._alias_value(assigned[1]))
            for statement in self.parsed_module.module.body
            if (assigned := self._assigned(statement)) is not None
            and isinstance(assigned[0], ast.Name)
        ]
        counts = Counter(name for name, _value in assignments)
        return {
            name: value
            for name, value in assignments
            if counts[name] == 1 and value is not None
        }

    @staticmethod
    def _assigned(statement: ast.stmt) -> tuple[ast.expr, ast.expr] | None:
        match statement:
            case ast.Assign(targets=[target], value=value):
                return (target, value)
            case ast.AnnAssign(target=target, value=ast.expr() as value):
                return (target, value)
        return None

    @classmethod
    def _alias_value(cls, node: ast.expr) -> ast.expr | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            try:
                node = ast.parse(node.value, mode="eval").body
            except SyntaxError:
                return None
        return node if cls._is_member_collection(node) else None

    @staticmethod
    def _is_member_collection(node: ast.AST) -> bool:
        match node:
            case ast.Tuple() | ast.BinOp(op=ast.BitOr()):
                return True
            case ast.Subscript(
                value=ast.Name(id="Union" | "Optional") | ast.Attribute(attr="Union" | "Optional")
            ):
                return True
        return False

    def members(
        self,
        node: ast.expr,
        scope: EnclosingScope,
        expanding: frozenset[str] = frozenset(),
    ) -> tuple[ast.expr, ...]:
        match node:
            case ast.Tuple(elts=elements):
                return tuple(
                    member
                    for element in elements
                    for member in self.members(element, scope, expanding)
                )
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                return (
                    *self.members(left, scope, expanding),
                    *self.members(right, scope, expanding),
                )
            case ast.Subscript(slice=argument) if self._is_member_collection(node):
                elements = argument.elts if isinstance(argument, ast.Tuple) else (argument,)
                return tuple(
                    member
                    for element in elements
                    for member in self.members(element, scope, expanding)
                )
            case ast.Name(id=name) if (
                name in self.aliases and not scope.hides(name) and name not in expanding
            ):
                return self.members(self.aliases[name], scope, expanding | {name})
        return (node,)

    def qualified_name(self, member: ast.expr, scope: EnclosingScope) -> str | None:
        parts = ExpressionReference.decoded(member).attribute_chain
        if not parts or parts[0] in scope.shadowed:
            return None
        if parts[0] in scope.imported:
            return ".".join((scope.imported[parts[0]], *parts[1:]))
        # The str | None resolver protocol: unbound joins its ast-shaped absences.
        return next(
            iter(NominalReferences.of((self.snapshot.reference_for(parts),)).bound_names),
            None,
        )

    def qualified_class_at(
        self, member: ast.expr, ancestors: Sequence[ast.AST]
    ) -> str | None:
        """Qualified class a name expression denotes beneath these ancestors."""

        return self.qualified_name(member, self.scope_at(ancestors))

    def scope_at(self, ancestors: Sequence[ast.AST]) -> EnclosingScope:
        functions = tuple(FunctionDefinition.within(ancestors))
        if not functions:
            return _EMPTY_ENCLOSING_SCOPE
        key = tuple(id(function) for function in functions)
        cached = self._scope_cache.get(key)
        if cached is not None:
            return cached
        scope = EnclosingScope.at_functions(
            functions,
            self.parsed_module.module_path_identity,
            self._function_bindings_cache,
        )
        self._scope_cache[key] = scope
        return scope

    def qualified_names(
        self, type_argument: ast.expr, scope: EnclosingScope
    ) -> tuple[str, ...] | None:
        members = self.members(type_argument, scope)
        names = tuple(self.qualified_name(member, scope) for member in members)
        if not names or None in names:
            return None
        return tuple(sorted(set(names)))

    def qualified_names_of_test(self, call: ast.Call) -> tuple[str, ...] | None:
        """Qualified classes one `isinstance` call of this module tests, if resolved."""

        arguments = BuiltinCallName.isinstance_arguments(call)
        if arguments is None:
            return None
        parents = self.parsed_module.syntax_index.parent_by_node
        ancestors = tuple(self._ancestors(parents, call))
        return self.qualified_names(arguments[1], self.scope_at(ancestors))

    @staticmethod
    def _ancestors(
        parents: Mapping[ast.AST, ast.AST], node: ast.AST
    ) -> Iterator[ast.AST]:
        parent = parents.get(node)
        if parent is not None:
            yield parent
            yield from TypeArgumentResolver._ancestors(parents, parent)


@dataclass(frozen=True)
class EnclosingScope:
    """What enclosing functions do to the module's bindings beneath one site.

    A name an enclosing function binds hides the module's binding. A name bound
    there by exactly one import and nothing else, in exactly one enclosing
    function, resolves through that import instead.
    """

    shadowed: frozenset[str]
    imported: Mapping[str, str]

    @staticmethod
    def _function_bindings(
        function: ast.FunctionDef | ast.AsyncFunctionDef,
        module_identity: PythonModulePathIdentity,
    ) -> tuple[frozenset[str], dict[str, tuple[str | None, ...]]]:
        bound, imported = LEXICAL_SCOPE_BINDING_AUTHORITY.import_only_bindings(
            function.body
        )
        shadowed = frozenset(
            bound | LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(function)
        )
        origins_by_name: dict[str, tuple[str | None, ...]] = {}
        for name, statement in imported.items():
            origins_by_name[name] = tuple(
                origin.qualified_name
                for origin in ImportBoundNameProjection(statement).origins(module_identity)
                if origin.bound_name == name
            )
        return shadowed, origins_by_name

    @classmethod
    def at_functions(
        cls,
        functions: Sequence[ast.FunctionDef | ast.AsyncFunctionDef],
        module_identity: PythonModulePathIdentity,
        function_cache: dict[
            int, tuple[frozenset[str], dict[str, tuple[str | None, ...]]]
        ]
        | None = None,
    ) -> EnclosingScope:
        if not functions:
            return _EMPTY_ENCLOSING_SCOPE
        shadowed: set[str] = set()
        imports: dict[str, list[str | None]] = defaultdict(list)
        for function in functions:
            if function_cache is not None:
                fn_key = id(function)
                cached = function_cache.get(fn_key)
                if cached is None:
                    cached = cls._function_bindings(function, module_identity)
                    function_cache[fn_key] = cached
                fn_shadowed, fn_imports = cached
            else:
                fn_shadowed, fn_imports = cls._function_bindings(
                    function, module_identity
                )
            shadowed |= fn_shadowed
            for name, origins in fn_imports.items():
                imports[name].extend(origins)
        resolved = {
            name: qualified
            for name, (qualified, *rest) in imports.items()
            if not rest and qualified is not None and name not in shadowed
        }
        return cls(frozenset(shadowed | (imports.keys() - resolved.keys())), resolved)

    @classmethod
    def at(
        cls, ancestors: Sequence[ast.AST], module_identity: PythonModulePathIdentity
    ) -> EnclosingScope:
        return cls.at_functions(tuple(FunctionDefinition.within(ancestors)), module_identity)

    def hides(self, name: str) -> bool:
        return name in self.shadowed or name in self.imported


_EMPTY_ENCLOSING_SCOPE = EnclosingScope(frozenset(), {})


def _matched_subject_and_reading(
    ancestors: Sequence[ast.AST], resolver: TypeArgumentResolver
) -> tuple[str, SubjectReading]:
    """The value a class pattern tests: the match subject key and its subject reading.

    A pattern nested inside another class, sequence or mapping pattern tests an
    attribute or element of the subject, so it is keyed apart from the top-level
    patterns of the same match and keeps the default `SubjectReading()`.
    """

    parts: list[str] = []
    for index in range(len(ancestors) - 1, -1, -1):
        ancestor = ancestors[index]
        match ancestor:
            case ast.MatchClass() | ast.MatchSequence() | ast.MatchMapping():
                parts.append(f"{ancestor.lineno}:{ancestor.col_offset}")
            case ast.Match(subject=subject):
                group = ast.dump(subject) + "".join(f"@{part}" for part in parts)
                reading = (
                    SubjectReading()
                    if parts
                    else _subject_reading(subject, ancestors[: index + 1], resolver)
                )
                return group, reading
    return "@".join(parts), SubjectReading()



def _unwrap_union_alternatives(
    annotation: ast.expr,
    is_union_form: Callable[[ast.expr], bool],
    expand_alias: Callable[[str], ast.expr | None],
) -> tuple[ast.expr, ...]:
    """Flatten `A | B`, `Union[A, B]`, `Optional[A]`, quoted forms, and alias expansions."""

    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return ()

    def alternatives(node: ast.expr) -> tuple[ast.expr, ...]:
        match node:
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                return (*alternatives(left), *alternatives(right))
            case ast.Subscript(value=form, slice=argument) if is_union_form(form):
                members = argument.elts if isinstance(argument, ast.Tuple) else (argument,)
                return tuple(alternative for member in members for alternative in alternatives(member))
            case ast.Constant(value=None):
                return ()
            case ast.Name(id=name):
                expanded = expand_alias(name)
                if expanded is not None:
                    return alternatives(expanded)
        return (node,)

    return alternatives(annotation)


def _strip_subscript_base(member: ast.expr) -> ast.expr:
    return member.value if isinstance(member, ast.Subscript) else member


def _annotation_member_names(
    annotation: ast.expr, resolver: TypeArgumentResolver, ancestors: Sequence[ast.AST]
) -> tuple[str, ...] | None:
    """Resolved non-None class or alias names in `annotation`, or None when any member is unresolved."""

    scope = resolver.scope_at(ancestors)
    expanding: set[str] = set()

    def expand_local(name: str) -> ast.expr | None:
        if name in resolver.aliases and not scope.hides(name) and name not in expanding:
            expanding.add(name)
            return resolver.aliases[name]
        return None

    members = _unwrap_union_alternatives(
        annotation,
        lambda form: resolver.qualified_name(form, scope) in ForeignSubject.UNION_FORMS,
        expand_local,
    )
    if not members:
        return None
    names = tuple(resolver.qualified_name(_strip_subscript_base(member), scope) for member in members)
    if None in names:
        return None
    return tuple(sorted(set(name for name in names if name is not None)))


def _imported_alias_name(names: tuple[str, ...]) -> str | None:
    """A single resolved non-builtin qualified name from `_annotation_member_names`."""

    if len(names) != 1:
        return None
    candidate = names[0]
    if "." not in candidate or candidate.startswith("builtins."):
        return None
    return candidate


_BUILTIN_TYPE_NAMES: frozenset[str] = frozenset(dir(builtins))


def resolve_declared_union_type_aliases(
    projections: Sequence[CompactModuleClassProjection],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Resolve scanned module-level union `TypeAlias` declarations across modules."""

    alias_sources: dict[str, tuple[str, str]] = {}
    imports_by_module: dict[str, dict[str, str]] = {}
    local_symbols_by_module: dict[str, frozenset[str]] = {}
    for projection in projections:
        module_name = projection.module_name
        imports_by_module[module_name] = {
            **dict(projection.type_checking_import_aliases),
            **dict(projection.import_aliases),
        }
        if not projection.type_aliases:
            continue
        local_names = {cls.simple_name for cls in projection.classes}
        local_names.update(name for name, _expr in projection.type_aliases)
        local_symbols_by_module[module_name] = frozenset(local_names)
        for name, expr_source in projection.type_aliases:
            alias_sources[f"{module_name}.{name}"] = (module_name, expr_source)
    return _resolve_declared_union_type_aliases_from_tables(
        alias_sources, imports_by_module, local_symbols_by_module
    )


def resolve_declared_union_type_aliases_from_modules(
    modules: ParsedModuleSet,
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Resolve scanned module-level union `TypeAlias` declarations directly from
    lightweight `CompactModuleClassHeader` + top-level AST aliases without
    collecting whole-repo `CompactModuleClassProjectionFamily`."""

    headers = CompactModuleClassHeader.from_modules(tuple(modules))
    alias_sources: dict[str, tuple[str, str]] = {}
    imports_by_module: dict[str, dict[str, str]] = {}
    local_symbols_by_module: dict[str, frozenset[str]] = {}
    for parsed_module, header in zip(modules, headers, strict=True):
        module_name = header.module_name
        imports_by_module[module_name] = {
            **dict(header.type_checking_import_aliases),
            **dict(header.import_aliases),
        }
        type_aliases = _module_type_aliases(parsed_module)
        if not type_aliases:
            continue
        local_names = {cls.simple_name for cls in header.classes}
        local_names.update(name for name, _expr in type_aliases)
        local_symbols_by_module[module_name] = frozenset(local_names)
        for name, expr_source in type_aliases:
            alias_sources[f"{module_name}.{name}"] = (module_name, expr_source)
    return _resolve_declared_union_type_aliases_from_tables(
        alias_sources, imports_by_module, local_symbols_by_module
    )


def _resolve_declared_union_type_aliases_from_tables(
    alias_sources: dict[str, tuple[str, str]],
    imports_by_module: dict[str, dict[str, str]],
    local_symbols_by_module: dict[str, frozenset[str]],
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if not alias_sources:
        return ()

    def resolve_reexport(qualified: str) -> str:
        current = qualified
        for _ in range(8):
            if current in alias_sources:
                return current
            owner, _dot, name = current.rpartition(".")
            if not owner:
                return current
            following = imports_by_module.get(owner, {}).get(name, current)
            if following == current:
                return current
            current = following
        return current

    def resolve_expr_in_module(module_name: str, expr: ast.expr) -> str | None:
        parts = ExpressionReference.decoded(_strip_subscript_base(expr)).attribute_chain
        if not parts:
            return None
        head, *tail = parts
        imported = imports_by_module.get(module_name, {}).get(head)
        if imported is not None:
            return ".".join((imported, *tail))
        if head in local_symbols_by_module.get(module_name, ()):
            return ".".join((module_name, *parts))
        if not tail and head in _BUILTIN_TYPE_NAMES:
            return f"builtins.{head}"
        return None

    resolved_cache: dict[str, tuple[str, ...] | None] = {}

    def expand_symbol(symbol: str, seen: frozenset[str]) -> tuple[str, ...] | None:
        if symbol in resolved_cache:
            return resolved_cache[symbol]
        if symbol in seen or symbol not in alias_sources:
            return None
        module_name, expr_source = alias_sources[symbol]
        try:
            parsed_expr = ast.parse(expr_source, mode="eval").body
        except SyntaxError:
            resolved_cache[symbol] = None
            return None
        raw_nodes = _unwrap_union_alternatives(
            parsed_expr,
            lambda form: resolve_expr_in_module(module_name, form) in ForeignSubject.UNION_FORMS,
            lambda _name: None,
        )
        if not raw_nodes:
            resolved_cache[symbol] = None
            return None
        expanded: list[str] = []
        next_seen = seen | {symbol}
        for node in raw_nodes:
            qualified = resolve_expr_in_module(module_name, node)
            if qualified is None:
                resolved_cache[symbol] = None
                return None
            target = resolve_reexport(qualified)
            nested = expand_symbol(target, next_seen) if target in alias_sources else None
            if nested is not None:
                expanded.extend(nested)
            else:
                expanded.append(target)
        unique = tuple(sorted(set(expanded)))
        result = unique if len(unique) >= 2 else None
        resolved_cache[symbol] = result
        return result

    resolved_items: list[tuple[str, tuple[str, ...]]] = []
    for symbol in sorted(alias_sources):
        members = expand_symbol(symbol, frozenset())
        if members is not None:
            resolved_items.append((symbol, members))
    return tuple(resolved_items)


_GET_ARGS_FUNCTIONS = frozenset(("typing.get_args", "typing_extensions.get_args"))


def _is_object_annotation(
    annotation: ast.expr,
    resolver: TypeArgumentResolver,
    ancestors: Sequence[ast.AST],
) -> bool:
    return _annotation_member_names(annotation, resolver, ancestors) == (
        f"{object.__module__}.{object.__qualname__}",
    )


class _ForeignObjectAstProbe(ShallowAstNodeProbe):
    """Single-node extractor for `get_args(...)` iterables and iteration targets."""

    def __init__(self, target_name: str = "") -> None:
        self._target_name = target_name
        self.call: ast.Call | None = None
        self.iter_expr: ast.expr | None = None

    def extract_call(self, expr: ast.expr) -> ast.Call | None:
        self.call = None
        self.visit(expr)
        return self.call

    def extract_bound_iter(
        self, holder: ast.AST, child: ast.AST
    ) -> ast.expr | None:
        self._child = child
        self.iter_expr = None
        self.visit(holder)
        return self.iter_expr

    def visit_Call(self, node: ast.Call) -> None:
        self.call = node

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_For(self, node: ast.For) -> None:
        if (
            ExpressionReference.decoded(node.target).identifier == self._target_name
            and any(statement is self._child for statement in node.body)
        ):
            self.iter_expr = node.iter

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        if (
            ExpressionReference.decoded(node.target).identifier == self._target_name
            and any(statement is self._child for statement in node.body)
        ):
            self.iter_expr = node.iter

    def _visit_comprehension(
        self, generators: Sequence[ast.comprehension]
    ) -> None:
        for generator in generators:
            if (
                ExpressionReference.decoded(generator.target).identifier
                == self._target_name
            ):
                self.iter_expr = generator.iter
                return

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators)

class _LocalObjectBindingsVisitor(ast.NodeVisitor):
    """Inspect all bindings of `target_name` inside one function body without descending
    into nested functions or classes."""

    def __init__(self, target_name: str) -> None:
        self._target_name = target_name
        self.call_assign_values: list[ast.Call] = []
        self.other_binding_count = 0

    def _record_target_name(self, target: ast.AST) -> bool:
        return ExpressionReference.decoded(target).identifier == self._target_name

    def _visit_nested_scope(self, node: ast.AST) -> None:
        del node

    visit_FunctionDef = _visit_nested_scope
    visit_AsyncFunctionDef = _visit_nested_scope
    visit_ClassDef = _visit_nested_scope
    visit_Lambda = _visit_nested_scope

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) == 1 and self._record_target_name(node.targets[0]):
            call = _ForeignObjectAstProbe().extract_call(node.value)
            if call is not None and call is node.value:
                self.call_assign_values.append(call)
            else:
                self.other_binding_count += 1
        else:
            for target in node.targets:
                self.visit(target)
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self._record_target_name(node.target):
            self.other_binding_count += 1
        else:
            self.visit(node.target)
        for assigned_value in optional_values(node):
            self.visit(assigned_value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if self._record_target_name(node.target):
            self.other_binding_count += 1
        else:
            self.visit(node.target)
        self.visit(node.value)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self._target_name and not isinstance(node.ctx, ast.Load):
            self.other_binding_count += 1


def _module_function_returns_object(
    resolver: TypeArgumentResolver, func_name: str
) -> bool | None:
    bindings = resolver.module_bindings.binding_nodes.get(func_name, ())
    if len(bindings) != 1:
        return None
    for function in FunctionDefinition.within(bindings):
        return any(
            _is_object_annotation(annotation, resolver, ())
            for annotation in declared_annotations(function)
        )
    return None


@lru_cache(maxsize=256)
def _installed_function_returns_object(qualified_name: str) -> bool:
    current = qualified_name
    for _ in range(8):
        module_name, sep, func_name = current.rpartition(".")
        if not sep or not module_name:
            return False
        aliases = import_aliases_map(module_name)
        followed = aliases.get(func_name)
        if followed is not None and followed != current:
            current = followed
            continue
        parsed = InstalledModule.parsed(module_name)
        if parsed is None:
            return False
        answer = _module_function_returns_object(TypeArgumentResolver(parsed), func_name)
        return bool(answer)
    return False


def _callee_returns_object(
    call: ast.Call,
    resolver: TypeArgumentResolver,
    ancestors: Sequence[ast.AST],
) -> bool:
    qualified = resolver.qualified_name(call.func, resolver.scope_at(ancestors))
    if not qualified:
        return False
    module_name, sep, func_name = qualified.rpartition(".")
    if sep and module_name == resolver.parsed_module.module_name:
        local_answer = _module_function_returns_object(resolver, func_name)
        if local_answer is not None:
            return local_answer
    return _installed_function_returns_object(qualified)


def _rebound_or_local_object_reading(
    subject: ast.Name,
    ancestors: Sequence[ast.AST],
    resolver: TypeArgumentResolver,
) -> SubjectReading | None:
    """Read the raw-object binding reaching this test, not later unrelated bindings.

    The lexical authority accounts for bindings carried around enclosing loops;
    an annotation alone does not turn a known constructor result into raw input.
    Object parameters rebound by object-returning calls keep their existing rule.
    """

    binding = resolver.local_assignment_at(subject, ancestors)
    if binding is not None and any(
        _is_object_annotation(annotation, resolver, ancestors)
        for annotation in binding.annotations
    ):
        for value in binding.values:
            for call in ExpressionReference.decoded(value).calls:
                if _callee_returns_object(call, resolver, ancestors):
                    return ForeignSubject()
                producers = _object_producer_names(call, resolver)
                if producers:
                    return ForeignObjectProducerSubject(producers)
    functions = tuple(FunctionDefinition.within(ancestors))
    if not functions:
        return None
    enclosing = functions[-1]
    param_annotation = LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(
        enclosing, subject.id
    )
    outside = ancestors[: next(i for i, node in enumerate(ancestors) if node is enclosing)]
    if param_annotation is None or not _is_object_annotation(
        param_annotation, resolver, outside
    ):
        return None
    visitor = _LocalObjectBindingsVisitor(subject.id)
    for stmt in enclosing.body:
        visitor.visit(stmt)
    if visitor.other_binding_count > 0:
        return None
    if visitor.call_assign_values and all(
        _callee_returns_object(call, resolver, ancestors)
        for call in visitor.call_assign_values
    ):
        return ForeignSubject()
    return None


def _object_producer_names(
    value: ast.expr,
    resolver: TypeArgumentResolver,
) -> tuple[str, ...] | None:
    """Follow a call's receiver to a resolved declaration without inventing a type.

    Simple local aliases use the same read-point proof as the tested value.
    Unresolved, multiply bound and cyclic origins supply no boundary evidence.
    Each origin is visited once; long alias chains copy no growing path sets.
    Whether a resolved origin belongs to this scan is decided by the reading.
    """

    pending = [value]
    seen: set[ast.expr] = set()
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        ancestors = resolver.expression_ancestors(current)
        reference = ExpressionReference.decoded(current)
        pending.extend(reference.method_receivers)
        for name in reference.name_nodes:
            function = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_parameter(name, ancestors)
            if function is not None:
                annotation = LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(
                    function, name.id
                )
                outside = ancestors[: next(
                    i for i, node in enumerate(ancestors) if node is function
                )]
                return (
                    None if annotation is None
                    else _annotation_member_names(annotation, resolver, outside)
                )
            binding = resolver.local_assignment_at(name, ancestors)
            if binding is not None:
                pending.extend(binding.values)
    return None


def _is_get_args_iterable(
    iterable: ast.expr,
    resolver: TypeArgumentResolver,
    ancestors: Sequence[ast.AST],
) -> bool:
    call = _ForeignObjectAstProbe().extract_call(iterable)
    if call is None:
        return False
    qualified = resolver.qualified_name(call.func, resolver.scope_at(ancestors))
    return qualified in _GET_ARGS_FUNCTIONS


def _subject_reading(
    subject: ast.expr, ancestors: Sequence[ast.AST], resolver: TypeArgumentResolver
) -> SubjectReading:
    """`NoBranchSubject` when no branch hangs on the test (an `assert`, a raising
    guard, a comprehension filter);
    `ForeignSubject` when the tested value is a parameter nothing rebinds
    (`LexicalScopeBindingAuthority.bound_parameter`) that is annotated `object`
    or is a comparison method's operand; `ForeignUnionSubject` when that
    parameter is annotated as a union, which the scan's scope judges; otherwise
    the value is held as itself.

    `ancestors` run from the module down to the test expression holding the
    subject (the comparison or call); no scope lies between it and the subject.
    """

    if NoBranchSubject.holds(ancestors):
        return NoBranchSubject()
    if ForeignSubject.proved_a_class(subject, ancestors):
        return ForeignSubject()
    if not isinstance(subject, ast.Name):
        return SubjectReading()
    function = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_parameter(subject, ancestors)
    if function is None:
        local_reading = _rebound_or_local_object_reading(subject, ancestors, resolver)
        if local_reading is not None:
            return local_reading
        return _element_reading(subject, ancestors, resolver)
    annotation = LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(function, subject.id)
    outside = ancestors[: next(i for i, node in enumerate(ancestors) if node is function)]
    if annotation is not None and _is_object_annotation(annotation, resolver, outside):
        return ForeignSubject()
    match function:
        case ast.FunctionDef(name=name, args=arguments) if (
            name in ForeignSubject.COMPARISON_METHODS
            and [argument.arg for argument in (*arguments.posonlyargs, *arguments.args)][1:2]
            == [subject.id]
        ):
            return ForeignSubject()
    names = (
        None
        if annotation is None
        else _annotation_member_names(annotation, resolver, outside)
    )
    if names is not None and len(names) >= 2:
        return ForeignUnionSubject(names)
    alias_name = None if names is None else _imported_alias_name(names)
    return _own_class_boundary_coercer_reading(
        function, subject, outside, ancestors[-1], resolver
    ).or_imported_alias(alias_name)


def _element_reading(
    subject: ast.Name, ancestors: Sequence[ast.AST], resolver: TypeArgumentResolver
) -> SubjectReading:
    """`ForeignSubject` when iterating `typing.get_args(...)` (including sliced
    `Annotated` metadata like `get_args(tp)[1:]`), or `ForeignUnionSubject` when
    the tested name is a `for` target bound only there, iterating a parameter
    whose elements are annotated as a union with a foreign member."""

    probe = _ForeignObjectAstProbe(subject.id)
    for position in range(len(ancestors) - 2, -1, -1):
        iterable = probe.extract_bound_iter(ancestors[position], ancestors[position + 1])
        if iterable is not None and _is_get_args_iterable(
            iterable, resolver, ancestors[: position + 1]
        ):
            return ForeignSubject()

    loop_at = next(
        (
            position
            for position in range(len(ancestors) - 1, -1, -1)
            if isinstance(ancestors[position], ast.For | ast.AsyncFor)
            and isinstance(ancestors[position].target, ast.Name)
            and ancestors[position].target.id == subject.id
            and any(statement is ancestors[position + 1] for statement in ancestors[position].body)
        ),
        None,
    )
    if loop_at is None or not LEXICAL_SCOPE_BINDING_AUTHORITY.bound_once(subject, ancestors):
        return SubjectReading()
    loop = ancestors[loop_at]
    if not isinstance(loop.iter, ast.Name):
        return SubjectReading()
    function = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_parameter(loop.iter, ancestors[: loop_at + 1])
    if function is None or isinstance(function, ast.Lambda):
        return SubjectReading()
    outside = ancestors[: next((i for i, a in enumerate(ancestors) if a is function), len(ancestors))]
    vararg = function.args.vararg
    if vararg is not None and vararg.arg == loop.iter.id:
        element = vararg.annotation
    else:
        element = _iterated_element(
            LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(function, loop.iter.id),
            resolver,
            outside,
        )
    names = (
        None
        if element is None
        else _annotation_member_names(element, resolver, outside)
    )
    if names is not None and len(names) >= 2:
        return ForeignUnionSubject(names)
    alias_name = None if names is None else _imported_alias_name(names)
    return SubjectReading().or_imported_alias(alias_name)


def _iterated_element(
    annotation: ast.expr | None, resolver: TypeArgumentResolver, ancestors: Sequence[ast.AST]
) -> ast.expr | None:
    """The element type an iterable annotation declares: `Iterable[T]`, `list[T]`,
    `tuple[T, ...]`; None for any other shape."""

    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return None
    match annotation:
        case ast.Subscript(value=form, slice=argument) if (
            resolver.qualified_name(form, resolver.scope_at(ancestors))
            in ForeignSubject.ITERABLE_FORMS
        ):
            match argument:
                case ast.Tuple(elts=[element, ast.Constant(value=rest)]) if rest is Ellipsis:
                    return element
                case ast.Tuple():
                    return None
            return argument
    return None


_BOUNDARY_ANY_ANNOTATIONS = frozenset({"typing.Any", "typing_extensions.Any"})
_COERCER_DECORATOR_VALUE_STARTS = {
    CLASS_METHOD_DECORATOR: 1,
    STATIC_METHOD_DECORATOR: 0,
}


class _CoercerBoundaryProbe(FunctionDefVisitorMixin, ShallowAstNodeProbe):
    """Extract `isinstance` test, enclosing def, and enclosing class without AST switches."""

    def __init__(self) -> None:
        self.is_isinstance_call = False
        self.function_node: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self.owner_class: ast.ClassDef | None = None

    def visit_Call(self, node: ast.Call) -> None:
        self.is_isinstance_call = BuiltinCallName.ISINSTANCE.is_callee(node.func)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.function_node = node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.owner_class = node

    def boundary_coercer_reading(
        self,
        function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
        subject: ast.Name,
        outside: Sequence[ast.AST],
        resolver: TypeArgumentResolver,
    ) -> SubjectReading:
        if (
            not self.is_isinstance_call
            or self.function_node is None
            or self.owner_class is None
        ):
            return _binary_operand_reading(function, subject, outside, resolver)
        scope = resolver.scope_at(outside)
        value_start = next(
            (
                _COERCER_DECORATOR_VALUE_STARTS[qualified]
                for decorator in self.function_node.decorator_list
                if (qualified := resolver.qualified_name(decorator, scope))
                in _COERCER_DECORATOR_VALUE_STARTS
            ),
            None,
        )
        if value_start is None:
            return _binary_operand_reading(function, subject, outside, resolver)
        positional = [
            argument.arg
            for argument in (
                *self.function_node.args.posonlyargs,
                *self.function_node.args.args,
            )
        ]
        value_parameters = {
            *positional[value_start:],
            *(argument.arg for argument in self.function_node.args.kwonlyargs),
        }
        if subject.id not in value_parameters:
            return _binary_operand_reading(function, subject, outside, resolver)
        annotation = LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(
            self.function_node, subject.id
        )
        if annotation is not None:
            parsed_annotation = NominalAnnotationSourceAuthority.expression_or_none(
                annotation
            )
            if parsed_annotation is None:
                return _binary_operand_reading(function, subject, outside, resolver)
            if (
                resolver.qualified_name(parsed_annotation, scope)
                not in _BOUNDARY_ANY_ANNOTATIONS
            ):
                return _binary_operand_reading(function, subject, outside, resolver)
        own = resolver.qualified_name(
            ast.Name(id=self.owner_class.name), resolver.scope_at(outside[:-1])
        )
        if own is None:
            return _binary_operand_reading(function, subject, outside, resolver)
        return OwnClassBoundaryCoercerSubject((own,))


def _own_class_boundary_coercer_reading(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    subject: ast.Name,
    outside: Sequence[ast.AST],
    test_node: ast.AST,
    resolver: TypeArgumentResolver,
) -> SubjectReading:
    """`OwnClassBoundaryCoercerSubject` for an `isinstance(value, OwnClass)` guard on
    an unannotated or `Any`-typed parameter of `OwnClass`'s own `@classmethod` or
    `@staticmethod` (semantically identical to `isinstance(value, cls)`); falls back
    to `_binary_operand_reading` otherwise."""

    if not outside:
        return _binary_operand_reading(function, subject, outside, resolver)
    probe = _CoercerBoundaryProbe()
    probe.visit(test_node)
    probe.visit(function)
    probe.visit(outside[-1])
    return probe.boundary_coercer_reading(function, subject, outside, resolver)


def _binary_operand_reading(
    function: ast.FunctionDef | ast.AsyncFunctionDef | ast.Lambda,
    subject: ast.Name,
    outside: Sequence[ast.AST],
    resolver: TypeArgumentResolver,
) -> SubjectReading:
    """`BinaryOperandSubject` when the tested name is a method's later positional
    parameter annotated as the method's own module-level class or one of its listed
    bases; otherwise the value is held as itself."""

    if isinstance(function, ast.Lambda) or len(outside) != 2:
        return SubjectReading()
    owner = outside[-1]
    positional = [argument.arg for argument in (*function.args.posonlyargs, *function.args.args)]
    if not isinstance(owner, ast.ClassDef) or subject.id not in positional[1:]:
        return SubjectReading()
    scope = resolver.scope_at(outside)
    annotation = LEXICAL_SCOPE_BINDING_AUTHORITY.declared_annotation(function, subject.id)
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try:
            annotation = ast.parse(annotation.value, mode="eval").body
        except SyntaxError:
            return SubjectReading()
    declared = None if annotation is None else resolver.qualified_name(annotation, scope)
    own = resolver.qualified_name(ast.Name(id=owner.name), resolver.scope_at(outside[:1]))
    bases = tuple(resolver.qualified_name(base, scope) for base in owner.bases)
    if declared is None or own is None or declared not in (own, *bases):
        return SubjectReading()
    return BinaryOperandSubject(tuple(sorted({own, declared})))


def type_test_shapes(parsed_module: ParsedModule) -> Iterator[TypeTestShape]:
    """Every type test whose classes resolve: `isinstance`/`issubclass`, a class
    pattern, `type(x) <op> C`, `x is C` / `x in (A, B)`, and the same tests spelled
    through declared names, `x == C.declared_name` / `x in (A.declared_name, ...)`."""

    index = parsed_module.syntax_index
    resolver = TypeArgumentResolver(parsed_module)
    for node_index, pattern in index.indexed_nodes_of_type(ast.MatchClass):
        ancestors = index.ancestor_nodes(node_index)
        name = resolver.qualified_class_at(pattern.cls, ancestors)
        if name is not None and name.rpartition(".")[0]:
            group, reading = _matched_subject_and_reading(ancestors, resolver)
            yield TypeTestShape(
                file_path=parsed_module.file_path,
                lineno=pattern.lineno,
                symbol=index.lexical_symbol(node_index),
                group=group,
                detail=(name,),
                reading=reading,
            )
    for node_index, comparison in index.indexed_nodes_of_type(ast.Compare):
        match comparison:
            case ast.Compare(
                left=ast.Call(func=func, args=[subject], keywords=[]),
                comparators=[kind],
            ) if BuiltinCallName.TYPE.is_callee(func):
                shape_type: type[TypeTestShape] = TypeTestShape
            case ast.Compare(
                left=subject,
                ops=[ast.Is() | ast.IsNot()],
                comparators=[ast.Name() | ast.Attribute() as kind],
            ):
                shape_type = ClassIdentityTestShape
            case ast.Compare(
                left=subject,
                ops=[ast.Eq() | ast.NotEq()],
                comparators=[ast.Attribute(attr=spelling, value=kind)],
            ) if spelling == DECLARED_NAME:
                shape_type = DeclaredNameTestShape
            case ast.Compare(
                left=ast.Attribute(attr=spelling, value=kind),
                ops=[ast.Eq() | ast.NotEq()],
                comparators=[subject],
            ) if spelling == DECLARED_NAME:
                shape_type = DeclaredNameTestShape
            case ast.Compare(
                left=subject,
                ops=[ast.In() | ast.NotIn()],
                comparators=[ast.Tuple(elts=[_, *_] as members)],
            ) if all(
                isinstance(member, ast.Attribute) and member.attr == DECLARED_NAME
                for member in members
            ):
                kind = ast.Tuple(elts=[member.value for member in members], ctx=ast.Load())
                shape_type = DeclaredNameTestShape
            case ast.Compare(
                left=subject,
                ops=[ast.In() | ast.NotIn()],
                comparators=[ast.Tuple(elts=[_, *_] as members) as kind],
            ) if all(isinstance(member, ast.Name | ast.Attribute) for member in members):
                shape_type = ClassIdentityTestShape
            case _:
                continue
        names = resolver.qualified_names(
            kind, resolver.scope_at(index.ancestor_nodes(node_index))
        )
        if names is not None:
            yield shape_type(
                file_path=parsed_module.file_path,
                lineno=comparison.lineno,
                symbol=index.lexical_symbol(node_index),
                group=ast.dump(subject),
                detail=names,
                reading=_subject_reading(
                    subject, (*index.ancestor_nodes(node_index), comparison), resolver
                ),
            )
    for node_index, node in index.indexed_nodes_of_type(ast.Call):
        arguments = BuiltinCallName.type_test_arguments(node)
        if arguments is None:
            continue
        names = resolver.qualified_names(
            arguments[1], resolver.scope_at(index.ancestor_nodes(node_index))
        )
        if names is not None:
            yield TypeTestShape(
                file_path=parsed_module.file_path,
                lineno=node.lineno,
                symbol=index.lexical_symbol(node_index),
                group=ast.dump(arguments[0]),
                detail=names,
                reading=_subject_reading(
                    arguments[0], (*index.ancestor_nodes(node_index), node), resolver
                ),
            )


class TypeTestModuleFamily(ShapeFamily[TypeTestModule]):
    item_type = TypeTestModule

    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[TypeTestModule]:
        return [
            TypeTestModule(
                module_name=parsed_module.module_name,
                sites=tuple(type_test_shapes(parsed_module)),
            )
        ]


class RegistrationShapeFamily(
    RegisteredSpecCollectedFamily[RegistrationShape], ShapeFamily[RegistrationShape]
):
    item_type = RegistrationShape
    spec_root = RegistrationShapeSpec
    source_collector = staticmethod(_native_registration_shapes)

    @staticmethod
    def report_presence_predicate(items: tuple[object, ...], config: object) -> bool:
        """Only registration shapes themselves establish report presence."""

        del config
        return bool(items)


class FieldObservationFamily(
    RegisteredSpecCollectedFamily[FieldObservation],
    ObservationFamily[FieldObservation],
):
    item_type = FieldObservation
    spec_root = FieldObservationSpec


_PUBLIC_EXPORT_POLICY = PublicExportPolicy(
    module_name=__name__,
    root_types=tuple(SharedRegistryRootBase.__subclasses__()),
    explicit_names=frozenset({AutoRegisteredModuleShapeSpec.__name__}),
)


__all__ = derive_public_exports(globals(), _PUBLIC_EXPORT_POLICY)
