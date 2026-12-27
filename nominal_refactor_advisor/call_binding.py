from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import cached_property
from enum import StrEnum
from typing import Generic, Self, TypeVar
from nominal_refactor_advisor.lexical_bindings import CompactParameterKind as CompactParameterKind, FunctionParameterSource, ParameterDefaultQuestion
from nominal_refactor_advisor.value_expression import CompactValueExpression as CompactValueExpression, LexicalValueReference as LexicalValueReference, OpaqueValueExpression as OpaqueValueExpression
from nominal_refactor_advisor.value_graph import DataclassGraphValue
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
CallValueT = TypeVar('CallValueT')
CompactCallBindingViolation = StrEnum('CompactCallBindingViolation', {'VARIADIC_UNPACKING': 'variadic_unpacking', 'TOO_MANY_POSITIONAL_ARGUMENTS': 'too_many_positional_arguments', 'UNEXPECTED_KEYWORD_ARGUMENT': 'unexpected_keyword_argument', 'DUPLICATE_ARGUMENT': 'duplicate_argument', 'MISSING_REQUIRED_ARGUMENT': 'missing_required_argument', 'SIGNATURE_DECORATOR_HAZARD': 'signature_decorator_hazard', 'INVALID_IMPLICIT_PARAMETER': 'invalid_implicit_parameter', 'INVALID_DESCRIPTOR_ACCESS': 'invalid_descriptor_access'}, module=__name__)
@dataclass(frozen=True, slots=True, eq=False)
class CompactCallArgument(Generic[CallValueT], DataclassGraphValue):
    value: CallValueT
    is_unpacked: bool = False
@dataclass(frozen=True, slots=True, eq=False)
class CompactKeywordArgument(Generic[CallValueT], DataclassGraphValue):
    name: str | None
    value: CallValueT
    @property
    def is_unpacked(self): return self.name is None

@dataclass(frozen=True, slots=True)
class CompactFunctionParameter(ABC):
    name: str
    kind: CompactParameterKind
    @staticmethod
    def from_source(source: FunctionParameterSource) -> CompactFunctionParameter: return source.answer(PARAMETER_RECORD)
    @staticmethod
    def declared_by(argument: ast.arg, kind: CompactParameterKind) -> UndefaultedAnnotatedParameter | UndefaultedUnannotatedParameter:
        match argument:
            case ast.arg(annotation=ast.expr() as annotation): return UndefaultedAnnotatedParameter(argument.arg, kind, ast.unparse(annotation))
        return UndefaultedUnannotatedParameter(argument.arg, kind)
    def with_default_from(self, names: frozenset[str]) -> CompactFunctionParameter: return self.defaulted() if self.name in names else self.undefaulted()
    @abstractmethod
    def defaulted(self) -> DefaultedFunctionParameter: raise NotImplementedError
    @abstractmethod
    def undefaulted(self) -> UndefaultedAnnotatedParameter | UndefaultedUnannotatedParameter: raise NotImplementedError
    @property
    @abstractmethod
    def undefaulted_names(self) -> frozenset[str]: raise NotImplementedError
    @property
    @abstractmethod
    def plain_undefaulted_names(self) -> frozenset[str]: raise NotImplementedError
    @property
    @abstractmethod
    def annotations_by_name(self) -> dict[str, str]: raise NotImplementedError

@dataclass(frozen=True, slots=True)
class DefaultedFunctionParameter(CompactFunctionParameter, ABC):
    @property
    def undefaulted_names(self): return frozenset()
@dataclass(frozen=True, slots=True)
class AnnotatedParameter(CompactFunctionParameter, ABC):
    annotation_expression: str
    def defaulted(self): return DefaultedAnnotatedParameter(self.name, self.kind, self.annotation_expression)
    def undefaulted(self): return UndefaultedAnnotatedParameter(self.name, self.kind, self.annotation_expression)
    @property
    def plain_undefaulted_names(self): return frozenset()
    @property
    def annotations_by_name(self): return {self.name: self.annotation_expression}
@dataclass(frozen=True)
class DefaultedAnnotatedParameter(DefaultedFunctionParameter, AnnotatedParameter): pass
@dataclass(frozen=True, slots=True)
class DefaultedUnannotatedParameter(DefaultedFunctionParameter):
    plain_undefaulted_names = AliasProperty[frozenset[str]]('undefaulted_names')
    def defaulted(self): return DefaultedUnannotatedParameter(self.name, self.kind)
    def undefaulted(self): return UndefaultedUnannotatedParameter(self.name, self.kind)
    @property
    def annotations_by_name(self): return {}
@dataclass(frozen=True, slots=True)
class UndefaultedAnnotatedParameter(AnnotatedParameter):
    @property
    def undefaulted_names(self): return frozenset({self.name})
@dataclass(frozen=True, slots=True)
class UndefaultedUnannotatedParameter(CompactFunctionParameter, ABC):
    plain_undefaulted_names = AliasProperty[frozenset[str]]('undefaulted_names')
    @property
    def undefaulted_names(self): return frozenset({self.name})

    def defaulted(self): return DefaultedUnannotatedParameter(self.name, self.kind)

    def undefaulted(self): return UndefaultedUnannotatedParameter(self.name, self.kind)

    @property
    def annotations_by_name(self): return {}
def ParameterRecord() -> ParameterDefaultQuestion[CompactFunctionParameter]: return ParameterDefaultQuestion[CompactFunctionParameter](_fn_defaulted=lambda source: CompactFunctionParameter.declared_by(source.argument, source.kind).defaulted(), _fn_undefaulted=lambda source: CompactFunctionParameter.declared_by(source.argument, source.kind))
PARAMETER_RECORD = ParameterRecord()
@dataclass(frozen=True, slots=True)
class CompactBoundCallArgument(Generic[CallValueT]):
    parameter_name: str
    values: tuple[CallValueT, ...]
    keyword_names: tuple[str | None, ...]

@dataclass(frozen=True, slots=True)
class CompactCallBinding(ABC, Generic[CallValueT]):
    @property
    @abstractmethod
    def is_exact(self) -> bool: raise NotImplementedError
    @property
    @abstractmethod
    def violation(self) -> CompactCallBindingViolation | None: raise NotImplementedError
    @abstractmethod
    def argument_for(self, parameter_name: str) -> CompactBoundCallArgument[CallValueT] | None: raise NotImplementedError
    @abstractmethod
    def require_exact(self) -> ExactCompactCallBinding[CallValueT]: raise NotImplementedError

@dataclass(frozen=True, slots=True)
class ExactCompactCallBinding(CompactCallBinding[CallValueT]):
    arguments: tuple[CompactBoundCallArgument[CallValueT], ...]
    is_exact = ConstantProperty[bool](True)
    violation = ConstantProperty[None](None)
    def argument_for(self, parameter_name): return next((argument for argument in self.arguments if argument.parameter_name == parameter_name), None)
    def require_exact(self): return self

@dataclass(frozen=True, slots=True)
class ViolatedCompactCallBinding(CompactCallBinding[CallValueT]):
    violation_kind: CompactCallBindingViolation
    is_exact = ConstantProperty[bool](False)
    violation = AliasProperty[CompactCallBindingViolation]('violation_kind')
    def argument_for(self, parameter_name: str) -> None: return None
    def require_exact(self) -> ExactCompactCallBinding[CallValueT]: raise ValueError(f'call binding violated: {self.violation_kind.value}')

@dataclass(frozen=True)
class CompactFunctionSignature:
    parameters: tuple[CompactFunctionParameter, ...]
    @cached_property
    def binding_interface(self) -> tuple[tuple[CompactParameterKind, str | None, bool], ...]: return tuple(((parameter.kind, parameter.name if parameter.kind.accepts_keyword and (not parameter.kind.variadic) else None, parameter.name in self.required_names) for parameter in self.parameters))
    @cached_property
    def fixed_names(self) -> frozenset[str]: return frozenset((p.name for p in self.parameters if not p.kind.variadic))
    @cached_property
    def required_names(self) -> frozenset[str]: return self.fixed_names & frozenset().union(*(parameter.undefaulted_names for parameter in self.parameters))
    @cached_property
    def plain_required_names(self) -> frozenset[str]: return self.fixed_names & frozenset().union(*(parameter.plain_undefaulted_names for parameter in self.parameters))
    @cached_property
    def annotations_by_name(self) -> dict[str, str]: return {name: annotation for parameter in self.parameters for name, annotation in parameter.annotations_by_name.items()}
    def with_default_names(self, names: frozenset[str]) -> Self:
        if not names <= self.fixed_names: raise ValueError('Defaults require declared nonvariadic parameters')
        return type(self)(tuple((parameter.with_default_from(names) for parameter in self.parameters)))
    @classmethod
    def from_arguments(cls, arguments: ast.arguments) -> Self: return cls(tuple((CompactFunctionParameter.from_source(source) for source in FunctionParameterSource.from_arguments(arguments))))
    def without_leading_parameters(self, count: int) -> Self: return type(self)(self.parameters[count:])
    def bind(self, positional_arguments: tuple[CompactCallArgument[CallValueT], ...], keyword_arguments: tuple[CompactKeywordArgument[CallValueT], ...]) -> CompactCallBinding[CallValueT]:
        if any((argument.is_unpacked for argument in positional_arguments)) or any((argument.is_unpacked for argument in keyword_arguments)):
            return ViolatedCompactCallBinding(CompactCallBindingViolation.VARIADIC_UNPACKING)
        values_by_parameter: dict[str, list[tuple[CallValueT, str | None]]] = {}
        fixed_positional_parameters = tuple((parameter for parameter in self.parameters if parameter.kind.accepts_positional and (not parameter.kind.variadic)))
        variadic_positional = next((parameter for parameter in self.parameters if parameter.kind is CompactParameterKind.VAR_POSITIONAL), None)
        for index, argument in enumerate(positional_arguments):
            if index < len(fixed_positional_parameters): parameter = fixed_positional_parameters[index]
            elif variadic_positional is not None: parameter = variadic_positional
            else: return ViolatedCompactCallBinding(CompactCallBindingViolation.TOO_MANY_POSITIONAL_ARGUMENTS)
            values_by_parameter.setdefault(parameter.name, []).append((argument.value, None))
        keyword_parameters = {parameter.name: parameter for parameter in self.parameters if parameter.kind.accepts_keyword and (not parameter.kind.variadic)}
        variadic_keyword = next((parameter for parameter in self.parameters if parameter.kind is CompactParameterKind.VAR_KEYWORD), None)
        for argument in keyword_arguments:
            assert argument.name is not None
            if (parameter := keyword_parameters.get(argument.name)) is None:
                if variadic_keyword is None: return ViolatedCompactCallBinding(CompactCallBindingViolation.UNEXPECTED_KEYWORD_ARGUMENT)
                parameter = variadic_keyword
            elif parameter.name in values_by_parameter: return ViolatedCompactCallBinding(CompactCallBindingViolation.DUPLICATE_ARGUMENT)
            values_by_parameter.setdefault(parameter.name, []).append((argument.value, argument.name))
        return ViolatedCompactCallBinding(CompactCallBindingViolation.MISSING_REQUIRED_ARGUMENT) if self.required_names - values_by_parameter.keys() else ExactCompactCallBinding(arguments=tuple((CompactBoundCallArgument(parameter_name=parameter.name, values=tuple((value for value, _keyword_name in values)), keyword_names=tuple((keyword_name for _value, keyword_name in values))) for parameter in self.parameters if (values := values_by_parameter.get(parameter.name)) is not None)))
