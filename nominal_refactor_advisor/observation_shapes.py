from __future__ import annotations
import ast
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.export_tools import PublicExportPolicy, derive_public_exports
from nominal_refactor_advisor.module_path_record import ModulePathRecord
from nominal_refactor_advisor.observation_graph import ObservationKind, StructuralExecutionLevel, StructuralObservation, StructuralObservationCarrier
from nominal_refactor_advisor.semantic_algebra import DispatchAxisExpression
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.taxonomy import AttributedStrEnum
from typing import Any, ClassVar, cast
from dataclasses import KW_ONLY

class LiteralKind(AttributedStrEnum):
    literal_type: type[str] | type[int]
    STRING = ('string', str)
    NUMERIC = ('numeric', int)
class FieldOriginKind(StrEnum):
    CLASS_ASSIGNMENT = 'class_assignment'
    CLASS_ANNOTATION = 'class_annotation'
    DATACLASS_FIELD = 'dataclass_field'
    INIT_ASSIGNMENT = 'init_assignment'
    @property
    def declares_record_field(self) -> bool: return self in (FieldOriginKind.DATACLASS_FIELD, FieldOriginKind.CLASS_ANNOTATION)
@dataclass(frozen=True)
class StructuralObservationTemplate(StructuralObservationCarrier):
    file_path: str
    OBSERVATION_KIND: ClassVar[ObservationKind]
    @property
    def observation_kind(self) -> ObservationKind: return type(self).OBSERVATION_KIND
    @property
    @abstractmethod
    def observation_execution_level(self) -> StructuralExecutionLevel: raise NotImplementedError
    @property
    @abstractmethod
    def observation_line(self) -> int: raise NotImplementedError
    @property
    @abstractmethod
    def owner_symbol(self) -> str: raise NotImplementedError
    @property
    @abstractmethod
    def nominal_witness(self) -> str: raise NotImplementedError
    @property
    @abstractmethod
    def observed_name(self) -> str: raise NotImplementedError
    @property
    @abstractmethod
    def fiber_key(self) -> str: raise NotImplementedError
    @property
    def structural_observation(self) -> StructuralObservation:
        return StructuralObservation(file_path=self.file_path, owner_symbol=self.owner_symbol, nominal_witness=self.nominal_witness, line=self.observation_line, observation_kind=self.observation_kind, execution_level=self.observation_execution_level, observed_name=self.observed_name, fiber_key=self.fiber_key)
    @property
    def source_location(self) -> SourceLocation: return SourceLocation(self.file_path, self.observation_line, self.owner_symbol)
class LineSymbolObservationMixin(ABC):
    file_path: str
    line: int
    symbol: str
    observation_line = AliasProperty[int]('line')
    @property
    def owner_symbol(self): return cast(Any, self).symbol
    @property
    def nominal_witness(self): return cast(Any, self).symbol
class LinenoSymbolObservationMixin(ABC):
    file_path: str
    lineno: int
    symbol: str
    observation_line = AliasProperty[int]('lineno')
    @property
    def owner_symbol(self): return cast(Any, self).symbol
@dataclass(frozen=True)
class BuilderCallShape(LinenoSymbolObservationMixin, StructuralObservationTemplate):
    class_name: str | None
    function_name: str | None
    lineno: int
    value_fingerprint: tuple[str, ...]
    source_arity: int
    source_name: str | None
    identity_field_names: tuple[str, ...]
    callee_name: str
    field_names: tuple[str, ...]
    OBSERVATION_KIND: ClassVar[ObservationKind] = ObservationKind.BUILDER_CALL
    observed_name: ClassVar[AliasProperty[str]] = AliasProperty('callee_name')
    @property
    def observation_execution_level(self) -> StructuralExecutionLevel: return StructuralExecutionLevel.FUNCTION_BODY
    @property
    def owner_prefix(self) -> str:
        owner = self.function_name or '<module>'
        return f'{self.class_name}.{owner}' if self.class_name else owner
    @property
    def nominal_witness(self) -> str: return self.class_name or self.function_name or self.symbol
    @property
    def symbol(self) -> str: return f'{self.owner_prefix}:{self.callee_name}'
    @property
    def is_nominal_owner_projection(self) -> bool: return self.class_name == self.callee_name
    @property
    def fiber_key(self) -> str: return f'{self.callee_name}:{self.field_names}:{self.value_fingerprint}'
@dataclass(frozen=True)
class FieldObservation(LinenoSymbolObservationMixin, StructuralObservationTemplate):
    class_name: str
    field_name: str
    lineno: int
    execution_level: StructuralExecutionLevel
    origin_kind: FieldOriginKind
    is_dataclass_family: bool
    value_fingerprint: str | None = None
    annotation_text: str | None = None
    annotation_fingerprint: str | None = None
    observation_execution_level = AliasProperty[StructuralExecutionLevel]('execution_level')
    observed_name: ClassVar[AliasProperty[str]] = AliasProperty('field_name')
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty('field_name')
    nominal_witness: ClassVar[AliasProperty[str]] = AliasProperty('class_name')
    OBSERVATION_KIND = ObservationKind.FIELD
    @property
    def symbol(self): return f'{self.class_name}.{self.field_name}'
@dataclass(frozen=True)
class LiteralDispatchObservation(LineSymbolObservationMixin, DispatchAxisExpression, StructuralObservationTemplate):
    line: int
    symbol: str
    axis_fingerprint: str
    literal_cases: tuple[str, ...]
    literal_kind: LiteralKind
    execution_level: StructuralExecutionLevel
    branch_lines: tuple[int, ...] = ()
    scope_owner: str | None = None
    observation_execution_level = AliasProperty[StructuralExecutionLevel]('execution_level')
    observed_name: ClassVar[AliasProperty[str]] = AliasProperty('dispatch_axis_expression')
    OBSERVATION_KIND = ObservationKind.LITERAL_DISPATCH
    @property
    def nominal_witness(self): return self.scope_owner or self.symbol
    @property
    def fiber_key(self): return f'{self.literal_kind}:{self.axis_fingerprint}'
@dataclass(frozen=True)
class SentinelTypeObservation(LineSymbolObservationMixin, StructuralObservationTemplate):
    line: int
    symbol: str
    sentinel_name: str
    observed_name: ClassVar[AliasProperty[str]] = AliasProperty('sentinel_name')
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty('sentinel_name')
    OBSERVATION_EXECUTION_LEVEL = StructuralExecutionLevel.MODULE_BODY
    OBSERVATION_KIND = ObservationKind.SENTINEL_TYPE
    @property
    def observation_execution_level(self) -> StructuralExecutionLevel: return StructuralExecutionLevel.MODULE_BODY
@dataclass(frozen=True)
class DynamicMethodInjectionObservation(LineSymbolObservationMixin, StructuralObservationTemplate):
    line: int
    symbol: str
    mutator_name: str
    observed_name: ClassVar[AliasProperty[str]] = AliasProperty('mutator_name')
    fiber_key: ClassVar[AliasProperty[str]] = AliasProperty('mutator_name')
    OBSERVATION_KIND = ObservationKind.DYNAMIC_METHOD_INJECTION
    @property
    def observation_execution_level(self) -> StructuralExecutionLevel: return StructuralExecutionLevel.FUNCTION_BODY
@dataclass(frozen=True)
class ModuleExpressionShape(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    expression_key: str
    expression_text: str
@dataclass(frozen=True)
class RestatingSite(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    group: str
    detail: tuple[str, ...]
    _: KW_ONLY
    _variant: str = ''
    _state: tuple[object, ...] = ()
    _fn_targets_enclosing_class: object = None
    _fn_foreign_owner: object = None
    @property
    def location(self): return SourceLocation(self.file_path, self.lineno, self.symbol)
    def targets_enclosing_class(self):
        if self._fn_targets_enclosing_class is not None: return self._fn_targets_enclosing_class(self)
        raise AttributeError('targets_enclosing_class')
    def foreign_owner(self):
        if self._fn_foreign_owner is not None: return self._fn_foreign_owner(self)
        raise AttributeError('foreign_owner')
class DetailNamedSite:
    detail: tuple[str, ...]
    @property
    def name(self) -> str: return self.detail[0]
@dataclass(frozen=True)
class SubjectReading:
    def restated(self, names, scope): return names
    def or_imported_alias(self, alias_name): return self if alias_name is None else ImportedTypeAliasSubject(alias_name)
@dataclass(frozen=True)
class _NonRestatingSubject(SubjectReading):
    def restated(self, names, scope): return ()
@dataclass(frozen=True)
class NoBranchSubject(_NonRestatingSubject):
    @staticmethod
    def asserts(ancestors: Sequence[ast.AST]) -> bool:
        for position in range(len(ancestors) - 1, -1, -1):
            if isinstance((statement := ancestors[position]), ast.stmt): return isinstance(statement, ast.Assert) and position + 1 < len(ancestors) and (ancestors[position + 1] is statement.test)
        return False
    @staticmethod
    def holds(ancestors: Sequence[ast.AST]) -> bool:
        if NoBranchSubject.asserts(ancestors): return True
        for position in range(len(ancestors) - 2, -1, -1):
            holder, held = (ancestors[position], ancestors[position + 1])
            match holder:
                case ast.BoolOp() | ast.UnaryOp(op=ast.Not()): continue
                case ast.If(test=test, body=[ast.Raise()], orelse=[]): return test is held
                case ast.comprehension(ifs=filters): return any((condition is held for condition in filters))
                case ast.Lambda(body=body) if body is held: return position > 0 and NoBranchSubject.passed(ancestors[:position + 1])
            return False
        return False
    @staticmethod
    def passed(ancestors: Sequence[ast.AST]) -> bool:
        lambda_node, holder = (ancestors[-1], ancestors[-2])
        match holder:
            case ast.Call(args=arguments): return any((argument is lambda_node for argument in arguments))
            case ast.keyword(value=value) if value is lambda_node: return len(ancestors) > 2 and isinstance(ancestors[-3], ast.Call)
        return False
@dataclass(frozen=True)
class ForeignSubject(_NonRestatingSubject):
    COMPARISON_METHODS: ClassVar[frozenset[str]] = frozenset(('__eq__', '__ne__', '__lt__', '__le__', '__gt__', '__ge__'))
    UNION_FORMS: ClassVar[frozenset[str]] = frozenset(('typing.Union', 'typing.Optional', 'typing_extensions.Union', 'typing_extensions.Optional'))
    ITERABLE_FORMS: ClassVar[frozenset[str]] = frozenset((f'{module}.{name}' for module, names in (('typing', ('Iterable', 'Iterator', 'Collection', 'Sequence', 'MutableSequence', 'AbstractSet', 'Set', 'FrozenSet', 'List', 'Tuple')), ('collections.abc', ('Iterable', 'Iterator', 'Collection', 'Sequence', 'MutableSequence', 'Set')), ('builtins', ('list', 'tuple', 'set', 'frozenset'))) for name in names))
    def or_imported_alias(self, alias_name: str | None) -> SubjectReading: return self
    @staticmethod
    def proved_a_class(subject: ast.expr, ancestors: Sequence[ast.AST]) -> bool:
        match ancestors[-1]:
            case ast.Call(func=ast.Name(id='issubclass')): pass
            case _: return False
        tested = ast.dump(subject)
        for position in range(len(ancestors) - 2, -1, -1):
            match ancestors[position]:
                case ast.BoolOp(op=ast.And(), values=values):
                    for value in values[:values.index(ancestors[position + 1])]:
                        match value:
                            case ast.Call(func=ast.Name(id='isinstance'), args=[first, ast.Name(id='type')]) if ast.dump(first) == tested: return True
                case _: return False
        return False
@dataclass(frozen=True)
class ForeignUnionSubject(ForeignSubject):
    members: tuple[str, ...]
    def restated(self, names, scope): return () if scope.union_has_foreign_member(self.members) else names
@dataclass(frozen=True)
class ForeignObjectProducerSubject(ForeignUnionSubject): pass
@dataclass(frozen=True)
class ImportedTypeAliasSubject(ForeignSubject):
    alias_name: str
    def restated(self, names, scope): return () if (expanded := scope.expanded_union_members(self.alias_name)) is not None and scope.union_has_foreign_member(expanded) else names
@dataclass(frozen=True)
class DecodedOwnedClassSubject(ForeignSubject):
    decoded: tuple[str, ...]
    def restated(self, names, scope): return tuple((name for name in names if name not in self.decoded))
@dataclass(frozen=True)
class BinaryOperandSubject(DecodedOwnedClassSubject): pass
@dataclass(frozen=True)
class OwnClassBoundaryCoercerSubject(DecodedOwnedClassSubject): pass
@dataclass(frozen=True)
class TypeTestShape(RestatingSite):
    reading: SubjectReading = SubjectReading()
    type_names = AliasProperty[tuple[str, ...]]('detail')
    subject = AliasProperty[str]('group')
    @property
    def owners(self): return frozenset((name.rpartition('.')[0] for name in self.type_names))
    def declared_type_names(self, scope): return tuple((name for name in self.type_names if scope.declares_class(name)))
    def own_type_names(self, scope): return self.reading.restated(self.declared_type_names(scope), scope)
    def spelled_type_names(self, scope): return ()
    def is_foreign_to(self, scanned_module_names): return not self.declared_type_names(scanned_module_names if isinstance(scanned_module_names, DeclaredClassScope) else DeclaredClassScope(tuple(scanned_module_names)))
@dataclass(frozen=True)
class DeclaredNameTestShape(TypeTestShape):
    def spelled_type_names(self, scope): return self.declared_type_names(scope)
    def declared_type_names(self, scope): return tuple((name for name in self.type_names if name in scope.family_class_symbols))
    def is_foreign_to(self, scanned_module_names): return False
@dataclass(frozen=True)
class DeclaredClassScope:
    module_names: tuple[str, ...]
    family_class_symbols: frozenset[str] = frozenset()
    union_type_aliases: tuple[tuple[str, tuple[str, ...]], ...] = ()
    declared_class_symbols: frozenset[str] = frozenset()
    @cached_property
    def _union_type_alias_map(self) -> dict[str, tuple[str, ...]]: return dict(self.union_type_aliases)
    def expanded_union_members(self, name: str) -> tuple[str, ...] | None: return self._union_type_alias_map.get(name)
    def union_has_foreign_member(self, members: tuple[str, ...]) -> bool:
        alias_map = self._union_type_alias_map
        for member in members:
            if (expanded := alias_map.get(member)) is not None:
                if any((not self.declares_module_of(item) for item in expanded)): return True
            elif not self.declares_module_of(member): return True
        return False
    @cached_property
    def _module_name_set(self) -> frozenset[str]: return frozenset(self.module_names)
    @cached_property
    def _module_prefixes(self) -> frozenset[str]:
        prefixes: set[str] = set()
        for scanned in self.module_names:
            prefixes.add(scanned)
            index = scanned.find('.')
            while index != -1:
                prefixes.add(scanned[:index])
                index = scanned.find('.', index + 1)
        return frozenset(prefixes)
    def _inside_scanned_module(self, owner: str) -> bool:
        module_names = self._module_name_set
        index = owner.find('.')
        while index != -1:
            if owner[:index] in module_names: return True
            index = owner.find('.', index + 1)
        return False
    def declares_module_of(self, name: str) -> bool: return (owner := name.rpartition('.')[0]) in self._module_prefixes or self._inside_scanned_module(owner)
    @cached_property
    def _declared_class_simple_names(self) -> frozenset[str]: return frozenset((symbol.rpartition('.')[2] for symbol in self.declared_class_symbols))
    def declares_class(self, name: str) -> bool:
        owner, _, short = name.rpartition('.')
        return (True if not self.declared_class_symbols or name in self.declared_class_symbols else any((self.declares_class(member) for member in expanded)) if (expanded := self.expanded_union_members(name)) is not None else short in self._declared_class_simple_names) if owner in self._module_name_set else not self.declared_class_symbols or short in self._declared_class_simple_names if owner in self._module_prefixes else not self.declared_class_symbols or name in self.declared_class_symbols if self._inside_scanned_module(owner) else False
@dataclass(frozen=True)
class TypeTestModule:
    module_name: str
    sites: tuple[TypeTestShape, ...]
@dataclass(frozen=True)
class ForeignFamilySiteShape(LinenoSymbolObservationMixin):
    file_path: str
    lineno: int
    symbol: str
    family: str
@dataclass(frozen=True)
class StaticProjectionSiteShape(ForeignFamilySiteShape):
    projector: str
@dataclass(frozen=True)
class ForeignFamilySiteModule:
    module_name: str
    sites: tuple[ForeignFamilySiteShape, ...]
@dataclass(frozen=True)
class RegistrationShape:
    file_path: str
    lineno: int
    registry_name: str
    registered_class: str
    key_fingerprint: str
    key_expression: str
    @classmethod
    def from_assignment(cls, parsed_module: ModulePathRecord, node: ast.Assign, registry_name: str, key_fingerprint: str) -> RegistrationShape:
        if not isinstance(node.value, ast.Name): raise TypeError('Registration assignment value must be a class name')
        return cls(file_path=parsed_module.file_path, lineno=node.lineno, registry_name=registry_name, registered_class=node.value.id, key_fingerprint=key_fingerprint, key_expression=ast.unparse(node.targets[0].slice) if isinstance(node.targets[0], ast.Subscript) else '...')
    @classmethod
    def from_registration_call(cls, parsed_module: ModulePathRecord, node: ast.Call, registry_name: str, registered_class: str, key_fingerprint: str) -> RegistrationShape:
        return cls(file_path=parsed_module.file_path, lineno=node.lineno, registry_name=registry_name, registered_class=registered_class, key_fingerprint=key_fingerprint, key_expression=ast.unparse(node.args[1] if len(node.args) >= 2 else node.args[0]))
    @classmethod
    def from_decorator(cls, parsed_module: ModulePathRecord, node: ast.ClassDef, decorator: ast.Call, registry_name: str, key_fingerprint: str) -> RegistrationShape:
        return cls(file_path=parsed_module.file_path, lineno=node.lineno, registry_name=registry_name, registered_class=node.name, key_fingerprint=key_fingerprint, key_expression=ast.unparse(decorator.args[1] if len(decorator.args) >= 2 else ast.Constant(value=node.name)))
    @classmethod
    def from_factory_decorator(cls, parsed_module: ModulePathRecord, node: ast.ClassDef, registry_name: str, key_expression: str, key_fingerprint: str) -> RegistrationShape:
        return cls(file_path=parsed_module.file_path, lineno=node.lineno, registry_name=registry_name, registered_class=node.name, key_fingerprint=key_fingerprint, key_expression=key_expression)
    @property
    def symbol(self) -> str: return f'{self.registry_name}[...] = {self.registered_class}'
_PUBLIC_EXPORT_POLICY = PublicExportPolicy(module_name=__name__, include_enums=True, exclude_abstract=True, root_types=(StructuralObservationCarrier,))
__all__ = derive_public_exports(globals(), _PUBLIC_EXPORT_POLICY)
