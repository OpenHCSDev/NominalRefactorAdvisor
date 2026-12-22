from __future__ import annotations
from nominal_refactor_advisor.class_creation_store import CreationCallee, FunctionNode, AUTO_REGISTER_META, MODELLED_BINDINGS, MODELLED_METACLASSES, NO_BINDINGS, CreatedClassStore, CreationBindings, _functions, module_callees
from nominal_refactor_advisor.class_families.declarative import declare_member, declare_record
import ast
import builtins
import copy
import dataclasses
import hashlib
import inspect
import re
import sys
import typing
from abc import ABC, abstractmethod
from bisect import bisect_left
from collections import defaultdict, deque
from collections.abc import Collection, Hashable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import MISSING, Field, dataclass, field, replace, fields as dataclass_fields
from enum import StrEnum, nonmember
from functools import cache, cached_property, singledispatchmethod
from pathlib import Path
from types import MappingProxyType
from tree_sitter import Node
from typing import Any, Callable, ClassVar, Generic, Iterable, NamedTuple, Self, TypeAlias, TypeVar, cast
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.python_module_identity import PythonImportNamespace
from nominal_refactor_advisor.resident_store import ResidentRepoStore, SingletonValue, sheddable_lru_cache
from nominal_refactor_advisor.annotation_semantics import NOMINAL_ANNOTATION_SOURCE_AUTHORITY
from nominal_refactor_advisor.ast_field_decoders import TYPE_PARAMETERS, declared_annotations, end_line_numbers, optional_values, variadic_parameters
from nominal_refactor_advisor.codemod_import_scopes import ModuleImportScope, TypeCheckingGuardProjection
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.ast_projection import CallKeyword, ExpressionReference, CallKeywords, KeyT, NoStatementValue, StatementValue, StatementValueQuestion, StatementValues, SuppliedValue, single_name_targets, FunctionDefVisitorMixin
from nominal_refactor_advisor.cache_checkout import CheckoutRelocation
from nominal_refactor_advisor.ast_tools import AstFreeCollectedFamily, StableCacheDigest, fast_portable_cache_digest, CollectedFamilyCacheContext, CompactModuleIdentity, CollectedFamily, suspend_cyclic_gc, CollectedFamilyDemand, LexicalSyntaxScope, ModuleAnnotationEvaluationMode, ParsedModule, ParsedModuleFact, SourceModule, collect_family_items, fast_ast_dump, statements_without_docstring
from nominal_refactor_advisor.class_method_facets import CompactClassMethod, DecoratorBindings, _compact_class_methods, _is_classmethod
from nominal_refactor_advisor.field_order_summaries import FunctionOrderSummary
from nominal_refactor_advisor.class_references import ClassReferenceRole, CompactClassReference, CompactScriptScope, reads_as_type, subclass_test_subject
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority, _UniqueKnownSymbolSuffixIndex, referenced_bases, _terminal_reference_name, _unique_known_symbol_by_suffix, followed_reexports, iter_class_definitions
from nominal_refactor_advisor.class_syntax_facets import CompactClassMemberDeclaration, CompactClassSyntaxFacets, CompactKeyedTableAxis, CompactNamedProjectionSurface, CompactClosedAxisBranchFunction, CompactNamedProjectionSurface, CompactSortedKeyCall, CompactSourceLocation, ModuleClassSyntaxFacets, ModuleClassSyntaxFacetsWithoutAutoregister, _class_nominal_reference_root_names, _class_reference_root_names, _compact_base_argument_sources, _compact_base_key_type_names, _compact_class_member_declarations, _compact_keyed_table_axes, _compact_named_projection_surfaces, _compact_sorted_key_calls, _trim_leading_docstring
from nominal_refactor_advisor.collection_algebra import IdentityHandleMultiplicityProjection, SequenceViews, UniqueIdentityIndexAuthority, sorted_tuple
from nominal_refactor_advisor.class_mro import ClassMroAuthority, NativeMroBase, DeclarationMroType, DeclaredBases, ProvedCreationBases
from nominal_refactor_advisor.overlap_receipts import OverlapReceiptKind
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.public_exports import CompactModulePublicExportContract, CompactPublicNameExposure, module_public_export_contract
from nominal_refactor_advisor.registration_facets import CompactManualSelectorAxis, CompactManualSubclassRosterRoot, FamilyWalkRoot, NoWalkRoot, _autoregister_registry_key_attr_name, _compact_manual_selector_axes, _compact_manual_subclass_roster_roots, _compact_predicate_selected_methods, _direct_class_assignments, _is_registration_authority, _string_constant, registry_config_walk_root
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.source_entry import ImportedSourceModuleEntryPremise
from nominal_refactor_advisor.value_expression import LexicalValueReference, MappingKeyResolverABC
from nominal_refactor_advisor.declaration_dependencies import ModuleLexicalDependencyProjection
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection, ConstantProperty
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY, NoEnumDeclaration, PythonEnumDeclarationFacet
from nominal_refactor_advisor.export_tools import PYTHON_PUBLIC_EXPORT_ASSIGNMENT
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, LEXICAL_SCOPE_BINDING_AUTHORITY, ScopeBindingCollector
from nominal_refactor_advisor.native_declarations import DataclassRuntimeDeclaration as DataclassRuntimeDeclaration, NativeDeclaration, QualifiedDeclaration
from nominal_refactor_advisor.native_syntax import NativePythonSyntaxIndex
from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
from nominal_refactor_advisor.read_sources import EmbeddedSource, EmbeddedSources
from nominal_refactor_advisor.product_flow import SourceProductFlowProjection, source_product_flow_projection
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.source_execution import SourceModuleExecution
from nominal_refactor_advisor.semantic_algebra import DirectedGraph
from nominal_refactor_advisor.source_geometry import ClassHeaderSourceSpan as ClassHeaderSourceSpan
from nominal_refactor_advisor.taxonomy import AttributedStrEnum

class CompactProductAuthorityViolation(AttributedStrEnum):
    explanation: str
    implicated_member_names: tuple[str, ...]
    hides_fields: bool = nonmember(False)
    UNRESOLVED_DATACLASS_DECORATOR = ('unresolved_dataclass_decorator', 'the dataclass decorator does not resolve to the standard-library declaration', (), True)
    MULTIPLE_DATACLASS_DECORATORS = ('multiple_dataclass_decorators', 'more than one dataclass decorator applies to the same declaration', (), True)
    GENERATED_INIT_DISABLED = ('generated_init_disabled', 'the dataclass declaration does not retain its generated initializer', ())
    DYNAMIC_DATACLASS_OPTIONS = ('dynamic_dataclass_options', 'the dataclass constructor options cannot be resolved statically', (), True)
    CUSTOM_CLASS_DECORATOR = ('custom_class_decorator', 'another class decorator can replace or mutate the dataclass declaration', (), True)
    CUSTOM_CLASS_CREATION = ('custom_class_creation', 'class keywords or a custom metaclass can change construction semantics', ())
    "Whether creation keeps the fields is `ClassCreationProof.require_construction_kept`'s."
    CUSTOM_PRODUCT_LIFECYCLE = ('custom_product_lifecycle', 'a class-owned lifecycle hook can change construction or field projection', ('__delattr__', '__getattr__', '__getattribute__', '__init__', '__init_subclass__', '__new__', '__post_init__', '__setattr__', '__slots__'))
    FIELD_MEMBER_COLLISION = ('field_member_collision', 'a dataclass field name is rebound by another class member', ())
    UNRESOLVED_FIELD_ROLE = ('unresolved_field_role', 'a field role or default cannot be proven to preserve plain stored projection', ())
    INIT_ONLY_FIELD = ('init_only_field', 'an InitVar constructor parameter is not a stored product field', ())
    NON_INIT_FIELD = ('non_init_field', 'a stored field is excluded from the generated initializer', ())
    DYNAMIC_FIELD_SCHEMA = ('dynamic_field_schema', 'class execution can add or replace annotations outside the direct field declarations', (), True)
    NESTED_CLASS_SCOPE = ('nested_class_scope', 'the enclosing class namespace prevents exact module-binding recovery', (), True)
    INCOMPLETE_BASE_RESOLUTION = ('incomplete_base_resolution', 'not every direct base resolves to one repository declaration', (), True)
    MULTIPLE_PRODUCT_BASES = ('multiple_product_bases', 'the product schema requires an unproved multiple-inheritance linearization', ())
    NON_DATACLASS_BASE = ('non_dataclass_base', 'a direct base lacks a closed dataclass product declaration', ())
    CYCLIC_PRODUCT_LINEAGE = ('cyclic_product_lineage', 'the product declaration participates in a cyclic inheritance graph', (), True)
    "Whether the declaration's dataclass fields cannot be read from its source."
    def is_violated_by_member_names(self, member_names: frozenset[str]) -> bool: return bool(member_names.intersection(self.implicated_member_names))

class CompactProductDeclarationFailure(NamedTuple):
    line: int
    violation: CompactProductAuthorityViolation

ProductDeclarationSite = declare_record('ProductDeclarationSite', [('class_symbol', 'str'), ('file_path', 'str'), ('line', 'int')], kw_only=True)
CompactProductAuthorityFailure = declare_record('CompactProductAuthorityFailure', [('violation', 'CompactProductAuthorityViolation')], _bases=(ProductDeclarationSite,), kw_only=True)

def _dataclass_decorator_failures(decorator: ast.expr) -> tuple[CompactProductDeclarationFailure, ...]:
    if not isinstance(decorator, ast.Call): return ()
    violations: list[CompactProductAuthorityViolation] = []
    keyword_names = tuple((keyword.arg for keyword in decorator.keywords))
    if decorator.args or any((name is None for name in keyword_names)): violations.append(CompactProductAuthorityViolation.DYNAMIC_DATACLASS_OPTIONS)
    if len((init_values := tuple((keyword.value for keyword in decorator.keywords if keyword.arg == 'init')))) > 1 or (init_values and (not isinstance(init_values[0], ast.Constant) or not isinstance(init_values[0].value, bool))):
        violations.append(CompactProductAuthorityViolation.DYNAMIC_DATACLASS_OPTIONS)
    elif init_values and (not init_values[0].value): violations.append(CompactProductAuthorityViolation.GENERATED_INIT_DISABLED)
    return tuple((CompactProductDeclarationFailure(decorator.lineno, violation) for violation in dict.fromkeys(violations)))

ModuleTopLevelFunctions = declare_record('ModuleTopLevelFunctions', [('functions', 'Mapping[str, FunctionNode]')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(_functions(parsed_module.module.body)))})
ModuleTopLevelCallees = declare_record('ModuleTopLevelCallees', [('callees', 'Mapping[str, CreationCallee]')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(module_callees(parsed_module.module.body)))})

class ClassRegistryFacts(NamedTuple):
    metaclass_references: tuple[CompactNominalReference, ...] = ()
    base_references: tuple[CompactNominalReference, ...] = ()
    stores_created_class: bool = False
    stores_subclass: bool = False
    keeps_bases: bool = True
    'Used as a metaclass, creation keeps the order C3 gives the declared bases\n    (`CreatedClassStore.keeps_bases`).'
    metaclass_bindings: CreationBindings = NO_BINDINGS
    'Used as a metaclass, what its creation binds on each class it creates.'
    subclass_hook_bindings: CreationBindings = NO_BINDINGS
    'Used as a base, what its `__init_subclass__` binds on each subclass.'
    module_stores_bases: bool = False
    "Its module stores some class's `__bases__` (`ModuleBasesStores`)."
    walk_root: FamilyWalkRoot = NoWalkRoot()
    'Where the family the class declares looks for its members (`FamilyWalkRoot`).'
    @classmethod
    def of_class(cls, node: ast.ClassDef, module_binding_snapshot: ModuleNominalBindingSnapshot, parsed_module: ParsedModule) -> ClassRegistryFacts:
        creation = CreatedClassStore.of_module_callees(node, parsed_module.fact(ModuleTopLevelCallees).callees)
        return cls(metaclass_references=tuple((module_binding_snapshot.reference_for(parts) for keyword in node.keywords if keyword.arg == 'metaclass' if (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(keyword.value)).attribute_chain) is not None)), base_references=_compact_base_references(node, module_binding_snapshot), stores_created_class=creation.stores_created_class(), stores_subclass=creation.stores_subclass(), keeps_bases=creation.keeps_bases(), metaclass_bindings=creation.metaclass_bindings(), subclass_hook_bindings=creation.subclass_hook_bindings(), module_stores_bases=bool(parsed_module.fact(ModuleBasesStores).lines), walk_root=registry_config_walk_root(parsed_module, node))

class NotStandardDataclass(ValueError): """A class that is not a standard `dataclasses.dataclass` declaration."""

class DataclassFrozenness(StrEnum):
    FROZEN = 'frozen'
    MUTABLE = 'mutable'
    UNKNOWN = 'unknown'
    UNDECLARED = 'undeclared'
    @classmethod
    def of_keywords(cls, keywords: Iterable[ast.keyword]) -> DataclassFrozenness:
        values = tuple((keyword.value for keyword in keywords if keyword.arg == 'frozen'))
        return cls.MUTABLE if not values else cls.UNKNOWN if len(values) > 1 or not (isinstance(values[0], ast.Constant) and isinstance(values[0].value, bool)) else cls.FROZEN if values[0].value else cls.MUTABLE
    @staticmethod
    def agree(frozenness: Iterable[DataclassFrozenness]) -> bool: return len((declared := (frozenset(frozenness) - {DataclassFrozenness.UNDECLARED}))) <= 1 and DataclassFrozenness.UNKNOWN not in declared

class CompactDataclassFacet(ABC):
    __slots__ = ()
    runtime_declaration: DataclassRuntimeDeclaration | None
    fields: tuple[CompactDataclassFieldDeclaration, ...]
    failures: tuple[CompactProductDeclarationFailure, ...]
    frozenness: DataclassFrozenness
    @property
    @abstractmethod
    def declared_by(self) -> str: """What declares the class, in a reason's words."""
    def semantics_key(self) -> tuple[object, ...]: return (type(self), self.runtime_declaration, tuple((failure.violation for failure in self.failures)), self.frozenness, tuple(((declared_field.name, declared_field.role, declared_field.binding, declared_field.declaration_call) for declared_field in self.fields)))
    def with_settled_field_declarations(self, index: FieldDeclarationIndex) -> Self: return self if (settled := tuple((member.settled(index) for member in self.fields))) == self.fields else replace(self, fields=settled)
    def unsettled_declaration_callees(self) -> tuple[str, ...]:
        callees: list[str] = []
        for member in self.fields: member.record_declaration_callee(callees)
        return tuple(callees)
    def declaration_calls(self) -> tuple[CompactFieldDeclarationCall, ...]:
        calls: list[CompactFieldDeclarationCall] = []
        for member in self.fields: member.record_declaration_call(calls)
        return tuple(calls)
    @abstractmethod
    def require_standard(self, reason: str) -> CompactDataclassDeclaration: raise NotImplementedError
    @property
    @abstractmethod
    def generates_construction(self) -> bool: raise NotImplementedError
    @abstractmethod
    def refuse_inherited_fields(self, heir_qualname: str) -> None: raise NotImplementedError
    @abstractmethod
    def base_lineage_in(self, composer: _ProductLineageComposer, base_symbol: str, heir: CompactIndexedClass, pending_symbols: frozenset[str]) -> _CompactProductLineage: raise NotImplementedError
    @abstractmethod
    def product_resolution_in(self, composer: _ProductLineageComposer, class_symbol: str, indexed_class: CompactIndexedClass) -> CompactProductAuthorityResolution: raise NotImplementedError
    def has_positional_init_field(self) -> bool: return False
    def moves_keyword_only_field(self, field_names: Iterable[str]) -> bool: return False
    def reordered_own_fields(self, owner_fields: tuple[str, ...], inherited: frozenset[str]) -> tuple[list[str], list[str]] | None: return None

@dataclass(frozen=True, slots=True)
class CompactDataclassDeclaration(CompactDataclassFacet):
    runtime_declaration: DataclassRuntimeDeclaration | None
    fields: tuple[CompactDataclassFieldDeclaration, ...]
    failures: tuple[CompactProductDeclarationFailure, ...] = ()
    frozenness: DataclassFrozenness = DataclassFrozenness.MUTABLE
    def require_standard(self, reason: str) -> CompactDataclassDeclaration:
        if self.runtime_declaration is None or not self.runtime_declaration.is_dataclass_decorator: raise NotStandardDataclass(reason)
        return self
    generates_construction = ConstantProperty[bool](True)
    @property
    def declared_by(self) -> str: return 'a dataclass-like decorator NRA does not know' if self.runtime_declaration is None else f'`{self.runtime_declaration.qualified_name}`'
    def moves_keyword_only_field(self, field_names: Iterable[str]) -> bool:
        moved = frozenset(field_names)
        return any((field.name in moved and (not field.binding.allows_positional) for field in self.fields))
    def refuse_inherited_fields(self, heir_qualname: str) -> None: raise ValueError(f'`{heir_qualname}` inherits dataclass fields')
    def base_lineage_in(self, composer: _ProductLineageComposer, base_symbol: str, heir: CompactIndexedClass, pending_symbols: frozenset[str]) -> _CompactProductLineage: return composer.compose(base_symbol, self, pending_symbols | frozenset((heir.symbol,)))
    def product_resolution_in(self, composer: _ProductLineageComposer, class_symbol: str, indexed_class: CompactIndexedClass) -> CompactProductAuthorityResolution: return composer.resolve(class_symbol, indexed_class, self)
    def has_positional_init_field(self) -> bool: return any((field.role.contributes_semantic_field and field.binding.allows_positional for field in self.fields))
    def reordered_own_fields(self, owner_fields: tuple[str, ...], inherited: frozenset[str]) -> tuple[list[str], list[str]] | None:
        if not all((field.role.has_known_field_position for field in self.fields)): return None
        own_names = tuple((field.name for field in self.fields if field.role.contributes_semantic_field))
        moved = frozenset(owner_fields)
        before = [name for name in own_names if name not in inherited]
        return (before, after) if before != (after := [name for name in dict.fromkeys((*owner_fields, *(name for name in own_names if name not in moved))) if name not in inherited]) else None

@dataclass(frozen=True, slots=True)
class NoDataclassDeclaration(CompactDataclassFacet, SingletonValue):
    runtime_declaration = None
    fields = ()
    failures = ()
    frozenness = DataclassFrozenness.UNDECLARED
    def require_standard(self, reason: str) -> CompactDataclassDeclaration: raise NotStandardDataclass(reason)
    generates_construction = ConstantProperty[bool](False)
    declared_by = ConstantProperty[str]('no dataclass decorator')
    def refuse_inherited_fields(self, heir_qualname: str) -> None: return None
    def base_lineage_in(self, composer: _ProductLineageComposer, base_symbol: str, heir: CompactIndexedClass, pending_symbols: frozenset[str]) -> _CompactProductLineage: return _CompactProductLineage((), (composer.failure(heir, CompactProductAuthorityViolation.NON_DATACLASS_BASE),))
    def product_resolution_in(self, composer: _ProductLineageComposer, class_symbol: str, indexed_class: CompactIndexedClass) -> CompactProductAuthorityResolution: return AbsentCompactProductAuthority(class_symbol)

@dataclass(frozen=True)
class ForeignBase:
    spelled: str
    STANDARD_MODULES: ClassVar[tuple[str, ...]] = ('builtins', 'abc', 'typing', 'collections.abc', 'enum')
    def may_declare(self, name: str) -> bool:
        module_name, _, attribute = self.spelled.split('[', 1)[0].rpartition('.')
        for candidate in (module_name,) if module_name else self.STANDARD_MODULES:
            if isinstance((base := (None if (module := sys.modules.get(candidate)) is None else getattr(module, attribute, None))), type) or hasattr(base, '__mro_entries__'):
                return hasattr(base, name) and getattr(base, name) is not getattr(object, name, None)
        return True

@dataclass(frozen=True, slots=True)
class ClassDeclaration(QualifiedDeclaration):
    symbol: str
    module_name: str
    qualname: str
    simple_name: str
    file_path: str
    line: int
    declared_base_names: tuple[str, ...]
    resolved_base_symbols: tuple[str, ...] = field(default=(), kw_only=True)
    dataclass_declaration: CompactDataclassFacet = field(default_factory=NoDataclassDeclaration, kw_only=True)
    class_decorators_are_promotion_safe: bool = field(default=True, kw_only=True)
    registry_facts: ClassRegistryFacts = field(default=ClassRegistryFacts(), kw_only=True)
    declares_autoregister_meta: bool = field(default=False, kw_only=True)
    'Whether its metaclass registers the classes it creates; set by the index.'
    qualified_name = AliasProperty[str]('symbol')
    @property
    def member_binding_names(self) -> frozenset[str]: raise NotImplementedError(type(self).__name__)
    def ast_class_node(self) -> ast.ClassDef | None: return None
    @property
    def unresolved_base_names(self) -> tuple[str, ...]:
        if len(self.resolved_base_symbols) == len(self.declared_base_names): return ()
        resolved = {symbol.rsplit('.', 1)[-1] for symbol in self.resolved_base_symbols}
        return tuple((spelled for spelled in self.declared_base_names if spelled.split('[', 1)[0].rsplit('.', 1)[-1] not in resolved))
    def with_resolved_base_symbols(self, resolved_base_symbols: tuple[str, ...]) -> Self: return self if resolved_base_symbols == self.resolved_base_symbols else replace(self, resolved_base_symbols=resolved_base_symbols)
    def with_registering_metaclass(self, authority: RegisteringMetaclassAuthority[Any]) -> Self: return self if (registers := authority.registers_remembered(self)) == self.declares_autoregister_meta else replace(self, declares_autoregister_meta=registers)

CompactClassValueConstruction = declare_record('CompactClassValueConstruction', [('assigned_name', 'str'), ('constructor_name', 'str'), ('keyword_names', 'tuple[str, ...]'), ('line', 'int')])

class CompactNominalReference(ABC):
    __slots__ = ()
    source_parts: tuple[str, ...]
    @staticmethod
    def bound_as(parts: tuple[str, ...], binding: CompactNominalBinding | None) -> CompactNominalReference: return UnboundNominalReference(parts) if binding is None else BoundNominalReference(parts, binding)
    @property
    @abstractmethod
    def resolved_parts(self) -> tuple[str, ...]: raise NotImplementedError
    @property
    def qualified_name(self) -> str: return '.'.join(self.resolved_parts)
    @property
    def simple_name(self) -> str: return self.resolved_parts[-1]
    @abstractmethod
    def sort_into(self, bound: list[BoundNominalReference], unbound: list[UnboundNominalReference]) -> None: raise NotImplementedError
    @abstractmethod
    def settled_qualified_name(self, authority: RegisteringMetaclassAuthority[Any], module_name: str) -> str | None: raise NotImplementedError
    @abstractmethod
    def shares_binding_with(self, other: CompactNominalReference) -> bool: raise NotImplementedError
    @abstractmethod
    def has_bound_name(self, qualified_name: str) -> bool: raise NotImplementedError
    @abstractmethod
    def names_builtin(self, expected_parts: tuple[str, ...]) -> bool: raise NotImplementedError
    @property
    @abstractmethod
    def builtin_qualified_name(self) -> str: raise NotImplementedError
    @abstractmethod
    def known_symbol_beyond(self, candidate: str, module_name: str, known_symbols: Collection[str], unique_symbols_by_suffix: _UniqueKnownSymbolSuffixIndex) -> str | None: raise NotImplementedError
    @abstractmethod
    def followed_past_reexports(self, import_aliases_by_module_name: Mapping[str, Mapping[str, str]], followed_cache: dict[str, str] | None=None) -> Self: raise NotImplementedError

@dataclass(frozen=True, slots=True)
class BoundNominalReference(CompactNominalReference):
    source_parts: tuple[str, ...]
    root_binding: CompactNominalBinding
    followed_qualified_name: str | None = None
    @property
    def resolved_parts(self) -> tuple[str, ...]: return tuple(self.followed_qualified_name.split('.')) if self.followed_qualified_name is not None else (*self.root_binding.qualified_name.split('.'), *self.source_parts[1:])
    @property
    def qualified_name(self) -> str: return self.followed_qualified_name if self.followed_qualified_name is not None else self.root_binding.qualified_name if len(self.source_parts) <= 1 else f"{self.root_binding.qualified_name}.{'.'.join(self.source_parts[1:])}"
    @property
    def simple_name(self) -> str: return self.followed_qualified_name.rsplit('.', 1)[-1] if self.followed_qualified_name is not None else self.source_parts[-1] if len(self.source_parts) > 1 else self.root_binding.qualified_name.rsplit('.', 1)[-1]
    def sort_into(self, bound: list[BoundNominalReference], unbound: list[UnboundNominalReference]) -> None: bound.append(self)
    def settled_qualified_name(self, authority: RegisteringMetaclassAuthority[Any], module_name: str) -> str | None: return self.qualified_name
    def shares_binding_with(self, other: CompactNominalReference) -> bool: return other.has_bound_name(self.qualified_name)
    def has_bound_name(self, qualified_name: str) -> bool: return self.qualified_name == qualified_name
    def names_builtin(self, expected_parts: tuple[str, ...]) -> bool: return self.resolved_parts[0] == 'builtins' and self.resolved_parts == expected_parts
    builtin_qualified_name = AliasProperty[str]('qualified_name')
    def known_symbol_beyond(self, candidate: str, module_name: str, known_symbols: Collection[str], unique_symbols_by_suffix: _UniqueKnownSymbolSuffixIndex) -> str | None: return unique_symbols_by_suffix.root_relative_match(candidate) if self.root_binding.kind.projects_as_import_alias else None
    def followed_past_reexports(self, import_aliases_by_module_name: Mapping[str, Mapping[str, str]], followed_cache: dict[str, str] | None=None) -> Self:
        current = self.qualified_name
        if followed_cache is not None:
            if (cached := followed_cache.get(current)) is not None: followed = cached
            else:
                followed = followed_reexports(current, import_aliases_by_module_name)
                followed_cache[current] = followed
        else: followed = followed_reexports(current, import_aliases_by_module_name)
        return self if followed == current else type(self)(self.source_parts, self.root_binding, followed)

UnboundNominalReference = declare_record('UnboundNominalReference', [('source_parts', 'tuple[str, ...]')], _bases=(CompactNominalReference,), slots=True, namespace={'resolved_parts': AliasProperty[tuple[str, ...]]('source_parts'), 'sort_into': lambda self, bound, unbound: (unbound.append(self), None)[1], 'settled_qualified_name': lambda self, authority, module_name: authority.star_settled_name(self, module_name), 'shares_binding_with': lambda self, other: False, 'has_bound_name': lambda self, qualified_name: False, 'names_builtin': lambda self, expected_parts: False, 'builtin_qualified_name': property(lambda self: f'{builtins.__name__}.{parts[0]}' if len((parts := self.source_parts)) == 1 and hasattr(builtins, parts[0]) else self.qualified_name), 'known_symbol_beyond': lambda self, candidate, module_name, known_symbols, unique_symbols_by_suffix: module_local if (module_local := '.'.join((module_name, *self.source_parts))) in known_symbols else None, 'followed_past_reexports': lambda self, import_aliases_by_module_name, followed_cache=None: self})
MemberAnswerT = TypeVar('MemberAnswerT')

@dataclass(frozen=True)
class CompactCallableDeclaration:
    __slots__ = ()
    name: str
    line: int

@dataclass(frozen=True)
class CompactAnnotatedReturnDeclaration(CompactCallableDeclaration):
    __slots__ = ()
    return_annotation_expression: str

CompactAnnotatedFunctionReturn = declare_record('CompactAnnotatedFunctionReturn', [('is_async', 'bool', False)], _bases=(CompactAnnotatedReturnDeclaration,), slots=True)
_NON_PROPERTY_BINDING_LABELS: dict[str, str] = {'instance': 'method', 'classmethod': '`@classmethod`', 'staticmethod': '`@staticmethod`'}

@dataclass(frozen=True)
class CompactCallableMemberDeclaration(CompactCallableDeclaration, ABC):
    __slots__ = ()
    parameter_annotations: tuple[tuple[int, str, str], ...] = field(default=(), kw_only=True)
    binding_kind: str = field(default='instance', kw_only=True)
    is_coroutine: bool = field(default=False, kw_only=True)
    min_call_args: int = field(default=0, kw_only=True)
    max_call_args: int | None = field(default=None, kw_only=True)
    def non_property_kind_label(self) -> str | None: return _NON_PROPERTY_BINDING_LABELS.get(self.binding_kind)
    def signature_compatible_with(self, other: CompactCallableMemberDeclaration) -> bool:
        return not (self.binding_kind != other.binding_kind or self.is_coroutine != other.is_coroutine or (self.max_call_args is not None and other.min_call_args > self.max_call_args) or (other.max_call_args is not None and self.min_call_args > other.max_call_args))
    @abstractmethod
    def answer(self, owner: CompactIndexedClass, answers: ClassMemberAnswersABC[MemberAnswerT]) -> MemberAnswerT: raise NotImplementedError

CompactAnnotatedProperty = declare_record('CompactAnnotatedProperty', _bases=(CompactAnnotatedReturnDeclaration, CompactCallableMemberDeclaration), slots=True, namespace={'answer': lambda self, owner, answers: answers.annotated_property(owner, self)})
CompactAnnotatedMethod = declare_record('CompactAnnotatedMethod', _bases=(CompactAnnotatedFunctionReturn, CompactCallableMemberDeclaration), slots=True, namespace={'answer': lambda self, owner, answers: answers.annotated_method(owner, self)})
CompactUnannotatedCallable = declare_record('CompactUnannotatedCallable', _bases=(CompactCallableMemberDeclaration,), slots=True, namespace={'answer': lambda self, owner, answers: answers.unannotated_callable(owner, self)})

class ClassMemberAnswersABC(ABC, Generic[MemberAnswerT]):
    @abstractmethod
    def assigned(self, owner: CompactIndexedClass, declaration: CompactClassMemberDeclaration) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def annotated_property(self, owner: CompactIndexedClass, declaration: CompactAnnotatedProperty) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def annotated_method(self, owner: CompactIndexedClass, declaration: CompactAnnotatedMethod) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def unannotated_callable(self, owner: CompactIndexedClass, declaration: CompactUnannotatedCallable) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def missing(self) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def ambiguous(self) -> MemberAnswerT: raise NotImplementedError
    @abstractmethod
    def open(self) -> MemberAnswerT: raise NotImplementedError

class DefinedMemberAnswers(ClassMemberAnswersABC[MemberAnswerT]):
    @abstractmethod
    def defined(self, owner: CompactIndexedClass, declaration: CompactCallableMemberDeclaration) -> MemberAnswerT: raise NotImplementedError
    def annotated_property(self, owner: CompactIndexedClass, declaration: CompactAnnotatedProperty) -> MemberAnswerT: return self.defined(owner, declaration)
    def annotated_method(self, owner: CompactIndexedClass, declaration: CompactAnnotatedMethod) -> MemberAnswerT: return self.defined(owner, declaration)
    def unannotated_callable(self, owner: CompactIndexedClass, declaration: CompactUnannotatedCallable) -> MemberAnswerT: return self.defined(owner, declaration)

DefinedT = TypeVar('DefinedT')
DefinedOrAbsent = declare_member('DefinedOrAbsent', (DefinedMemberAnswers[tuple[DefinedT, ...]],), assigned=lambda self, owner, declaration: (), missing=lambda self: (), ambiguous=lambda self: (), open=lambda self: ())
ProvedUnbound = declare_member('ProvedUnbound', (DefinedMemberAnswers[bool],), defined=lambda self, owner, declaration: False, assigned=lambda self, owner, declaration: False, missing=lambda self: True, ambiguous=lambda self: False, open=lambda self: False)

class ClassMemberLookup(ABC):
    @abstractmethod
    def answer(self, answers: ClassMemberAnswersABC[MemberAnswerT]) -> MemberAnswerT: raise NotImplementedError

AssignedClassMember = declare_record('AssignedClassMember', [('owner', 'CompactIndexedClass'), ('declaration', 'CompactClassMemberDeclaration')], _bases=(ClassMemberLookup,), namespace={'answer': lambda self, answers: answers.assigned(self.owner, self.declaration)})
CallableClassMember = declare_record('CallableClassMember', [('owner', 'CompactIndexedClass'), ('declaration', 'CompactCallableMemberDeclaration')], _bases=(ClassMemberLookup,), namespace={'answer': lambda self, answers: self.declaration.answer(self.owner, answers)})
MissingClassMember = declare_member('MissingClassMember', (ClassMemberLookup,), answer=lambda self, answers: answers.missing())
AmbiguousClassMember = declare_member('AmbiguousClassMember', (ClassMemberLookup,), answer=lambda self, answers: answers.ambiguous())
OpenClassMember = declare_member('OpenClassMember', (ClassMemberLookup,), answer=lambda self, answers: answers.open())

class CompactDataclassFieldRole(AttributedStrEnum):
    contributes_stored_init_field: bool
    contributes_semantic_field: bool
    authority_violation: CompactProductAuthorityViolation | None
    annotation_qualified_names: tuple[str, ...]
    init_parameter: bool | None = nonmember(None)
    STORED_INIT = ('stored_init', True, True, None, (), True)
    CLASS_VARIABLE = ('class_variable', False, False, None, ('typing.ClassVar',), False)
    KEYWORD_ONLY_SENTINEL = ('keyword_only_sentinel', False, False, None, ('dataclasses.KW_ONLY',), False)
    STORED_NON_INIT = ('stored_non_init', False, True, CompactProductAuthorityViolation.NON_INIT_FIELD, (), False)
    INIT_ONLY = ('init_only', False, True, CompactProductAuthorityViolation.INIT_ONLY_FIELD, ('dataclasses.InitVar',), True)
    UNRESOLVED = ('unresolved', False, False, CompactProductAuthorityViolation.UNRESOLVED_FIELD_ROLE, ())
    DECLARED_BY_CALL = ('declared_by_call', False, False, CompactProductAuthorityViolation.UNRESOLVED_FIELD_ROLE, ())
    "A value that calls something, or names something, the module cannot\n    judge alone; the repository's field declarations settle it to a role."
    'Whether the generated `__init__` takes the field as a parameter; None\n    while the role is unresolved.'
    @classmethod
    def for_qualified_annotation(cls, qualified_name: str | None) -> Self | None: return next((role for role in cls if qualified_name in role.annotation_qualified_names), None)
    def declaration_call(self, statement: ast.AnnAssign, module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: dict[str, str], preceding_class_bound_names: frozenset[str], module_name: str='') -> CompactFieldDeclarationCall | None:
        return None if self is not CompactDataclassFieldRole.DECLARED_BY_CALL or (value := statement.value) is None else CompactFieldDeclarationCall.of_call(callee, value) if isinstance(value, ast.Call) and (callee := _class_scope_qualified_import_name(module_binding_snapshot, class_aliases, value.func, preceding_class_bound_names)) is not None and (not callee.startswith('math.')) else (None if (callee := _class_scope_qualified_reference_or_local_name(module_binding_snapshot, class_aliases, value, preceding_class_bound_names, module_name)) is None else CompactFieldDeclarationCall.of_reference(callee)) if isinstance(value, ast.Name | ast.Attribute) else None if not (refs := _constant_expr_references(value, module_binding_snapshot, class_aliases, preceding_class_bound_names, module_name)) else CompactFieldDeclarationCall.of_constant_expr(refs)
    def binding_of_later_fields(self, binding: DataclassInitBinding) -> DataclassInitBinding: return DataclassInitBinding.KEYWORD_ONLY if self is CompactDataclassFieldRole.KEYWORD_ONLY_SENTINEL else binding
    def takes_init_parameter(self, field: str) -> bool:
        NeedsInput.fail_if(self.init_parameter is None, f'{field} has an unresolved role', NeededInput.PROOF)
        return self.init_parameter
    @property
    def is_keyword_only_sentinel(self) -> bool: return self is CompactDataclassFieldRole.KEYWORD_ONLY_SENTINEL
    @property
    def is_init_only(self) -> bool: return self is CompactDataclassFieldRole.INIT_ONLY
    @property
    def has_known_field_position(self) -> bool: return self not in (CompactDataclassFieldRole.UNRESOLVED, CompactDataclassFieldRole.DECLARED_BY_CALL)

class DataclassInitBinding(StrEnum):
    POSITIONAL = 'positional'
    KEYWORD_ONLY = 'keyword_only'
    UNKNOWN = 'unknown'
    @property
    def allows_positional(self) -> bool: return self is not DataclassInitBinding.KEYWORD_ONLY
    @classmethod
    def of_keywords(cls, keywords: Iterable[ast.keyword], otherwise: DataclassInitBinding) -> DataclassInitBinding:
        values = tuple((keyword.value for keyword in keywords if keyword.arg == 'kw_only'))
        return otherwise if not values else cls.UNKNOWN if len(values) > 1 or not (isinstance(values[0], ast.Constant) and isinstance(values[0].value, bool)) else cls.KEYWORD_ONLY if values[0].value else cls.POSITIONAL

class CompactDataclassFieldDeclaration(NamedTuple):
    name: str
    line: int
    role: CompactDataclassFieldRole
    binding: DataclassInitBinding
    declaration_call: CompactFieldDeclarationCall | None = None
    def binds_by_position(self, class_symbol: str) -> bool:
        field = f"`{class_symbol}`'s field `{self.name}`"
        takes_parameter = self.role.takes_init_parameter(field)
        NeedsInput.fail_if(self.binding is DataclassInitBinding.UNKNOWN, f'{field} is keyword-only by a non-literal', NeededInput.PROOF)
        return takes_parameter and self.binding is DataclassInitBinding.POSITIONAL
    def record_declaration_callee(self, out: list[str]) -> None:
        if self.declaration_call is not None: out.append(self.declaration_call.callee)
    def record_declaration_call(self, out: list[CompactFieldDeclarationCall]) -> None:
        if self.declaration_call is not None: out.append(self.declaration_call)
    def settled(self, index: FieldDeclarationIndex) -> CompactDataclassFieldDeclaration: return self if self.declaration_call is None else self._replace(role=index.field_role(self.declaration_call), declaration_call=None)

CompactProductField = declare_record('CompactProductField', [('name', 'str'), ('role', 'CompactDataclassFieldRole'), ('binding', 'DataclassInitBinding'), ('declaring_class_symbol', 'str'), ('file_path', 'str'), ('line', 'int')])
CompactProductAuthority = declare_record('CompactProductAuthority', [('effective_fields', 'tuple[CompactProductField, ...]')], _bases=(ProductDeclarationSite,), kw_only=True, namespace={'fields': property(lambda self: tuple((field for field in self.effective_fields if field.role.contributes_stored_init_field))), 'field_names': property(lambda self: tuple((field.name for field in self.fields)))})
CompactProductAuthorityResolution = declare_record('CompactProductAuthorityResolution', [('class_symbol', 'str')], _bases=(ABC,), namespace={'authority': ConstantProperty[CompactProductAuthority | None](None)})
AbsentCompactProductAuthority = declare_record('AbsentCompactProductAuthority', _bases=(CompactProductAuthorityResolution,))
OpenCompactProductAuthority = declare_record('OpenCompactProductAuthority', [('failures', 'tuple[CompactProductAuthorityFailure, ...]')], _bases=(CompactProductAuthorityResolution,))
ResolvedCompactProductAuthority = declare_record('ResolvedCompactProductAuthority', [('resolved_authority', 'CompactProductAuthority')], _bases=(CompactProductAuthorityResolution,), namespace={'authority': AliasProperty[CompactProductAuthority]('resolved_authority')})
_CompactProductLineage = declare_record('_CompactProductLineage', [('effective_fields', 'tuple[CompactProductField, ...]'), ('failures', 'tuple[CompactProductAuthorityFailure, ...]')])

@dataclass(frozen=True)
class NominalReferences:
    bound: tuple[BoundNominalReference, ...]
    unbound: tuple[UnboundNominalReference, ...]
    @classmethod
    def of(cls, references: Iterable[CompactNominalReference]) -> NominalReferences:
        bound: list[BoundNominalReference] = []
        unbound: list[UnboundNominalReference] = []
        for reference in references: reference.sort_into(bound, unbound)
        return cls(tuple(bound), tuple(unbound))
    bound_names = CollectionAttributeProjection('bound', 'qualified_name')

CompactClassBindingFacets = declare_record('CompactClassBindingFacets', [('base_references', 'tuple[CompactNominalReference, ...]'), ('base_references_are_complete', 'bool'), ('class_decorators_are_promotion_safe', 'bool'), ('dataclass_declaration', 'CompactDataclassFacet'), ('enum_declaration', 'PythonEnumDeclarationFacet')], namespace={'product_base_bindings_are_exact': property(lambda self: not NominalReferences.of((reference for reference in self.base_references if ClassSymbolResolutionAuthority.establishes_nominal_family('.'.join(reference.source_parts)))).unbound)})
CompactStarResolvedFacets = declare_record('CompactStarResolvedFacets', [('root_names', 'frozenset[str]'), ('facets', 'CompactClassBindingFacets')])
CompactClassHeader = declare_record('CompactClassHeader', [('base_references', 'tuple[CompactNominalReference, ...]'), ('base_key_type_names', 'tuple[str | None, ...]', ()), ('direct_base_count', 'int', 0), ('base_references_are_complete', 'bool', False), ('product_base_bindings_are_exact', 'bool', False), ('is_final', 'bool', False), ('mro_bases_are_static', 'bool', False), ('mro_bases_are_named_or_subscripted', 'bool', False), ('subscripted_base_positions', 'tuple[int, ...]', ()), ('star_resolution', 'CompactStarResolvedFacets | None', field(default=None, kw_only=True))], _bases=(ClassDeclaration,), slots=True, namespace={'base_bindings': property(lambda self: NominalReferences.of(self.base_references)), 'base_resolution_is_complete': property(lambda self: self.base_references_are_complete and len(self.resolved_base_symbols) == declared_nominal_base_count(self))})

@dataclass(frozen=True, slots=True)
class CompactIndexedClass(CompactClassHeader):
    @property
    def concrete_abstract_satisfiers(self) -> frozenset[str]:
        names = set(self.method_names) - set(self.abstract_method_names)
        names.update(self.direct_value_writes_by_name)
        names.update((field.name for field in self.dataclass_declaration.fields if field.role.contributes_semantic_field))
        return frozenset(names)
    @property
    def member_binding_names(self) -> frozenset[str]: return frozenset((*(declaration.name for declaration in self.direct_member_declarations), *(declaration.name for declaration in self.callable_member_declarations)))
    def with_settled_field_declarations(self, index: FieldDeclarationIndex) -> Self: return self if (settled := self.dataclass_declaration.with_settled_field_declarations(index)) is self.dataclass_declaration else replace(self, dataclass_declaration=settled)
    def resolved_past_star_imports(self, exposure: RepositoryPublicExposureAuthority) -> Self:
        if (resolution := self.star_resolution) is None: return self
        if not all((exposure.star_imports_exclude(self.module_name, name) for name in resolution.root_names)): return replace(self, star_resolution=None)
        facets = resolution.facets
        return replace(self, base_references=facets.base_references, base_references_are_complete=facets.base_references_are_complete, product_base_bindings_are_exact=facets.product_base_bindings_are_exact, class_decorators_are_promotion_safe=facets.class_decorators_are_promotion_safe, dataclass_declaration=facets.dataclass_declaration, enum_declaration=facets.enum_declaration, star_resolution=None)
    def resolved_past_reexports(self, import_aliases_by_module_name: Mapping[str, Mapping[str, str]], followed_cache: dict[str, str] | None=None) -> Self:
        bases = tuple((ref.followed_past_reexports(import_aliases_by_module_name, followed_cache) for ref in self.base_references))
        reg_bases = tuple((ref.followed_past_reexports(import_aliases_by_module_name, followed_cache) for ref in self.registry_facts.base_references))
        reg_metas = tuple((ref.followed_past_reexports(import_aliases_by_module_name, followed_cache) for ref in self.registry_facts.metaclass_references))
        return self if all((new is old for new, old in zip(bases, self.base_references))) and all((new is old for new, old in zip(reg_bases, self.registry_facts.base_references))) and all((new is old for new, old in zip(reg_metas, self.registry_facts.metaclass_references))) else replace(self, base_references=bases, registry_facts=self.registry_facts._replace(base_references=reg_bases, metaclass_references=reg_metas))
    def with_registering_metaclass(self, authority: RegisteringMetaclassAuthority[Any]) -> Self:
        registers = authority.registers_remembered(self)
        is_authority = self.is_registration_authority or authority.is_registry_family(self)
        key_type_name = authority.registry_family_key_type_name(self)
        return self if registers == self.declares_autoregister_meta and is_authority == self.is_registration_authority and (key_type_name == self.keyed_family_key_type_name) else replace(self, declares_autoregister_meta=registers, is_registration_authority=is_authority, keyed_family_key_type_name=key_type_name)
    @property
    def declared_identity_reasons(self) -> tuple[str, ...]:
        reasons = list(self.enum_declaration.identity_reasons)
        if self.class_keyword_names: reasons.append(f"class keywords {', '.join(self.class_keyword_names)} run at creation")
        if self.metaclass_names: reasons.append(f"metaclass {', '.join(self.metaclass_names)} runs at creation")
        if self.declares_autoregister_meta or self.is_registration_authority: reasons.append('it registers its subclasses')
        return tuple(reasons)
    @property
    def declares_keyed_base(self) -> bool: return any((name is not None for name in self.base_key_type_names))
    @property
    def own_dataclass_field_names(self) -> tuple[str, ...] | None:
        declaration = self.dataclass_declaration
        return None if not all((field.role.has_known_field_position for field in declaration.fields)) else tuple((field.name for field in declaration.fields if field.role.contributes_semantic_field))
    direct_member_declarations: tuple[CompactClassMemberDeclaration, ...] = ()
    metaclass_names: tuple[str, ...] = ()
    class_keyword_names: tuple[str, ...] = ()
    class_header_is_reconstructible: bool = True
    keyed_family_key_type_name: str | None = None
    'The key type of the first subscripted base that is a registry family; set by the index.'
    end_line: int | None = None
    method_names: tuple[str, ...] = ()
    callable_member_declarations: tuple[CompactCallableMemberDeclaration, ...] = ()
    init_attribute_annotations: tuple[tuple[str, str], ...] = ()
    'Unambiguous `self.<attr>: T` annotations declared directly inside `__init__`.'
    init_attribute_calls: tuple[tuple[str, tuple[str, ...]], ...] = ()
    'Unambiguous `self.<attr> = SomeClass(...)` assignments inside `__init__`.'
    base_argument_sources: tuple[tuple[str, ...], ...] = ()
    "Each referenced base's subscript arguments (`Base[A, B]`), aligned with its base references."
    type_parameter_names: tuple[str, ...] = ()
    "The class's own `class C[T]:` type parameters."
    abstract_method_names: tuple[str, ...] = ()
    is_abstract: bool = False
    is_registration_authority: bool = False
    'Named or configured as a registration authority; the index adds a registering metaclass.'
    autoregister_registry_key_attr_name: str | None = None
    autoregister_registry_projection_names: tuple[str, ...] = ()
    keyed_registry_lookup_method_names: tuple[str, ...] = ()
    keyed_registry_reverse_lookup_method_names: tuple[str, ...] = ()
    predicate_selected_methods: tuple[tuple[int, str, str, str], ...] = ()
    enum_declaration: PythonEnumDeclarationFacet = NoEnumDeclaration()
    body_declarations: tuple[ClassBodyDeclarationDigest, ...] = ()
    _body_declaration_names: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False, hash=False)
    @property
    def body_declaration_names(self) -> frozenset[str]:
        if (cached := self._body_declaration_names) is None:
            cached = frozenset((declaration.name for declaration in self.body_declarations))
            object.__setattr__(self, '_body_declaration_names', cached)
        return cached
    def line_span(self) -> tuple[int, int] | None: return None if self.end_line is None else (self.line, self.end_line)
    @property
    def implicit_base_name(self) -> str | None:
        protocol = f'{typing.Protocol.__module__}.{typing.Protocol.__qualname__}'
        return None if not self.type_parameter_names or any((reference.qualified_name == protocol for reference in self.base_references)) else f'{typing.Generic.__module__}.{typing.Generic.__qualname__}'
    @property
    def has_class_creation_hook(self) -> bool: return not CLASS_METHOD_OWNERSHIP_HOOK_NAMES.isdisjoint(self.method_names) or any((member.is_assigned_hook_in(CLASS_METHOD_OWNERSHIP_HOOK_NAMES) for member in self.direct_member_declarations))
    @property
    def direct_enum_member_names(self) -> tuple[str, ...]: return () if not PYTHON_ENUM_BASE_AUTHORITY.matches_any(self.declared_base_names) else PYTHON_ENUM_BASE_AUTHORITY.declared_member_names((declaration.enum_declaration_entry() for declaration in self.direct_member_declarations))
    @property
    def assignments_by_name(self) -> dict[str, str | None]: return {name: declaration.expression for name, declaration in self.direct_value_writes_by_name.items()}
    _direct_value_writes_by_name: dict[str, CompactClassMemberDeclaration] | None = field(default=None, init=False, repr=False, compare=False)
    _direct_annotation_writes_by_name: dict[str, CompactClassMemberDeclaration] | None = field(default=None, init=False, repr=False, compare=False)
    _direct_declared_member_names: frozenset[str] | None = field(default=None, init=False, repr=False, compare=False)
    @property
    def direct_value_writes_by_name(self) -> dict[str, CompactClassMemberDeclaration]:
        if (cached := self._direct_value_writes_by_name) is not None: return cached
        writes: dict[str, CompactClassMemberDeclaration] = {}
        for declaration in self.direct_member_declarations: declaration.value.record_write(writes, declaration.name, declaration)
        object.__setattr__(self, '_direct_value_writes_by_name', writes)
        return writes
    @property
    def direct_annotation_writes_by_name(self) -> dict[str, CompactClassMemberDeclaration]:
        if (cached := self._direct_annotation_writes_by_name) is not None: return cached
        writes: dict[str, CompactClassMemberDeclaration] = {}
        for declaration in self.direct_member_declarations: declaration.record_annotation_write(writes)
        object.__setattr__(self, '_direct_annotation_writes_by_name', writes)
        return writes
    @property
    def direct_declared_member_names(self) -> frozenset[str]:
        if (cached := self._direct_declared_member_names) is not None: return cached
        names = frozenset((declaration.name for declaration in self.direct_member_declarations))
        object.__setattr__(self, '_direct_declared_member_names', names)
        return names
    def constant_string_assignment(self, name: str) -> str | None: return None if (declaration := self.direct_value_writes_by_name.get(name)) is None else declaration.value.constant_string
    @property
    def keyed_registry_axis_binding(self) -> tuple[str, str] | None: return None if self.keyed_family_key_type_name is None else None if (registry_key_attr_name := self.constant_string_assignment('registry_key_attr')) is None else (self.keyed_family_key_type_name, registry_key_attr_name)
    @property
    def direct_assignment_expressions(self) -> tuple[tuple[str, str | None], ...]: return tuple(self.assignments_by_name.items())
    @property
    def declared_member_lines_by_name(self) -> dict[str, int]:
        lines: dict[str, int] = {}
        for declaration in self.direct_member_declarations: lines.setdefault(declaration.name, declaration.line)
        return lines
    @property
    def direct_value_constructions(self) -> tuple[CompactClassValueConstruction, ...]:
        parts: list[tuple[str, str, tuple[str, ...], int]] = []
        for declaration in self.direct_value_writes_by_name.values(): declaration.record_value_construction_parts(parts)
        return tuple((CompactClassValueConstruction(assigned_name=assigned_name, constructor_name=constructor_name, keyword_names=keyword_names, line=line) for assigned_name, constructor_name, keyword_names, line in parts))
    @property
    def direct_constant_string_assignments(self) -> tuple[tuple[str, str], ...]:
        pairs: list[tuple[str, str]] = []
        for declaration in self.direct_value_writes_by_name.values(): declaration.record_constant_string(pairs)
        return tuple(pairs)
    @property
    def direct_non_none_assignment_names(self) -> tuple[str, ...]: return sorted_tuple((declaration.name for declaration in self.direct_value_writes_by_name.values() if not declaration.value.value_is_none_literal))

StarNameSettlement = declare_member('StarNameSettlement', (ABC,), unshadowed=staticmethod(lambda binding: NameUnbound() if binding is None else NameUntouched(binding)), or_settled_by=lambda self, origin, authority, name: self, sort_into=lambda self, key, settled, unsettled: (unsettled.append(key), None)[1])
UntouchedSettlement = declare_member('UntouchedSettlement', (StarNameSettlement,), or_settled_by=lambda self, origin, authority, name: origin.settlement_in(authority, name, self))
NameUntouched = declare_record('NameUntouched', [('own_binding', 'str')], _bases=(UntouchedSettlement,), namespace={'sort_into': lambda self, key, settled, unsettled: (settled.append((key, self.own_binding)), None)[1]})
NameUnbound = declare_member('NameUnbound', (UntouchedSettlement,))
NameUncertain = declare_member('NameUncertain', (StarNameSettlement,))
NameSettled = declare_record('NameSettled', [('binding', 'str')], _bases=(StarNameSettlement,), namespace={'sort_into': lambda self, key, settled, unsettled: (settled.append((key, self.binding)), None)[1]})

@dataclass(frozen=True)
class StarSettlements(Generic[KeyT]):
    settled: tuple[tuple[KeyT, str], ...]
    unsettled: tuple[KeyT, ...]
    @classmethod
    def keyed(cls, pairs: Iterable[tuple[KeyT, StarNameSettlement]]) -> StarSettlements[KeyT]:
        settled: list[tuple[KeyT, str]] = []
        unsettled: list[KeyT] = []
        for key, settlement in pairs: settlement.sort_into(key, settled, unsettled)
        return cls(tuple(settled), tuple(unsettled))

class CompactModuleStarImportOrigin(ABC):
    @staticmethod
    def resolved_as(module_name: str | None) -> CompactModuleStarImportOrigin: return UnresolvedStarImportOrigin() if module_name is None else ResolvedStarImportOrigin(module_name)
    resolved_module_name = ConstantProperty[str | None](None)
    @abstractmethod
    def exposure_in(self, authority: RepositoryPublicExposureAuthority, binding_name: str) -> CompactPublicNameExposure: raise NotImplementedError
    @abstractmethod
    def settlement_in(self, authority: CompactRepositoryPublicExposureIndex, name: str, untouched: UntouchedSettlement) -> StarNameSettlement: raise NotImplementedError
    @abstractmethod
    def within(self, module_names: Collection[str]) -> bool: raise NotImplementedError
    @abstractmethod
    def leaves_open(self, consumer: CompactModuleClassHeader, name: str) -> bool: raise NotImplementedError
    def for_origin_scope_binding_resolution(self, root_name, reference: LexicalValueReference):
        if self.module_name is not None: yield '.'.join((self.module_name, root_name, *reference.attribute_path))

@dataclass(frozen=True)
class ResolvedStarImportOrigin(CompactModuleStarImportOrigin):
    module_name: str
    resolved_module_name = AliasProperty[str]('module_name')
    def exposure_in(self, authority: RepositoryPublicExposureAuthority, binding_name: str) -> CompactPublicNameExposure: return authority.exposure_for(self.module_name, binding_name)
    def settlement_in(self, authority: CompactRepositoryPublicExposureIndex, name: str, untouched: UntouchedSettlement) -> StarNameSettlement:
        exposure = self.exposure_in(authority, name)
        return NameSettled(dict(authority.projections_by_module_name[self.module_name].import_aliases).get(name, f'{self.module_name}.{name}')) if exposure.proves_public_exposure else NameUncertain() if exposure.introduces_uncertainty else untouched
    def within(self, module_names: Collection[str]) -> bool: return self.module_name in module_names
    def leaves_open(self, consumer: CompactModuleClassHeader, name: str) -> bool: return False

UnresolvedStarImportOrigin = declare_record('UnresolvedStarImportOrigin', _bases=(CompactModuleStarImportOrigin,), namespace={'exposure_in': lambda self, authority, binding_name: CompactPublicNameExposure.UNRESOLVED, 'settlement_in': lambda self, authority, name, untouched: NameUncertain(), 'within': lambda self, module_names: False, 'leaves_open': lambda self, consumer, name: consumer.public_export_contract.exposure_for(name).blocks_closed_boundary})

class RepositoryPublicExposureAuthority(ABC):
    @abstractmethod
    def contains_module(self, module_name: str) -> bool: raise NotImplementedError
    @abstractmethod
    def exposure_for(self, module_name: str, binding_name: str) -> CompactPublicNameExposure: raise NotImplementedError
    @abstractmethod
    def star_import_origins_for(self, module_name: str) -> tuple[CompactModuleStarImportOrigin, ...]: raise NotImplementedError
    def star_imports_exclude(self, module_name: str, binding_name: str) -> bool: return self.contains_module(module_name) and all((not origin.exposure_in(self, binding_name).blocks_closed_boundary for origin in self.star_import_origins_for(module_name)))

@dataclass(frozen=True)
class CompactModuleClassHeader(CompactModuleIdentity):
    import_aliases: tuple[tuple[str, str], ...]
    public_export_contract: CompactModulePublicExportContract
    star_import_origins: tuple[CompactModuleStarImportOrigin, ...]
    classes: tuple[CompactIndexedClass, ...]
    field_declaration_wrappers: tuple[CompactFieldDeclarationWrapper, ...] = ()
    field_declaration_constants: tuple[CompactFieldDeclarationConstant, ...] = ()
    type_checking_import_aliases: tuple[tuple[str, str], ...] = ()
    @cached_property
    def has_unsettled_field_declarations(self) -> bool: return any((indexed_class.dataclass_declaration.unsettled_declaration_callees() for indexed_class in self.classes))
    @staticmethod
    def headers_content_digest(modules: tuple[ParsedModule, ...], cache_dir: Path | None) -> str | None:
        hasher = hashlib.blake2s(digest_size=16)
        hasher.update(str(cache_dir).encode('utf-8'))
        hasher.update(b'\x00')
        for module in modules:
            if module.has_family_batch(CompactModuleClassHeaderFamily):
                sig = module.family_batch(CompactModuleClassHeaderFamily).content_signature
                tag = b'H:'
            else:
                if (existing_proj := module.in_memory_family_batch(CompactModuleClassProjectionFamily)) is None or not existing_proj.items: return None
                sig = existing_proj.content_signature
                tag = b'P:'
            if sig is None: return None
            hasher.update(tag)
            hasher.update(module.module_name.encode('utf-8'))
            hasher.update(b'\x00')
            hasher.update(module.resolved_file_path.encode('utf-8'))
            hasher.update(b'\x00')
            hasher.update(sig.encode('ascii'))
            hasher.update(b'\n')
        return hasher.hexdigest()
    @staticmethod
    @ScanCache.cached
    def from_modules(modules: tuple[ParsedModule, ...]) -> tuple[CompactModuleClassHeader, ...]:
        cache_dir = ParsedModule.first_family_cache_dir(modules)
        cache_ctx = nullcontext() if cache_dir is None else InstalledModule.cached_if_unset(cache_dir)
        with suspend_cyclic_gc(), cache_ctx:
            if (missing_header_modules := tuple((module for module in modules if module.in_memory_family_batch(CompactModuleClassProjectionFamily) is None))):
                CollectedFamilyCacheContext.preload_family_batches(missing_header_modules, CompactModuleClassHeaderFamily)
            if (digest := (CompactModuleClassHeader.headers_content_digest(modules, cache_dir) if (resident := ResidentRepoStore.is_enabled()) else None)) is not None and (cached := ResidentRepoStore.get_module_class_headers('headers', digest)) is not None:
                return cached
            settled = repository_settled_projections(tuple((CompactModuleClassHeader.from_module(module) for module in modules)))
            if resident:
                if digest is None: digest = CompactModuleClassHeader.headers_content_digest(modules, cache_dir)
                if digest is not None: ResidentRepoStore.put_module_class_headers('headers', digest, settled)
            return settled
    @staticmethod
    def from_module(parsed_module: ParsedModule) -> CompactModuleClassHeader: return parsed_module.fact(ModuleClassHeader).header
    @classmethod
    def declared_in(cls, parsed_module: ParsedModule, *, include_body_facets: bool) -> Self:
        indexed_class_nodes = iter_class_definitions(list(parsed_module.module.body))
        binding_snapshots = parsed_module.fact(ClassLineBindingSnapshots).snapshots
        return cls(module_name=parsed_module.module_name, file_path=parsed_module.file_path, import_aliases=tuple(sorted(module_import_aliases(parsed_module).items())), public_export_contract=module_public_export_contract(parsed_module), star_import_origins=module_star_import_origins(parsed_module), classes=_compact_indexed_classes(parsed_module, indexed_class_nodes, binding_snapshots, include_body_facets=include_body_facets), field_declaration_wrappers=module_field_declaration_wrappers(parsed_module, binding_snapshots[None]), field_declaration_constants=module_field_declaration_constants(parsed_module, binding_snapshots[None]), type_checking_import_aliases=tuple(sorted(_module_type_checking_import_aliases(parsed_module).items())))

ClassProjectionT = TypeVar('ClassProjectionT', bound=CompactModuleClassHeader)

@dataclass(frozen=True)
class ModuleClassHeader(ParsedModuleFact):
    header: CompactModuleClassHeader
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        if (existing := parsed_module.in_memory_family_batch(CompactModuleClassProjectionFamily)) is not None and existing.items: return cls(existing.items[0])
        header, = parsed_module.family_batch(CompactModuleClassHeaderFamily).items
        return cls(header)

@dataclass(frozen=True)
class ModuleClassHeaderCore(ParsedModuleFact):
    projection: CompactModuleClassProjection
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        projection, = parsed_module.family_batch(CompactModuleClassProjectionFamily, HEADER_CORE_DEMAND).items
        return cls(projection)

@dataclass(frozen=True)
class CompactRepositoryPublicExposureIndex(RepositoryPublicExposureAuthority):
    module_projections: tuple[CompactModuleClassHeader, ...]
    @cached_property
    def enclosing_repo_root(self) -> Path | None: return None if not self.module_projections else DeclaredRoot.enclosing_repo_root(Path(self.module_projections[0].file_path))
    def star_settlement(self, module_name: str, name: str, unshadowed: str | None) -> StarNameSettlement:
        settlement = StarNameSettlement.unshadowed(unshadowed)
        if self.star_imports_exclude(module_name, name): return settlement
        if not self.contains_module(module_name): return NameUncertain()
        for origin in reversed(self.star_import_origins_for(module_name)): settlement = settlement.or_settled_by(origin, self, name)
        return settlement
    @cached_property
    def module_projection_multiplicity(self) -> IdentityHandleMultiplicityProjection[str, CompactModuleClassHeader]: return UniqueIdentityIndexAuthority.declaration_multiplicity_by_handle(self.module_projections, lambda projection: projection.module_name)
    @cached_property
    def _module_declaration_lookups(self) -> dict[str, tuple[dict[str, CompactIndexedClass], dict[str, str]] | None]: return {}
    def looked_up_module_names(self) -> Iterable[str]: return self._module_declaration_lookups.keys()
    def module_declaration_lookup(self, module_name: str) -> tuple[dict[str, CompactIndexedClass], dict[str, str]] | None:
        if module_name in (lookups := self._module_declaration_lookups): return lookups[module_name]
        projection = self.projections_by_module_name.get(module_name)
        lookup = None if projection is None else ({declared.symbol: declared for declared in projection.classes}, dict(projection.import_aliases))
        lookups[module_name] = lookup
        return lookup
    @cached_property
    def projections_by_module_name(self) -> dict[str, CompactModuleClassHeader]: return self.module_projection_multiplicity.unambiguous_declarations_by_handle
    def contains_module(self, module_name: str) -> bool: return module_name in self.projections_by_module_name
    @cached_property
    def named_reexports_by_target_symbol(self) -> dict[str, tuple[tuple[str, str], ...]]:
        grouped: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for projection in self.module_projections:
            for local_name, target_symbol in projection.import_aliases: grouped[target_symbol].append((projection.module_name, local_name))
        return {symbol: tuple(dict.fromkeys(reexports)) for symbol, reexports in grouped.items()}
    def exposure_for(self, module_name: str, binding_name: str) -> CompactPublicNameExposure:
        pending = deque(((module_name, binding_name),))
        visited: set[tuple[str, str]] = set()
        unresolved = False
        while pending:
            current_module, current_name = pending.popleft()
            if (binding := (current_module, current_name)) in visited: continue
            visited.add(binding)
            if (projection := self.projections_by_module_name.get(current_module)) is None:
                unresolved = True
                continue
            if (exposure := projection.public_export_contract.exposure_for(current_name)).proves_public_exposure: return exposure
            if exposure.introduces_uncertainty: unresolved = True
            pending.extend(self.named_reexports_by_target_symbol.get(f'{current_module}.{current_name}', ()))
            if any((origin.leaves_open(consumer, current_name) for consumer in self.module_projections for origin in consumer.star_import_origins)): unresolved = True
        return CompactPublicNameExposure.UNRESOLVED if unresolved else CompactPublicNameExposure.PRIVATE
    def star_import_origins_for(self, module_name: str) -> tuple[CompactModuleStarImportOrigin, ...]: return () if (projection := self.projections_by_module_name.get(module_name)) is None else projection.star_import_origins

@dataclass(frozen=True)
class CompactModuleClassProjection(CompactClassSyntaxFacets, CompactModuleClassHeader):
    sorted_key_calls: tuple[CompactSortedKeyCall, ...] = ()
    keyed_table_axes: tuple[CompactKeyedTableAxis, ...] = ()
    manual_selector_axes: tuple[CompactManualSelectorAxis, ...] = ()
    top_level_definitions: tuple[tuple[str, int], ...] = ()
    annotated_function_returns: tuple[CompactAnnotatedFunctionReturn, ...] = ()
    type_variable_names: tuple[str, ...] = ()
    'Module-level names bound to a `TypeVar`, `ParamSpec` or `TypeVarTuple` call.'
    type_aliases: tuple[tuple[str, str], ...] = ()
    'Module-level `(name, expression_source)` pairs declaring a type alias.'
    repeated_keyed_family_roots: tuple[CompactRepeatedKeyedFamilyRoot, ...] = ()
    manual_subclass_roster_roots: tuple[CompactManualSubclassRosterRoot, ...] = ()
    latent_rosters: tuple[LatentRosterObservation, ...] = ()
    named_projection_surfaces: tuple[CompactNamedProjectionSurface, ...] = ()
    class_methods: tuple[CompactClassMethod, ...] = ()
    class_references: tuple[CompactClassReference, ...] = ()
    script_scopes: tuple[CompactScriptScope, ...] = ()
    field_order_summaries: tuple[FunctionOrderSummary, ...] = ()
    "What each function contributes to reading a dataclass's fields in order."
    @cached_property
    def references_by_part(self) -> Mapping[str, tuple[tuple[str, CompactClassReference], ...]]:
        class_refs = self.class_references
        scripts = self.script_scopes
        if not class_refs and (not scripts): return {}
        filed: dict[str, list[tuple[str, CompactClassReference]]] = {}
        for scope_name, references in ((self.module_name, class_refs),) if not scripts else ((self.module_name, class_refs), *((script.module_name, script.class_references) for script in scripts)):
            for reference in references:
                parts = reference.reference_parts
                n_parts = len(parts)
                entry = (scope_name, reference)
                if n_parts == 1:
                    if (bucket := filed.get((p0 := parts[0]))) is None: filed[p0] = [entry]
                    else: bucket.append(entry)
                elif n_parts == 2:
                    p0, p1 = parts
                    if (bucket := filed.get(p0)) is None: filed[p0] = [entry]
                    else: bucket.append(entry)
                    if p1 != p0:
                        if (bucket := filed.get(p1)) is None: filed[p1] = [entry]
                        else: bucket.append(entry)
                else:
                    for name in dict.fromkeys(parts):
                        if (bucket := filed.get(name)) is None: filed[name] = [entry]
                        else: bucket.append(entry)
        return {name: tuple(entries) for name, entries in filed.items()}
    def header_core(self) -> CompactModuleClassProjection: return replace(self, classes=tuple((replace(indexed_class, **self._default_values_outside(CompactIndexedClass, CompactClassHeader)) for indexed_class in self.classes)), **self._default_values_outside(CompactModuleClassProjection, CompactModuleClassHeader))
    @staticmethod
    def _default_values_outside(declaration_type: type, preserved_type: type) -> dict[str, Any]:
        preserved_names = frozenset((dataclass_field.name for dataclass_field in dataclass_fields(preserved_type)))
        values: dict[str, Any] = {}
        for dataclass_field in dataclass_fields(declaration_type):
            if not (dataclass_field.name in preserved_names or not dataclass_field.init):
                if dataclass_field.default is not MISSING: values[dataclass_field.name] = dataclass_field.default
                elif dataclass_field.default_factory is not MISSING: values[dataclass_field.name] = dataclass_field.default_factory()
                else: raise TypeError(f'{declaration_type.__name__}.{dataclass_field.name} has no default')
        return values

class ClassMethodPromotionSafeDecorator(AttributedStrEnum):
    DATACLASS = ('dataclass', frozenset(('dataclasses',)), True)
    FINAL = ('final', frozenset(('typing', 'typing_extensions')), True)
    import_module_names: frozenset[str]
    preserves_product_schema: bool
    @classmethod
    def for_qualified_name(cls, qualified_name: str | None) -> Self | None: return next((decorator for decorator in cls if any((qualified_name == f'{module_name}.{decorator.value}' for module_name in decorator.import_module_names))), None)
    @classmethod
    def qualified_name_preserves_product_schema(cls, qualified_name: str | None) -> bool: return (declaration := cls.for_qualified_name(qualified_name)) is not None and declaration.preserves_product_schema

LatentRosterMatch = declare_record('LatentRosterMatch', [('coverage_ratio', 'float'), ('missing_member_names', 'tuple[str, ...]'), ('projection_policy_hint', 'str | None')], namespace={'projection_policy_suffix': property(lambda self: '' if self.projection_policy_hint is None else f' with subset policy `{self.projection_policy_hint}`; missing {self.missing_member_names}')})

@dataclass(frozen=True)
class LatentRosterObservation:
    policy_tokens: ClassVar[frozenset[str]] = frozenset({'active', 'all', 'available', 'default', 'enabled', 'public', 'selected', 'supported', 'test', 'visible'})
    policy_noise_tokens: ClassVar[frozenset[str]] = frozenset({'by', 'classes', 'formats', 'map', 'registry', 'types'})
    mutation_methods: ClassVar[frozenset[str]] = frozenset({'extend', 'update'})
    file_path: str
    roster_name: str
    line: int
    roster_kind: str
    projection_role: str
    member_names: tuple[str, ...]
    line_count: int
    @classmethod
    def implementation_rosters(cls, rosters: Iterable[LatentRosterObservation]) -> Iterator[tuple[int, LatentRosterObservation]]:
        for roster_idx, roster in enumerate(rosters):
            if roster.roster_name != PYTHON_PUBLIC_EXPORT_ASSIGNMENT: yield (roster_idx, roster)
    @classmethod
    def from_module(cls, parsed_module: ParsedModule) -> tuple[LatentRosterObservation, ...]:
        observations: list[LatentRosterObservation] = []
        for statement in _trim_leading_docstring(list(parsed_module.module.body)):
            observations.extend(cls.from_statement(parsed_module, statement))
            observations.extend(cls.from_mutation_statement(parsed_module, statement))
            if not isinstance(statement, ast.ClassDef): continue
            for class_statement in _trim_leading_docstring(list(statement.body)):
                observations.extend(cls.from_statement(parsed_module, class_statement, roster_prefix=statement.name))
                observations.extend(cls.from_mutation_statement(parsed_module, class_statement))
        return tuple(observations)
    @classmethod
    def from_statement(cls, parsed_module: ParsedModule, statement: ast.stmt, *, roster_prefix: str | None=None) -> tuple[LatentRosterObservation, ...]:
        return (() if len((body := _trim_leading_docstring(list(statement.body)))) != 1 or not isinstance(body[0], ast.Return) else StatementValue.of(body[0]).answer(LatentRosterValue(parsed_module, statement, statement.name))) if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) else () if not isinstance(statement, ast.Assign | ast.AnnAssign) else tuple((observation for target in single_name_targets(statement) for observation in StatementValue.of(statement).answer(LatentRosterValue(parsed_module, statement, f'{roster_prefix}.{target.id}' if roster_prefix is not None else target.id))))
    @classmethod
    def from_mutation_statement(cls, parsed_module: ParsedModule, statement: ast.stmt) -> tuple[LatentRosterObservation, ...]:
        if not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Attribute) and (statement.value.func.attr in cls.mutation_methods)): return ()
        call = statement.value
        return tuple((observation.for_mutation(call.func.attr) for argument in call.args for observation in cls.from_value(parsed_module, statement, roster_name=ast.unparse(call.func.value), value=argument)))
    @classmethod
    def from_value(cls, parsed_module: ParsedModule, statement: ast.stmt, *, roster_name: str, value: ast.AST) -> tuple[LatentRosterObservation, ...]:
        return tuple((cls.from_members(parsed_module, statement, roster_name=roster_name, value=value, projection_role=projection_role, member_names=member_names) for projection_role, member_names in (('dict_keys', cls.dict_member_names(value.keys)), ('dict_values', cls.dict_member_names(value.values))) if len(member_names) >= 2)) if isinstance(value, ast.Dict) else () if len((member_names := cls.names_from(value))) < 2 else (cls.from_members(parsed_module, statement, roster_name=roster_name, value=value, projection_role='collection_members', member_names=member_names),)
    @classmethod
    def from_members(cls, parsed_module: ParsedModule, statement: ast.stmt, *, roster_name: str, value: ast.AST, projection_role: str, member_names: tuple[str, ...]) -> LatentRosterObservation:
        return cls(file_path=parsed_module.file_path, roster_name=roster_name, line=statement.lineno, roster_kind=type(value).__name__, projection_role=projection_role, member_names=member_names, line_count=(statement.end_lineno or statement.lineno) - statement.lineno + 1)
    @staticmethod
    def names_from(node: ast.AST) -> tuple[str, ...]:
        if isinstance(node, ast.Call):
            match node:
                case ast.Call(func=ast.Name(id='frozenset' | 'set' | 'tuple' | 'list'), args=[inner], keywords=[]): node = inner
                case _: return ()
        if not isinstance(node, (ast.Tuple, ast.List, ast.Set)) or not node.elts: return ()
        member_names: set[str] = set()
        for element in node.elts:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                member_names.add(element.value)
                continue
            if isinstance(element, ast.Call):
                if element.args or element.keywords: return ()
                reference: ast.AST = element.func
            else: reference = element
            if (member_name := _terminal_reference_name(reference)) is None: return ()
            member_names.add(member_name)
        return sorted_tuple(member_names)
    @classmethod
    def dict_member_names(cls, nodes: list[ast.expr | None]) -> tuple[str, ...]: return sorted_tuple({member_name for node in nodes if node is not None for member_name in cls.names_from(ast.Tuple(elts=[node], ctx=ast.Load()))})
    def for_mutation(self, mutation_name: str) -> LatentRosterObservation: return replace(self, roster_kind=f'inline_{self.roster_kind}.{mutation_name}', projection_role=f'{mutation_name}_{self.projection_role}')
    @property
    def projection_policy_hint(self) -> str | None: return '_'.join(tuple((token.lower() for token in re.findall('[A-Za-z][A-Za-z0-9]*', self.roster_name) if token.lower() not in self.policy_noise_tokens and token.lower() in self.policy_tokens))) or None
    def match(self, authority_member_names: tuple[str, ...]) -> LatentRosterMatch | None:
        if not (authority_members := set(authority_member_names)) or not (roster_members := set(self.member_names)) <= authority_members: return None
        missing_names = sorted_tuple(authority_members - roster_members)
        coverage_ratio = len(roster_members) / len(authority_members)
        return LatentRosterMatch(coverage_ratio, (), None) if not missing_names else None if self.projection_policy_hint is None else LatentRosterMatch(coverage_ratio, missing_names, self.projection_policy_hint)

LatentRosterValue = declare_record('LatentRosterValue', [('parsed_module', 'ParsedModule'), ('statement', 'ast.stmt'), ('roster_name', 'str')], _bases=(StatementValueQuestion[tuple[LatentRosterObservation, ...]],), namespace={'supplied': lambda self, value: LatentRosterObservation.from_value(self.parsed_module, self.statement, roster_name=self.roster_name, value=value.value), 'bare': lambda self, value: ()})
RegistryLookupStyle = StrEnum('RegistryLookupStyle', {'TRY_EXCEPT': 'try_except', 'MEMBERSHIP_GUARD': 'membership_guard'}, module=__name__)
ClsRegistryMembership = declare_record('ClsRegistryMembership', [('operator_type', 'type[ast.cmpop]'), ('key_expr', 'str')], namespace={'from_node': classmethod(lambda cls, node: None if not (isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], (ast.In, ast.NotIn)) and (len(node.comparators) == 1) and RegistryLookupShape.is_cls_registry_attribute(node.comparators[0])) else cls(type(node.ops[0]), ast.unparse(node.left)))})

@dataclass(frozen=True)
class RegistryLookupShape:
    key_expr: str
    error_type_name: str | None
    style: RegistryLookupStyle
    @staticmethod
    def is_cls_registry_attribute(node: ast.AST | None) -> bool: return isinstance(node, ast.Attribute) and node.attr == '_registry' and isinstance(node.value, ast.Name) and (node.value.id == 'cls')
    @classmethod
    def key_expr_from_subscript(cls, node: ast.AST | None) -> str | None: return None if not (isinstance(node, ast.Subscript) and cls.is_cls_registry_attribute(node.value)) else ast.unparse(node.slice)
    @classmethod
    def references_registry(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> bool: return any((cls.is_cls_registry_attribute(node) for node in ast.walk(method)))
    @staticmethod
    def _raise_type_name_in(statements: Sequence[ast.stmt]) -> str | None: return next((_terminal_reference_name(statement.exc.func if isinstance(statement.exc, ast.Call) else statement.exc) for statement in statements if isinstance(statement, ast.Raise) and statement.exc is not None), None)
    @classmethod
    def from_method(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> RegistryLookupShape | None:
        if len((body := _trim_method_docstring(method))) == 1 and isinstance(body[0], ast.Try) and (not (try_node := body[0]).orelse) and (not try_node.finalbody) and (len(try_node.handlers) == 1) and (_terminal_reference_name(try_node.handlers[0].type) == 'KeyError') and (len(try_node.body) == 1) and isinstance(try_node.body[0], ast.Return) and ((key_expr := cls.key_expr_from_subscript(try_node.body[0].value)) is not None):
            return cls(key_expr, cls._raise_type_name_in(try_node.handlers[0].body), RegistryLookupStyle.TRY_EXCEPT)
        if len(body) < 2 or not isinstance(body[0], ast.If): return None
        guard = body[0]
        returned = body[-1]
        membership = ClsRegistryMembership.from_node(guard.test)
        return None if not (isinstance(returned, ast.Return) and membership is not None and (membership.operator_type is ast.NotIn) and (cls.key_expr_from_subscript(returned.value) == membership.key_expr)) else cls(membership.key_expr, cls._raise_type_name_in(guard.body), RegistryLookupStyle.MEMBERSHIP_GUARD)

class DeclaredFamilyBase(NamedTuple):
    symbol: str
    name: str
    @classmethod
    def of(cls, reference: CompactNominalReference) -> Self: return cls(reference.builtin_qualified_name, reference.simple_name)
    def is_standard_library(self, scanned_roots: frozenset[str]) -> bool: return (root := self.symbol.partition('.')[0]) in sys.stdlib_module_names and root not in scanned_roots

CompactRepeatedKeyedFamilyRoot = declare_record('CompactRepeatedKeyedFamilyRoot', [('class_name', 'str'), ('family_bases', 'tuple[DeclaredFamilyBase, ...]'), ('registry_key_attr_name', 'str'), ('lookup_method_name', 'str'), ('lookup_style', 'RegistryLookupStyle'), ('error_type_name', 'str | None'), ('abstract_hook_names', 'tuple[str, ...]')], _bases=(CompactSourceLocation,))
ClassDeclarationT = TypeVar('ClassDeclarationT', bound=ClassDeclaration)

@dataclass(frozen=True)
class ClassDeclarationIndex(Generic[ClassDeclarationT]):
    classes_by_symbol: dict[str, ClassDeclarationT]
    duplicate_file_paths_by_qualname: Mapping[str, tuple[str, ...]] = field(default_factory=dict, repr=False, compare=False)
    @cached_property
    def known_symbols(self) -> frozenset[str]: return frozenset(self.classes_by_symbol)
    @cached_property
    def symbols_by_simple_name(self) -> dict[str, tuple[str, ...]]:
        symbols: dict[str, list[str]] = defaultdict(list)
        for record in self.classes_by_symbol.values(): symbols[record.simple_name].append(record.symbol)
        return {name: sorted_tuple(values) for name, values in symbols.items()}
    @cached_property
    def unique_symbols_by_name(self) -> dict[str, str]: return {name: symbols[0] for name, symbols in self.symbols_by_simple_name.items() if len(symbols) == 1}
    @cached_property
    def unique_symbols_by_suffix(self) -> _UniqueKnownSymbolSuffixIndex: return _UniqueKnownSymbolSuffixIndex.from_terminal_buckets(self.symbols_by_simple_name)
    @cached_property
    def symbols_by_file_and_qualname(self) -> dict[tuple[str, str], str]: return {(record.file_path, record.qualname): record.symbol for record in self.classes_by_symbol.values()}
    @cached_property
    def inheritance_graph(self) -> DirectedGraph[str]: return DirectedGraph({symbol: self.classes_by_symbol[symbol].resolved_base_symbols for symbol in sorted(self.classes_by_symbol)})
    @cached_property
    def children_by_symbol(self) -> dict[str, tuple[str, ...]]: return {symbol: children for symbol, children in self.inheritance_graph.reversed.neighbors.items() if children}
    @cached_property
    def ancestors_by_symbol(self) -> dict[str, tuple[str, ...]]: return self.inheritance_graph.nonempty_reachability_from(self.inheritance_graph.neighbors)
    @cached_property
    def descendants_by_symbol(self) -> dict[str, tuple[str, ...]]: return self.inheritance_graph.reversed.nonempty_reachability_from(self.inheritance_graph.neighbors)
    def class_for(self, symbol: str) -> ClassDeclarationT | None: return self.classes_by_symbol.get(symbol)
    def symbol_for(self, *, file_path: str, qualname: str) -> str | None: return self.symbols_by_file_and_qualname.get((file_path, qualname))
    def competing_file_paths_for(self, *, file_path: str, qualname: str) -> tuple[str, ...]:
        return tuple(sorted({record.file_path for record in self.classes_by_symbol.values() if record.qualname == qualname and record.file_path != file_path} | {path for path in self.duplicate_file_paths_by_qualname.get(qualname, ()) if path != file_path}))
    def ancestor_symbols(self, class_symbol: str) -> tuple[str, ...]: return self.inheritance_graph.reachable_from(class_symbol)
    def overridden_declarations(self, class_symbol: str, member: str) -> tuple[str, ...]: return (*self.declaring_ancestors(class_symbol, member), *dict.fromkeys((spelled for _symbol, spelled in self.unscanned_bases_that_may_declare(class_symbol, member))))
    def _override_lineage(self, class_symbol: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
        descendants = self.descendant_symbols(class_symbol)
        family = frozenset((class_symbol, *descendants))
        ancestors = list(self.ancestor_symbols(class_symbol))
        seen_ancestors = set(ancestors)
        for descendant in descendants:
            for ancestor in self.ancestor_symbols(descendant):
                if ancestor not in family and ancestor not in seen_ancestors:
                    seen_ancestors.add(ancestor)
                    ancestors.append(ancestor)
        return (descendants, tuple(ancestors))
    def declaring_ancestors(self, class_symbol: str, member: str) -> tuple[str, ...]:
        _descendants, ancestors = self._override_lineage(class_symbol)
        classes = self.classes_by_symbol
        return tuple(dict.fromkeys((classes[symbol].qualname for symbol in ancestors if symbol in classes and member in classes[symbol].member_binding_names)))
    def unscanned_bases_that_may_declare(self, class_symbol: str, member: str) -> tuple[tuple[str, str], ...]:
        descendants, ancestors = self._override_lineage(class_symbol)
        classes = self.classes_by_symbol
        return tuple(dict.fromkeys(((symbol, spelled) for symbol in (class_symbol, *descendants, *ancestors) if symbol in classes for spelled in classes[symbol].unresolved_base_names if self.unscanned_base_may_bind(symbol, spelled, member))))
    def unscanned_base_may_bind(self, class_symbol: str, spelled: str, member: str) -> bool: return ForeignBase(spelled).may_declare(member)
    def descendant_symbols(self, base_symbol: str) -> tuple[str, ...]: return () if base_symbol not in self.classes_by_symbol else self.inheritance_graph.reversed.reachable_from(base_symbol)
    def standard_dataclass_field_names(self, class_symbol: str) -> tuple[str, ...] | None: return None if (fields := self.standard_dataclass_fields(class_symbol)) is None else tuple((name for name, _owner, _field in fields))
    def standard_dataclass_fields(self, class_symbol: str) -> tuple[tuple[str, str, CompactDataclassFieldDeclaration], ...] | None:
        if (owner := self.class_for(class_symbol)) is None: return None
        try: owner.dataclass_declaration.require_standard('a mapping schema is a standard dataclass')
        except NotStandardDataclass: return None
        order: list[str] = []
        visited: set[str] = set()
        def collect(symbol: str) -> None:
            if symbol in visited: return
            visited.add(symbol)
            if (record := self.class_for(symbol)) is None: return
            for base_symbol in reversed(record.resolved_base_symbols): collect(base_symbol)
            order.append(symbol)
        collect(class_symbol)
        records = tuple((self.class_for(symbol) for symbol in order))
        if any((ForeignBase(spelled).may_declare('__dataclass_fields__') for record in records if record is not None for spelled in record.unresolved_base_names)): return None
        fields: dict[str, tuple[str, CompactDataclassFieldDeclaration]] = {}
        for symbol, record in zip(order, records):
            if record is None: continue
            try: declaration = record.dataclass_declaration.require_standard('a mapping schema is a standard dataclass')
            except NotStandardDataclass: continue
            for record_field in declaration.fields:
                if record_field.role.contributes_semantic_field: fields[record_field.name] = (symbol, record_field)
        return tuple(((name, symbol, record_field) for name, (symbol, record_field) in fields.items()))

@dataclass
class _ProductLineageComposer:
    classes_by_symbol: Mapping[str, CompactIndexedClass]
    lineages: dict[str, _CompactProductLineage] = field(default_factory=dict)
    @staticmethod
    def failure(indexed_class: CompactIndexedClass, violation: CompactProductAuthorityViolation, *, line: int | None=None) -> CompactProductAuthorityFailure: return CompactProductAuthorityFailure(class_symbol=indexed_class.symbol, file_path=indexed_class.file_path, line=indexed_class.line if line is None else line, violation=violation)
    def compose(self, class_symbol: str, declaration: CompactDataclassDeclaration, pending_symbols: frozenset[str]) -> _CompactProductLineage:
        if (lineage := self.lineages.get(class_symbol)) is not None: return lineage
        indexed_class = self.classes_by_symbol[class_symbol]
        if class_symbol in pending_symbols: return _CompactProductLineage((), (self.failure(indexed_class, CompactProductAuthorityViolation.CYCLIC_PRODUCT_LINEAGE),))
        failures = tuple((self.failure(indexed_class, failure.violation, line=failure.line) for failure in declaration.failures))
        effective_fields: tuple[CompactProductField, ...] = ()
        direct_base_count = indexed_class.direct_base_count
        if not indexed_class.base_references_are_complete or not indexed_class.product_base_bindings_are_exact or len(indexed_class.resolved_base_symbols) != direct_base_count:
            failures = (*failures, self.failure(indexed_class, CompactProductAuthorityViolation.INCOMPLETE_BASE_RESOLUTION))
        elif direct_base_count > 1: failures = (*failures, self.failure(indexed_class, CompactProductAuthorityViolation.MULTIPLE_PRODUCT_BASES))
        elif direct_base_count == 1:
            base_symbol = indexed_class.resolved_base_symbols[0]
            base_lineage = self.classes_by_symbol[base_symbol].dataclass_declaration.base_lineage_in(self, base_symbol, indexed_class, pending_symbols)
            effective_fields = base_lineage.effective_fields
            failures = (*failures, *base_lineage.failures)
        fields_by_name = {field.name: field for field in effective_fields}
        for field_declaration in declaration.fields:
            fields_by_name[field_declaration.name] = CompactProductField(name=field_declaration.name, role=field_declaration.role, binding=field_declaration.binding, declaring_class_symbol=class_symbol, file_path=indexed_class.file_path, line=field_declaration.line)
        lineage = _CompactProductLineage(effective_fields=tuple(fields_by_name.values()), failures=tuple(dict.fromkeys(failures)))
        self.lineages[class_symbol] = lineage
        return lineage
    def resolve(self, class_symbol: str, indexed_class: CompactIndexedClass, declaration: CompactDataclassDeclaration) -> CompactProductAuthorityResolution:
        lineage = self.compose(class_symbol, declaration, frozenset())
        role_failures = tuple((CompactProductAuthorityFailure(class_symbol=class_symbol, file_path=field.file_path, line=field.line, violation=violation) for field in lineage.effective_fields if (violation := field.role.authority_violation) is not None))
        failures = tuple(dict.fromkeys((*lineage.failures, *role_failures)))
        return OpenCompactProductAuthority(class_symbol, failures) if failures else ResolvedCompactProductAuthority(class_symbol, CompactProductAuthority(class_symbol=class_symbol, effective_fields=lineage.effective_fields, file_path=indexed_class.file_path, line=indexed_class.line))

@dataclass(frozen=True)
class CompactClassFamilyIndex(ClassDeclarationIndex[CompactIndexedClass]):
    _has_duplicate_symbols: bool = field(default=False, repr=False, compare=False)
    def with_composed_dataclass(self, composer_symbol: str, owner_symbols: tuple[str, ...], removed_fields: frozenset[str]) -> Self:
        declaration = self.classes_by_symbol[composer_symbol]
        references = tuple((BoundNominalReference((self.classes_by_symbol[symbol].simple_name,), CompactNominalBinding(symbol, CompactNominalBindingKind.LOCAL_DECLARATION)) for symbol in owner_symbols))
        facet = declaration.dataclass_declaration.require_standard('Composed construction requires a standard dataclass')
        return replace(self, classes_by_symbol={**self.classes_by_symbol, composer_symbol: replace(declaration, declared_base_names=(*owner_symbols, *declaration.declared_base_names), base_references=(*references, *declaration.base_references), resolved_base_symbols=(*owner_symbols, *declaration.resolved_base_symbols), direct_base_count=len(owner_symbols) + declaration.direct_base_count, base_key_type_names=(*(None for _owner in owner_symbols), *declaration.base_key_type_names), subscripted_base_positions=tuple((position + len(owner_symbols) for position in declaration.subscripted_base_positions)), dataclass_declaration=replace(facet, fields=tuple((field for field in facet.fields if field.name not in removed_fields))))})
    @cached_property
    def creation(self) -> ClassCreationOrderProof:
        return ClassCreationOrderProof(
            RegisteringMetaclassAuthority(
                self.classes_by_symbol, CompactRepositoryPublicExposureIndex(())
            ),
            # A module declaring no class is not read: its `__bases__` store goes unseen.
            any(declaration.registry_facts.module_stores_bases for declaration in self.classes_by_symbol.values()),
        )
    @cached_property
    def mro_authority(self) -> ClassMroAuthority: return ClassMroAuthority(self.classes_by_symbol, ProvedCreationBases(self.creation.keeps_order))
    @cached_property
    def _scanned_modules(self) -> frozenset[str]: return frozenset(declaration.module_name for declaration in self.classes_by_symbol.values())
    @cached_property
    def _unscanned_public_exposure(self) -> CompactRepositoryPublicExposureIndex: return CompactRepositoryPublicExposureIndex(())
    def installed_class_declaration(self, qualified_name: str) -> CompactIndexedClass | None: return None if qualified_name.rpartition('.')[0] in self._scanned_modules else installed_class_declarations_declaration(qualified_name, self._unscanned_public_exposure)
    @cached_property
    def _declared_bases(self) -> DeclaredBases: return DeclaredBases(self.installed_class_declaration)
    @cached_property
    def declared_mro_authority(self) -> ClassMroAuthority: return ClassMroAuthority(self.classes_by_symbol, self._declared_bases)
    def declared_mro_type(self, class_symbol: str) -> DeclarationMroType[CompactIndexedClass] | None: return self.declared_mro_authority.resolve(class_symbol).mro_type if class_symbol in self.classes_by_symbol else self._declared_bases.installed_base(class_symbol)
    def _opaque_entry_blocks_dataclass_fields(self, entry: type) -> bool: return ForeignBase(entry.__name__).may_declare('__dataclass_fields__') if self._declared_bases.is_opaque(entry) else self._declared_bases.stops_lookup(entry, '__dataclass_fields__')
    def unreadable_external_bases(self, class_symbol: str) -> tuple[str, ...]: return () if (mro := self.declared_mro_type(class_symbol)) is None else tuple((entry.__name__ for entry in mro.__mro__ if self._opaque_entry_blocks_dataclass_fields(entry)))
    def standard_dataclass_fields(self, class_symbol: str) -> tuple[tuple[str, str, CompactDataclassFieldDeclaration], ...] | None:
        if (mro := self.declared_mro_type(class_symbol)) is None: return None
        try: mro.declaration.dataclass_declaration.require_standard('a mapping schema is a standard dataclass')
        except NotStandardDataclass: return None
        if any((self._opaque_entry_blocks_dataclass_fields(entry) for entry in mro.__mro__)): return None
        try: entries = self._dataclass_fields_with_owners(mro)
        except (NotStandardDataclass, ValueError): return None
        return tuple(((name, owner_symbol, record_field) for name, (owner_symbol, record_field) in entries.items() if record_field.role.contributes_semantic_field))
    @cached_property
    def _effective_abstract_cache(self) -> dict[str, bool]: return {}
    def is_effectively_abstract(self, class_symbol: str) -> bool:
        if (cached := self._effective_abstract_cache.get(class_symbol)) is not None: return cached
        if (decl := self.class_for(class_symbol)) is None:
            self._effective_abstract_cache[class_symbol] = False
            return False
        if (mro := self.mro_authority.resolve(class_symbol).mro_type) is not None:
            implemented: set[str] = set()
            for entry in mro.declarations:
                if frozenset(entry.abstract_method_names) - implemented:
                    self._effective_abstract_cache[class_symbol] = True
                    return True
                implemented.update(entry.concrete_abstract_satisfiers)
            result = decl.is_abstract
            self._effective_abstract_cache[class_symbol] = result
            return result
        abstract_needed: set[str] = set(decl.abstract_method_names)
        implemented = set(decl.concrete_abstract_satisfiers)
        for anc_symbol in self.ancestor_symbols(class_symbol):
            if (anc := self.class_for(anc_symbol)) is None: continue
            abstract_needed.update(anc.abstract_method_names)
            implemented.update(anc.concrete_abstract_satisfiers)
        result = any((decl.is_abstract, bool(abstract_needed - implemented)))
        self._effective_abstract_cache[class_symbol] = result
        return result
    def member_in_mro(self, owner_symbol: str, member_name: str) -> ClassMemberLookup: return self._member_along(owner_symbol, member_name, self.mro_authority)
    def declared_member(self, owner_symbol: str, member_name: str) -> ClassMemberLookup: return self._member_along(owner_symbol, member_name, self.declared_mro_authority)
    def _member_along(self, owner_symbol: str, member_name: str, authority: ClassMroAuthority) -> ClassMemberLookup:
        if (owner := self.class_for(owner_symbol)) is None: return MissingClassMember()
        owners: tuple[CompactIndexedClass, ...] = (owner,)
        if not self._binds_member(owner, member_name):
            if (mro := authority.resolve(owner_symbol).mro_type) is None: return OpenClassMember()
            owners = mro.declarations_before(lambda entry: authority.bases.stops_lookup(entry, member_name))
        for current in owners:
            match (tuple((declaration for declaration in current.direct_member_declarations if declaration.name == member_name)), tuple((declaration for declaration in current.callable_member_declarations if declaration.name == member_name))):
                case [[], []]: continue
                case [[declaration], []]: return AssignedClassMember(current, declaration)
                case [[], [declaration]]: return CallableClassMember(current, declaration)
            return AmbiguousClassMember()
        return OpenClassMember() if not self._binds_member(owner, member_name) and (self._reaches_opaque_base(owner_symbol, authority, member_name) or self._creation_may_bind(owner_symbol, authority, member_name)) else MissingClassMember()
    def _creation_may_bind(self, owner_symbol: str, authority: ClassMroAuthority, member_name: str) -> bool: return (mro := authority.resolve(owner_symbol).mro_type) is not None and self.creation.bindings(mro.declarations).may_bind(member_name)
    def unscanned_base_may_bind(self, class_symbol: str, spelled: str, member: str) -> bool:
        if (owner := self.classes_by_symbol.get(class_symbol)) is None: return True
        bare_spelled = spelled.split('[', 1)[0]
        if len((matched := tuple((ref for ref in owner.base_references if '.'.join(ref.source_parts) == bare_spelled or ref.qualified_name == bare_spelled)))) != 1: return ForeignBase(spelled).may_declare(member)
        authority = self.declared_mro_authority
        entry = authority.bases.foreign_base(matched[0].builtin_qualified_name)
        return True if entry is None or authority.bases.stops_lookup(entry, member) else any((authority.bases.stops_lookup(ancestor, member) for ancestor in entry.__mro__)) or self.creation.bindings(entry.declarations).may_bind(member) or any((self._binds_member(decl, member) for decl in entry.declarations)) if isinstance(entry, DeclarationMroType) else False
    @staticmethod
    def _reaches_opaque_base(owner_symbol: str, authority: ClassMroAuthority, member_name: str) -> bool: return (mro := authority.resolve(owner_symbol).mro_type) is not None and any((authority.bases.stops_lookup(entry, member_name) for entry in mro.__mro__))
    @staticmethod
    def _binds_member(owner: CompactIndexedClass, member_name: str) -> bool: return member_name in owner.member_binding_names
    @classmethod
    def from_modules(cls, modules: tuple[ParsedModule, ...]) -> Self: return cast(Self, _compact_class_family_index_from_modules(modules))
    @classmethod
    def focused_scope(cls, modules: Iterable[ParsedModule], includes_path: Callable[[Path], bool], *, require_class_source: bool=True) -> tuple[tuple[ParsedModule, ...], frozenset[str], Self, frozenset[str]] | None:
        all_modules = tuple(modules)
        if not (target_modules := tuple((m for m in all_modules if includes_path(m.path)))) or (require_class_source and all(('class ' not in m.source for m in target_modules))): return None
        target_paths = frozenset((m.file_path for m in target_modules))
        class_index = cls.from_modules(all_modules)
        if not (target_symbols := frozenset((sym for sym, indexed in class_index.classes_by_symbol.items() if indexed.file_path in target_paths))): return None
        return (target_modules, target_paths, class_index, target_symbols)
    @classmethod
    def remember_for_modules(cls, modules: tuple[ParsedModule, ...], index: CompactClassFamilyIndex) -> None: _remember_compact_class_family_index(CompactModuleClassHeader.from_modules(modules), index)
    def projected(self, previous_projections: Sequence[CompactModuleClassHeader], projected_projections: Sequence[CompactModuleClassHeader]) -> CompactClassFamilyIndex:
        prev_by_path = {projection.file_path: projection for projection in previous_projections}
        proj_tuple = tuple(projected_projections)
        proj_by_path = {projection.file_path: projection for projection in proj_tuple}
        changed_projs = tuple((projection for projection in proj_tuple if prev_by_path.get(projection.file_path) is not projection))
        removed_projs = tuple((projection for path, projection in prev_by_path.items() if path not in proj_by_path))
        if not changed_projs and (not removed_projs):
            _remember_compact_class_family_index(proj_tuple, self)
            return self
        if any((projection.star_import_origins for projection in proj_tuple)):
            built = CompactClassFamilyIndexBuilder(proj_tuple).build()
            _remember_compact_class_family_index(proj_tuple, built)
            return built
        old_changed = tuple((prev_by_path[projection.file_path] for projection in changed_projs if projection.file_path in prev_by_path))
        if tuple((wrapper for projection in (*old_changed, *removed_projs) for wrapper in projection.field_declaration_wrappers)) != tuple((wrapper for projection in changed_projs for wrapper in projection.field_declaration_wrappers)) or tuple((constant for projection in (*old_changed, *removed_projs) for constant in projection.field_declaration_constants)) != tuple((constant for projection in changed_projs for constant in projection.field_declaration_constants)):
            built = CompactClassFamilyIndexBuilder(proj_tuple).build()
            _remember_compact_class_family_index(proj_tuple, built)
            return built
        if (field_index := (FieldDeclarationIndex.of_projections(proj_tuple) if any((projection.has_unsettled_field_declarations for projection in changed_projs)) else None)) is not None:
            settled_changed: tuple[CompactModuleClassHeader, ...] = tuple((projection if not projection.has_unsettled_field_declarations else replace(projection, classes=tuple((indexed_class.with_settled_field_declarations(field_index) for indexed_class in projection.classes))) for projection in changed_projs))
        else: settled_changed = changed_projs
        if any((indexed_class.registry_facts.stores_created_class or any((reference.resolved_parts[-1] == 'type' for reference in indexed_class.base_references)) for projection in (*settled_changed, *old_changed, *removed_projs) for indexed_class in projection.classes)):
            built = CompactClassFamilyIndexBuilder(proj_tuple).build()
            _remember_compact_class_family_index(proj_tuple, built)
            return built
        prev_classes = self.classes_by_symbol
        old_changed_symbols: set[str] = set()
        if not (duplicate_collision := self._has_duplicate_symbols):
            for projection in (*old_changed, *removed_projs):
                for indexed_class in projection.classes:
                    if indexed_class.symbol not in prev_classes:
                        duplicate_collision = True
                        break
                    old_changed_symbols.add(indexed_class.symbol)
                if duplicate_collision: break
        settled_changed_by_symbol: dict[str, CompactIndexedClass] = {}
        if not duplicate_collision:
            for projection in settled_changed:
                for indexed_class in projection.classes:
                    if (symbol := indexed_class.symbol) in settled_changed_by_symbol or (symbol in prev_classes and symbol not in old_changed_symbols):
                        duplicate_collision = True
                        break
                    settled_changed_by_symbol[symbol] = indexed_class
                if duplicate_collision: break
        if duplicate_collision:
            built = CompactClassFamilyIndexBuilder(proj_tuple).build()
            _remember_compact_class_family_index(proj_tuple, built)
            return built
        added_symbols = settled_changed_by_symbol.keys() - old_changed_symbols
        removed_symbols = old_changed_symbols - settled_changed_by_symbol.keys()
        if not added_symbols and (not removed_symbols):
            known_symbols = self.known_symbols
            unique_symbols_by_suffix = self.unique_symbols_by_suffix
            moved_terminal_names: frozenset[str] = frozenset()
        else:
            known_symbols = self.known_symbols - removed_symbols | added_symbols
            unique_symbols_by_suffix = _unique_known_symbol_by_suffix(known_symbols)
            moved_terminal_names = frozenset((symbol.rsplit('.', 1)[-1] for symbol in added_symbols | removed_symbols))
        changed_alias_symbols: set[str] = set()
        for projection in changed_projs:
            old_projection = prev_by_path.get(projection.file_path)
            old_aliases = dict(old_projection.import_aliases) if old_projection is not None else {}
            new_aliases = dict(projection.import_aliases)
            changed_alias_symbols.update((f'{projection.module_name}.{name}' for name in old_aliases.keys() | new_aliases.keys() if old_aliases.get(name) != new_aliases.get(name)))
        for projection in removed_projs: changed_alias_symbols.update((f'{projection.module_name}.{name}' for name, _ in projection.import_aliases))
        classes_by_symbol = dict(prev_classes)
        for symbol in removed_symbols: classes_by_symbol.pop(symbol, None)
        own_dirty: set[str] = set()
        propagating_dirty: set[str] = set()
        for symbol, record in settled_changed_by_symbol.items():
            resolved_record = record.with_resolved_base_symbols(tuple((resolved for reference in record.base_references if (resolved := CompactClassFamilyIndexBuilder._resolved_bound_symbol(reference, record.module_name, known_symbols, unique_symbols_by_suffix)) is not None)))
            classes_by_symbol[symbol] = resolved_record
            own_dirty.add(symbol)
            if (prev_record := prev_classes.get(symbol)) is None or resolved_record.resolved_base_symbols != prev_record.resolved_base_symbols or resolved_record.registry_facts.metaclass_references != prev_record.registry_facts.metaclass_references or (resolved_record.registry_facts.base_references != prev_record.registry_facts.base_references) or (resolved_record.registry_facts.stores_subclass != prev_record.registry_facts.stores_subclass) or (resolved_record.registry_facts.stores_created_class != prev_record.registry_facts.stores_created_class) or (changed_alias_symbols and any(('.'.join(ref.resolved_parts) in changed_alias_symbols for ref in (*resolved_record.base_references, *resolved_record.registry_facts.metaclass_references)))):
                propagating_dirty.add(symbol)
        if moved_terminal_names or changed_alias_symbols:
            for symbol, prev_record in prev_classes.items():
                if symbol in old_changed_symbols: continue
                if moved_terminal_names and (any((ref.resolved_parts[-1] in moved_terminal_names for ref in prev_record.base_references)) or any((ref.resolved_parts[-1] in moved_terminal_names for ref in prev_record.registry_facts.metaclass_references))) or (changed_alias_symbols and (any(('.'.join(ref.resolved_parts) in changed_alias_symbols for ref in prev_record.base_references)) or any(('.'.join(ref.resolved_parts) in changed_alias_symbols for ref in prev_record.registry_facts.metaclass_references)))):
                    raw_module = proj_by_path[prev_record.file_path]
                    raw_record = next((c for c in raw_module.classes if c.symbol == symbol))
                    base_record = raw_record.with_settled_field_declarations(field_index) if field_index is not None and raw_module.has_unsettled_field_declarations else raw_record
                    classes_by_symbol[symbol] = base_record.with_resolved_base_symbols(tuple((resolved for reference in base_record.base_references if (resolved := CompactClassFamilyIndexBuilder._resolved_bound_symbol(reference, base_record.module_name, known_symbols, unique_symbols_by_suffix)) is not None)))
                    own_dirty.add(symbol)
                    propagating_dirty.add(symbol)
        if not own_dirty and (not removed_symbols):
            _remember_compact_class_family_index(proj_tuple, self)
            return self
        if (seed_propagating := (propagating_dirty | removed_symbols)):
            descendants_dirty: set[str] = set(propagating_dirty)
            for symbol in tuple(seed_propagating): descendants_dirty.update((descendant for descendant in self.descendant_symbols(symbol) if descendant in classes_by_symbol))
            children_map: dict[str, list[str]] = defaultdict(list)
            for symbol, record in classes_by_symbol.items():
                for base in record.resolved_base_symbols: children_map[base].append(symbol)
            stack = list(descendants_dirty)
            while stack:
                for child in children_map.get(stack.pop(), ()):
                    if child not in descendants_dirty:
                        descendants_dirty.add(child)
                        stack.append(child)
            own_dirty.update(descendants_dirty)
        if own_dirty:
            for symbol in own_dirty:
                if symbol in settled_changed_by_symbol: continue
                current_record = classes_by_symbol[symbol]
                raw_module = proj_by_path[current_record.file_path]
                raw = next((c for c in raw_module.classes if c.symbol == symbol))
                if current_record.declares_autoregister_meta != raw.declares_autoregister_meta or current_record.is_registration_authority != raw.is_registration_authority or current_record.keyed_family_key_type_name != raw.keyed_family_key_type_name:
                    classes_by_symbol[symbol] = replace(current_record, declares_autoregister_meta=raw.declares_autoregister_meta, is_registration_authority=raw.is_registration_authority, keyed_family_key_type_name=raw.keyed_family_key_type_name)
            authority = RegisteringMetaclassAuthority(classes_by_symbol, CompactRepositoryPublicExposureIndex(proj_tuple), _suffix_index=unique_symbols_by_suffix)
            for symbol in own_dirty: classes_by_symbol[symbol] = classes_by_symbol[symbol].with_registering_metaclass(authority)
        result = CompactClassFamilyIndex(classes_by_symbol=classes_by_symbol, _has_duplicate_symbols=False)
        _remember_compact_class_family_index(proj_tuple, result)
        return result
    @classmethod
    def from_projection_groups(cls, projections_by_family: dict[type[CollectedFamily], Sequence[object]]) -> Self: return build_compact_class_family_index(CompactModuleClassProjectionFamily.modules_in(projections_by_family))
    @classmethod
    def require(cls, context: object | None) -> Self:
        if not isinstance(context, cls): raise TypeError("shared compact class index is unavailable")
        return context
    def assignments_repeated_from_ancestors(self, class_symbol: str, assignment_names: Iterable[str]) -> tuple[str, ...]:
        if (indexed_class := self.class_for(class_symbol)) is None: return ()
        ancestors = tuple((ancestor for ancestor_symbol in self.ancestor_symbols(class_symbol) if (ancestor := self.class_for(ancestor_symbol)) is not None))
        return tuple((assignment_name for assignment_name in assignment_names if (expression := indexed_class.assignments_by_name.get(assignment_name)) is not None if any((ancestor.assignments_by_name.get(assignment_name) == expression for ancestor in ancestors))))
    def direct_or_absent_value_declaration(self, class_symbol: str, member_name: str) -> CompactClassMemberDeclaration | None:
        if (direct := self.classes_by_symbol[class_symbol].direct_value_writes_by_name.get(member_name)) is not None: return direct
        if any((member_name in ancestor.direct_value_writes_by_name for ancestor in self.mro_authority.resolve(class_symbol).require_mro_type().declarations[1:])):
            raise ValueError('Class value is inherited rather than directly declared')
        return None
    @cached_property
    def product_authority_resolutions_by_symbol(self) -> dict[str, CompactProductAuthorityResolution]:
        composer = _ProductLineageComposer(self.classes_by_symbol)
        return {class_symbol: indexed_class.dataclass_declaration.product_resolution_in(composer, class_symbol, indexed_class) for class_symbol, indexed_class in self.classes_by_symbol.items()}
    @cached_property
    def declared_product_authorities_by_symbol(self) -> dict[str, CompactProductAuthority]:
        composer = _ProductLineageComposer(self.classes_by_symbol)
        return {class_symbol: authority for class_symbol, indexed_class in self.classes_by_symbol.items() if isinstance((declaration := indexed_class.dataclass_declaration), CompactDataclassDeclaration) if not declaration.failures if not (direct_base_count := indexed_class.direct_base_count) > 1 if indexed_class.base_references_are_complete if indexed_class.product_base_bindings_are_exact if len(indexed_class.resolved_base_symbols) == direct_base_count if not (direct_base_count == 0 and len(declaration.fields) < 2) if (authority := composer.resolve(class_symbol, indexed_class, declaration).authority) is not None and len(authority.field_names) >= 2}
    def construction_parameters(self, symbol: str) -> tuple[str, ...]:
        if (mro := (authority := self.declared_mro_authority).resolve(symbol).mro_type) is None: raise NeedsInput(f"`{symbol}`'s bases admit no MRO", NeededInput.PROOF)
        if (outside := [entry.__name__ for entry in mro.__mro__ if authority.bases.is_opaque(entry)]):
            raise NeedsInput(f"`{symbol}`'s MRO reaches {outside} outside the scan, which may define `__init__`", NeededInput.PROOF)
        for declaration in mro.declarations:
            if '__new__' in declaration.member_binding_names: raise NeedsInput(f'`{declaration.symbol}` defines `__new__`, which sees the arguments as passed', NeededInput.PROOF)
        for entry in mro.declared_mro_entries:
            if '__init__' in entry.declaration.member_binding_names: raise NeedsInput(f'`{entry.declaration.symbol}` defines the `__init__` `{symbol}` runs', NeededInput.PROOF)
            if (facet := entry.declaration.dataclass_declaration).generates_construction and (not any((failure.violation is CompactProductAuthorityViolation.GENERATED_INIT_DISABLED for failure in facet.failures))):
                return tuple((field.name for field in self.dataclass_fields(entry).values() if field.binds_by_position(symbol)))
        return ()
    @cached_property
    def _dataclass_fields_with_owners_cache(self) -> dict[str, tuple[tuple[str, tuple[str, CompactDataclassFieldDeclaration]], ...]]: return {}
    def _cached_dataclass_fields_with_owners(self, mro: DeclarationMroType[CompactIndexedClass]) -> tuple[tuple[str, tuple[str, CompactDataclassFieldDeclaration]], ...]:
        if (cached := self._dataclass_fields_with_owners_cache.get((cache_key := mro.declaration.symbol))) is not None: return cached
        if (owner := next((entry for entry in mro.declared_mro_entries if entry.declaration.dataclass_declaration.generates_construction), None)) is None:
            self._dataclass_fields_with_owners_cache[cache_key] = ()
            return ()
        if (owner_symbol := owner.declaration.symbol) != cache_key and (owner_cached := self._dataclass_fields_with_owners_cache.get(owner_symbol)) is not None:
            self._dataclass_fields_with_owners_cache[cache_key] = owner_cached
            return owner_cached
        declaration = owner.declaration.dataclass_declaration.require_standard(f'`{owner_symbol}` is no standard dataclass')
        for failure in declaration.failures:
            if failure.violation.hides_fields: raise ValueError(f"`{owner_symbol}`'s fields are not in its source: {failure.violation.explanation}")
        fields: dict[str, tuple[str, CompactDataclassFieldDeclaration]] = {}
        for base in reversed(owner.declared_base_entries): fields.update(self._cached_dataclass_fields_with_owners(base))
        fields.update(((field.name, (owner_symbol, field)) for field in declaration.fields))
        result = tuple(fields.items())
        self._dataclass_fields_with_owners_cache[owner_symbol] = result
        self._dataclass_fields_with_owners_cache[cache_key] = result
        return result
    def _dataclass_fields_with_owners(self, mro: DeclarationMroType[CompactIndexedClass]) -> dict[str, tuple[str, CompactDataclassFieldDeclaration]]: return dict(self._cached_dataclass_fields_with_owners(mro))
    def dataclass_fields(self, mro: DeclarationMroType[CompactIndexedClass]) -> dict[str, CompactDataclassFieldDeclaration]: return {name: field_declaration for name, (_owner_symbol, field_declaration) in self._dataclass_fields_with_owners(mro).items()}

CLASS_METHOD_OWNERSHIP_HOOK_NAMES = frozenset(('__init_subclass__',))
# The metaclasses Python provides: a class reaching one creates classes.
NATIVE_METACLASS_BASES = frozenset(('builtins.type', 'abc.ABCMeta'))

def declared_nominal_base_count(declaration: ClassDeclaration) -> int: return sum((ClassSymbolResolutionAuthority.establishes_nominal_family(base_name) for base_name in declaration.declared_base_names))

class CompactNominalBindingKind(AttributedStrEnum):
    MODULE_IMPORT = ('module_import', True, True)
    NAME_IMPORT = ('name_import', True, False)
    LOCAL_DECLARATION = ('local_declaration', False, False)
    BUILTIN = ('builtin', False, False)
    projects_as_import_alias: bool
    binds_module: bool

class ModuleNominalBindingSnapshotPolicy(AttributedStrEnum):
    EXACT = ('exact', True)
    NAMED_IMPORT_PROJECTION = ('named_import_projection', False)
    invalidates_on_star_import: bool

CompactNominalBinding = declare_record('CompactNominalBinding', [('qualified_name', 'str'), ('kind', 'CompactNominalBindingKind')], slots=True)
DecoratedDefinition: TypeAlias = ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef | FunctionDefinition

@dataclass(frozen=True)
class ModuleNominalBindingSnapshot(DecoratorBindings):
    bindings_by_name: dict[str, CompactNominalBinding]
    annotation_mode: type[ModuleAnnotationEvaluationMode]
    "How the module's annotations are evaluated: an annotation naming nothing\n    bound reaches `dataclasses` as a string or forward reference unless they\n    execute where they are declared."
    unresolved_bound_names: frozenset[str] = frozenset()
    star_import_ambiguity: bool = False
    star_import_excluded_names: frozenset[str] = frozenset()
    def __post_init__(self) -> None:
        if (overlap := (self.bindings_by_name.keys() & self.unresolved_bound_names)): raise ValueError(f'module binding names cannot be both resolved and unresolved: {tuple(sorted(overlap))!r}')
    def binding_for(self, name: str) -> CompactNominalBinding | None: return self.bindings_by_name.get(name)
    def reference_for(self, parts: tuple[str, ...]) -> CompactNominalReference:
        if (binding := self.binding_for(parts[0])) is None and self.resolves_unshadowed_builtin(parts[0]): binding = CompactNominalBinding(qualified_name=f'builtins.{parts[0]}', kind=CompactNominalBindingKind.BUILTIN)
        return CompactNominalReference.bound_as(parts, binding)
    def decorator_references(self, node: DecoratedDefinition) -> tuple[CompactNominalReference, ...]: return tuple((self._decorator_reference(decorator) for decorator in node.decorator_list))
    def decorators_bound_to(self, definition: ast.FunctionDef | ast.AsyncFunctionDef, identities: frozenset[str]) -> tuple[bool, ...]: return tuple((any((reference.has_bound_name(identity) for identity in identities)) for reference in self.decorator_references(definition)))
    def decorated_by(self, node: DecoratedDefinition, identities: Collection[str]) -> bool: return any((reference.has_bound_name(identity) for reference in self.decorator_references(node) for identity in identities))
    def _decorator_reference(self, decorator: ast.expr) -> CompactNominalReference:
        match ExpressionReference.decoded((callee := (decorator.func if isinstance(decorator, ast.Call) else decorator))).attribute_chain:
            case [str(), *_] as parts: return self.reference_for(parts)
        return UnboundNominalReference((ast.unparse(decorator),))
    def resolves_unshadowed_builtin(self, name: str, *, preceding_class_bound_names: frozenset[str]=frozenset()) -> bool: return self.binds_nothing_to(name, preceding_class_bound_names=preceding_class_bound_names) and name in vars(builtins)
    def binds_nothing_to(self, name: str, *, preceding_class_bound_names: frozenset[str]=frozenset()) -> bool: return (not self.star_import_ambiguity or name in self.star_import_excluded_names) and name not in self.bindings_by_name and (name not in self.unresolved_bound_names) and (name not in preceding_class_bound_names)
    def reads_as_absent(self, annotation: ast.expr, root_name: str, *, preceding_class_bound_names: frozenset[str]=frozenset()) -> bool:
        mode = self.annotation_mode
        return self.binds_nothing_to(root_name, preceding_class_bound_names=preceding_class_bound_names) and (mode.stores_variable_annotations_at_definition and (not mode.annotations_execute_at_declaration) or (isinstance(annotation, ast.Constant) and isinstance(annotation.value, str)))

@dataclass(frozen=True)
class ModuleNominalBindingAuthority:
    parsed_module: ParsedModule
    declared_assignment_authority_names: frozenset[str] = frozenset()
    def snapshot_before(self, line: int | None=None, *, policy: ModuleNominalBindingSnapshotPolicy=ModuleNominalBindingSnapshotPolicy.EXACT) -> ModuleNominalBindingSnapshot: return self.snapshots_before((line,), policy=policy)[line]
    def snapshots_before(self, lines: Iterable[int | None], *, policy: ModuleNominalBindingSnapshotPolicy=ModuleNominalBindingSnapshotPolicy.EXACT) -> dict[int | None, ModuleNominalBindingSnapshot]:
        requested_lines = tuple(dict.fromkeys(lines))
        if not self.declared_assignment_authority_names and (policy is ModuleNominalBindingSnapshotPolicy.EXACT or not module_star_import_origins(self.parsed_module)):
            timeline = self.parsed_module.fact(ModuleNominalBindingTimeline)
            return {line: timeline.final_snapshot if line is None else timeline.snapshot_before_line(line) for line in requested_lines}
        return _module_nominal_binding_snapshots(self, tuple((line for line in requested_lines if line is not None)), include_final=None in requested_lines, policy=policy)
    def qualified_name_at(self, reference: ast.AST, *, line: int | None, policy: ModuleNominalBindingSnapshotPolicy=ModuleNominalBindingSnapshotPolicy.EXACT) -> str | None:
        return None if (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(reference)).attribute_chain) is None else None if (root_binding := self.snapshot_before(line, policy=policy).binding_for(parts[0])) is None else '.'.join((root_binding.qualified_name, *parts[1:]))
    def nominal_annotation_name_at(self, annotation: ast.AST, *, line: int, class_bound_names: frozenset[str]=frozenset()) -> str | None:
        return None if (reference := NOMINAL_ANNOTATION_SOURCE_AUTHORITY.reference_or_none(annotation)) is None or nominal_reference_root_name(reference) in class_bound_names else self.qualified_name_at(reference, line=line)
    def class_annotation_name_at(self, annotation: ast.AST, *, line: int, class_bound_names: frozenset[str]=frozenset()) -> str | None:
        envelope = NOMINAL_ANNOTATION_SOURCE_AUTHORITY.subscript_or_none(annotation)
        return None if envelope is None or not self._annotation_factory_is(envelope.value, ('builtins.type',), line=line, class_bound_names=class_bound_names) else self.nominal_annotation_name_at(envelope.slice, line=line, class_bound_names=class_bound_names)
    def _annotation_factory_is(self, reference: ast.AST, factory_names: tuple[str, ...], *, line: int, class_bound_names: frozenset[str]) -> bool:
        if (parts := ExpressionReference.decoded(reference).attribute_chain) is None or parts[0] in class_bound_names: return False
        resolved = self.snapshot_before(line).reference_for(parts)
        return any((resolved.has_bound_name(name) for name in factory_names))
    def iterated_class_annotation_name_at(self, annotation: ast.AST, *, line: int, class_bound_names: frozenset[str]=frozenset()) -> str | None:
        if (envelope := NOMINAL_ANNOTATION_SOURCE_AUTHORITY.subscript_or_none(annotation)) is None or not self._annotation_factory_is(envelope.value, ('builtins.tuple', 'typing.Tuple'), line=line, class_bound_names=class_bound_names):
            return None
        if len((items := (envelope.slice.elts if isinstance(envelope.slice, ast.Tuple) else [envelope.slice]))) == 2 and isinstance(items[-1], ast.Constant) and (items[-1].value is Ellipsis): items = items[:1]
        return next(iter(types)) if len((types := {self.class_annotation_name_at(item, line=line, class_bound_names=class_bound_names) for item in items})) == 1 else None
    @staticmethod
    def _direct_nominal_bindings(statement: ast.stmt, preceding_bindings: dict[str, CompactNominalBinding], namespace: PythonImportNamespace, declared_assignment_authority_names: frozenset[str]=frozenset()) -> dict[str, CompactNominalBinding]:
        if isinstance(statement, ast.Import | ast.ImportFrom):
            kind = CompactNominalBindingKind.MODULE_IMPORT if isinstance(statement, ast.Import) else CompactNominalBindingKind.NAME_IMPORT
            return {bound_name: CompactNominalBinding(qualified_name=qualified_name, kind=kind) for bound_name, qualified_name in ImportBoundNameProjection(statement).qualified_origins(namespace)}
        if isinstance(statement, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
            return {statement.name: CompactNominalBinding(qualified_name=f'{namespace.import_name}.{statement.name}', kind=CompactNominalBindingKind.LOCAL_DECLARATION)}
        if not isinstance(statement, ast.Assign | ast.AnnAssign) or (local_name := _single_assignment_target_name(statement)) is None or (value := statement.value) is None: return {}
        if local_name in declared_assignment_authority_names: return {local_name: CompactNominalBinding(qualified_name=f'{namespace.import_name}.{local_name}', kind=CompactNominalBindingKind.LOCAL_DECLARATION)}
        parts = ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(value)).attribute_chain
        return {} if parts is None or (root_binding := preceding_bindings.get(parts[0])) is None else {local_name: CompactNominalBinding(qualified_name='.'.join((root_binding.qualified_name, *parts[1:])), kind=root_binding.kind)}

def nominal_reference_root(reference: ast.AST) -> ast.Name | None:
    while isinstance(reference, ast.Attribute):
        reference = reference.value
    return reference if isinstance(reference, ast.Name) else None

def nominal_reference_root_name(reference: ast.AST) -> str | None: return None if (root := nominal_reference_root(reference)) is None else root.id

class ModuleNominalBindingView(ABC):
    source_entry = staticmethod(ImportedSourceModuleEntryPremise.from_source)
    @cached_property
    def _source_projections(self) -> dict[int, SourceProductFlowProjection]: return {}
    def source_projection(self, module: ParsedModule) -> SourceProductFlowProjection:
        if (source := self._source_projections.get(id(module))) is None:
            source = source_product_flow_projection(module)
            self._source_projections[id(module)] = source
        return source
    def native_reference_environment(self, module: ParsedModule) -> NativeReferenceEnvironment:
        if (environment := self._native_executions.get(id(module))) is None:
            if (entry := self.source_entry((source := self.source_projection(module)))).source is not source: raise ValueError('Source entry belongs to a different canonical projection')
            environment = SourceModuleExecution(entry)
            self._native_executions[id(module)] = environment
        return environment
    @cached_property
    def _native_executions(self) -> dict[int, NativeReferenceEnvironment]: return {}
    def reference_or_builtin_witness_at(self, module: ParsedModule, reference: ast.expr, *, line: int, preceding_class_bound_names: frozenset[str]=frozenset()) -> ModuleNominalBindingWitness | None:
        return None if nominal_reference_root_name(reference) in preceding_class_bound_names else self.unshadowed_builtin_witness(module, reference.id, line=line, preceding_class_bound_names=preceding_class_bound_names) if (witness := self.reference_witness_at(module, reference, line=line)) is None and isinstance(reference, ast.Name) else witness
    def require_native_type_in_class(self, module: ParsedModule, owner: ast.ClassDef, declaration: type) -> None:
        if (name := declaration.__name__) in (class_names := LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(owner.body)): raise ValueError(f'Class namespace shadows native type {name!r}')
        witness = self.reference_or_builtin_witness_at(module, ast.Name(id=name, ctx=ast.Load()), line=owner.lineno, preceding_class_bound_names=class_names)
        qualified_name = NativeDeclaration(declaration).qualified_name
        if witness is None or witness.qualified_name != qualified_name: raise ValueError(f'Class creation does not prove native type binding {qualified_name!r}')
    @abstractmethod
    def unshadowed_builtin_witness(self, module: ParsedModule, name: str, *, line: int, preceding_class_bound_names: frozenset[str]) -> ModuleNominalBindingWitness | None: raise NotImplementedError
    @abstractmethod
    def reference_witness_at(self, module: ParsedModule, reference: ast.expr, *, line: int) -> ModuleNominalBindingWitness | None: raise NotImplementedError

ModuleNominalBindingWitness = declare_record('ModuleNominalBindingWitness', [('qualified_name', 'str'), ('root_name', 'str')])

class ClassBodyDeclarationKind(AttributedStrEnum):
    shared_receipt: OverlapReceiptKind
    is_field: bool
    is_method: bool
    is_concrete_method: bool = nonmember(False)
    FIELD = ('field', OverlapReceiptKind.SHARED_FIELD, True, False, False)
    DEFAULTED_FIELD = ('defaulted_field', OverlapReceiptKind.SHARED_VALUE, True, False, False)
    VALUE = ('value', OverlapReceiptKind.SHARED_VALUE, False, False, False)
    NOOP_METHOD = ('noop_method', OverlapReceiptKind.SHARED_NOOP_METHOD, False, True, False)
    METHOD = ('method', OverlapReceiptKind.SHARED_METHOD, False, True, True)

AnnotatedDeclarationKind = declare_member('AnnotatedDeclarationKind', (StatementValueQuestion[ClassBodyDeclarationKind],), supplied=lambda self, value: ClassBodyDeclarationKind.DEFAULTED_FIELD, bare=lambda self, value: ClassBodyDeclarationKind.FIELD)

class _ReceiverAliasSubstitution(ast.NodeTransformer):
    def __init__(self, alias_name: str, receiver_name: str) -> None:
        self.alias_name = alias_name
        self.receiver_name = receiver_name
    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id != self.alias_name: return node
        if not isinstance(node.ctx, ast.Load): raise ValueError('Receiver alias is rebound after its declaration')
        return ast.copy_location(ast.Name(id=self.receiver_name, ctx=node.ctx), node)

class StarDeferredName(NamedTuple):
    name: str
    unshadowed: str | None

IdentityT = TypeVar('IdentityT')

class CompactFieldFact(ABC):
    __slots__ = ()
    depends_on_repository: ClassVar[bool] = False
    def static_field_identity(self, identity: IdentityT) -> IdentityT | None: return None
    @abstractmethod
    def field_identity(self, identity: IdentityT, bare_identity: Callable[[ClassBodyDeclarationDigest], IdentityT | None], field_declarations: FieldDeclarationIndex) -> IdentityT | None: raise NotImplementedError
    def resolved_body_declaration(self, identity, module_name, declaration, owner): return self.static_field_identity(identity)

NoFieldFact = declare_record('NoFieldFact', _bases=(CompactFieldFact, SingletonValue), slots=True, namespace={'field_identity': lambda self, identity, bare_identity, field_declarations: None})
CompactBareFieldFact = declare_record('CompactBareFieldFact', _bases=(CompactFieldFact, SingletonValue), slots=True, namespace={'static_field_identity': lambda self, identity: identity, 'field_identity': lambda self, identity, bare_identity, field_declarations: identity})
CompactCalledFieldFact = declare_record('CompactCalledFieldFact', [('depends_on_repository', 'ClassVar[bool]', True), ('call', 'CompactFieldDeclarationCall'), ('bare', 'ClassBodyDeclarationDigest')], _bases=(CompactFieldFact,), slots=True, namespace={'field_identity': lambda self, identity, bare_identity, field_declarations: None if field_declarations.declares_bare_field(self.call) is not True else bare_identity(self.bare), 'resolved_body_declaration': lambda self, identity, module_name, declaration, owner: owner._field_identity(module_name, declaration, identity)})
AnnotatedFieldFact = declare_member('AnnotatedFieldFact', (StatementValueQuestion[CompactFieldFact],), supplied=lambda self, value: NoFieldFact(), bare=lambda self, value: CompactBareFieldFact())

class ClassBodyDeclarationDigest(NamedTuple):
    kind: ClassBodyDeclarationKind
    name: str
    line: int
    digest: str
    bindings: tuple[tuple[str, str], ...]
    deferred: tuple[StarDeferredName, ...]
    unbound: tuple[str, ...]
    field_declaration: CompactFieldFact = NoFieldFact()
    'The bare field, `name: annotation`, the declaration makes, if any.'
    reads_its_class: bool = False
    'Whether its meaning depends on the class body it sits in\n    (`ClassBodyNormalForm.reads_its_class`), so a copy in another class means\n    something else even when the two are the same declaration.'

@dataclass(frozen=True)
class ClassBodyModuleScope:
    module_name: str
    declaration: ModuleNominalBindingSnapshot
    final: ModuleNominalBindingSnapshot
    star_blind_declaration: ModuleNominalBindingSnapshot
    star_blind_final: ModuleNominalBindingSnapshot
    @classmethod
    def for_lines(cls, parsed_module: ParsedModule, lines: Iterable[int]) -> dict[int, ClassBodyModuleScope]:
        requested = tuple(dict.fromkeys(lines))
        authority = ModuleNominalBindingAuthority(parsed_module)
        exact = authority.snapshots_before((*requested, None))
        star_blind = authority.snapshots_before((*requested, None), policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION)
        return {line: cls(parsed_module.module_name, exact[line], exact[None], star_blind[line], star_blind[None]) for line in requested}
    def witness_for(self, name: str) -> ModuleNominalBindingWitness | None: return self._witness_in(name, self.declaration, self.final)
    def deferred_for(self, name: str) -> StarDeferredName | None: return None if not self.final.star_import_ambiguity else StarDeferredName(name, None if (witness := self._witness_in(name, self.star_blind_declaration, self.star_blind_final)) is None else witness.qualified_name)
    def _witness_in(self, name: str, declaration: ModuleNominalBindingSnapshot, final: ModuleNominalBindingSnapshot) -> ModuleNominalBindingWitness | None:
        for snapshot in (declaration, final):
            if (binding := snapshot.binding_for(name)) is not None: return ModuleNominalBindingWitness(binding.qualified_name, name)
        return ModuleNominalBindingWitness(f'{builtins.__name__}.{name}', name) if declaration.resolves_unshadowed_builtin(name) else ModuleNominalBindingWitness(f'{self.module_name}.{name}', name) if name in declaration.unresolved_bound_names or name in final.unresolved_bound_names else None
    def digest_scope_key(self, names):
        return (self.module_name, _binding_snapshot_slice_key(self.declaration, names), _binding_snapshot_slice_key(self.final, names), None if self.star_blind_declaration is None else _binding_snapshot_slice_key(self.star_blind_declaration, names), None if self.star_blind_final is None else _binding_snapshot_slice_key(self.star_blind_final, names))

def reads_class_cell_or_private_name(statement: ast.stmt) -> bool:
    stack: list[ast.AST] = [statement]
    while stack:
        if isinstance((node := stack.pop()), ast.Name):
            if node.id == '__class__' or _is_private_name(node.id): return True
        elif isinstance(node, ast.Attribute):
            if _is_private_name(node.attr): return True
        elif isinstance(node, ast.Call):
            if not node.args and (not node.keywords) and isinstance(node.func, ast.Name) and (node.func.id == 'super'): return True
        elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            if _is_private_name(node.name): return True
        elif isinstance(node, ast.arg) and _is_private_name(node.arg): return True
        for field_name in node._fields:
            if isinstance((child := getattr(node, field_name, None)), ast.AST): stack.append(child)
            elif isinstance(child, list): stack.extend((item for item in child if isinstance(item, ast.AST)))
    return False

def _is_private_name(name: str) -> bool: return name.startswith('__') and (not name.endswith('__'))
PER_CLASS_NAMES = frozenset(('__slots__',))

"""Names class creation reads from the class's own body, never through its
bases: `__slots__` restated in a subclass is not a copy, since without it the
subclass's instances get a `__dict__`, and one in a base is no declaration the
subclass shares."""

@dataclass(frozen=True)
class ClassBodyNormalForm:
    kind: ClassBodyDeclarationKind
    name: str
    line: int
    syntax: str
    global_bindings: tuple[ModuleNominalBindingWitness, ...]
    class_scope_names: tuple[str, ...]
    deferred_names: tuple[StarDeferredName, ...]
    unresolved_names: tuple[str, ...]
    field_declaration: CompactFieldFact = NoFieldFact()
    reads_its_class: bool = False
    "It reads the class it sits in: a zero-argument `super()` or `__class__`\n    (the class cell), a private name the class's name mangles, or a free name\n    the class body binds. Equality ignores it; whether a copy in a subclass\n    restates the definition it would inherit does not."
    @property
    def is_resolved(self) -> bool: return not self.unresolved_names and (not self.deferred_names)
    @cached_property
    def digest(self) -> str: return hashlib.blake2s(repr((self.kind.value, self.name, self.syntax, tuple(((binding.qualified_name, binding.root_name) for binding in self.global_bindings)), self.class_scope_names)).encode('utf-8'), digest_size=16).hexdigest()
    @cached_property
    def syntax_digest(self) -> str: return hashlib.blake2s(repr((self.kind.value, self.name, self.syntax, self.class_scope_names)).encode('utf-8'), digest_size=16).hexdigest()
    def compact(self) -> ClassBodyDeclarationDigest: return ClassBodyDeclarationDigest(self.kind, self.name, self.line, self.syntax_digest, tuple(((binding.root_name, binding.qualified_name) for binding in self.global_bindings)), self.deferred_names, self.unresolved_names, self.field_declaration, self.reads_its_class)
    @classmethod
    def of_class(cls, node: ast.ClassDef, scope: ClassBodyModuleScope) -> tuple[ClassBodyNormalForm, ...]:
        class_bound_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(node.body)
        declarations: list[ClassBodyNormalForm] = []
        for statement in node.body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)): declarations.append(cls.of_method(statement, scope, class_bound_names))
            elif isinstance(statement, (ast.AnnAssign, ast.Assign)): declarations.extend(cls.of_assignment(statement, scope, class_bound_names))
        return tuple((declaration for declaration in declarations if declaration.name not in PER_CLASS_NAMES))
    @classmethod
    def _is_noop_stub_method(cls, normalized: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
        return False if any((_terminal_reference_name(decorator) == 'abstractmethod' for decorator in normalized.decorator_list)) else all((isinstance(stmt, ast.Pass) or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and (stmt.value.value is Ellipsis)) or (isinstance(stmt, ast.Return) and all((_is_none_constant_node(optional_value) for optional_value in optional_values(stmt)))) for stmt in normalized.body))
    @classmethod
    def of_method(cls, method: ast.FunctionDef | ast.AsyncFunctionDef, scope: ClassBodyModuleScope, class_bound_names: frozenset[str]=frozenset()) -> ClassBodyNormalForm:
        return cls._of_statement(ClassBodyDeclarationKind.NOOP_METHOD if cls._is_noop_stub_method((normalized := cls._normalized_method(method))) else ClassBodyDeclarationKind.METHOD, method.name, method, normalized, scope, class_bound_names)
    @classmethod
    def of_assignment(cls, statement: ast.AnnAssign | ast.Assign, scope: ClassBodyModuleScope, class_bound_names: frozenset[str]) -> tuple[ClassBodyNormalForm, ...]:
        if isinstance(statement, ast.AnnAssign):
            if not isinstance(statement.target, ast.Name): return ()
            bound_others = class_bound_names - {statement.target.id}
            if (semantic_role := CompactDataclassFieldRole.for_qualified_annotation(_class_scope_qualified_import_name(scope.declaration, {}, statement.annotation, bound_others) or _class_scope_qualified_import_name(scope.final, {}, statement.annotation, bound_others))) is not None and semantic_role.is_keyword_only_sentinel:
                return ()
            return (cls.of_called_field(statement, statement.value, scope, class_bound_names),) if isinstance(statement.value, ast.Call) else (replace(cls._of_statement(StatementValue.of(statement).answer(AnnotatedDeclarationKind()), statement.target.id, statement, statement, scope, class_bound_names - {statement.target.id}), field_declaration=StatementValue.of(statement).answer(AnnotatedFieldFact())),)
        return tuple((cls._of_statement(ClassBodyDeclarationKind.VALUE, name, statement, statement, scope, class_bound_names - {name}) for name in tuple((target.id for target in statement.targets if isinstance(target, ast.Name)))))
    @classmethod
    def of_called_field(cls, statement: ast.AnnAssign, call: ast.Call, scope: ClassBodyModuleScope, class_bound_names: frozenset[str]) -> ClassBodyNormalForm:
        name = cast(ast.Name, statement.target).id
        bound_names = class_bound_names - {name}
        bare_statement = ast.copy_location(ast.AnnAssign(target=statement.target, annotation=statement.annotation, value=None, simple=statement.simple), statement)
        parts = ExpressionReference.decoded(call.func).attribute_chain
        witness = None if parts is None or parts[0] in bound_names else scope.witness_for(parts[0])
        declaration = cls._of_statement(ClassBodyDeclarationKind.DEFAULTED_FIELD, name, statement, statement, scope, bound_names)
        return declaration if witness is None else replace(declaration, field_declaration=CompactCalledFieldFact(CompactFieldDeclarationCall.of_call('.'.join((witness.qualified_name, *cast(tuple[str, ...], parts)[1:])), call), cls._of_statement(ClassBodyDeclarationKind.FIELD, name, bare_statement, bare_statement, scope, bound_names).compact()))
    @classmethod
    def _of_statement(cls, kind: ClassBodyDeclarationKind, name: str, statement: ast.stmt, normalized: ast.stmt, scope: ClassBodyModuleScope, class_bound_names: frozenset[str]) -> ClassBodyNormalForm:
        free_names = ModuleLexicalDependencyProjection.external_name_ids_for_statement(normalized)
        global_bindings: list[ModuleNominalBindingWitness] = []
        class_scope_names: list[str] = []
        deferred_names: list[StarDeferredName] = []
        unresolved_names: list[str] = []
        for free_name in free_names:
            if free_name in class_bound_names:
                class_scope_names.append(free_name)
                if not kind.is_method: continue
            if (witness := scope.witness_for(free_name)) is not None: global_bindings.append(witness)
            else:
                if free_name in class_bound_names: continue
                if (deferred := scope.deferred_for(free_name)) is not None: deferred_names.append(deferred)
                else: unresolved_names.append(free_name)
        syntax = fast_ast_dump(normalized)
        return cls(kind=kind, name=name, line=statement.lineno, syntax=syntax, global_bindings=tuple(global_bindings), class_scope_names=tuple(class_scope_names), deferred_names=tuple(deferred_names), unresolved_names=tuple(unresolved_names), reads_its_class=bool(class_scope_names) or (('__' in syntax or 'super' in syntax) and reads_class_cell_or_private_name(statement)))
    _ANNOTATION_INDEPENDENT_METHOD_DECORATORS = frozenset({'property', 'cached_property', 'classmethod', 'staticmethod', 'override', 'final'})
    @classmethod
    def _is_annotation_independent_method_decorator(cls, decorator: ast.expr) -> bool: return isinstance(decorator, (ast.Name, ast.Attribute)) and _terminal_reference_name(decorator) in cls._ANNOTATION_INDEPENDENT_METHOD_DECORATORS
    @classmethod
    def _strip_method_header_annotations(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.FunctionDef | ast.AsyncFunctionDef:
        if not all((cls._is_annotation_independent_method_decorator(decorator) for decorator in method.decorator_list)): return method
        args = copy.copy(method.args)
        args.posonlyargs = [replace_arg for arg in args.posonlyargs for replace_arg in (copy.copy(arg),)]
        args.args = [copy.copy(arg) for arg in args.args]
        args.kwonlyargs = [copy.copy(arg) for arg in args.kwonlyargs]
        for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs): arg.annotation = None
        for var_arg in variadic_parameters(args):
            stripped = copy.copy(var_arg)
            stripped.annotation = None
            if var_arg is args.vararg: args.vararg = stripped
            else: args.kwarg = stripped
        method.args = args
        method.returns = None
        return method
    @classmethod
    def _normalized_method(cls, method: ast.FunctionDef | ast.AsyncFunctionDef) -> ast.FunctionDef | ast.AsyncFunctionDef:
        normalized = cls._strip_method_header_annotations(copy.copy(method))
        if not (trimmed := _trim_leading_docstring(list(method.body))) or (len(trimmed) == 1 and isinstance(trimmed[0], ast.Expr) and isinstance(trimmed[0].value, ast.Constant) and (trimmed[0].value.value is Ellipsis)):
            trimmed = [ast.Pass()]
        normalized.body = trimmed
        if (receiver_name := (positional[0].arg if (positional := (*normalized.args.posonlyargs, *normalized.args.args)) else None)) is None or len(normalized.body) != 2: return normalized
        alias_declaration, remaining_statement = normalized.body
        if not (isinstance(alias_declaration, ast.AnnAssign) and alias_declaration.simple == 1 and isinstance(alias_declaration.target, ast.Name) and isinstance(alias_declaration.value, ast.Name) and (alias_declaration.value.id == receiver_name) and (alias_declaration.target.id != receiver_name)):
            return normalized
        alias_name = alias_declaration.target.id
        if not (alias_references := tuple((node for node in ast.walk(remaining_statement) if isinstance(node, ast.Name) and node.id == alias_name))) or any((not isinstance(reference.ctx, ast.Load) for reference in alias_references)):
            return normalized
        normalized.body = [_ReceiverAliasSubstitution(alias_name, receiver_name).visit(copy.deepcopy(remaining_statement))]
        return ast.fix_missing_locations(normalized)

NamedImportModuleBindingProjection = declare_record('NamedImportModuleBindingProjection', _bases=(ModuleNominalBindingView,), namespace={'unshadowed_builtin_witness': lambda self, module, name, *, line, preceding_class_bound_names: ModuleNominalBindingWitness(f'builtins.{name}', name) if ModuleNominalBindingAuthority(module).snapshot_before(line, policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION).resolves_unshadowed_builtin(name, preceding_class_bound_names=preceding_class_bound_names) else None, 'reference_witness_at': lambda self, module, reference, *, line: None if (root_name := nominal_reference_root_name(reference)) is None else None if (qualified_name := ModuleNominalBindingAuthority(module).qualified_name_at(reference, line=line, policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION)) is None else ModuleNominalBindingWitness(qualified_name, root_name)})

def _direct_binding_target_names(target: ast.AST) -> tuple[str, ...]:
    return (target.id,) if isinstance(target, ast.Name) else _direct_binding_target_names(target.value) if isinstance(target, ast.Starred) else tuple((name for element in target.elts for name in _direct_binding_target_names(element))) if isinstance(target, ast.Tuple | ast.List) else ()

def _direct_statement_bound_names(statement: ast.stmt) -> frozenset[str]:
    return frozenset((statement.name,)) if isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) else frozenset(ImportBoundNameProjection(statement).names()) if isinstance(statement, ast.Import | ast.ImportFrom) else frozenset((name for target in statement.targets for name in _direct_binding_target_names(target))) if isinstance(statement, ast.Assign) else frozenset(_direct_binding_target_names(statement.target)) if isinstance(statement, ast.AnnAssign | ast.AugAssign) else frozenset((name for target in statement.targets for name in _direct_binding_target_names(target))) if isinstance(statement, ast.Delete) else LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement,))

def _module_nominal_binding_snapshots(authority: ModuleNominalBindingAuthority, lines: tuple[int, ...], *, include_final: bool, policy: ModuleNominalBindingSnapshotPolicy=ModuleNominalBindingSnapshotPolicy.EXACT, star_import_excluded_names: frozenset[str]=frozenset()) -> dict[int | None, ModuleNominalBindingSnapshot]:
    parsed_module = authority.parsed_module
    bindings: dict[str, CompactNominalBinding] = {}
    unresolved_bound_names: set[str] = set()
    star_import_ambiguity = False
    annotation_mode = ModuleAnnotationEvaluationMode.from_module(parsed_module.module)
    statements = iter(parsed_module.module.body)
    statement = next(statements, None)
    snapshots: dict[int | None, ModuleNominalBindingSnapshot] = {}
    def snapshot() -> ModuleNominalBindingSnapshot: return ModuleNominalBindingSnapshot(bindings_by_name=dict(bindings), annotation_mode=annotation_mode, unresolved_bound_names=frozenset(unresolved_bound_names), star_import_ambiguity=star_import_ambiguity, star_import_excluded_names=star_import_excluded_names)
    def apply(current: ast.stmt) -> None:
        nonlocal star_import_ambiguity
        if policy.invalidates_on_star_import and isinstance(current, ast.ImportFrom) and any((alias.name == '*' for alias in current.names)):
            for binding_name in tuple(bindings):
                if binding_name not in star_import_excluded_names:
                    del bindings[binding_name]
            unresolved_bound_names.intersection_update(star_import_excluded_names)
            star_import_ambiguity = True
            return
        direct_bindings = authority._direct_nominal_bindings(current, bindings, parsed_module.module_path_identity, authority.declared_assignment_authority_names)
        bound_names = _direct_statement_bound_names(current)
        deleted_names = bound_names if isinstance(current, ast.Delete) else frozenset()
        for bound_name in bound_names:
            bindings.pop(bound_name, None)
            if bound_name in deleted_names: unresolved_bound_names.discard(bound_name)
            elif bound_name not in direct_bindings: unresolved_bound_names.add(bound_name)
        for bound_name in direct_bindings: unresolved_bound_names.discard(bound_name)
        bindings.update(direct_bindings)
    for requested_line in sorted(frozenset(lines)):
        while statement is not None and statement.lineno < requested_line:
            apply(statement)
            statement = next(statements, None)
        snapshots[requested_line] = snapshot()
    if include_final:
        while statement is not None:
            apply(statement)
            statement = next(statements, None)
        snapshots[None] = snapshot()
    return snapshots

@dataclass(frozen=True)
class ModuleBasesStores(ParsedModuleFact):
    lines: tuple[int, ...]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        if '__bases__' not in parsed_module.source: return cls(())
        found = []
        for node in ast.walk(parsed_module.module):
            match node:
                case ast.Attribute(attr='__bases__', ctx=ast.Store() | ast.Del()): found.append(node.lineno)
                case ast.Call(func=ast.Name(id='setattr' | 'delattr'), args=[_, ast.Constant(value='__bases__'), *_]): found.append(node.lineno)
        return cls(tuple(found))

@dataclass(frozen=True)
class ModuleNominalBindingTimeline(ParsedModuleFact):
    prefix_max_lines: tuple[int, ...]
    snapshots: tuple[ModuleNominalBindingSnapshot, ...]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self: return cls.from_syntax(parsed_module.module, parsed_module.module_path_identity)
    @classmethod
    def from_syntax(cls, module: ast.Module, namespace: PythonImportNamespace) -> Self:
        bindings: dict[str, CompactNominalBinding] = {}
        unresolved_bound_names: set[str] = set()
        star_import_ambiguity = False
        annotation_mode = ModuleAnnotationEvaluationMode.from_module(module)
        initial = ModuleNominalBindingSnapshot(bindings_by_name={}, annotation_mode=annotation_mode, unresolved_bound_names=frozenset(), star_import_ambiguity=False, star_import_excluded_names=frozenset())
        prefix_max_lines: list[int] = []
        snapshots: list[ModuleNominalBindingSnapshot] = [initial]
        current_snapshot = initial
        running_max = -1
        for statement in module.body:
            if (line := statement.lineno) > running_max: running_max = line
            prefix_max_lines.append(running_max)
            changed = False
            if isinstance(statement, ast.ImportFrom) and any((alias.name == '*' for alias in statement.names)):
                bindings.clear()
                unresolved_bound_names.clear()
                star_import_ambiguity = True
                changed = True
            else:
                direct_bindings = ModuleNominalBindingAuthority._direct_nominal_bindings(statement, bindings, namespace)
                if (bound_names := _direct_statement_bound_names(statement)) or direct_bindings:
                    deleted_names = bound_names if isinstance(statement, ast.Delete) else frozenset()
                    for bound_name in bound_names:
                        if bindings.pop(bound_name, None) is not None: changed = True
                        if bound_name in deleted_names:
                            if bound_name in unresolved_bound_names:
                                unresolved_bound_names.discard(bound_name)
                                changed = True
                        elif bound_name not in direct_bindings and bound_name not in unresolved_bound_names:
                            unresolved_bound_names.add(bound_name)
                            changed = True
                    for bound_name, binding in direct_bindings.items():
                        if bound_name in unresolved_bound_names:
                            unresolved_bound_names.discard(bound_name)
                            changed = True
                        if bindings.get(bound_name) != binding:
                            bindings[bound_name] = binding
                            changed = True
            if changed:
                current_snapshot = ModuleNominalBindingSnapshot(bindings_by_name=dict(bindings), annotation_mode=annotation_mode, unresolved_bound_names=frozenset(unresolved_bound_names), star_import_ambiguity=star_import_ambiguity, star_import_excluded_names=frozenset())
            snapshots.append(current_snapshot)
        return cls(tuple(prefix_max_lines), tuple(snapshots))
    @property
    def final_snapshot(self) -> ModuleNominalBindingSnapshot: return self.snapshots[-1]
    def snapshot_before_line(self, line: int) -> ModuleNominalBindingSnapshot: return self.snapshots[bisect_left(self.prefix_max_lines, line)]

ClassLineBindingSnapshots = declare_record('ClassLineBindingSnapshots', [('snapshots', 'dict[int | None, ModuleNominalBindingSnapshot]')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(ModuleNominalBindingAuthority(parsed_module).snapshots_before((*(node.lineno for _qualname, node in iter_class_definitions(list(parsed_module.module.body))), None))))})

ModuleImportBindings = declare_record('ModuleImportBindings', [('bindings', 'dict[str, CompactNominalBinding]')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls({local_name: binding for local_name, binding in ModuleNominalBindingAuthority(parsed_module).snapshots_before((None,), policy=ModuleNominalBindingSnapshotPolicy.NAMED_IMPORT_PROJECTION)[None].bindings_by_name.items() if binding.kind.projects_as_import_alias}))})

def module_import_aliases(parsed_module: ParsedModule) -> dict[str, str]: return {local_name: binding.qualified_name for local_name, binding in parsed_module.fact(ModuleImportBindings).bindings.items()}

def _module_type_checking_import_aliases(parsed_module: ParsedModule) -> dict[str, str]:
    runtime_aliases = module_import_aliases(parsed_module)
    aliases: dict[str, str] = {}
    for statement in ModuleImportScope.TYPE_CHECKING.import_statements(parsed_module.module):
        match statement:
            case ast.Import(names=names):
                for alias in names:
                    local_name = alias.asname or alias.name.partition('.')[0]
                    target = alias.name if alias.asname else local_name
                    if local_name not in runtime_aliases: aliases[local_name] = target
            case ast.ImportFrom(module=module, level=level, names=names):
                if (resolved := parsed_module.module_path_identity.resolve_import_from_module(imported_module=module, level=level)) is None: continue
                for alias in names:
                    if alias.name != '*' and (local_name := (alias.asname or alias.name)) not in runtime_aliases: aliases[local_name] = f'{resolved}.{alias.name}'
    return aliases

def module_import_names(parsed_module: ParsedModule) -> frozenset[str]: return frozenset((local_name for local_name, binding in parsed_module.fact(ModuleImportBindings).bindings.items() if binding.kind.binds_module))

@dataclass(frozen=True)
class _ModuleStarImportOrigins(ParsedModuleFact):
    origins: tuple[CompactModuleStarImportOrigin, ...]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        if '*' not in parsed_module.source: return cls(())
        origins: list[CompactModuleStarImportOrigin] = []
        class ModuleScopeStarImportCollector(ast.NodeVisitor):
            def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
                if any((alias.name == '*' for alias in node.names)):
                    origins.append(CompactModuleStarImportOrigin.resolved_as(parsed_module.module_path_identity.resolve_import_from_module(imported_module=node.module, level=node.level)))
            def visit_FunctionDef(self, node: ast.FunctionDef) -> None: return
            visit_AsyncFunctionDef = visit_FunctionDef
            def visit_ClassDef(self, node: ast.ClassDef) -> None: return
            def visit_Lambda(self, node: ast.Lambda) -> None: return
        ModuleScopeStarImportCollector().visit(parsed_module.module)
        return cls(tuple(origins))

def module_star_import_origins(parsed_module: ParsedModule) -> tuple[CompactModuleStarImportOrigin, ...]: return parsed_module.fact(_ModuleStarImportOrigins).origins
CompactClassProjectionDemand = declare_record('CompactClassProjectionDemand', [('class_method_names', 'frozenset[str]'), ('include_autoregister_references', 'bool', True), ('header_core_only', 'bool', False)], _bases=(CollectedFamilyDemand,), namespace={'with_header_core_only': lambda self: replace(self, header_core_only=True)})
HEADER_CORE_DEMAND = CompactClassProjectionDemand(frozenset(), header_core_only=True)
"""The view `ModuleClassHeaderCore` holds: namespace and class headers only."""

def _native_definition_child(node: Node, definition_type: str) -> Node | None: return node if (node_type := node.type) == definition_type else None if node_type != 'decorated_definition' else next((child for child in node.named_children if child.type == definition_type), None)

def _native_sparse_class_header(syntax_index: NativePythonSyntaxIndex, node: object) -> ast.ClassDef:
    class_node = copy.deepcopy(syntax_index.class_header_for(node))
    body_node = node.child_by_field_name('body')
    body: list[ast.stmt] = []
    if body_node is not None:
        for child in body_node.named_children:
            if (nested := _native_definition_child(child, 'class_definition')) is not None:
                body.append(_native_sparse_class_header(syntax_index, nested))
                continue
            if _native_definition_child(child, 'function_definition') is not None or child.type != 'expression_statement': continue
    if body: class_node.body = body
    return class_node

def _native_class_header_module(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex) -> ParsedModule | None:
    if not syntax_index.is_complete: return None
    public_export_name = PYTHON_PUBLIC_EXPORT_ASSIGNMENT.encode('utf-8')
    has_public_export_syntax = any((syntax_index.source_for(node) == public_export_name for node in syntax_index.captures('(identifier) @identifier').get('identifier', ())))
    has_star_import = any((isinstance((statement := syntax_index.statement_for(node)), ast.ImportFrom) and any((alias.name == '*' for alias in statement.names)) for node in syntax_index.captures('(import_from_statement) @statement').get('statement', ())))
    if has_public_export_syntax or has_star_import or any((token in source_module.source for token in ('make_dataclass', 'new_class', 'declare_', 'type('))): return source_module.parse()
    body: list[ast.stmt] = []
    for child in syntax_index.tree.root_node.named_children:
        if (class_node := _native_definition_child(child, 'class_definition')) is not None: body.append(_native_sparse_class_header(syntax_index, class_node))
        elif child.type in {'future_import_statement', 'import_statement', 'import_from_statement'}: body.append(copy.deepcopy(syntax_index.statement_for(child)))
    return source_module.parsed_module(ast.Module(body=body, type_ignores=[]))

def _collect_demanded_class_projection_from_source(source_module: SourceModule, syntax_index: NativePythonSyntaxIndex, demand: object) -> list[object] | None:
    if not isinstance(demand, CompactClassProjectionDemand): raise TypeError('class projection demand has the wrong authority type')
    return None if not demand.header_core_only else None if (parsed_module := _native_class_header_module(source_module, syntax_index)) is None else CompactModuleClassProjectionFamily._collect_header_core(parsed_module)

def _compact_base_references(node: ast.ClassDef, module_binding_snapshot: ModuleNominalBindingSnapshot) -> tuple[CompactNominalReference, ...]: return tuple((module_binding_snapshot.reference_for(parts) for _base, parts in referenced_bases(node)))

_EMPTY_STR_MAPPING: Mapping[str, str] = MappingProxyType({})

def _compact_class_binding_facets(node: ast.ClassDef, module_binding_snapshot: ModuleNominalBindingSnapshot, module_name: str, qualname: str, *, include_body_facets: bool, type_checking_import_aliases: Mapping[str, str]=_EMPTY_STR_MAPPING, module_type_variable_names: frozenset[str]=frozenset(), module_literal_constants: frozenset[str]=frozenset()) -> CompactClassBindingFacets:
    if include_body_facets:
        try:
            enum_declaration: PythonEnumDeclarationFacet = PYTHON_ENUM_BASE_AUTHORITY.declaration_from_node(node, identity=f'{module_name}.{qualname}', qualified_reference=lambda reference, shadowed_names: _class_scope_qualified_import_name(module_binding_snapshot, {}, reference, shadowed_names))
        except ValueError: enum_declaration = NoEnumDeclaration()
    else: enum_declaration = NoEnumDeclaration()
    base_references = _compact_base_references(node, module_binding_snapshot)
    return CompactClassBindingFacets(base_references=base_references, base_references_are_complete=len(base_references) == len(node.bases), class_decorators_are_promotion_safe=all((ClassMethodPromotionSafeDecorator.for_qualified_name(_class_scope_qualified_import_name(module_binding_snapshot, {}, decorator.func if isinstance(decorator, ast.Call) else decorator, frozenset())) is not None for decorator in node.decorator_list)), dataclass_declaration=_dataclass_declaration(module_binding_snapshot, module_name, qualname, node, type_checking_import_aliases=type_checking_import_aliases, module_type_variable_names=module_type_variable_names, module_literal_constants=module_literal_constants) if include_body_facets else NoDataclassDeclaration(), enum_declaration=enum_declaration)

_CLASS_BODY_IDENT_RE = re.compile('[A-Za-z_][A-Za-z0-9_]*')

@ScanCache.cached
def _cached_class_body_digests() -> dict[tuple[str, str, tuple[object, ...]], tuple[int, tuple[ClassBodyDeclarationDigest, ...]]]: return {}

@ScanCache.cached
def _base_modules_for_class_digests() -> dict[str, ParsedModule]: return {}

@ScanCache.cached
def _seeded_class_digest_paths() -> set[str]: return set()

def register_base_modules_for_class_digests(modules: Iterable[ParsedModule]) -> None:
    if ScanCache.active() is None or (registry := _base_modules_for_class_digests()): return
    for module in modules: registry[module.file_path] = module

def _seed_class_body_digests_from_baseline(file_path: str, cache: dict[tuple[str, str, tuple[object, ...]], tuple[int, tuple[ClassBodyDeclarationDigest, ...]]]) -> None:
    if file_path in (seeded := _seeded_class_digest_paths()): return
    seeded.add(file_path)
    if (base_module := _base_modules_for_class_digests().get(file_path)) is None or not base_module.has_family_batch(CompactModuleClassProjectionFamily) or (not (items := base_module.family_batch(CompactModuleClassProjectionFamily).items)) or (not (base_proj := items[0]).classes):
        return
    source_lines = base_module.source_segments.lines
    spans = tuple(((cls_rec, span) for cls_rec in base_proj.classes if (span := cls_rec.line_span()) is not None))
    if not spans: return
    scopes = ClassBodyModuleScope.for_lines(base_module, tuple((start for _cls_rec, (start, _end) in spans)))
    for cls_rec, (start_line, end_line) in spans:
        if (scope := scopes.get(start_line)) is None: continue
        class_src = ''.join(source_lines[start_line - 1:end_line])
        cache.setdefault((scope.module_name, class_src, scope.digest_scope_key(tuple(sorted(set(_CLASS_BODY_IDENT_RE.findall(class_src)))))), (cls_rec.line, cls_rec.body_declarations))

def _binding_snapshot_slice_key(snapshot: ModuleNominalBindingSnapshot, names: tuple[str, ...]) -> tuple[object, ...]:
    bindings = snapshot.bindings_by_name
    unresolved = snapshot.unresolved_bound_names
    return (tuple(((name, bindings[name].qualified_name) for name in names if name in bindings)), tuple((name for name in names if name in unresolved)), snapshot.annotation_mode, snapshot.star_import_ambiguity, snapshot.star_import_excluded_names)

def _cached_class_body_digests_for_node(source_lines: tuple[str, ...], node: ast.ClassDef, scope: ClassBodyModuleScope, cache: dict[tuple[str, str, tuple[object, ...]], tuple[int, tuple[ClassBodyDeclarationDigest, ...]]]) -> tuple[ClassBodyDeclarationDigest, ...]:
    for end_line in end_line_numbers(node):
        if (cached := cache.get((key := (scope.module_name, (class_src := ''.join(source_lines[node.lineno - 1:end_line])), scope.digest_scope_key(tuple(sorted(set(_CLASS_BODY_IDENT_RE.findall(class_src))))))))) is not None:
            cached_lineno, cached_digests = cached
            return cached_digests if (delta := (node.lineno - cached_lineno)) == 0 else tuple((digest._replace(line=digest.line + delta) for digest in cached_digests))
        digests = tuple((declaration.compact() for declaration in ClassBodyNormalForm.of_class(node, scope)))
        cache[key] = (node.lineno, digests)
        return digests
    return tuple((declaration.compact() for declaration in ClassBodyNormalForm.of_class(node, scope)))

def _compact_indexed_classes(parsed_module: ParsedModule, indexed_class_nodes: tuple[tuple[str, ast.ClassDef], ...], binding_snapshots: Mapping[int | None, ModuleNominalBindingSnapshot], *, include_body_facets: bool) -> tuple[CompactIndexedClass, ...]:
    file_path = parsed_module.file_path
    source_lines = parsed_module.source_segments.lines
    if (body_cache := (_cached_class_body_digests() if include_body_facets and ScanCache.active() is not None else None)) is not None: _seed_class_body_digests_from_baseline(file_path, body_cache)
    star_snapshots = _module_nominal_binding_snapshots(ModuleNominalBindingAuthority(parsed_module), tuple((node.lineno for _qualname, node in indexed_class_nodes)), include_final=False, star_import_excluded_names=_class_nominal_reference_root_names(parsed_module)) if module_star_import_origins(parsed_module) else None
    type_checking_aliases = _module_type_checking_import_aliases(parsed_module) if include_body_facets else {}
    module_type_vars = frozenset(_module_type_variable_names(parsed_module)) | frozenset((alias_name for alias_name, alias_rhs in _module_type_aliases(parsed_module) if not any((marker in alias_rhs for marker in ('ClassVar', 'InitVar', 'KW_ONLY'))))) if include_body_facets else frozenset()
    module_literal_names = (parsed_module.fact(_ModuleFieldDeclarationConstantsFact).literal_names if binding_snapshots[None] is parsed_module.fact(ClassLineBindingSnapshots).snapshots[None] else _collect_module_field_declaration_constants(parsed_module, binding_snapshots[None])[1]) if include_body_facets else frozenset()
    body_scopes = ClassBodyModuleScope.for_lines(parsed_module, (node.lineno for _qualname, node in indexed_class_nodes)) if include_body_facets else {}
    return tuple((CompactIndexedClass(symbol=f'{parsed_module.module_name}.{qualname}', module_name=parsed_module.module_name, qualname=qualname, simple_name=qualname.rsplit('.', 1)[-1], file_path=file_path, line=node.lineno, declared_base_names=tuple((declared_name for base in node.bases if (declared_name := ClassSymbolResolutionAuthority.declared_base_name(base)) is not None)), base_references=binding_facets.base_references, mro_bases_are_static=all((isinstance(base, ast.Name | ast.Attribute) for base in node.bases)), mro_bases_are_named_or_subscripted=all((isinstance(base, ast.Name | ast.Attribute) or (isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name | ast.Attribute)) for base in node.bases)), subscripted_base_positions=tuple((pos for pos, base in enumerate(node.bases) if isinstance(base, ast.Subscript) and isinstance(base.value, ast.Name | ast.Attribute))), direct_base_count=sum((ClassSymbolResolutionAuthority.establishes_nominal_family(declared_base_name) for base in node.bases if (declared_base_name := ClassSymbolResolutionAuthority.declared_base_name(base)) is not None)), base_references_are_complete=binding_facets.base_references_are_complete, product_base_bindings_are_exact=binding_facets.product_base_bindings_are_exact, direct_member_declarations=_compact_class_member_declarations(node), metaclass_names=tuple((terminal_name for keyword in node.keywords if keyword.arg == 'metaclass' if (terminal_name := _terminal_reference_name(keyword.value)) is not None)), class_keyword_names=tuple((keyword.spelled_name for keyword in CallKeywords.of(node.keywords).entries)), class_decorators_are_promotion_safe=binding_facets.class_decorators_are_promotion_safe, class_header_is_reconstructible=ClassHeaderSourceSpan(node, parsed_module.source_segments.lines).is_reconstructible, base_key_type_names=_compact_base_key_type_names(node), base_argument_sources=_compact_base_argument_sources(node), type_parameter_names=TYPE_PARAMETERS.names(node), is_final=binding_snapshots[node.lineno].decorated_by(node, (FINAL_DECORATOR,)), end_line=node.end_lineno, method_names=tuple((statement.name for statement in FunctionDefinition.within(node.body))), callable_member_declarations=_compact_callable_member_declarations(node, binding_snapshots[node.lineno]), init_attribute_annotations=_compact_init_attribute_annotations(node), init_attribute_calls=_compact_init_attribute_calls(node), abstract_method_names=sorted_tuple((statement.name for statement in FunctionDefinition.within(node.body) if binding_snapshots[node.lineno].decorated_by(statement, (ABSTRACT_METHOD_DECORATOR,)))), is_abstract=_is_abstract_class(node, binding_snapshots[node.lineno]), dataclass_declaration=binding_facets.dataclass_declaration, enum_declaration=binding_facets.enum_declaration, registry_facts=ClassRegistryFacts.of_class(node, module_binding_snapshot, parsed_module), is_registration_authority=_is_registration_authority(node), autoregister_registry_key_attr_name=_autoregister_registry_key_attr_name(parsed_module, node), autoregister_registry_projection_names=registry_methods[0], keyed_registry_lookup_method_names=registry_methods[1], keyed_registry_reverse_lookup_method_names=registry_methods[2], predicate_selected_methods=_compact_predicate_selected_methods(node) if include_body_facets else (), body_declarations=(_cached_class_body_digests_for_node(source_lines, node, body_scopes[node.lineno], body_cache) if body_cache is not None else tuple((declaration.compact() for declaration in ClassBodyNormalForm.of_class(node, body_scopes[node.lineno])))) if include_body_facets else (), star_resolution=None if star_snapshots is None else _star_resolved_facets(node, star_snapshots[node.lineno], parsed_module.module_name, qualname, include_body_facets=include_body_facets)) for qualname, node in indexed_class_nodes for module_binding_snapshot in (binding_snapshots[node.lineno],) for binding_facets in (_compact_class_binding_facets(node, module_binding_snapshot, parsed_module.module_name, qualname, include_body_facets=include_body_facets, type_checking_import_aliases=type_checking_aliases, module_type_variable_names=module_type_vars, module_literal_constants=module_literal_names),) for registry_methods in (_registry_method_names(node) if include_body_facets and 'registry' in parsed_module.source else ((), (), ()),)))

def _star_resolved_facets(node: ast.ClassDef, star_snapshot: ModuleNominalBindingSnapshot, module_name: str, qualname: str, *, include_body_facets: bool) -> CompactStarResolvedFacets:
    return CompactStarResolvedFacets(root_names=_class_reference_root_names(node), facets=_compact_class_binding_facets(node, star_snapshot, module_name, qualname, include_body_facets=include_body_facets))

def star_resolved_projections(projections: tuple[ClassProjectionT, ...]) -> tuple[ClassProjectionT, ...]:
    if not any((projection.star_import_origins for projection in projections)): return projections
    exposure = CompactRepositoryPublicExposureIndex(projections)
    result: list[ClassProjectionT] = []
    changed_any = False
    for projection in projections:
        if not projection.star_import_origins:
            result.append(projection)
            continue
        resolved_classes = tuple((indexed_class.resolved_past_star_imports(exposure) for indexed_class in projection.classes))
        if all((resolved is original for resolved, original in zip(resolved_classes, projection.classes))): result.append(projection)
        else:
            changed_any = True
            result.append(replace(projection, classes=resolved_classes))
    return tuple(result) if changed_any else projections

def reexport_resolved_projections(projections: tuple[ClassProjectionT, ...]) -> tuple[ClassProjectionT, ...]:
    if not (import_aliases_by_module_name := {projection.module_name: dict(projection.import_aliases) for projection in projections if projection.import_aliases}): return projections
    followed_cache: dict[str, str] = {}
    result: list[ClassProjectionT] = []
    changed_any = False
    for projection in projections:
        if not projection.classes:
            result.append(projection)
            continue
        resolved_classes = tuple((indexed_class.resolved_past_reexports(import_aliases_by_module_name, followed_cache) for indexed_class in projection.classes))
        if all((resolved is original for resolved, original in zip(resolved_classes, projection.classes))): result.append(projection)
        else:
            changed_any = True
            result.append(replace(projection, classes=resolved_classes))
    return tuple(result) if changed_any else projections

@ScanCache.cached
def _settled_projections_by_raw_ids() -> dict[tuple[int, ...], tuple[tuple[CompactModuleClassHeader, ...], tuple[CompactModuleClassHeader, ...]]]: return {}

def repository_settled_projections(projections: tuple[ClassProjectionT, ...]) -> tuple[ClassProjectionT, ...]:
    if ScanCache.active() is not None:
        if (cached := (cache := _settled_projections_by_raw_ids()).get((key := tuple((id(projection) for projection in projections))))) is not None: return cast(tuple[ClassProjectionT, ...], cached[1])
        settled = field_declaration_settled_projections(reexport_resolved_projections(star_resolved_projections(projections)))
        cache[key] = (projections, settled)
        return settled
    return field_declaration_settled_projections(reexport_resolved_projections(star_resolved_projections(projections)))

@ScanCache.cached
def _interned_settled_projections() -> dict[int, tuple[CompactModuleClassHeader, tuple[CompactDataclassFieldRole, ...], CompactModuleClassHeader]]: return {}

@ScanCache.cached
def _base_field_decl_settlement_slot() -> list[tuple[dict[str, CompactModuleClassHeader], dict[int, CompactModuleClassHeader], FieldDeclarationIndex, frozenset[str], frozenset[str]] | None]: return [None]

def _field_role_class_signature(indexed_class: CompactIndexedClass) -> tuple[object, ...]:
    return (indexed_class.symbol, '__new__' in indexed_class.member_binding_names, '__call__' in indexed_class.member_binding_names, indexed_class.base_references_are_complete, indexed_class.registry_facts.base_references, indexed_class.registry_facts.metaclass_references, indexed_class.direct_enum_member_names, indexed_class.direct_member_declarations)

def _try_incremental_field_declaration_settlement(projections: tuple[ClassProjectionT, ...]) -> tuple[ClassProjectionT, ...] | None:
    if (base_entry := _base_field_decl_settlement_slot()[0]) is None: return None
    base_by_path, settled_by_raw_id, base_index, touched_modules, touched_symbols = base_entry
    if len(projections) != len(base_by_path): return None
    changed: list[tuple[ClassProjectionT, CompactModuleClassHeader]] = []
    for projection in projections:
        if (old_projection := base_by_path.get(projection.file_path)) is None or old_projection.module_name != projection.module_name: return None
        if old_projection is not projection: changed.append((projection, old_projection))
    if not changed:
        result_unchanged: list[ClassProjectionT] = []
        changed_any = False
        for projection in projections:
            if (settled := cast(ClassProjectionT, settled_by_raw_id[id(projection)])) is not projection: changed_any = True
            result_unchanged.append(settled)
        return tuple(result_unchanged) if changed_any else projections
    if len(changed) > 64: return None
    changed_module_names: set[str] = set()
    for projection, old_projection in changed:
        changed_module_names.add(projection.module_name)
        if projection.field_declaration_wrappers != old_projection.field_declaration_wrappers or projection.field_declaration_constants != old_projection.field_declaration_constants or (projection.module_name in touched_modules and projection.import_aliases != old_projection.import_aliases):
            return None
        old_sigs = {c.symbol: _field_role_class_signature(c) for c in old_projection.classes}
        new_sigs = {c.symbol: _field_role_class_signature(c) for c in projection.classes}
        for sym in old_sigs.keys() | new_sigs.keys():
            if old_sigs.get(sym) != new_sigs.get(sym) and sym in touched_symbols: return None
    for projection, _old_projection in changed:
        if projection.has_unsettled_field_declarations:
            for indexed_class in projection.classes:
                for member in indexed_class.dataclass_declaration.fields:
                    if (call := member.declaration_call) is not None and any((call.callee.startswith(f'{mod}.') for mod in changed_module_names)): return None
    result: list[ClassProjectionT] = []
    changed_any = False
    for projection in projections:
        if (cached_settled := settled_by_raw_id.get(id(projection))) is not None:
            if (settled_proj := cast(ClassProjectionT, cached_settled)) is not projection: changed_any = True
            result.append(settled_proj)
            continue
        if not projection.has_unsettled_field_declarations:
            result.append(projection)
            continue
        settled_classes = tuple((indexed_class.with_settled_field_declarations(base_index) for indexed_class in projection.classes))
        if all((settled is original for settled, original in zip(settled_classes, projection.classes))): result.append(projection)
        else:
            changed_any = True
            result.append(replace(projection, classes=settled_classes))
    return tuple(result) if changed_any else projections

def field_declaration_settled_projections(projections: tuple[ClassProjectionT, ...]) -> tuple[ClassProjectionT, ...]:
    if not any((projection.has_unsettled_field_declarations for projection in projections)): return projections
    if ScanCache.active() is not None and (incremental := _try_incremental_field_declaration_settlement(projections)) is not None: return incremental
    index = FieldDeclarationIndex.of_projections(projections)
    cache = _interned_settled_projections() if ScanCache.active() is not None else None
    result: list[ClassProjectionT] = []
    changed_any = False
    for projection in projections:
        if not projection.has_unsettled_field_declarations:
            result.append(projection)
            continue
        if cache is not None:
            roles = tuple((index.field_role(declaration_call) for indexed_class in projection.classes for declaration_call in indexed_class.dataclass_declaration.declaration_calls()))
            if (cached := cache.get(id(projection))) is not None and cached[0] is projection and (cached[1] == roles):
                if (settled_proj := cast(ClassProjectionT, cached[2])) is not projection: changed_any = True
                result.append(settled_proj)
                continue
        settled_classes = tuple((indexed_class.with_settled_field_declarations(index) for indexed_class in projection.classes))
        if all((settled is original for settled, original in zip(settled_classes, projection.classes))): settled_proj = projection
        else:
            changed_any = True
            settled_proj = replace(projection, classes=settled_classes)
        if cache is not None: cache[id(projection)] = (projection, roles, settled_proj)
        result.append(settled_proj)
    settled_tuple = tuple(result) if changed_any else projections
    if ScanCache.active() is not None and (slot := _base_field_decl_settlement_slot())[0] is None:
        queried_callees = {callee for projection in projections if projection.has_unsettled_field_declarations for indexed_class in projection.classes for callee in indexed_class.dataclass_declaration.unsettled_declaration_callees()}
        touched_symbols: set[str] = queried_callees | {sym.rpartition('.')[0] for sym in queried_callees if '.' in sym} | set(index.built) | set(index.kept_metaclasses)
        touched_modules: set[str] = {sym.rpartition('.')[0] for sym in touched_symbols if '.' in sym}
        if 'classes' in index.__dict__:
            touched_modules.update(index.classes.exposure.looked_up_module_names())
            scanned = index.classes.scanned
            for sym in tuple(index.built) + tuple(index.kept_metaclasses):
                if (decl := scanned.get(sym)) is not None:
                    touched_modules.add(decl.module_name)
                    for ref in (*decl.registry_facts.base_references, *decl.registry_facts.metaclass_references):
                        if (qname := ref.settled_qualified_name(index.classes, decl.module_name)) and '.' in qname:
                            touched_symbols.add(qname)
                            touched_modules.add(qname.rpartition('.')[0])
        slot[0] = ({p.file_path: p for p in projections}, {id(raw): settled for raw, settled in zip(projections, settled_tuple)}, index, frozenset(touched_modules), frozenset(touched_symbols))
    return settled_tuple

CompactModuleClassHeaderFamily = declare_member('CompactModuleClassHeaderFamily', (AstFreeCollectedFamily[CompactModuleClassHeader],), item_type=CompactModuleClassHeader, cache_payload_max_bytes=3000000, collect=classmethod(lambda cls, parsed_module: [CompactModuleClassHeader.declared_in(parsed_module, include_body_facets=True)]))

def _collect_demanded_class_projection_from_ast(parsed_module: ParsedModule, demand: object) -> list[object]:
    if not isinstance(demand, CompactClassProjectionDemand): raise TypeError('class projection demand has the wrong authority type')
    return list(CompactModuleClassProjectionFamily._collect_header_core(parsed_module)) if demand.header_core_only else list(CompactModuleClassProjectionFamily._collect(parsed_module, include_autoregister_references=demand.include_autoregister_references, class_method_names=demand.class_method_names))

class CompactModuleClassProjectionFamily(AstFreeCollectedFamily[CompactModuleClassProjection]):
    @classmethod
    def prewarm_full_context_in_focused_scope(cls, full_context_user_count: int) -> bool: return True
    @classmethod
    def stable_cache_digest_for_checkout(cls, items: tuple[CompactModuleClassProjection, ...], relocation: CheckoutRelocation) -> StableCacheDigest:
        return fast_portable_cache_digest(items, relocation, file_path_types=(CompactModuleClassProjection, CompactIndexedClass, CompactClosedAxisBranchFunction, CompactNamedProjectionSurface, CompactSortedKeyCall, LatentRosterObservation))
    'Persist class/import facts needed by the global inheritance graph.'
    item_type = CompactModuleClassProjection
    cache_payload_max_bytes = 3000000
    source_demand_collector = staticmethod(_collect_demanded_class_projection_from_source)
    ast_demand_collector = staticmethod(_collect_demanded_class_projection_from_ast)
    @classmethod
    def _required_module_projection(cls, parsed_module: ParsedModule) -> CompactModuleClassProjection:
        if len((projections := collect_family_items(parsed_module, cls))) != 1: raise ValueError('Compact class projection family must emit one item per module')
        return projections[0]
    @classmethod
    def report_demand(cls, target_items: tuple[object, ...], config: object) -> CompactClassProjectionDemand:
        projections = tuple((item for item in target_items if isinstance(item, cls.item_type)))
        return CompactClassProjectionDemand(class_method_names=frozenset((method.method_name for projection in projections for method in projection.class_methods)), include_autoregister_references=any((projection.named_projection_surfaces or any((bool(indexed_class.registry_facts.metaclass_references) or (indexed_class.declares_keyed_base and 'registry_key_attr' in indexed_class.direct_declared_member_names) for indexed_class in projection.classes)) for projection in projections)))
    @classmethod
    def project_cached_demand(cls, items: tuple[object, ...], demand: object) -> tuple[CompactModuleClassProjection, ...]:
        if not isinstance(demand, CompactClassProjectionDemand): raise TypeError('class projection demand has the wrong authority type')
        projected = tuple((replace(item, class_methods=tuple((method for method in item.class_methods if method.method_name in demand.class_method_names)), autoregister_reference_index=item.autoregister_reference_index if demand.include_autoregister_references else None) for item in items if isinstance(item, cls.item_type)))
        return projected if not demand.header_core_only else tuple((item.header_core() for item in projected))
    @classmethod
    def collect(cls, parsed_module: ParsedModule) -> list[CompactModuleClassProjection]: return cls._collect(parsed_module)
    @classmethod
    @ScanCache.scope()
    def collect_raw_modules(cls, parsed_modules: Iterable[ParsedModule]) -> tuple[CompactModuleClassProjection, ...]:
        modules = tuple(parsed_modules)
        if (uncached := tuple((module for module in modules if module.cached_family_batch(cls) is None))): CollectedFamilyCacheContext.preload_family_batches(uncached, cls)
        return tuple((cls._required_module_projection(module) for module in modules))
    @classmethod
    @ScanCache.scope()
    def collect_modules(cls, parsed_modules: Iterable[ParsedModule]) -> tuple[CompactModuleClassProjection, ...]: return repository_settled_projections(cls.collect_raw_modules(parsed_modules))
    @classmethod
    @ScanCache.scope()
    def collect_raw_overlap_modules(cls, parsed_modules: Iterable[ParsedModule]) -> tuple[CompactModuleClassProjection, ...]:
        modules = tuple(parsed_modules)
        if (uncached := tuple((module for module in modules if module.cached_family_batch(cls) is None and module.existing_fact(ModuleClassOverlapProjection) is None))):
            CollectedFamilyCacheContext.preload_family_batches(uncached, cls)
        return tuple((cls._required_module_projection(module) if module.cached_family_batch(cls) is not None else module.fact(ModuleClassOverlapProjection).projection for module in modules))
    @classmethod
    @ScanCache.scope()
    def collect_overlap_modules(cls, parsed_modules: Iterable[ParsedModule]) -> tuple[CompactModuleClassProjection, ...]: return repository_settled_projections(cls.collect_raw_overlap_modules(parsed_modules))
    @classmethod
    def header_core_projections(cls, parsed_modules: Iterable[ParsedModule]) -> tuple[CompactModuleClassProjection, ...]: return tuple((parsed_module.fact(ModuleClassHeaderCore).projection for parsed_module in parsed_modules))
    @classmethod
    def _collect_header_core(cls, parsed_module: ParsedModule) -> list[CompactModuleClassProjection]: return [CompactModuleClassProjection.declared_in(parsed_module, include_body_facets=False).header_core()]
    @classmethod
    def collect_stub(cls, parsed_module: ParsedModule) -> CompactModuleClassProjection:
        declarations = CompactModuleClassHeader.from_module(parsed_module)
        return CompactModuleClassProjection(module_name=declarations.module_name, file_path=declarations.file_path, import_aliases=declarations.import_aliases, public_export_contract=declarations.public_export_contract, star_import_origins=declarations.star_import_origins, classes=declarations.classes, field_declaration_wrappers=declarations.field_declaration_wrappers, field_declaration_constants=declarations.field_declaration_constants, type_checking_import_aliases=declarations.type_checking_import_aliases, top_level_definitions=tuple(((node.name, node.lineno) for node in parsed_module.module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))), type_variable_names=_module_type_variable_names(parsed_module), type_aliases=_module_type_aliases(parsed_module), annotated_function_returns=tuple((CompactAnnotatedFunctionReturn(node.name, node.lineno, ast.unparse(returns), is_async=isinstance(node, ast.AsyncFunctionDef)) for node in FunctionDefinition.within(parsed_module.module.body) for returns in declared_annotations(node))))
    @classmethod
    def _collect(cls, parsed_module: ParsedModule, *, include_autoregister_references: bool=True, class_method_names: frozenset[str] | None=None) -> list[CompactModuleClassProjection]:
        declarations = CompactModuleClassHeader.from_module(parsed_module)
        syntax_facets = parsed_module.fact(ModuleClassSyntaxFacets if include_autoregister_references else ModuleClassSyntaxFacetsWithoutAutoregister).facets
        class_methods = _compact_class_methods(parsed_module, iter_class_definitions(list(parsed_module.module.body)), parsed_module.fact(ClassLineBindingSnapshots).snapshots, method_names=class_method_names)
        return [CompactModuleClassProjection(**{declaration.name: getattr(declarations, declaration.name) for declaration in dataclass_fields(CompactModuleClassHeader) if declaration.init}, sorted_key_calls=_compact_sorted_key_calls(parsed_module), keyed_table_axes=_compact_keyed_table_axes(parsed_module), closed_axis_branch_functions=syntax_facets.closed_axis_branch_functions, manual_selector_axes=_compact_manual_selector_axes(parsed_module), top_level_definitions=tuple(((node.name, node.lineno) for node in parsed_module.module.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))), type_variable_names=_module_type_variable_names(parsed_module), type_aliases=_module_type_aliases(parsed_module), annotated_function_returns=tuple((CompactAnnotatedFunctionReturn(node.name, node.lineno, ast.unparse(returns), is_async=isinstance(node, ast.AsyncFunctionDef)) for node in FunctionDefinition.within(parsed_module.module.body) for returns in declared_annotations(node))), exact_type_guards=syntax_facets.exact_type_guards, autoregister_reference_index=syntax_facets.autoregister_reference_index, repeated_keyed_family_roots=_compact_repeated_keyed_family_roots(parsed_module, declarations), manual_subclass_roster_roots=_compact_manual_subclass_roster_roots(parsed_module), latent_rosters=LatentRosterObservation.from_module(parsed_module), named_projection_surfaces=_compact_named_projection_surfaces(parsed_module), class_methods=class_methods, class_references=_compact_class_references(parsed_module), field_order_summaries=FunctionOrderSummary.of_syntax_index(parsed_module.module_name, parsed_module.syntax_index, module_import_aliases(parsed_module)) if any((token in parsed_module.source for token in ('fields', 'astuple', 'asdict', '__dataclass_fields__'))) else (), script_scopes=tuple((_compact_script_scope(source) for source in parsed_module.fact(EmbeddedSources).sources)))]

ScanCache.bind_to_families(CompactModuleClassHeader.from_modules, CompactModuleClassProjectionFamily)
ScanCache.bind_to_families(_settled_projections_by_raw_ids, CompactModuleClassProjectionFamily)
ScanCache.bind_to_families(_interned_settled_projections, CompactModuleClassProjectionFamily)
ScanCache.bind_to_families(_base_field_decl_settlement_slot, CompactModuleClassProjectionFamily)

@dataclass(frozen=True)
class ModuleClassOverlapProjection(ParsedModuleFact):
    projection: CompactModuleClassProjection
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        declarations = CompactModuleClassHeader.from_module(parsed_module)
        return cls(CompactModuleClassProjection(**{declaration.name: getattr(declarations, declaration.name) for declaration in dataclass_fields(CompactModuleClassHeader) if declaration.init}, class_references=_compact_class_references(parsed_module), field_order_summaries=FunctionOrderSummary.of_syntax_index(parsed_module.module_name, parsed_module.syntax_index, module_import_aliases(parsed_module)) if any((token in parsed_module.source for token in ('fields', 'astuple', 'asdict', '__dataclass_fields__'))) else (), script_scopes=tuple((_compact_script_scope(source) for source in parsed_module.fact(EmbeddedSources).sources))))

ModuleClassTypingProjection = declare_record('ModuleClassTypingProjection', [('projection', 'CompactModuleClassProjection')], _bases=(ParsedModuleFact,), namespace={'derive': classmethod(lambda cls, parsed_module: cls(CompactModuleClassProjectionFamily.collect_stub(parsed_module)))})
_REGISTRY_PROJECTION_ATTRS = frozenset(('__registry__', '_registry', 'registry'))

def _registry_method_names(
    node: ast.ClassDef,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    projection_names: list[str] = []
    lookup_names: list[str] = []
    reverse_lookup_names: list[str] = []
    ast_type = ast.AST
    list_type = list
    attr_type = ast.Attribute
    for raw_method in FunctionDefinition.within(node.body):
        method = cast(ast.FunctionDef | ast.AsyncFunctionDef, raw_method)
        is_classmethod = _is_classmethod(method)
        has_projection_attr = False
        has_cls_registry = False
        stack: list[ast.AST] = [method]
        stack_pop = stack.pop
        stack_append = stack.append
        while stack:
            subnode = stack_pop()
            sub_type = type(subnode)
            if sub_type is attr_type and subnode.attr in _REGISTRY_PROJECTION_ATTRS:  # type: ignore[attr-defined]
                has_projection_attr = True
                if is_classmethod and RegistryLookupShape.is_cls_registry_attribute(subnode):  # type: ignore[arg-type]
                    has_cls_registry = True
                    break
                if not is_classmethod: break
            node_dict = subnode.__dict__
            for field_name in sub_type._fields:
                child = node_dict.get(field_name)
                if child is None: continue
                child_type = type(child)
                if child_type is list_type:
                    for item in child:
                        if isinstance(item, ast_type): stack_append(item)
                elif isinstance(child, ast_type): stack_append(child)
        if has_projection_attr: projection_names.append(method.name)
        if has_cls_registry:
            lookup_names.append(method.name)
            if any(token in method.name for token in ("class", "type", "reverse")): reverse_lookup_names.append(method.name)
    return (
        tuple(projection_names),
        tuple(lookup_names),
        tuple(reverse_lookup_names),
    )

def _trim_method_docstring(method: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.stmt]: return body[1:] if (body := list(method.body)) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str) else body

def _compact_repeated_keyed_family_roots(parsed_module: ParsedModule, declarations: CompactModuleClassHeader) -> tuple[CompactRepeatedKeyedFamilyRoot, ...]:
    roots: list[CompactRepeatedKeyedFamilyRoot] = []
    classes = {record.qualname: record for record in declarations.classes}
    for node in parsed_module.module.body:
        if not isinstance(node, ast.ClassDef): continue
        assignments = _direct_class_assignments(node)
        registry_key_attr_name = _string_constant(assignments.get('registry_key_attr'))
        registry = assignments.get('_registry')
        if registry_key_attr_name is None or not (isinstance(registry, ast.Dict) and (not registry.keys) and (not registry.values) or (isinstance(registry, ast.Call) and isinstance(registry.func, ast.Name) and (registry.func.id == 'dict'))):
            continue
        lookup_methods = tuple(((method, shape) for method in FunctionDefinition.within(node.body) if _is_classmethod(method) and method.name.startswith('for_') and ((shape := RegistryLookupShape.from_method(method)) is not None)))
        if len(lookup_methods) != 1: continue
        lookup_method, lookup_shape = lookup_methods[0]
        roots.append(CompactRepeatedKeyedFamilyRoot(file_path=parsed_module.file_path, line=node.lineno, class_name=node.name, family_bases=tuple((DeclaredFamilyBase.of(reference) for reference in classes[node.name].base_references)), registry_key_attr_name=registry_key_attr_name, lookup_method_name=lookup_method.name, lookup_style=lookup_shape.style, error_type_name=lookup_shape.error_type_name, abstract_hook_names=tuple((method.name for method in FunctionDefinition.within(node.body) if any((_terminal_reference_name(decorator) == 'abstractmethod' for decorator in method.decorator_list))))))
    return tuple(roots)

def _copied_keyword_fields(call: ast.Call) -> tuple[str, ...]:
    by_root: dict[str, list[str]] = defaultdict(list)
    for keyword in call.keywords:
        value = keyword.value
        for keyword_name in CallKeyword.decoded(keyword).names:
            if isinstance(value, ast.Attribute) and value.attr == keyword_name and isinstance(value.value, ast.Name): by_root[value.value.id].append(keyword_name)
    return max((tuple(sorted(names)) for names in by_root.values()), key=lambda names: (len(names), names), default=())

def _compact_class_references(
    parsed_module: ParsedModule,
) -> tuple[CompactClassReference, ...]:
    syntax_index = parsed_module.syntax_index
    module_bound_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(
        parsed_module.module.body
    )
    import_aliases = module_import_aliases(parsed_module)
    nodes = syntax_index.depth_first_nodes
    parent_indices = syntax_index.parent_indices
    scopes = syntax_index.scopes
    scope_ids = syntax_index.scope_ids
    function_indices = {
        index
        for scope in scopes
        for index in scope.function_node_indices
    }
    locals_by_function_index: dict[int, frozenset[str]] = {}
    classmethod_param_by_func_index: dict[int, str] = {}
    can_have_classmethod = "classmethod" not in module_bound_names
    for function_index in function_indices:
        function = nodes[function_index]
        if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            locals_by_function_index[function_index] = (
                LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(function.body)
                | LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(function)
            )
            if (
                can_have_classmethod
                and isinstance(nodes[parent_indices[function_index]], ast.ClassDef)
                and any(
                    type(decorator) is ast.Name and decorator.id == "classmethod"
                    for decorator in function.decorator_list
                )
            ):
                positional = (*function.args.posonlyargs, *function.args.args)
                if positional: classmethod_param_by_func_index[function_index] = positional[0].arg
    classmethod_param_names = frozenset(classmethod_param_by_func_index.values())
    empty_frozenset: frozenset[str] = frozenset()
    scope_locals = [
        empty_frozenset.union(
            *(locals_by_function_index.get(fi, empty_frozenset) for fi in sc.function_node_indices)
        )
        if sc.function_node_indices
        else empty_frozenset
        for sc in scopes
    ]
    references: dict[
        tuple[str, tuple[str, ...], ClassReferenceRole, tuple[str, ...]],
        tuple[int, int, bool, tuple[str, ...]],
    ] = {}
    def module_level_chain(
        expression: ast.expr, shadowed: frozenset[str]
    ) -> tuple[str, ...]:
        parts = ExpressionReference.decoded(expression).attribute_chain
        if parts is None or parts[0] not in module_bound_names or parts[0] in shadowed: return ()
        return parts
    def record_reference(
        node_index: int,
        node: ast.Name | ast.Attribute,
        parent_index: int,
        parent: ast.AST | None,
        scope: LexicalSyntaxScope,
        shadowed: frozenset[str],
        parts: tuple[str, ...],
    ) -> None:
        grandparent_index = parent_indices[parent_index] if parent_index >= 0 else -1
        grandparent = nodes[grandparent_index] if grandparent_index >= 0 else None
        role = ClassReferenceRole.of_reference(
            node, parent, grandparent, import_aliases, reads_as_type(node_index, nodes, parent_indices)
        )
        subject = subclass_test_subject(node, parent, grandparent)
        tested = () if subject is None else module_level_chain(subject, shadowed)
        key = (".".join(scope.names), parts, role, tested)
        positional, unpacked = (
            (
                len(parent.args),
                any(isinstance(argument, ast.Starred) for argument in parent.args),
            )
            if role is ClassReferenceRole.CONSTRUCTION and isinstance(parent, ast.Call)
            else (0, False)
        )
        copied = (
            _copied_keyword_fields(parent)
            if role is ClassReferenceRole.CONSTRUCTION and isinstance(parent, ast.Call)
            else ()
        )
        line, seen_positional, seen_unpacked, seen_copied = references.get(
            key, (node.lineno, 0, False, ())
        )
        references[key] = (
            min(line, node.lineno),
            max(seen_positional, positional),
            seen_unpacked or unpacked,
            max(seen_copied, copied, key=lambda names: (len(names), names)),
        )
    for node_index in syntax_index.node_indices_by_type.get(ast.Name, ()):
        node = nodes[node_index]
        if type(node.ctx) is not ast.Load:  # type: ignore[union-attr]
            continue
        name_id = node.id  # type: ignore[union-attr]
        in_mod = name_id in module_bound_names
        if not in_mod and name_id not in classmethod_param_names: continue
        parent_index = parent_indices[node_index]
        parent = nodes[parent_index] if parent_index >= 0 else None
        if type(parent) is ast.Attribute and parent.value is node: continue
        scope_id = scope_ids[node_index]
        scope = scopes[scope_id]
        shadowed = scope_locals[scope_id]
        if (
            classmethod_param_by_func_index
            and scope.function_node_indices
            and classmethod_param_by_func_index.get(scope.function_node_indices[-1]) == name_id
            and scope.class_names
            and scope.class_names[0] in module_bound_names
        ):
            parts: tuple[str, ...] = scope.class_names
        else:
            if not in_mod or name_id in shadowed: continue
            parts = (name_id,)
        record_reference(
            node_index, node, parent_index, parent, scope, shadowed, parts  # type: ignore[arg-type]
        )
    for node_index in syntax_index.node_indices_by_type.get(ast.Attribute, ()):
        node = nodes[node_index]
        if type(node.ctx) is not ast.Load:  # type: ignore[union-attr]
            continue
        root = node.value  # type: ignore[union-attr]
        root_type = type(root)
        if root_type is ast.Name:
            root_id = root.id
            if root_id not in module_bound_names: continue
            parent_index = parent_indices[node_index]
            parent = nodes[parent_index] if parent_index >= 0 else None
            if type(parent) is ast.Attribute and parent.value is node: continue
            scope_id = scope_ids[node_index]
            shadowed = scope_locals[scope_id]
            if root_id in shadowed: continue
            parts = (root_id, node.attr)  # type: ignore[union-attr]
        elif root_type is ast.Attribute or root_type is ast.Subscript:
            parent_index = parent_indices[node_index]
            parent = nodes[parent_index] if parent_index >= 0 else None
            if type(parent) is ast.Attribute and parent.value is node: continue
            rev_attrs: list[str] = [node.attr]  # type: ignore[union-attr]
            while True:
                if root_type is ast.Attribute:
                    rev_attrs.append(root.attr)
                    root = root.value
                    root_type = type(root)
                elif root_type is ast.Subscript:
                    root = root.value
                    root_type = type(root)
                else: break
            if root_type is not ast.Name or root.id not in module_bound_names: continue
            scope_id = scope_ids[node_index]
            shadowed = scope_locals[scope_id]
            if root.id in shadowed: continue
            rev_attrs.append(root.id)
            rev_attrs.reverse()
            parts = tuple(rev_attrs)
        else: continue
        record_reference(
            node_index, node, parent_index, parent, scopes[scope_id], shadowed, parts  # type: ignore[arg-type]
        )
    return tuple(
        CompactClassReference(consumer, parts, role, *facts, tested_subclass=tested)
        for (consumer, parts, role, tested), facts in sorted(
            references.items(), key=lambda item: (item[1][0], item[0][0], item[0][1])
        )
    )

def _compact_script_scope(source: EmbeddedSource) -> CompactScriptScope: return CompactScriptScope(source.parsed_module.module_name, tuple(module_import_aliases(source.parsed_module).items()), tuple((reference._replace(line=source.holder_line(reference.line)) for reference in _compact_class_references(source.parsed_module))))

def _is_none_constant_node(node: ast.AST) -> bool:
    match node:
        case ast.Constant(value=None): return True
    return False

def _is_abstract_class(node: ast.ClassDef, module_binding_snapshot: ModuleNominalBindingSnapshot) -> bool:
    declared_name_value = CallKeywords.of(node.keywords).by_name.get('declared_name')
    return True if declared_name_value is not None and _is_none_constant_node(declared_name_value) else True if {'ABC', 'ABCMeta'} & {terminal_name for base in node.bases if (terminal_name := _terminal_reference_name(base)) is not None} else any((module_binding_snapshot.decorated_by(statement, (ABSTRACT_METHOD_DECORATOR,)) for statement in FunctionDefinition.within(node.body)))

def _class_scope_qualified_import_name(module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: dict[str, str], reference: ast.AST, preceding_class_bound_names: frozenset[str]) -> str | None:
    return None if (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(reference)).attribute_chain) is None else '.'.join((class_alias, *parts[1:])) if (class_alias := class_aliases.get(parts[0])) is not None else None if parts[0] in preceding_class_bound_names else None if (root_binding := module_binding_snapshot.binding_for(parts[0])) is None else '.'.join((root_binding.qualified_name, *parts[1:]))

def _class_scope_qualified_reference_or_local_name(module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: dict[str, str], reference: ast.AST, preceding_class_bound_names: frozenset[str], module_name: str) -> str | None:
    qualified = _class_scope_qualified_import_name(module_binding_snapshot, class_aliases, reference, preceding_class_bound_names)
    return qualified if qualified is not None else f'{module_name}.{reference.id}' if module_name and isinstance(reference, ast.Name) and (reference.id not in class_aliases) and (reference.id not in preceding_class_bound_names) and (reference.id in module_binding_snapshot.unresolved_bound_names) else None

def _dataclass_field_role(module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: dict[str, str], statement: ast.AnnAssign, preceding_class_bound_names: frozenset[str], module_name: str='', type_parameter_names: frozenset[str]=frozenset(), type_checking_import_aliases: Mapping[str, str]=_EMPTY_STR_MAPPING, module_literal_constants: frozenset[str]=frozenset()) -> CompactDataclassFieldRole:
    annotation_root = _dataclass_role_reference(module_binding_snapshot.annotation_mode.dataclass_field_annotation(statement.annotation))
    if (semantic_role := CompactDataclassFieldRole.for_qualified_annotation((qualified_annotation := (None if annotation_root is None else _class_scope_qualified_import_name(module_binding_snapshot, class_aliases, annotation_root, preceding_class_bound_names))))) is not None:
        return semantic_role
    if (type_checking_target := (None if annotation_root is None or not isinstance(annotation_root, ast.Name) or annotation_root.id in class_aliases or (annotation_root.id in preceding_class_bound_names) else type_checking_import_aliases.get(annotation_root.id))) is not None and CompactDataclassFieldRole.for_qualified_annotation(type_checking_target) is not None:
        return CompactDataclassFieldRole.UNRESOLVED
    annotation_is_resolved_plain_field = annotation_root is None and _dataclass_plain_annotation_is_resolved(module_binding_snapshot, class_aliases, statement.annotation, preceding_class_bound_names, type_parameter_names=type_parameter_names, type_checking_import_aliases=type_checking_import_aliases) or qualified_annotation is not None or type_checking_target is not None or (isinstance(annotation_root, ast.Name) and annotation_root.id not in class_aliases and (annotation_root.id not in preceding_class_bound_names) and (annotation_root.id in type_parameter_names)) or (isinstance(annotation_root, ast.Name) and module_binding_snapshot.resolves_unshadowed_builtin(annotation_root.id, preceding_class_bound_names=preceding_class_bound_names)) or (annotation_root is not None and (root_name := nominal_reference_root_name(annotation_root)) is not None and (root_name not in class_aliases) and module_binding_snapshot.reads_as_absent(statement.annotation, root_name, preceding_class_bound_names=preceding_class_bound_names))
    return CompactDataclassFieldRole.UNRESOLVED if not annotation_is_resolved_plain_field else StatementValue.of(statement).answer(DataclassFieldDefaultRole(module_binding_snapshot, class_aliases, preceding_class_bound_names, module_name, module_literal_constants))

@dataclass(frozen=True)
class DataclassFieldDefaultRole(StatementValueQuestion[CompactDataclassFieldRole]):
    module_binding_snapshot: ModuleNominalBindingSnapshot
    class_aliases: dict[str, str]
    preceding_class_bound_names: frozenset[str]
    module_name: str = ''
    module_literal_constants: frozenset[str] = frozenset()
    def bare(self, value: NoStatementValue) -> CompactDataclassFieldRole: return CompactDataclassFieldRole.STORED_INIT
    def supplied(self, supplied: SuppliedValue) -> CompactDataclassFieldRole:
        if _is_literal_default((value := supplied.value)) or isinstance(value, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.JoinedStr, ast.Lambda)) or _is_constant_expr_default(value, self.module_literal_constants, self.class_aliases, self.preceding_class_bound_names) or (isinstance(value, ast.Name) and self.module_binding_snapshot.resolves_unshadowed_builtin(value.id, preceding_class_bound_names=self.preceding_class_bound_names) and (value.id in vars(builtins))):
            return CompactDataclassFieldRole.STORED_INIT
        if isinstance(value, ast.Name | ast.Attribute):
            return CompactDataclassFieldRole.UNRESOLVED if _class_scope_qualified_reference_or_local_name(self.module_binding_snapshot, self.class_aliases, value, self.preceding_class_bound_names, self.module_name) is None else CompactDataclassFieldRole.DECLARED_BY_CALL
        if not isinstance(value, ast.Call):
            refs = _constant_expr_references(value, self.module_binding_snapshot, self.class_aliases, self.preceding_class_bound_names, self.module_name)
            return CompactDataclassFieldRole.UNRESOLVED if refs is None else CompactDataclassFieldRole.STORED_INIT if not refs else CompactDataclassFieldRole.DECLARED_BY_CALL
        if isinstance(value.func, ast.Name) and self.module_binding_snapshot.resolves_unshadowed_builtin(value.func.id, preceding_class_bound_names=self.preceding_class_bound_names) and isinstance(vars(builtins)[value.func.id], type) or ((qualified_default_factory := _class_scope_qualified_import_name(self.module_binding_snapshot, self.class_aliases, value.func, self.preceding_class_bound_names)) is not None and qualified_default_factory.startswith('math.')):
            return CompactDataclassFieldRole.STORED_INIT
        default_factory_declaration = DataclassRuntimeDeclaration.for_qualified_name(qualified_default_factory)
        return CompactDataclassFieldRole.DECLARED_BY_CALL if qualified_default_factory is not None and default_factory_declaration is None else CompactDataclassFieldRole.UNRESOLVED if (default_factory_declaration is None or not default_factory_declaration.is_field_factory) or (value.args or CallKeywords.of(value.keywords).splats) or len((init_values := tuple((keyword.value for keyword in value.keywords if keyword.arg == 'init')))) > 1 else CompactDataclassFieldRole.STORED_INIT if not init_values else CompactDataclassFieldRole.UNRESOLVED if not isinstance((init_value := init_values[0]), ast.Constant) or not isinstance(init_value.value, bool) else CompactDataclassFieldRole.STORED_INIT if init_value.value else CompactDataclassFieldRole.STORED_NON_INIT

def _native_qualified_name(value: object) -> str:
    module = sys.modules[type(value).__module__]
    return next((f'{module.__name__}.{name}' for name, attribute in vars(module).items() if attribute is value))

_MISSING_QUALIFIED_NAME = _native_qualified_name(MISSING)
_CAST_QUALIFIED_NAME = f'{typing.cast.__module__}.{typing.cast.__qualname__}'

class CompactFieldDeclarationCall(NamedTuple):
    callee: str
    positional_count: int
    keywords: tuple[str, ...]
    splats: bool
    called: bool = True
    'False for a bare reference: the value is the callee itself.'
    constant_refs: tuple[str, ...] = ()
    'Nonempty for an arithmetic/container expression over these qualified constant refs.'
    @classmethod
    def of_reference(cls, callee: str) -> Self: return cls(callee=callee, positional_count=0, keywords=(), splats=False, called=False)
    @classmethod
    def of_constant_expr(cls, refs: tuple[str, ...]) -> Self: return cls(callee='', positional_count=0, keywords=(), splats=False, called=False, constant_refs=refs)
    @classmethod
    def of_call(cls, callee: str, call: ast.Call, absent: frozenset[str]=frozenset()) -> Self:
        keywords = CallKeywords.of(call.keywords)
        return cls(callee=callee, positional_count=len(call.args), keywords=tuple(sorted((name for name, value in keywords.by_name.items() if not (isinstance(value, ast.Name) and value.id in absent)))), splats=bool(keywords.splats) or any((isinstance(argument, ast.Starred) for argument in call.args)))

class FieldDeclarationSignature(NamedTuple):
    positional: tuple[str, ...]
    missing: tuple[str, ...]
    supplied_on_the_way: tuple[str, ...] = ()
    defaulted: bool = False
    @classmethod
    def of_native(cls, declaration: Callable[..., object]) -> Self:
        parameters = inspect.signature(declaration).parameters.values()
        return cls(positional=tuple((parameter.name for parameter in parameters if parameter.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD))), missing=tuple((parameter.name for parameter in parameters if parameter.default is MISSING and cls._gives_a_default(declaration(**{parameter.name: list})))))
    @staticmethod
    def _gives_a_default(declared: object) -> bool: return isinstance(declared, Field) and (declared.default is not MISSING or declared.default_factory is not MISSING)
    def supplied(self, call: CompactFieldDeclarationCall) -> frozenset[str] | None: return None if call.splats or call.positional_count > len(self.positional) else frozenset((*self.positional[:call.positional_count], *call.keywords))
    def declares_bare_field(self, call: CompactFieldDeclarationCall) -> bool | None: return None if (supplied := self.supplied(call)) is None else not self.defaulted and (not supplied.intersection(self.missing))

_FieldDeclarationFoldOutcome = declare_member('_FieldDeclarationFoldOutcome', (ABC,), then=lambda self, fold, rest: self, returned=lambda self: None)
_FieldDeclarationReturned = declare_record('_FieldDeclarationReturned', [('value', 'ast.expr')], _bases=(_FieldDeclarationFoldOutcome,), namespace={'returned': lambda self: self.value})
_FieldDeclarationRaised = declare_member('_FieldDeclarationRaised', (_FieldDeclarationFoldOutcome,))
_FieldDeclarationFellThrough = declare_member('_FieldDeclarationFellThrough', (_FieldDeclarationFoldOutcome,), then=lambda self, fold, rest: fold.statements(rest))
_FieldDeclarationUnfolded = declare_member('_FieldDeclarationUnfolded', (_FieldDeclarationFoldOutcome,))
_ReturnedFieldDeclaration = declare_member('_ReturnedFieldDeclaration', (StatementValueQuestion[_FieldDeclarationFoldOutcome],), supplied=lambda self, value: _FieldDeclarationReturned(value.value), bare=lambda self, value: _FieldDeclarationUnfolded())

@dataclass(frozen=True)
class _FieldDeclarationFold:
    snapshot: ModuleNominalBindingSnapshot
    absent: frozenset[str]
    def statements(self, statements: Sequence[ast.stmt]) -> _FieldDeclarationFoldOutcome: return _FieldDeclarationFellThrough() if not statements else self.statement(statements[0]).then(self, statements[1:])
    @singledispatchmethod
    def statement(self, statement: ast.stmt) -> _FieldDeclarationFoldOutcome: return _FieldDeclarationUnfolded()
    @statement.register
    def _return(self, statement: ast.Return) -> _FieldDeclarationFoldOutcome: return StatementValue.of(statement).answer(_ReturnedFieldDeclaration())
    @statement.register
    def _raise(self, statement: ast.Raise) -> _FieldDeclarationFoldOutcome: return _FieldDeclarationRaised()
    @statement.register
    def _pass(self, statement: ast.Pass) -> _FieldDeclarationFoldOutcome: return _FieldDeclarationFellThrough()
    @statement.register
    def _if(self, statement: ast.If) -> _FieldDeclarationFoldOutcome: return _FieldDeclarationUnfolded() if (taken := self.test(statement.test)) is None else self.statements(statement.body if taken else statement.orelse)
    @singledispatchmethod
    def test(self, test: ast.expr) -> bool | None: return None
    @test.register
    def _compare(self, test: ast.Compare) -> bool | None:
        match test:
            case ast.Compare(left=ast.Name(id=name), ops=[op], comparators=[right]) if name in self.absent and self.qualified(right) == _MISSING_QUALIFIED_NAME: return self.absence(op)
        return None
    @singledispatchmethod
    def absence(self, op: ast.cmpop) -> bool | None: return None
    @absence.register
    def _is(self, op: ast.Is) -> bool | None: return True
    @absence.register
    def _is_not(self, op: ast.IsNot) -> bool | None: return False
    @test.register
    def _boolean(self, test: ast.BoolOp) -> bool | None: return None if None in (values := tuple((self.test(value) for value in test.values))) else self.combined(test.op, values)
    @singledispatchmethod
    def combined(self, op: ast.boolop, values: tuple[bool, ...]) -> bool: raise TypeError(f'no boolean operator {type(op).__name__}')
    @combined.register
    def _all(self, op: ast.And, values: tuple[bool, ...]) -> bool: return all(values)
    @combined.register
    def _any(self, op: ast.Or, values: tuple[bool, ...]) -> bool: return any(values)
    @test.register
    def _unary(self, test: ast.UnaryOp) -> bool | None: return None if (value := self.test(test.operand)) is None else self.unary(test.op, value)
    @singledispatchmethod
    def unary(self, op: ast.unaryop, value: bool) -> bool | None: return None
    @unary.register
    def _not(self, op: ast.Not, value: bool) -> bool: return not value
    def qualified(self, reference: ast.expr) -> str | None: return None if (parts := ExpressionReference.decoded(reference).attribute_chain) is None else None if (binding := self.snapshot.binding_for(parts[0])) is None else '.'.join((binding.qualified_name, *parts[1:]))
    def returned_call(self, value: ast.expr) -> CompactFieldDeclarationCall | None:
        return None if not isinstance(value, ast.Call) else None if (callee := self.qualified(value.func)) is None else self.returned_call(value.args[1]) if callee == _CAST_QUALIFIED_NAME and len(value.args) == 2 and (not value.keywords) else CompactFieldDeclarationCall.of_call(callee, value, self.absent)

class CompactFieldDeclarationWrapper(NamedTuple):
    qualified_name: str
    signature: FieldDeclarationSignature
    returned: CompactFieldDeclarationCall
    @classmethod
    def of_function(cls, module_name: str, function: ast.FunctionDef, snapshot: ModuleNominalBindingSnapshot) -> Self | None:
        if variadic_parameters((arguments := function.args)): return None
        positional = (*arguments.posonlyargs, *arguments.args)
        defaulted = (*zip(positional[len(positional) - len(arguments.defaults):], arguments.defaults), *((argument, default) for argument, default in zip(arguments.kwonlyargs, arguments.kw_defaults) if default is not None))
        fold = _FieldDeclarationFold(snapshot, frozenset())
        missing = tuple((argument.arg for argument, default in defaulted if fold.qualified(default) == _MISSING_QUALIFIED_NAME))
        fold = _FieldDeclarationFold(snapshot, frozenset(missing))
        value = fold.statements(statements_without_docstring(function.body)).returned()
        returned = None if value is None else fold.returned_call(value)
        return None if returned is None or (not missing and DataclassRuntimeDeclaration.for_qualified_name(returned.callee) is None) else cls(qualified_name=f'{module_name}.{function.name}', signature=FieldDeclarationSignature(positional=tuple((argument.arg for argument in positional)), missing=missing), returned=returned)

def module_field_declaration_wrappers(parsed_module: ParsedModule, snapshot: ModuleNominalBindingSnapshot) -> tuple[CompactFieldDeclarationWrapper, ...]:
    return tuple((wrapper for statement in parsed_module.module.body if isinstance(statement, ast.FunctionDef) if (wrapper := CompactFieldDeclarationWrapper.of_function(parsed_module.module_name, statement, snapshot)) is not None))

class CompactFieldDeclarationConstant(NamedTuple):
    qualified_name: str
    value_call: CompactFieldDeclarationCall | None = None

def _is_constant_expr_default(value: ast.expr, known_literal_names: frozenset[str], class_aliases: Mapping[str, str]=_EMPTY_STR_MAPPING, shadowed_names: frozenset[str]=frozenset()) -> bool:
    if not known_literal_names: return False
    saw_name = False
    for node in ast.walk(value):
        if isinstance(node, ast.Name):
            if node.id not in known_literal_names or node.id in class_aliases or node.id in shadowed_names: return False
            saw_name = True
        elif not isinstance(node, _LITERAL_DEFAULT_NODES): return False
    return saw_name

def _constant_expr_references(value: ast.expr, module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: Mapping[str, str], preceding_class_bound_names: frozenset[str], module_name: str) -> tuple[str, ...] | None:
    refs: list[str] = []
    def walk(node: ast.expr) -> bool:
        match node:
            case ast.Constant() | ast.Lambda() | ast.JoinedStr(): return True
            case ast.UnaryOp(operand=operand): return walk(operand)
            case ast.BinOp(left=left, right=right): return walk(left) and walk(right)
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts): return all((walk(item) for item in elts))
            case ast.Dict(keys=keys, values=values): return all((key is not None and walk(key) and walk(val) for key, val in zip(keys, values, strict=True)))
            case ast.Call(func=func, args=args, keywords=keywords):
                callee = _class_scope_qualified_import_name(module_binding_snapshot, class_aliases, func, preceding_class_bound_names)
                is_math_call = callee is not None and callee.startswith('math.')
                is_builtin_type = isinstance(func, ast.Name) and module_binding_snapshot.resolves_unshadowed_builtin(func.id, preceding_class_bound_names=preceding_class_bound_names) and isinstance(vars(builtins).get(func.id), type)
                return False if not (is_math_call or is_builtin_type) else not (parsed_keywords := CallKeywords.of(keywords)).splats and all((not isinstance(arg, ast.Starred) and walk(arg) for arg in args)) and all((walk(kw.value) for kw in parsed_keywords.named))
            case ast.Name() | ast.Attribute():
                if (qualified := _class_scope_qualified_reference_or_local_name(module_binding_snapshot, class_aliases, node, preceding_class_bound_names, module_name)) is None: return False
                if not qualified.startswith('math.'): refs.append(qualified)
                return True
            case _: return False
    return None if not walk(value) else tuple(dict.fromkeys(refs))

def _collect_module_field_declaration_constants(parsed_module: ParsedModule, snapshot: ModuleNominalBindingSnapshot) -> tuple[tuple[CompactFieldDeclarationConstant, ...], frozenset[str]]:
    collector = ScopeBindingCollector()
    for statement in parsed_module.module.body: collector.visit(statement)
    global_names = frozenset((name for node in ast.walk(parsed_module.module) if isinstance(node, ast.Global) for name in node.names)) if 'global ' in parsed_module.source else frozenset()
    fold = _FieldDeclarationFold(snapshot, frozenset())
    known_literals: set[str] = set()
    constants: list[CompactFieldDeclarationConstant] = []
    for statement in parsed_module.module.body:
        if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
            name = statement.name
            if not statement.decorator_list and name not in global_names and (len(collector.binding_nodes.get(name, ())) == 1):
                constants.append(CompactFieldDeclarationConstant(qualified_name=f'{parsed_module.module_name}.{name}', value_call=None))
            continue
        match statement:
            case ast.Assign(targets=[ast.Name(id=name)], value=value): pass
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as value): pass
            case _: continue
        if name in global_names or len(collector.binding_nodes.get(name, ())) != 1: continue
        if _is_literal_default(value) or isinstance(value, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.JoinedStr, ast.Lambda)) or _is_constant_expr_default(value, frozenset(known_literals)) or (isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and snapshot.resolves_unshadowed_builtin(value.func.id) and isinstance(vars(builtins).get(value.func.id), type)):
            known_literals.add(name)
            constants.append(CompactFieldDeclarationConstant(qualified_name=f'{parsed_module.module_name}.{name}', value_call=None))
            continue
        if (value_call := fold.returned_call(value)) is None:
            if (refs := _constant_expr_references(value, snapshot, _EMPTY_STR_MAPPING, frozenset(), parsed_module.module_name)) is None: continue
            if not refs:
                known_literals.add(name)
                constants.append(CompactFieldDeclarationConstant(qualified_name=f'{parsed_module.module_name}.{name}', value_call=None))
                continue
            value_call = CompactFieldDeclarationCall.of_constant_expr(refs)
        constants.append(CompactFieldDeclarationConstant(qualified_name=f'{parsed_module.module_name}.{name}', value_call=value_call))
    return (tuple(constants), frozenset(known_literals))

@dataclass(frozen=True)
class _ModuleFieldDeclarationConstantsFact(ParsedModuleFact):
    constants: tuple[CompactFieldDeclarationConstant, ...]
    literal_names: frozenset[str]
    @classmethod
    def derive(cls, parsed_module: ParsedModule) -> Self:
        constants, literal_names = _collect_module_field_declaration_constants(parsed_module, parsed_module.fact(ClassLineBindingSnapshots).snapshots[None])
        return cls(constants=constants, literal_names=literal_names)

def module_field_declaration_constants(parsed_module: ParsedModule, snapshot: ModuleNominalBindingSnapshot) -> tuple[CompactFieldDeclarationConstant, ...]:
    return parsed_module.fact(_ModuleFieldDeclarationConstantsFact).constants if snapshot is parsed_module.fact(ClassLineBindingSnapshots).snapshots[None] else _collect_module_field_declaration_constants(parsed_module, snapshot)[0]

@dataclass(frozen=True)
class FieldDeclarationIndex:
    wrappers: Mapping[str, CompactFieldDeclarationWrapper]
    _projections: tuple[CompactModuleClassHeader, ...]
    constants: Mapping[str, CompactFieldDeclarationCall | None] = field(default_factory=dict)
    built: dict[str, bool] = field(default_factory=dict, compare=False, repr=False)
    '`builds_own_instance`, remembered per class symbol.'
    kept_metaclasses: dict[str, bool] = field(default_factory=dict, compare=False, repr=False)
    '`keeps_type_call`, remembered per metaclass symbol.'
    named_classes: dict[str, CompactIndexedClass | None] = field(default_factory=dict, compare=False, repr=False)
    '`named_class`, remembered per qualified name.'
    field_roles: dict[CompactFieldDeclarationCall, CompactDataclassFieldRole] = field(default_factory=dict, compare=False, repr=False)
    '`field_role`, remembered per declaration call.'
    non_field_refs: dict[str, bool] = field(default_factory=dict, compare=False, repr=False)
    '`_is_non_field_reference` at empty cycle-guard `pending`, remembered per reference.'
    @cached_property
    def classes(self) -> RegisteringMetaclassAuthority[CompactIndexedClass]: return RegisteringMetaclassAuthority({indexed_class.symbol: indexed_class for projection in self._projections for indexed_class in projection.classes}, CompactRepositoryPublicExposureIndex(self._projections))
    @classmethod
    def of_projections(cls, projections: Iterable[CompactModuleClassHeader]) -> Self:
        projections = tuple(projections)
        return cls({wrapper.qualified_name: wrapper for projection in projections for wrapper in projection.field_declaration_wrappers}, projections, constants={constant.qualified_name: constant.value_call for projection in projections for constant in projection.field_declaration_constants})
    def named_class(self, qualified_name: str) -> CompactIndexedClass | None:
        if qualified_name in self.named_classes: return self.named_classes[qualified_name]
        found = installed_class_declarations_declaration(qualified_name, self.classes.exposure)
        resolved = None if found is None else self.classes.scanned.get(found.symbol, found)
        self.named_classes[qualified_name] = resolved
        return resolved
    def builds_own_instance(self, declaration: CompactIndexedClass, pending: frozenset[str]=frozenset()) -> bool:
        if (symbol := declaration.symbol) in pending: return False
        if symbol not in self.built:
            module_name = declaration.module_name
            self.built[symbol] = '__new__' not in declaration.member_binding_names and declaration.base_references_are_complete and all((self.keeps_type_call(reference, module_name, pending | {symbol}) for reference in declaration.registry_facts.metaclass_references)) and all((self.native_root(reference, module_name) or ((base := self.classes.declaration_for(reference, module_name)) is not None and self.builds_own_instance(base, pending | {symbol})) for reference in declaration.registry_facts.base_references))
        return self.built[symbol]
    def native_root(self, reference: CompactNominalReference, module_name: str) -> bool: return (qualified_name := reference.settled_qualified_name(self.classes, module_name)) is not None and (NativeMroBase.for_qualified_name(qualified_name) is not None or qualified_name in ('typing.Generic', 'typing_extensions.Generic'))
    def keeps_type_call(self, reference: CompactNominalReference, module_name: str, pending: frozenset[str]) -> bool:
        if reference.settled_qualified_name(self.classes, module_name) in ('builtins.type', 'abc.ABCMeta'): return True
        if (metaclass := self.classes.declaration_for(reference, module_name)) is None or metaclass.symbol in pending: return False
        if (cached := self.kept_metaclasses.get(metaclass.symbol)) is not None: return cached
        kept = '__call__' not in metaclass.member_binding_names and metaclass.base_references_are_complete and all((self.keeps_type_call(base, metaclass.module_name, pending | {metaclass.symbol}) for base in metaclass.registry_facts.base_references))
        self.kept_metaclasses[metaclass.symbol] = kept
        return kept
    @cached_property
    def signatures(self) -> Mapping[str, FieldDeclarationSignature]:
        signatures: dict[str, FieldDeclarationSignature] = {member.qualified_name: FieldDeclarationSignature.of_native(member.declaration) for member in DataclassRuntimeDeclaration if member.is_field_factory}
        refused: set[str] = set()
        def settle(name: str, pending: frozenset[str]) -> FieldDeclarationSignature | None:
            if name in signatures: return signatures[name]
            if (wrapper := self.wrappers.get(name)) is None or name in refused or name in pending: return None
            callee = settle(wrapper.returned.callee, pending | {name})
            supplied = None if callee is None else callee.supplied(wrapper.returned)
            if callee is None or supplied is None:
                refused.add(name)
                return None
            signature = wrapper.signature._replace(supplied_on_the_way=tuple(sorted({*callee.supplied_on_the_way, *supplied})), defaulted=callee.defaulted or bool(supplied.intersection(callee.missing)))
            signatures[name] = signature
            return signature
        for name in self.wrappers: settle(name, frozenset())
        return signatures
    def declares_bare_field(self, call: CompactFieldDeclarationCall) -> bool | None: return False if (signature := self.signatures.get(call.callee)) is None else signature.declares_bare_field(call)
    @cached_property
    def import_aliases_by_module(self) -> Mapping[str, Mapping[str, str]]: return {projection.module_name: dict(projection.import_aliases) for projection in self._projections}
    def _is_non_field_reference(self, ref: str, pending: frozenset[str]=frozenset()) -> bool:
        if ref in pending: return False
        if not pending and ref in self.non_field_refs: return self.non_field_refs[ref]
        result = self._compute_is_non_field_reference(ref, pending)
        if not pending: self.non_field_refs[ref] = result
        return result
    def _compute_is_non_field_reference(self, ref: str, pending: frozenset[str]) -> bool:
        if ref.startswith('math.') or self.named_class(ref) is not None: return True
        if ref in self.constants:
            if (bound_call := self.constants[ref]) is None: return True
            if bound_call.constant_refs:
                next_pending = pending | {ref}
                return all((self._is_non_field_reference(inner, next_pending) for inner in bound_call.constant_refs))
            return (bound_named := self.named_class(bound_call.callee)) is not None and self.builds_own_instance(bound_named)
        if '.' in ref:
            owner_name, _, attr_name = ref.rpartition('.')
            if (owner := self.named_class(owner_name)) is not None and self._class_attribute_is_non_field(owner, attr_name, pending | {ref}): return True
        return False
    def field_role(self, call: CompactFieldDeclarationCall) -> CompactDataclassFieldRole:
        if (cached := self.field_roles.get(call)) is not None: return cached
        role = self._compute_field_role(call)
        self.field_roles[call] = role
        return role
    def _compute_field_role(self, call: CompactFieldDeclarationCall) -> CompactDataclassFieldRole:
        if call.constant_refs: return CompactDataclassFieldRole.STORED_INIT if all((self._is_non_field_reference(ref) for ref in call.constant_refs)) else CompactDataclassFieldRole.UNRESOLVED
        if call.called and (signature := self.signatures.get(call.callee)) is not None:
            return CompactDataclassFieldRole.UNRESOLVED if signature.supplied(call) is None or self.supplies(call, 'init') else CompactDataclassFieldRole.STORED_INIT
        if (named := self.named_class(call.callee)) is not None and (not call.called or self.builds_own_instance(named)) or (not call.called and call.callee in self.constants and self._is_non_field_reference(call.callee)):
            return CompactDataclassFieldRole.STORED_INIT
        if not call.called and '.' in call.callee:
            owner_name, _, attr_name = call.callee.rpartition('.')
            if (owner := self.named_class(owner_name)) is not None and self._class_attribute_is_non_field(owner, attr_name): return CompactDataclassFieldRole.STORED_INIT
        return CompactDataclassFieldRole.UNRESOLVED
    def _resolve_module_expr_ref(self, module_name: str, node: ast.expr) -> str | None:
        aliases = self.import_aliases_by_module.get(module_name, _EMPTY_STR_MAPPING)
        match node:
            case ast.Name(id=name): return aliases.get(name, f'{module_name}.{name}')
            case ast.Attribute(value=ast.Name(id=root), attr=attr): return f"{aliases.get(root, f'{module_name}.{root}')}.{attr}"
            case _: return None
    def _expr_is_non_field_in_module(self, module_name: str, expr: ast.expr, pending: frozenset[str]) -> bool:
        match expr:
            case ast.Constant() | ast.Lambda() | ast.JoinedStr(): return True
            case ast.UnaryOp(operand=operand): return self._expr_is_non_field_in_module(module_name, operand, pending)
            case ast.BinOp(left=left, right=right): return self._expr_is_non_field_in_module(module_name, left, pending) and self._expr_is_non_field_in_module(module_name, right, pending)
            case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts): return all((self._expr_is_non_field_in_module(module_name, item, pending) for item in elts))
            case ast.Dict(keys=keys, values=values):
                return all((key is not None and self._expr_is_non_field_in_module(module_name, key, pending) and self._expr_is_non_field_in_module(module_name, val, pending) for key, val in zip(keys, values, strict=True)))
            case ast.Call(func=func, args=args, keywords=keywords):
                if (callee := self._resolve_module_expr_ref(module_name, func)) is None or not callee.startswith('math.'): return False
                parsed_keywords = CallKeywords.of(keywords)
                return not parsed_keywords.splats and all((not isinstance(arg, ast.Starred) and self._expr_is_non_field_in_module(module_name, arg, pending) for arg in args)) and all((self._expr_is_non_field_in_module(module_name, kw.value, pending) for kw in parsed_keywords.named))
            case ast.Name() | ast.Attribute(): return (ref := self._resolve_module_expr_ref(module_name, expr)) is not None and self._is_non_field_reference(ref, pending)
            case _: return False
    def _class_attribute_is_non_field(self, owner: CompactIndexedClass, attr_name: str, pending: frozenset[str]=frozenset()) -> bool:
        if attr_name in owner.direct_enum_member_names: return True
        if len((matching := tuple((decl for decl in owner.direct_member_declarations if decl.name == attr_name)))) != 1 or not matching[0].expression: return False
        try: expr = ast.parse(matching[0].expression, mode='eval').body
        except SyntaxError: return False
        return _is_literal_default(expr) or isinstance(expr, (ast.Tuple, ast.List, ast.Set, ast.Dict, ast.JoinedStr, ast.Lambda)) or self._expr_is_non_field_in_module(owner.module_name, expr, pending)
    def supplies(self, call: CompactFieldDeclarationCall, parameter: str) -> bool: return parameter in ((signature := self.signatures[call.callee]).supplied(call) or frozenset()) or parameter in signature.supplied_on_the_way

def _dataclass_role_reference(annotation: ast.expr) -> ast.expr | None:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        if (match := cast(re.Pattern[str], vars(dataclasses)['_MODULE_IDENTIFIER_RE']).match(annotation.value)) is None: return None
        module_name, name = match.groups()
        reference = ast.Name(id=module_name or name, ctx=ast.Load())
        return reference if module_name is None else ast.Attribute(value=reference, attr=name, ctx=ast.Load())
    return annotation.value if isinstance(annotation, ast.Subscript) else annotation if isinstance(annotation, ast.Name | ast.Attribute) else None

_LITERAL_DEFAULT_NODES = (ast.Constant, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.UnaryOp, ast.BinOp, ast.unaryop, ast.operator, ast.expr_context)

def _is_literal_default(value: ast.expr) -> bool: return all((isinstance(node, _LITERAL_DEFAULT_NODES) for node in ast.walk(value)))

def _dataclass_plain_annotation_is_resolved(module_binding_snapshot: ModuleNominalBindingSnapshot, class_aliases: dict[str, str], annotation: ast.expr, preceding_class_bound_names: frozenset[str], *, type_parameter_names: frozenset[str]=frozenset(), type_checking_import_aliases: Mapping[str, str]=_EMPTY_STR_MAPPING) -> bool:
    if isinstance(annotation, ast.Constant) and isinstance(annotation.value, str):
        try: annotation = ast.parse(annotation.value, mode='eval').body
        except SyntaxError: return False
    root_names = frozenset((node.id for node in ast.walk(annotation) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)))
    return all((root_name in class_aliases or (root_name not in preceding_class_bound_names and (root_name in type_parameter_names or ((tc_target := type_checking_import_aliases.get(root_name)) is not None and CompactDataclassFieldRole.for_qualified_annotation(tc_target) is None))) or module_binding_snapshot.binding_for(root_name) is not None or module_binding_snapshot.resolves_unshadowed_builtin(root_name, preceding_class_bound_names=preceding_class_bound_names) for root_name in root_names))

def _field_member_collision_lines(node: ast.ClassDef, fields: tuple[CompactDataclassFieldDeclaration, ...]) -> tuple[int, ...]:
    field_names = frozenset((field.name for field in fields))
    seen_field_bindings: set[str] = set()
    collision_lines: set[int] = set()
    for statement in node.body:
        if seen_field_bindings.intersection((bound_fields := field_names.intersection(_direct_statement_bound_names(statement)))): collision_lines.add(statement.lineno)
        seen_field_bindings.update(bound_fields)
    return tuple(sorted(collision_lines))

class _DynamicSchemaVisitor(FunctionDefVisitorMixin, ast.NodeVisitor):
    _ANNOTATION_MUTATORS = frozenset((('__annotations__', 'clear'), ('__annotations__', 'pop'), ('__annotations__', 'popitem'), ('__annotations__', 'setdefault'), ('__annotations__', 'update')))
    def __init__(self, lines: set[int]) -> None: self._lines = lines
    def visit_ClassDef(self, child: ast.ClassDef) -> None: return None
    def visit_FunctionDef(self, child: ast.FunctionDef) -> None: return None
    def visit_Lambda(self, child: ast.Lambda) -> None: return None
    def visit_AnnAssign(self, child: ast.AnnAssign) -> None: self._lines.add(child.lineno)
    def visit_Name(self, child: ast.Name) -> None:
        if child.id == '__annotations__' and isinstance(child.ctx, ast.Store): self._lines.add(child.lineno)
    def visit_Subscript(self, child: ast.Subscript) -> None:
        if isinstance(child.ctx, ast.Store | ast.Del) and isinstance(child.value, ast.Name) and (child.value.id == '__annotations__'): self._lines.add(child.lineno)
        self.generic_visit(child)
    def visit_Call(self, child: ast.Call) -> None:
        if (called_parts := ExpressionReference.decoded(child.func).attribute_chain) == ('exec',) or called_parts in self._ANNOTATION_MUTATORS: self._lines.add(child.lineno)
        elif len(called_parts or ()) == 2 and called_parts[-1] in {'setdefault', 'update'} and isinstance(child.func, ast.Attribute) and isinstance(child.func.value, ast.Call) and (ExpressionReference.decoded(child.func.value.func).attribute_chain in {('locals',), ('vars',)}):
            self._lines.add(child.lineno)
        self.generic_visit(child)

def _dynamic_dataclass_schema_lines(node: ast.ClassDef) -> tuple[int, ...]:
    lines: set[int] = set()
    visitor: _DynamicSchemaVisitor | None = None
    for statement in node.body:
        match statement:
            case ast.AnnAssign() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Pass() | ast.Expr(value=ast.Constant()): continue
        if visitor is None: visitor = _DynamicSchemaVisitor(lines)
        visitor.visit(statement)
    return tuple(sorted(lines))

def _dataclass_declaration(module_binding_snapshot: ModuleNominalBindingSnapshot, module_name: str, qualname: str, node: ast.ClassDef, *, type_checking_import_aliases: Mapping[str, str]=_EMPTY_STR_MAPPING, module_type_variable_names: frozenset[str]=frozenset(), module_literal_constants: frozenset[str]=frozenset()) -> CompactDataclassFacet:
    decorator_qualified_names = tuple((_class_scope_qualified_import_name(module_binding_snapshot, {}, decorator.func if isinstance(decorator, ast.Call) else decorator, frozenset()) for decorator in node.decorator_list))
    decorator_runtime_declarations = tuple((DataclassRuntimeDeclaration.dataclass_decorator_for_name(qualified_name) for qualified_name in decorator_qualified_names))
    dataclass_decorator_indexes = tuple((index for index, runtime_declaration in enumerate(decorator_runtime_declarations) if runtime_declaration is not None))
    if not (dataclass_candidate_indexes := frozenset((*dataclass_decorator_indexes, *tuple((index for index, decorator in enumerate(node.decorator_list) if DataclassRuntimeDeclaration.dataclass_decorator_for_name(_terminal_reference_name(decorator.func if isinstance(decorator, ast.Call) else decorator)) is not None))))):
        return NoDataclassDeclaration()
    decorator = node.decorator_list[min(dataclass_candidate_indexes)]
    class_binding = DataclassInitBinding.of_keywords(decorator.keywords if isinstance(decorator, ast.Call) else (), DataclassInitBinding.POSITIONAL)
    fields: list[CompactDataclassFieldDeclaration] = []
    preceding_bound_names: set[str] = set()
    class_aliases: dict[str, str] = {}
    type_parameter_names = frozenset(TYPE_PARAMETERS.names(node)) | module_type_variable_names
    for _statement in node.body:
        if isinstance(_statement, ast.AnnAssign) and isinstance(_statement.target, ast.Name):
            role = _dataclass_field_role(module_binding_snapshot, class_aliases, _statement, frozenset(preceding_bound_names), module_name, type_parameter_names=type_parameter_names, type_checking_import_aliases=type_checking_import_aliases, module_literal_constants=module_literal_constants)
            fields.append(CompactDataclassFieldDeclaration(name=_statement.target.id, line=_statement.lineno, role=role, binding=DataclassInitBinding.of_keywords(_statement.value.keywords if isinstance(_statement.value, ast.Call) else (), class_binding), declaration_call=role.declaration_call(_statement, module_binding_snapshot, class_aliases, frozenset(preceding_bound_names), module_name)))
            class_binding = role.binding_of_later_fields(class_binding)
        direct_aliases: dict[str, str] = {}
        if isinstance(_statement, ast.Assign | ast.AnnAssign):
            for alias_target, assigned in StatementValues.keyed(((target, _statement) for target in single_name_targets(_statement))).supplied:
                if (qualified_value := _class_scope_qualified_import_name(module_binding_snapshot, class_aliases, assigned.value, frozenset(preceding_bound_names))) is not None:
                    direct_aliases[alias_target.id] = qualified_value
        statement_bound_names = _direct_statement_bound_names(_statement)
        preceding_bound_names.update(statement_bound_names)
        for bound_name in statement_bound_names: class_aliases.pop(bound_name, None)
        class_aliases.update(direct_aliases)
    fields = tuple(fields)
    failures: list[CompactProductDeclarationFailure] = []
    if not dataclass_decorator_indexes:
        failures.extend((CompactProductDeclarationFailure(node.decorator_list[index].lineno, CompactProductAuthorityViolation.UNRESOLVED_DATACLASS_DECORATOR) for index in dataclass_candidate_indexes))
    if len(dataclass_candidate_indexes) != 1:
        failures.extend((CompactProductDeclarationFailure(node.decorator_list[index].lineno, CompactProductAuthorityViolation.MULTIPLE_DATACLASS_DECORATORS) for index in sorted(dataclass_candidate_indexes)))
    if dataclass_decorator_indexes: failures.extend(_dataclass_decorator_failures(node.decorator_list[dataclass_decorator_indexes[0]]))
    failures.extend((CompactProductDeclarationFailure(node.decorator_list[index].lineno, CompactProductAuthorityViolation.CUSTOM_CLASS_DECORATOR) for index, qualified_name in enumerate(decorator_qualified_names) if index not in dataclass_decorator_indexes if not ClassMethodPromotionSafeDecorator.qualified_name_preserves_product_schema(qualified_name)))
    failures.extend((CompactProductDeclarationFailure(keyword.value.lineno, CompactProductAuthorityViolation.CUSTOM_CLASS_CREATION) for keyword in node.keywords))
    if '.' in qualname: failures.append(CompactProductDeclarationFailure(node.lineno, CompactProductAuthorityViolation.NESTED_CLASS_SCOPE))
    lifecycle_violation = CompactProductAuthorityViolation.CUSTOM_PRODUCT_LIFECYCLE
    failures.extend((CompactProductDeclarationFailure(statement.lineno, lifecycle_violation) for statement in node.body if lifecycle_violation.is_violated_by_member_names(_direct_statement_bound_names(statement))))
    failures.extend((CompactProductDeclarationFailure(line, CompactProductAuthorityViolation.FIELD_MEMBER_COLLISION) for line in _field_member_collision_lines(node, fields)))
    failures.extend((CompactProductDeclarationFailure(line, CompactProductAuthorityViolation.DYNAMIC_FIELD_SCHEMA) for line in _dynamic_dataclass_schema_lines(node)))
    return CompactDataclassDeclaration(runtime_declaration=next((runtime_declaration for runtime_declaration in decorator_runtime_declarations if runtime_declaration is not None), None), fields=fields, failures=tuple(dict.fromkeys(failures)), frozenness=DataclassFrozenness.of_keywords(decorator.keywords if isinstance(decorator, ast.Call) else ()))

TYPE_VARIABLE_CONSTRUCTORS = frozenset((f'{module}.{name}' for module in ('typing', 'typing_extensions') for name in ('TypeVar', 'ParamSpec', 'TypeVarTuple')))
TYPE_ALIAS_ANNOTATIONS = frozenset((f'{module}.TypeAlias' for module in ('typing', 'typing_extensions')))

def _is_type_union_expression(node: ast.expr) -> bool:
    def _is_type_atom(expr: ast.expr) -> bool:
        match expr:
            case ast.Name() | ast.Attribute() | ast.Subscript() | ast.Constant(value=None): return True
            case ast.BinOp(left=left, op=ast.BitOr(), right=right): return _is_type_atom(left) and _is_type_atom(right)
        return False
    match node:
        case ast.BinOp(left=left, op=ast.BitOr(), right=right): return _is_type_atom(left) and _is_type_atom(right)
    return False

_MODULE_TYPE_ALIAS_LINE_RE = re.compile('^(?:type[ \\t]+[A-Za-z_]\\w*[ \\t]*=|[A-Za-z_]\\w*[ \\t]*=[^\\n]*(?:\\||\\(\\s*(?:#[^\\n]*)?$|\\\\\\s*$))', re.MULTILINE)

def _module_type_aliases(parsed_module: ParsedModule) -> tuple[tuple[str, str], ...]:
    if not (has_type_alias_import := ('TypeAlias' in (source := parsed_module.source))) and _MODULE_TYPE_ALIAS_LINE_RE.search(source) is None: return ()
    aliases: Mapping[str, str] | None = None
    assigned_counts: dict[str, int] = {}
    for statement in parsed_module.module.body:
        match statement:
            case ast.TypeAlias(name=ast.Name(id=name)): assigned_counts[name] = assigned_counts.get(name, 0) + 1
            case ast.AnnAssign(target=ast.Name(id=name)): assigned_counts[name] = assigned_counts.get(name, 0) + 1
            case ast.Assign(targets=targets):
                for target in targets:
                    if isinstance(target, ast.Name): assigned_counts[target.id] = assigned_counts.get(target.id, 0) + 1
    found: list[tuple[str, str]] = []
    for statement in parsed_module.module.body:
        match statement:
            case ast.TypeAlias(name=ast.Name(id=name), type_params=[], value=value) if assigned_counts[name] == 1: found.append((name, ast.unparse(value)))
            case ast.AnnAssign(target=ast.Name(id=name), annotation=annotation, value=ast.expr() as value) if assigned_counts[name] == 1 and has_type_alias_import:
                if (parts := ExpressionReference.decoded(annotation).attribute_chain):
                    if aliases is None: aliases = module_import_aliases(parsed_module)
                    if parts[0] in aliases and '.'.join((aliases[parts[0]], *parts[1:])) in TYPE_ALIAS_ANNOTATIONS: found.append((name, ast.unparse(value)))
            case ast.Assign(targets=[ast.Name(id=name)], value=value) if assigned_counts[name] == 1 and _is_type_union_expression(value): found.append((name, ast.unparse(value)))
    return tuple(found)

def _module_type_variable_names(parsed_module: ParsedModule) -> tuple[str, ...]:
    aliases = module_import_aliases(parsed_module)
    names: list[str] = []
    for statement in parsed_module.module.body:
        match statement:
            case ast.Assign(targets=targets, value=ast.Call(func=constructor)):
                if not (parts := ExpressionReference.decoded(constructor).attribute_chain) or parts[0] not in aliases: continue
                if '.'.join((aliases[parts[0]], *parts[1:])) in TYPE_VARIABLE_CONSTRUCTORS: names.extend((target.id for target in targets if isinstance(target, ast.Name)))
    return tuple(names)

def _compact_callable_member_declarations(node: ast.ClassDef, module_binding_snapshot: ModuleNominalBindingSnapshot) -> tuple[CompactCallableMemberDeclaration, ...]:
    declarations: list[CompactCallableMemberDeclaration] = []
    property_names: set[str] = set()
    for statement in FunctionDefinition.within(node.body):
        if module_binding_snapshot.decorated_by(statement, (OVERLOAD_DECORATOR,)) or any((isinstance(decorator, ast.Attribute) and isinstance(decorator.value, ast.Name) and (decorator.value.id in property_names) and (decorator.attr in PROPERTY_REDEFINITION_ATTRIBUTES) for decorator in statement.decorator_list)):
            continue
        reads_as_property = module_binding_snapshot.decorated_by(statement, PROPERTY_DECORATORS)
        is_staticmethod = False
        if reads_as_property:
            property_names.add(statement.name)
            binding_kind = 'property'
        elif module_binding_snapshot.decorated_by(statement, (CLASS_METHOD_DECORATOR,)): binding_kind = 'classmethod'
        elif module_binding_snapshot.decorated_by(statement, (STATIC_METHOD_DECORATOR,)):
            is_staticmethod = True
            binding_kind = 'staticmethod'
        else: binding_kind = 'instance'
        is_async = isinstance(statement, ast.AsyncFunctionDef)
        pos_args = (*statement.args.posonlyargs, *statement.args.args)
        call_pos_count = len(pos_args) if is_staticmethod else max(0, len(pos_args) - 1)
        min_call_args = max(0, call_pos_count - len(statement.args.defaults)) + sum((1 for default in statement.args.kw_defaults if default is None))
        max_call_args = None if bool(variadic_parameters(statement.args)) else call_pos_count + len(statement.args.kwonlyargs)
        parameter_annotations = tuple(((idx, param.arg, ast.unparse(ann)) for idx, param in enumerate((*pos_args, *statement.args.kwonlyargs)) for ann in declared_annotations(param)))
        declarations.extend(tuple((CompactAnnotatedProperty(statement.name, statement.lineno, ast.unparse(returns), parameter_annotations=parameter_annotations, binding_kind=binding_kind, is_coroutine=is_async, min_call_args=min_call_args, max_call_args=max_call_args) if reads_as_property else CompactAnnotatedMethod(statement.name, statement.lineno, ast.unparse(returns), is_async=is_async, parameter_annotations=parameter_annotations, binding_kind=binding_kind, is_coroutine=is_async, min_call_args=min_call_args, max_call_args=max_call_args) for returns in declared_annotations(statement))) or (CompactUnannotatedCallable(statement.name, statement.lineno, parameter_annotations=parameter_annotations, binding_kind=binding_kind, is_coroutine=is_async, min_call_args=min_call_args, max_call_args=max_call_args),))
    return tuple(declarations)

def _compact_init_attribute_annotations(node: ast.ClassDef) -> tuple[tuple[str, str], ...]:
    if len((init_defs := [statement for statement in FunctionDefinition.within(node.body) if statement.name == '__init__'])) != 1 or not (positional := (*(init_def := init_defs[0]).args.posonlyargs, *init_def.args.args)):
        return ()
    self_name = positional[0].arg
    annotations: dict[str, str] = {}
    ambiguous: set[str] = set()
    def walk(statements: Sequence[ast.stmt]) -> None:
        for stmt in statements:
            match stmt:
                case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=receiver), attr=attr), annotation=annotation) if receiver == self_name:
                    source = ast.unparse(annotation)
                    if (previous := annotations.get(attr)) is not None and previous != source: ambiguous.add(attr)
                    else: annotations[attr] = source
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): continue
                case _:
                    for field_value in ast.iter_child_nodes(stmt):
                        match field_value:
                            case ast.stmt(): walk((field_value,))
                            case ast.ExceptHandler(body=body) | ast.match_case(body=body): walk(body)
    walk(init_def.body)
    return tuple(((name, source) for name, source in annotations.items() if name not in ambiguous))

def _dotted_name_parts(expr: ast.expr) -> tuple[str, ...]:
    match expr:
        case ast.Name(id=name): return (name,)
        case ast.Attribute(value=value, attr=attr): return (*prefix, attr) if (prefix := _dotted_name_parts(value)) else ()
    return ()

def _compact_init_attribute_calls(node: ast.ClassDef) -> tuple[tuple[str, tuple[str, ...]], ...]:
    if len((init_defs := [statement for statement in FunctionDefinition.within(node.body) if statement.name == '__init__'])) != 1 or not (positional := (*(init_def := init_defs[0]).args.posonlyargs, *init_def.args.args)):
        return ()
    self_name = positional[0].arg
    init_locals: set[str] = {arg.arg for arg in (*positional, *init_def.args.kwonlyargs, *variadic_parameters(init_def.args))}
    def collect_locals(statements: Sequence[ast.stmt]) -> None:
        for stmt in statements:
            match stmt:
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                    init_locals.add(name)
                    continue
                case ast.Import(names=names) | ast.ImportFrom(names=names):
                    init_locals.update((alias.asname or alias.name.partition('.')[0] for alias in names if alias.name != '*'))
                    continue
                case _:
                    for child in ast.iter_child_nodes(stmt):
                        match child:
                            case ast.Name(id=name, ctx=ast.Store()): init_locals.add(name)
                            case ast.stmt(): collect_locals((child,))
                            case ast.ExceptHandler(name=str() as handler_name, body=body):
                                init_locals.add(handler_name)
                                collect_locals(body)
                            case ast.ExceptHandler(body=body): collect_locals(body)
                            case ast.match_case(body=body): collect_locals(body)
    collect_locals(init_def.body)
    calls: dict[str, tuple[str, ...]] = {}
    ambiguous: set[str] = set()
    def walk(statements: Sequence[ast.stmt]) -> None:
        for stmt in statements:
            match stmt:
                case ast.Assign(targets=targets, value=value):
                    callee_parts = _dotted_name_parts(value.func) if isinstance(value, ast.Call) else ()
                    for target in targets:
                        match target:
                            case ast.Attribute(value=ast.Name(id=receiver), attr=attr) if receiver == self_name:
                                if callee_parts and callee_parts[0] not in init_locals:
                                    if (previous := calls.get(attr)) is not None and previous != callee_parts: ambiguous.add(attr)
                                    else: calls[attr] = callee_parts
                                else: ambiguous.add(attr)
                case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=receiver), attr=attr)) if receiver == self_name: ambiguous.add(attr)
                case ast.AugAssign(target=ast.Attribute(value=ast.Name(id=receiver), attr=attr)) if receiver == self_name: ambiguous.add(attr)
                case ast.Delete(targets=targets):
                    for target in targets:
                        match target:
                            case ast.Attribute(value=ast.Name(id=receiver), attr=attr) if receiver == self_name: ambiguous.add(attr)
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef(): continue
                case _:
                    for field_value in ast.iter_child_nodes(stmt):
                        match field_value:
                            case ast.stmt(): walk((field_value,))
                            case ast.ExceptHandler(body=body) | ast.match_case(body=body): walk(body)
    walk(init_def.body)
    return tuple(((name, parts) for name, parts in calls.items() if name not in ambiguous))

def native_identity(value: Callable[..., object]) -> str: return f'{value.__module__}.{value.__qualname__}'

PROPERTY_DECORATOR = native_identity(property)
PROPERTY_DECORATORS = frozenset((PROPERTY_DECORATOR, native_identity(cached_property)))
"""The descriptors whose read is the decorated function's return."""
PROPERTY_REDEFINITION_ATTRIBUTES = frozenset((property.setter.__name__, property.deleter.__name__))
ABSTRACT_METHOD_DECORATOR = native_identity(abstractmethod)
FINAL_DECORATOR = native_identity(typing.final)
OVERLOAD_DECORATOR = native_identity(typing.overload)
STATIC_METHOD_DECORATOR = native_identity(staticmethod)
CLASS_METHOD_DECORATOR = native_identity(classmethod)
MAX_REEXPORTS: int = 8

@sheddable_lru_cache(maxsize=1024)
def _module(module_name: str, repo_root: Path | None) -> CompactModuleClassHeader | None:
    if (found := InstalledModule.family_items(module_name, CompactModuleClassHeaderFamily, repo_root=repo_root)) is None: return None
    projection, = found
    return projection

def installed_class_declarations_module(module_name: str, repo_root: Path | None=None) -> CompactModuleClassHeader | None: return _module(module_name, repo_root if repo_root is not None else InstalledModule.current_repo_root())

@sheddable_lru_cache(maxsize=2048)
def _stub(module_name: str, repo_root: Path | None) -> CompactModuleClassHeader | None:
    if (found := InstalledModule.family_items(module_name, CompactModuleClassHeaderFamily, stub=True, repo_root=repo_root)) is None: return None
    projection, = found
    return projection

def installed_class_declarations_stub(module_name: str, repo_root: Path | None=None) -> CompactModuleClassHeader | None: return _stub(module_name, repo_root if repo_root is not None else InstalledModule.current_repo_root())

@sheddable_lru_cache(maxsize=2048)
def _import_aliases_map(module_name: str, repo_root: Path | None) -> Mapping[str, str]: return dict(projection.import_aliases) if (projection := _module(module_name, repo_root)) is not None else {}

def import_aliases_map(module_name: str, repo_root: Path | None=None) -> Mapping[str, str]: return _import_aliases_map(module_name, repo_root if repo_root is not None else InstalledModule.current_repo_root())

def is_nominal_non_protocol_class(qualified_name: str, scan: CompactRepositoryPublicExposureIndex) -> bool:
    if qualified_name in {'builtins.object', 'typing.Any', 'typing_extensions.Any'}: return False
    protocol_names = frozenset(('typing.Protocol', 'typing_extensions.Protocol'))
    if (root := installed_class_declarations_declaration(qualified_name, scan)) is None: return False
    pending = [root]
    seen: set[str] = {root.symbol}
    while pending:
        for base_ref in pending.pop().base_references:
            if (base_name := base_ref.qualified_name) in protocol_names: return False
            if base_name == 'builtins.object' or base_name in seen: continue
            seen.add(base_name)
            if (resolved_base := installed_class_declarations_declaration(base_name, scan)) is not None: pending.append(resolved_base)
    return True

@sheddable_lru_cache(maxsize=1024)
def _module_lookup(module_name: str, repo_root: Path | None) -> tuple[dict[str, CompactIndexedClass], dict[str, str], tuple[CompactModuleStarImportOrigin, ...], frozenset[str]] | None:
    projection = _module(module_name, repo_root)
    return None if projection is None else ({declared.symbol: declared for declared in projection.classes}, dict(projection.import_aliases), projection.star_import_origins, frozenset((constant.qualified_name for constant in projection.field_declaration_constants if constant.value_call is None)))

@sheddable_lru_cache(maxsize=2048)
def _stub_aliases_map(module_name: str, repo_root: Path | None) -> Mapping[str, str]: return dict(stated.import_aliases) if (stated := _stub(module_name, repo_root)) is not None else {}

def _assigns_sys_modules_self(module: ast.Module) -> bool:
    for node in ast.walk(module):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                match target:
                    case ast.Subscript(value=ast.Attribute(value=ast.Name(id='sys'), attr='modules'), slice=ast.Name(id='__name__')): return True
    return False

def _nested_import_froms(statements: Sequence[ast.stmt]) -> list[ast.ImportFrom]:
    found: list[ast.ImportFrom] = []
    pending: list[ast.stmt] = list(reversed(statements))
    while pending:
        if isinstance((stmt := pending.pop()), ast.ImportFrom):
            found.append(stmt)
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)): continue
        pending.extend((child for child in reversed(list(ast.iter_child_nodes(stmt))) if isinstance(child, ast.stmt)))
    return found

@sheddable_lru_cache(maxsize=2048)
def _lazy_getattr_aliases(module_name: str, repo_root: Path | None) -> Mapping[str, str]:
    if (located := InstalledModule.located_source(module_name, repo_root=repo_root)) is None: return {}
    path, source = located
    if 'TYPE_CHECKING' not in source or ('__getattr__' not in source and 'sys.modules' not in source) or (parsed := InstalledModule.parse_located(path, module_name, source)) is None or (not (any((isinstance(statement, ast.FunctionDef) and statement.name == '__getattr__' for statement in parsed.module.body)) or _assigns_sys_modules_self(parsed.module))):
        return {}
    aliases: dict[str, str] = {}
    identity = parsed.module_path_identity
    for guard in TypeCheckingGuardProjection.from_module(parsed.module).guards:
        for statement in _nested_import_froms(guard.body):
            if (resolved_module := identity.resolve_import_from_module(imported_module=statement.module, level=statement.level)) is not None:
                for alias in statement.names:
                    if alias.name != '*': aliases[alias.asname or alias.name] = f'{resolved_module}.{alias.name}'
    return aliases

def lazy_getattr_aliases(module_name: str, repo_root: Path | None=None) -> Mapping[str, str]: return _lazy_getattr_aliases(module_name, repo_root if repo_root is not None else InstalledModule.current_repo_root())

_IDENTIFIER_RE: re.Pattern[str] = re.compile('[A-Za-z_]\\w*')

@cache
def _installed_source_presence(module_name: str, repo_root: Path | None) -> tuple[bool, frozenset[str]] | None:
    if (located := InstalledModule.located_source(module_name, repo_root=repo_root)) is None: return None
    _path, source = located
    if 'import *' in source: return (True, frozenset())
    tokens = set(_IDENTIFIER_RE.findall(source))
    if (stub_located := InstalledModule.located_source(module_name, stub=True, repo_root=repo_root)) is not None:
        _stub_path, stub_source = stub_located
        if 'import *' in stub_source: return (True, frozenset())
        tokens.update(_IDENTIFIER_RE.findall(stub_source))
    return (False, frozenset(tokens))

def _installed_source_may_provide(module_name: str, name: str, repo_root: Path | None) -> bool:
    if (presence := _installed_source_presence(module_name, repo_root)) is None: return False
    has_star, tokens = presence
    return has_star or name in tokens

def clear_caches() -> None:
    _module.cache_clear()
    _stub.cache_clear()
    _import_aliases_map.cache_clear()
    _module_lookup.cache_clear()
    _stub_aliases_map.cache_clear()
    _lazy_getattr_aliases.cache_clear()
    _installed_source_presence.cache_clear()

def installed_class_declarations_declaration(qualified_name: str, scan: CompactRepositoryPublicExposureIndex) -> CompactIndexedClass | None: return _declaration(qualified_name, scan, remaining_hops=MAX_REEXPORTS, visited=frozenset())

def _declaration(qualified_name: str, scan: CompactRepositoryPublicExposureIndex, *, remaining_hops: int, visited: frozenset[str]) -> CompactIndexedClass | None:
    modules = scan.module_projection_multiplicity
    seen = set(visited)
    current = qualified_name
    for hop in range(remaining_hops):
        if current in seen: return None
        seen.add(current)
        module_name, _dot, name = current.rpartition('.')
        if module_name in modules.ambiguous_handles: return None
        scan_lookup = scan.module_declaration_lookup(module_name)
        star_origins: tuple[CompactModuleStarImportOrigin, ...] = ()
        non_class_constants: frozenset[str] = frozenset()
        if scan_lookup is not None: classes_by_symbol, aliases = scan_lookup
        else:
            repo_root = scan.enclosing_repo_root or InstalledModule.current_repo_root()
            if (installed := (_module_lookup(module_name, repo_root) if module_name else None)) is None: return None
            classes_by_symbol, aliases, star_origins, non_class_constants = installed
        if (declared := classes_by_symbol.get(current)) is not None: return declared
        if current in non_class_constants: return None
        if (target := aliases.get(name)) is None and scan_lookup is None and ((target := _stub_aliases_map(module_name, repo_root).get(name)) is None):
            target = lazy_getattr_aliases(module_name, repo_root=repo_root).get(name)
        if target is None and scan_lookup is None and star_origins:
            if (next_hops := (remaining_hops - hop - 1)) > 0:
                frozen_seen = frozenset(seen)
                for origin in reversed(star_origins):
                    if not ((origin_module := origin.resolved_module_name) is None or (scan.module_declaration_lookup(origin_module) is None and (not _installed_source_may_provide(origin_module, name, repo_root)))) and (found := _declaration(f'{origin_module}.{name}', scan, remaining_hops=next_hops, visited=frozen_seen)) is not None:
                        return found
            return None
        if target is None or target == current: return None
        current = target
    return None

@dataclass(frozen=True)
class RegisteringMetaclassAuthority(Generic[ClassDeclarationT]):
    scanned: Mapping[str, ClassDeclarationT]
    exposure: CompactRepositoryPublicExposureIndex
    _suffix_index: _UniqueKnownSymbolSuffixIndex | None = field(default=None, repr=False, compare=False)
    registering: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    """`registers`, remembered per class symbol while ancestors are walked."""
    _inherits_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _stores_cache: dict[str, bool] = field(default_factory=dict, init=False, repr=False, compare=False)
    _declaration_cache: dict[tuple[CompactNominalReference, str], ClassDeclaration | None] = field(default_factory=dict, init=False, repr=False, compare=False)
    MAX_ANCESTORS: ClassVar[int] = 64
    @cached_property
    def suffix_index(self) -> _UniqueKnownSymbolSuffixIndex: return self._suffix_index if self._suffix_index is not None else _unique_known_symbol_by_suffix(frozenset(self.scanned))
    def registers(self, declaration: ClassDeclaration) -> bool:
        if not declaration.registry_facts.metaclass_references: return False
        pending = [(reference, declaration.module_name) for reference in declaration.registry_facts.metaclass_references]
        seen: set[str] = set()
        for _step in range(self.MAX_ANCESTORS):
            if not pending: break
            reference, module_name = pending.pop()
            if (found := self.declaration_for(reference, module_name)) is None or found.symbol in seen: continue
            seen.add(found.symbol)
            if found.registry_facts.stores_created_class: return True
            pending.extend(((base, found.module_name) for base in found.registry_facts.base_references))
        return False
    def is_registry_family(self, declaration: ClassDeclaration) -> bool: return self.registers_remembered(declaration) or self.inherits_registering(declaration) or self.stores_subclasses(declaration)
    def registry_family_key_type_name(self, declaration: CompactIndexedClass) -> str | None:
        return next((key_type_name for reference, key_type_name in zip(declaration.base_references, declaration.base_key_type_names, strict=True) if key_type_name is not None and (found := self.declaration_for(reference, declaration.module_name)) is not None and self.is_registry_family(found)), None)
    def inherits_registering(self, declaration: ClassDeclaration) -> bool:
        if (cached := self._inherits_cache.get((symbol := declaration.symbol))) is not None: return cached
        answer = self._inherits_registering_recursive(declaration, {symbol}, 0)
        self._inherits_cache[symbol] = answer
        return answer
    def _inherits_registering_recursive(self, declaration: ClassDeclaration, visiting: set[str], depth: int) -> bool:
        if depth >= self.MAX_ANCESTORS: return bool(declaration.registry_facts.base_references)
        for base in declaration.registry_facts.base_references:
            if (found := self.declaration_for(base, declaration.module_name)) is None or found.symbol in visiting: continue
            if self.registers_remembered(found): return True
            if (cached := self._inherits_cache.get(found.symbol)) is not None:
                if cached: return True
                continue
            visiting.add(found.symbol)
            found_inherits = self._inherits_registering_recursive(found, visiting, depth + 1)
            visiting.discard(found.symbol)
            if depth + 1 < self.MAX_ANCESTORS: self._inherits_cache[found.symbol] = found_inherits
            if found_inherits: return True
        return False
    def stores_subclasses(self, declaration: ClassDeclaration) -> bool:
        if (cached := self._stores_cache.get((symbol := declaration.symbol))) is not None: return cached
        answer = declaration.registry_facts.stores_subclass or self._stores_subclasses_recursive(declaration, {symbol}, 0)
        self._stores_cache[symbol] = answer
        return answer
    def _stores_subclasses_recursive(self, declaration: ClassDeclaration, visiting: set[str], depth: int) -> bool:
        if depth >= self.MAX_ANCESTORS: return bool(declaration.registry_facts.base_references)
        for base in declaration.registry_facts.base_references:
            if (found := self.declaration_for(base, declaration.module_name)) is None or found.symbol in visiting: continue
            if (cached := self._stores_cache.get(found.symbol)) is not None:
                if cached: return True
                continue
            if found.registry_facts.stores_subclass:
                self._stores_cache[found.symbol] = True
                return True
            visiting.add(found.symbol)
            found_stores = self._stores_subclasses_recursive(found, visiting, depth + 1)
            visiting.discard(found.symbol)
            if depth + 1 < self.MAX_ANCESTORS: self._stores_cache[found.symbol] = found_stores
            if found_stores: return True
        return False
    def registers_remembered(self, declaration: ClassDeclaration) -> bool:
        if declaration.symbol not in self.registering: self.registering[declaration.symbol] = self.registers(declaration)
        return self.registering[declaration.symbol]
    def some_ancestor(self, declaration: ClassDeclaration, holds: Callable[[ClassDeclaration], bool]) -> bool:
        pending = [(base, declaration.module_name) for base in declaration.registry_facts.base_references]
        seen: set[str] = set()
        for _step in range(self.MAX_ANCESTORS):
            if not pending: break
            reference, module_name = pending.pop()
            if (found := self.declaration_for(reference, module_name)) is None or found.symbol in seen: continue
            seen.add(found.symbol)
            if holds(found): return True
            pending.extend(((base, found.module_name) for base in found.registry_facts.base_references))
        return bool(pending)
    def declaration_for(self, reference: CompactNominalReference, module_name: str) -> ClassDeclaration | None:
        if (key := (reference, module_name)) in self._declaration_cache: return self._declaration_cache[key]
        if (symbol := CompactClassFamilyIndexBuilder._resolved_bound_symbol(reference, module_name, self.scanned, self.suffix_index)) is not None:
            found: ClassDeclaration | None = self.scanned[symbol]
            self._declaration_cache[key] = found
            return found
        if (qualified_name := reference.settled_qualified_name(self, module_name)) is None:
            self._declaration_cache[key] = None
            return None
        installed = installed_class_declarations_declaration(qualified_name, self.exposure)
        found = None if installed is None else self.scanned.get(installed.symbol, installed)
        self._declaration_cache[key] = found
        return found
    def star_settled_name(
        self, reference: CompactNominalReference, module_name: str
    ) -> str | None:
        root, *rest = reference.source_parts
        projection = self.exposure.projections_by_module_name.get(module_name)
        settlement = self.exposure.star_settlement(
            module_name,
            root,
            None if projection is None else dict(projection.import_aliases).get(root),
        )
        # settled_qualified_name's str | None protocol.
        return next(
            (
                ".".join((binding, *rest))
                for _, binding in StarSettlements.keyed(((root, settlement),)).settled
            ),
            None,
        )
    def resolved(self) -> dict[str, ClassDeclarationT]: return {symbol: declaration.with_registering_metaclass(self) for symbol, declaration in self.scanned.items()}

@dataclass
class ClassCreationOrderProof:
    metaclasses: RegisteringMetaclassAuthority[CompactIndexedClass]
    stores_bases: bool
    MAX_METACLASS_ANCESTORS: ClassVar[int] = 64
    def keeps_order(self, declaration: CompactIndexedClass, ancestry: tuple[CompactIndexedClass, ...]) -> bool:
        try: self.require_order(ancestry)
        except NeedsInput: return False
        return True
    def require_order(self, ancestry: tuple[CompactIndexedClass, ...]) -> None:
        if self.stores_bases: raise NeedsInput('the scan stores a `__bases__`, so no declared order is proved to be the created one', NeededInput.PROOF)
        self._walk(ancestry)
    def bindings(self, ancestry: tuple[CompactIndexedClass, ...]) -> CreationBindings:
        try: walked = self._walk(ancestry)
        except NeedsInput: return CreationBindings(computed=True)
        hooks = NO_BINDINGS
        for indexed in ancestry:
            hooks |= indexed.registry_facts.subclass_hook_bindings
            if any(
                member.is_assigned_hook_in(CLASS_METHOD_OWNERSHIP_HOOK_NAMES)
                for member in indexed.direct_member_declarations
            ):
                # A hook bound by assignment runs code NRA does not read.
                hooks |= CreationBindings(computed=True)
        return walked | hooks
    def _walk(self, ancestry: tuple[CompactIndexedClass, ...]) -> CreationBindings:
        pending = [(reference, indexed.module_name) for indexed in ancestry for reference in indexed.registry_facts.metaclass_references]
        found_bindings = NO_BINDINGS
        modelled = False
        seen: set[str] = set()
        for _step in range(self.MAX_METACLASS_ANCESTORS):
            if not pending: break
            reference, module_name = pending.pop()
            if (qualified := reference.settled_qualified_name(self.metaclasses, module_name)) in MODELLED_METACLASSES:
                modelled |= qualified == AUTO_REGISTER_META
                continue
            if (metaclass := self.metaclasses.declaration_for(reference, module_name)) is None:
                if len(reference.source_parts) == 1 and InstalledModule.is_stub_c_extension_metaclass_alias(reference.source_parts[0], module_name): continue
                raise NeedsInput(f"metaclass `{qualified or '.'.join(reference.source_parts)}` has no source-backed creation proof or authenticated compiled construction/effect contract; resolve its original factory binding before claiming created order", NeededInput.PROOF)
            if metaclass.symbol in seen: continue
            seen.add(metaclass.symbol)
            if metaclass.symbol in MODELLED_METACLASSES:
                modelled |= metaclass.symbol == AUTO_REGISTER_META
                continue
            if not metaclass.registry_facts.keeps_bases: raise NeedsInput(f'metaclass `{metaclass.symbol}` may change the bases it hands `type.__new__`, or defines `mro`', NeededInput.PROOF)
            found_bindings |= metaclass.registry_facts.metaclass_bindings
            pending.extend(((base, metaclass.module_name) for base in metaclass.registry_facts.base_references))
        else:
            if pending: raise NeedsInput(f'the metaclass ancestry is deeper than {self.MAX_METACLASS_ANCESTORS} classes', NeededInput.PROOF)
        if modelled:
            found_bindings |= MODELLED_BINDINGS
            keys = found_bindings.key_attributes | frozenset((key for indexed in ancestry if (key := indexed.autoregister_registry_key_attr_name) is not None))
            if not keys: found_bindings |= CreationBindings(computed=True)
            found_bindings |= CreationBindings(key_attributes=keys)
        return found_bindings

@dataclass(frozen=True)
class CompactClassFamilyIndexBuilder:
    projections: Sequence[CompactModuleClassHeader]
    def build(self) -> CompactClassFamilyIndex:
        raw_records = tuple((record for projection in repository_settled_projections(tuple(self.projections)) for record in projection.classes))
        records = tuple(UniqueIdentityIndexAuthority.unambiguous_declarations_by_handle(raw_records, lambda record: record.symbol).values())
        known_symbols = frozenset((record.symbol for record in records))
        unique_symbols_by_suffix = _unique_known_symbol_by_suffix(known_symbols)
        classes_by_symbol = {record.symbol: record.with_resolved_base_symbols(tuple((resolved for reference in record.base_references if (resolved := self._resolved_bound_symbol(reference, record.module_name, known_symbols, unique_symbols_by_suffix)) is not None))) for record in records}
        has_duplicates = len(raw_records) != len(records)
        duplicate_file_paths_by_qualname: dict[str, tuple[str, ...]] = {}
        if has_duplicates:
            by_qualname: dict[str, set[str]] = {}
            for record in raw_records:
                if record.symbol not in known_symbols: by_qualname.setdefault(record.qualname, set()).add(record.file_path)
            duplicate_file_paths_by_qualname = {qualname: tuple(sorted(paths)) for qualname, paths in by_qualname.items()}
        return CompactClassFamilyIndex(classes_by_symbol=RegisteringMetaclassAuthority(classes_by_symbol, CompactRepositoryPublicExposureIndex(tuple(self.projections)), _suffix_index=unique_symbols_by_suffix).resolved(), duplicate_file_paths_by_qualname=duplicate_file_paths_by_qualname, _has_duplicate_symbols=has_duplicates)
    @staticmethod
    def _resolved_bound_symbol(reference: CompactNominalReference, module_name: str, known_symbols: frozenset[str] | dict[str, CompactIndexedClass], unique_symbols_by_suffix: _UniqueKnownSymbolSuffixIndex) -> str | None:
        return candidate if (candidate := '.'.join(reference.resolved_parts)) in known_symbols else reference.known_symbol_beyond(candidate, module_name, known_symbols, unique_symbols_by_suffix)
    @staticmethod
    def _resolved_symbol(parts: tuple[str, ...], module_name: str, import_aliases_by_module_name: dict[str, dict[str, str]], known_symbols: frozenset[str] | dict[str, CompactIndexedClass], unique_symbols_by_name: dict[str, str], allow_unique_unqualified: bool=True, unique_symbols_by_suffix: _UniqueKnownSymbolSuffixIndex | None=None) -> str | None:
        import_aliases = import_aliases_by_module_name.get(module_name, {})
        first, *rest = parts
        if (alias_target := import_aliases.get(first)) is not None:
            if (candidate := followed_reexports('.'.join((alias_target, *rest)) if rest else alias_target, import_aliases_by_module_name)) in known_symbols: return candidate
            if (unique_by_suffix := unique_symbols_by_suffix) is None: unique_by_suffix = _unique_known_symbol_by_suffix(frozenset(known_symbols))
            if (match := unique_by_suffix.root_relative_match(candidate)) is not None: return match
        return qualified if (qualified := '.'.join(parts)) in known_symbols else module_local if (module_local := '.'.join((module_name, *parts))) in known_symbols else unique_symbols_by_name.get(parts[0]) if allow_unique_unqualified and len(parts) == 1 else None

@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _compact_class_family_index_by_module_ids() -> dict[tuple[int, ...], tuple[tuple[ParsedModule, ...], CompactClassFamilyIndex]]: return {}

def _compact_class_family_index_from_modules(modules: tuple[ParsedModule, ...]) -> CompactClassFamilyIndex:
    if (cached_mod := (mod_cache := _compact_class_family_index_by_module_ids()).get((mod_key := tuple((id(m) for m in modules))))) is not None and cached_mod[0] == modules: return cached_mod[1]
    cache_dir = ParsedModule.first_family_cache_dir(modules)
    cache_ctx = nullcontext() if cache_dir is None else InstalledModule.cached_if_unset(cache_dir)
    with suspend_cyclic_gc(), cache_ctx: built = build_compact_class_family_index(CompactModuleClassHeader.from_modules(modules))
    mod_cache[mod_key] = (modules, built)
    return built

@ScanCache.cached_for_families(CompactModuleClassProjectionFamily)
def _compact_class_family_index_by_projection_ids() -> dict[tuple[int, ...], tuple[tuple[CompactModuleClassHeader, ...], frozenset[int], CompactClassFamilyIndex]]: return {}

def _remember_compact_class_family_index(projections: tuple[CompactModuleClassHeader, ...], index: CompactClassFamilyIndex) -> None:
    key = tuple((id(projection) for projection in projections))
    entry = (projections, frozenset(key), index)
    if ScanCache.active() is not None: _compact_class_family_index_by_projection_ids()[key] = entry
    if ResidentRepoStore.is_enabled(): ResidentRepoStore.put_class_family_index(key, entry)

def _best_base_class_family_index(key: tuple[int, ...], candidates: Iterable[tuple[tuple[CompactModuleClassHeader, ...], frozenset[int], CompactClassFamilyIndex]]) -> tuple[tuple[CompactModuleClassHeader, ...], CompactClassFamilyIndex] | None:
    key_len = len(key)
    max_diff = max(64, min(key_len // 4, 256))
    best_diff = max_diff + 1
    best_entry: tuple[tuple[CompactModuleClassHeader, ...], CompactClassFamilyIndex] | None = None
    for base_projs, base_ids, base_index in candidates:
        if not abs(key_len - len(base_projs)) > max_diff and (diff_count := sum((1 for item_id in key if item_id not in base_ids))) < best_diff:
            best_diff = diff_count
            best_entry = (base_projs, base_index)
            if diff_count == 0: break
    return best_entry

@ScanCache.scope()
def build_compact_class_family_index(projections: Sequence[CompactModuleClassHeader]) -> CompactClassFamilyIndex:
    active_scan = ScanCache.active() is not None
    resident = ResidentRepoStore.is_enabled()
    if active_scan or resident:
        key = tuple((id(projection) for projection in projections))
        if (cache := (_compact_class_family_index_by_projection_ids() if active_scan else None)) is not None and (cached := cache.get(key)) is not None: return cached[2]
        if resident and (res_hit := ResidentRepoStore.get_class_family_index(key)) is not None:
            res_index = cast(CompactClassFamilyIndex, res_hit[2])
            if cache is not None: cache[key] = (cast(tuple[CompactModuleClassHeader, ...], res_hit[0]), res_hit[1], res_index)
            return res_index
        base_candidates: list[tuple[tuple[CompactModuleClassHeader, ...], frozenset[int], CompactClassFamilyIndex]] = list(cache.values()) if cache else []
        if resident: base_candidates.extend(((cast(tuple[CompactModuleClassHeader, ...], item[0]), item[1], cast(CompactClassFamilyIndex, item[2])) for item in ResidentRepoStore.iter_class_family_indexes()))
        if (best_entry := (_best_base_class_family_index(key, base_candidates) if base_candidates else None)) is not None:
            base_projs, base_index = best_entry
            return base_index.projected(base_projs, projections if isinstance(projections, tuple) else tuple(projections))
    built = SequenceViews.of(projections).view(_built_class_family_index)
    if active_scan or resident: _remember_compact_class_family_index(projections if isinstance(projections, tuple) else tuple(projections), built)
    return built

def _built_class_family_index(projections: Sequence[CompactModuleClassHeader]) -> CompactClassFamilyIndex: return CompactClassFamilyIndexBuilder(projections).build()
CompactClassReferenceResolver = declare_record('CompactClassReferenceResolver', [('import_aliases_by_module_name', 'dict[str, dict[str, str]]'), ('known_symbols', 'dict[str, CompactIndexedClass]'), ('unique_symbols_by_name', 'dict[str, str]'), ('unique_symbols_by_suffix', '_UniqueKnownSymbolSuffixIndex')], namespace={'from_index': classmethod(lambda cls, projections, class_index: cls(import_aliases_by_module_name={projection.module_name: dict(projection.import_aliases) for projection in projections}, known_symbols=class_index.classes_by_symbol, unique_symbols_by_name=class_index.unique_symbols_by_name, unique_symbols_by_suffix=class_index.unique_symbols_by_suffix)), 'symbol_for': lambda self, *, module_name, reference_parts, allow_unique_unqualified=True: CompactClassFamilyIndexBuilder._resolved_symbol(reference_parts, module_name, self.import_aliases_by_module_name, self.known_symbols, self.unique_symbols_by_name, allow_unique_unqualified, self.unique_symbols_by_suffix)})

@dataclass(frozen=True)
class CompactClassMappingKeyAuthority(MappingKeyResolverABC[CompactIndexedClass]):
    projections: Sequence[CompactModuleClassProjection]
    class_index: CompactClassFamilyIndex
    @cached_property
    def class_reference_resolver(self) -> CompactClassReferenceResolver: return CompactClassReferenceResolver.from_index(self.projections, self.class_index)
    def _lexical_mapping_key(self, reference: LexicalValueReference, context: CompactIndexedClass) -> Hashable:
        if len(reference.attribute_path) != 1: raise ValueError('Mapping key reference requires one declaration member')
        if (declaration := (None if (symbol := self.class_reference_resolver.symbol_for(module_name=context.module_name, reference_parts=(reference.root_name,), allow_unique_unqualified=False)) is None else self.class_index.class_for(symbol))) is None:
            raise ValueError('Mapping key declaration semantics remain unproved')
        return declaration.enum_declaration.require_mapping_key(reference.attribute_path[0])

def _single_assignment_target_name(node: ast.Assign | ast.AnnAssign) -> str | None:
    if isinstance(node, ast.Assign):
        if len(node.targets) != 1: return None
        target = node.targets[0]
    else: target = node.target
    return target.id if isinstance(target, ast.Name) else None
