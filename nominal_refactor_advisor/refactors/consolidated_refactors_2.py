from __future__ import annotations
import ast
import builtins
import re
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.ast_field_decoders import ParameterAnnotations, declared_annotations
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.ast_tools import walk_function_body_nodes
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex, IndexedClass, ModuleClassReferenceResolver
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_declaration_source import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord, StringArrayPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextReplacement, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_statement_source import StatementDeletionSource
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.models import MappingMetrics, RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import DataclassPayloadProjectionConcept
from nominal_refactor_advisor.refactors.autoregister import AutoRegisterClassRegistryConcept
from nominal_refactor_advisor.refactors.class_member_authority import ClassMemberMoveProofContext, ClassMemberPromotionStatement
from nominal_refactor_advisor.refactors.dataclass_projection import _dataclass_instance_field_projection_owner_has_nominal_authority_type, DataclassAuthorityMappingRecipeBuilder, DataclassPayloadAuthorityTarget, DataclassProjectionBoundary, DataclassesModuleReference, SourceDerivedDataclassProjection, SourceDerivedDataclassProjectionOperation, SourceDerivedDataclassProjectionRecipeParts, DataclassFieldNameValuePairsProjectionTarget, ReorderedDataclassPayloadProjection
from nominal_refactor_advisor.refactors.function_projection_targets import DictProjectionTarget, FunctionReturnProjectionTarget, ResolvedFunctionProjectionTarget, ReturnDictFieldValueExtractor, assigned_dict_statement_at_line, from_assigned_dict_location, from_statement_node, return_dict_projection_target_authority_from_function_location
from nominal_refactor_advisor.refactors.mapping_read_decode import (
    SemanticMirrorBuilderOutcome,
    _immutable_constant_repr,
    _import_edit_for_class,
    _name_conflicts_in_module,
)
from nominal_refactor_advisor.refactors.semantic_mirror import RegistrationSemanticMirrorRecipeBuilder, SemanticMirrorImportBoundary, SemanticMirrorOperationTargets, SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.semantic_algebra import DirectedGraph
from nominal_refactor_advisor.semantic_descent import AutoRegisterClassAuthority, SemanticAuthorityKind
from typing import ClassVar
from functools import partial

@dataclass(frozen=True)
class DataclassFieldNameCollectionProjectionDerivation(SourceDerivedDataclassProjection[DataclassFieldNameValuePairsProjectionTarget]):
    dataclasses_reference: DataclassesModuleReference
    @classmethod
    def from_context(cls, context, authority_reference, projection_reference): return DataclassProjectionBoundary.from_context(context, authority_reference, projection_reference).require_existing_runtime_authority(context, cls)
    @staticmethod
    def projection_replacement(context, authority, projection, dataclasses_reference): return None if (offsets := SourceTextGeometry((source := context.sources_by_file_path[projection.source_path])).node_offsets(projection.collection_node)) is None else None if (replacement_span := SourceTextSpan.from_offsets(offsets)).contains_comment(source) else replacement_span.replacement(source, projection.derived_source(dataclasses_reference, authority))
@dataclass(frozen=True, kw_only=True)
class DeriveDataclassFieldNameCollectionProjectionOperation(SourceDerivedDataclassProjectionOperation[DataclassFieldNameValuePairsProjectionTarget]):
    derivation_cls = DataclassFieldNameCollectionProjectionDerivation
@dataclass(frozen=True, kw_only=True)
class DataclassFieldNameCollectionProjectionMappingRecipeBuilder(DataclassAuthorityMappingRecipeBuilder[DataclassFieldNameValuePairsProjectionTarget, SourceDerivedDataclassProjectionRecipeParts[DataclassFieldNameValuePairsProjectionTarget]], DataclassPayloadProjectionConcept):
    finding: RefactorFinding
    projection_label = 'dataclass field-name projection'
    rejection_requirement = 'one local tuple or list that exhaustively names direct dataclass fields in declaration order, with the authority already available at runtime'
    operation_cls = DeriveDataclassFieldNameCollectionProjectionOperation
    def projection_shape_is_applicable(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> bool:
        function = ResolvedFunctionProjectionTarget.from_source_line(self, source_path=source_path, line=seed.projection.line)
        return function is not None and any((DataclassFieldNameValuePairsProjectionTarget.bound_collection(statement, seed.projection.subject_symbol, seed.projection.line) for statement in ast.walk(function.node)))
    def projection_target(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> DataclassFieldNameValuePairsProjectionTarget | None:
        return DataclassFieldNameValuePairsProjectionTarget.from_binding_location(self, source_path=source_path, binding_name=seed.projection.subject_symbol, line=seed.projection.line, field_names=frozenset(self.finding.metrics.plan_field_names))
@dataclass(frozen=True)
class DataclassPayloadProjectionCandidate:
    projection: DictProjectionTarget
    field_run: ReorderedDataclassPayloadProjection
    dataclasses_reference: DataclassesModuleReference
    source_replacement: SourceTextReplacement
@dataclass(frozen=True)
class DataclassPayloadProjectionDerivation(SourceDerivedDataclassProjection[DictProjectionTarget]):
    field_run: ReorderedDataclassPayloadProjection
    dataclasses_reference: DataclassesModuleReference
    @classmethod
    def from_context(cls, context: CodemodSelectorContext, authority_reference: SourceRewriteTarget, projection_reference: SourceRewriteTarget) -> DataclassPayloadProjectionDerivation:
        boundary = DataclassProjectionBoundary.from_context(context, authority_reference, projection_reference)
        candidates = tuple((candidate for node in walk_function_body_nodes(boundary.function.node.body) if isinstance(node, ast.Return | ast.Assign | ast.AnnAssign) and isinstance(node.value, ast.Dict) if (candidate := cls.candidate_from_statement(context, boundary.authority, boundary.function, node, boundary.authority_import_source)) is not None))
        if len(candidates) != 1: raise ValueError(f'Dataclass authority and projection function must expose exactly one exhaustive dict projection; found {len(candidates)}')
        candidate = candidates[0]
        return cls(authority=boundary.authority, projection=candidate.projection, source_replacement=candidate.source_replacement, import_sources=tuple((import_source for import_source in (boundary.authority_import_source, candidate.dataclasses_reference.import_source) if import_source is not None)), field_run=candidate.field_run, dataclasses_reference=candidate.dataclasses_reference)
    @classmethod
    def candidate_from_statement(cls, context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, function: ResolvedFunctionProjectionTarget, statement: ast.Return | ast.Assign | ast.AnnAssign, authority_import_source: str | None) -> DataclassPayloadProjectionCandidate | None:
        if (projection := from_statement_node(function, statement, authority.field_names)) is None: return None
        field_run = ReorderedDataclassPayloadProjection.from_targets(authority, projection)
        dataclasses_reference = DataclassesModuleReference.from_projection(context, projection)
        if field_run is None or dataclasses_reference is None or (not _dataclass_instance_field_projection_owner_has_nominal_authority_type(field_run.instance, context, authority, projection, authority_import_source)): return None
        return None if (source_replacement := cls._payload_replacement(context, authority, projection, field_run, dataclasses_reference)) is None else DataclassPayloadProjectionCandidate(projection=projection, field_run=field_run, dataclasses_reference=dataclasses_reference, source_replacement=source_replacement)
    @staticmethod
    def _payload_replacement(context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, projection: DictProjectionTarget, field_run: ReorderedDataclassPayloadProjection, dataclasses_reference: DataclassesModuleReference) -> SourceTextReplacement | None:
        source = context.sources_by_file_path[projection.source_path]
        geometry = SourceTextGeometry(source)
        replacement_span = field_run.replacement_span(geometry)
        owner_source = geometry.segment_for_node(field_run.instance)
        return None if replacement_span is None or owner_source is None or replacement_span.contains_comment(source) else None if (replacement_source := field_run.render_replacement_source(geometry, authority, dataclasses_reference, owner_source)) is None else replacement_span.replacement(source, replacement_source)
@dataclass(frozen=True, kw_only=True)
class DeriveDataclassPayloadProjectionOperation(SourceDerivedDataclassProjectionOperation[DictProjectionTarget]):
    derivation_cls = DataclassPayloadProjectionDerivation
@dataclass(frozen=True, kw_only=True)
class DataclassPayloadProjectionMappingRecipeBuilder(ReturnDictFieldValueExtractor, DataclassAuthorityMappingRecipeBuilder[DictProjectionTarget, SourceDerivedDataclassProjectionRecipeParts[DictProjectionTarget]], DataclassPayloadProjectionConcept):
    finding: RefactorFinding
    projection_label = 'dataclass payload projection'
    executable_recipe_label = 'executable instance-field recipe'
    rejection_requirement = 'one contiguous, exhaustive, declaration-ordered run with at least one direct field read from a nominally typed authority instance'
    operation_cls = DeriveDataclassPayloadProjectionOperation
    def rejection_reason(self) -> str:
        if not isinstance(self.finding.metrics, MappingMetrics): return 'dataclass payload projection requires mapping metrics'
        if (seed := SemanticMirrorRecipeSeedLocations.from_finding(self.finding)) is None: return 'dataclass payload projection requires projection and authority locations'
        return 'dataclass payload projection requires source-index-resolved files' if (import_boundary := SemanticMirrorImportBoundary.from_seed(seed, self)) is None else 'dataclass payload projection import would create a module cycle' if import_boundary.import_would_create_cycle(self) else super().rejection_reason()
    def projection_shape_is_applicable(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> bool:
        return True if (function_return := FunctionReturnProjectionTarget.from_return_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line)) is not None and isinstance(function_return.return_node.value, ast.Dict) else (function := ResolvedFunctionProjectionTarget.from_source_line(self, source_path=source_path, line=seed.projection.line)) is not None and assigned_dict_statement_at_line(function, seed.projection.line) is not None
    def projection_target(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> DictProjectionTarget | None:
        return_target = return_dict_projection_target_authority_from_function_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line, field_names=self.finding.metrics.plan_field_names)
        return return_target if return_target is not None else from_assigned_dict_location(self, source_path=source_path, line=seed.projection.line, field_names=self.finding.metrics.plan_field_names)
_CAMEL_BOUNDARY_RE = re.compile('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
@dataclass(frozen=True)
class FamilyCollectionProjectionSpec(CodemodPayloadRecord):
    file_path: str
    line: int
    symbol: str
_INLINE_PROJECTION_SUFFIXES = frozenset((':for', ':return', ':if'))
_ENUM_BASE_NAMES = frozenset(('Enum', 'StrEnum', 'IntEnum'))
@dataclass(frozen=True, kw_only=True)
class _CollectionShape(ABC):
    def allows_unknown_order(self, *, order_independent: bool) -> bool: return order_independent
    _fn_wrap_expr: object = None
    _fn_comprehension_expr: object = None
    def matches_items(self, items: tuple[str, ...], expected: tuple[str, ...], *, order_independent: bool=False) -> bool: return len(items) == len(expected) and set(items) == set(expected) if order_independent else items == expected
    def wrap_expr(self, base_expr: str, *, already_tuple: bool) -> str:
        if self._fn_wrap_expr is not None: return self._fn_wrap_expr(base_expr, already_tuple=already_tuple)
        raise NotImplementedError
    def comprehension_expr(self, generator_clause: str) -> str:
        if self._fn_comprehension_expr is not None: return self._fn_comprehension_expr(generator_clause)
        raise NotImplementedError
    def __call__(self): return self
_TupleShape = _CollectionShape(_fn_wrap_expr=lambda base_expr, *, already_tuple: base_expr if already_tuple else f'tuple({base_expr})', _fn_comprehension_expr=lambda generator_clause: f'tuple({generator_clause})')
_ListShape = _CollectionShape(_fn_wrap_expr=lambda base_expr, *, already_tuple: f'list({base_expr})', _fn_comprehension_expr=lambda generator_clause: f'[{generator_clause}]')
class _SetShape(_CollectionShape):
    def wrap_expr(self, base_expr, *, already_tuple): return f'set({base_expr})'
    def comprehension_expr(self, generator_clause): return f'{{{generator_clause}}}'

    def allows_unknown_order(self, *, order_independent): return True

    def matches_items(self, items, expected, *, order_independent=False): return len(items) == len(expected) and set(items) == set(expected)
class _FrozensetShape(_CollectionShape):
    def wrap_expr(self, base_expr, *, already_tuple): return f'frozenset({base_expr})'
    def comprehension_expr(self, generator_clause): return f'frozenset({generator_clause})'

    def allows_unknown_order(self, *, order_independent): return True

    def matches_items(self, items, expected, *, order_independent=False): return len(items) == len(expected) and set(items) == set(expected)
@dataclass(frozen=True)
class _FamilyMemberFact:
    class_name: str
    key_name: str
    string_attrs: tuple[tuple[str, str], ...]
    @classmethod
    def from_descendant(cls, desc, *, key_name, attrs): return cls(class_name=desc.simple_name, key_name=key_name, string_attrs=tuple(sorted(attrs.items())))
@dataclass(frozen=True, kw_only=True)
class _ClosedFamilyModel(ABC):
    authority_name: str
    authority_file_path: str
    members: tuple[_FamilyMemberFact, ...]
    last_member_end_line_by_file: tuple[tuple[str, int], ...]
    member_class_names: frozenset[str]
    member_file_paths: frozenset[str]
    cross_file_order_unknown: bool = False
    def last_end_line_in(self, file_path: str) -> int: return next((end_line for path, end_line in self.last_member_end_line_by_file if path == file_path), 0)
    def ordered_keys(self) -> tuple[str, ...]: return tuple((member.key_name for member in self.members))
    def ordered_class_names(self) -> tuple[str, ...]: return tuple((member.class_name for member in self.members))
    def required_imports(self) -> tuple[tuple[str, str], ...]: return ((self.authority_file_path, self.authority_name),)
    def derive_keys_expr(self, shape: _CollectionShape) -> str: return shape.wrap_expr(self.keys_expr(), already_tuple=self.keys_already_tuple)
    def derive_classes_expr(self, shape: _CollectionShape) -> str: return shape.wrap_expr(self.classes_expr(), already_tuple=self.classes_already_tuple)
    def derive_uniform_dict_expr(self, const_repr: str) -> str: return f'{{key: {const_repr} for key in {self.keys_expr()}}}'
    def derive_canonical_dict_expr(self, dict_keys: tuple[str, ...], const_repr: str) -> str | None: return self._fn_derive_canonical_dict_expr(dict_keys, const_repr) if self._fn_derive_canonical_dict_expr is not None else self.derive_uniform_dict_expr(const_repr) if dict_keys == self.ordered_keys() else None
    def derive_canonical_keys_expr(self, shape: _CollectionShape, items: tuple[str, ...], *, order_independent: bool=False) -> str | None: return self._fn_derive_canonical_keys_expr(shape, items, order_independent=order_independent) if self._fn_derive_canonical_keys_expr is not None else self.derive_keys_expr(shape) if shape.matches_items(items, self.ordered_keys(), order_independent=order_independent) else None
    def derive_uniform_class_dict_expr(self, const_repr: str) -> str: return f'{{member: {const_repr} for member in {self.classes_expr()}}}'
    def derive_class_names_expr(self, shape: _CollectionShape) -> str: return shape.comprehension_expr(f'member.__name__ for member in {self.classes_expr()}')
    def accepts_collection_shape(self, shape: _CollectionShape, *, order_independent: bool) -> bool: return not self.cross_file_order_unknown or shape.allows_unknown_order(order_independent=order_independent)
    def derive_member_collection_expr(self, value_expr: ast.expr, *, order_independent: bool=False) -> str | None:
        ordered_classes = self.ordered_class_names()
        if (name_coll := _extract_name_collection(value_expr)) is not None:
            shape, names = name_coll
            if self.accepts_collection_shape(shape, order_independent=order_independent) and shape.matches_items(names, ordered_classes, order_independent=order_independent): return self.derive_classes_expr(shape)
        if (class_attr_coll := _extract_class_attr_collection(value_expr)) is not None:
            shape, attr_name, cls_names = class_attr_coll
            if self.accepts_collection_shape(shape, order_independent=order_independent) and shape.matches_items(cls_names, ordered_classes, order_independent=order_independent):
                return shape.comprehension_expr(f'member.{attr_name} for member in {self.classes_expr()}')
        return None
    keys_already_tuple = ConstantProperty[bool](False)
    classes_already_tuple = ConstantProperty[bool](False)
    _state: tuple[object, ...] = ()
    _fn_keys_expr: object = None
    _fn_classes_expr: object = None
    _fn_derive_canonical_dict_expr: object = None
    _fn_derive_canonical_keys_expr: object = None
    def keys_expr(self) -> str:
        if self._fn_keys_expr is not None: return self._fn_keys_expr
        if self._fn_keys_expr is not None: return self._fn_keys_expr(self)
        raise NotImplementedError
    def classes_expr(self) -> str:
        if self._fn_classes_expr is not None: return self._fn_classes_expr(self)
        if self._fn_classes_expr is not None: return self._fn_classes_expr(self)
        raise NotImplementedError
_AutoRegisterFamilyModel = partial(_ClosedFamilyModel, _fn_keys_expr=lambda self: f'{self.authority_name}.__registry__', _fn_classes_expr=lambda self: f'{self.authority_name}.__registry__.values()')
def __initsubclassregistryfamilymodel_keys_expr(self): return f'{self.authority_name}.{self._state[0]}'
def __initsubclassregistryfamilymodel_classes_expr(self): return f'{self.authority_name}.{self._state[0]}.values()'
def _InitSubclassRegistryFamilyModel(*, authority_name, authority_file_path, members, last_member_end_line_by_file, member_class_names, member_file_paths, cross_file_order_unknown=False, registry_attr: str = '') -> _ClosedFamilyModel: return _ClosedFamilyModel(authority_name=authority_name, authority_file_path=authority_file_path, members=members, last_member_end_line_by_file=last_member_end_line_by_file, member_class_names=member_class_names, member_file_paths=member_file_paths, cross_file_order_unknown=cross_file_order_unknown, _state=(registry_attr,), _fn_keys_expr=__initsubclassregistryfamilymodel_keys_expr, _fn_classes_expr=__initsubclassregistryfamilymodel_classes_expr)
_DirectSubclassesFamilyModel = partial(_ClosedFamilyModel, _fn_derive_canonical_dict_expr=lambda dict_keys, const_repr: None, _fn_derive_canonical_keys_expr=lambda shape, items, *, order_independent=False: None, _fn_keys_expr='', _fn_classes_expr=lambda self: f'{self.authority_name}.__subclasses__()')
@dataclass(frozen=True, kw_only=True)
class _DeclaredFamilyModel(_ClosedFamilyModel):
    classes_already_tuple = ConstantProperty[bool](True)
    keys_already_tuple = ConstantProperty[bool](True)
    def keys_expr(self) -> str: return f'{self.authority_name}.names()'
    def classes_expr(self) -> str: return f'{self.authority_name}.members_with({self.authority_name})'
@dataclass(frozen=True, kw_only=True)
class _CapabilityMixinFamilyModel(_ClosedFamilyModel):
    classes_already_tuple = ConstantProperty[bool](True)
    root_name: str
    root_file_path: str
    def required_imports(self) -> tuple[tuple[str, str], ...]: return ((self.authority_file_path, self.authority_name),) if (self.root_file_path, self.root_name) == (self.authority_file_path, self.authority_name) else ((self.root_file_path, self.root_name), (self.authority_file_path, self.authority_name))
    def keys_expr(self) -> str: return f'tuple(member.declared_name for member in {self.classes_expr()})'
    def derive_keys_expr(self, shape: _CollectionShape) -> str: return shape.comprehension_expr(f'member.declared_name for member in {self.classes_expr()}')
    def derive_uniform_dict_expr(self, const_repr: str) -> str: return f'{{member.declared_name: {const_repr} for member in {self.classes_expr()}}}'
    def classes_expr(self) -> str: return f'{self.root_name}.members_with({self.authority_name})'
@dataclass(frozen=True, kw_only=True)
class _EnumFamilyModel(_ClosedFamilyModel):
    def keys_expr(self) -> str: return f'tuple(member.value for member in {self.authority_name})'
    def derive_keys_expr(self, shape: _CollectionShape) -> str: return shape.comprehension_expr(f'member.value for member in {self.authority_name}')
    def derive_uniform_dict_expr(self, const_repr: str) -> str: return f'{{member.value: {const_repr} for member in {self.authority_name}}}'
    def derive_class_names_expr(self, shape: _CollectionShape) -> str: return shape.comprehension_expr(f'member.name for member in {self.classes_expr()}')
    def derive_member_collection_expr(self, value_expr: ast.expr, *, order_independent: bool=False) -> str | None:
        if (enum_coll := _extract_enum_member_collection(value_expr, self.authority_name)) is not None:
            shape, member_names = enum_coll
            if shape.matches_items(member_names, self.ordered_class_names(), order_independent=order_independent): return self.derive_classes_expr(shape)
        return None
    def classes_expr(self) -> str: return self.authority_name
@dataclass(frozen=True)
class _LocatedProjectionExpr:
    stmt: ast.stmt
    value: ast.expr
    enclosing_class_names: frozenset[str]
    at_module_top_level: bool
    order_independent: bool = False
def _class_keyword_literal_str(class_node: ast.ClassDef, kw_name: str) -> tuple[bool, str]:
    for kw in class_node.keywords:
        if kw.arg != kw_name: continue
        match kw.value:
            case ast.Constant(value=str() as text): return (True, text)
        return (True, '')
    return (False, '')
def _class_keyword_is_none(class_node: ast.ClassDef, kw_name: str) -> bool:
    for kw in class_node.keywords:
        if kw.arg != kw_name: continue
        match kw.value:
            case ast.Constant(value=None): return True
        return False
    return False
def _class_string_attr_assignments(class_node: ast.ClassDef) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=attr_name)], value=ast.Constant(value=str() as str_val)): attrs[attr_name] = str_val
            case ast.AnnAssign(target=ast.Name(id=attr_name), value=ast.Constant(value=str() as str_val)): attrs[attr_name] = str_val
    return attrs
def _has_declared_family_base(class_node: ast.ClassDef) -> bool:
    declared_family_name = DeclaredFamily.__name__
    for base in class_node.bases:
        if (chain := ExpressionReference.decoded(base.value if isinstance(base, ast.Subscript) else base).attribute_chain) and chain[-1] == declared_family_name: return True
    return False
def _has_enum_base(class_node: ast.ClassDef) -> bool:
    for base in class_node.bases:
        if (chain := ExpressionReference.decoded(base.value if isinstance(base, ast.Subscript) else base).attribute_chain) and chain[-1] in _ENUM_BASE_NAMES: return True
    return False
def _declared_family_root_for(class_index: ClassFamilyIndex, symbol: str) -> IndexedClass | None:
    if (indexed := class_index.class_for(symbol)) is not None and _has_declared_family_base(indexed.node): return indexed
    roots: list[IndexedClass] = [anc_indexed for anc_sym in class_index.ancestor_symbols(symbol) if (anc_indexed := class_index.class_for(anc_sym)) is not None and _has_declared_family_base(anc_indexed.node)]
    return roots[0] if len(roots) == 1 else None
def _enum_member_facts(class_node: ast.ClassDef) -> tuple[_FamilyMemberFact, ...] | None:
    members: list[_FamilyMemberFact] = []
    seen_keys: set[str] = set()
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=member_name)], value=val):
                if member_name.startswith('_'): continue
                match val:
                    case ast.Constant(value=str() as text): key_str = text
                    case _: return None
                if key_str in seen_keys: return None
                seen_keys.add(key_str)
                members.append(_FamilyMemberFact(class_name=member_name, key_name=key_str, string_attrs=()))
    return None if len(members) < 2 else tuple(members)
def _declared_family_members(authority_qualname: str, root_node: ast.ClassDef, descendants: Sequence[IndexedClass]) -> tuple[_FamilyMemberFact, ...]:
    _, affix = _class_keyword_literal_str(root_node, 'affix')
    seen_keys: set[str] = set()
    members: list[_FamilyMemberFact] = []
    for desc in descendants:
        if _class_keyword_is_none(desc.node, 'declared_name'): continue
        has_explicit, explicit_name = _class_keyword_literal_str(desc.node, 'declared_name')
        if has_explicit:
            NeedsInput.fail_if(not explicit_name, f'member `{desc.qualname}` declares a non-literal `declared_name`', NeededInput.PROOF)
            key_str = explicit_name
        else:
            stem = desc.simple_name
            if affix and stem.endswith(affix) and (len(stem) > len(affix)): stem = stem[:-len(affix)]
            key_str = _CAMEL_BOUNDARY_RE.sub('_', stem).lower()
        NeedsInput.fail_if(key_str in seen_keys, f'family `{authority_qualname}` has duplicate declared name {key_str!r}', NeededInput.PROOF)
        seen_keys.add(key_str)
        members.append(_FamilyMemberFact.from_descendant(desc, key_name=key_str, attrs=_class_string_attr_assignments(desc.node)))
    NeedsInput.fail_if(len(members) < 2, f'family `{authority_qualname}` has fewer than 2 registered concrete members', NeededInput.PROOF)
    return tuple(members)
def _has_autoregister_metaclass(class_node: ast.ClassDef) -> bool:
    try: operand = AutoRegisterClassAuthority(class_node).metaclass_operand
    except ValueError: return False
    return bool((chain := ExpressionReference.decoded(operand).attribute_chain)) and chain[-1] == 'AutoRegisterMeta'
def _resolve_registry_key_attr(class_index: ClassFamilyIndex, authority_symbol: str, authority_node: ast.ClassDef) -> str:
    if (direct := AutoRegisterClassAuthority(authority_node).registry_key_attribute): return direct
    for anc_sym in class_index.ancestor_symbols(authority_symbol):
        if (anc_indexed := class_index.class_for(anc_sym)) is not None and (anc_key := AutoRegisterClassAuthority(anc_indexed.node).registry_key_attribute): return anc_key
    raise NeedsInput(f'AutoRegisterMeta authority `{authority_node.name}` declares no `__registry_key__` attribute', NeededInput.PROOF)
def _autoregister_root_for(class_index: ClassFamilyIndex, symbol: str) -> IndexedClass | None:
    roots: list[IndexedClass] = [anc_indexed for anc_sym in class_index.ancestor_symbols(symbol) if (anc_indexed := class_index.class_for(anc_sym)) is not None and _has_autoregister_metaclass(anc_indexed.node) and AutoRegisterClassAuthority(anc_indexed.node).declares_registry]
    return roots[0] if len(roots) == 1 else None
def _extract_init_subclass_registry(class_node: ast.ClassDef) -> tuple[str, str, bool] | None:
    empty_dict_attrs: set[str] = set()
    init_subclass_node: ast.FunctionDef | None = None
    for stmt in class_node.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=attr_name)], value=ast.Dict(keys=[])): empty_dict_attrs.add(attr_name)
            case ast.AnnAssign(target=ast.Name(id=attr_name), value=ast.Dict(keys=[])): empty_dict_attrs.add(attr_name)
            case ast.FunctionDef(name='__init_subclass__'): init_subclass_node = stmt
    if not empty_dict_attrs or init_subclass_node is None or (not init_subclass_node.args.args): return None
    cls_param = init_subclass_node.args.args[0].arg
    owner_names = frozenset((class_node.name, cls_param))
    found: list[tuple[str, str, bool]] = []
    def _scan_stmts(stmts: Sequence[ast.stmt], guarded: bool) -> None:
        for stmt in stmts:
            match stmt:
                case ast.Assign(targets=[ast.Subscript(value=ast.Attribute(value=ast.Name(id=owner_name), attr=reg_attr), slice=ast.Attribute(value=ast.Name(id=key_owner), attr=key_attr))], value=ast.Name(id=val_name)) if owner_name in owner_names and reg_attr in empty_dict_attrs and (key_owner == cls_param) and (val_name == cls_param):
                    found.append((reg_attr, key_attr, guarded))
                case ast.If(body=body, orelse=orelse):
                    _scan_stmts(body, True)
                    _scan_stmts(orelse, True)
    _scan_stmts(init_subclass_node.body, False)
    return None if len(found) != 1 else found[0]
def _last_end_line_by_file(authority_file: str, authority_node: ast.ClassDef, descendants: Sequence[IndexedClass]) -> tuple[tuple[str, int], ...]:
    end_by_file: dict[str, int] = {authority_file: authority_node.end_lineno or authority_node.lineno}
    for desc in descendants:
        if (end_line := (desc.node.end_lineno or desc.node.lineno)) > end_by_file.get(desc.file_path, 0): end_by_file[desc.file_path] = end_line
    return tuple(sorted(end_by_file.items()))
def _guaranteed_loaded_modules(snapshot: CodemodSourceSnapshot, authority_file_path: str, proj_file: str) -> tuple[frozenset[str], frozenset[str]]:
    graph = snapshot.module_import_graph
    auth_loaded: set[str] = set()
    if (auth_mod := graph.module_name_for_file_path(authority_file_path)) is not None:
        auth_loaded.add(auth_mod)
        auth_loaded.update(graph.reachable_modules(auth_mod))
    all_loaded = set(auth_loaded)
    if (proj_mod := graph.module_name_for_file_path(proj_file)) is not None:
        all_loaded.add(proj_mod)
        all_loaded.update(graph.reachable_modules(proj_mod))
    return (frozenset(all_loaded), frozenset(auth_loaded))
def _collect_closed_descendants(snapshot: CodemodSourceSnapshot, class_index: ClassFamilyIndex, authority_symbol: str, authority_file_path: str, authority_name: str, proj_file: str) -> list[IndexedClass]:
    loaded_mods, _ = _guaranteed_loaded_modules(snapshot, authority_file_path, proj_file)
    graph = snapshot.module_import_graph
    descendants: list[IndexedClass] = []
    for sym, indexed in class_index.classes_by_symbol.items():
        if sym == authority_symbol or authority_symbol not in class_index.ancestor_symbols(sym): continue
        if indexed.file_path != authority_file_path and indexed.file_path != proj_file and ((desc_mod := graph.module_name_for_file_path(indexed.file_path)) is None or desc_mod not in loaded_mods):
            raise NeedsInput(f'family `{authority_name}` has descendant `{indexed.qualname}` in `{indexed.file_path}` not guaranteed imported by `{proj_file}`', NeededInput.PROOF)
        descendants.append(indexed)
    descendants.sort(key=lambda item: (item.file_path, item.node.lineno))
    return descendants
def _class_has_abstractmethod(class_node: ast.ClassDef) -> bool:
    for stmt in class_node.body:
        match stmt:
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(decorator_list=decorators):
                for dec in decorators:
                    if (chain := ExpressionReference.decoded(dec).attribute_chain) and chain[-1] == 'abstractmethod': return True
    return False
def _resolve_closed_family_model(snapshot: CodemodSourceSnapshot, authority: ResolvedClassTarget, proj_file: str) -> _ClosedFamilyModel:
    NeedsInput.fail_if('.' in authority.qualname, f'family authority `{authority.qualname}` is not a top-level class', NeededInput.SOURCE_CHANGE)
    if (authority_symbol := (class_index := snapshot.required_class_family_index).symbol_for(file_path=authority.file_path, qualname=authority.qualname)) is None:
        raise NeedsInput(f'family authority `{authority.qualname}` is missing from class index', NeededInput.PROOF)
    auth_name = authority.name
    auth_file = authority.file_path
    auth_node = authority.node
    auth_qualname = authority.qualname
    if _has_enum_base(auth_node) and (enum_members := (None if _collect_closed_descendants(snapshot, class_index, authority_symbol, auth_file, auth_name, proj_file) else _enum_member_facts(auth_node))) is not None:
        return _EnumFamilyModel(authority_name=auth_name, authority_file_path=auth_file, members=enum_members, last_member_end_line_by_file=((auth_file, auth_node.end_lineno or auth_node.lineno),), member_class_names=frozenset((auth_name,)), member_file_paths=frozenset((auth_file,)))
    if not class_index.children_by_symbol.get(authority_symbol) and (climbed := (_autoregister_root_for(class_index, authority_symbol) or _declared_family_root_for(class_index, authority_symbol))) is not None and (climbed.symbol != authority_symbol) and ('.' not in climbed.qualname):
        authority_symbol = climbed.symbol
        auth_name = climbed.simple_name
        auth_file = climbed.file_path
        auth_node = climbed.node
        auth_qualname = climbed.qualname
    is_autoregister = _has_autoregister_metaclass(auth_node) and AutoRegisterClassAuthority(auth_node).declares_registry
    declared_root = _declared_family_root_for(class_index, authority_symbol)
    NeedsInput.fail_if(not (descendants := _collect_closed_descendants(snapshot, class_index, authority_symbol, auth_file, auth_name, proj_file)), f'family `{auth_qualname}` has no scanned concrete descendants', NeededInput.PROOF)
    end_by_file = _last_end_line_by_file(auth_file, auth_node, descendants)
    member_class_names = frozenset({auth_name, *(desc.simple_name for desc in descendants)})
    frozenset((desc.file_path for desc in descendants))
    if is_autoregister:
        key_attr = _resolve_registry_key_attr(class_index, authority_symbol, auth_node)
        seen_keys: set[str] = set()
        members: list[_FamilyMemberFact] = []
        member_files: set[str] = set()
        for desc in descendants:
            if key_attr not in (attrs := _class_string_attr_assignments(desc.node)): continue
            NeedsInput.fail_if((key_str := attrs[key_attr]) in seen_keys, f'family `{auth_qualname}` has duplicate registry key {key_str!r}', NeededInput.PROOF)
            seen_keys.add(key_str)
            member_files.add(desc.file_path)
            members.append(_FamilyMemberFact.from_descendant(desc, key_name=key_str, attrs=attrs))
        NeedsInput.fail_if(len(members) < 2, f'family `{auth_qualname}` has fewer than 2 registered concrete members', NeededInput.PROOF)
        return _AutoRegisterFamilyModel(authority_name=auth_name, authority_file_path=auth_file, members=tuple(members), last_member_end_line_by_file=end_by_file, member_class_names=member_class_names, member_file_paths=frozenset(member_files), cross_file_order_unknown=len(member_files) > 1)
    if declared_root is not None:
        concrete_descs = tuple((desc for desc in descendants if not _class_keyword_is_none(desc.node, 'declared_name')))
        member_files = frozenset((desc.file_path for desc in concrete_descs))
        return _DeclaredFamilyModel(authority_name=auth_name, authority_file_path=auth_file, members=_declared_family_members(auth_qualname, declared_root.node, concrete_descs), last_member_end_line_by_file=end_by_file, member_class_names=member_class_names, member_file_paths=member_files, cross_file_order_unknown=len(member_files) > 1)
    if len((concrete_descendants := tuple((desc for desc in descendants if not _class_keyword_is_none(desc.node, 'declared_name'))))) >= 2:
        desc_roots = [_declared_family_root_for(class_index, desc.symbol) for desc in concrete_descendants]
        if all((root is not None for root in desc_roots)) and len((unique_roots := {root.symbol: root for root in desc_roots if root is not None})) == 1 and ('.' not in (common_root := next(iter(unique_roots.values()))).qualname):
            member_files = frozenset((desc.file_path for desc in concrete_descendants))
            return _CapabilityMixinFamilyModel(authority_name=auth_name, authority_file_path=auth_file, root_name=common_root.simple_name, root_file_path=common_root.file_path, members=_declared_family_members(auth_qualname, common_root.node, concrete_descendants), last_member_end_line_by_file=end_by_file, member_class_names=member_class_names | {common_root.simple_name}, member_file_paths=member_files, cross_file_order_unknown=len(member_files) > 1)
    if (init_sub_reg := _extract_init_subclass_registry(auth_node)) is not None:
        reg_attr, key_attr, is_guarded = init_sub_reg
        seen_keys = set()
        reg_members: list[_FamilyMemberFact] = []
        reg_files: set[str] = set()
        all_have_key = True
        for desc in descendants:
            if key_attr not in (attrs := _class_string_attr_assignments(desc.node)):
                if not is_guarded:
                    all_have_key = False
                    break
                continue
            if (key_str := attrs[key_attr]) in seen_keys:
                all_have_key = False
                break
            seen_keys.add(key_str)
            reg_files.add(desc.file_path)
            reg_members.append(_FamilyMemberFact.from_descendant(desc, key_name=key_str, attrs=attrs))
        if all_have_key and len(reg_members) >= 2:
            return _InitSubclassRegistryFamilyModel(authority_name=auth_name, authority_file_path=auth_file, registry_attr=reg_attr, members=tuple(reg_members), last_member_end_line_by_file=end_by_file, member_class_names=member_class_names, member_file_paths=frozenset(reg_files), cross_file_order_unknown=len(reg_files) > 1)
    if len((direct_subclasses := tuple((desc for desc in descendants if authority_symbol in desc.resolved_base_symbols)))) >= 2 and all((not _class_has_abstractmethod(desc.node) for desc in direct_subclasses)):
        direct_files = frozenset((desc.file_path for desc in direct_subclasses))
        return _DirectSubclassesFamilyModel(authority_name=auth_name, authority_file_path=auth_file, members=tuple((_FamilyMemberFact.from_descendant(desc, key_name='', attrs=_class_string_attr_assignments(desc.node)) for desc in direct_subclasses)), last_member_end_line_by_file=_last_end_line_by_file(auth_file, auth_node, direct_subclasses), member_class_names=frozenset({auth_name, *(desc.simple_name for desc in direct_subclasses)}), member_file_paths=direct_files, cross_file_order_unknown=len(direct_files) > 1)
    raise NeedsInput(f'authority `{auth_qualname}` is neither a root AutoRegisterMeta nor {DeclaredFamily.__name__} class', NeededInput.PROOF)
def _inline_in_collections(expr: ast.expr, target_line: int) -> list[ast.expr]:
    found: list[ast.expr] = []
    for node in ast.walk(expr):
        match node:
            case ast.Compare(ops=[ast.In() | ast.NotIn()], comparators=[comp]) if (node.lineno == target_line or comp.lineno == target_line) and _decode_collection_container(comp) is not None: found.append(comp)
    return found
def _locate_projection_expr(module_node: ast.Module, spec: FamilyCollectionProjectionSpec) -> _LocatedProjectionExpr:
    matches: list[_LocatedProjectionExpr] = []
    symbol = spec.symbol
    is_for_site = symbol.endswith(':for')
    is_return_site = symbol.endswith(':return')
    is_if_site = symbol.endswith(':if')
    is_assignment_site = ':' not in symbol
    def _walk_body(stmts: Sequence[ast.stmt], enclosing_classes: frozenset[str], is_top_level: bool) -> None:
        for stmt in stmts:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=name)], value=val) if is_assignment_site and name == symbol and (stmt.lineno == spec.line):
                    matches.append(_LocatedProjectionExpr(stmt=stmt, value=val, enclosing_class_names=enclosing_classes, at_module_top_level=is_top_level))
                case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as val) if is_assignment_site and name == symbol and (stmt.lineno == spec.line):
                    matches.append(_LocatedProjectionExpr(stmt=stmt, value=val, enclosing_class_names=enclosing_classes, at_module_top_level=is_top_level))
                case ast.Return(value=ast.expr() as val) if is_return_site and (stmt.lineno == spec.line or val.lineno == spec.line):
                    matches.append(_LocatedProjectionExpr(stmt=stmt, value=val, enclosing_class_names=enclosing_classes, at_module_top_level=is_top_level))
                case ast.ClassDef(name=cls_name, body=body): _walk_body(body, enclosing_classes | {cls_name}, False)
                case ast.FunctionDef(body=body) | ast.AsyncFunctionDef(body=body): _walk_body(body, enclosing_classes, False)
                case ast.For(iter=iter_expr, body=body, orelse=orelse) | ast.AsyncFor(iter=iter_expr, body=body, orelse=orelse):
                    if is_for_site and (stmt.lineno == spec.line or iter_expr.lineno == spec.line):
                        matches.append(_LocatedProjectionExpr(stmt=stmt, value=iter_expr, enclosing_class_names=enclosing_classes, at_module_top_level=is_top_level))
                    _walk_body(body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                case ast.If(test=test_expr, body=body, orelse=orelse):
                    if is_if_site:
                        matches.extend((_LocatedProjectionExpr(stmt=stmt, value=comp, enclosing_class_names=enclosing_classes, at_module_top_level=is_top_level, order_independent=True) for comp in _inline_in_collections(test_expr, spec.line)))
                    _walk_body(body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                case ast.While(body=body, orelse=orelse):
                    _walk_body(body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                case ast.With(body=body) | ast.AsyncWith(body=body): _walk_body(body, enclosing_classes, False)
                case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
                    _walk_body(body, enclosing_classes, False)
                    for handler in handlers: _walk_body(handler.body, enclosing_classes, False)
                    _walk_body(orelse, enclosing_classes, False)
                    _walk_body(finalbody, enclosing_classes, False)
    _walk_body(module_node.body, frozenset(), True)
    NeedsInput.fail_if(len(matches) != 1, f'projection `{spec.symbol}` at {spec.file_path}:{spec.line} is not a unique collection expression', NeededInput.PROOF)
    return matches[0]
def _decode_collection_container(expr: ast.expr) -> tuple[_CollectionShape, list[ast.expr]] | None:
    match expr:
        case ast.Tuple(elts=elts) if elts: return (_TupleShape(), elts)
        case ast.List(elts=elts) if elts: return (_ListShape(), elts)
        case ast.Set(elts=elts) if elts: return (_SetShape(), elts)
        case ast.Call(func=ast.Name(id='frozenset'), args=[ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts)], keywords=[]) if elts: return (_FrozensetShape(), elts)
    return None
def _extract_string_collection(expr: ast.expr) -> tuple[_CollectionShape, tuple[str, ...]] | None:
    if (decoded := _decode_collection_container(expr)) is None: return None
    shape, items = decoded
    strings: list[str] = []
    for item in items:
        match item:
            case ast.Constant(value=str() as text): strings.append(text)
            case _: return None
    return (shape, tuple(strings))
def _extract_name_collection(expr: ast.expr) -> tuple[_CollectionShape, tuple[str, ...]] | None:
    if (decoded := _decode_collection_container(expr)) is None: return None
    shape, items = decoded
    names: list[str] = []
    for item in items:
        match item:
            case ast.Name(id=name): names.append(name)
            case _: return None
    return (shape, tuple(names))
def _extract_class_attr_collection(expr: ast.expr) -> tuple[_CollectionShape, str, tuple[str, ...]] | None:
    if (decoded := _decode_collection_container(expr)) is None: return None
    shape, items = decoded
    attr_names: set[str] = set()
    class_names: list[str] = []
    for item in items:
        match item:
            case ast.Attribute(value=ast.Name(id=cls_name), attr=attr_name):
                attr_names.add(attr_name)
                class_names.append(cls_name)
            case _: return None
    return None if len(attr_names) != 1 else (shape, next(iter(attr_names)), tuple(class_names))
def _extract_enum_member_collection(expr: ast.expr, authority_name: str) -> tuple[_CollectionShape, tuple[str, ...]] | None:
    if (decoded := _decode_collection_container(expr)) is None: return None
    shape, items = decoded
    member_names: list[str] = []
    for item in items:
        match item:
            case ast.Attribute(value=ast.Name(id=owner), attr=member_name) if owner == authority_name: member_names.append(member_name)
            case _: return None
    return (shape, tuple(member_names))
def _extract_uniform_constant_dict(expr: ast.expr) -> tuple[tuple[str, ...], str] | None:
    if not isinstance(expr, ast.Dict) or not expr.keys: return None
    keys: list[str] = []
    const_reprs: set[str] = set()
    for key_node, val_node in zip(expr.keys, expr.values, strict=True):
        match key_node:
            case ast.Constant(value=str() as key_str):
                if (val_repr := _immutable_constant_repr(val_node)) is None: return None
                keys.append(key_str)
                const_reprs.add(val_repr)
            case _: return None
    return None if len(const_reprs) != 1 else (tuple(keys), next(iter(const_reprs)))
def _extract_uniform_class_key_dict(expr: ast.expr) -> tuple[tuple[str, ...], str] | None:
    if not isinstance(expr, ast.Dict) or not expr.keys: return None
    keys: list[str] = []
    const_reprs: set[str] = set()
    for key_node, val_node in zip(expr.keys, expr.values, strict=True):
        match key_node:
            case ast.Name(id=cls_name):
                if (val_repr := _immutable_constant_repr(val_node)) is None: return None
                keys.append(cls_name)
                const_reprs.add(val_repr)
            case _: return None
    return None if len(const_reprs) != 1 else (tuple(keys), next(iter(const_reprs)))
def _derive_collection_rhs(value_expr: ast.expr, family: _ClosedFamilyModel, *, order_independent: bool=False) -> str:
    ordered_classes = family.ordered_class_names()
    _common_attrs = set(dict(family.members[0].string_attrs))
    for _member in family.members[1:]: _common_attrs &= set(dict(_member.string_attrs))
    common_attrs = tuple(sorted(_common_attrs))
    if not family.cross_file_order_unknown:
        if (uniform_dict := _extract_uniform_constant_dict(value_expr)) is not None:
            dict_keys, const_repr = uniform_dict
            if (canonical_dict := family.derive_canonical_dict_expr(dict_keys, const_repr)) is not None: return canonical_dict
            for attr_name in common_attrs:
                if dict_keys == tuple((dict(member.string_attrs)[attr_name] for member in family.members)): return f'{{member.{attr_name}: {const_repr} for member in {family.classes_expr()}}}'
        if (uniform_class_dict := _extract_uniform_class_key_dict(value_expr)) is not None:
            dict_classes, const_repr = uniform_class_dict
            if dict_classes == ordered_classes: return family.derive_uniform_class_dict_expr(const_repr)
    if (str_coll := _extract_string_collection(value_expr)) is not None:
        shape, items = str_coll
        if family.accepts_collection_shape(shape, order_independent=order_independent):
            if (canonical_keys := family.derive_canonical_keys_expr(shape, items, order_independent=order_independent)) is not None: return canonical_keys
            if shape.matches_items(items, ordered_classes, order_independent=order_independent): return family.derive_class_names_expr(shape)
            for attr_name in common_attrs:
                if shape.matches_items(items, (tuple((dict(member.string_attrs)[attr_name] for member in family.members))), order_independent=order_independent):
                    return shape.comprehension_expr(f'member.{attr_name} for member in {family.classes_expr()}')
    if (member_expr := family.derive_member_collection_expr(value_expr, order_independent=order_independent)) is not None: return member_expr
    raise NeedsInput(f'literal collection does not match the exact closed members/keys of `{family.authority_name}`', NeededInput.PROOF)
@dataclass(frozen=True, kw_only=True)
class DeriveFamilyCollectionOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'derive_family_collection'
    target: SourceRewriteTarget
    projection: FamilyCollectionProjectionSpec
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        authority = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        proj_file = self.projection.file_path
        NeedsInput.fail_if((proj_module := snapshot.module_nodes_by_file_path.get(proj_file)) is None or proj_file not in snapshot.sources_by_file_path, f'projection source `{proj_file}` is unavailable', NeededInput.PROOF)
        family = _resolve_closed_family_model(snapshot, authority, proj_file)
        if (located := _locate_projection_expr(proj_module, self.projection)).enclosing_class_names & family.member_class_names:
            raise NeedsInput(f"projection `{self.projection.symbol}` is evaluated inside `{family.authority_name}`'s own class body", NeededInput.SOURCE_CHANGE)
        same_file_end = family.last_end_line_in(proj_file)
        NeedsInput.fail_if(located.at_module_top_level and same_file_end and (located.stmt.lineno <= same_file_end), f'module-level `{self.projection.symbol}` appears before `{family.authority_name}` finishes declaring its members', NeededInput.SOURCE_CHANGE)
        if located.at_module_top_level:
            _, auth_loaded_mods = _guaranteed_loaded_modules(snapshot, family.authority_file_path, proj_file)
            graph = snapshot.module_import_graph
            needs_proj_import_before = any((member_file not in (family.authority_file_path, proj_file) and (graph.module_name_for_file_path(member_file) or '') not in auth_loaded_mods for member_file in family.member_file_paths))
            has_later_import = False
            for stmt in proj_module.body:
                match stmt:
                    case ast.Import(lineno=lineno) | ast.ImportFrom(lineno=lineno) if lineno >= located.stmt.lineno:
                        has_later_import = True
                        break
            NeedsInput.fail_if(needs_proj_import_before and has_later_import, f'module-level `{self.projection.symbol}` appears before all top-level imports complete in `{proj_file}`', NeededInput.SOURCE_CHANGE)
        for req_file, req_name in family.required_imports():
            if proj_file != req_file:
                NeedsInput.fail_if(_name_conflicts_in_module(snapshot, proj_file, req_file, req_name), f'authority name `{req_name}` conflicts with an existing binding in `{proj_file}`', NeededInput.SOURCE_CHANGE)
        derived_rhs = _derive_collection_rhs(located.value, family, order_independent=located.order_independent)
        ast.parse(derived_rhs, mode='eval')
        rationale = self.rationale_text(f'Derive `{self.projection.symbol}` directly from `{family.authority_name}`.')
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[proj_file])
        start, end = geometry.required_node_offsets(located.value)
        edits: list[NominalSourceEdit] = [geometry.nominal_edit(file_path=proj_file, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=derived_rhs),), rationale=rationale)]
        edits.extend((import_edit for req_file, req_name in family.required_imports() if (import_edit := _import_edit_for_class(snapshot, proj_file, req_file, req_name, rationale)) is not None))
        return tuple(edits)
@dataclass(frozen=True, kw_only=True)
class FamilyCollectionMirrorRecipeBuilder(RegistrationSemanticMirrorRecipeBuilder, AutoRegisterClassRegistryConcept):
    @cached_property
    def _outcome(self) -> SemanticMirrorBuilderOutcome:
        if (seed := SemanticMirrorRecipeSeedLocations.from_finding(self.finding)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='family collection derivation requires projection and authority locations', rejection_needs=(NeededInput.PROOF,))
        if ':' in seed.projection.symbol and (not any((seed.projection.symbol.endswith(suffix) for suffix in _INLINE_PROJECTION_SUFFIXES))):
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='family collection derivation applies only to assigned or inline expression literal collections', rejection_needs=(NeededInput.PROOF,))
        if (import_boundary := SemanticMirrorImportBoundary.from_seed(seed, self)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='family collection derivation requires source-index-resolved files', rejection_needs=(NeededInput.PROOF,))
        if import_boundary.import_would_create_cycle(self):
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='importing the family authority would create a module cycle', rejection_needs=(NeededInput.SOURCE_CHANGE,))
        if (targets := SemanticMirrorOperationTargets.from_finding(self, self.finding)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='family authority class could not be resolved in the source index', rejection_needs=(NeededInput.PROOF,))
        authority_target = SourceRewriteTarget(file_path=targets.authority.file_path, qualname=targets.authority.qualname)
        projection_spec = FamilyCollectionProjectionSpec(file_path=targets.projection_path, line=seed.projection.line, symbol=seed.projection.symbol)
        operation = DeriveFamilyCollectionOperation(target=authority_target, projection=projection_spec)
        authority_kind = SemanticAuthorityKind.AUTOREGISTER_FAMILY if _has_autoregister_metaclass(targets.authority.node) else SemanticAuthorityKind.CLASS_FAMILY
        try:
            recipe = RefactorRecipe(recipe_id=f'{self.finding.stable_id}-{operation.operation_key()}', reason=f'Derive `{projection_spec.symbol}` directly from closed family `{targets.authority.qualname}`.').with_authority_claim(ast_target_authority_claim_from_target(targets.authority, authority_kind=authority_kind)).with_proved_operation(operation, self)
        except ValueError as error: return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason=str(error), rejection_needs=NeedsInput.needs_of(error) or (NeededInput.PROOF,))
        return SemanticMirrorBuilderOutcome(recipe=recipe, rejection_reason='family collection derivation has an executable recipe', rejection_needs=())

    def recipe(self) -> RefactorRecipe | None:
        return self._outcome.recipe

    def rejection_reason(self) -> str:
        return self._outcome.rejection_reason

    def rejection_needs(self) -> tuple[NeededInput, ...]:
        return self._outcome.rejection_needs
@dataclass(frozen=True, kw_only=True)
class ServedClass(CodemodPayloadRecord):
    target: SourceRewriteTarget
    served_header: str
    member_names: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    moved_bases: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    "Bases that leave the declaration's header; the served header must name each."
    declaration_keywords: tuple[str, ...] = codemod_payload_field(StringArrayPayloadValueCodec(), default=())
    "Class keywords the declaration gains, such as an intermediate's declared_name=None\n    once moving its abstract members makes it instantiable."
    @cached_property
    def header(self) -> ast.ClassDef:
        if len((module := ast.parse(f'{self.served_header}:\n    pass\n')).body) != 1 or not isinstance(module.body[0], ast.ClassDef): raise ValueError(f'Served header {self.served_header!r} is not one class header')
        if (node := module.body[0]).decorator_list: raise ValueError('Served header carries decorators; write them on the class body')
        return node
    @property
    def header_source(self) -> str: return ''.join(ClassHeaderSpanSourceAuthority(node=(node := self.header), source=f'{self.served_header}:\n    pass\n').header_lines(tuple((ast.unparse(base) for base in node.bases)), ''))
    served_name = AliasProperty[str]('header.name')
    @property
    def header_reads(self) -> frozenset[str]:
        node = self.header
        parameters = frozenset((parameter.name for parameter in node.type_params))
        return frozenset((name.id for part in (*node.bases, *(keyword.value for keyword in node.keywords)) for name in ast.walk(part) if isinstance(name, ast.Name) and name.id not in parameters and (not hasattr(builtins, name.id))))
    def serves(self, source_class: ResolvedClassTarget) -> bool: return any((isinstance((named := (base.value if isinstance(base, ast.Subscript) else base)), ast.Name) and named.id == source_class.name for base in self.header.bases))
@dataclass(frozen=True)
class ResolvedServedClass:
    request: ServedClass
    source_class: ResolvedClassTarget
    members: tuple[ClassMemberPromotionStatement, ...]
    @classmethod
    def require(cls, snapshot: CodemodSourceSnapshot, request: ServedClass) -> ResolvedServedClass:
        if (source_class := ResolvedClassTarget.from_rewrite_target(snapshot, request.target)).node not in snapshot.module_nodes_by_file_path[source_class.file_path].body:
            raise ValueError(f'Serving {source_class.qualname!r} requires a module-level class')
        if not request.serves(source_class): raise ValueError(f'Served header {request.served_header!r} does not name {source_class.name!r} as a base')
        declared_bases = tuple((ast.unparse(base) for base in source_class.node.bases))
        served_bases = tuple((ast.unparse(base) for base in request.header.bases))
        for base in request.moved_bases:
            if base not in declared_bases: raise ValueError(f'{source_class.qualname!r} has no base {base!r} to move')
            if base not in served_bases: raise ValueError(f'Served header {request.served_header!r} does not take base {base!r}')
        members = ClassMemberPromotionStatement.selected(source_class.node, request.member_names)
        resolved = cls(request, source_class, members)
        context = ClassMemberMoveProofContext.between(snapshot, source_class, source_class)
        served_member_scope_require_safe(source_class, frozenset(request.member_names), members, context)
        return resolved
    file_path = AliasProperty[str]('source_class.file_path')
    @property
    def moved(self) -> frozenset[str]: return frozenset(self.request.member_names)
    @property
    def statements(self) -> frozenset[ast.stmt]: return frozenset((member.statement for member in self.members))
    def module_names(self, snapshot: CodemodSourceSnapshot) -> frozenset[str]: return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(snapshot.module_nodes_by_file_path[self.file_path].body)
    def declaration_header_replacements(self, source: str) -> tuple[SourceTextSpanReplacement, ...]:
        if not self.request.moved_bases and (not self.request.declaration_keywords): return ()
        header = ClassHeaderSpanSourceAuthority(node=self.source_class.node, source=source)
        return (header.header_replacement(header.with_items(tuple((base for base in header.base_items if base not in self.request.moved_bases)), (*header.keyword_items, *self.request.declaration_keywords))),)
    def source_edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        source = snapshot.sources_by_file_path[self.file_path]
        deletion = StatementDeletionSource(source=source, node=self.source_class.node, file_path=self.file_path)
        end_line = self.source_class.node.end_lineno or self.source_class.node.lineno
        insertion_offset = deletion.line_offsets[end_line] if end_line < len(deletion.lines) else deletion.end_offset
        served_source = f'{('' if source[:insertion_offset].endswith('\n') else '\n')}\n\n{self.request.header_source}{('\n'.join((member.source_from(source, indentation='    ') for member in self.members)) or '    pass\n')}'
        return deletion.physical_edits(file_path=self.file_path, replacements=(*self.declaration_header_replacements(source), *deletion.replacements_for_statements(tuple((member.statement for member in self.members))), SourceTextSpanReplacement.from_offsets(start_offset=insertion_offset, end_offset=insertion_offset, replacement_source=served_source if served_source.endswith('\n') else served_source + '\n')), rationale=rationale or f'Serve {self.request.member_names!r} from {self.request.served_name!r}.')
def _served_header_bindings_served_by_name(*, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> Mapping[str, ResolvedServedClass]:
    names: dict[str, ResolvedServedClass] = {}
    for served in _f_served:
        if served.request.served_name in names: raise ValueError(f'Two classes would be served as {served.request.served_name!r}')
        names[served.request.served_name] = served
    return names

def _served_header_bindings_required_imports(*, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> tuple[ModuleImportMutation, ...]:
    graph = _f_snapshot.module_import_graph
    imports: list[ModuleImportMutation] = []
    failures: list[str] = []
    for served in _f_served:
        module_names = served.module_names(_f_snapshot)
        if served.request.served_name in module_names: failures.append(f'{served.request.served_name!r} is already bound in {served.file_path}')
        for name in sorted(served.request.header_reads - module_names):
            if (provider := _served_header_bindings_served_by_name(_f_snapshot=_f_snapshot, _f_served=_f_served).get(name)) is None: failures.append(f'{served.request.served_name!r} reads unbound {name!r}')
            elif provider.file_path == served.file_path:
                if provider.source_class.node.lineno > served.source_class.node.lineno: failures.append(f'{served.request.served_name!r} reads {name!r}, served later in its module')
            else:
                try: import_source = graph.required_import_source(importing_file_path=served.file_path, imported_file_path=provider.file_path, imported_name=name)
                except ValueError as refusal:
                    failures.append(str(refusal))
                    continue
                imports.append(ModuleImportMutation.from_source(file_path=served.file_path, import_source=import_source, rationale=f'{served.request.served_name!r} is served from {name!r}.'))
    if failures: raise ValueError('Served headers cannot bind: ' + '; '.join(failures))
    return tuple(imports)
def subclass_keywords_require_given(snapshot: CodemodSourceSnapshot, _wrapper_served: tuple[ResolvedServedClass, ...]) -> None:
    index = snapshot.required_class_family_index
    failures: list[str] = []
    for served in _wrapper_served:
        symbol = served.source_class.required_symbol(snapshot)
        given = frozenset((keyword.arg for keyword in served.request.header.keywords))
        for member in (symbol, *index.ancestor_symbols(symbol)):
            if (declaration := index.classes_by_symbol.get(member)) is not None:
                for statement in _class_node(snapshot, declaration.file_path, declaration.qualname).body:
                    if isinstance(statement, ast.FunctionDef) and statement.name == '__init_subclass__':
                        failures.extend((f'{served.request.served_name!r} must pass {name!r}, which {declaration.qualname}.__init_subclass__ requires' for name in sorted((argument.arg for argument, default in zip(statement.args.kwonlyargs, statement.args.kw_defaults, strict=True) if default is None and argument.arg not in given))))
    if failures: raise ValueError('Served headers are missing class keywords: ' + '; '.join(failures))
def served_member_scope_require_safe(source_class: ResolvedClassTarget, moved: frozenset[str], members: tuple[ClassMemberPromotionStatement, ...], context: ClassMemberMoveProofContext) -> None:
    left_behind = source_class.bound_names - moved
    failures: list[str] = []
    for member in members:
        context.require_no_attached_leading_comment(member)
        if (name := member.name) is not None and name.startswith('__') and name.endswith('__'): failures.append(f'{name!r} is looked up implicitly')
        failures.extend((f'{name!r} uses private name {private!r}, mangled by its owner' for private in sorted(_private_names(member.statement))))
        failures.extend((f'{name!r} reads class-scope {captured!r}, which stays behind' for captured in sorted(_class_scope_reads(member.statement) & left_behind)))
    if failures: raise ValueError('Members cannot change class: ' + '; '.join(failures))
def _private_names(statement: ast.stmt) -> frozenset[str]: return frozenset((found for node in ast.walk(statement) if (found := (node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else '')).startswith('__') and (not found.endswith('__'))))
def _class_scope_reads(statement: ast.stmt) -> frozenset[str]:
    if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
        arguments = statement.args
        evaluated: tuple[ast.AST, ...] = (*statement.decorator_list, *arguments.defaults, *(default for default in arguments.kw_defaults if default is not None), *(argument.annotation for argument in ParameterAnnotations.of((*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs, *((arguments.vararg,) if arguments.vararg else ()), *((arguments.kwarg,) if arguments.kwarg else ()))).annotated), *declared_annotations(statement))
    else: evaluated = (statement,)
    return frozenset((node.id for part in evaluated for node in ast.walk(part) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)))
def _family_member_reads_require_none(*, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> None:
    index = _f_snapshot.required_class_family_index
    moving = frozenset().union(*(served.statements for served in _f_served))
    failures: list[str] = []
    for served in _f_served:
        symbol = served.source_class.required_symbol(_f_snapshot)
        departing = frozenset(index.ancestor_symbols(symbol)) - _family_member_reads_ancestors_after(symbol, _f_snapshot=_f_snapshot, _f_served=_f_served)
        ancestors = frozenset(index.ancestor_symbols(symbol)) - departing
        leaving = served.moved | _family_member_reads_bound_names(departing, _f_snapshot=_f_snapshot, _f_served=_f_served)
        for member in (*ancestors, symbol, *index.descendant_symbols(symbol)):
            if (declaration := index.classes_by_symbol.get(member)) is None: continue
            node = _class_node(_f_snapshot, declaration.file_path, declaration.qualname)
            where = f'{declaration.file_path}:{{line}} {declaration.qualname}'
            for statement in node.body:
                if statement in moving: continue
                if member in ancestors and isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)) and (statement.name in served.moved) and any(map(_names_abstractmethod, statement.decorator_list)):
                    failures.append(f'{where.format(line=statement.lineno)} declares {statement.name!r} abstract')
                failures.extend((f'{where.format(line=read.lineno)} reads {read.attr!r}' for read in ast.walk(statement) if isinstance(read, ast.Attribute) and read.attr in leaving and (isinstance(read.value, ast.Name) and read.value.id in {'self', 'cls'} or (isinstance(read.value, ast.Call) and isinstance(read.value.func, ast.Name) and (read.value.func.id == 'super')))))
    if failures: raise ValueError('Members cannot leave the declaration: ' + '; '.join(sorted(set(failures))))

def _family_member_reads_remaining_inheritance(*, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> DirectedGraph[str]:
    index = _f_snapshot.required_class_family_index
    removed: set[tuple[str, str]] = set()
    for served in _f_served:
        symbol = served.source_class.required_symbol(_f_snapshot)
        for base in served.request.moved_bases:
            root = ast.parse(base, mode='eval').body
            root = root.value if isinstance(root, ast.Subscript) else root
            if len((owners := tuple((direct for direct in index.inheritance_graph.neighbors.get(symbol, ()) if isinstance(root, ast.Name) and direct in index.classes_by_symbol and (index.classes_by_symbol[direct].simple_name == root.id))))) != 1:
                raise ValueError(f'Moved base {base!r} of {served.source_class.qualname!r} resolves to {len(owners)} repository classes')
            removed.add((symbol, owners[0]))
    return DirectedGraph({symbol: tuple((base for base in bases if (symbol, base) not in removed)) for symbol, bases in index.inheritance_graph.neighbors.items()})

def _family_member_reads_ancestors_after(symbol: str, *, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> frozenset[str]:
    return frozenset(_family_member_reads_remaining_inheritance(_f_snapshot=_f_snapshot, _f_served=_f_served).reachable_from(symbol))

def _family_member_reads_bound_names(symbols: frozenset[str], *, _f_snapshot: CodemodSourceSnapshot, _f_served: tuple[ResolvedServedClass, ...]) -> frozenset[str]:
    index = _f_snapshot.required_class_family_index
    return frozenset().union(*(LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(_class_node(_f_snapshot, index.classes_by_symbol[symbol].file_path, index.classes_by_symbol[symbol].qualname).body) for symbol in symbols))
def _class_node(snapshot: CodemodSourceSnapshot, file_path: str, qualname: str) -> ast.ClassDef:
    scope: ast.AST = snapshot.module_nodes_by_file_path[file_path]
    for part in qualname.split("."):
        scope = next(
            statement for statement in scope.body  # type: ignore[attr-defined]
            if isinstance(statement, ast.ClassDef) and statement.name == part
        )
    assert isinstance(scope, ast.ClassDef)
    return scope
def _names_abstractmethod(decorator: ast.expr) -> bool: return isinstance(decorator, ast.Name) and decorator.id == 'abstractmethod' or (isinstance(decorator, ast.Attribute) and decorator.attr == 'abstractmethod')
@dataclass(frozen=True, kw_only=True)
class ServeClassMembersOperation(RepositorySourceReprovedOperation):
    classes: tuple[ServedClass, ...]
    def __post_init__(self) -> None:
        if not self.classes: raise ValueError('Serving requires at least one class')
        for served in self.classes:
            if len(set(served.member_names)) != len(served.member_names): raise ValueError(f'{served.served_name!r} names a member twice')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        served = tuple((ResolvedServedClass.require(snapshot, request) for request in self.classes))
        imports = _served_header_bindings_required_imports(_f_snapshot=snapshot, _f_served=served)
        subclass_keywords_require_given(snapshot, served)
        _family_member_reads_require_none(_f_snapshot=snapshot, _f_served=served)
        return (*imports, *(edit for each in served for edit in each.source_edits(snapshot, self.rationale)))
@dataclass(frozen=True, kw_only=True)
class DroppedTypeParameter(CodemodPayloadRecord):
    target: SourceRewriteTarget
    parameter: str
@dataclass(frozen=True)
class GenericDeclaration:
    source_class: ResolvedClassTarget
    symbol: str
    dropped: frozenset[str]
    @classmethod
    def require(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, parameters: frozenset[str]) -> GenericDeclaration:
        source_class = ResolvedClassTarget.from_rewrite_target(snapshot, target)
        declared = {parameter.name: parameter for parameter in source_class.node.type_params}
        for name in parameters:
            if name not in declared: raise ValueError(f'{source_class.qualname!r} declares no type parameter {name!r}')
            if not isinstance(declared[name], ast.TypeVar): raise ValueError(f"{source_class.qualname!r}'s {name!r} is not a plain type variable; a variadic or parameter-spec argument has no fixed position to drop")
        return cls(source_class, source_class.required_symbol(snapshot), parameters)
    @property
    def arity(self) -> int: return len(self.source_class.node.type_params)
    @property
    def kept_positions(self) -> tuple[int, ...]: return tuple((position for position, parameter in enumerate(self.source_class.node.type_params) if parameter.name not in self.dropped))
    def prefix_replacement(self, geometry: SourceTextGeometry) -> SourceTextSpanReplacement:
        node = self.source_class.node
        first = geometry.required_node_offsets(node.type_params[0])[0]
        last = geometry.required_node_offsets(node.type_params[-1])[1]
        opening = geometry.source.rindex('[', 0, first)
        closing = geometry.source.index(']', last)
        if geometry.source[opening + 1:first].strip() or geometry.source[last:closing].strip(' \t\n,'): raise ValueError(f"{self.source_class.qualname!r}'s type parameters carry comments")
        kept = tuple((geometry.source[slice(*geometry.required_node_offsets(node.type_params[position]))] for position in self.kept_positions))
        return SourceTextSpanReplacement.from_offsets(start_offset=opening, end_offset=closing + 1, replacement_source=f"[{', '.join(kept)}]" if kept else '')
@dataclass(frozen=True)
class DroppedArgument:
    subscript: ast.Subscript
    declaration: GenericDeclaration
    @property
    def arguments(self) -> tuple[ast.expr, ...]: return tuple(index.elts) if isinstance((index := self.subscript.slice), ast.Tuple) else (index,)
    @property
    def removed(self) -> tuple[ast.expr, ...]:
        kept = self.declaration.kept_positions
        return tuple((argument for position, argument in enumerate(self.arguments) if position not in kept))
    def replacement(self, geometry: SourceTextGeometry, where: str) -> SourceTextSpanReplacement:
        if len(self.arguments) != self.declaration.arity: raise ValueError(f'{where} passes {len(self.arguments)} arguments to {self.declaration.source_class.qualname!r}, which takes {self.declaration.arity}')
        start, end = geometry.required_node_offsets(self.subscript)
        value = geometry.source[slice(*geometry.required_node_offsets(self.subscript.value))]
        kept = tuple((geometry.source[slice(*geometry.required_node_offsets(self.arguments[position]))] for position in self.declaration.kept_positions))
        return SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=f"{value}[{', '.join(kept)}]" if kept else value)
@dataclass(frozen=True)
class ModuleTypeArguments:
    snapshot: CodemodSourceSnapshot
    file_path: str
    declarations: Mapping[str, GenericDeclaration]
    @cached_property
    def geometry(self) -> SourceTextGeometry: return SourceTextGeometry(self.snapshot.sources_by_file_path[self.file_path])
    @cached_property
    def arguments(self) -> tuple[DroppedArgument, ...]:
        resolver = ModuleClassReferenceResolver(self.snapshot.parsed_module_for_source_path(self.file_path), self.snapshot.required_class_family_index)
        found = tuple((DroppedArgument(node, self.declarations[symbol]) for node in ast.walk(self.snapshot.module_nodes_by_file_path[self.file_path]) if isinstance(node, ast.Subscript) and (symbol := resolver.symbol_for_reference(node.value)) in self.declarations))
        if {id(inner.subscript) for outer in found for argument in outer.arguments for inner in found if inner.subscript in ast.walk(argument)}:
            raise ValueError(f"{self.file_path} subscripts a class losing parameters inside another one's arguments; drop them in separate operations")
        return found
    @property
    def removed_reads(self) -> frozenset[int]: return frozenset((id(name) for argument in self.arguments for removed in argument.removed for name in ast.walk(removed) if isinstance(name, ast.Name)))
    def replacements(self) -> tuple[SourceTextSpanReplacement, ...]: return tuple((argument.replacement(self.geometry, f'{self.file_path}:{argument.subscript.lineno}') for argument in self.arguments))
    def string_spellings(self) -> tuple[str, ...]:
        pattern = re.compile(f"\\b(?:{'|'.join((re.escape(declaration.source_class.name) for declaration in self.declarations.values()))})\\s*\\[")
        return tuple((f'{self.file_path}:{node.lineno}' for node in ast.walk(self.snapshot.module_nodes_by_file_path[self.file_path]) if isinstance(node, ast.Constant) and isinstance(node.value, str) and pattern.search(node.value)))
@dataclass(frozen=True, kw_only=True)
class DropTypeParametersOperation(RepositorySourceReprovedOperation):
    parameters: tuple[DroppedTypeParameter, ...]
    def __post_init__(self) -> None:
        if not self.parameters: raise ValueError('Dropping type parameters requires at least one parameter')
    def declarations(self, snapshot: CodemodSourceSnapshot) -> dict[str, GenericDeclaration]:
        by_target: dict[SourceRewriteTarget, set[str]] = {}
        for dropped in self.parameters: by_target.setdefault(dropped.target, set()).add(dropped.parameter)
        return {declaration.symbol: declaration for declaration in tuple((GenericDeclaration.require(snapshot, target, frozenset(names)) for target, names in by_target.items()))}
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        declarations = self.declarations(snapshot)
        names = tuple((declaration.source_class.name for declaration in declarations.values()))
        modules = tuple((ModuleTypeArguments(snapshot, file_path, declarations) for file_path, source in snapshot.sources_by_file_path.items() if any((name in source for name in names))))
        if (spelled := tuple((spelling for module in modules for spelling in module.string_spellings()))): raise ValueError('String annotations subscript a class losing parameters: ' + ', '.join(spelled))
        removed = frozenset().union(*(module.removed_reads for module in modules))
        if (failures := tuple((f'{declaration.source_class.file_path}:{name.lineno} {declaration.source_class.qualname} reads {name.id!r}' for declaration in declarations.values() for part in (*declaration.source_class.node.bases, *declaration.source_class.node.keywords, *declaration.source_class.node.body) for name in ast.walk(part) if isinstance(name, ast.Name) and name.id in declaration.dropped and (id(name) not in removed)))):
            raise ValueError('Type parameters are still read: ' + '; '.join(failures))
        return tuple((_item for module in modules if (replacements := [*module.replacements(), *(declaration.prefix_replacement(module.geometry) for declaration in declarations.values() if declaration.source_class.file_path == module.file_path)]) for _item in module.geometry.physical_edits(file_path=module.file_path, replacements=sorted(replacements, key=lambda each: each.start_offset), rationale=self.rationale or 'Drop type parameters the family no longer reads.')))
