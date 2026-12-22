from __future__ import annotations
import ast
import builtins
import copy
import keyword as keyword_module
import re
from dataclasses import dataclass
from functools import cached_property
from nominal_refactor_advisor.assignment_projection import SingleAssignmentAndValueNameProjection
from nominal_refactor_advisor.ast_field_decoders import declared_annotations, end_column_offsets, end_line_numbers, optional_values, statement_start_line, variadic_parameters
from nominal_refactor_advisor.ast_projection import CallKeywords, LOOP_STATEMENT_NODES, StatementValue
from nominal_refactor_advisor.ast_tools import statements_without_docstring, walk_function_body_nodes
from nominal_refactor_advisor.class_families.declarative import declare_record
from nominal_refactor_advisor.class_families.parsed_index import IndexedClass
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.codemod import NominalConstructorCall
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_declaration_source import ClassBodySourceAuthority, PythonExpressionSourceFormatter
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceInsertion, SourceLineSpan, SourceSpanDeletion, SourceSpanReplacement, SourceTargetEditor, SourceTextGeometry, SourceTextReplacement, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import ConstructorKwargCarrierProjectionConcept, DataclassPayloadProjectionConcept, DerivedProjectionConcept
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, AnsweredUse
from nominal_refactor_advisor.refactors.authority_extraction import SourceDerivedAuthorityProjectionOperation
from nominal_refactor_advisor.refactors.carrier_fields import ClassDeclarationPromotionClass
from nominal_refactor_advisor.refactors.class_base import ClassAuthorityReferenceProof
from nominal_refactor_advisor.refactors.class_family_collection import ClassFamilyCollectionCandidate, ClassFamilyCollectionFactory, ClassFamilyCollectionMembershipProjection, ClassFamilyCollectionProjection, ClassFamilyCollectionSemanticMirrorRecipeBuilder, ClassFamilyCollectionSite, require_none
from nominal_refactor_advisor.refactors.class_overlap import DeclaredIntermediateBaseMixin
from nominal_refactor_advisor.refactors.dataclass_projection import DataclassAuthorityMappingRecipeBuilder, DataclassKeyValueElementRunProjection, DataclassPayloadAuthorityTarget, DataclassProjectionBoundary, DataclassesModuleReference, SourceDerivedDataclassProjection, SourceDerivedDataclassProjectionOperation, SourceDerivedDataclassProjectionRecipeParts
from nominal_refactor_advisor.refactors.function_projection_targets import FunctionReturnProjectionTarget, ProductFieldValue, ResolvedFunctionProjectionTarget, ReturnKeyValueSequenceProjectionTarget, from_function_location, from_return_node, return_key_value_sequence_projection_target_authority_field_value
from nominal_refactor_advisor.refactors.semantic_mirror import MappingSemanticMirrorRecipeBuilder, SemanticMirrorOperationTargets, SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.semantic_descent import SemanticAuthorityKind
from nominal_refactor_advisor.source_index import AstTargetDigest
from typing import Self, cast

DataclassConstructorFieldArgument = declare_record('DataclassConstructorFieldArgument', _bases=(ProductFieldValue,))
DataclassConstructorProjectionTarget = declare_record('DataclassConstructorProjectionTarget', [('constructor', 'NominalConstructorCall'), ('field_arguments', 'tuple[DataclassConstructorFieldArgument, ...]'), ('remaining_keywords', 'tuple[ast.keyword, ...]')], _bases=(ResolvedFunctionProjectionTarget,), namespace={'call_node': AliasProperty[ast.Call]('constructor.call_node')})
@dataclass(frozen=True)
class DataclassConstructorProjectionMethod:
    node: ast.FunctionDef
    constructor: NominalConstructorCall
    receiver_name: str
    parameter_names: tuple[str, ...]
    method_name = AliasProperty[str]('node.name')
    @classmethod
    def candidates_from_authority(cls, context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, constructor_symbol: str, remaining_keyword_names: tuple[str, ...]) -> tuple[DataclassConstructorProjectionMethod, ...]:
        return tuple((candidate for statement in authority.node.body if isinstance(statement, ast.FunctionDef) if (candidate := cls.from_method(context, authority, statement, constructor_symbol, remaining_keyword_names)) is not None))
    @classmethod
    def from_method(cls, context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, method_node: ast.FunctionDef, constructor_symbol: str, remaining_keyword_names: tuple[str, ...]) -> DataclassConstructorProjectionMethod | None:
        body = statements_without_docstring(method_node.body)
        if method_node.decorator_list or len(body) != 1 or (not isinstance(body[0], ast.Return)) or (not isinstance(body[0].value, ast.Call)) or variadic_parameters(method_node.args) or (not (positional_parameters := (*method_node.args.posonlyargs, *method_node.args.args))) or (len(method_node.args.posonlyargs) > 1):
            return None
        receiver = positional_parameters[0]
        if len(frozenset((parameter_names := tuple((parameter.arg for parameter in ((*method_node.args.args, *method_node.args.kwonlyargs) if method_node.args.posonlyargs else (*method_node.args.args[1:], *method_node.args.kwonlyargs))))))) != len(parameter_names) or frozenset(parameter_names) != frozenset(remaining_keyword_names):
            return None
        constructor = NominalConstructorCall.from_context(context, authority.file_path, method_node, body[0].value)
        return None if constructor is None or constructor.constructor_symbol != constructor_symbol or frozenset(constructor.keyword_names) != frozenset((*authority.field_names, *parameter_names)) or any((not cls.keyword_forwards_receiver_field(constructor, field_name, receiver.arg) for field_name in authority.field_names)) else None if any((not cls.keyword_forwards_parameter(constructor, parameter_name) for parameter_name in parameter_names)) else cls(node=method_node, constructor=constructor, receiver_name=receiver.arg, parameter_names=parameter_names)
    @staticmethod
    def keyword_forwards_receiver_field(constructor: NominalConstructorCall, field_name: str, receiver_name: str) -> bool:
        return bool((keyword := constructor.keyword_argument(field_name)) is not None and isinstance(keyword.value, ast.Attribute) and isinstance(keyword.value.value, ast.Name) and (keyword.value.value.id == receiver_name) and (keyword.value.attr == field_name))
    @staticmethod
    def keyword_forwards_parameter(constructor: NominalConstructorCall, parameter_name: str) -> bool: return bool((keyword := constructor.keyword_argument(parameter_name)) is not None and isinstance(keyword.value, ast.Name) and (keyword.value.id == parameter_name))
DataclassConstructorProjectionCandidate = declare_record('DataclassConstructorProjectionCandidate', [('projection', 'DataclassConstructorProjectionTarget'), ('authority_method', 'DataclassConstructorProjectionMethod'), ('source_replacement', 'SourceTextReplacement')])
@dataclass(frozen=True)
class DataclassConstructorProjectionDerivation(SourceDerivedDataclassProjection[DataclassConstructorProjectionTarget]):
    authority_method: DataclassConstructorProjectionMethod
    @classmethod
    def from_context(cls, context: CodemodSelectorContext, authority_reference: SourceRewriteTarget, projection_reference: SourceRewriteTarget) -> DataclassConstructorProjectionDerivation:
        boundary = DataclassProjectionBoundary.from_context(context, authority_reference, projection_reference)
        boundary.authority.require_transparent_direct_construction()
        candidates = tuple((candidate for node in walk_function_body_nodes(boundary.function.node.body) if isinstance(node, ast.Return) for call_node in StatementValue.of(node).walk() if isinstance(call_node, ast.Call) if (candidate := cls.candidate_from_call(context, boundary, call_node)) is not None))
        if len(candidates) != 1: raise ValueError(f'Dataclass authority and projection function must expose exactly one equivalent constructor projection; found {len(candidates)}')
        candidate = candidates[0]
        return cls(authority=boundary.authority, projection=candidate.projection, source_replacement=candidate.source_replacement, import_sources=(boundary.authority_import_source,) if boundary.authority_import_source is not None else (), authority_method=candidate.authority_method)
    @classmethod
    def candidate_from_call(cls, context: CodemodSelectorContext, boundary: DataclassProjectionBoundary, call_node: ast.Call) -> DataclassConstructorProjectionCandidate | None:
        if (constructor := NominalConstructorCall.from_context(context, boundary.function.source_path, boundary.function.node, call_node)) is None: return None
        field_name_set = frozenset(boundary.authority.field_names)
        if tuple((name for name in constructor.keyword_names if name in field_name_set)) != boundary.authority.field_names: return None
        field_arguments = tuple((DataclassConstructorFieldArgument(field_name=field_name, value_node=constructor.required_keyword_argument(field_name).value) for field_name in boundary.authority.field_names))
        remaining_keywords = tuple((keyword for keyword in constructor.keyword_arguments if keyword.arg not in field_name_set))
        if not cls.remaining_values_are_post_construction_safe(boundary.function, remaining_keywords) or len((authority_methods := DataclassConstructorProjectionMethod.candidates_from_authority(context, boundary.authority, constructor.constructor_symbol, tuple((cast(str, keyword.arg) for keyword in remaining_keywords))))) != 1:
            return None
        projection = DataclassConstructorProjectionTarget(source_path=boundary.function.source_path, function_qualname=boundary.function.function_qualname, target=boundary.function.target, node=boundary.function.node, constructor=constructor, field_arguments=field_arguments, remaining_keywords=remaining_keywords)
        return None if (source_replacement := cls._constructor_replacement(context, boundary.authority, projection, authority_methods[0])) is None else DataclassConstructorProjectionCandidate(projection=projection, authority_method=authority_methods[0], source_replacement=source_replacement)
    @staticmethod
    def remaining_values_are_post_construction_safe(function: ResolvedFunctionProjectionTarget, keywords: tuple[ast.keyword, ...]) -> bool:
        parameter_names = frozenset(function.target.parameters)
        return all((isinstance(keyword.value, ast.Constant) or (isinstance(keyword.value, ast.Name) and keyword.value.id in parameter_names) for keyword in keywords))
    @staticmethod
    def _constructor_replacement(context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, projection: DataclassConstructorProjectionTarget, authority_method: DataclassConstructorProjectionMethod) -> SourceTextReplacement | None:
        source = context.sources_by_file_path[projection.source_path]
        if (offsets := (geometry := SourceTextGeometry(source)).node_offsets(projection.call_node)) is None or (replacement_span := SourceTextSpan.from_offsets(offsets)).contains_comment(source): return None
        replacement_call = ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id=authority.name, ctx=ast.Load()), args=[], keywords=[ast.keyword(arg=field.field_name, value=copy.deepcopy(field.value_node)) for field in projection.field_arguments]), attr=authority_method.method_name, ctx=ast.Load()), args=[], keywords=[copy.deepcopy(keyword) for keyword in projection.remaining_keywords])
        return replacement_span.replacement(source, PythonExpressionSourceFormatter().replacement_source(ast.fix_missing_locations(replacement_call), line_prefix=geometry.line_indent(replacement_span.start_offset)))
DeriveDataclassConstructorProjectionOperation = declare_record('DeriveDataclassConstructorProjectionOperation', _bases=(SourceDerivedDataclassProjectionOperation[DataclassConstructorProjectionTarget],), kw_only=True, namespace={'derivation_cls': DataclassConstructorProjectionDerivation})
@dataclass(frozen=True, kw_only=True)
class DataclassConstructorProjectionMappingRecipeBuilder(DataclassAuthorityMappingRecipeBuilder[ResolvedFunctionProjectionTarget, SourceDerivedDataclassProjectionRecipeParts[DataclassConstructorProjectionTarget]], ConstructorKwargCarrierProjectionConcept):
    finding: RefactorFinding
    projection_label = 'dataclass constructor projection'
    executable_recipe_label = 'executable authority recipe'
    rejection_requirement = 'one nominal constructor call that is equivalent to a direct authority method'
    operation_cls = DeriveDataclassConstructorProjectionOperation
    def projection_shape_is_applicable(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> bool:
        if (function_return := FunctionReturnProjectionTarget.from_return_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line)) is None: return False
        field_names = frozenset(self.finding.metrics.plan_field_names)
        return any((field_names <= frozenset(CallKeywords.of(call.keywords).names) for call in ast.walk(function_return.return_node.value) if isinstance(call, ast.Call)))
    def projection_target(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> ResolvedFunctionProjectionTarget | None: return FunctionReturnProjectionTarget.from_return_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line)
DataclassKeyValueSequenceProjectionCandidate = declare_record('DataclassKeyValueSequenceProjectionCandidate', [('projection', 'ReturnKeyValueSequenceProjectionTarget'), ('element_run', 'DataclassKeyValueElementRunProjection'), ('dataclasses_reference', 'DataclassesModuleReference'), ('source_replacement', 'SourceTextReplacement')])
@dataclass(frozen=True)
class DataclassKeyValueSequenceProjectionDerivation(SourceDerivedDataclassProjection[ReturnKeyValueSequenceProjectionTarget]):
    element_run: DataclassKeyValueElementRunProjection
    dataclasses_reference: DataclassesModuleReference
    @classmethod
    def from_context(cls, context: CodemodSelectorContext, authority_reference: SourceRewriteTarget, projection_reference: SourceRewriteTarget) -> DataclassKeyValueSequenceProjectionDerivation:
        boundary = DataclassProjectionBoundary.from_context(context, authority_reference, projection_reference)
        candidates = tuple((candidate for node in walk_function_body_nodes(boundary.function.node.body) if isinstance(node, ast.Return) if (candidate := cls.candidate_from_return(context, boundary, node)) is not None))
        if len(candidates) != 1: raise ValueError(f'Dataclass authority and projection function must expose exactly one exhaustive return-pair sequence; found {len(candidates)}')
        candidate = candidates[0]
        return cls(authority=boundary.authority, projection=candidate.projection, source_replacement=candidate.source_replacement, import_sources=tuple((import_source for import_source in (boundary.authority_import_source, candidate.dataclasses_reference.import_source) if import_source is not None)), element_run=candidate.element_run, dataclasses_reference=candidate.dataclasses_reference)
    @classmethod
    def candidate_from_return(cls, context: CodemodSelectorContext, boundary: DataclassProjectionBoundary, return_node: ast.Return) -> DataclassKeyValueSequenceProjectionCandidate | None:
        if (projection := from_return_node(boundary.function, return_node, boundary.authority.field_names)) is None: return None
        element_run = DataclassKeyValueElementRunProjection.from_targets(boundary.authority, projection)
        dataclasses_reference = DataclassesModuleReference.from_projection(context, projection)
        if element_run is None or dataclasses_reference is None or (not element_run.instance.owner_has_nominal_authority_type(context, boundary.authority, projection, boundary.authority_import_source)): return None
        return None if (source_replacement := cls._key_value_replacement(context, boundary.authority, projection, element_run, dataclasses_reference)) is None else DataclassKeyValueSequenceProjectionCandidate(projection=projection, element_run=element_run, dataclasses_reference=dataclasses_reference, source_replacement=source_replacement)
    @staticmethod
    def _key_value_replacement(context: CodemodSelectorContext, authority: DataclassPayloadAuthorityTarget, projection: ReturnKeyValueSequenceProjectionTarget, element_run: DataclassKeyValueElementRunProjection, dataclasses_reference: DataclassesModuleReference) -> SourceTextReplacement | None:
        source = context.sources_by_file_path[projection.source_path]
        geometry = SourceTextGeometry(source)
        first_offsets = geometry.node_offsets(element_run.first_element_node)
        last_offsets = geometry.node_offsets(element_run.last_element_node)
        sequence_offsets = geometry.node_offsets(projection.sequence_node)
        owner_source = geometry.segment_for_node(element_run.instance.owner_node)
        if first_offsets is None or last_offsets is None or sequence_offsets is None or (owner_source is None) or (replacement_span := SourceTextSpan(start_offset=first_offsets[0], end_offset=last_offsets[1])).contains_comment(source):
            return None
        has_trailing_comma = source[last_offsets[1]:sequence_offsets[1]].lstrip().startswith(',')
        indentation = ' ' * element_run.first_element_node.col_offset
        continuation_indentation = f'{indentation}    '
        nested_indentation = f'{continuation_indentation}    '
        value_indentation = f'{nested_indentation}    '
        return replacement_span.replacement(source, f"*(\n{continuation_indentation}(\n{nested_indentation}field.name,\n{nested_indentation}getattr(\n{value_indentation}{owner_source},\n{value_indentation}field.name,\n{nested_indentation})\n{continuation_indentation})\n{continuation_indentation}for field in {dataclasses_reference.expression}.fields(\n{nested_indentation}{authority.name}\n{continuation_indentation})\n{indentation}){('' if has_trailing_comma else ',')}")
DeriveDataclassKeyValueSequenceProjectionOperation = declare_record('DeriveDataclassKeyValueSequenceProjectionOperation', _bases=(SourceDerivedDataclassProjectionOperation[ReturnKeyValueSequenceProjectionTarget],), kw_only=True, namespace={'derivation_cls': DataclassKeyValueSequenceProjectionDerivation})
@dataclass(frozen=True, kw_only=True)
class DataclassKeyValueSequenceProjectionMappingRecipeBuilder(DataclassAuthorityMappingRecipeBuilder[ReturnKeyValueSequenceProjectionTarget, SourceDerivedDataclassProjectionRecipeParts[ReturnKeyValueSequenceProjectionTarget]], DataclassPayloadProjectionConcept):
    finding: RefactorFinding
    projection_label = 'dataclass key/value sequence projection'
    executable_recipe_label = 'executable instance-field recipe'
    rejection_requirement = 'one contiguous, exhaustive, declaration-ordered run of direct pair values read from a nominally typed authority instance'
    operation_cls = DeriveDataclassKeyValueSequenceProjectionOperation
    def projection_shape_is_applicable(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> bool:
        if (function_return := FunctionReturnProjectionTarget.from_return_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line)) is None or not isinstance(function_return.return_node.value, ast.Tuple | ast.List):
            return False
        field_names = frozenset(self.finding.metrics.plan_field_names)
        return any((field_value is not None and field_value.field_name in field_names for element in function_return.return_node.value.elts for field_value in (return_key_value_sequence_projection_target_authority_field_value(element),)))
    def projection_target(self, seed: SemanticMirrorRecipeSeedLocations, source_path: str) -> ReturnKeyValueSequenceProjectionTarget | None: return from_function_location(self, source_path=source_path, function_qualname=seed.projection.subject_symbol, line=seed.projection.line, field_names=self.finding.metrics.plan_field_names)
@dataclass(frozen=True)
class EnumStringMemberDeclaration:
    name: str
    value: str
    @classmethod
    def from_statement(cls, statement: ast.stmt) -> EnumStringMemberDeclaration | None:
        if (pair := SingleAssignmentAndValueNameProjection(statement).pair) is None: return None
        name, value = pair
        return None if name.startswith('_') or not isinstance(value, ast.Constant) or (not isinstance(value.value, str)) else cls(name=name, value=value.value)
@dataclass(frozen=True)
class EnumStringAuthority:
    target: ResolvedClassTarget
    members: tuple[EnumStringMemberDeclaration, ...]
    @classmethod
    def from_target(cls, target: ResolvedClassTarget) -> EnumStringAuthority:
        if not ClassDeclarationPromotionClass(target.node).is_enum_class: raise ValueError('Enum subset authority must be an enum class')
        members = tuple((member for statement in target.node.body if (member := EnumStringMemberDeclaration.from_statement(statement)) is not None))
        if not members: raise ValueError('Enum subset authority has no string-valued members')
        if len(frozenset((member_values := tuple((member.value for member in members))))) != len(member_values): raise ValueError('Enum subset authority has aliased string values')
        return cls(target=target, members=members)
    def members_for_values(self, values: frozenset[str]) -> tuple[EnumStringMemberDeclaration, ...] | None: return None if not (selected := tuple((member for member in self.members if member.value in values))) or frozenset((member.value for member in selected)) != values else selected
@dataclass(frozen=True)
class EnumSubsetProjection:
    statement: ast.Assign | ast.AnnAssign
    members: tuple[EnumStringMemberDeclaration, ...]
    @property
    def assignment_name(self) -> str: return SingleAssignmentAndValueNameProjection(self.statement).required_name
    @property
    def accessor_name(self) -> str: return self.accessor_name_for_assignment(self.assignment_name)
    @classmethod
    def from_statement(cls, statement: ast.stmt, authority: EnumStringAuthority, reference: ClassAuthorityReferenceProof) -> EnumSubsetProjection | None:
        if (pair := SingleAssignmentAndValueNameProjection(statement).pair) is None or pair[0] == '__all__': return None
        _assignment_name, value = pair
        return None if (values := cls.frozenset_values(value, reference.unavailable_builtin_names)) is None else None if (members := authority.members_for_values(values)) is None else cls(statement=cast(ast.Assign | ast.AnnAssign, statement), members=members)
    @staticmethod
    def frozenset_values(value: ast.AST, unavailable_builtin_names: frozenset[str]) -> frozenset[str] | None:
        return None if (elements := ClassFamilyCollectionFactory.FROZENSET.elements(value, unavailable_builtin_names)) is None else None if not (values := frozenset((element.value for element in elements if isinstance(element, ast.Constant) and isinstance(element.value, str)))) or len(values) != len(elements) else values
    @staticmethod
    def accessor_name_for_assignment(assignment_name: str) -> str:
        identifier = re.sub('[^0-9A-Za-z_]+', '_', assignment_name.strip('_').lower())
        return 'derived_values' if not (identifier := re.sub('_+', '_', identifier).strip('_')) else f'derived_{identifier}' if identifier[0].isdigit() or keyword_module.iskeyword(identifier) else identifier
@dataclass(frozen=True)
class EnumSubsetDerivation:
    authority: EnumStringAuthority
    projection_module: AstTargetDigest
    projection: EnumSubsetProjection
    import_source: str | None
    @classmethod
    def from_context(cls, context: CodemodSelectorContext, authority_reference: SourceRewriteTarget, projection_reference: SourceRewriteTarget) -> EnumSubsetDerivation:
        _authority_id, authority_digest, authority_node = context.target_node_for_rewrite_target(authority_reference)
        if not authority_digest.node_kind.is_class or not isinstance(authority_node, ast.ClassDef): raise ValueError('Enum subset authority must target a class')
        if '.' in authority_digest.qualname: raise ValueError('Enum subset authority must be top level')
        if not (projection_module := context.source_index.target_by_id[projection_reference.required_target_id(context.source_index)]).node_kind.is_module: raise ValueError('Enum subset projection must target a module')
        resolved_authority = ResolvedClassTarget.from_digest(authority_digest, authority_node)
        authority = EnumStringAuthority.from_target(resolved_authority)
        authority_reference_proof = ClassAuthorityReferenceProof.from_context(context, resolved_authority, resolved_authority.file_path)
        authority_reference_proof.required_import_source(context)
        if ClassFamilyCollectionFactory.FROZENSET.is_shadowed(authority_reference_proof.unavailable_builtin_names): raise ValueError('Enum authority shadows the frozenset constructor')
        projection_reference_proof = ClassAuthorityReferenceProof.from_context(context, resolved_authority, projection_module.file_path)
        projections = tuple((projection for statement in projection_reference_proof.projection_module.module.body if (projection := EnumSubsetProjection.from_statement(statement, authority, projection_reference_proof)) is not None))
        if len(projections) != 1: raise ValueError(f'Enum authority and projection module must expose exactly one literal frozenset subset; found {len(projections)}')
        if (projection := projections[0]).accessor_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(authority_node.body): raise ValueError(f'Enum authority already binds {projection.accessor_name!r}')
        return cls(authority=authority, projection_module=projection_module, projection=projection, import_source=projection_reference_proof.required_import_source(context))
    projection_path = AliasProperty[str]('projection_module.file_path')
    def method_source(self, indentation: str) -> str: return f"\n{indentation}@classmethod\n{indentation}def {self.projection.accessor_name}(cls) -> frozenset[str]:\n{indentation}    return frozenset((\n{''.join((f'{indentation}        cls.{member.name}.value,\n' for member in self.projection.members))}{indentation}    ))\n"
    def assignment_source(self) -> str:
        projection = self.projection
        value_source = f'{self.authority.target.name}.{projection.accessor_name}()'
        return f'{projection.assignment_name}: {ast.unparse(projection.statement.annotation)} = {value_source}' if isinstance(projection.statement, ast.AnnAssign) else f'{projection.assignment_name} = {value_source}'
    def append_authority_import_edits(self, edits, owner):
        if self.import_source is not None: edits.extend(owner.required_import_mutations(self.projection_path, import_source=self.import_source, default_rationale='Import the enum subset authority.'))
@dataclass(frozen=True, kw_only=True)
class DeriveEnumSubsetOperation(SourceDerivedAuthorityProjectionOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        derivation = self.required_derivation(snapshot)
        authority_target = derivation.authority.target
        body_authority = ClassBodySourceAuthority(authority_target.node, snapshot.sources_by_file_path[authority_target.file_path])
        edits: list[NominalSourceEdit] = [SourceInsertion(file_path=authority_target.file_path, insertion_line=(authority_target.node.end_lineno or 0) + 1, inserted_lines=SourceTargetEditor.source_lines(derivation.method_source(body_authority.indentation)), rationale=self.rationale_text(f'Declare {derivation.projection.accessor_name!r} on {authority_target.name!r}.'))]
        derivation.append_authority_import_edits(edits, self)
        statement = derivation.projection.statement
        edits.append(SourceSpanReplacement(file_path=derivation.projection_path, span=SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno), replacement_lines=SourceTargetEditor.source_lines(derivation.assignment_source()), rationale=self.rationale_text(f'Derive {derivation.projection.assignment_name!r} from {authority_target.name!r}.')))
        return tuple(edits)
    def required_derivation(self, context: CodemodSelectorContext) -> EnumSubsetDerivation: return EnumSubsetDerivation.from_context(context, self.target, self.projection_target)
@dataclass(frozen=True, kw_only=True)
class EnumSubsetSemanticMirrorRecipeBuilder(MappingSemanticMirrorRecipeBuilder, DerivedProjectionConcept):
    finding: RefactorFinding
    @cached_property
    def targets(self) -> SemanticMirrorOperationTargets | None: return None if (targets := SemanticMirrorOperationTargets.from_finding(self, self.finding)) is None or not ClassDeclarationPromotionClass(targets.authority.node).is_enum_class else targets
    @cached_property
    def candidate_operation(self) -> DeriveEnumSubsetOperation | None: return None if self.targets is None else DeriveEnumSubsetOperation(target=SourceRewriteTarget(target_id=self.targets.authority.target_id), projection_target=SourceRewriteTarget(target_id=self.targets.projection_module.target_id))
    @classmethod
    def for_finding(cls, finding: RefactorFinding, context: CodemodSelectorContext) -> Self | None: return None if (builder := super().for_finding(finding, context)) is None or builder.candidate_operation is None else builder
    @cached_property
    def proven_operation(self) -> DeriveEnumSubsetOperation | None:
        if (operation := self.candidate_operation) is None: return None
        try: operation.required_derivation(self)
        except ValueError: return None
        return operation
    def recipe(self) -> RefactorRecipe | None:
        return None if (operation := self.proven_operation) is None or self.targets is None else RefactorRecipe(recipe_id=f'{self.finding.stable_id}-derive-enum-subset-mapping', reason='Move enum subset projection behind the enum authority.').with_authority_claim(ast_target_authority_claim_from_target(self.targets.authority, authority_kind=SemanticAuthorityKind.ENUM)).with_operation(operation)
    def rejection_reason(self) -> str:
        if (operation := self.candidate_operation) is None: return 'semantic mirror finding does not resolve one enum authority and one projection module'
        try: operation.required_derivation(self)
        except ValueError as error: return str(error)
        return 'enum subset projection has an executable authority recipe'
def _tuple_return_kind(node: ast.Return) -> str | None:
    if (value := node.value) is None: return None
    if isinstance(value, ast.Tuple):
        if len(value.elts) == 0: return 'empty'
        if len(value.elts) == 1: return 'value'
    return None
def _find_returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.Return]:
    returns: list[ast.Return] = []
    _collect_returns(function.body, returns)
    return returns
def _collect_returns(stmts: list[ast.stmt], into: list[ast.Return]) -> None:
    for stmt in stmts:
        if isinstance(stmt, ast.Return): into.append(stmt)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)): pass
        elif isinstance(stmt, (ast.If, ast.With, ast.AsyncWith)):
            _collect_returns(stmt.body, into)
            if hasattr(stmt, 'orelse'): _collect_returns(stmt.orelse, into)
        elif isinstance(stmt, LOOP_STATEMENT_NODES):
            _collect_returns(stmt.body, into)
            _collect_returns(stmt.orelse, into)
        elif isinstance(stmt, (ast.Try, ast.TryStar)):
            _collect_returns(stmt.body, into)
            for handler in stmt.handlers:
                if handler.body: _collect_returns(handler.body, into)
            _collect_returns(stmt.orelse, into)
            _collect_returns(stmt.finalbody, into)
        elif isinstance(stmt, ast.Match):
            for case in stmt.cases: _collect_returns(case.body, into)
def _classify_returns(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[tuple[ast.Return, str]]:
    classified: list[tuple[ast.Return, str]] = []
    for ret in _find_returns(function):
        if (kind := _tuple_return_kind(ret)) is None: raise ValueError(f'return at line {ret.lineno} does not return a zero-or-one tuple')
        classified.append((ret, kind))
    return classified
@dataclass(frozen=True, kw_only=True)
class FlattenTupleReturnOperation(RepositorySourceReprovedOperation):
    method_name: str
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        self.required_source_path(snapshot, self.operation_key())
        if (qualname := self.target.qualname) is None: raise ValueError('flatten_tuple_return requires a class target')
        base = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        base_symbol = base.required_symbol(snapshot)
        if (function := self._find_method(base.node, self.method_name)) is None: raise ValueError(f'`{qualname}` does not declare `{self.method_name}`')
        all_symbols = [base_symbol, *snapshot.required_class_family_index.descendant_symbols(base_symbol)]
        overrides: list[tuple[ResolvedClassTarget, ast.FunctionDef | ast.AsyncFunctionDef]] = [(resolved, method) for symbol in all_symbols if (cls := snapshot.required_class_family_index.class_for(symbol)) is not None if (method := self._find_method((resolved := ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=cls.file_path, qualname=cls.qualname))).node, self.method_name)) is not None]
        replacements: dict[str, list[SourceTextSpanReplacement]] = {}
        geometries: dict[str, SourceTextGeometry] = {}
        def geometry(file_path: str) -> SourceTextGeometry: return geometries.setdefault(file_path, SourceTextGeometry(snapshot.sources_by_file_path[file_path]))
        def add(file_path: str, start: int, end: int, text: str) -> None: replacements.setdefault(file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=text))
        for resolved_class, method in overrides:
            for ret, kind in _classify_returns(method):
                geo = geometry(resolved_class.file_path)
                for optional_value in optional_values(ret):
                    start, end = geo.required_node_offsets(optional_value)
                    if kind == 'empty': add(resolved_class.file_path, start, end, 'None')
                    elif kind == 'value':
                        assert isinstance(optional_value, ast.Tuple) and len(optional_value.elts) == 1
                        add(resolved_class.file_path, start, end, ast.unparse(optional_value.elts[0]))
            for declared_annotation in declared_annotations(method):
                geo = geometry(resolved_class.file_path)
                start, end = geo.required_node_offsets(declared_annotation)
                if (new_annotation := self._flatten_annotation((annotation_src := ast.unparse(declared_annotation)))) != annotation_src: add(resolved_class.file_path, start, end, new_annotation)
        for use in AnsweredMethod(snapshot, base, function).answering_calls():
            geo = geometry(use.file_path)
            self._rewrite_reader(use, snapshot, geo, replacements)
        return tuple((geometry(file_path).nominal_edit(file_path=file_path, replacements=tuple(sorted(file_replacements, key=lambda r: r.start_offset)), rationale=self.rationale or f'Flatten `{qualname}.{self.method_name}` from zero-or-one tuple to Optional.') for file_path, file_replacements in replacements.items() if file_replacements))
    @staticmethod
    def _find_method(class_node: ast.ClassDef, name: str) -> ast.FunctionDef | ast.AsyncFunctionDef | None: return next((node for node in class_node.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name), None)
    @staticmethod
    def _flatten_annotation(source: str) -> str:
        try: node = ast.parse(source, mode='eval').body
        except SyntaxError: return source
        return f'{ast.unparse(node.slice.elts[0])} | None' if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and (node.value.id == 'tuple') and isinstance(node.slice, ast.Tuple) and (len(node.slice.elts) == 2) and isinstance(node.slice.elts[1], ast.Constant) and (node.slice.elts[1].value is Ellipsis) else source
    def _rewrite_reader(self, use: AnsweredUse, snapshot: CodemodSourceSnapshot, geometry: SourceTextGeometry, replacements: dict[str, list[SourceTextSpanReplacement]]) -> None:
        if (parent := (parents := snapshot.parsed_module_for_source_path(use.file_path).fact(ModuleNodeIndex).parents).get((call_node := use.node))) is None:
            raise ValueError(f'{use.where} calls `{self.method_name}` but the call has no parent in the AST')
        if isinstance(parent, ast.For) and parent.iter is call_node:
            if parent.orelse: raise ValueError(f'{use.where} has an else clause on the for loop; flatten_tuple_return cannot rewrite for/else')
            target_src = ast.unparse(parent.target)
            call_src = ast.unparse(use.node)
            start, _end = geometry.required_node_offsets(parent)
            header_line = geometry.source[start:].split('\n', 1)[0]
            new_header = f'{header_line[:len(header_line) - len(header_line.lstrip())]}if ({target_src} := {call_src}) is not None:'
            replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=start + len(header_line), replacement_source=new_header))
            return
        if isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and (parent.func.id == 'iter') and (len(parent.args) == 1) and isinstance((grandparent := parents.get(parent)), ast.Call) and isinstance(grandparent.func, ast.Name) and (grandparent.func.id == 'next') and (len(grandparent.args) >= 1):
            _call_src = ast.unparse(use.node)
            _start, end = geometry.required_node_offsets(grandparent)
            replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=_start, end_offset=end, replacement_source=_call_src))
            return
        if isinstance(parent, (ast.If, ast.BoolOp)): return
        if isinstance(parent, ast.Return) and parent.value is call_node:
            _call_src_2 = ast.unparse(use.node)
            assert parent.value is not None
            _start_2, _end_2 = geometry.required_node_offsets(parent.value)
            replacements.setdefault(use.file_path, []).append(SourceTextSpanReplacement.from_offsets(start_offset=_start_2, end_offset=_end_2, replacement_source=f'((_r := {_call_src_2}),) if _r is not None else ()'))
            return
        if isinstance(parent, ast.Starred) and parent.value is call_node: return
        raise ValueError(f"{use.where} reads `{self.method_name}` in a context this operation cannot rewrite: {type(parent).__name__} at line {getattr(parent, 'lineno', '?')}")
HoistedAttribute = declare_record('HoistedAttribute', [('name', 'str'), ('statements', 'tuple[ast.Assign | ast.AnnAssign, ...]')])
@dataclass(frozen=True)
class SubsetFamilyBase(DeclaredIntermediateBaseMixin):
    site: ClassFamilyCollectionSite
    statement: ast.Assign | ast.AnnAssign
    collection: ClassFamilyCollectionProjection
    members: tuple[IndexedClass, ...]
    """The roster's members in declaration order."""
    member_bases: tuple[ast.expr, ...]
    """Each member's base naming the authority, in member order."""
    module_path: str
    source_lines: tuple[str, ...]
    hoisted: tuple[HoistedAttribute, ...]
    @classmethod
    def from_context(cls, context: CodemodSelectorContext, authority_reference: SourceRewriteTarget, projection_reference: SourceRewriteTarget, base_name: str, docstring: str) -> SubsetFamilyBase:
        NeedsInput.fail_if(not base_name.isidentifier(), f'`{base_name}` is not a class name: the pick names the base', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(not docstring.strip(), f'`{base_name}` needs a one-line docstring saying what its members share', NeededInput.OWNER_PICK)
        site = ClassFamilyCollectionSite.from_context(context, authority_reference, projection_reference)
        proof = site.proof
        statement, collection = cls.roster(site)
        index = proof.class_index
        indexed = tuple((index.class_for(symbol) for symbol in collection.projected_symbols))
        if any((member is None for member in indexed)): raise ValueError('a roster member has no indexed declaration')
        members = tuple(sorted((member for member in indexed if member is not None), key=lambda m: m.line))
        NeedsInput.fail_if(len((paths := {member.file_path for member in members})) != 1, "the roster's members are declared in more than one module, so no one place declares their base before all of them", NeededInput.SOURCE_CHANGE)
        module_path, = paths
        NeedsInput.fail_if(module_path != site.projection_module.file_path, "the roster sits in another module than its members: declaring their base there also needs the roster's import of it", NeededInput.OPERATION)
        declared_order = tuple((member.symbol for member in members))
        NeedsInput.fail_if(not collection.factory.preserves_member_sequence(collection.projected_symbols, declared_order), f"`{SingleAssignmentAndValueNameProjection(statement).required_name}` lists its members out of declaration order, and the base's members come in declaration order: the order is its own fact, so reorder the roster or the declarations first", NeededInput.SOURCE_CHANGE)
        if any(('.' in member.qualname for member in members)): raise ValueError('a roster member is nested in another class')
        cls.require_no_direct_subclass_reads(context, site.authority.name)
        if statement.lineno <= max((member.node.end_lineno or member.line for member in members)):
            raise ValueError("the roster runs before its last member is declared, so the base's members at that point are not all of them")
        NeedsInput.fail_if(base_name in cls.module_bindings((module := context.module_nodes_by_file_path[module_path])), f'`{base_name}` is already bound in {module_path}', NeededInput.OWNER_PICK)
        creation_keywords = tuple((keyword.name for keyword in CallKeywords.of(site.authority.node.keywords).named if isinstance(keyword.value, ast.Constant) and keyword.value.value is None))
        NeedsInput.fail_if(proof.authority_declaration.declares_autoregister_meta and (not creation_keywords), f'`{site.authority.name}` registers each class its creation makes, and its header declares no keyword that keeps an unnamed base out', NeededInput.PROOF)
        require_none(context, ClassFamilyCollectionCandidate(statement=statement, collection=collection, membership=ClassFamilyCollectionMembershipProjection.DIRECT_SUBCLASSES))
        return cls(site=site, statement=statement, collection=collection, members=members, member_bases=tuple((cls.authority_base(member, proof.authority_symbol) for member in members)), module_path=module_path, source_lines=tuple(context.sources_by_file_path[module_path].splitlines()), base_name=base_name, docstring=docstring.strip(), creation_keywords=creation_keywords, hoisted=cls.hoisted_attributes(members, tuple((sibling for symbol in proof.class_index.children_by_symbol.get(proof.authority_symbol, ()) if symbol not in declared_order and (sibling := index.class_for(symbol)) is not None)), index, proof.authority_symbol, module, statement_start_line(members[0].node)))
    @staticmethod
    def roster(site: ClassFamilyCollectionSite) -> tuple[ast.Assign | ast.AnnAssign, ClassFamilyCollectionProjection]:
        proof = site.proof
        family = frozenset(proof.class_index.children_by_symbol.get(proof.authority_symbol, ()))
        rosters = tuple(((statement, collection) for statement in site.statements if (pair := SingleAssignmentAndValueNameProjection(statement).pair) is not None and pair[0] != '__all__' for collection in ClassFamilyCollectionProjection.from_value(pair[1], proof.reference.unavailable_builtin_names, proof.reference.resolver, proof.descendant_symbols) if len(set(collection.projected_symbols)) == len(collection.projected_symbols) >= 2 and frozenset(collection.projected_symbols) < family and (proof.holder_symbol not in collection.projected_symbols)))
        if len(rosters) != 1: raise ValueError(f'needs exactly one literal naming some of the `{proof.authority_name}` members; found {len(rosters)}')
        statement, collection = rosters[0]
        return (cast(ast.Assign | ast.AnnAssign, statement), collection)
    @staticmethod
    def authority_base(member: IndexedClass, authority_symbol: str) -> ast.expr:
        if authority_symbol not in member.resolved_base_symbols: raise ValueError(f'`{member.simple_name}` is not a direct subclass of the authority')
        simple = authority_symbol.rsplit('.', 1)[-1]
        bases = tuple((base for base in member.node.bases if (declared := ClassSymbolResolutionAuthority.declared_base_name(base)) is not None and declared.rsplit('.', 1)[-1] == simple))
        if len(bases) != 1: raise ValueError(f'`{member.simple_name}` does not name the authority by exactly one base')
        return bases[0]
    @staticmethod
    def require_no_direct_subclass_reads(context: CodemodSelectorContext, authority_name: str) -> None:
        for path, module in context.module_nodes_by_file_path.items():
            for node in ast.walk(module):
                match node:
                    case ast.Attribute(attr='__subclasses__', value=value) if ast.unparse(value).rsplit('.', 1)[-1] == authority_name:
                        raise NeedsInput(f'`{authority_name}.__subclasses__()` is read at {path}:{node.lineno}, and the rebased members leave it', NeededInput.SOURCE_CHANGE)
    @staticmethod
    def module_bindings(module: ast.Module) -> dict[str, int]:
        bound: dict[str, int] = {}
        for statement in module.body:
            names: tuple[str, ...] = ()
            match statement:
                case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name): names = (name,)
                case ast.Import(names=aliases) | ast.ImportFrom(names=aliases): names = tuple(((alias.asname or alias.name).split('.')[0] for alias in aliases))
                case ast.Assign(targets=targets): names = tuple((node.id for target in targets for node in ast.walk(target) if isinstance(node, ast.Name)))
                case ast.AnnAssign(target=ast.Name(id=name)): names = (name,)
            for name in names: bound.setdefault(name, statement.lineno)
        return bound
    @classmethod
    def hoisted_attributes(
        cls,
        members: tuple[IndexedClass, ...],
        siblings: tuple[IndexedClass, ...],
        index,
        authority_symbol: str,
        module: ast.Module,
        insertion_line: int,
    ) -> tuple[HoistedAttribute, ...]:
        bindings = cls.module_bindings(module)
        slots = cls.ancestor_attributes(index, authority_symbol)
        declared = [cls.class_attributes(member.node) for member in members]
        outside = [cls.class_attributes(sibling.node) for sibling in siblings]
        hoisted: list[HoistedAttribute] = []
        for name, first in declared[0].items():
            statements = tuple(attributes.get(name) for attributes in declared)
            if any(statement is None for statement in statements): continue
            if name.startswith("__"): continue
            keys = {cls.declaration_key(statement) for statement in statements}
            if len(keys) != 1: continue
            if name not in slots and any(
                name in attributes and cls.declaration_key(attributes[name]) in keys
                for attributes in outside
            ):
                continue
            reads = {
                node.id
                for node in ast.walk(first.value)
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
            }
            if not all(
                (name_read in bindings and bindings[name_read] < insertion_line)
                or (name_read not in bindings and hasattr(builtins, name_read))
                for name_read in reads
            ):
                continue
            hoisted.append(HoistedAttribute(name, statements))  # type: ignore[arg-type]
        return tuple(hoisted)
    @staticmethod
    def class_attributes(node: ast.ClassDef) -> dict[str, ast.Assign | ast.AnnAssign]:
        found: dict[str, ast.Assign | ast.AnnAssign] = {}
        repeated: set[str] = set()
        for statement in node.body:
            match statement:
                case ast.Assign(targets=[ast.Name(id=name)]) | ast.AnnAssign(target=ast.Name(id=name), value=ast.expr()) if statement.lineno > node.lineno:
                    if name in found: repeated.add(name)
                    found[name] = statement
        return {name: statement for name, statement in found.items() if name not in repeated}
    @staticmethod
    def declaration_key(statement: ast.Assign | ast.AnnAssign) -> str:
        annotation = statement.annotation if isinstance(statement, ast.AnnAssign) else None
        return ast.dump(statement.value) + "|" + (ast.dump(annotation) if annotation else "")
    @staticmethod
    def ancestor_attributes(index, authority_symbol: str) -> frozenset[str]:
        names: set[str] = set()
        frontier = [authority_symbol]
        seen: set[str] = set()
        while frontier:
            if (symbol := frontier.pop()) in seen: continue
            seen.add(symbol)
            if (declaration := index.class_for(symbol)) is None: continue
            names.update(declaration.member_binding_names)
            frontier.extend(declaration.resolved_base_symbols)
        return frozenset(names)
    # ---- rendering
    @property
    def authority_spelling(self) -> str: return ast.unparse(self.member_bases[0])
    @property
    def body_indent(self) -> str: return ' ' * self.members[0].node.body[0].col_offset
    def base_lines(self) -> tuple[str, ...]:
        lines = list(self.class_header_lines(self.authority_spelling, self.body_indent))
        for attribute in self.hoisted:
            statement = attribute.statements[0]
            lines.append('')
            lines.extend(self.source_lines[statement.lineno - 1:statement.end_lineno])
        return (*lines, '', '')
    def rebased_header(self, member: IndexedClass, base: ast.expr) -> tuple[int, int, tuple[str, ...]]:
        start = statement_start_line(member.node)
        if not (end := (member.node.body[0].lineno - 1)) < member.node.lineno:
            for end_line in end_line_numbers(base):
                for end_column in end_column_offsets(base):
                    lines = list(self.source_lines[start - 1:end])
                    if base.lineno != end_line: raise ValueError(f'`{member.simple_name}` spells its base over several lines')
                    row = base.lineno - start
                    encoded = lines[row].encode('utf-8')
                    lines[row] = (encoded[:base.col_offset] + self.base_name.encode('utf-8') + encoded[end_column:]).decode('utf-8')
                    return (start, end, tuple(lines))
        raise ValueError(f'`{member.simple_name}` declares its body on its header line')
    @staticmethod
    def physical(lines: tuple[str, ...]) -> tuple[str, ...]: return SourceTargetEditor.source_lines("\n".join(lines))
    def source_edits(self, rationale: str) -> tuple[NominalSourceEdit, ...]:
        edits: list[NominalSourceEdit] = []
        for position, (member, base) in enumerate(zip(self.members, self.member_bases)):
            start, end, header = self.rebased_header(member, base)
            edits.append(SourceSpanReplacement(file_path=self.module_path, span=SourceLineSpan(start, end), replacement_lines=self.physical((*self.base_lines(), *header) if position == 0 else header), rationale=rationale))
            removed = tuple((attribute.statements[position] for attribute in self.hoisted))
            body_left = [statement for statement in member.node.body if statement not in removed and (not (isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Constant) and isinstance(statement.value.value, str) and (statement is member.node.body[0])))]
            has_docstring = isinstance(member.node.body[0], ast.Expr) and isinstance(member.node.body[0].value, ast.Constant) and isinstance(member.node.body[0].value.value, str)
            for number, statement in enumerate(removed):
                span = SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno)
                if number == 0 and (not body_left) and (not has_docstring):
                    edits.append(SourceSpanReplacement(file_path=self.module_path, span=span, replacement_lines=self.physical((' ' * statement.col_offset + 'pass',)), rationale=rationale))
                else: edits.append(SourceSpanDeletion(file_path=self.module_path, span=span, rationale=rationale))
        statement = self.statement
        value = self.collection.value_source(self.base_name, ClassFamilyCollectionMembershipProjection.DIRECT_SUBCLASSES)
        name = SingleAssignmentAndValueNameProjection(statement).required_name
        indent = ' ' * statement.col_offset
        replacement = f'{indent}{name}: {ast.unparse(statement.annotation)} = {value}' if isinstance(statement, ast.AnnAssign) else f'{indent}{name} = {value}'
        edits.append(SourceSpanReplacement(file_path=self.module_path, span=SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno), replacement_lines=self.physical((replacement,)), rationale=rationale))
        return tuple(edits)
DeclareSubsetFamilyBaseOperation = declare_record('DeclareSubsetFamilyBaseOperation', [('base_name', 'str'), ('docstring', 'str')], _bases=(SourceDerivedAuthorityProjectionOperation,), kw_only=True, namespace={'source_edits_from_snapshot': lambda self, snapshot: (move := self.required_move(snapshot)).source_edits(self.rationale_text(f'Declare `{self.base_name}` for the members `{SingleAssignmentAndValueNameProjection(move.statement).required_name}` names.')), 'required_move': lambda self, context: SubsetFamilyBase.from_context(context, self.target, self.projection_target, self.base_name, self.docstring)})
class SubsetFamilyBaseRecipeBuilder(ClassFamilyCollectionSemanticMirrorRecipeBuilder):
    @classmethod
    def for_finding(cls, finding: RefactorFinding, context: CodemodSelectorContext) -> Self | None: return None if cls._base_pick_for(finding) is None else cls._from_context(finding, context)
    @cached_property
    def base_operation(self) -> DeclareSubsetFamilyBaseOperation | None:
        pick = self.base_pick
        return None if self.targets is None or pick is None else DeclareSubsetFamilyBaseOperation(target=SourceRewriteTarget(target_id=self.targets.authority.target_id), projection_target=SourceRewriteTarget(target_id=self.projection_target_id), base_name=pick.name, docstring=pick.judgement)
    @cached_property
    def refusal(self) -> ValueError | None:
        if (operation := self.base_operation) is None: return ValueError('semantic mirror finding does not resolve one class authority and one projection module')
        try: operation.required_move(self)
        except ValueError as error: return error
        return None
    def recipe(self) -> RefactorRecipe | None:
        return None if (operation := self.base_operation) is None or self.targets is None or self.refusal is not None else RefactorRecipe(recipe_id=f'{self.finding.stable_id}-declare-subset-family-base', reason="Declare the roster's members as a base of their own.").with_authority_claim(ast_target_authority_claim_from_target(self.targets.authority, authority_kind=SemanticAuthorityKind.CLASS_FAMILY)).with_operation(operation)
    def rejection_reason(self) -> str: return 'subset family base is available' if self.refusal is None else str(self.refusal)
