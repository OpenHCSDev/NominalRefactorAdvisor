from __future__ import annotations
import ast
from abc import ABC
from collections import defaultdict
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from nominal_refactor_advisor.assignment_projection import AssignmentStatementNameProjection, SingleAssignmentAndValueNameProjection
from nominal_refactor_advisor.ast_projection import ExpressionReference, StatementValue
from nominal_refactor_advisor.ast_tools import ParsedModule, REGISTRATION_CALL_FAMILY, REGISTRATION_DECORATOR_FAMILY, eager_name_load_collector_collect
from nominal_refactor_advisor.captured_reference import CapturedReferenceResolution
from nominal_refactor_advisor.class_index import ModuleNominalBindingAuthority, NominalReferences
from nominal_refactor_advisor.codemod import PatchTargetOperation
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_declaration_source import ClassBodyTailSourceAuthority, ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.codemod_native_requirements import DeclaredNativeUseInvariants, NativeDefinitionUseRequirement, NativeUseRequirement
from nominal_refactor_advisor.codemod_payload import codemod_payload_field
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_reproof import SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodPlanDocumentSimulation, CodemodSourceSnapshot, FindingRecipeEvaluation, FindingRecipeProofObstacle, RefactorRecipe, RejectedRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, PhysicalSourceEdit, SourceInsertion, SourceLineSpan, SourceSpanDeletion, SourceSpanReplacement, SourceTargetEditor, SourceTextGeometry, SourceTextMutation, SourceTextReplacement
from nominal_refactor_advisor.collection_algebra import UniqueIdentityIndexAuthority, sorted_tuple
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, CollectionAttributeProjection
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY, PythonEnumDeclarationAuthority
from nominal_refactor_advisor.finding_recipe_actions import FindingRecipeActionKey
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.models import RefactorFinding, RegistrationMetrics
from nominal_refactor_advisor.name_algebra import CLASS_NAME_ALGEBRA
from nominal_refactor_advisor.native_reference import NativeReferenceEnvironment
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactor_concepts import AutoRegisterClassRegistryConcept
from nominal_refactor_advisor.refactors.class_member_authority import ClassDeclarationPromotionStatement, ClassMemberPromotionTargets
from nominal_refactor_advisor.refactors.finding_recipes import SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.function_projection_targets import ResolvedFunctionProjectionTarget
from nominal_refactor_advisor.refactors.semantic_mirror import RegistrationSemanticMirrorRecipeBuilder, SemanticMirrorFindingRecipeStrategy, SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.refactors.source_insertion import InsertAfterTargetOperation
from nominal_refactor_advisor.refactors.target_deletion import DeleteClassAssignmentsOperation
from nominal_refactor_advisor.registry_identity import AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES, AUTOREGISTER_META_NAME, AutoRegisterClassAuthority, DEFAULT_REGISTRY_KEY_ATTRIBUTE, KeyedMetaclassFamily, REGISTRY_ATTRIBUTE_NAME, REGISTRY_KEY_ATTRIBUTE_NAME
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind
from nominal_refactor_advisor.semantic_match import loaded_concrete_nominal_descendants
from nominal_refactor_advisor.source_index import AstTargetDigest, AstTargetNode
from nominal_refactor_advisor.value_expression import CompactValueExpression, LexicalValueReference, LiteralExpressionEffects, MappingKeyResolverABC
from pathlib import Path
from typing import ClassVar, TypeAlias
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation

RegistryAssignment: TypeAlias = ast.Assign | ast.AnnAssign
def _assignment_target(statement: RegistryAssignment) -> ast.expr:
    if isinstance(statement, ast.AnnAssign): return statement.target
    if len(statement.targets) != 1: raise ValueError('Registry assignment requires exactly one target')
    return statement.targets[0]
def _assignment_value(statement: RegistryAssignment) -> ast.AST | None: return statement.value
@dataclass(frozen=True)
class DirectModuleClassGraph:
    module: ast.Module
    @cached_property
    def classes_by_name(self) -> dict[str, ast.ClassDef]:
        class_nodes = tuple((statement for statement in self.module.body if isinstance(statement, ast.ClassDef)))
        try: return UniqueIdentityIndexAuthority.declarations_by_handle(class_nodes, lambda node: node.name)
        except ValueError as error: raise ValueError('Registry refactors require unique top-level class names') from error
    def descends_from(self, node: ast.ClassDef, ancestor_name: str) -> bool:
        pending = [base.id for base in node.bases if isinstance(base, ast.Name)]
        visited: set[str] = set()
        while pending:
            if (base_name := pending.pop()) == ancestor_name: return True
            if base_name in visited: continue
            visited.add(base_name)
            if (base_node := self.classes_by_name.get(base_name)) is not None: pending.extend((base.id for base in base_node.bases if isinstance(base, ast.Name)))
        return False
    def descendants_of(self, ancestor_name: str) -> tuple[ast.ClassDef, ...]: return tuple((node for node in self.classes_by_name.values() if self.descends_from(node, ancestor_name)))
@dataclass(frozen=True)
class SourceModuleMappingKeyAuthority(MappingKeyResolverABC[ast.Module]):
    module: ast.Module
    @cached_property
    def parsed_module(self) -> ParsedModule: return ParsedModule(Path('__nra_registry_key__.py'), '__nra_registry_key__', self.module, ast.unparse(self.module))
    @cached_property
    def enum_declarations_by_name(self) -> dict[str, PythonEnumDeclarationAuthority]:
        bindings = ModuleNominalBindingAuthority(self.parsed_module)
        declarations: dict[str, PythonEnumDeclarationAuthority] = {}
        for name, node in DirectModuleClassGraph(self.module).classes_by_name.items():
            snapshot = bindings.snapshot_before(node.lineno)
            def qualified_reference(reference: ast.expr, shadowed_names: frozenset[str]) -> str | None: return None if not (parts := ExpressionReference.decoded(reference).attribute_chain) or parts[0] in shadowed_names else next(iter(NominalReferences.of((snapshot.reference_for(parts),)).bound_names), None)
            try: declarations[name] = PYTHON_ENUM_BASE_AUTHORITY.declaration_from_node(node, identity=f'{self.parsed_module.module_name}.{name}', qualified_reference=qualified_reference)
            except ValueError: continue
        return declarations
    def _lexical_mapping_key(self, reference: LexicalValueReference, context: ast.Module) -> Hashable:
        if context is not self.module or len(reference.attribute_path) != 1: raise ValueError('Mapping key reference has no exact module declaration')
        if (declaration := self.enum_declarations_by_name.get(reference.root_name)) is None: raise ValueError('Mapping key declaration semantics remain unproved')
        return declaration.require_mapping_key(reference.attribute_path[0])
@dataclass(frozen=True)
class SourceClassKeyEntry:
    class_node: ast.ClassDef
    key_node: ast.expr
    value_node: ast.expr
    def require_original_value(self, environment: NativeReferenceEnvironment) -> None: self.require_class_value(self.captured_class(environment), environment)
    def require_class_value(self, value: CapturedReferenceResolution, environment: NativeReferenceEnvironment) -> None:
        expected = environment.capture_definition(self.class_node)
        expected.require_closed()
        value.require_closed()
        if not value.proves_same_object(expected): raise ValueError('Registry value is not proved to be the selected class creation')
    def captured_class(self, environment: NativeReferenceEnvironment) -> CapturedReferenceResolution: return environment.capture(self.value_node)
    class_name = AliasProperty[str]('class_node.name')
    @property
    def key_source(self) -> str: return ast.unparse(self.key_node)
    def require_relocatable_key(self, module: ast.Module) -> None:
        if (reference_names := _relocatable_key_reference_names(self.key_node)) is None: raise ValueError(f'Registry key for {self.class_name!r} is not a relocatable declaration expression')
        if (unresolved_names := (reference_names - LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement for statement in module.body if statement.lineno < self.class_node.lineno)))):
            raise ValueError(f'Registry key for {self.class_name!r} depends on names not bound before its declaration: {tuple(sorted(unresolved_names))!r}')
@dataclass(frozen=True)
class ConstructorClassKeyEntry(SourceClassKeyEntry):
    value_node: ast.Call
    def captured_class(self, environment: NativeReferenceEnvironment) -> CapturedReferenceResolution: return environment.capture(self.value_node.func)
    def require_original_value(self, environment: NativeReferenceEnvironment) -> None:
        super().require_original_value(environment)
        environment.capture_value(self.value_node).require_closed()
class RegistryEntries(ABC):
    module: ast.Module
    entries: tuple[SourceClassKeyEntry, ...]
    class_names = CollectionAttributeProjection[str]('entries', 'class_name')
    class_nodes = CollectionAttributeProjection[ast.ClassDef]('entries', 'class_node')
    @cached_property
    def mapping_key_values(self) -> tuple[Hashable, ...]:
        authority = SourceModuleMappingKeyAuthority(self.module)
        return tuple((CompactValueExpression.project(entry.key_node).resolve_mapping_key(authority, self.module) for entry in self.entries))
    def require_original_entry_values(self, environment: NativeReferenceEnvironment) -> None:
        if environment.source.module.module is not self.module: raise ValueError('Registry entries require their original source module')
        for entry in self.entries: entry.require_original_value(environment)
    def require_destination_key_compatibility(self, authority: AutoRegisterClassAuthority) -> None: authority.require_requested_key_compatibility(tuple(zip(self.class_names, self.mapping_key_values, strict=True)))
    def require_ordered_unique_entries(self) -> None:
        if len(frozenset(self.class_names)) != len(self.class_names): raise ValueError('Each registered declaration must have exactly one key')
        if self.class_names != tuple((node.name for node in sorted(self.class_nodes, key=lambda node: node.lineno))): raise ValueError('Registry order must match class declaration order')
        for entry in self.entries: entry.require_relocatable_key(self.module)
        if len(frozenset((keys := self.mapping_key_values))) != len(keys): raise ValueError('Registry keys must be unique')
@dataclass(frozen=True)
class DirectManualRegistryEntry(SourceClassKeyEntry):
    registry_name: str
    removal_node: ast.stmt
@dataclass(frozen=True)
class DirectManualRegistryComponent(RegistryEntries):
    module: ast.Module
    registry_assignment: RegistryAssignment
    entries: tuple[DirectManualRegistryEntry, ...]
    @property
    def reuses_registry_binding(self) -> bool:
        authority = self.existing_authority_node
        return self.initializes_empty_registry and self.registry_assignment.lineno < (authority.lineno if authority is not None else min((node.lineno for node in self.class_nodes)))
    @cached_property
    def destination_authority(self) -> AutoRegisterClassAuthority: return AutoRegisterClassAuthority.for_registration(self.authority_name, ast.Name(id=self.registry_name, ctx=ast.Load()) if self.reuses_registry_binding else ast.Dict(keys=[], values=[]))
    @classmethod
    def from_module_anchor(cls, module: ast.Module, anchor_class_name: str) -> DirectManualRegistryComponent:
        entries = cls.direct_entries(module, DirectModuleClassGraph(module).classes_by_name)
        if len((registry_names := frozenset((entry.registry_name for entry in entries if entry.class_name == anchor_class_name)))) != 1:
            raise ValueError(f'Registered class {anchor_class_name!r} must identify exactly one direct registry component')
        registry_name = next(iter(registry_names))
        component_entries = tuple((entry for entry in entries if entry.registry_name == registry_name))
        if len((assignments := cls.registry_assignments(module, registry_name))) != 1: raise ValueError(f'Registry {registry_name!r} must have exactly one module assignment')
        component = cls(module=module, registry_assignment=assignments[0], entries=component_entries)
        component.require_complete()
        return component
    @classmethod
    def direct_entries(cls, module: ast.Module, class_nodes: dict[str, ast.ClassDef]) -> tuple[DirectManualRegistryEntry, ...]:
        entries: list[DirectManualRegistryEntry] = []
        for statement in module.body:
            entries.extend(cls.entries_from_dict_assignment(statement, class_nodes))
            if (entry := cls.entry_from_subscript_assignment(statement, class_nodes)) is not None: entries.append(entry)
        return tuple(entries)
    @staticmethod
    def entries_from_dict_assignment(statement: ast.stmt, class_nodes: dict[str, ast.ClassDef]) -> tuple[DirectManualRegistryEntry, ...]:
        if not isinstance(statement, RegistryAssignment): return ()
        try: registry_name = ExpressionReference.decoded(_assignment_target(statement)).identifier
        except ValueError: return ()
        value = _assignment_value(statement)
        if registry_name is None or not isinstance(value, ast.Dict) or (not value.keys): return ()
        entries = []
        for key_node, value_node in zip(value.keys, value.values, strict=True):
            if (class_node := class_nodes.get(ExpressionReference.decoded(value_node).identifier)) is None or key_node is None: return ()
            entries.append(DirectManualRegistryEntry(registry_name=registry_name, class_node=class_node, key_node=key_node, value_node=value_node, removal_node=statement))
        return tuple(entries)
    @staticmethod
    def entry_from_subscript_assignment(statement: ast.stmt, class_nodes: dict[str, ast.ClassDef]) -> DirectManualRegistryEntry | None:
        if not isinstance(statement, ast.Assign) or len(statement.targets) != 1: return None
        target = statement.targets[0]
        class_name = ExpressionReference.decoded(statement.value).identifier
        return None if not isinstance(target, ast.Subscript) or class_name not in class_nodes else None if (registry_name := ExpressionReference.decoded(target.value).identifier) is None else DirectManualRegistryEntry(registry_name=registry_name, class_node=class_nodes[class_name], key_node=target.slice, value_node=statement.value, removal_node=statement)
    @staticmethod
    def registry_assignments(module: ast.Module, registry_name: str) -> tuple[RegistryAssignment, ...]:
        assignments = []
        for statement in module.body:
            if not isinstance(statement, RegistryAssignment): continue
            try: target_name = ExpressionReference.decoded(_assignment_target(statement)).identifier
            except ValueError: continue
            if target_name == registry_name: assignments.append(statement)
        return tuple(assignments)
    @property
    def registry_name(self) -> str:
        if (registry_name := ExpressionReference.decoded(_assignment_target(self.registry_assignment)).identifier) is None: raise ValueError('Registry assignment target is not a name')
        return registry_name
    @cached_property
    def class_graph(self) -> DirectModuleClassGraph: return DirectModuleClassGraph(self.module)
    classes_by_name = AliasProperty[dict[str, ast.ClassDef]]('class_graph.classes_by_name')
    @property
    def registration_statements(self) -> tuple[ast.stmt, ...]:
        statements_by_span = {_source_span(entry.removal_node): entry.removal_node for entry in self.entries}
        return tuple((statements_by_span[span] for span in sorted(statements_by_span)))
    @property
    def registry_value(self) -> ast.AST:
        if (value := _assignment_value(self.registry_assignment)) is None: raise ValueError(f'Registry {self.registry_name!r} has no value')
        return value
    @property
    def initializes_empty_registry(self) -> bool: return isinstance((value := self.registry_value), ast.Dict) and (not value.keys)
    @property
    def declares_registry_entries(self) -> bool:
        assignment_span = _source_span(self.registry_assignment)
        return any((_source_span(statement) == assignment_span for statement in self.registration_statements))
    @cached_property
    def existing_authority_node(self) -> ast.ClassDef | None:
        class_nodes = self.classes_by_name
        if not (direct_base_sets := tuple((frozenset((base.id for base in class_node.bases if isinstance(base, ast.Name) and base.id in class_nodes)) for class_node in self.class_nodes))) or not (common_names := set.intersection(*(set(names) for names in direct_base_sets))):
            return None
        NeedsInput.fail_if(len(common_names) != 1, 'Registered classes have multiple shared local bases', NeededInput.PROOF)
        authority_name = next(iter(common_names))
        descendants = self.class_graph.descendants_of(authority_name)
        registered_names = frozenset(self.class_names)
        NeedsInput.fail_if((unsafe_descendants := tuple((node.name for node in descendants if node.name not in registered_names and (any((self.class_graph.descends_from(node, registered_name) for registered_name in registered_names)) or _class_declares_non_null_name(node, DEFAULT_REGISTRY_KEY_ATTRIBUTE))))), f'Shared registry base {authority_name!r} has implicitly registered descendants {unsafe_descendants!r} outside the registry component', NeededInput.PROOF)
        return class_nodes[authority_name]
    @property
    def generated_authority_name(self) -> str: return f'Registered{suffix}' if (suffix := CLASS_NAME_ALGEBRA.shared_declared_suffix(self.class_names)) else f'Registered{registry_suffix}' if (registry_suffix := CLASS_NAME_ALGEBRA.pascal_identifier(self.registry_name.lower())) else 'RegisteredRegistry'
    @property
    def authority_name(self) -> str: return authority.name if (authority := self.existing_authority_node) is not None else self.generated_authority_name
    def require_complete(self) -> None:
        NeedsInput.fail_if(len(self.entries) < 2, 'Manual registry conversion requires at least two classes', NeededInput.OPERATION)
        self.require_ordered_unique_entries()
        NeedsInput.fail_if(not isinstance(self.registry_value, ast.Dict), f'Registry {self.registry_name!r} is not initialized as a dict', NeededInput.OPERATION)
        NeedsInput.fail_if(self.unsupported_registration_nodes, f'Registry {self.registry_name!r} includes behavior-bearing registration calls or decorators', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(self.eager_observation_before_registration, f'Registry {self.registry_name!r} is observed while its manual population is still in progress', NeededInput.PROOF)
        NeedsInput.fail_if(not self.declares_registry_entries and (not self.initializes_empty_registry), f'Registry {self.registry_name!r} is neither empty nor a direct class map', NeededInput.OPERATION)
        NeedsInput.fail_if(self.existing_authority_node is None and any((class_node.keywords for class_node in self.class_nodes)), 'Generated registry authority cannot cross class keyword boundaries', NeededInput.OPERATION)
        if self.existing_authority_node is None:
            NeedsInput.fail_if(tuple((base for class_node in self.class_nodes for base in class_node.bases if not (isinstance(base, ast.Name) and base.id in {'ABC', 'object'}))), 'Generated registry authority requires empty, object, or ABC leaf bases', NeededInput.OPERATION)
            NeedsInput.fail_if(self.generated_authority_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(self.module.body), f'Generated authority name {self.generated_authority_name!r} is bound', NeededInput.OWNER_PICK)
    @cached_property
    def unsupported_registration_nodes(self) -> tuple[ast.AST, ...]:
        nodes: list[ast.AST] = []
        for statement in self.module.body:
            if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call) and isinstance(statement.value.func, ast.Attribute) and (statement.value.func.attr in REGISTRATION_CALL_FAMILY.names) and (ExpressionReference.decoded(statement.value.func.value).identifier == self.registry_name):
                nodes.append(statement)
            if not isinstance(statement, ast.ClassDef): continue
            nodes.extend((decorator for decorator in statement.decorator_list if isinstance(decorator, ast.Call) and ExpressionReference.decoded(decorator.func).terminal_name in REGISTRATION_DECORATOR_FAMILY.names and decorator.args and (ExpressionReference.decoded(decorator.args[0]).identifier == self.registry_name)))
        return tuple(nodes)
    @cached_property
    def eager_observation_before_registration(self) -> tuple[ast.Name, ...]:
        first_class_line = min((node.lineno for node in self.class_nodes))
        last_registration_line = max((statement.end_lineno or statement.lineno for statement in self.registration_statements))
        registration_lines = frozenset((line for statement in self.registration_statements for line in range(statement.lineno, (statement.end_lineno or statement.lineno) + 1)))
        return tuple((node for node in eager_name_load_collector_collect(self.module, self.registry_name) if first_class_line <= node.lineno <= last_registration_line and node.lineno not in registration_lines))
@dataclass(frozen=True)
class AutoRegisterInstanceViewComponent(RegistryEntries):
    module: ast.Module
    authority: KeyedMetaclassFamily
    assignment: RegistryAssignment
    entries: tuple[SourceClassKeyEntry, ...]
    def require_original_entry_values(self, environment: NativeReferenceEnvironment) -> None:
        self.authority.require_native_metaclass(environment)
        super().require_original_entry_values(environment)
    @classmethod
    def from_module_authority(cls, module: ast.Module, authority_name: str) -> AutoRegisterInstanceViewComponent:
        authority_node = NeedsInput.require_some((class_graph := DirectModuleClassGraph(module)).classes_by_name.get(authority_name), f'AutoRegister authority {authority_name!r} is not a top-level class', NeededInput.OPERATION)
        authority = AutoRegisterClassAuthority.decoded(authority_node).keyed_family()
        candidates = tuple((candidate for statement in module.body if (candidate := cls.from_assignment(module, authority, statement, class_graph)) is not None))
        NeedsInput.fail_if(len(candidates) != 1, f'AutoRegister authority {authority_name!r} must identify exactly one constructor-valued instance view', NeededInput.OPERATION)
        component = candidates[0]
        component.require_complete(class_graph)
        return component
    @classmethod
    def from_assignment(cls, module: ast.Module, authority: KeyedMetaclassFamily, statement: ast.stmt, class_graph: DirectModuleClassGraph) -> AutoRegisterInstanceViewComponent | None:
        if not isinstance(statement, RegistryAssignment): return None
        try: assignment_name = ExpressionReference.decoded(_assignment_target(statement)).identifier
        except ValueError: return None
        value = _assignment_value(statement)
        if assignment_name is None or not isinstance(value, ast.Dict) or len(value.keys) < 2 or any((key is None for key in value.keys)): return None
        entries = []
        for key, value_node in zip(value.keys, value.values, strict=True):
            if key is None or not isinstance(value_node, ast.Call) or value_node.args or value_node.keywords or (not isinstance(value_node.func, ast.Name)) or ((class_node := class_graph.classes_by_name.get(value_node.func.id)) is None) or (not class_graph.descends_from(class_node, authority.node.name)):
                return None
            entries.append(ConstructorClassKeyEntry(class_node, key, value_node))
        return cls(module=module, authority=authority, assignment=statement, entries=tuple(entries))
    authority_name = AliasProperty[str]('authority.node.name')
    @property
    def assignment_name(self) -> str:
        if (assignment_name := ExpressionReference.decoded(_assignment_target(self.assignment)).identifier) is None: raise ValueError('Instance-view assignment target is not a name')
        return assignment_name
    def require_complete(self, class_graph: DirectModuleClassGraph) -> None:
        if self.authority.declares_registry and (not (isinstance((registry_value := self.authority.assignment_value(REGISTRY_ATTRIBUTE_NAME)), ast.Dict) and (not registry_value.keys) and (not registry_value.values))):
            raise ValueError(f'AutoRegister authority {self.authority_name!r} must own an empty direct registry')
        self.require_ordered_unique_entries()
        assignment_line = self.assignment.lineno
        if any(((node.end_lineno or node.lineno) >= assignment_line for node in self.class_nodes)): raise ValueError('Instance-view assignment must follow every constructed class')
        registered_names = frozenset(self.class_names)
        if (unsafe_descendants := tuple((node.name for node in class_graph.descendants_of(self.authority_name) if node.lineno < assignment_line and node.name not in registered_names and (any((class_graph.descends_from(node, registered_name) for registered_name in registered_names)) or _class_declares_non_null_name(node, self.authority.key_attribute))))):
            raise ValueError(f'Instance view omits registered descendants {unsafe_descendants!r}')
def _source_span(node: ast.AST) -> tuple[int, int]: return (node.lineno, node.end_lineno or node.lineno)
def _relocatable_key_reference_names(node: ast.expr) -> frozenset[str] | None:
    try: LiteralExpressionEffects(node).hashable_value
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError): pass
    else:
        return frozenset()
    if isinstance(node, ast.Name): return frozenset((node.id,))
    if isinstance(node, ast.Attribute): return _relocatable_key_reference_names(node.value)
    if isinstance(node, ast.Tuple):
        child_names = tuple((_relocatable_key_reference_names(element) for element in node.elts))
        return None if any((names is None for names in child_names)) else frozenset((name for names in child_names if names is not None for name in names))
    return None
def _class_declares_non_null_name(node: ast.ClassDef, name: str) -> bool:
    for statement in node.body:
        if isinstance(statement, ast.Assign):
            if not any(
                ExpressionReference.decoded(target).identifier == name
                for target in statement.targets
            ):
                continue
        elif not (
            isinstance(statement, ast.AnnAssign)
            and ExpressionReference.decoded(statement.target).identifier == name
        ):
            continue
        # A bare annotation assigns nothing, so it is not the None literal either.
        return not StatementValue.of(statement).compact_value().value_is_none_literal
    return False
class RegistryKeyDeclarationRewriteMixin:
    def registry_key_declaration_replacements(self, targets: ClassMemberPromotionTargets, entries: tuple[SourceClassKeyEntry, ...], registry_key_attribute: str) -> tuple[SourceTextMutation, ...]:
        entries_by_class = {entry.class_name: entry for entry in entries}
        replacements = []
        for class_target in targets.targets:
            entry = entries_by_class[class_target.node.name]
            if (existing := tuple((statement for statement in class_target.node.body if ClassDeclarationPromotionStatement(statement).name == registry_key_attribute))):
                if len(existing) != 1 or not self.declaration_matches_value(existing[0], entry.key_node): raise ValueError(f'Registry key on {class_target.qualname!r} conflicts with the source registry')
                continue
            replacements.append(self.registry_key_declaration_replacement(targets, class_target, entry, registry_key_attribute))
        return tuple(replacements)
    def registry_key_declaration_replacement(self, targets: ClassMemberPromotionTargets, target: ResolvedClassTarget, entry: SourceClassKeyEntry, registry_key_attribute: str) -> SourceTextMutation:
        return (body := ClassBodyTailSourceAuthority(target.node, targets.source_for(target.file_path))).geometry.nominal_edit(file_path=target.file_path, replacements=(body.member_insertion_replacement((f'{body.indentation}{registry_key_attribute} = {entry.key_source}\n',)),), rationale=self.rationale_text(f'Declare registry key on {target.qualname!r}.'))
    @staticmethod
    def declaration_matches_value(statement: ast.stmt, expected: ast.expr) -> bool: return (value := (statement.value if isinstance(statement, ast.Assign | ast.AnnAssign) else None)) is not None and ast.dump(value, include_attributes=False) == ast.dump(expected, include_attributes=False)
@dataclass(frozen=True, kw_only=True)
class DeriveAutoregisterInstanceViewOperation(RegistryKeyDeclarationRewriteMixin, SourceReprovedOperation):
    instance_view_method_name: ClassVar[str] = 'instances_by_registry_key'
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        _target_id, authority_digest, authority_node = self.target_node_from_context(snapshot)
        if not authority_digest.node_kind.is_class or not isinstance(authority_node, ast.ClassDef): raise ValueError('Instance-view derivation target must be a class')
        if '.' in authority_digest.qualname: raise ValueError('Instance-view derivation requires a top-level authority')
        source_path = authority_digest.file_path
        component = AutoRegisterInstanceViewComponent.from_module_authority(snapshot.module_nodes_by_file_path[source_path], authority_node.name)
        component.require_destination_key_compatibility(component.authority)
        authority_replacements = self.authority_replacements(ResolvedClassTarget.from_digest(target=authority_digest, node=component.authority.node), component, snapshot.sources_by_file_path)
        component.require_original_entry_values(snapshot.module_binding_proof.native_reference_environment(snapshot.parsed_module_for_source_path(source_path)))
        return (*self.registry_key_declaration_replacements(ClassMemberPromotionTargets.resolve(snapshot, source_path=source_path, class_names=component.class_names), component.entries, component.authority.key_attribute), *authority_replacements, self.assignment_replacement(source_path, component))
    def authority_replacements(self, authority_target: ResolvedClassTarget, component: AutoRegisterInstanceViewComponent, source_by_path: Mapping[str, str]) -> tuple[SourceTextMutation, ...]:
        if self.instance_view_method_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(component.authority.node.body):
            raise ValueError(f'AutoRegister authority {authority_target.qualname!r} already binds {self.instance_view_method_name!r}')
        body = ClassBodyTailSourceAuthority(component.authority.node, source_by_path[authority_target.file_path])
        members = [self.instance_method_source(body.indentation)]
        if not component.authority.declares_registry: members.insert(0, f'{body.indentation}{REGISTRY_ATTRIBUTE_NAME} = {{}}\n')
        return (body.geometry.nominal_edit(file_path=authority_target.file_path, replacements=(body.member_insertion_replacement(tuple(members)),), rationale=self.rationale_text(f'Derive {self.instance_view_method_name!r} from {authority_target.qualname!r}.')),)
    def instance_method_source(self, indent: str) -> str:
        return f'\n{indent}@classmethod\n{indent}def {self.instance_view_method_name}(cls):\n{indent}    key_attribute = cls.{REGISTRY_KEY_ATTRIBUTE_NAME}\n{indent}    return {{\n{indent}        registered_type.__dict__[key_attribute]: registered_type()\n{indent}        for registered_type in cls.{REGISTRY_ATTRIBUTE_NAME}.values()\n{indent}        if key_attribute in registered_type.__dict__\n{indent}    }}\n'
    def assignment_replacement(self, source_path: str, component: AutoRegisterInstanceViewComponent) -> PhysicalSourceEdit:
        statement = component.assignment
        value_source = f'{component.authority_name}.{self.instance_view_method_name}()'
        assignment_source = f'{component.assignment_name}: {ast.unparse(statement.annotation)} = {value_source}' if isinstance(statement, ast.AnnAssign) else f'{component.assignment_name} = {value_source}'
        return SourceSpanReplacement(file_path=source_path, span=SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno), replacement_lines=SourceTargetEditor.source_lines(assignment_source), rationale=self.rationale_text(f'Derive {component.assignment_name!r} from {component.authority_name!r}.'))
@dataclass(frozen=True)
class ManualRegistryConversionTargets:
    component: DirectManualRegistryComponent
    registered_classes: ClassMemberPromotionTargets
    authority: ResolvedClassTarget | None
    @classmethod
    def required_for_anchor(cls, snapshot: CodemodSourceSnapshot, anchor_target: AstTargetDigest, anchor_node: AstTargetNode) -> ManualRegistryConversionTargets:
        if not anchor_target.node_kind.is_class or not isinstance(anchor_node, ast.ClassDef): raise ValueError('Manual registry conversion target must be a class')
        if '.' in anchor_target.qualname: raise ValueError('Manual registry conversion requires a top-level class')
        source_path = anchor_target.file_path
        component = DirectManualRegistryComponent.from_module_anchor(snapshot.module_nodes_by_file_path[source_path], anchor_node.name)
        component.require_destination_key_compatibility(component.destination_authority)
        component.require_original_entry_values(snapshot.module_binding_proof.native_reference_environment(snapshot.parsed_module_for_source_path(source_path)))
        if not (registered_classes := ClassMemberPromotionTargets.resolve(snapshot, source_path=source_path, class_names=component.class_names)).supports_base_rewrites():
            raise ValueError('Registry classes require lossless header rewrites')
        authority_node = component.existing_authority_node
        return cls(component=component, registered_classes=registered_classes, authority=None if authority_node is None else ClassMemberPromotionTargets.class_target(snapshot.source_index, snapshot.ast_target_nodes_by_id, source_path=source_path, class_name=authority_node.name))
    @property
    def file_path(self) -> str: return self.registered_classes.targets[0].file_path
@dataclass(frozen=True, kw_only=True)
class ConvertManualRegistryToAutoregisterOperation(RegistryKeyDeclarationRewriteMixin, SourceReprovedOperation):
    supported_execution: DeclaredNativeUseInvariants = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=DeclaredNativeUseInvariants), default_factory=DeclaredNativeUseInvariants)
    def reproved_simulation_reports(self, simulation: CodemodPlanDocumentSimulation) -> tuple[CodemodOperationPreflightReport, ...]: return tuple((resolution.preflight_report() for resolution in self.supported_execution.resolve(self.candidate_native_use_requirements(simulation))))
    def current_source_authority_claims(self, context: CodemodSelectorContext) -> tuple[AuthorityClaim, ...]:
        return (ast_target_authority_claim_from_target(targets.authority, authority_kind=SemanticAuthorityKind.AUTOREGISTER_FAMILY),) if (targets := self.required_targets(context.execution_snapshot())).authority is not None else (AuthorityClaim(claimed_symbol=targets.component.authority_name, authority_kind=SemanticAuthorityKind.AUTOREGISTER_FAMILY, file_path=targets.file_path, qualname=targets.component.authority_name),)
    def required_targets(self, snapshot: CodemodSourceSnapshot) -> ManualRegistryConversionTargets:
        _target_id, anchor_target, anchor_node = self.target_node_from_context(snapshot)
        return ManualRegistryConversionTargets.required_for_anchor(snapshot, anchor_target, anchor_node)
    def candidate_native_use_requirements(self, simulation: CodemodPlanDocumentSimulation) -> tuple[NativeUseRequirement, ...]:
        targets = self.required_targets(simulation.after_snapshot_projection.base_snapshot)
        snapshot = simulation.required_after_snapshot
        authority = AutoRegisterClassAuthority(ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=targets.file_path, qualname=targets.component.authority_name)).node)
        return (NativeDefinitionUseRequirement(type(self), authority.metaclass_operand, (authority.native_metaclass,), snapshot.product_flow_repository.native_reference_environment(snapshot.parsed_module_for_source_path(targets.file_path)), source_state=snapshot.product_flow_repository),)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        targets = self.required_targets(snapshot)
        return (*self.required_import_mutations(targets.file_path, import_source=f'from metaclass_registry import {AUTOREGISTER_META_NAME}\n', default_rationale='Import AutoRegisterMeta for class-time registration.'), *self.authority_replacements(targets.file_path, snapshot.sources_by_file_path[targets.file_path], targets.component, targets.authority, targets.registered_classes), *self.registry_key_declaration_replacements(targets.registered_classes, targets.component.entries, DEFAULT_REGISTRY_KEY_ATTRIBUTE), *self.registration_replacements(targets.file_path, targets.component))
    def authority_replacements(self, source_path: str, source: str, component: DirectManualRegistryComponent, authority_target: ResolvedClassTarget | None, targets: ClassMemberPromotionTargets) -> tuple[NominalSourceEdit, ...]:
        return (self.generated_authority_insertion(component, targets), *self.generated_authority_base_replacements(component, targets)) if authority_target is None else (*self.existing_authority_header_replacements(authority_target, source), *self.existing_authority_declaration_replacements(authority_target, source, component))
    def generated_authority_insertion(self, component: DirectManualRegistryComponent, targets: ClassMemberPromotionTargets) -> PhysicalSourceEdit:
        return SourceInsertion(file_path=targets.insertion_target.file_path, insertion_line=targets.insertion_line, inserted_lines=SourceTargetEditor.source_lines(ast.unparse(component.destination_authority.node) + '\n\n'), rationale=self.rationale_text(f'Insert AutoRegisterMeta base {component.authority_name!r}.'))
    def generated_authority_base_replacements(self, component: DirectManualRegistryComponent, targets: ClassMemberPromotionTargets) -> tuple[SourceTextMutation, ...]:
        replacements = []
        for target in targets.targets:
            header = ClassHeaderSpanSourceAuthority(target.node, targets.source_for(target.file_path))
            replacements.append(header.geometry.nominal_edit(file_path=target.file_path, replacements=(header.header_replacement(header.with_added_base(component.authority_name)),), rationale=self.rationale_text(f'Add registry authority to {target.qualname!r}.')))
        return tuple(replacements)
    def existing_authority_header_replacements(self, authority_target: ResolvedClassTarget, source: str) -> tuple[SourceTextMutation, ...]:
        header = ClassHeaderSpanSourceAuthority(authority_target.node, source)
        return () if tuple((keyword for keyword in authority_target.node.keywords if keyword.arg == 'metaclass')) else (header.geometry.nominal_edit(replacements=(header.header_replacement(header.with_items(header.base_items, (*header.keyword_items, f'metaclass={AUTOREGISTER_META_NAME}'))),), file_path=authority_target.file_path, rationale=self.rationale_text(f'Make {authority_target.qualname!r} own class registration.')),)
    def existing_authority_declaration_replacements(self, authority_target: ResolvedClassTarget, source: str, component: DirectManualRegistryComponent) -> tuple[SourceTextMutation, ...]:
        missing = []
        for name, expected_value in component.destination_authority.assignment_pairs:
            if not (declarations := tuple((statement for statement in authority_target.node.body if ClassDeclarationPromotionStatement(statement).name == name))):
                missing.append((name, expected_value))
                continue
            if len(declarations) != 1 or not self.declaration_matches_value(declarations[0], expected_value): raise ValueError(f'Registry authority declaration {name!r} conflicts with the derived registry component')
        if not missing: return ()
        body_authority = ClassBodyTailSourceAuthority(authority_target.node, source)
        return (body_authority.geometry.nominal_edit(file_path=authority_target.file_path, replacements=(body_authority.member_insertion_replacement(tuple((f'{body_authority.indentation}{name} = {ast.unparse(value)}\n' for name, value in missing))),), rationale=self.rationale_text(f'Declare registry semantics on {authority_target.qualname!r}.')),)
    def registration_replacements(self, source_path: str, component: DirectManualRegistryComponent) -> tuple[PhysicalSourceEdit, ...]:
        replacements = []
        if not component.reuses_registry_binding:
            statement = component.registry_assignment
            replacements.append(SourceSpanReplacement(file_path=source_path, span=SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno), replacement_lines=SourceTargetEditor.source_lines(self.derived_registry_assignment_source(statement, component)), rationale=self.rationale_text(f'Derive {component.registry_name!r} from its class authority.')))
        return (*replacements, *(SourceSpanDeletion(file_path=source_path, span=SourceLineSpan(statement.lineno, statement.end_lineno or statement.lineno), rationale=self.rationale_text('Delete manual registry write.')) for statement in component.registration_statements if statement is not component.registry_assignment))
    @staticmethod
    def derived_registry_assignment_source(statement: RegistryAssignment, component: DirectManualRegistryComponent) -> str:
        value_source = f'{component.authority_name}.{REGISTRY_ATTRIBUTE_NAME}'
        return f'{component.registry_name}: {ast.unparse(statement.annotation)} = {value_source}' if isinstance(statement, ast.AnnAssign) else f'{component.registry_name} = {value_source}'
@dataclass(frozen=True)
class AutoRegisterMroOrderingDerivation:
    context: CodemodSelectorContext = field(repr=False, compare=False)
    root: ResolvedClassTarget
    registered_leaves: tuple[tuple[int, ResolvedClassTarget], ...]
    registry_key_name: str
    ordering_field_name: str
    ordering_method: ResolvedFunctionProjectionTarget
    sorted_call: ast.Call = field(repr=False, compare=False)
    @classmethod
    def discover(cls, context: CodemodSelectorContext, root_reference: SourceRewriteTarget) -> AutoRegisterMroOrderingDerivation:
        NeedsInput.fail_if('.' in (root := ResolvedClassTarget.from_rewrite_target(context, root_reference)).qualname, 'MRO ordering derivation requires a top-level authority', NeededInput.OPERATION)
        root_registry_authority = AutoRegisterClassAuthority(root.node)
        NeedsInput.fail_if((registry_key_name := root_registry_authority.registry_key_attribute) is None or not root_registry_authority.skips_missing_keys or root_registry_authority.declares_key_extractor or (not cls.has_plain_root_bases(root.node)), 'MRO ordering derivation requires a plain enum-keyed root without a custom key extractor', NeededInput.OPERATION)
        ordering_projection = NeedsInput.require_some(cls.ordering_projection(root.node), 'MRO ordering derivation requires one registry ordering projection', NeededInput.OPERATION)
        ordering_node, sorted_call, ordering_field_name = ordering_projection
        NeedsInput.fail_if(not cls.direct_assignment_declared(root.node, ordering_field_name), 'MRO ordering derivation requires the root to declare its ordering axis', NeededInput.OPERATION)
        ordering_method = NeedsInput.require_some(ResolvedFunctionProjectionTarget.from_function_identity(context, source_path=root.file_path, function_qualname=f'{root.qualname}.{ordering_node.name}'), 'MRO ordering derivation cannot resolve its consumer', NeededInput.PROOF)
        class_nodes_by_name = {target.node.name: target for target in cls.top_level_class_targets(context, root.file_path)}
        NeedsInput.fail_if((registered_leaves := cls.registered_leaf_targets(class_nodes_by_name, cls.descendant_names(class_nodes_by_name, root.node.name), root.node.name, registry_key_name, ordering_field_name)) is None or len(registered_leaves) < 2, 'MRO ordering derivation requires incomparable single-inheritance leaves with unique integer ordering values', NeededInput.OPERATION)
        NeedsInput.fail_if(not cls.registered_leaves_exhaust_enum_key(root.node, class_nodes_by_name, registered_leaves, registry_key_name), 'MRO ordering derivation requires registered leaves to exhaust one local enum key', NeededInput.PROOF)
        NeedsInput.fail_if(cls.resolution_class_name_for(root.node.name) in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(context.module_nodes_by_file_path[root.file_path].body), 'MRO ordering derivation will not overwrite its resolution authority', NeededInput.OWNER_PICK)
        return cls(context=context, root=root, registered_leaves=registered_leaves, registry_key_name=registry_key_name, ordering_field_name=ordering_field_name, ordering_method=ordering_method, sorted_call=sorted_call)
    @property
    def ordering_axis_targets(self) -> tuple[ResolvedClassTarget, ...]: return (self.root, *(leaf for _priority, leaf in self.registered_leaves))
    @property
    def resolution_class_name(self) -> str: return self.resolution_class_name_for(self.root.node.name)
    @staticmethod
    def resolution_class_name_for(root_name: str) -> str: return f'_{root_name}ResolutionMro'
    @property
    def insertion_target(self) -> ResolvedClassTarget: return max((leaf for _priority, leaf in self.registered_leaves), key=lambda leaf: leaf.end_line)
    @property
    def registered_types_call_source(self) -> str: return f'{self.resolution_class_name}.registered_types()'
    @property
    def resolution_class_source(self) -> str:
        return f"\n\nclass {self.resolution_class_name}(\n{''.join((f'    {leaf.node.name},\n' for _priority, leaf in self.registered_leaves))}):\n    {self.registry_key_name} = None\n\n    @classmethod\n    def registered_types(cls) -> tuple[type[{self.root.node.name}], ...]:\n        return tuple(\n            candidate\n            for candidate in cls.__mro__[1:]\n            if candidate in {self.root.node.name}.{REGISTRY_ATTRIBUTE_NAME}.values()\n        )\n"
    def source_edits(self) -> tuple[PhysicalSourceEdit, ...]:
        if (sorted_call_source := SourceTextGeometry(self.context.sources_by_file_path[self.root.file_path]).segment_for_node(self.sorted_call)) is None:
            raise ValueError('MRO ordering derivation cannot recover its current ordering source')
        return (*tuple((edit for target in self.ordering_axis_targets for edit in DeleteClassAssignmentsOperation(target=SourceRewriteTarget(target_id=target.target_id), assignment_names=(self.ordering_field_name,), rationale='Delete the explicit ordering axis superseded by the family MRO.').source_edits(self.context))), *PatchTargetOperation(target=SourceRewriteTarget(target_id=self.ordering_method.target.target_id), replacements=(SourceTextReplacement(old_source=sorted_call_source, new_source=self.registered_types_call_source),), rationale='Read family precedence from the declared MRO projection.').source_edits(self.context), *InsertAfterTargetOperation(target=SourceRewriteTarget(target_id=self.insertion_target.target_id), source=self.resolution_class_source, rationale='Declare the family MRO projection beside its leaves.').source_edits(self.context))
    @staticmethod
    def top_level_class_targets(context: CodemodSelectorContext, source_path: str) -> tuple[ResolvedClassTarget, ...]:
        rows = [ResolvedClassTarget.from_digest(target=target, node=node) for target in context.source_index.ast_targets if target.file_path == source_path if target.node_kind.is_class if '.' not in target.qualname if isinstance((node := context.ast_target_nodes_by_id.get(target.target_id)), ast.ClassDef)]
        return sorted_tuple(rows, key=lambda row: row.line)
    @staticmethod
    def descendant_names(class_nodes_by_name: Mapping[str, ResolvedClassTarget], root_name: str) -> frozenset[str]:
        descendants: set[str] = set()
        changed = True
        while changed:
            changed = False
            family_names = descendants | {root_name}
            for class_name, target in class_nodes_by_name.items():
                if class_name in family_names: continue
                base_names = {base_name for base in target.node.bases if (base_name := ExpressionReference.decoded(base).terminal_name) is not None}
                if family_names.isdisjoint(base_names): continue
                descendants.add(class_name)
                changed = True
        return frozenset(descendants)
    @classmethod
    def registered_leaf_targets(cls, class_nodes_by_name: Mapping[str, ResolvedClassTarget], descendant_names: frozenset[str], root_name: str, registry_key_name: str, ordering_field_name: str) -> tuple[tuple[int, ResolvedClassTarget], ...] | None:
        family_names = descendant_names | {root_name}
        child_names_by_parent: dict[str, set[str]] = defaultdict(set)
        for class_name in descendant_names:
            target = class_nodes_by_name[class_name]
            if len(target.node.bases) != 1 or frozenset((name for statement in target.node.body for name in AssignmentStatementNameProjection(statement).names)) & AUTOREGISTER_CONFIGURATION_ATTRIBUTE_NAMES or any((isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) and statement.name == '__init_subclass__' for statement in target.node.body)) or ((base_name := ExpressionReference.decoded(target.node.bases[0]).terminal_name) not in family_names):
                return None
            child_names_by_parent[base_name].add(class_name)
        leaves = []
        for class_name in descendant_names:
            if (registry_key := cls.direct_assignment_value((target := class_nodes_by_name[class_name]).node, registry_key_name)) is None or CompactValueExpression.project(registry_key).value_is_none_literal: continue
            if child_names_by_parent[class_name] or not (isinstance((priority := cls.direct_assignment_value(target.node, ordering_field_name)), ast.Constant) and isinstance(priority.value, int) and (not isinstance(priority.value, bool))):
                return None
            leaves.append((priority.value, target))
        return None if len({priority for priority, _target in leaves}) != len(leaves) else sorted_tuple(leaves, key=lambda row: row[0])
    @classmethod
    def registered_leaves_exhaust_enum_key(cls, root_node: ast.ClassDef, class_nodes_by_name: Mapping[str, ResolvedClassTarget], registered_leaves: tuple[tuple[int, ResolvedClassTarget], ...], registry_key_name: str) -> bool:
        if (enum_declaration := cls.registry_key_enum_declaration(root_node, class_nodes_by_name, registry_key_name)) is None: return False
        enum_name, enum_node = enum_declaration
        enum_members = frozenset((name for statement in enum_node.body for name in AssignmentStatementNameProjection(statement).names if not name.startswith('_')))
        registered_members = tuple((cls.enum_member_name(cls.direct_assignment_value(target.node, registry_key_name), enum_name) for _priority, target in registered_leaves))
        return bool(enum_members and None not in registered_members and (len(registered_members) == len(set(registered_members))) and (frozenset(registered_members) == enum_members))
    @staticmethod
    def registry_key_enum_declaration(root_node: ast.ClassDef, class_nodes_by_name: Mapping[str, ResolvedClassTarget], registry_key_name: str) -> tuple[str, ast.ClassDef] | None:
        if len((annotations := tuple((statement.annotation for statement in root_node.body if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and (statement.target.id == registry_key_name))))) != 1:
            return None
        annotation_names = frozenset((node.id for node in ast.walk(annotations[0]) if isinstance(node, ast.Name)))
        enum_declarations = tuple(((class_name, target.node) for class_name, target in class_nodes_by_name.items() if class_name in annotation_names and PYTHON_ENUM_BASE_AUTHORITY.matches_any((ExpressionReference.decoded(base).terminal_name for base in target.node.bases))))
        return enum_declarations[0] if len(enum_declarations) == 1 else None
    @staticmethod
    def enum_member_name(node: ast.expr | None, enum_name: str) -> str | None: return node.attr if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and (node.value.id == enum_name) else None
    @staticmethod
    def direct_assignment_value(node: ast.ClassDef, assignment_name: str) -> ast.expr | None:
        values = tuple((pair[1] for statement in node.body if (pair := SingleAssignmentAndValueNameProjection(statement).pair) is not None and pair[0] == assignment_name))
        return values[0] if len(values) == 1 and isinstance(values[0], ast.expr) else None
    @staticmethod
    def direct_assignment_declared(node: ast.ClassDef, assignment_name: str) -> bool: return any((assignment_name in AssignmentStatementNameProjection(statement).names for statement in node.body))
    @staticmethod
    def has_plain_root_bases(root_node: ast.ClassDef) -> bool: return all((ExpressionReference.decoded(base).terminal_name in {'ABC', 'Generic', 'object'} for base in root_node.bases)) and (not any((isinstance(statement, ast.FunctionDef | ast.AsyncFunctionDef) and statement.name == '__init_subclass__' for statement in root_node.body)))
    @classmethod
    def ordering_projection(cls, root_node: ast.ClassDef) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.Call, str] | None:
        matches = tuple(((statement, node, ordering_field_name) for statement in ast_within(root_node.body, FunctionDefinition) for node in ast.walk(statement) if isinstance(node, ast.Call) and (ordering_field_name := cls.registry_ordering_field_name(node)) is not None))
        return matches[0] if len(matches) == 1 else None
    @staticmethod
    def registry_ordering_field_name(node: ast.Call) -> str | None:
        if not isinstance(node.func, ast.Name) or node.func.id != 'sorted' or len(node.args) != 1 or (len(node.keywords) != 1) or (not (isinstance((registry_values := node.args[0]), ast.Call) and (not registry_values.args) and (not registry_values.keywords) and isinstance(registry_values.func, ast.Attribute) and (registry_values.func.attr == 'values') and isinstance(registry_values.func.value, ast.Attribute) and (registry_values.func.value.attr == REGISTRY_ATTRIBUTE_NAME) and isinstance(registry_values.func.value.value, ast.Name) and (registry_values.func.value.value.id == 'cls'))):
            return None
        keyword = node.keywords[0]
        key_function = keyword.value
        return None if not (keyword.arg == 'key' and isinstance(key_function, ast.Lambda) and isinstance(key_function.body, ast.Attribute) and isinstance(key_function.body.value, ast.Name) and (len(key_function.args.args) == 1) and (key_function.body.value.id == key_function.args.args[0].arg)) else key_function.body.attr
@dataclass(frozen=True, kw_only=True)
class DeriveAutoRegisterMroOrderingOperation(RepositorySourceReprovedOperation):
    def current_source_authority_claims(self, context: CodemodSelectorContext) -> tuple[AuthorityClaim, ...]:
        _target_identifier, root_target, _root_node = self.target_node_from_context(context)
        if not root_target.node_kind.is_class: raise ValueError('MRO ordering authority target must be a class')
        return (AuthorityClaim(claimed_symbol=(authority_name := AutoRegisterMroOrderingDerivation.resolution_class_name_for(root_target.name)), authority_kind=SemanticAuthorityKind.CLASS_FAMILY, file_path=root_target.file_path, qualname=authority_name),)
    def required_derivation(self, context: CodemodSelectorContext) -> AutoRegisterMroOrderingDerivation: return AutoRegisterMroOrderingDerivation.discover(context, self.target)

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        return self.required_derivation(snapshot).source_edits()
class ManualClassRegistrationFindingRecipeSynthesizer(SourceContextFindingRecipeSynthesizer, AutoRegisterClassRegistryConcept):
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        try: parts = self.recipe_parts_for_finding(finding, context)
        except ValueError as stopped: return self.rejected_evaluation(f'manual-registry conversion: {stopped}', NeedsInput.needs_of(stopped))
        return self.executable_evaluation(self.recipe_from_parts(finding, parts))
    def recipe_parts_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> AstTargetDigest:
        registry_name = finding.metrics.plan_registry_name
        expected_class_names = frozenset(finding.metrics.plan_class_names)
        NeedsInput.fail_if(registry_name is None, 'the finding exposes no registry name', NeededInput.PROOF)
        NeedsInput.fail_if(not expected_class_names, 'the finding exposes no registered classes', NeededInput.PROOF)
        evidence = NeedsInput.require_some(finding.primary_evidence, 'the finding has no primary evidence', NeededInput.PROOF)
        if len((source_paths := context.resolve_source_paths((evidence.file_path,)))) != 1: raise NeedsInput(f'`{evidence.file_path}` resolves to {len(source_paths)} source files, not one', NeededInput.PROOF)
        source_path = next(iter(source_paths))
        targets = {class_name: ClassMemberPromotionTargets.optional_class_target(context.source_index, context.ast_target_nodes_by_id, source_path=source_path, class_name=class_name) for class_name in sorted(expected_class_names)}
        if (missing := sorted((name for name, target in targets.items() if target is None))):
            raise NeedsInput(f"registered class(es) {', '.join((f'`{name}`' for name in missing))} are not declared in `{source_path}`", NeededInput.OPERATION)
        resolved_targets = tuple((target for target in targets.values() if target is not None))
        if (nested := sorted((target.qualname for target in resolved_targets if '.' in target.qualname))):
            raise NeedsInput(f"registered class(es) {', '.join((f'`{name}`' for name in nested))} are nested, not module-level", NeededInput.OPERATION)
        if (component := DirectManualRegistryComponent.from_module_anchor(context.module_nodes_by_file_path[source_path], (anchor_target := min(resolved_targets, key=lambda target: target.line)).node.name)).registry_name != registry_name:
            raise NeedsInput(f"the registry at `{anchor_target.node.name}` is `{component.registry_name}`, not the finding's `{registry_name}`", NeededInput.PROOF)
        if frozenset(component.class_names) != expected_class_names:
            raise NeedsInput(f"the registry's classes ({', '.join(sorted(component.class_names))}) differ from the finding's ({', '.join(sorted(expected_class_names))})", NeededInput.PROOF)
        return (anchor_target)
    def recipe_from_parts(self, finding: RefactorFinding, parts: AstTargetDigest) -> RefactorRecipe:
        return RefactorRecipe(recipe_id=f'{finding.stable_id}-convert-manual-registry', reason='Replace manual registry writes with AutoRegisterMeta.').with_operation(ConvertManualRegistryToAutoregisterOperation(target=SourceRewriteTarget(target_id=parts.target_id), rationale=''))
    def action_keys_for_finding(self, finding: RefactorFinding) -> tuple[FindingRecipeActionKey, ...]:
        return () if (evidence := finding.primary_evidence) is None else () if finding.metrics.plan_registry_name is None else FindingRecipeActionKey.from_finding_file_subjects(finding, ((evidence.file_path, class_name) for class_name in finding.metrics.plan_class_names))
class RegistrationSemanticMirrorRecipeStrategy(ManualClassRegistrationFindingRecipeSynthesizer, SemanticMirrorFindingRecipeStrategy):
    metric_type = RegistrationMetrics
    @classmethod
    def possible_declaration_types(cls) -> tuple[type[object], ...] | None: return (cls, ManualClassRegistrationFindingRecipeSynthesizer, *loaded_concrete_nominal_descendants(RegistrationSemanticMirrorRecipeBuilder))
    def _select_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> tuple[tuple[RefactorRecipe, type[object]] | None, RejectedRecipeEvaluation | None]:
        contextual_builders = RegistrationSemanticMirrorRecipeBuilder.builders_from_context(finding, context)
        contextual_candidates: list[tuple[RefactorRecipe, type[object]]] = [(recipe, type(builder)) for builder in contextual_builders if (recipe := builder.recipe()) is not None]
        manual_evaluation = ManualClassRegistrationFindingRecipeSynthesizer.evaluate_recipe_for_finding(self, finding, context)
        if len((candidates := (*contextual_candidates, *(((manual_evaluation.required_recipe, manual_evaluation.required_executable_declaration_type),) if manual_evaluation.candidate_recipes else ())))) > 1:
            raise ValueError(f'Registration mirror finding matched multiple recipe declarations: {tuple((recipe.recipe_id for recipe, _decl in candidates))!r}')
        if candidates: return (candidates[0], None)
        obstacles = (*RegistrationSemanticMirrorRecipeBuilder.proof_obstacles(contextual_builders), FindingRecipeProofObstacle(executable_declaration_type=manual_evaluation.required_evaluation_declaration_type, reason=manual_evaluation.rejection_reason))
        offer = next((obstacle for obstacle in obstacles if obstacle.needs), None)
        return (None, RejectedRecipeEvaluation(reason='a class-family recipe needs a proof of an executable exact derivation; no declaration has one yet' if offer is None else offer.reason, evaluation_declaration_type=type(self), obstacles=obstacles, needs=(NeededInput.PROOF,) if offer is None else offer.needs))
@dataclass(frozen=True, kw_only=True)
class AutoregisterInstanceViewRecipeBuilder(RegistrationSemanticMirrorRecipeBuilder, AutoRegisterClassRegistryConcept):
    def recipe(self) -> RefactorRecipe | None:
        return None if (authority_target := self.authority_target()) is None else RefactorRecipe(recipe_id=f'{self.finding.stable_id}-derive-autoregister-instance-view', reason='Derive instance view from existing AutoRegisterMeta registry.').with_authority_claim(ast_target_authority_claim_from_target(authority_target, authority_kind=SemanticAuthorityKind.AUTOREGISTER_FAMILY)).with_operation(DeriveAutoregisterInstanceViewOperation(target=SourceRewriteTarget(target_id=authority_target.target_id), rationale=''))
    def authority_target(self) -> AstTargetDigest | None:
        seed = SemanticMirrorRecipeSeedLocations.from_finding(self.finding)
        if seed is None or (assignment_name := self.finding.metrics.plan_registry_name) is None or (not (expected_class_names := frozenset(self.finding.metrics.plan_class_names))) or (len((projection_paths := self.resolve_source_paths((seed.projection.file_path,)))) != 1) or ((authority_targets := ClassMemberPromotionTargets.resolve_or_none(self, source_path=(projection_path := next(iter(projection_paths))), class_names=(seed.authority.symbol,))) is None):
            return None
        authority_target = authority_targets.targets[0]
        try: component = AutoRegisterInstanceViewComponent.from_module_authority(self.module_nodes_by_file_path[projection_path], authority_target.name)
        except ValueError: return None
        return None if component.assignment_name != assignment_name or frozenset(component.class_names) != expected_class_names else authority_target
    def rejection_reason(self) -> str:
        return 'semantic mirror finding does not expose projection and authority locations' if SemanticMirrorRecipeSeedLocations.from_finding(self.finding) is None else 'semantic mirror finding exposes no instance-view assignment' if self.finding.metrics.plan_registry_name is None else 'instance-view derivation is available' if self.authority_target() is not None else 'source does not prove one complete zero-argument constructor view owned by the AutoRegisterMeta family'
