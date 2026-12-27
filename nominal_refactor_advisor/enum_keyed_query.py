from __future__ import annotations
import ast
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import CompactModuleIdentity, CollectedFamily, ParsedModule, statements_without_docstring
from nominal_refactor_advisor.binding_proofs import RepositoryModuleBindingProof
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex, IndexedClass, ModuleClassReferenceResolver, build_class_family_index
from nominal_refactor_advisor.class_index import ModuleNominalBindingWitness, ModuleNominalBindingView, NamedImportModuleBindingProjection
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.enum_semantics import PYTHON_ENUM_BASE_AUTHORITY
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.source_location import SourceLocation
@dataclass(frozen=True)
class EnumKeyedQueryConsumer:
    line: int
    column: int
    owner_symbol: str
@dataclass(frozen=True)
class EnumKeyedDerivedMapFacadeComponent:
    file_path: str
    enum_symbol: str
    enum_line: int
    map_owner_symbol: str
    map_owner_line: int
    map_method_name: str
    map_method_line: int
    reverse_method_name: str
    reverse_method_line: int
    property_name: str
    key_variable_name: str
    value_variable_name: str
    value_annotation_source: str
    star_import_exclusion_names: tuple[str, ...]
    consumers: tuple[EnumKeyedQueryConsumer, ...]
    @property
    def evidence_locations(self): return (SourceLocation(self.file_path, self.reverse_method_line, self.reverse_method_symbol), self.authority_evidence, SourceLocation(self.file_path, self.map_owner_line, self.map_owner_symbol), SourceLocation(self.file_path, self.map_method_line, self.map_method_symbol), *(SourceLocation(self.file_path, consumer.line, consumer.owner_symbol) for consumer in self.consumers))
    @property
    def authority_evidence(self): return SourceLocation(self.file_path, self.enum_line, self.enum_symbol)
    @property
    def projection_evidence(self): return SourceLocation(self.file_path, self.map_method_line, self.map_method_symbol)
    @property
    def map_method_symbol(self): return f'{self.map_owner_symbol}.{self.map_method_name}'
    @property
    def reverse_method_symbol(self): return f'{self.map_owner_symbol}.{self.reverse_method_name}'
@dataclass(frozen=True)
class _EnumKeyedMapMethod:
    owner: IndexedClass
    method: ast.FunctionDef
    enum_class: IndexedClass
    value_annotation: ast.expr
    binding_witnesses: tuple[ModuleNominalBindingWitness, ...]
@dataclass(frozen=True)
class _EnumKeyedReverseQuery:
    method: ast.FunctionDef
    key_variable_name: str
    value_variable_name: str
    binding_witnesses: tuple[ModuleNominalBindingWitness, ...]
@dataclass(frozen=True)
class EnumKeyedDerivedMapFacadeModuleProjection(CompactModuleIdentity):
    components: tuple[EnumKeyedDerivedMapFacadeComponent, ...]

def enum_keyed_derived_map_facade_component_builder_proven_components(*, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[EnumKeyedDerivedMapFacadeComponent, ...]:
    return enum_keyed_derived_map_facade_component_builder_proven_components_2(build_class_family_index((_f_module,)), RepositoryModuleBindingProof(_f_repository_modules or (_f_module,)), _f_module=_f_module, _f_repository_modules=_f_repository_modules)

def enum_keyed_derived_map_facade_component_builder_projected_components(*, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[EnumKeyedDerivedMapFacadeComponent, ...]:
    return () if not enum_keyed_derived_map_facade_component_builder_can_contain_facade(_f_module) else enum_keyed_derived_map_facade_component_builder_proven_components_2(build_class_family_index((_f_module,)), NamedImportModuleBindingProjection(), _f_module=_f_module, _f_repository_modules=_f_repository_modules)

def enum_keyed_derived_map_facade_component_builder_can_contain_facade(module: ParsedModule) -> bool:
    if 'dict[' not in (source := module.source) or '.items(' not in source or 'classmethod' not in source: return False
    index = module.syntax_index
    possible_map_method_names = frozenset((node.name for _i, node in index.indexed_nodes_of_type(ast.FunctionDef) if isinstance(node.returns, ast.Subscript) and isinstance(node.returns.value, ast.Name) and (node.returns.value.id == 'dict')))
    return False if not possible_map_method_names else False if not any((node.attr == 'items' and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and (node.value.func.attr in possible_map_method_names) for _i, node in index.indexed_nodes_of_type(ast.Attribute))) else any((isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and (node.value.func.attr in possible_map_method_names) for _i, node in index.indexed_nodes_of_type(ast.Subscript)))

def enum_keyed_derived_map_facade_component_builder_proven_components_2(class_index: ClassFamilyIndex, binding_proof: ModuleNominalBindingView, *, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[EnumKeyedDerivedMapFacadeComponent, ...]:
    resolver = ModuleClassReferenceResolver(_f_module, class_index)
    components = [EnumKeyedDerivedMapFacadeComponent(file_path=_f_module.file_path, enum_symbol=map_method.enum_class.symbol, enum_line=map_method.enum_class.line, map_owner_symbol=owner.symbol, map_owner_line=owner.line, map_method_name=map_method.method.name, map_method_line=map_method.method.lineno, reverse_method_name=reverse_query.method.name, reverse_method_line=reverse_query.method.lineno, property_name=reverse_query.value_variable_name, key_variable_name=reverse_query.key_variable_name, value_variable_name=reverse_query.value_variable_name, value_annotation_source=ast.unparse(map_method.value_annotation), star_import_exclusion_names=sorted_tuple({witness.root_name for witness in (*map_method.binding_witnesses, *reverse_query.binding_witnesses, *member_binding_witnesses)}), consumers=consumers) for owner in class_index.classes_by_symbol.values() if owner.file_path == _f_module.file_path for map_method in enum_keyed_derived_map_facade_component_builder_map_methods(owner, resolver=resolver, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules) for reverse_query in enum_keyed_derived_map_facade_component_builder_reverse_queries(owner, map_method=map_method, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules) if (member_binding_witnesses := enum_keyed_derived_map_facade_component_builder_enum_query_member_witnesses(map_method.enum_class, property_name=reverse_query.value_variable_name, reverse_method_name=reverse_query.method.name, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules)) is not None if (consumers := enum_keyed_derived_map_facade_component_builder_direct_consumers(owner, map_method=map_method, reverse_method=reverse_query.method, resolver=resolver, _f_module=_f_module, _f_repository_modules=_f_repository_modules))]
    return sorted_tuple(components, key=lambda component: (component.file_path, component.enum_symbol, component.map_owner_symbol, component.map_method_name))

def enum_keyed_derived_map_facade_component_builder_map_methods(owner: IndexedClass, *, resolver: ModuleClassReferenceResolver, binding_proof: ModuleNominalBindingView, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[_EnumKeyedMapMethod, ...]:
    methods = []
    for statement in owner.node.body:
        if not isinstance(statement, ast.FunctionDef) or (classmethod_witness := enum_keyed_derived_map_facade_component_builder_builtin_classmethod_witness(owner, statement, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules)) is None or (annotation_parts := enum_keyed_derived_map_facade_component_builder_mapping_annotation_parts(owner, statement, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules)) is None:
            continue
        key_annotation, value_annotation, dict_witness = annotation_parts
        if (enum_class := (None if (enum_symbol := resolver.symbol_for_reference(key_annotation)) is None else resolver.class_index.class_for(enum_symbol))) is None: continue
        enum_base_witnesses = tuple((witness for base in enum_class.node.bases if (witness := binding_proof.reference_witness_at(_f_module, base, line=enum_class.line)) is not None if PYTHON_ENUM_BASE_AUTHORITY.matches_qualified(witness.qualified_name)))
        if len(enum_base_witnesses) != 1: continue
        methods.append(_EnumKeyedMapMethod(owner=owner, method=statement, enum_class=enum_class, value_annotation=value_annotation, binding_witnesses=(classmethod_witness, dict_witness, enum_base_witnesses[0])))
    return tuple(methods)

def enum_keyed_derived_map_facade_component_builder_mapping_annotation_parts(owner: IndexedClass, method: ast.FunctionDef, *, binding_proof: ModuleNominalBindingView, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[ast.expr, ast.expr, ModuleNominalBindingWitness] | None:
    annotation = method.returns
    dict_witness = binding_proof.unshadowed_builtin_witness(_f_module, 'dict', line=method.lineno, preceding_class_bound_names=enum_keyed_derived_map_facade_component_builder_class_bound_names_before(owner, method))
    if not (isinstance(annotation, ast.Subscript) and isinstance(annotation.value, ast.Name) and (annotation.value.id == 'dict') and (dict_witness is not None) and isinstance(annotation.slice, ast.Tuple) and (len(annotation.slice.elts) == 2)):
        return None
    key_annotation, value_annotation = annotation.slice.elts
    return (key_annotation, value_annotation, dict_witness)

def enum_keyed_derived_map_facade_component_builder_reverse_queries(owner: IndexedClass, *, map_method: _EnumKeyedMapMethod, binding_proof: ModuleNominalBindingView, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[_EnumKeyedReverseQuery, ...]:
    return tuple((query for statement in owner.node.body if not (not isinstance(statement, ast.FunctionDef) or statement is map_method.method) if (classmethod_witness := enum_keyed_derived_map_facade_component_builder_builtin_classmethod_witness(owner, statement, binding_proof=binding_proof, _f_module=_f_module, _f_repository_modules=_f_repository_modules)) is not None if (query := enum_keyed_derived_map_facade_component_builder_reverse_query(statement, map_method.method.name, classmethod_witness)) is not None))

def enum_keyed_derived_map_facade_component_builder_reverse_query(method: ast.FunctionDef, map_method_name: str, classmethod_witness: ModuleNominalBindingWitness) -> _EnumKeyedReverseQuery | None:
    body = statements_without_docstring(method.body)
    if not ((positional_parameters := (*method.args.posonlyargs, *method.args.args)) and positional_parameters[0].arg == 'cls' and (not method.args.defaults) and (not any((default is not None for default in method.args.kw_defaults))) and (len(body) == 1) and isinstance(body[0], ast.Return) and isinstance(body[0].value, ast.Call) and (len(body[0].value.args) == 1) and (not body[0].value.keywords) and isinstance(body[0].value.args[0], ast.GeneratorExp)) or len((generator_expression := body[0].value.args[0]).generators) != 1 or (not (isinstance((generator := generator_expression.generators[0]).target, ast.Tuple) and len(generator.target.elts) == 2 and all((isinstance(item, ast.Name) for item in generator.target.elts)) and isinstance(generator_expression.elt, ast.Name) and (generator_expression.elt.id == generator.target.elts[0].id) and isinstance(generator.iter, ast.Call) and (not generator.iter.args) and (not generator.iter.keywords) and isinstance(generator.iter.func, ast.Attribute) and (generator.iter.func.attr == 'items') and isinstance(generator.iter.func.value, ast.Call) and (not generator.iter.func.value.args) and (not generator.iter.func.value.keywords) and isinstance(generator.iter.func.value.func, ast.Attribute) and (generator.iter.func.value.func.attr == map_method_name) and isinstance(generator.iter.func.value.func.value, ast.Name) and (generator.iter.func.value.func.value.id == 'cls') and (len(generator.ifs) == 1))):
        return None
    key_target, value_target = generator.target.elts
    return None if tuple((node for node in ast.walk(method) if isinstance(node, ast.Name) and node.id == 'cls')) != (generator.iter.func.value.func.value,) or any((isinstance(node, ast.Name) and node.id == '__class__' or (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and (node.func.id == 'super')) for node in ast.walk(method))) else _EnumKeyedReverseQuery(method=method, key_variable_name=key_target.id, value_variable_name=value_target.id, binding_witnesses=(classmethod_witness,))

def enum_keyed_derived_map_facade_component_builder_direct_consumers(owner: IndexedClass, *, map_method: _EnumKeyedMapMethod, reverse_method: ast.FunctionDef, resolver: ModuleClassReferenceResolver, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[EnumKeyedQueryConsumer, ...]:
    consumers = []
    parent_index = _f_module.syntax_index.parent_index
    for node in ast.walk(_f_module.module):
        if not (isinstance(node, ast.Subscript) and isinstance(node.slice, ast.expr) and (not any((isinstance(slice_node, ast.Slice) for slice_node in ast.walk(node.slice)))) and enum_keyed_derived_map_facade_component_builder_is_map_call(node.value, owner=owner, map_method_name=map_method.method.name, resolver=resolver)) or reverse_method in parent_index.ancestors(node):
            continue
        enclosing = next((ancestor for ancestor in ast_within(parent_index.ancestors(node), FunctionDefinition)), None)
        consumers.append(EnumKeyedQueryConsumer(line=node.lineno, column=node.col_offset, owner_symbol=owner.simple_name if enclosing is None else enclosing.name))
    return sorted_tuple(consumers, key=lambda consumer: (consumer.line, consumer.column))

def enum_keyed_derived_map_facade_component_builder_is_map_call(node: ast.expr, *, owner: IndexedClass, map_method_name: str, resolver: ModuleClassReferenceResolver) -> bool:
    return bool(isinstance(node, ast.Call) and (not node.args) and (not node.keywords) and isinstance(node.func, ast.Attribute) and (node.func.attr == map_method_name) and (resolver.symbol_for_reference(node.func.value) == owner.symbol))

def enum_keyed_derived_map_facade_component_builder_builtin_classmethod_witness(owner: IndexedClass, method: ast.FunctionDef, *, binding_proof: ModuleNominalBindingView, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> ModuleNominalBindingWitness | None:
    return None if not (len(method.decorator_list) == 1 and isinstance(method.decorator_list[0], ast.Name) and (method.decorator_list[0].id == 'classmethod')) else binding_proof.unshadowed_builtin_witness(_f_module, 'classmethod', line=method.lineno, preceding_class_bound_names=enum_keyed_derived_map_facade_component_builder_class_bound_names_before(owner, method))

def enum_keyed_derived_map_facade_component_builder_enum_query_member_witnesses(enum_class: IndexedClass, *, property_name: str, reverse_method_name: str, binding_proof: ModuleNominalBindingView, _f_module: ParsedModule, _f_repository_modules: tuple[ParsedModule, ...]) -> tuple[ModuleNominalBindingWitness, ...] | None:
    first_method = next((statement for statement in ast_within(enum_class.node.body, FunctionDefinition)), None)
    preceding_class_bound_names = LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(enum_class.node.body if first_method is None else (statement for statement in enum_class.node.body if statement.lineno < first_method.lineno))
    insertion_line = enum_class.node.end_lineno or enum_class.line if first_method is None else first_method.lineno
    if not (PYTHON_ENUM_BASE_AUTHORITY.permits_new_member(property_name) and PYTHON_ENUM_BASE_AUTHORITY.permits_new_member(reverse_method_name)): return None
    witnesses = tuple((binding_proof.unshadowed_builtin_witness(_f_module, decorator_name, line=insertion_line, preceding_class_bound_names=preceding_class_bound_names) for decorator_name in ('property', 'classmethod')))
    return None if any((witness is None for witness in witnesses)) else tuple((witness for witness in witnesses if witness is not None))

def enum_keyed_derived_map_facade_component_builder_class_bound_names_before(owner: IndexedClass, method: ast.FunctionDef) -> frozenset[str]:
    return LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names((statement for statement in owner.node.body if statement.lineno < method.lineno))
class EnumKeyedDerivedMapFacadeModuleProjectionFamily(CollectedFamily[EnumKeyedDerivedMapFacadeModuleProjection]):
    item_type = EnumKeyedDerivedMapFacadeModuleProjection
    focused_report_local_only = True
    @classmethod
    def has_focused_report_targets(cls, items): return any((bool(item.components) for item in items if isinstance(item, EnumKeyedDerivedMapFacadeModuleProjection)))
    @classmethod
    def collect(cls, parsed_module): return [EnumKeyedDerivedMapFacadeModuleProjection(module_name=parsed_module.module_name, file_path=parsed_module.file_path, components=enum_keyed_derived_map_facade_component_builder_projected_components(_f_module=parsed_module, _f_repository_modules=()) if enum_keyed_derived_map_facade_component_builder_can_contain_facade(parsed_module) else ())]
