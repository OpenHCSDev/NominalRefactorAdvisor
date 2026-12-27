from __future__ import annotations
import ast
import copy
import re
import textwrap
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import cast
from nominal_refactor_advisor.ast_tools import rewrite_ast, ParsedModule, statements_without_docstring
from nominal_refactor_advisor.builtin_calls import BuiltinCallName
from nominal_refactor_advisor.class_families.parsed_index import ClassFamilyIndex, IndexedClass, ModuleClassReferenceResolver
from nominal_refactor_advisor.class_index import class_line_binding_snapshots_derive, CompactModuleClassProjectionFamily, ModuleNominalBindingAuthority, build_compact_class_family_index
from nominal_refactor_advisor.class_method_facets import class_method_promotion_safety_profile_from_method
from nominal_refactor_advisor.codemod_declaration_source import ClassBodySourceAuthority
from nominal_refactor_advisor.codemod_imports import import_from_source_source, ImportLayout
from nominal_refactor_advisor.codemod_native_requirements import DeclaredNativeUseInvariants, NativeDefinitionUseRequirement, NativeInvocationUseRequirement, NativeUseRequirement, NativeUseResolution
from nominal_refactor_advisor.codemod_payload import codemod_payload_field
from nominal_refactor_advisor.codemod_preflight import CodemodOperationPreflightError, CodemodOperationPreflightReport
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import Include, NominalSourceEdit, SourceNodeSpan, SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement
from nominal_refactor_advisor.collection_algebra import sorted_tuple
from nominal_refactor_advisor.declaration_binding_transfer import DeclarationModuleBindingEnvironment, declaration_module_binding_transfer_require_preserved
from nominal_refactor_advisor.descent import Descent, FamilyRoot
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.lexical_bindings import ImportBoundNameProjection, ImportFromModuleName, LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.native_declarations import NativeDeclaration
from nominal_refactor_advisor.registry_identity import REGISTRY_ATTRIBUTE_NAME, mro_registry_value
from nominal_refactor_advisor.type_keyed_behavior import TypeKeyedBehaviorProjectionComponent, TypeKeyedBehaviorProjectionComponentBuilder
from nominal_refactor_advisor.value_expression import CompactValueExpression
from nominal_refactor_advisor.codemod_payload import SinglePayloadRecordValueCodecABC, SinglePayloadRecordValueCodecABCKind
from nominal_refactor_advisor.semantic_descent import AuthorityClaim, SemanticAuthorityKind

def _type_keyed_behavior_method_descent_transformed_source(*, _f_projection_method: ast.FunctionDef, _f_target_class: IndexedClass, _f_source_module: ParsedModule, _f_target_module: ParsedModule, _f_class_family_index: ClassFamilyIndex, _f_projection_class: IndexedClass) -> str:
    if (safety := class_method_promotion_safety_profile_from_method(_f_projection_method, _f_source_module.fact(class_line_binding_snapshots_derive)[_f_projection_class.node.lineno], LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(_f_projection_class.node.body), source_lines=tuple(_f_source_module.source.splitlines()))):
        raise ValueError(f"projected method {_f_projection_method.name!r} has ownership dependencies: {', '.join(safety)}")
    if (method := copy.deepcopy(_f_projection_method)).decorator_list: raise ValueError(f'projected method {method.name!r} has decorators that may change ownership')
    if len((positional_parameters := (*method.args.posonlyargs, *method.args.args))) < 2: raise ValueError(f'projected method {method.name!r} lacks receiver and subject parameters')
    receiver_name, subject_name = (positional_parameters[0].arg, positional_parameters[1].arg)
    if subject_name in LEXICAL_SCOPE_BINDING_AUTHORITY.bound_names(method.body): raise ValueError(f'projected method {method.name!r} rebinds its subject parameter')
    if any((isinstance(node, ast.Name) and node.id == receiver_name for statement in method.body for node in ast.walk(statement))):
        raise ValueError(f'projected method {method.name!r} depends on its projection receiver')
    if any((isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda) for statement in method.body for node in ast.walk(statement))):
        raise ValueError(f'projected method {method.name!r} contains a nested lexical scope')
    _type_keyed_behavior_method_descent_remove_receiver_parameter(method)
    if (subject_parameter := (*method.args.posonlyargs, *method.args.args)[0]).arg != subject_name: raise ValueError('projected method subject position changed during descent')
    subject_parameter.arg = 'self'
    subject_parameter.annotation = None
    method.body, removed_guard = _type_keyed_behavior_method_descent_body_without_redundant_type_guard(method.body, subject_name=subject_name, _f_projection_method=_f_projection_method, _f_target_class=_f_target_class, _f_source_module=_f_source_module, _f_target_module=_f_target_module, _f_class_family_index=_f_class_family_index, _f_projection_class=_f_projection_class)
    method.body = [cast(ast.stmt, rewrite_ast(statement, lambda n: ast.copy_location(ast.Name(id='self', ctx=n.ctx), n) if isinstance(n, ast.Name) and n.id == subject_name else None)) for statement in method.body]
    ast.fix_missing_locations(method)
    declaration_module_binding_transfer_require_preserved(method, _f_source=DeclarationModuleBindingEnvironment(_f_source_module, _f_projection_class.node), _f_destination=DeclarationModuleBindingEnvironment(_f_target_module, _f_target_class.node))
    source = _f_source_module.source
    geometry = SourceTextGeometry(source)
    method_start, method_end = geometry.node_span_offsets(SourceNodeSpan(_f_projection_method, Include))
    if (parameter_span := geometry.function_parameter_span(_f_projection_method)).contains_comment(source): raise ValueError(f'projected method {_f_projection_method.name!r} has parameter comments')
    replacements = [SourceTextSpanReplacement.from_offsets(start_offset=parameter_span.start_offset, end_offset=parameter_span.end_offset, replacement_source=_type_keyed_behavior_method_descent_parameter_source(method))]
    if (removed_guard_span := (None if removed_guard is None else SourceTextSpan.from_offsets(geometry.node_span_offsets(SourceNodeSpan(removed_guard))))) is not None:
        replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=removed_guard_span.start_offset, end_offset=removed_guard_span.end_offset, replacement_source=''))
    replacements.extend((SourceTextSpanReplacement.from_offsets(start_offset=start_offset, end_offset=end_offset, replacement_source='self') for _statement in _f_projection_method.body for _node in ast.walk(_statement) if isinstance(_node, ast.Name) and _node.id == subject_name for start_offset, end_offset in (geometry.required_node_offsets(_node),) if removed_guard_span is None or not (removed_guard_span.start_offset <= start_offset and end_offset <= removed_guard_span.end_offset)))
    return textwrap.indent(textwrap.dedent(geometry.source_with_replacements_in_span(method_start, method_end, replacements)).rstrip('\r\n'), ' ' * (_f_target_class.node.col_offset + 4))

def _type_keyed_behavior_method_descent_remove_receiver_parameter(method: ast.FunctionDef) -> None:
    if method.args.posonlyargs:
        method.args.posonlyargs.pop(0)
        return
    method.args.args.pop(0)

def _type_keyed_behavior_method_descent_body_without_redundant_type_guard(body: list[ast.stmt], *, subject_name: str, _f_projection_method: ast.FunctionDef, _f_target_class: IndexedClass, _f_source_module: ParsedModule, _f_target_module: ParsedModule, _f_class_family_index: ClassFamilyIndex, _f_projection_class: IndexedClass) -> tuple[list[ast.stmt], ast.If | None]:
    if not body or not isinstance(body[0], ast.If) or (guarded_type := _type_keyed_behavior_method_descent_negative_isinstance_type((guard := body[0]).test, subject_name=subject_name)) is None: return (body, None)
    if not BuiltinCallName.ISINSTANCE.is_unshadowed(ModuleNominalBindingAuthority(_f_source_module).snapshot_before(_f_projection_method.lineno).resolves_unshadowed_builtin):
        raise ValueError(f'projected method {_f_projection_method.name!r} uses a shadowed isinstance guard')
    if ModuleClassReferenceResolver(_f_source_module, _f_class_family_index).symbol_for_reference(guarded_type) != _f_target_class.symbol:
        raise ValueError(f'projected method {_f_projection_method.name!r} guards a type different from its registry key')
    if guard.orelse or len(guard.body) != 1 or (not isinstance(guard.body[0], ast.Return)): raise ValueError(f'projected method {_f_projection_method.name!r} has a non-removable type guard')
    return (body[1:], guard)

def _type_keyed_behavior_method_descent_negative_isinstance_type(test: ast.expr, *, subject_name: str) -> ast.expr | None:
    return None if not isinstance(test, ast.UnaryOp) or not isinstance(test.op, ast.Not) else None if not (BuiltinCallName.isinstance_arguments((call := test.operand)) is not None and BuiltinCallName.is_isinstance_callee(call.func) and isinstance(call.args[0], ast.Name) and (call.args[0].id == subject_name)) else call.args[1]

def _type_keyed_behavior_method_descent_parameter_source(method: ast.FunctionDef) -> str:
    declaration = copy.deepcopy(method)
    declaration.decorator_list = []
    declaration.returns = None
    declaration.body = [ast.Pass()]
    ast.fix_missing_locations(declaration)
    if not isinstance((node := ast.parse((source := ast.unparse(declaration))).body[0]), ast.FunctionDef): raise ValueError('cannot render descended method parameters')
    return SourceTextGeometry(source).function_parameter_span(node).source_text(source)

@dataclass(frozen=True)
class _ProjectionLookupSequence:
    subject: ast.expr
    behavior_method_name: str
    statements: tuple[ast.stmt, ast.stmt, ast.stmt]
    @classmethod
    def from_statements(cls, statements: Iterable[ast.stmt], *, lookup_method_name: str, lookup_receiver_matches: Callable[[ast.expr], bool], behavior_method_names: frozenset[str]) -> _ProjectionLookupSequence | None:
        if len((statement_tuple := tuple(statements))) != 3: return None
        assignment, absent_guard, result = statement_tuple
        if (assignment_shape := (None if not (isinstance(assignment, ast.Assign) and len(assignment.targets) == 1 and isinstance(assignment.targets[0], ast.Name) and isinstance(assignment.value, ast.Call) and isinstance(assignment.value.func, ast.Attribute) and (assignment.value.func.attr == lookup_method_name) and lookup_receiver_matches(assignment.value.func.value) and (len(assignment.value.args) == 1) and (not assignment.value.keywords)) else (assignment.targets[0].id, assignment.value.args[0]))) is None:
            return None
        projection_name, subject = assignment_shape
        if not bool(isinstance(absent_guard, ast.If) and (not absent_guard.orelse) and (len(absent_guard.body) == 1) and isinstance(absent_guard.body[0], ast.Return) and isinstance(absent_guard.test, ast.Compare) and isinstance(absent_guard.test.left, ast.Name) and (absent_guard.test.left.id == projection_name) and (len(absent_guard.test.ops) == 1) and isinstance(absent_guard.test.ops[0], ast.Is) and (len(absent_guard.test.comparators) == 1) and CompactValueExpression.project(absent_guard.test.comparators[0]).value_is_none_literal):
            return None
        return None if (behavior_method_name := (None if not (isinstance(result, ast.Return) and isinstance(result.value, ast.Call) and isinstance(result.value.func, ast.Attribute) and isinstance(result.value.func.value, ast.Name) and (result.value.func.value.id == projection_name) and (len(result.value.args) == 1) and (not result.value.keywords) and (ast.dump(result.value.args[0], include_attributes=False) == ast.dump(subject, include_attributes=False))) else result.value.func.attr)) not in behavior_method_names else cls(subject=subject, behavior_method_name=behavior_method_name, statements=cast(tuple[ast.stmt, ast.stmt, ast.stmt], statement_tuple))
    @property
    def direct_call_source(self) -> str: return ast.unparse(ast.Call(func=ast.Attribute(value=copy.deepcopy(self.subject), attr=self.behavior_method_name, ctx=ast.Load()), args=[], keywords=[]))
@dataclass(frozen=True)
class _TypeKeyedBehaviorFacade:
    facade_method_name: str
    behavior_method_name: str

@dataclass(frozen=True)
class _TypeKeyedBehaviorSourceDerivation:
    snapshot: CodemodSourceSnapshot
    component: TypeKeyedBehaviorProjectionComponent
    projection_root: IndexedClass
    lookup_method: ast.FunctionDef
    facades: tuple[_TypeKeyedBehaviorFacade, ...]
    operation: TypedMirror
    lookup_method_name = AliasProperty[str]('lookup_method.name')
    rationale = AliasProperty[str]('operation.rationale')
    def require_native_uses(self) -> None:
        for resolution in self.native_use_resolutions: resolution.require_admitted()
    @cached_property
    def native_use_resolutions(self) -> tuple[NativeUseResolution, ...]: return self.operation.supported_execution.resolve(self.native_use_requirements)
    @cached_property
    def native_use_requirements(self) -> tuple[NativeUseRequirement, ...]:
        environment = self.snapshot.module_binding_proof.native_reference_environment(self.snapshot.parsed_module_for_source_path(self.projection_root.file_path))
        lookup = cast(ast.Call, cast(ast.Assign, statements_without_docstring(self.lookup_method.body)[0]).value)
        subject_type = cast(ast.Call, lookup.args[1])
        return tuple((requirement_type(type(self.operation), node, (NativeDeclaration(declaration),), environment, source_state=self.snapshot.product_flow_repository) for requirement_type, node, declaration in ((NativeDefinitionUseRequirement, self.lookup_method.decorator_list[0], classmethod), (NativeInvocationUseRequirement, lookup.func, mro_registry_value), (NativeInvocationUseRequirement, subject_type.func, type))))
    @classmethod
    def required(cls, snapshot: CodemodSourceSnapshot, projection_root_symbol: str, *, operation: TypedMirror) -> _TypeKeyedBehaviorSourceDerivation:
        projections = CompactModuleClassProjectionFamily.collect_modules(snapshot.parsed_modules)
        if (component := TypeKeyedBehaviorProjectionComponentBuilder.from_projections(projections, build_compact_class_family_index(projections)).component_for_projection_root(projection_root_symbol)) is None:
            raise ValueError('type-keyed behavior projection is no longer source-proven')
        if (projection_root := snapshot.required_class_family_index.class_for(component.projection_root.symbol)) is None: raise ValueError('projection root has no current class declaration')
        if len((declarations := tuple((statement for statement in projection_root.node.body if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) and (statement.target.id == component.key_attribute_name))))) != 1:
            raise ValueError('type-keyed behavior root lacks one annotated registry-key contract')
        declaration = declarations[0]
        annotation = declaration.annotation
        binding_authority = ModuleNominalBindingAuthority(snapshot.parsed_module_for_source_path(projection_root.file_path))
        if not (isinstance(annotation, ast.Subscript) and binding_authority.qualified_name_at(annotation.value, line=declaration.lineno) == 'typing.ClassVar' and isinstance(annotation.slice, ast.Subscript) and isinstance(annotation.slice.value, ast.Name) and (annotation.slice.value.id == 'type') and binding_authority.snapshot_before(declaration.lineno).resolves_unshadowed_builtin('type')):
            raise ValueError('registry key annotation does not prove ClassVar[type[Target]]')
        if ModuleClassReferenceResolver(snapshot.parsed_module_for_source_path(projection_root.file_path), snapshot.required_class_family_index).symbol_for_reference(annotation.slice.slice) != component.target_root.symbol:
            raise ValueError('registry key annotation no longer names the target type authority')
        if len((candidates := tuple((method for method in projection_root.node.body if isinstance(method, ast.FunctionDef) and method.name in component.projection_root.autoregister_registry_projection_names if _TypeKeyedBehaviorSourceDerivation._has_mro_lookup_shape(method))))) != 1:
            raise ValueError('type-keyed behavior descent requires one MRO-aware registry lookup')
        lookup_method = candidates[0]
        return cls(snapshot=snapshot, component=component, projection_root=projection_root, lookup_method=lookup_method, facades=cls._facades(projection_root.node, lookup_method_name=lookup_method.name, behavior_method_names=frozenset(component.behavior_method_names)), operation=operation)
    @staticmethod
    def _has_mro_lookup_shape(method: ast.FunctionDef) -> bool:
        if len((parameters := (*method.args.posonlyargs, *method.args.args))) < 2 or len(method.decorator_list) != 1: return False
        cls_name, subject_name = (parameters[0].arg, parameters[1].arg)
        if not (len((body := statements_without_docstring(method.body))) == 2 and isinstance(body[0], ast.Assign) and (len(body[0].targets) == 1) and isinstance(body[0].targets[0], ast.Name) and isinstance(body[0].value, ast.Call) and isinstance(body[1], ast.Return)):
            return False
        result_name = body[0].targets[0].id
        return bool(len((lookup_call := body[0].value).args) == 2 and (not lookup_call.keywords) and isinstance(lookup_call.args[0], ast.Attribute) and isinstance(lookup_call.args[0].value, ast.Name) and (lookup_call.args[0].value.id == cls_name) and (lookup_call.args[0].attr == REGISTRY_ATTRIBUTE_NAME) and isinstance(lookup_call.args[1], ast.Call) and (len(lookup_call.args[1].args) == 1) and (not lookup_call.args[1].keywords) and isinstance(lookup_call.args[1].args[0], ast.Name) and (lookup_call.args[1].args[0].id == subject_name) and _TypeKeyedBehaviorSourceDerivation._returns_optional_instance(body[1], result_name=result_name))
    @staticmethod
    def _returns_optional_instance(statement: ast.Return, *, result_name: str) -> bool:
        return bool(isinstance((value := statement.value), ast.IfExp) and isinstance(value.test, ast.Compare) and isinstance(value.test.left, ast.Name) and (value.test.left.id == result_name) and (len(value.test.ops) == 1) and isinstance(value.test.ops[0], ast.IsNot) and (len(value.test.comparators) == 1) and CompactValueExpression.project(value.test.comparators[0]).value_is_none_literal and isinstance(value.body, ast.Call) and isinstance(value.body.func, ast.Name) and (value.body.func.id == result_name) and (not value.body.args) and (not value.body.keywords) and CompactValueExpression.project(value.orelse).value_is_none_literal)
    @staticmethod
    def _facades(root: ast.ClassDef, *, lookup_method_name: str, behavior_method_names: frozenset[str]) -> tuple[_TypeKeyedBehaviorFacade, ...]:
        return tuple((facade for statement in root.body if isinstance(statement, ast.FunctionDef) if (facade := _TypeKeyedBehaviorSourceDerivation._facade(statement, lookup_method_name=lookup_method_name, behavior_method_names=behavior_method_names)) is not None))
    @staticmethod
    def _facade(method: ast.FunctionDef, *, lookup_method_name: str, behavior_method_names: frozenset[str]) -> _TypeKeyedBehaviorFacade | None:
        parameters = (*method.args.posonlyargs, *method.args.args)
        body = statements_without_docstring(method.body)
        if len(parameters) != 2 or len(body) != 3: return None
        cls_name, subject_name = (parameters[0].arg, parameters[1].arg)
        sequence = _ProjectionLookupSequence.from_statements(body, lookup_method_name=lookup_method_name, lookup_receiver_matches=lambda receiver: isinstance(receiver, ast.Name) and receiver.id == cls_name, behavior_method_names=behavior_method_names)
        return None if not (sequence is not None and isinstance(sequence.subject, ast.Name) and (sequence.subject.id == subject_name)) else _TypeKeyedBehaviorFacade(method.name, sequence.behavior_method_name)
    def source_edits(self) -> tuple[NominalSourceEdit, ...]:
        self.require_native_uses()
        replacements_by_path: dict[str, list[SourceTextSpanReplacement]] = defaultdict(list)
        spans_by_path: dict[str, list[SourceTextSpan]] = defaultdict(list)
        for _indexed_class in self._family_classes():
            _geometry = SourceTextGeometry(self.snapshot.sources_by_file_path[_indexed_class.file_path])
            _offsets = _geometry.node_span_offsets(SourceNodeSpan(_indexed_class.node, Include))
            trailing_separator = re.match('(?:[ \\t]*\\r?\\n)*', _geometry.source[_offsets[1]:])
            span = SourceTextSpan(_offsets[0], _offsets[1] + (0 if trailing_separator is None else trailing_separator.end()))
            spans_by_path[_indexed_class.file_path].append(span)
            replacements_by_path[_indexed_class.file_path].append(SourceTextSpanReplacement.from_offsets(start_offset=span.start_offset, end_offset=span.end_offset, replacement_source=''))
        deleted_spans_by_path = {_file_path: tuple(spans) for _file_path, spans in spans_by_path.items()}
        family_index = self.snapshot.required_class_family_index
        parsed_modules = {module.file_path: module for module in self.snapshot.parsed_modules}
        for binding in self.component.bindings:
            projection_class = family_index.class_for(binding.projection_class.symbol)
            target_class = family_index.class_for(binding.target_class.symbol)
            if projection_class is None or target_class is None: raise ValueError('type-keyed behavior binding lost a class declaration')
            methods_by_name = {statement.name: statement for statement in projection_class.node.body if isinstance(statement, ast.FunctionDef)}
            if (collisions := sorted_tuple(frozenset((statement.name for statement in ast_within(target_class.node.body, FunctionDefinition))).intersection(self.component.behavior_method_names))):
                raise ValueError(f'target {target_class.simple_name!r} already owns methods {collisions!r}')
            if len((member_sources := tuple((_type_keyed_behavior_method_descent_transformed_source(_f_projection_method=methods_by_name[method_name], _f_target_class=target_class, _f_source_module=parsed_modules[projection_class.file_path], _f_target_module=parsed_modules[target_class.file_path], _f_class_family_index=family_index, _f_projection_class=projection_class) for method_name in self.component.behavior_method_names if method_name in methods_by_name)))) != len(self.component.behavior_method_names):
                raise ValueError(f'projection leaf {projection_class.simple_name!r} lost behavior methods')
            replacements_by_path[target_class.file_path].append(ClassBodySourceAuthority(node=target_class.node, source=self.snapshot.sources_by_file_path[target_class.file_path]).member_insertion_replacement(member_sources))
        _spans_by_path: dict[str, list[SourceTextSpan]] = defaultdict(list)
        facade_names = {facade.facade_method_name: facade.behavior_method_name for facade in self.facades}
        for _module in self.snapshot.parsed_modules:
            _geometry_2 = SourceTextGeometry(_module.source)
            deleted_spans = deleted_spans_by_path.get(_module.file_path, ())
            _resolver = ModuleClassReferenceResolver(_module, self.snapshot.required_class_family_index)
            for _node in ast.walk(_module.module):
                if not isinstance(_node, ast.Call) or self._offsets_within_any((_offsets_2 := _geometry_2.required_node_offsets(_node)), deleted_spans) or (behavior_method_name := (None if not (isinstance(_node.func, ast.Attribute) and len(_node.args) == 1 and (not _node.keywords) and (_resolver.symbol_for_reference(_node.func.value) == self.component.projection_root.symbol)) else facade_names.get(_node.func.attr))) is None:
                    continue
                replacement_call = ast.Call(func=ast.Attribute(value=copy.deepcopy(_node.args[0]), attr=behavior_method_name, ctx=ast.Load()), args=[], keywords=[])
                _span = SourceTextSpan.from_offsets(_offsets_2)
                _spans_by_path[_module.file_path].append(_span)
                replacements_by_path[_module.file_path].append(SourceTextSpanReplacement.from_offsets(start_offset=_span.start_offset, end_offset=_span.end_offset, replacement_source=ast.unparse(replacement_call)))
            _replacements = replacements_by_path[_module.file_path]
            _spans_2 = _spans_by_path[_module.file_path]
            for function in ast_within(ast.walk(_module.module), FunctionDefinition):
                if self._offsets_within_any(_geometry_2.required_node_offsets(function), deleted_spans): continue
                body = function.body
                for index in range(len(body) - 2):
                    if (_replacement_source := self._local_lookup_sequence_source((sequence := body[index:index + 3]), resolver=_resolver)) is None: continue
                    start_offset, _ = _geometry_2.node_span_offsets(SourceNodeSpan(sequence[0]))
                    _, end_offset = _geometry_2.node_span_offsets(SourceNodeSpan(sequence[-1]))
                    if (_span_2 := SourceTextSpan(start_offset, end_offset)).contains_comment(_module.source): raise ValueError('type-keyed behavior consumer sequence contains comments')
                    _spans_2.append(_span_2)
                    _replacements.append(SourceTextSpanReplacement.from_offsets(start_offset=_span_2.start_offset, end_offset=_span_2.end_offset, replacement_source=_replacement_source))
        consumer_spans_by_path = {_file_path_2: tuple(_spans) for _file_path_2, _spans in _spans_by_path.items()}
        allowed_spans_by_path = {file_path: (*deleted_spans_by_path.get(file_path, ()), *consumer_spans_by_path.get(file_path, ())) for file_path in set(deleted_spans_by_path) | set(consumer_spans_by_path)}
        family_symbols = frozenset((indexed_class.symbol for indexed_class in self._family_classes()))
        family_names = frozenset((symbol.rsplit('.', 1)[-1] for symbol in family_symbols))
        for module in self.snapshot.parsed_modules:
            resolver = ModuleClassReferenceResolver(module, self.snapshot.required_class_family_index)
            geometry = SourceTextGeometry(module.source)
            allowed_spans = allowed_spans_by_path.get(module.file_path, ())
            for node in ast.walk(module.module):
                if isinstance(node, ast.Name | ast.Attribute):
                    if resolver.symbol_for_reference(node) not in family_symbols: continue
                    if not self._offsets_within_any((offsets := geometry.required_node_offsets(node)), allowed_spans): raise ValueError(f'projection family reference remains at {module.file_path}:{node.lineno}')
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and (node.value in family_names) and (not self._offsets_within_any((offsets := geometry.required_node_offsets(node)), allowed_spans)):
                    raise ValueError(f'string reference to projection family remains at {module.file_path}:{node.lineno}')
        family_symbols = frozenset((indexed_class.symbol for indexed_class in self._family_classes()))
        compact_projection_by_path = {projection.file_path: projection for projection in CompactModuleClassProjectionFamily.collect_modules(self.snapshot.parsed_modules)}
        for module in self.snapshot.parsed_modules:
            geometry = SourceTextGeometry(module.source)
            if not (candidate_names := (frozenset((node.id for node in ast.walk(module.module) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) if self._offsets_within_any(geometry.required_node_offsets(node), deleted_spans_by_path.get(module.file_path, ())))) | frozenset((local_name for local_name, target_symbol in compact_projection_by_path[module.file_path].import_aliases if target_symbol in family_symbols)))):
                continue
            removable_names = candidate_names - frozenset((node.id for node in ast.walk(ast.parse(geometry.source_with_replacements_in_span(0, geometry.end_offset, tuple(replacements_by_path.get(module.file_path, ()))), filename=module.file_path)) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)))
            for statement in module.module.body:
                if not isinstance(statement, ast.ImportFrom) or len((remaining_aliases := tuple((alias for alias in statement.names if ImportBoundNameProjection(statement).alias_bound_name(alias) not in removable_names)))) == len(statement.names):
                    continue
                offsets = geometry.node_span_offsets(SourceNodeSpan(statement))
                replacement_source = import_from_source_source(_f_module_name=ImportFromModuleName.from_node(statement).source, _f_aliases=remaining_aliases, _f_layout=ImportLayout.of(statement, module.file_path))
                replacements_by_path[module.file_path].append(SourceTextSpanReplacement.from_offsets(start_offset=offsets[0], end_offset=offsets[1], replacement_source=replacement_source))
        return tuple((edit for file_path, replacements in sorted(replacements_by_path.items()) for edit in SourceTextGeometry(self.snapshot.sources_by_file_path[file_path]).physical_edits(file_path=file_path, replacements=replacements, rationale=self.rationale or 'Descend type-keyed behavior to its nominal type authority.')))
    def _family_classes(self) -> tuple[IndexedClass, ...]:
        family_index = self.snapshot.required_class_family_index
        if frozenset((descendant_symbols := family_index.descendant_symbols(self.component.projection_root.symbol))) != frozenset((binding.projection_class.symbol for binding in self.component.bindings)):
            raise ValueError('projection family contains declarations outside the proved type bindings')
        family = (self.projection_root, *(family_index.class_for(symbol) for symbol in descendant_symbols))
        if any((indexed_class is None for indexed_class in family)): raise ValueError('projection family declaration is incomplete')
        return cast(tuple[IndexedClass, ...], family)
    def _local_lookup_sequence_source(self, sequence: list[ast.stmt], *, resolver: ModuleClassReferenceResolver) -> str | None:
        relation = _ProjectionLookupSequence.from_statements(sequence, lookup_method_name=self.lookup_method_name, lookup_receiver_matches=lambda receiver: resolver.symbol_for_reference(receiver) == self.component.projection_root.symbol, behavior_method_names=frozenset(self.component.behavior_method_names))
        return None if relation is None else f"{' ' * relation.statements[0].col_offset}return {relation.direct_call_source}\n"
    @staticmethod
    def _offsets_within_any(offsets: tuple[int, int], spans: tuple[SourceTextSpan, ...]) -> bool:
        start_offset, end_offset = offsets
        return any((span.start_offset <= start_offset and end_offset <= span.end_offset for span in spans))

@dataclass(frozen=True, kw_only=True)
class TypedMirror(Descent):
    supported_execution: DeclaredNativeUseInvariants = codemod_payload_field(SinglePayloadRecordValueCodecABC(kind=SinglePayloadRecordValueCodecABCKind.PAYLOAD_RECORD_VALUE_CODEC, record_type=DeclaredNativeUseInvariants), default_factory=DeclaredNativeUseInvariants)
    def preflight_reports(self, context: CodemodSelectorContext) -> tuple[CodemodOperationPreflightReport, ...]:
        try: resolutions = self.required_reproof(lambda: self.source_derivation(context.execution_snapshot()).native_use_resolutions)
        except CodemodOperationPreflightError as error: return (error.report,)
        return tuple((resolution.preflight_report() for resolution in resolutions))
    def native_use_requirements(self, snapshot: CodemodSourceSnapshot) -> tuple[NativeUseRequirement, ...]: return self.source_derivation(snapshot).native_use_requirements
    def required_derivation(self, snapshot: CodemodSourceSnapshot) -> _TypeKeyedBehaviorSourceDerivation:
        derivation = self.source_derivation(snapshot)
        derivation.require_native_uses()
        return derivation
    def source_derivation(self, snapshot: CodemodSourceSnapshot) -> _TypeKeyedBehaviorSourceDerivation:
        _target_identifier, target, _node = self.target_node_from_context(snapshot)
        if not target.node_kind.is_class: raise ValueError('type-keyed behavior projection target must be a class')
        return _TypeKeyedBehaviorSourceDerivation.required(snapshot, snapshot.source_index.symbol_for_target(target), operation=self)
    def synthesis_proof(self, snapshot: CodemodSourceSnapshot) -> None: self.source_derivation(snapshot)
    def family_root(self, snapshot: CodemodSourceSnapshot) -> FamilyRoot: return FamilyRoot((root := self.required_derivation(snapshot).component.target_root).file_path, root.qualname)

    def claims(self, snapshot: CodemodSourceSnapshot) -> tuple[AuthorityClaim, ...]: return (AuthorityClaim(claimed_symbol=(root := self.family_root(snapshot)).qualname, authority_kind=SemanticAuthorityKind.CLASS_FAMILY, file_path=root.file_path, qualname=root.qualname),)
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]: return self.required_derivation(snapshot).source_edits()
