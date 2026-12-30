from __future__ import annotations
import ast
from metaclass_registry import MroDispatch, handles
import builtins
import copy
import io
import keyword as keyword_module
import re
import tokenize
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import cast
from nominal_refactor_advisor.ast_field_decoders import TYPE_PARAMETERS, capture_names, declared_annotations, end_line_numbers, kwarg_parameters, match_guards, match_patterns, optional_values, vararg_parameters, variadic_parameters
from nominal_refactor_advisor.ast_projection import CONDITIONAL_BRANCH_NODES, LOOP_CONTROL_BOUNDARY_NODES, LOOP_CONTROL_NODES, RECEIVER_EXPRESSION_NODES, SCOPE_DECLARATION_NODES, YIELD_EXPRESSION_NODES, ExpressionReference, ast_node_covers_line
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule, PythonSourcePathPolicy
from nominal_refactor_advisor.class_index import CompactIndexedClass, ModuleNominalBindingWitness
from nominal_refactor_advisor.class_mro import ClassMroAuthority, DeclarationMroType
from nominal_refactor_advisor.codemod_declaration_source import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import RequiredStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, PhysicalSourceEdit, SourceInsertion, SourceLineSpan, SourceSpanDeletion, SourceTextGeometry, SourceTextSpan, SourceTextSpanReplacement, source_token_delimiter_advance_enclosing_scan, source_token_delimiter_for_op, TokenDelimiterScanState
from nominal_refactor_advisor.codemod_spacing import SourceInsertionBoundary, SourceInsertionLayer
from nominal_refactor_advisor.declared_receivers import DeclaredClassObject, DeclaredInstance
from nominal_refactor_advisor.descriptor_algebra import AliasProperty, ConstantProperty
from nominal_refactor_advisor.dispatch_receiver import DispatchReceiver
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import FunctionDefinition, NestedScope, _SequenceDisplay, ast_within
from nominal_refactor_advisor.fresh_names import has_numbered_declaration_suffix, require_fresh_declaration_name
from nominal_refactor_advisor.lexical_bindings import LEXICAL_SCOPE_BINDING_AUTHORITY
from nominal_refactor_advisor.local_dataflow import FunctionNode, body_bound_names, escaping_local_stores, live_in_names, names_loaded_in, names_loaded_in_source, names_stored_in
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import InferredReceiverType, ProbeOwnerResolver
from nominal_refactor_advisor.refactor_concepts import TypeTestDispatchConcept
from nominal_refactor_advisor.refactors.answered_method import AnsweredMethod, closed_parameter_call_argument_spans
from nominal_refactor_advisor.refactors.class_overlap import is_typing_self_qualified_name, obsolete_import_edits
from nominal_refactor_advisor.refactors.finding_recipes import FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, PrewarmTypeCheckerMixin
from nominal_refactor_advisor.relocation_observations import CallParamChurchRole, ChurchDispatchRole, ChurchFamilySummary, NoOpChurchRole, ParametricReturnChurchRole, effective_method_statements
from nominal_refactor_advisor.semantic_match import as_ast, constant_str, decorator_leaf_name, has_future_annotations as _has_future_annotations, is_ast, is_classvar_annotation, is_dataclass_class, is_docstring_stmt as _is_docstring_stmt, is_load_context, name_id, single_assign_target, single_item
_RECEIVER_PARAM_NAMES = frozenset(('self', 'cls'))
from nominal_refactor_advisor.source_index import AstTargetNodeKind
from functools import partial

_SCOPE_STOP_NODES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_NON_NONE_BUILTIN_CALLS: frozenset[str] = frozenset({'tuple', 'list', 'set', 'frozenset', 'dict', 'str', 'int', 'float', 'bool', 'len', 'bytes', 'bytearray', 'repr', 'sum', 'abs', 'round', 'sorted', 'any', 'all', 'type', 'id', 'hash', 'ord', 'chr', 'hex', 'oct', 'bin'})
MAX_CYCLE_BREAKING_FORWARDED_GLOBALS = 2
MAX_DISPATCH_CAPTURED_ARGS = 5

def _transform_ast(node: ast.AST, transform: Callable[[ast.AST], ast.AST | None], *, stop_types: tuple[type[ast.AST], ...]=()) -> ast.AST:
    if stop_types and isinstance(node, stop_types):
        return node
    if (replaced := transform(node)) is not None:
        return replaced
    for field_name, val in ast.iter_fields(node):
        if isinstance(val, list):
            setattr(node, field_name, [_transform_ast(item, transform, stop_types=stop_types) if isinstance(item, ast.AST) else item for item in val])
        elif isinstance(val, ast.AST):
            setattr(node, field_name, _transform_ast(val, transform, stop_types=stop_types))
    return node

def _transform_stmts(statements: Sequence[ast.stmt], transform: Callable[[ast.AST], ast.AST | None], *, stop_types: tuple[type[ast.AST], ...]=()) -> tuple[ast.stmt, ...]:
    return tuple(cast(ast.stmt, _transform_ast(copy.deepcopy(stmt), transform, stop_types=stop_types)) for stmt in statements)

class DispatchKind(DispatchReceiver, ABC):
    @abstractmethod
    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        raise NotImplementedError
    @abstractmethod
    def require_inferred_compatible(self, answer: InferredReceiverType, spelled_subject: str) -> None:
        raise NotImplementedError
    @abstractmethod
    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        raise NotImplementedError
    @abstractmethod
    def in_place_override_decorators(self, function: FunctionNode, base_node: ast.ClassDef) -> tuple[str, ...] | None:
        raise NotImplementedError
    def direct_subject_symbol(self, resolver: AnsweredMethod, source_path: str, subject: ast.expr, parents: AstParentIndex) -> str | None:
        return None

@dataclass(frozen=True)
class InstanceDispatchKind(DispatchKind):
    receiver = 'self'
    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id='type')):
                return None
            case ast.Subscript(value=inner):
                return inner
        return annotation
    def require_inferred_compatible(self, answer: InferredReceiverType, spelled_subject: str) -> None:
        NeedsInput.fail_if(re.search('\\bNone\\b', answer.spelled) or not answer.instances, f'the type checker infers `{answer.spelled}` for `{spelled_subject}`, whose values are not all instances with methods: decode it into the family where it enters', NeededInput.SOURCE_CHANGE)
    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        return not decorators
    def in_place_override_decorators(self, function: FunctionNode, base_node: ast.ClassDef) -> tuple[str, ...] | None:
        if not function.decorator_list:
            return ()
        if len(function.decorator_list) == 1 and isinstance(function.decorator_list[0], ast.Name) and function.decorator_list[0].id == 'property':
            for stmt in ast_within(base_node.body, FunctionDefinition):
                for dec in stmt.decorator_list:
                    if isinstance(dec, ast.Attribute) and isinstance(dec.value, ast.Name) and dec.value.id == function.name and dec.attr in ('setter', 'deleter'):
                        return None
            return ('@property',)
        return None

@dataclass(frozen=True)
class ClassDispatchKind(DispatchKind):
    receiver = 'cls'
    decorators = ('@classmethod',)
    def unwrap_annotation(self, annotation: ast.expr) -> ast.expr | None:
        match annotation:
            case ast.Subscript(value=ast.Name(id='type'), slice=inner):
                return inner
        return None
    def require_inferred_compatible(self, answer: InferredReceiverType, spelled_subject: str) -> None:
        NeedsInput.fail_if(re.search('\\bNone\\b', answer.spelled) or answer.instances, f'the type checker infers `{answer.spelled}` for `{spelled_subject}`, which is not a class type (`type[Base]`)', NeededInput.SOURCE_CHANGE)
    def matches_method_decorators(self, decorators: Sequence[ast.expr]) -> bool:
        return len(decorators) == 1 and isinstance(decorators[0], ast.Name) and decorators[0].id == 'classmethod'
    def in_place_override_decorators(self, function: FunctionNode, base_node: ast.ClassDef) -> tuple[str, ...] | None:
        return self.decorators if self.matches_method_decorators(function.decorator_list) else None
    def direct_subject_symbol(self, resolver: AnsweredMethod, source_path: str, subject: ast.expr, parents: AstParentIndex) -> str | None:
        return resolver.class_symbol(source_path, subject, cast(dict[ast.AST, ast.AST], parents))

@dataclass(frozen=True)
class _StringTagArmKey:
    attr_name: str
    literals: tuple[str, ...]

class _StringTagArmKeyProjection(MroDispatch):
    @handles(object)
    @staticmethod
    def _untagged(_key: object) -> tuple[str, tuple[str, ...]] | None:
        return None
    @handles(_StringTagArmKey)
    @staticmethod
    def _tagged(key: _StringTagArmKey) -> tuple[str, tuple[str, ...]] | None:
        return (key.attr_name, key.literals)

def _encode_string_tag_arm_key(attr_name: str, literals: tuple[str, ...]) -> _StringTagArmKey:
    return _StringTagArmKey(attr_name, literals)

def _decode_string_tag_arm_key(arm_key: object) -> tuple[str, tuple[str, ...]] | None:
    return _StringTagArmKeyProjection.project(arm_key)

@dataclass(frozen=True)
class ParsedTypeTest:
    subject: ast.expr
    tested_exprs: tuple[ast.expr, ...]
    kind: DispatchKind
    negated: bool
    exact: bool
    test_node: ast.expr
    arm_key: object = None
    def arm(self, body, *, falls_through_to_default=False): return TypeTestArm(self.tested_exprs, body, self.exact, falls_through_to_default=falls_through_to_default, arm_key=self.arm_key)
    def tag_info(self) -> tuple[str, tuple[str, ...]] | None:
        return _decode_string_tag_arm_key(self.arm_key)
    def same_dispatch_family(self, other: ParsedTypeTest) -> bool:
        my_tag = self.tag_info()
        other_tag = other.tag_info()
        my_attr = my_tag[0] if my_tag else ''
        other_attr = other_tag[0] if other_tag else ''
        return self.kind.receiver == other.kind.receiver and my_attr == other_attr
    def matches_preferred_tested(self, preferred_tested_names: frozenset[str]) -> bool:
        if not preferred_tested_names or bool(self.tag_info()):
            return True
        return bool(_tested_leaf_names(self.tested_exprs) & preferred_tested_names)
    def upgraded_for_class_objects(self, class_object_names: frozenset[str]) -> ParsedTypeTest:
        if self.tag_info() and (subj_nm := name_id(self.subject)):
            if subj_nm in class_object_names:
                return replace(self, kind=ClassDispatchKind())
        return self

def _is_pure_subject(expr: ast.expr) -> bool:
    cur = expr
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name)

def _is_dispatchable_match_subject(expr: ast.expr) -> bool:
    return all(not isinstance(n, (ast.Yield, ast.YieldFrom, ast.NamedExpr, ast.Lambda)) for n in ast.walk(expr))

def _is_dispatchable_type_test_subject(expr: ast.expr) -> bool:
    return _is_pure_subject(expr) or (isinstance(expr, (ast.Attribute, ast.Call, ast.Subscript)) and _is_dispatchable_match_subject(expr))

def _looks_like_class_reference(expr: ast.expr) -> bool:
    match expr:
        case ast.Name(id=leaf) | ast.Attribute(attr=leaf):
            return bool((s := leaf.lstrip('_'))) and s[0].isupper()
    return False

def _unpack_exact_class_members(expr: ast.expr) -> tuple[ast.expr, ...] | None:
    match expr:
        case ast.Tuple(elts=items) | ast.Set(elts=items) | ast.List(elts=items):
            elts = items
        case ast.Call(func=ast.Name(id='frozenset' | 'set'), args=[ast.Tuple(elts=items) | ast.Set(elts=items) | ast.List(elts=items)], keywords=[]):
            elts = items
        case _:
            return None
    return tuple(elts) if elts and all(_looks_like_class_reference(i) for i in elts) else None

_CAMEL_TAG_BOUNDARY_RE = re.compile('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_COLLECTION_WRAPPER_NAMES = frozenset(('set', 'frozenset', 'tuple', 'list'))
_SET_WRAPPER_NAMES = frozenset(('set', 'frozenset'))
_TYPE_TEST_CALL_NAMES = frozenset(('isinstance', 'issubclass'))

def _unpack_class_probe(expr: ast.expr) -> ast.expr | None:
    if (call := as_ast(expr, ast.Call)) and name_id(call.func) == 'type':
        arg0 = single_item(call.args) if not call.keywords else None
        return arg0 if (arg0 and _is_dispatchable_type_test_subject(arg0)) else None
    if (attr := as_ast(expr, ast.Attribute)) and attr.attr == '__class__':
        return attr.value if _is_dispatchable_type_test_subject(attr.value) else None
    return None

def _unpack_family_members_target(expr: ast.expr) -> ast.expr | None:
    inner = expr
    if (wrap := as_ast(expr, ast.Call)) and name_id(wrap.func) in _COLLECTION_WRAPPER_NAMES:
        if not wrap.keywords and (warg := single_item(wrap.args)):
            inner = warg
    if not (mcall := as_ast(inner, ast.Call)) or mcall.keywords:
        return None
    if not (mattr := as_ast(mcall.func, ast.Attribute)) or mattr.attr != 'members_with':
        return None
    if not (marg := single_item(mcall.args)) or not _looks_like_class_reference(mattr.value):
        return None
    return mattr.value if ast.dump(mattr.value) == ast.dump(marg) else None

def _unpack_tag_subject_and_attr(expr: ast.expr) -> tuple[ast.expr, str] | None:
    inner = expr
    if (scall := as_ast(expr, ast.Call)) and name_id(scall.func) == 'str':
        if not scall.keywords and (sarg := single_item(scall.args)):
            inner = sarg
    if not (attr := as_ast(inner, ast.Attribute)) or attr.attr.startswith('__'):
        return None
    return (attr.value, attr.attr) if _is_dispatchable_type_test_subject(attr.value) else None

def _extract_collection_elements(expr: ast.expr) -> list[ast.expr] | None:
    if (tup := as_ast(expr, ast.Tuple)):
        return list(tup.elts)
    if (lst := as_ast(expr, ast.List)):
        return list(lst.elts)
    if (st := as_ast(expr, ast.Set)):
        return list(st.elts)
    if (call := as_ast(expr, ast.Call)) and name_id(call.func) in _SET_WRAPPER_NAMES:
        if not call.keywords and (arg0 := single_item(call.args)):
            return _extract_collection_elements(arg0)
    return None

def _unpack_string_tag_literals(op: ast.cmpop, comparator: ast.expr) -> tuple[tuple[str, ...], bool] | None:
    if is_ast(op, ast.Eq) or is_ast(op, ast.NotEq):
        lit = constant_str(comparator)
        return ((lit,), is_ast(op, ast.NotEq)) if lit else None
    if not (is_ast(op, ast.In) or is_ast(op, ast.NotIn)):
        return None
    items = _extract_collection_elements(comparator)
    if not items:
        return None
    lits: list[str] = []
    for item in items:
        s = constant_str(item)
        if not s:
            return None
        if s not in lits:
            lits.append(s)
    return (tuple(lits), is_ast(op, ast.NotIn))

def _unpack_type_targets(expr: ast.expr) -> tuple[ast.expr, ...] | None:
    if (tup := as_ast(expr, ast.Tuple)):
        return tuple(tup.elts) if tup.elts else None
    if (bop := as_ast(expr, ast.BinOp)) and is_ast(bop.op, ast.BitOr):
        l, r = (_unpack_type_targets(bop.left), _unpack_type_targets(bop.right))
        return (*l, *r) if (l and r) else None
    if is_ast(expr, ast.Name) or is_ast(expr, ast.Attribute):
        return (expr,)
    return None

def _is_negated_cmp(op: ast.cmpop) -> bool:
    if is_ast(op, ast.IsNot) or is_ast(op, ast.NotIn):
        return True
    return is_ast(op, ast.NotEq)

def _parse_call_type_test(call: ast.Call, negated: bool, outer_expr: ast.expr) -> ParsedTypeTest | None:
    if call.keywords or len(call.args) != 2:
        return None
    fn = name_id(call.func)
    if fn not in _TYPE_TEST_CALL_NAMES:
        return None
    arg0, target = (call.args[0], call.args[1])
    if fn == 'issubclass' and (probed := _unpack_class_probe(arg0)):
        targets = _unpack_type_targets(target)
        return ParsedTypeTest(probed, targets, InstanceDispatchKind(), negated, False, outer_expr) if targets else None
    if not _is_dispatchable_type_test_subject(arg0):
        return None
    targets = _unpack_type_targets(target)
    if not targets:
        return None
    kind: DispatchKind = ClassDispatchKind() if fn == 'issubclass' else InstanceDispatchKind()
    return ParsedTypeTest(arg0, targets, kind, negated, False, outer_expr)

def _parse_compare_type_test(cmp_node: ast.Compare, negated: bool, outer_expr: ast.expr) -> ParsedTypeTest | None:
    op = single_item(cmp_node.ops)
    comp = single_item(cmp_node.comparators)
    if not op or not comp:
        return None
    lhs = cmp_node.left
    is_id_cmp = is_ast(op, ast.Is) or is_ast(op, ast.IsNot)
    is_mem_cmp = is_ast(op, ast.In) or is_ast(op, ast.NotIn)
    if (probed := _unpack_class_probe(lhs)):
        if is_id_cmp and _looks_like_class_reference(comp):
            return ParsedTypeTest(probed, (comp,), InstanceDispatchKind(), negated ^ _is_negated_cmp(op), True, outer_expr)
        if is_mem_cmp:
            if (targets := _unpack_exact_class_members(comp)):
                return ParsedTypeTest(probed, targets, InstanceDispatchKind(), negated ^ _is_negated_cmp(op), True, outer_expr)
            if (family_base := _unpack_family_members_target(comp)):
                return ParsedTypeTest(probed, (family_base,), InstanceDispatchKind(), negated ^ _is_negated_cmp(op), False, outer_expr)
        return None
    if is_id_cmp and _is_dispatchable_type_test_subject(lhs):
        if _looks_like_class_reference(comp):
            return ParsedTypeTest(lhs, (comp,), ClassDispatchKind(), negated ^ _is_negated_cmp(op), True, outer_expr)
    if is_mem_cmp and _is_dispatchable_type_test_subject(lhs):
        if (targets := _unpack_exact_class_members(comp)):
            return ParsedTypeTest(lhs, targets, ClassDispatchKind(), negated ^ _is_negated_cmp(op), True, outer_expr)
    if (tag_subj := _unpack_tag_subject_and_attr(lhs)) and (tag_lits := _unpack_string_tag_literals(op, comp)):
        subj, attr_name = tag_subj
        lits, op_neg = tag_lits
        return ParsedTypeTest(subj, (), InstanceDispatchKind(), negated ^ op_neg, False, outer_expr, arm_key=_encode_string_tag_arm_key(attr_name, lits))
    return None

def _parse_boolop_type_test(bnode: ast.BoolOp, negated: bool, outer_expr: ast.expr) -> ParsedTypeTest | None:
    is_or = is_ast(bnode.op, ast.Or)
    is_and = is_ast(bnode.op, ast.And)
    if len(bnode.values) < 2 or not (is_or or is_and):
        return None
    parts: list[ParsedTypeTest] = []
    for value in bnode.values:
        part = _parse_type_test(value)
        if not part or part.negated != is_and:
            return None
        parts.append(part)
    first = parts[0]
    first_dump = ast.dump(first.subject)
    for p in parts[1:]:
        if not p.same_dispatch_family(first) or ast.dump(p.subject) != first_dump:
            return None
    if (first_tag := first.tag_info()):
        acc_lits = list(first_tag[1])
        for p in parts[1:]:
            ptag = p.tag_info()
            for lit in (ptag[1] if ptag else ()):
                if lit not in acc_lits:
                    acc_lits.append(lit)
        return ParsedTypeTest(first.subject, (), first.kind, negated ^ is_and, False, outer_expr, arm_key=_encode_string_tag_arm_key(first_tag[0], tuple(acc_lits)))
    if any((p.exact != first.exact for p in parts[1:])):
        return None
    return ParsedTypeTest(first.subject, tuple((t for p in parts for t in p.tested_exprs)), first.kind, negated ^ is_and, first.exact, outer_expr)

def _parse_type_test(expr: ast.expr) -> ParsedTypeTest | None:
    negated, inner = (False, expr)
    if (un := as_ast(expr, ast.UnaryOp)) and is_ast(un.op, ast.Not):
        negated, inner = (True, un.operand)
    if (call := as_ast(inner, ast.Call)):
        return _parse_call_type_test(call, negated, expr)
    if (cmp_node := as_ast(inner, ast.Compare)):
        return _parse_compare_type_test(cmp_node, negated, expr)
    if (bnode := as_ast(inner, ast.BoolOp)):
        return _parse_boolop_type_test(bnode, negated, expr)
    return None

def _tested_leaf_names(tested_exprs: Sequence[ast.expr]) -> frozenset[str]:
    names: set[str] = set()
    for e in tested_exprs:
        if (nm := name_id(e)):
            names.add(nm)
        elif (attr := as_ast(e, ast.Attribute)):
            names.add(attr.attr)
    return frozenset(names)

@dataclass(frozen=True)
class TypeTestArm:
    tested_exprs: tuple[ast.expr, ...]
    body: tuple[ast.stmt, ...]
    exact: bool
    alias: str | None = None
    embeds_default: bool = False
    falls_through_to_default: bool = False
    arm_key: object = None
    def is_exact_base_arm(self): return self.exact and (not self.falls_through_to_default) and (not self.embeds_default)
    def is_plain_tautological_arm(self): return not (self.exact or self.embeds_default or self.falls_through_to_default) and self.alias is None and (len(self.tested_exprs) == 1)

class PushableCallSiteMixin(ABC):
    is_whole_function: bool
    @abstractmethod
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        raise NotImplementedError
    @abstractmethod
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        raise NotImplementedError
    @abstractmethod
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        raise NotImplementedError
    checks_local_store_escapes = ConstantProperty[bool](False)
    propagates_function_return_type = AliasProperty[bool]('is_whole_function')
    is_void_method = ConstantProperty[bool](False)
    @property
    def reassigned_targets(self) -> frozenset[str]:
        return frozenset()

class ElifSiteMixin:
    inner: PushableCallSiteMixin
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return self.inner.replaced_offsets(geometry)
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        body_indent = f'{line_indent}    '
        return f'else:\n{body_indent}{self.inner.render_call_replacement(call_expr, body_indent)}'
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.inner.replaced_ast_nodes()
    checks_local_store_escapes = AliasProperty[bool]('inner.checks_local_store_escapes')
    propagates_function_return_type = AliasProperty[bool]('inner.propagates_function_return_type')
    is_void_method = AliasProperty[bool]('inner.is_void_method')
    reassigned_targets = AliasProperty[frozenset[str]]('inner.reassigned_targets')

class InlineCallReplacementMixin:
    def render_call_replacement(self, call_expr, line_indent=''): return call_expr
class VoidSiteMixin:
    propagates_function_return_type = ConstantProperty[bool](False)
    is_void_method = ConstantProperty[bool](True)
class VoidStatementSiteMixin(VoidSiteMixin, InlineCallReplacementMixin):
    @property
    def checks_local_store_escapes(self): return not self.is_whole_function
class LocalEscapeCheckedNonPropagatingSiteMixin:
    propagates_function_return_type = ConstantProperty[bool](False)
    checks_local_store_escapes = ConstantProperty[bool](True)
class ReturningCallSiteMixin:
    propagates_function_return_type = ConstantProperty[bool](True)
    def render_call_replacement(self, call_expr, line_indent=''): return f'return {call_expr}'

@dataclass(frozen=True)
class StatementSpanSiteMixin:
    replaced_nodes: tuple[ast.stmt, ...]
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return (geometry.required_node_offsets(self.replaced_nodes[0])[0], geometry.required_node_offsets(self.replaced_nodes[-1])[1])
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return self.replaced_nodes

def _render_indented_statements(statements: Sequence[ast.stmt], body_indent: str) -> list[str]:
    return [f'{body_indent}{raw}' if raw else '' for stmt in statements for raw in ast.unparse(ast.fix_missing_locations(stmt)).splitlines()]

class NodeOffsetsMixin:
    node: ast.expr
    def replaced_offsets(self, geometry): return geometry.required_node_offsets(self.node)
@dataclass(frozen=True)
class PrefixGuardedTernarySiteMixin:
    guard_expr: ast.expr
    short_circuit_expr: ast.expr
class PrefixGuardedAndTernaryRenderMixin(PrefixGuardedTernarySiteMixin):
    guard_expr: ast.expr
    short_circuit_expr: ast.expr
    def render_call_replacement(self, call_expr, line_indent=''): return f'{call_expr} if {ast.unparse(self.guard_expr)} else {ast.unparse(self.short_circuit_expr)}'
class PrefixGuardedOrTernaryRenderMixin(PrefixGuardedTernarySiteMixin):
    guard_expr: ast.expr
    short_circuit_expr: ast.expr
    def render_call_replacement(self, call_expr, line_indent=''): return f'{ast.unparse(self.short_circuit_expr)} if {ast.unparse(self.guard_expr)} else {call_expr}'
@dataclass(frozen=True)
class PrefixGuardedAndStatementSiteMixin:
    guard_expr: ast.expr
    def render_call_replacement(self, call_expr, line_indent=''): return f'if {ast.unparse(self.guard_expr)}:\n{line_indent}    {call_expr}'
@dataclass(frozen=True)
class PrefixGuardedAndReturningSiteMixin:
    propagates_function_return_type = ConstantProperty[bool](True)
    guard_expr: ast.expr
    fallback_return: ast.Return
    def render_call_replacement(self, call_expr, line_indent=''): return f'if {ast.unparse(self.guard_expr)}:\n{line_indent}    return {call_expr}\n{line_indent}{ast.unparse(self.fallback_return)}'
@dataclass(frozen=True)
class PrefixGuardedOrSiteMixin:
    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]
    returns_value: bool
    @property
    def checks_local_store_escapes(self): return not self.returns_value
    propagates_function_return_type = AliasProperty[bool]('returns_value')
    @property
    def is_void_method(self): return not self.returns_value
    def render_call_replacement(self, call_expr, line_indent=''): return '\n'.join((f'if {ast.unparse(self.guard_expr)}:', *_render_indented_statements(self.guard_body, f'{line_indent}    '), f'{line_indent}return {call_expr}' if self.returns_value else f'{line_indent}{call_expr}'))

class OrElseGuardedRenderMixin:
    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        body_indent = f'{line_indent}    '
        return '\n'.join((f'if {ast.unparse(self.guard_expr)}:', *_render_indented_statements(self.guard_body, body_indent), f'{line_indent}else:', f'{body_indent}{call_expr}'))

@dataclass(frozen=True)
class DispatchSite(InlineCallReplacementMixin, PushableCallSiteMixin):
    subject: ast.expr
    kind: DispatchKind
    arms: tuple[TypeTestArm, ...]
    default_body: tuple[ast.stmt, ...]
    is_whole_function: bool
    test_nodes: tuple[ast.AST, ...]
    def render_in_place_default(self, default_body: tuple[ast.stmt, ...], line_indent: str='') -> str | None:
        return None
    def replaced_ast_nodes(self) -> tuple[ast.AST, ...]:
        return ()
    def tested_expr_nodes(self) -> tuple[ast.AST, ...]:
        return tuple(expr for arm in self.arms for expr in arm.tested_exprs)
    is_yielding = ConstantProperty[bool](False)
    def with_yielding_arms(self, arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...]) -> DispatchSite | None:
        return None
    returns_constant_bool = ConstantProperty[bool](False)
    def trailing_return_merge_parts(self, subject_dump: str, kind: DispatchKind) -> tuple[tuple[TypeTestArm, ...], tuple[ast.stmt, ...], tuple[ast.AST, ...]] | None:
        return (self.arms, self.default_body, self.test_nodes) if ast.dump(self.subject) == subject_dump and type(self.kind) is type(kind) else None
    def has_single_evaluation_subject(self) -> bool:
        return _is_pure_subject(self.subject) or not _expr_occurs_in_nodes(ast.dump(self.subject), [s for b in (*(a.body for a in self.arms), self.default_body) for s in b])
    @abstractmethod
    def tautological_unwrap_edit(self, geometry: SourceTextGeometry) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        raise NotImplementedError
    def with_tautological_conjunction(self) -> DispatchSite:
        return self
    extra_conjunctive_tested_exprs = ConstantProperty(())
    def with_assigning_targets(self, target_names: tuple[str, ...], arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...], *, reassigned_targets: frozenset[str]=frozenset()) -> DispatchSite | None:
        return None
    def with_prepended_replaced_node(self, node: ast.stmt, is_whole_function: bool) -> DispatchSite:
        return self
    def with_unwrapped_arm_bodies(self, arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...]) -> DispatchSite:
        return replace(self, arms=arms, default_body=default_body)

class _GuardedNoTautologicalUnwrap:
    def tautological_unwrap_edit(self, geometry): return None


@dataclass(frozen=True)
class TernaryDispatchSite(NodeOffsetsMixin, DispatchSite):
    node: ast.IfExp
    def tautological_unwrap_edit(self, geometry: SourceTextGeometry) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1 or (seg := geometry.segment_for_node(self.node.orelse if isinstance(self.node.test, ast.UnaryOp) and isinstance(self.node.test.op, ast.Not) else self.node.body)) is None:
            return None
        start, end = geometry.required_node_offsets(self.node)
        return None if SourceTextSpan(start, end).contains_comment(geometry.source) else (start, end, seg, (self.node,))

    def render_in_place_default(self, default_body: tuple[ast.stmt, ...], line_indent: str='') -> str | None:
        return next(
            (
                ast.unparse(ast.fix_missing_locations(optional_value))
                for optional_value in (
                    optional_values(default_body[0])
                    if len(default_body) == 1
                    and isinstance(default_body[0], ast.Return)
                    else ()
                )
            ),
            None,
        )

@dataclass(frozen=True)
class PrefixGuardedAndTernaryDispatchSite(
    PrefixGuardedAndTernaryRenderMixin,
    _GuardedNoTautologicalUnwrap,
    TernaryDispatchSite,
):
    def trailing_return_merge_parts(self, subject_dump, kind): return None
@dataclass(frozen=True)
class PrefixGuardedOrTernaryDispatchSite(
    PrefixGuardedOrTernaryRenderMixin,
    _GuardedNoTautologicalUnwrap,
    TernaryDispatchSite,
):
    def trailing_return_merge_parts(self, subject_dump, kind): return None

@dataclass(frozen=True)
class BooleanPredicateDispatchSite(DispatchSite):
    predicate_expr: ast.expr
    conjunctive_tested_exprs: tuple[ast.expr, ...] = field(default=(), kw_only=True)
    extra_conjunctive_tested_exprs = AliasProperty[tuple[ast.expr, ...]]('conjunctive_tested_exprs')
    @property
    def constant_tautological_obsolete_nodes(self) -> tuple[ast.AST, ...]:
        return (self.predicate_expr,)
    def with_tautological_conjunction(self) -> DispatchSite:
        if len(self.arms) != 1 or not self.arms[0].is_plain_tautological_arm() or not isinstance(self.predicate_expr, ast.BoolOp) or not isinstance(self.predicate_expr.op, ast.And) or len(self.test_nodes) != 1 or self.predicate_expr.values[0] is not self.test_nodes[0] or (fp := _parse_type_test(self.predicate_expr.values[0])) is None or fp.negated or fp.exact:
            return self
        subject_dump = ast.dump(self.subject)
        extra_tested: list[ast.expr] = []
        collected_nodes: list[ast.AST] = [self.test_nodes[0]]
        for value in self.predicate_expr.values[1:]:
            if (cand := _parse_type_test(value)) is None or cand.negated or cand.exact or len(cand.tested_exprs) != 1 or cand.kind != self.kind or ast.dump(cand.subject) != subject_dump:
                break
            extra_tested.append(cand.tested_exprs[0])
            collected_nodes.append(cand.test_node)
        if not extra_tested:
            return self
        rest = self.predicate_expr.values[1 + len(extra_tested):]
        ret_val: ast.expr = ast.Constant(value=True) if not rest else rest[0] if len(rest) == 1 else ast.BoolOp(op=ast.And(), values=rest)
        return BooleanPredicateDispatchSite(subject=self.subject, kind=self.kind, arms=(TypeTestArm(self.arms[0].tested_exprs, (ast.Return(value=ret_val),), self.arms[0].exact),), default_body=self.default_body, is_whole_function=self.is_whole_function, test_nodes=tuple(collected_nodes), predicate_expr=self.predicate_expr, conjunctive_tested_exprs=tuple(extra_tested))
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        return geometry.required_node_offsets(self.predicate_expr)
    @property
    def returns_constant_bool(self) -> bool:
        return all(len(b) == 1 and isinstance(b[0], ast.Return) and isinstance(b[0].value, ast.Constant) and isinstance(b[0].value.value, bool) for b in (*(a.body for a in self.arms), self.default_body))
    def tautological_unwrap_edit(self, geometry: SourceTextGeometry) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1 or len((arm_body := self.arms[0].body)) != 1:
            return None
        if not isinstance(arm_body[0], ast.Return) or not (opt_vals := optional_values(arm_body[0])):
            return None
        start, end = self.replaced_offsets(geometry)
        if SourceTextSpan(start, end).contains_comment(geometry.source):
            return None
        match (value := opt_vals[0]):
            case ast.Constant(value=bool() as flag):
                return (start, end, repr(flag), self.constant_tautological_obsolete_nodes)
            case ast.BoolOp(values=[first_val, *_, last_val]):
                return (start, end, geometry.source[geometry.required_node_offsets(first_val)[0]:geometry.required_node_offsets(last_val)[1]], self.test_nodes)
            case _:
                return None if (seg := geometry.segment_for_node(value)) is None else (start, end, seg, self.test_nodes)

    def render_in_place_default(self, default_body: tuple[ast.stmt, ...], line_indent: str='') -> str | None:
        return next(
            (
                ast.unparse(ast.fix_missing_locations(optional_value))
                for optional_value in (
                    optional_values(default_body[0])
                    if len(default_body) == 1
                    and isinstance(default_body[0], ast.Return)
                    else ()
                )
            ),
            None,
        )

@dataclass(frozen=True)
class BoolOpSuffixDispatchSite(BooleanPredicateDispatchSite):
    end_expr: ast.expr
    constant_tautological_obsolete_nodes = AliasProperty[tuple[ast.AST, ...]]('test_nodes')
    def with_tautological_conjunction(self) -> DispatchSite:
        return self
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        start = geometry.required_node_offsets(self.predicate_expr)[0]
        end = geometry.required_node_offsets(self.end_expr)[1]
        tail, rel_end = geometry.source[start:], end - start
        line_offsets = [0]
        for line in tail.splitlines(keepends=True):
            line_offsets.append(line_offsets[-1] + len(line))
        scan_state = TokenDelimiterScanState()
        for tok in tokenize.generate_tokens(io.StringIO(tail).readline):
            tok_end = line_offsets[tok.end[0] - 1] + tok.end[1]
            if (delim := source_token_delimiter_for_op(tok)) is not None:
                if source_token_delimiter_advance_enclosing_scan(delim, scan_state, tok_end, rel_end):
                    return (start, start + tok_end)
                if scan_state.stopped:
                    break
            if tok_end >= rel_end and scan_state.depth == 0:
                break
        return (start, end)

    def trailing_return_merge_parts(self, subject_dump, kind): return None

@dataclass(frozen=True)
class ElifDispatchSite(ElifSiteMixin, _GuardedNoTautologicalUnwrap, DispatchSite):
    inner: DispatchSite
    def render_in_place_default(self, default_body: tuple[ast.stmt, ...], line_indent: str='') -> str | None:
        body_indent = f'{line_indent}    '
        return None if (r := self.inner.render_in_place_default(default_body, body_indent)) is None else f'else:\n{body_indent}{r}'
    def has_single_evaluation_subject(self) -> bool:
        return self.inner.has_single_evaluation_subject()
    returns_constant_bool = AliasProperty[bool]('inner.returns_constant_bool')
    @classmethod
    def wrapping(cls, inner: DispatchSite) -> ElifDispatchSite:
        return cls(subject=inner.subject, kind=inner.kind, arms=inner.arms, default_body=inner.default_body, is_whole_function=False, test_nodes=inner.test_nodes, inner=inner)
    def with_assigning_targets(self, target_names: tuple[str, ...], arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...], *, reassigned_targets: frozenset[str]=frozenset()) -> DispatchSite | None:
        return None if (p := self.inner.with_assigning_targets(target_names, arms, default_body, reassigned_targets=reassigned_targets)) is None else type(self).wrapping(p)

@dataclass(frozen=True)
class _StatementSpanDispatchSite(StatementSpanSiteMixin, DispatchSite):
    def with_prepended_replaced_node(self, node: ast.stmt, is_whole_function: bool) -> DispatchSite: return replace(self, replaced_nodes=(node, *self.replaced_nodes), is_whole_function=is_whole_function)
    def tautological_unwrap_edit(self, geometry: SourceTextGeometry) -> tuple[int, int, str, tuple[ast.AST, ...]] | None:
        if len(self.arms) != 1 or not self.replaced_nodes or not isinstance((first_stmt := self.replaced_nodes[0]), ast.If) or not (arm_body := self.arms[0].body):
            return None
        is_negated = isinstance(first_stmt.test, ast.UnaryOp) and isinstance(first_stmt.test.op, ast.Not)
        if is_negated and not first_stmt.orelse and len(self.replaced_nodes) == 1 + len(arm_body):
            g_start = geometry.source.rfind('\n', 0, geometry.required_node_offsets(first_stmt)[0]) + 1
            n_start = geometry.source.rfind('\n', 0, geometry.required_node_offsets(self.replaced_nodes[1])[0]) + 1
            return None if g_start >= n_start or SourceTextSpan(g_start, n_start).contains_comment(geometry.source) else (g_start, n_start, '', (first_stmt,))
        if not is_negated and len(self.replaced_nodes) == 1 and len(first_stmt.body) == len(arm_body):
            start, end = geometry.required_node_offsets(first_stmt)
            line_indent = geometry.source[geometry.source.rfind('\n', 0, start) + 1:start]
            if SourceTextSpan(start, end).contains_comment(geometry.source) or (line_indent and not line_indent.isspace()):
                return None
            return None if (rendered := self.render_in_place_default(tuple(first_stmt.body), line_indent)) is None else (start, end, rendered, (first_stmt,))
        return None
    def render_in_place_default(self, default_body: tuple[ast.stmt, ...], line_indent: str='') -> str | None:
        if not (lines := _render_indented_statements(default_body, line_indent)):
            return None
        return '\n'.join((lines[0][len(line_indent):] if lines[0].startswith(line_indent) else lines[0], *lines[1:]))

@dataclass(frozen=True)
class StatementDispatchSite(VoidStatementSiteMixin, _StatementSpanDispatchSite):
    def with_assigning_targets(self, target_names, arms, default_body, *, reassigned_targets=frozenset()): return AssigningStatementDispatchSite(subject=self.subject, kind=self.kind, arms=arms, default_body=default_body, is_whole_function=False, test_nodes=self.test_nodes, replaced_nodes=self.replaced_nodes, target_names=target_names, _reassigned_targets=reassigned_targets)
    def with_yielding_arms(self, arms, default_body): return YieldingStatementDispatchSite(subject=self.subject, kind=self.kind, arms=arms, default_body=default_body, is_whole_function=self.is_whole_function, test_nodes=self.test_nodes, replaced_nodes=self.replaced_nodes)
@dataclass(frozen=True)
class YieldingStatementDispatchSite(_StatementSpanDispatchSite):
    is_yielding = ConstantProperty[bool](True)
    def render_call_replacement(self, call_expr, line_indent=''): return f'yield from {call_expr}'
class CompOffsetsMixin:
    comp: ast.GeneratorExp | ast.ListComp | ast.SetComp
    def replaced_offsets(self, geometry): return geometry.required_node_offsets(self.comp)

class GeneratorComprehensionRenderMixin(CompOffsetsMixin):
    comp: ast.GeneratorExp
    remaining_last_ifs: tuple[ast.expr, ...]
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        new_comp = copy.deepcopy(self.comp)
        new_comp.elt = ast.parse(call_expr, mode='eval').body
        new_comp.generators[-1].ifs = [copy.deepcopy(e) for e in self.remaining_last_ifs]
        return ast.unparse(ast.fix_missing_locations(new_comp))

class ComprehensionFlatteningRenderMixin(CompOffsetsMixin):
    remaining_last_ifs: tuple[ast.expr, ...]
    trailing_ifs: tuple[ast.expr, ...]
    item_name: str
    def render_call_replacement(self, call_expr: str, line_indent: str='') -> str:
        new_comp = copy.deepcopy(self.comp)
        new_comp.elt = ast.Name(id=self.item_name, ctx=ast.Load())
        new_comp.generators[-1].ifs = [copy.deepcopy(e) for e in self.remaining_last_ifs]
        new_comp.generators.append(ast.comprehension(target=ast.Name(id=self.item_name, ctx=ast.Store()), iter=ast.parse(call_expr, mode='eval').body, ifs=[copy.deepcopy(e) for e in self.trailing_ifs], is_async=0))
        return ast.unparse(ast.fix_missing_locations(new_comp))

@dataclass(frozen=True)
class AnalysisDispatchSiteAdapter(_GuardedNoTautologicalUnwrap, DispatchSite):
    reassigned_targets = AliasProperty[frozenset[str]]('_reassigned_targets')
    _reassigned_targets: frozenset[str] = frozenset()
    _is_yielding: bool = False
    is_yielding = AliasProperty[bool]('_is_yielding')
    def replaced_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int]:
        raise NotImplementedError

@dataclass(frozen=True)
class AssigningCallSiteMixin:
    reassigned_targets = AliasProperty[frozenset[str]]('_reassigned_targets')
    target_names: tuple[str, ...]
    _reassigned_targets: frozenset[str] = frozenset()
    def render_call_replacement(self, call_expr, line_indent=''): return f"{', '.join(self.target_names)} = {call_expr}"
@dataclass(frozen=True)
class PrefixGuardedAndAssigningRenderMixin(AssigningCallSiteMixin):
    guard_expr: ast.expr = ast.Constant(value=True)
    def render_call_replacement(self, call_expr, line_indent=''): return f"if {ast.unparse(self.guard_expr)}:\n{line_indent}    {', '.join(self.target_names)} = {call_expr}"
@dataclass(frozen=True)
class AssigningStatementDispatchSite(AssigningCallSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite): pass
@dataclass(frozen=True)
class PrefixGuardedAndAssigningDispatchSite(PrefixGuardedAndAssigningRenderMixin, AssigningStatementDispatchSite): pass
@dataclass(frozen=True)
class ReturningStatementDispatchSite(ReturningCallSiteMixin, _StatementSpanDispatchSite): pass
@dataclass(frozen=True)
class PrefixGuardedStatementDispatchSite(PrefixGuardedAndStatementSiteMixin, VoidStatementSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite):
    def with_assigning_targets(self, target_names, arms, default_body, *, reassigned_targets=frozenset()): return PrefixGuardedAndAssigningDispatchSite(subject=self.subject, kind=self.kind, arms=arms, default_body=default_body, is_whole_function=False, test_nodes=self.test_nodes, replaced_nodes=self.replaced_nodes, target_names=target_names, _reassigned_targets=reassigned_targets, guard_expr=self.guard_expr)
@dataclass(frozen=True)
class PrefixGuardedAndReturningDispatchSite(PrefixGuardedAndReturningSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite): pass
@dataclass(frozen=True)
class PrefixGuardedOrDispatchSite(PrefixGuardedOrSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite): pass
@dataclass(frozen=True)
class OrElseGuardedStatementDispatchSite(OrElseGuardedRenderMixin, VoidStatementSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite):
    guard_expr: ast.expr
    guard_body: tuple[ast.stmt, ...]
@dataclass(frozen=True)
class LoopBoolReturnDispatchSite(LocalEscapeCheckedNonPropagatingSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite):
    return_expr: ast.expr = field(default_factory=lambda: ast.Constant(value=True))
    returns_constant_bool = ConstantProperty[bool](True)
    def render_call_replacement(self, call_expr, line_indent=''): return f'if {call_expr}:\n{line_indent}    return {ast.unparse(self.return_expr)}'
@dataclass(frozen=True)
class LoopNonNoneReturnDispatchSite(LocalEscapeCheckedNonPropagatingSiteMixin, _GuardedNoTautologicalUnwrap, _StatementSpanDispatchSite):
    result_binding: str = '_found'
    def render_call_replacement(self, call_expr, line_indent=''): return f'if ({self.result_binding} := {call_expr}) is not None:\n{line_indent}    return {self.result_binding}'

def _subject_root_name(expr: ast.expr) -> str | None:
    cur = expr
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return cur.id if isinstance(cur, ast.Name) else None

def _is_pure_independent_guard(expr: ast.expr, subject: ast.expr) -> bool:
    if (root_name := _subject_root_name(subject)) is None:
        return False
    match expr:
        case ast.Constant():
            return True
        case ast.Name(id=name):
            return name != root_name
        case ast.Attribute(value=value):
            return (isinstance(subject, ast.Attribute) and expr.attr != subject.attr and ast.dump(expr.value) == ast.dump(subject.value)) or _is_pure_independent_guard(value, subject)
        case ast.UnaryOp(op=ast.Not(), operand=op):
            return _is_pure_independent_guard(op, subject)
        case ast.BoolOp(values=values):
            return all(_is_pure_independent_guard(v, subject) for v in values)
        case ast.Compare(left=left, comparators=comps):
            return _is_pure_independent_guard(left, subject) and all(_is_pure_independent_guard(c, subject) for c in comps)
    return False

def _is_trivial_pure_return_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Name() | ast.Dict(keys=[]):
            return True
        case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
            return all(_is_trivial_pure_return_expr(e) for e in elts)
    return False

def _trivial_pure_return(statements: Sequence[ast.stmt]) -> ast.Return | None:
    if len(statements) == 1 and isinstance((ret := statements[0]), ast.Return) and all(_is_trivial_pure_return_expr(v) for v in optional_values(ret)):
        return ret
    return None

def _expr_loads_name(node: ast.AST, name: str) -> bool:
    return any(isinstance(c, ast.Name) and isinstance(c.ctx, ast.Load) and c.id == name for c in ast.walk(node))

def _assign_targets_name(targets: Sequence[ast.expr], name: str) -> bool:
    return any(isinstance(c, ast.Name) and isinstance(c.ctx, ast.Store) and c.id == name for t in targets for c in ast.walk(t))

def _definitely_assigns_in_block(stmts: Sequence[ast.stmt], name: str) -> bool:
    for stmt in stmts:
        match stmt:
            case ast.Assign(targets=targets) if _assign_targets_name(targets, name):
                return True
            case ast.AnnAssign(target=ast.Name(id=tn)) if tn == name and bool(optional_values(stmt)):
                return True
            case ast.If(body=b, orelse=o) if o and (_definitely_assigns_in_block(b, name) or _always_terminates(b)) and (_definitely_assigns_in_block(o, name) or _always_terminates(o)):
                return True
    return False

def _reads_before_assign_in_block(stmts: Sequence[ast.stmt], name: str) -> bool:
    for stmt in stmts:
        match stmt:
            case ast.Assign(targets=targets, value=val):
                if _expr_loads_name(val, name):
                    return True
                if _assign_targets_name(targets, name):
                    return False
            case ast.AnnAssign(target=ast.Name(id=tn)):
                for val in optional_values(stmt):
                    if _expr_loads_name(val, name):
                        return True
                    if tn == name:
                        return False
            case ast.AugAssign(target=ast.Name(id=tn), value=val):
                if tn == name or _expr_loads_name(val, name):
                    return True
            case ast.If(test=test, body=b, orelse=o):
                if _expr_loads_name(test, name) or _reads_before_assign_in_block(b, name) or (o and _reads_before_assign_in_block(o, name)):
                    return True
                if o and (_definitely_assigns_in_block(b, name) or _always_terminates(b)) and (_definitely_assigns_in_block(o, name) or _always_terminates(o)):
                    return False
            case _:
                if _expr_loads_name(stmt, name):
                    return True
    return False

def _is_definitely_bound_before(function: FunctionNode, target_stmt: ast.AST, name: str) -> bool:
    args = function.args
    if name in {a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs, *variadic_parameters(args))}:
        return True
    target_id = id(target_stmt)
    def search(stmts: Sequence[ast.stmt], bound: bool) -> bool | None:
        cur = bound
        for stmt in stmts:
            if id(stmt) == target_id:
                return cur
            match stmt:
                case ast.If(body=b, orelse=o) | ast.While(body=b, orelse=o):
                    for br in (b, o):
                        if (found := search(br, cur)) is not None:
                            return found
                case ast.For(target=lt, body=b, orelse=o) | ast.AsyncFor(target=lt, body=b, orelse=o):
                    if (found := search(b, cur or _assign_targets_name((lt,), name))) is not None or (found := search(o, cur)) is not None:
                        return found
                case ast.With(items=items, body=b) | ast.AsyncWith(items=items, body=b):
                    if (found := search(b, cur or any(_assign_targets_name((opt_vars,), name) for i in items if (opt_vars := as_ast(i.optional_vars, ast.expr))))) is not None:
                        return found
                case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f):
                    if (found := search(b, cur)) is not None:
                        return found
                    for h in hs:
                        if (found := search(h.body, cur or h.name == name)) is not None:
                            return found
                    for br in (o, f):
                        if (found := search(br, cur)) is not None:
                            return found
                case ast.Match(cases=cases):
                    for c in cases:
                        if (found := search(c.body, cur)) is not None:
                            return found
            if not cur and _definitely_assigns_in_block((stmt,), name):
                cur = True
        return None
    return bool(search(function.body, False))

def _body_without_docstring(function: FunctionNode) -> list[ast.stmt]:
    return list(function.body[1:]) if function.body and _is_docstring_stmt(function.body[0]) else list(function.body)

def _always_terminates(statements: Sequence[ast.stmt]) -> bool:
    if not statements:
        return False
    match (last := statements[-1]):
        case ast.Return() | ast.Raise():
            return True
        case ast.If(body=b, orelse=o) if o:
            return _always_terminates(b) and _always_terminates(o)
        case ast.Try(body=b, handlers=hs, orelse=[]):
            return (_always_terminates(b) and all(_always_terminates(h.body) for h in hs)) if hs else (bool(last.finalbody) and _always_terminates(b))
        case ast.With(body=b) | ast.AsyncWith(body=b):
            return _always_terminates(b)
        case ast.Match(cases=cases) if cases and not match_guards(cases[-1]) and isinstance(cases[-1].pattern, ast.MatchAs) and not match_patterns(cases[-1].pattern):
            return all(_always_terminates(c.body) for c in cases)
    return False

def _iter_within_function(statements: Sequence[ast.stmt]) -> Iterator[ast.AST]:
    stack: list[ast.AST] = list(statements)
    while stack:
        if isinstance((node := stack.pop()), _SCOPE_STOP_NODES):
            continue
        yield node
        stack.extend(ast.iter_child_nodes(node))

def _has_any_return(statements: Sequence[ast.stmt]) -> bool:
    return any(isinstance(n, ast.Return) for n in _iter_within_function(statements))

def _has_value_return(statements: Sequence[ast.stmt]) -> bool:
    return any(isinstance(n, ast.Return) and optional_values(n) for n in _iter_within_function(statements))

def _always_void_terminates(statements: Sequence[ast.stmt]) -> bool:
    return _always_terminates(statements) and not _has_value_return(statements)

def _strip_trailing_bare_return(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    return tuple(statements[:-1]) or (ast.Pass(),) if statements and isinstance(statements[-1], ast.Return) and (not optional_values(statements[-1])) else tuple(statements)

def _has_loop_nodes(statements: Sequence[ast.stmt], target_types: tuple[type[ast.AST], ...]) -> bool:
    stack: list[ast.AST] = list(statements)
    while stack:
        if isinstance((node := stack.pop()), target_types):
            return True
        if isinstance(node, LOOP_CONTROL_BOUNDARY_NODES):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False

def _has_loop_escape(statements: Sequence[ast.stmt]) -> bool:
    return _has_loop_nodes(statements, (ast.Return, ast.Break, ast.Continue))

def _has_break_or_continue(statements: Sequence[ast.stmt]) -> bool:
    return _has_loop_nodes(statements, LOOP_CONTROL_NODES)

def _has_non_continue_loop_escape(statements: Sequence[ast.stmt]) -> bool:
    return _has_any_return(statements) or _has_loop_nodes(statements, (ast.Break,))

def _rewrite_loop_continues_to_returns(statements: Sequence[ast.stmt], *, return_value: ast.expr | None=None) -> tuple[ast.stmt, ...]:
    return _transform_stmts(statements, lambda n: ast.copy_location(ast.Return(value=copy.deepcopy(return_value) if return_value is not None else None), n) if isinstance(n, ast.Continue) else None, stop_types=(*_SCOPE_STOP_NODES, ast.For, ast.AsyncFor, ast.While))

def _assigning_return_expr(target_names: tuple[str, ...]) -> ast.expr:
    return ast.Name(id=target_names[0], ctx=ast.Load()) if len(target_names) == 1 else ast.Tuple(elts=[ast.Name(id=n, ctx=ast.Load()) for n in target_names], ctx=ast.Load())

def _rewrite_bare_returns_for_assigning_targets(statements: Sequence[ast.stmt], target_names: tuple[str, ...]) -> tuple[ast.stmt, ...] | None:
    ret_val = _assigning_return_expr(target_names)
    saw_value = False
    def _tr(n: ast.AST) -> ast.AST | None:
        nonlocal saw_value
        if isinstance(n, ast.Return):
            if not optional_values(n):
                return ast.copy_location(ast.Return(value=copy.deepcopy(ret_val)), n)
            saw_value = True
        return None
    out = _transform_stmts(statements, _tr, stop_types=_SCOPE_STOP_NODES)
    return None if saw_value else out

def _is_not_none_guard_dumps(test: ast.expr) -> frozenset[str]:
    match test:
        case ast.Compare(left=left, ops=[ast.IsNot()], comparators=[ast.Constant(value=None)]) if _is_pure_subject(left):
            return frozenset((ast.dump(left),))
        case ast.Compare(left=ast.Constant(value=None), ops=[ast.IsNot()], comparators=[right]) if _is_pure_subject(right):
            return frozenset((ast.dump(right),))
        case ast.BoolOp(op=ast.And(), values=values):
            return frozenset(item for v in values for item in _is_not_none_guard_dumps(v))
    return frozenset()

def _is_none_guard_dump(test: ast.expr) -> str:
    match test:
        case ast.Compare(left=left, ops=[ast.Is()], comparators=[ast.Constant(value=None)]) if _is_pure_subject(left):
            return ast.dump(left)
        case ast.Compare(left=ast.Constant(value=None), ops=[ast.Is()], comparators=[right]) if _is_pure_subject(right):
            return ast.dump(right)
    return ''

def _expr_proved_non_none(expr: ast.expr, non_none_dumps: frozenset[str], subject_dump: str, tested_class_names: frozenset[str]) -> bool:
    if (d := ast.dump(expr)) == subject_dump or d in non_none_dumps:
        return True
    match expr:
        case ast.Tuple() | ast.List() | ast.Set() | ast.Dict() | ast.JoinedStr() | ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
            return True
        case ast.Constant(value=val):
            return val is not None
        case ast.Call(func=ast.Name(id=fn)):
            return fn in _NON_NONE_BUILTIN_CALLS or fn in tested_class_names
    return False

def _uniform_pure_return_expr(statements: Sequence[ast.stmt]) -> ast.expr | None:
    stored = names_stored_in(statements)
    uniform: ast.expr | None = None
    uniform_dump: str | None = None
    for node in _iter_within_function(statements):
        if isinstance(node, ast.Return):
            if not (vals := optional_values(node)) or not (isinstance((val := vals[0]), ast.Constant) or (isinstance(val, ast.Name) and val.id not in stored)):
                return None
            vd = ast.dump(val)
            if uniform_dump is None:
                uniform, uniform_dump = val, vd
            elif vd != uniform_dump:
                return None
    return uniform

def _all_returns_proved_non_none(statements: Sequence[ast.stmt], subject_dump: str, tested_class_names: frozenset[str], initial_non_none: frozenset[str]=frozenset()) -> bool:
    seen_return = False
    def check_block(stmts: Sequence[ast.stmt], non_none: frozenset[str]) -> bool:
        nonlocal seen_return
        cur = non_none
        for stmt in stmts:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef():
                    continue
                case ast.Return():
                    seen_return = True
                    if not (vals := optional_values(stmt)) or not _expr_proved_non_none(vals[0], cur, subject_dump, tested_class_names):
                        return False
                case ast.If(test=test, body=b, orelse=o):
                    pos = _is_not_none_guard_dumps(test)
                    neg = _is_none_guard_dump(test)
                    if not check_block(b, cur | pos if pos else cur) or not check_block(o, cur | {neg} if neg else cur):
                        return False
                    if neg and not o and _always_terminates(b):
                        cur = cur | {neg}
                case ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                    if not check_block(b, cur) or not check_block(o, cur):
                        return False
                case ast.With(body=b) | ast.AsyncWith(body=b):
                    if not check_block(b, cur):
                        return False
                case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f):
                    if not all(check_block(br, cur) for br in (b, *(h.body for h in hs), o, f)):
                        return False
                case ast.Match(cases=cases):
                    if not all(check_block(c.body, cur) for c in cases):
                        return False
                case _:
                    if (stored := names_stored_in((stmt,))) and cur:
                        cur = frozenset(d for d in cur if not any(f"id='{n}'" in d for n in stored))
        return True
    return check_block(statements, initial_non_none) and seen_return

def _with_loop_fallback_return(statements: Sequence[ast.stmt], fallback_expr: ast.expr) -> tuple[ast.stmt, ...]:
    rewritten = _rewrite_loop_continues_to_returns(statements, return_value=copy.deepcopy(fallback_expr))
    return rewritten if _always_terminates(rewritten) else (*rewritten, ast.Return(value=copy.deepcopy(fallback_expr)))

def _build_loop_return_site(first_test: ParsedTypeTest, arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...], replaced_nodes: tuple[ast.stmt, ...], test_nodes: tuple[ast.AST, ...], used_local_names: frozenset[str]) -> DispatchSite | None:
    all_bodies = (*(arm.body for arm in arms), default_body)
    if any(_has_loop_nodes(b, (ast.Break, ast.Yield, ast.YieldFrom)) for b in all_bodies):
        return None
    flat = tuple(s for b in all_bodies for s in b)
    if (uniform_return := _uniform_pure_return_expr(flat)) is not None:
        false_expr = ast.Constant(value=False)
        to_true = lambda stmts: _transform_stmts(stmts, lambda n: ast.copy_location(ast.Return(value=ast.Constant(value=True)), n) if isinstance(n, ast.Return) else None, stop_types=_SCOPE_STOP_NODES)
        rewritten_arms = tuple(TypeTestArm(a.tested_exprs, _with_loop_fallback_return(to_true(a.body), false_expr), a.exact, alias=a.alias) for a in arms)
        return LoopBoolReturnDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=rewritten_arms, default_body=_with_loop_fallback_return(to_true(default_body), false_expr), is_whole_function=False, test_nodes=test_nodes, replaced_nodes=replaced_nodes, return_expr=uniform_return)
    if _all_returns_proved_non_none(flat, ast.dump(first_test.subject), frozenset().union(*(_tested_leaf_names(a.tested_exprs) for a in arms))):
        none_expr = ast.Constant(value=None)
        rewritten_arms = tuple(TypeTestArm(a.tested_exprs, _with_loop_fallback_return(a.body, none_expr), a.exact, alias=a.alias) for a in arms)
        return LoopNonNoneReturnDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=rewritten_arms, default_body=_with_loop_fallback_return(default_body, none_expr), is_whole_function=False, test_nodes=test_nodes, replaced_nodes=replaced_nodes, result_binding=require_fresh_declaration_name('_found', used_local_names, kind='local variable', alternatives=('_matched', '_dispatch_found', '_loop_result')))
    return None

def _super_fallback_return(method_name: str, param_names: Sequence[str], *, is_async: bool, is_yielding: bool=False) -> ast.stmt:
    call: ast.expr = ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[], keywords=[]), attr=method_name, ctx=ast.Load()), args=[ast.Name(id=n, ctx=ast.Load()) for n in param_names], keywords=[])
    return ast.Expr(value=ast.YieldFrom(value=call)) if is_yielding else ast.Return(value=ast.Await(value=call) if is_async else call)

def _ends_with_continue_only(statements: Sequence[ast.stmt]) -> bool:
    return bool(statements) and isinstance(statements[-1], ast.Continue) and not _has_loop_escape(statements[:-1])

def _strip_trailing_continue(statements: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    return tuple(statements[:-1]) or (ast.Pass(),)

def _statement_list_children_with_fallthrough(block: list[ast.stmt]) -> list[tuple[list[ast.stmt], int, ast.stmt, bool, tuple[ast.Return, ...]]]:
    found: list[tuple[list[ast.stmt], int, ast.stmt, bool, tuple[ast.Return, ...]]] = []
    stack: list[tuple[list[ast.stmt], bool, tuple[ast.Return, ...]]] = [(block, False, ())]
    while stack:
        current, in_loop, inherited_ft = stack.pop()
        last_idx = len(current) - 1
        for idx, stmt in enumerate(current):
            found.append((current, idx, stmt, in_loop, inherited_ft))
            child_ft = inherited_ft if idx == last_idx else ((tr,) if (tr := _trivial_pure_return(current[idx + 1:])) is not None else ())
            match stmt:
                case ast.If(body=b, orelse=o):
                    stack.extend(((o, False, child_ft), (b, False, child_ft)))
                case ast.For(body=b, orelse=o) | ast.AsyncFor(body=b, orelse=o) | ast.While(body=b, orelse=o):
                    stack.extend(((o, False, ()), (b, True, ())))
                case ast.With(body=b) | ast.AsyncWith(body=b):
                    stack.append((b, False, child_ft))
                case ast.Try(body=b, handlers=hs, orelse=o, finalbody=f):
                    stack.extend(((f, False, ()), (o, False, ()), *((h.body, False, ()) for h in hs), (b, False, ())))
                case ast.Match(cases=cases):
                    stack.extend((c.body, False, child_ft) for c in cases)
    return found

def _statement_list_children(block: list[ast.stmt]) -> list[tuple[list[ast.stmt], int, ast.stmt, bool]]:
    return [(c, i, s, l) for c, i, s, l, _ in _statement_list_children_with_fallthrough(block)]

def _polarity_bodies(negated: bool, hit_body: tuple[ast.stmt, ...], miss_body: tuple[ast.stmt, ...]) -> tuple[tuple[ast.stmt, ...], tuple[ast.stmt, ...]]:
    return (miss_body, hit_body) if negated else (hit_body, miss_body)

def _contains_type_test_on(node: ast.AST, subject_dump: str, parse_test: Callable[[ast.expr], ParsedTypeTest | None]=_parse_type_test) -> bool:
    return any(isinstance(c, ast.expr) and (p := parse_test(c)) is not None and ast.dump(p.subject) == subject_dump for c in ast.walk(node))

def _boolop_expr(op: ast.boolop, values: Sequence[ast.expr]) -> ast.expr:
    return values[0] if len(values) == 1 else ast.BoolOp(op=op, values=list(values))

def _find_boolop_test_match(values: Sequence[ast.expr], test_line: int | None, preferred_tested_names: frozenset[str], parse_test: Callable[[ast.expr], ParsedTypeTest | None], *, start: int=0) -> tuple[int, ParsedTypeTest] | None:
    for idx in range(start, len(values)):
        val = values[idx]
        if (test_line is None or val.lineno <= test_line <= (val.end_lineno or val.lineno)) and (cand := parse_test(val)) is not None and ParsedTypeTest.matches_preferred_tested(cand, preferred_tested_names):
            return (idx, cand)
    return None

def _extract_if_site(container: list[ast.stmt], index: int, stmt: ast.If, whole_fn_body: list[ast.stmt], test_line: int, in_loop_body: bool=False, preferred_tested_names: frozenset[str]=frozenset(), fallthrough_returns: tuple[ast.Return, ...]=(), used_local_names: frozenset[str]=frozenset(), parse_test: Callable[[ast.expr], ParsedTypeTest | None]=_parse_type_test, prefer_raise_guard: bool=False) -> DispatchSite | None:
    if (first_test := parse_test(stmt.test)) is None:
        if isinstance((test_expr := stmt.test), ast.UnaryOp) and isinstance(test_expr.op, ast.Not) and isinstance(test_expr.operand, ast.BoolOp) and (len(test_expr.operand.values) >= 2):
            test_expr = ast.BoolOp(op=ast.Or() if isinstance(test_expr.operand.op, ast.And) else ast.And(), values=[ast.copy_location(ast.UnaryOp(op=ast.Not(), operand=v), v) for v in test_expr.operand.values])
        if not isinstance(test_expr, ast.BoolOp) or len(test_expr.values) < 2 or (len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If)):
            return None
        v0 = test_expr.values[0]
        first_cand = parse_test(v0) if v0.lineno <= test_line <= (v0.end_lineno or v0.lineno) else None
        if (_first_test := (first_cand if first_cand is not None and ParsedTypeTest.matches_preferred_tested(first_cand, preferred_tested_names) else None)) is None:
            if not isinstance(test_expr.op, (ast.Or, ast.And)) or (found_m := _find_boolop_test_match(test_expr.values, test_line, preferred_tested_names, parse_test, start=1)) is None:
                return None
            match_index, matched_test = found_m
            prefix_values, suffix_values = test_expr.values[:match_index], test_expr.values[match_index + 1:]
            guard_expr = _boolop_expr(test_expr.op, prefix_values)
            suffix_expr = _boolop_expr(test_expr.op, suffix_values) if suffix_values else None
            _tail = container[index + 1:]
            if isinstance(test_expr.op, ast.Or):
                if stmt.orelse:
                    if not (_has_any_return((stmt,)) and _always_terminates(stmt.body) and _always_terminates(stmt.orelse)):
                        return None
                    fb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=list(stmt.orelse)),) if suffix_expr is not None else tuple(stmt.orelse)
                    ab, db = _polarity_bodies(matched_test.negated, tuple(stmt.body), fb)
                    return PrefixGuardedOrDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=(stmt,), guard_expr=guard_expr, guard_body=tuple(stmt.body), returns_value=True)
                if _tail and _always_terminates(stmt.body) and _always_terminates(_tail):
                    fb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *_tail) if suffix_expr is not None else tuple(_tail)
                    ab, db = _polarity_bodies(matched_test.negated, tuple(stmt.body), fb)
                    return PrefixGuardedOrDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=tuple(container[index:]), guard_expr=guard_expr, guard_body=tuple(stmt.body), returns_value=_has_any_return(container[index:]))
                if container is whole_fn_body and _tail and _always_void_terminates(stmt.body) and not _has_value_return(_tail):
                    fb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]), *_tail) if suffix_expr is not None else tuple(_tail)
                    ab, db = _polarity_bodies(matched_test.negated, _strip_trailing_bare_return(stmt.body), fb)
                    return PrefixGuardedOrDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=tuple(container[index:]), guard_expr=guard_expr, guard_body=tuple(stmt.body), returns_value=False)
                if in_loop_body and _tail and _ends_with_continue_only(stmt.body) and not _has_non_continue_loop_escape(_tail):
                    rt = _rewrite_loop_continues_to_returns(_tail)
                    fb = (ast.If(test=suffix_expr, body=[*stmt.body[:-1], ast.Return(value=None)], orelse=[]), *rt) if suffix_expr is not None else rt
                    ab, db = _polarity_bodies(matched_test.negated, _strip_trailing_continue(stmt.body), fb)
                    return PrefixGuardedOrDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=tuple(container[index:]), guard_expr=guard_expr, guard_body=tuple(stmt.body), returns_value=False)
                if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
                    fb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),) if suffix_expr is not None else (ast.Pass(),)
                    ab, db = _polarity_bodies(matched_test.negated, tuple(stmt.body), fb)
                    return OrElseGuardedStatementDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=(stmt,), guard_expr=guard_expr, guard_body=tuple(stmt.body))
                return None
            independent_prefix = _is_pure_subject(matched_test.subject) and _subject_root_name(matched_test.subject) is not None and all(_is_pure_independent_guard(v, matched_test.subject) for v in prefix_values)
            if stmt.orelse:
                if _always_terminates(stmt.body) and _has_any_return(stmt.body) and not _has_break_or_continue(stmt.body) and (fallback := _trivial_pure_return(stmt.orelse)) is not None:
                    hb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[fallback]),) if suffix_expr is not None else tuple(stmt.body)
                    ab, db = _polarity_bodies(matched_test.negated, hb, (fallback,))
                    return PrefixGuardedAndReturningDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=(stmt,), guard_expr=guard_expr, fallback_return=fallback)
                if independent_prefix:
                    ab, db = _polarity_bodies(matched_test.negated, (ast.If(test=_boolop_expr(ast.And(), [*prefix_values, *suffix_values]), body=list(stmt.body), orelse=list(stmt.orelse)),), tuple(stmt.orelse))
                    return _build_statement_site(matched_test, (matched_test.arm(ab),), db, (stmt,), container is whole_fn_body and len(whole_fn_body) == 1, (matched_test.test_node,), container=container, index=index, whole_fn_body=whole_fn_body)
                return None
            if (_tail or fallthrough_returns) and _always_terminates(stmt.body) and _has_any_return(stmt.body) and not _has_break_or_continue(stmt.body) and (fallback := (_trivial_pure_return(_tail) if _tail else fallthrough_returns[0])) is not None:
                hb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[fallback]),) if suffix_expr is not None else tuple(stmt.body)
                ab, db = _polarity_bodies(matched_test.negated, hb, (fallback,))
                return PrefixGuardedAndReturningDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=tuple(container[index:]) if _tail else (stmt,), guard_expr=guard_expr, fallback_return=fallback)
            if _tail and _always_terminates(_tail) and (_always_terminates(stmt.body) or _has_any_return(stmt.body)) and not _has_break_or_continue(stmt.body) and not _has_break_or_continue(_tail) and independent_prefix:
                ab, db = _polarity_bodies(matched_test.negated, (ast.If(test=_boolop_expr(ast.And(), [*prefix_values, *suffix_values]), body=list(stmt.body), orelse=[]), *_tail), tuple(_tail))
                return _build_statement_site(matched_test, (matched_test.arm(ab),), db, tuple(container[index:]), container is whole_fn_body and index == 0, (matched_test.test_node,), container=container, index=index, whole_fn_body=whole_fn_body)
            if _has_any_return(stmt.body) or _has_loop_escape(stmt.body):
                return None
            hb = (ast.If(test=suffix_expr, body=list(stmt.body), orelse=[]),) if suffix_expr is not None else tuple(stmt.body)
            ab, db = _polarity_bodies(matched_test.negated, hb, (ast.Pass(),))
            return PrefixGuardedStatementDispatchSite(subject=matched_test.subject, kind=matched_test.kind, arms=(matched_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched_test.test_node,), replaced_nodes=(stmt,), guard_expr=guard_expr)
        rest_expr = _boolop_expr(test_expr.op, test_expr.values[1:])
        _tail = container[index + 1:]
        if not (is_and := isinstance(test_expr.op, ast.And)) and (not isinstance(test_expr.op, ast.Or)):
            return None
        if stmt.orelse:
            cond = (ast.If(test=rest_expr, body=list(stmt.body), orelse=list(stmt.orelse)),)
            ab, db = _polarity_bodies(_first_test.negated, cond if is_and else tuple(stmt.body), tuple(stmt.orelse) if is_and else cond)
            return _build_statement_site(_first_test, (_first_test.arm(ab),), db, (stmt,), container is whole_fn_body and len(whole_fn_body) == 1, (_first_test.test_node,), container=container, index=index, whole_fn_body=whole_fn_body)
        if _tail and _always_terminates(_tail) and (_always_terminates(stmt.body) or _has_any_return(stmt.body)) and (not is_and or (not _has_break_or_continue(stmt.body) and not _has_break_or_continue(_tail))):
            tail_tuple = tuple(_tail)
            if is_and and not _first_test.negated and names_stored_in(stmt.body).isdisjoint(names_loaded_in(tail_tuple)):
                return ReturningStatementDispatchSite(subject=_first_test.subject, kind=_first_test.kind, arms=(_first_test.arm((ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),), falls_through_to_default=True),), default_body=tail_tuple, is_whole_function=container is whole_fn_body and index == 0, test_nodes=(_first_test.test_node,), replaced_nodes=tuple(container[index:]))
            cond_tail = (ast.If(test=rest_expr, body=list(stmt.body), orelse=[]), *_tail)
            ab, db = _polarity_bodies(_first_test.negated, cond_tail if is_and else tuple(stmt.body), tail_tuple if is_and else cond_tail)
            return _build_statement_site(_first_test, (_first_test.arm(ab),), db, tuple(container[index:]), container is whole_fn_body and index == 0, (_first_test.test_node,), container=None if is_and else container, index=None if is_and else index, whole_fn_body=None if is_and else whole_fn_body)
        if container is whole_fn_body and _tail and _always_void_terminates(stmt.body) and not _has_value_return(_tail):
            cond_tail = (ast.If(test=rest_expr, body=list(stmt.body), orelse=[]), *_tail)
            ab, db = _polarity_bodies(_first_test.negated, cond_tail if is_and else _strip_trailing_bare_return(stmt.body), tuple(_tail) if is_and else cond_tail)
            return StatementDispatchSite(subject=_first_test.subject, kind=_first_test.kind, arms=(_first_test.arm(ab),), default_body=db, is_whole_function=index == 0, test_nodes=(_first_test.test_node,), replaced_nodes=tuple(container[index:]))
        if in_loop_body and _tail and _ends_with_continue_only(stmt.body) and not _has_non_continue_loop_escape(_tail):
            rt = _rewrite_loop_continues_to_returns(_tail)
            stripped = _strip_trailing_continue(stmt.body)
            cond_loop = (ast.If(test=rest_expr, body=list(stripped), orelse=list(rt)),)
            ab, db = _polarity_bodies(_first_test.negated, cond_loop if is_and else stripped, rt if is_and else cond_loop)
            return StatementDispatchSite(subject=_first_test.subject, kind=_first_test.kind, arms=(_first_test.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(_first_test.test_node,), replaced_nodes=tuple(container[index:]))
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            cond_void = (ast.If(test=rest_expr, body=list(stmt.body), orelse=[]),)
            ab, db = _polarity_bodies(_first_test.negated, cond_void if is_and else tuple(stmt.body), (ast.Pass(),) if is_and else cond_void)
            return StatementDispatchSite(subject=_first_test.subject, kind=_first_test.kind, arms=(_first_test.arm(ab),), default_body=db, is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1, test_nodes=(_first_test.test_node,), replaced_nodes=(stmt,))
        return None
    if not ParsedTypeTest.matches_preferred_tested(first_test, preferred_tested_names):
        return None
    subject_dump = ast.dump(first_test.subject)
    if first_test.negated:
        if stmt.orelse:
            if len(stmt.orelse) == 1 and isinstance(stmt.orelse[0], ast.If) and _contains_type_test_on(stmt.orelse[0], subject_dump, parse_test=parse_test):
                return None
            return _build_statement_site(first_test, (first_test.arm(tuple(stmt.orelse)),), tuple(stmt.body), (stmt,), container is whole_fn_body and len(whole_fn_body) == 1, (first_test.test_node,), container=container, index=index, whole_fn_body=whole_fn_body)
        if prefer_raise_guard and len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Raise):
            return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=(first_test.arm((ast.Pass(),)),), default_body=tuple(stmt.body), is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1, test_nodes=(first_test.test_node,), replaced_nodes=(stmt,))
        if (tail := container[index + 1:]) and _always_terminates(tail) and (_always_terminates(stmt.body) or _has_any_return(stmt.body)):
            return _build_statement_site(first_test, (first_test.arm(tuple(tail)),), tuple(stmt.body), tuple(container[index:]), container is whole_fn_body and index == 0, (first_test.test_node,), container=container, index=index, whole_fn_body=whole_fn_body)
        if container is whole_fn_body and tail and _always_void_terminates(stmt.body) and not _has_value_return(tail):
            return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=(first_test.arm(tuple(tail)),), default_body=_strip_trailing_bare_return(stmt.body), is_whole_function=index == 0, test_nodes=(first_test.test_node,), replaced_nodes=tuple(container[index:]))
        if in_loop_body and tail and _ends_with_continue_only(stmt.body):
            if not _has_non_continue_loop_escape(tail):
                return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=(first_test.arm(_rewrite_loop_continues_to_returns(tail)),), default_body=_strip_trailing_continue(stmt.body), is_whole_function=False, test_nodes=(first_test.test_node,), replaced_nodes=tuple(container[index:]))
            if (loop_ret := _build_loop_return_site(first_test, (first_test.arm(tuple(tail)),), tuple(stmt.body), tuple(container[index:]), (first_test.test_node,), used_local_names)) is not None:
                return loop_ret
        if not _has_any_return(stmt.body) and not _has_loop_escape(stmt.body):
            return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=(first_test.arm((ast.Pass(),)),), default_body=tuple(stmt.body), is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1, test_nodes=(first_test.test_node,), replaced_nodes=(stmt,))
        return None
    arms_list: list[TypeTestArm] = [first_test.arm(tuple(stmt.body))]
    test_nodes: list[ast.AST] = [first_test.test_node]
    current_orelse = stmt.orelse

    while len(current_orelse) == 1 and isinstance((branch := current_orelse[0]), ast.If):
        if not (bt := parse_test(branch.test)):
            if _contains_type_test_on(branch, subject_dump, parse_test=parse_test):
                return None
            break
        if bt.negated:
            return None
        if ast.dump(bt.subject) != subject_dump or not bt.same_dispatch_family(first_test):
            if _contains_type_test_on(branch, subject_dump, parse_test=parse_test):
                return None
            break
        arms_list.append(bt.arm(tuple(branch.body)))
        test_nodes.append(bt.test_node)
        current_orelse = branch.orelse
    if current_orelse:
        return _build_statement_site(first_test, tuple(arms_list), tuple(current_orelse), (stmt,), container is whole_fn_body and len(whole_fn_body) == 1, tuple(test_nodes), container=container, index=index, whole_fn_body=whole_fn_body)
    merged_arms, merged_test_nodes, end_index = list(arms_list), list(test_nodes), index + 1
    if all(_always_terminates(a.body) for a in merged_arms):
        while end_index < len(container):
            nxt = as_ast(container[end_index], ast.If)
            nt = parse_test(nxt.test) if nxt else None
            if not nxt or not nt:
                break
            if nt.negated or not nt.same_dispatch_family(first_test):
                break
            if ast.dump(nt.subject) != subject_dump:
                break
            nxt_arms, nxt_tests, nxt_orelse, valid = [nt.arm(tuple(nxt.body))], [nt.test_node], nxt.orelse, True
            while len(nxt_orelse) == 1 and isinstance((br := nxt_orelse[0]), ast.If):
                bt = parse_test(br.test)
                if not bt or bt.negated:
                    valid = False
                    break
                if ast.dump(bt.subject) != subject_dump or not bt.same_dispatch_family(first_test):
                    valid = False
                    break
                nxt_arms.append(bt.arm(tuple(br.body)))
                nxt_tests.append(bt.test_node)
                nxt_orelse = br.orelse
            if not valid or nxt_orelse or not all(_always_terminates(a.body) for a in nxt_arms):
                break
            merged_arms.extend(nxt_arms)
            merged_test_nodes.extend(nxt_tests)
            end_index += 1
        if end_index == len(container) - 1 and isinstance(container[end_index], ast.Return) and isinstance((returned := container[end_index].value), ast.expr):
            trailing = _extract_ternary_site(returned, False) if isinstance(returned, ast.IfExp) else _extract_boolean_expr_site(returned, False)
            if trailing is not None and (mp := trailing.trailing_return_merge_parts(subject_dump, first_test.kind)) is not None:
                return _build_statement_site(first_test, (*merged_arms, *mp[0]), mp[1], tuple(container[index:]), container is whole_fn_body and index == 0, (*merged_test_nodes, *mp[2]), container=container, index=index, whole_fn_body=whole_fn_body)
    if end_index > index + 1 and (mt := container[end_index:]):
        if _always_terminates(mt):
            return _build_statement_site(first_test, tuple(merged_arms), tuple(mt), tuple(container[index:]), container is whole_fn_body and index == 0, tuple(merged_test_nodes), container=container, index=index, whole_fn_body=whole_fn_body)
        if container is whole_fn_body and all(_always_void_terminates(a.body) for a in merged_arms) and not _has_value_return(mt):
            return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(replace(a, body=_strip_trailing_bare_return(a.body)) for a in merged_arms), default_body=tuple(mt), is_whole_function=index == 0, test_nodes=tuple(merged_test_nodes), replaced_nodes=tuple(container[index:]))
    if (tail := container[index + 1:]) and _always_terminates(tail) and (all((_always_terminates(a.body) for a in arms_list)) or any((_has_any_return(a.body) for a in arms_list))):
        return _build_statement_site(first_test, tuple(arms_list), tuple(tail), tuple(container[index:]), container is whole_fn_body and index == 0, tuple(test_nodes), container=container, index=index, whole_fn_body=whole_fn_body)
    if container is whole_fn_body and tail and all(_always_void_terminates(a.body) for a in arms_list) and not _has_value_return(tail):
        return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(replace(a, body=_strip_trailing_bare_return(a.body)) for a in arms_list), default_body=tuple(tail), is_whole_function=index == 0, test_nodes=tuple(test_nodes), replaced_nodes=tuple(container[index:]))
    if in_loop_body and tail and all(_ends_with_continue_only(a.body) for a in arms_list) and not _has_non_continue_loop_escape(tail):
        return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(replace(a, body=_strip_trailing_continue(a.body)) for a in arms_list), default_body=_rewrite_loop_continues_to_returns(tail), is_whole_function=False, test_nodes=tuple(test_nodes), replaced_nodes=tuple(container[index:]))
    if not tail and fallthrough_returns and all(_always_terminates(a.body) for a in arms_list) and any(_has_any_return(a.body) for a in arms_list):
        return _build_statement_site(first_test, tuple(arms_list), fallthrough_returns, (stmt,), False, tuple(test_nodes))
    if in_loop_body and any(_has_any_return(a.body) for a in arms_list) and (loop_ret := _build_loop_return_site(first_test, tuple(arms_list), tuple(tail), tuple(container[index:]), tuple(test_nodes), used_local_names)) is not None:
        return loop_ret
    if not any(_has_any_return(a.body) for a in arms_list):
        if len(arms_list) == 1 and first_test.exact and not _has_loop_escape(stmt.body):
            ev_arms, ev_tests, seen_targets, void_end = list(arms_list), list(test_nodes), {ast.dump(e) for e in first_test.tested_exprs}, index + 1
            while void_end < len(container):
                nxt = as_ast(container[void_end], ast.If)
                if not nxt or nxt.orelse:
                    break
                nt = parse_test(nxt.test)
                if not nt or nt.negated:
                    break
                if not nt.exact or not nt.same_dispatch_family(first_test):
                    break
                if ast.dump(nt.subject) != subject_dump:
                    break
                if _has_any_return(nxt.body) or _has_loop_escape(nxt.body):
                    break
                nd = {ast.dump(e) for e in nt.tested_exprs}
                if not seen_targets.isdisjoint(nd):
                    break
                seen_targets.update(nd)
                ev_arms.append(nt.arm(tuple(nxt.body)))
                ev_tests.append(nt.test_node)
                void_end += 1
            if void_end > index + 1:
                return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(ev_arms), default_body=(ast.Pass(),), is_whole_function=container is whole_fn_body and index == 0 and void_end == len(container), test_nodes=tuple(ev_tests), replaced_nodes=tuple(container[index:void_end]))
        return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(arms_list), default_body=(ast.Pass(),), is_whole_function=container is whole_fn_body and len(whole_fn_body) == 1, test_nodes=tuple(test_nodes), replaced_nodes=(stmt,))
    return None

def _build_statement_site(first_test: ParsedTypeTest, arms: tuple[TypeTestArm, ...], default_body: tuple[ast.stmt, ...], replaced_nodes: tuple[ast.stmt, ...], is_whole_function: bool, test_nodes: tuple[ast.AST, ...], *, container: list[ast.stmt] | None=None, index: int | None=None, whole_fn_body: list[ast.stmt] | None=None) -> DispatchSite | None:
    all_bodies = (*(arm.body for arm in arms), default_body)
    if any(_has_any_return(b) for b in all_bodies):
        if all(_always_terminates(b) for b in all_bodies):
            return ReturningStatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=arms, default_body=default_body, is_whole_function=is_whole_function, test_nodes=test_nodes, replaced_nodes=replaced_nodes)
        if container is None or index is None or whole_fn_body is None or not (tail := tuple(container[index + 1:])) or not _always_terminates(tail) or _has_break_or_continue(tail) or any(not _always_terminates(b) and _has_break_or_continue(b) for b in all_bodies):
            return None
        extended_default = default_body if _always_terminates(default_body) else (*default_body, *tail)
        default_is_tail = extended_default == tail
        tail_loads = names_loaded_in(tail) if default_is_tail else frozenset()
        return ReturningStatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=tuple(arm if _always_terminates(arm.body) else replace(arm, falls_through_to_default=True) if default_is_tail and names_stored_in(arm.body).isdisjoint(tail_loads) else replace(arm, body=(*arm.body, *tail)) for arm in arms), default_body=extended_default, is_whole_function=container is whole_fn_body and index == 0, test_nodes=test_nodes, replaced_nodes=tuple(container[index:]))
    return StatementDispatchSite(subject=first_test.subject, kind=first_test.kind, arms=arms, default_body=default_body, is_whole_function=is_whole_function, test_nodes=test_nodes, replaced_nodes=replaced_nodes)

def _extract_match_pattern_classes(pattern: ast.pattern) -> tuple[tuple[ast.expr, ...], str | None, tuple[str, ...], tuple[ast.pattern, ...]] | None:
    match pattern:
        case ast.MatchClass(cls=cls_expr, patterns=[], kwd_attrs=ka, kwd_patterns=kp):
            return ((cls_expr,), None, tuple(ka), tuple(kp))
        case ast.MatchAs(pattern=ast.MatchClass(cls=cls_expr, patterns=[], kwd_attrs=ka, kwd_patterns=kp), name=str() as alias):
            return ((cls_expr,), alias, tuple(ka), tuple(kp))
        case ast.MatchOr(patterns=subpatterns) if subpatterns:
            classes: list[ast.expr] = []
            for sub in subpatterns:
                if (ex := _extract_match_pattern_classes(sub)) is None or ex[1] is not None or ex[2]:
                    return None
                classes.extend(ex[0])
            return (tuple(classes), None, (), ())
    return None

def _match_has_subpatterns(kwd_patterns: tuple[ast.pattern, ...]) -> bool:
    return any(not (isinstance(p, ast.MatchAs) and not match_patterns(p) and isinstance(p.name, str)) for p in kwd_patterns)

def _is_pass_only(statements: Sequence[ast.stmt]) -> bool:
    return len(statements) == 1 and isinstance(statements[0], ast.Pass)

def _expr_occurs_in_nodes(expr_dump: str, nodes: Sequence[ast.AST]) -> bool:
    return any(isinstance(n, ast.expr) and ast.dump(n) == expr_dump for root in nodes for n in ast.walk(root))

def _build_match_arm_body(subject: ast.expr, kwd_attrs: tuple[str, ...], kwd_patterns: tuple[ast.pattern, ...], guard: ast.expr | None, case_body: tuple[ast.stmt, ...], fallback_body: tuple[ast.stmt, ...]) -> tuple[ast.stmt, ...]:
    if not _match_has_subpatterns(kwd_patterns):
        bindings = tuple(ast.Assign(targets=[ast.Name(id=cast(str, cast(ast.MatchAs, pat).name), ctx=ast.Store())], value=ast.Attribute(value=copy.deepcopy(subject), attr=attr, ctx=ast.Load())) for attr, pat in zip(kwd_attrs, kwd_patterns, strict=True))
        return (*bindings, *case_body) if guard is None else (*bindings, ast.If(test=copy.deepcopy(guard), body=list(case_body), orelse=[] if _is_pass_only(fallback_body) else list(fallback_body)))
    attr_exprs = [ast.Attribute(value=copy.deepcopy(subject), attr=attr, ctx=ast.Load()) for attr in kwd_attrs]
    inner_subj: ast.expr = attr_exprs[0] if len(attr_exprs) == 1 else ast.Tuple(elts=attr_exprs, ctx=ast.Load())
    inner_pat: ast.pattern = copy.deepcopy(kwd_patterns[0]) if len(attr_exprs) == 1 else ast.MatchSequence(patterns=[copy.deepcopy(p) for p in kwd_patterns])
    inner_cases = [ast.match_case(pattern=inner_pat, guard=None if guard is None else copy.deepcopy(guard), body=list(case_body))]
    if not _is_pass_only(fallback_body):
        inner_cases.append(ast.match_case(pattern=ast.MatchAs(pattern=None, name=None), guard=None, body=list(fallback_body)))
    return (ast.Match(subject=inner_subj, cases=inner_cases),)

def _extract_match_site(container: list[ast.stmt], index: int, stmt: ast.Match, whole_fn_body: list[ast.stmt], in_loop_body: bool=False, fallthrough_returns: tuple[ast.Return, ...]=()) -> DispatchSite | None:
    if not stmt.cases or not _is_dispatchable_match_subject(stmt.subject):
        return None
    raw_arms: list[tuple[tuple[tuple[ast.expr, ...], str | None, tuple[str, ...], tuple[ast.pattern, ...]], ast.expr | None, tuple[ast.stmt, ...]]] = []
    explicit_default: tuple[ast.stmt, ...] | None = None
    for case_idx, case in enumerate(stmt.cases):
        if isinstance(case.pattern, ast.MatchAs) and not match_patterns(
            case.pattern
        ) and not capture_names(case.pattern) and not match_guards(case):
            if case_idx != len(stmt.cases) - 1:
                return None
            explicit_default = tuple(case.body)
            continue
        if (ex := _extract_match_pattern_classes(case.pattern)) is None:
            return None
        raw_arms.append((ex, case.guard, tuple(case.body)))
    if not raw_arms or any(g is not None or _match_has_subpatterns(ex[3]) for ex, g, _ in raw_arms[:-1]):
        return None
    impure_subject = not _is_pure_subject(stmt.subject)
    subject_dump = ast.dump(stmt.subject) if impure_subject else ''
    if impure_subject:
        check_nodes: list[ast.AST] = [n for _ex, g, b in raw_arms for n in (*b, *((g,) if g is not None else ()))]
        if explicit_default is not None:
            check_nodes.extend(explicit_default)
        if _expr_occurs_in_nodes(subject_dump, check_nodes):
            return None
    has_last_ft = raw_arms[-1][1] is not None or _match_has_subpatterns(raw_arms[-1][0][3])
    def finalize(default_body: tuple[ast.stmt, ...], replaced: tuple[ast.stmt, ...], is_whole: bool, *, strip_bare_return: bool=False, strip_continue: bool=False, include_container: bool=False) -> DispatchSite | None:
        if impure_subject and explicit_default is None and _expr_occurs_in_nodes(subject_dump, default_body):
            return None
        arms: list[TypeTestArm] = []
        for idx, ((tested, alias, ka, kp), guard, raw_body) in enumerate(raw_arms):
            cb = _strip_trailing_bare_return(raw_body) if strip_bare_return else _strip_trailing_continue(raw_body) if strip_continue else raw_body
            is_cond = idx == len(raw_arms) - 1 and has_last_ft
            arms.append(TypeTestArm(tested, _build_match_arm_body(stmt.subject, ka, kp, guard, cb, default_body if is_cond else (ast.Pass(),)), False, alias=alias, embeds_default=is_cond))
        test_nodes = tuple(e for a in arms for e in a.tested_exprs)
        if strip_bare_return or strip_continue:
            return StatementDispatchSite(subject=stmt.subject, kind=InstanceDispatchKind(), arms=tuple(arms), default_body=default_body, is_whole_function=is_whole, test_nodes=test_nodes, replaced_nodes=replaced)
        return _build_statement_site(ParsedTypeTest(stmt.subject, arms[0].tested_exprs, InstanceDispatchKind(), False, False, stmt.subject), tuple(arms), default_body, replaced, is_whole, test_nodes, container=container if include_container else None, index=index if include_container else None, whole_fn_body=whole_fn_body if include_container else None)
    if explicit_default is not None:
        return finalize(explicit_default, (stmt,), container is whole_fn_body and len(whole_fn_body) == 1, include_container=True)
    if (tail := container[index + 1:]) and _always_terminates(tail) and (all((_always_terminates(b) for _, _, b in raw_arms)) or any((_has_any_return(b) for _, _, b in raw_arms))):
        return finalize(tuple(tail), tuple(container[index:]), container is whole_fn_body and index == 0, include_container=True)
    if container is whole_fn_body and tail and all(_always_void_terminates(b) for _, _, b in raw_arms) and not _has_value_return(tail):
        return finalize(tuple(tail), tuple(container[index:]), index == 0, strip_bare_return=True)
    if in_loop_body and tail and all(_ends_with_continue_only(b) for _, _, b in raw_arms) and not _has_non_continue_loop_escape(tail):
        return finalize(_rewrite_loop_continues_to_returns(tail), tuple(container[index:]), False, strip_continue=True)
    if not tail and fallthrough_returns and all(_always_terminates(b) for _, _, b in raw_arms) and any(_has_any_return(b) for _, _, b in raw_arms):
        return finalize(fallthrough_returns, (stmt,), False)
    return finalize((ast.Pass(),), (stmt,), container is whole_fn_body and len(whole_fn_body) == 1) if not any((_has_any_return(b) for _, _, b in raw_arms)) else None

def _is_pure_short_circuit_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Tuple(elts=[]) | ast.List(elts=[]) | ast.Set(elts=[]) | ast.Dict(keys=[]):
            return True
    return _is_pure_subject(expr)

def _extract_ternary_site(node: ast.IfExp, is_whole_return: bool, test_line: int | None=None, preferred_tested_names: frozenset[str]=frozenset(), parse_test: Callable[[ast.expr], ParsedTypeTest | None]=_parse_type_test) -> TernaryDispatchSite | None:
    if (parsed := parse_test(node.test)) is not None:
        if not parsed.matches_preferred_tested(preferred_tested_names):
            return None
        ab, db = _polarity_bodies(parsed.negated, (ast.Return(value=node.body),), (ast.Return(value=node.orelse),))
        return TernaryDispatchSite(subject=parsed.subject, kind=parsed.kind, arms=(parsed.arm(ab),), default_body=db, is_whole_function=is_whole_return, test_nodes=(parsed.test_node,), node=node)
    if not isinstance(node.test, ast.BoolOp) or len(node.test.values) < 2 or not isinstance(node.test.op, (ast.And, ast.Or)):
        return None
    if (found := _find_boolop_test_match(node.test.values, test_line, preferred_tested_names, parse_test)) is None:
        return None
    match_idx, matched = found
    prefix_vals, suffix_vals = node.test.values[:match_idx], node.test.values[match_idx + 1:]
    suffix_expr = _boolop_expr(node.test.op, suffix_vals) if suffix_vals else None
    is_and = isinstance(node.test.op, ast.And)
    nested_if = ast.IfExp(test=suffix_expr, body=node.body, orelse=node.orelse) if suffix_expr is not None else None
    hit_expr = (nested_if if nested_if is not None else node.body) if is_and else node.body
    ab, db = _polarity_bodies(matched.negated, (ast.Return(value=hit_expr),), (ast.Return(value=(node.orelse if is_and else (nested_if if nested_if is not None else node.orelse))),))
    if not prefix_vals:
        return TernaryDispatchSite(subject=matched.subject, kind=matched.kind, arms=(matched.arm(ab),), default_body=db, is_whole_function=is_whole_return, test_nodes=(matched.test_node,), node=node)
    if not _is_pure_short_circuit_expr((sc_expr := (node.orelse if is_and else node.body))):
        return None
    site_cls = PrefixGuardedAndTernaryDispatchSite if is_and else PrefixGuardedOrTernaryDispatchSite
    return site_cls(subject=matched.subject, kind=matched.kind, arms=(matched.arm(ab),), default_body=db, is_whole_function=False, test_nodes=(matched.test_node,), node=node, guard_expr=_boolop_expr(node.test.op, prefix_vals), short_circuit_expr=sc_expr)

def _extract_multi_test_boolop_site(expr: ast.BoolOp, is_whole_return: bool, test_line: int | None=None) -> BooleanPredicateDispatchSite | None:
    values, is_or = expr.values, isinstance(expr.op, ast.Or)
    for start_idx, first_val in enumerate(values):
        if (first := _parse_type_test(first_val)) is None:
            continue
        subject_dump, kind_cls = ast.dump(first.subject), type(first.kind)
        want_negated = not is_or
        short_val = is_or
        matched_polarity = first.negated == want_negated
        end_idx = start_idx + 1
        collected_arms: list[TypeTestArm] = [first.arm((ast.Return(value=ast.Constant(value=short_val)),))] if matched_polarity else []
        collected_nodes: list[ast.AST] = [first.test_node] if matched_polarity else []
        while end_idx < len(values):
            val = values[end_idx]
            if (p := _parse_type_test(val)) is not None and p.negated == want_negated and ast.dump(p.subject) == subject_dump and type(p.kind) is kind_cls:
                collected_arms.append(p.arm((ast.Return(value=ast.Constant(value=short_val)),)))
                collected_nodes.append(p.test_node)
                end_idx += 1
                continue
            if matched_polarity and is_or and end_idx == len(values) - 1 and isinstance(val, ast.BoolOp) and isinstance(val.op, ast.And) and len(val.values) >= 2 and (head := _parse_type_test(val.values[0])) is not None and not head.negated and ast.dump(head.subject) == subject_dump and type(head.kind) is kind_cls:
                collected_arms.append(head.arm((ast.Return(value=_boolop_expr(ast.And(), val.values[1:])),)))
                collected_nodes.append(head.test_node)
                end_idx += 1
            break
        if not matched_polarity and not collected_arms:
            continue
        rest_vals = values[end_idx:]
        rest_expr: ast.expr = ast.Constant(value=not short_val) if not rest_vals else _boolop_expr(expr.op, rest_vals)
        if matched_polarity:
            arms, test_nodes, default_expr = collected_arms, collected_nodes, rest_expr
        else:
            arms = [*collected_arms, first.arm((ast.Return(value=rest_expr),))]
            test_nodes = [*collected_nodes, first.test_node]
            default_expr = ast.Constant(value=short_val)
        if len(arms) < 2 or (test_line is not None and not any(ast_node_covers_line(n, test_line) for n in test_nodes)):
            continue
        default_body = (ast.Return(value=default_expr),)
        if start_idx == 0:
            return BooleanPredicateDispatchSite(subject=first.subject, kind=first.kind, arms=tuple(arms), default_body=default_body, is_whole_function=is_whole_return, test_nodes=tuple(test_nodes), predicate_expr=expr)
        return BoolOpSuffixDispatchSite(subject=first.subject, kind=first.kind, arms=tuple(arms), default_body=default_body, is_whole_function=False, test_nodes=tuple(test_nodes), predicate_expr=values[start_idx], end_expr=values[-1])
    return None

def _extract_boolean_expr_site(expr: ast.expr, is_whole_return: bool, test_line: int | None=None, preferred_tested_names: frozenset[str]=frozenset(), parse_test: Callable[[ast.expr], ParsedTypeTest | None]=_parse_type_test, allow_bare: bool=True, allow_multi: bool=True) -> BooleanPredicateDispatchSite | None:
    if allow_bare and (parsed := parse_test(expr)) is not None:
        if not parsed.matches_preferred_tested(preferred_tested_names):
            return None
        tv = not parsed.negated
        return BooleanPredicateDispatchSite(subject=parsed.subject, kind=parsed.kind, arms=(parsed.arm((ast.Return(value=ast.Constant(value=tv)),)),), default_body=(ast.Return(value=ast.Constant(value=not tv)),), is_whole_function=is_whole_return, test_nodes=(parsed.test_node,), predicate_expr=expr)
    if not isinstance(expr, ast.BoolOp) or len(expr.values) < 2:
        return None
    if allow_multi and (multi := _extract_multi_test_boolop_site(expr, is_whole_return, test_line=test_line)) is not None and (not preferred_tested_names or bool(frozenset().union(*(_tested_leaf_names(a.tested_exprs) for a in multi.arms)) & preferred_tested_names)):
        return multi
    if (found := _find_boolop_test_match(expr.values, test_line, preferred_tested_names, parse_test)) is None:
        return None
    match_idx, matched = found
    if not (rest_values := expr.values[match_idx + 1:]):
        tv = not matched.negated
        return BooleanPredicateDispatchSite(subject=matched.subject, kind=matched.kind, arms=(matched.arm((ast.Return(value=ast.Constant(value=tv)),)),), default_body=(ast.Return(value=ast.Constant(value=not tv)),), is_whole_function=False, test_nodes=(matched.test_node,), predicate_expr=expr.values[match_idx])
    rest_expr = _boolop_expr(expr.op, rest_values)
    is_and = isinstance(expr.op, ast.And)
    short_ret: tuple[ast.stmt, ...] = (ast.Return(value=ast.Constant(value=not is_and)),)
    rest_ret: tuple[ast.stmt, ...] = (ast.Return(value=rest_expr),)
    arm_body, default_body = (short_ret, rest_ret) if matched.negated == is_and else (rest_ret, short_ret)
    if match_idx == 0:
        return BooleanPredicateDispatchSite(subject=matched.subject, kind=matched.kind, arms=(matched.arm(arm_body),), default_body=default_body, is_whole_function=is_whole_return, test_nodes=(matched.test_node,), predicate_expr=expr)
    return BoolOpSuffixDispatchSite(subject=matched.subject, kind=matched.kind, arms=(matched.arm(arm_body),), default_body=default_body, is_whole_function=False, test_nodes=(matched.test_node,), predicate_expr=expr.values[match_idx], end_expr=expr.values[-1])

def _is_type_subscript_annotation(ann: ast.expr | None) -> bool:
    sub = as_ast(ann, ast.Subscript)
    if not sub:
        return False
    if name_id(sub.value) == 'type':
        return True
    attr = as_ast(sub.value, ast.Attribute)
    return bool(attr and attr.attr == 'type')

def _function_names_declared_as_class_objects(function: FunctionNode) -> frozenset[str]:
    cls_names: set[str] = set()
    pos = (*function.args.posonlyargs, *function.args.args)
    if pos and any((decorator_leaf_name(d) == 'classmethod' for d in function.decorator_list)):
        cls_names.add(pos[0].arg)
    for arg in (*pos, *function.args.kwonlyargs):
        if _is_type_subscript_annotation(arg.annotation):
            cls_names.add(arg.arg)
    for stmt in function.body:
        ann_stmt = as_ast(stmt, ast.AnnAssign)
        if ann_stmt and _is_type_subscript_annotation(ann_stmt.annotation):
            if (nm := name_id(ann_stmt.target)):
                cls_names.add(nm)
    return frozenset(cls_names)

def _extract_named_value_binding(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    if (tgt := single_assign_target(stmt)) and (nm := name_id(tgt)):
        assign_node = as_ast(stmt, ast.Assign)
        if assign_node:
            return (nm, assign_node.value)
    if (ann_node := as_ast(stmt, ast.AnnAssign)) and ann_node.value:
        if (nm := name_id(ann_node.target)):
            return (nm, ann_node.value)
    return None

def _is_ssa_dispatch_probe_rhs(rhs_val: ast.expr) -> bool:
    if _unpack_class_probe(rhs_val) or _unpack_family_members_target(rhs_val):
        return True
    return bool(_unpack_exact_class_members(rhs_val) or _unpack_tag_subject_and_attr(rhs_val))

def _substitute_ssa_expr(node: ast.expr, ssa_exprs: Mapping[str, ast.expr]) -> ast.expr:
    if (nm_node := as_ast(node, ast.Name)) and is_load_context(nm_node.ctx):
        return ssa_exprs.get(nm_node.id, node)
    if (un := as_ast(node, ast.UnaryOp)):
        new_op = _substitute_ssa_expr(un.operand, ssa_exprs)
        return node if new_op is un.operand else ast.copy_location(ast.UnaryOp(op=un.op, operand=new_op), node)
    if (bop := as_ast(node, ast.BoolOp)):
        new_vals = [_substitute_ssa_expr(v, ssa_exprs) for v in bop.values]
        same_vals = all((nv is ov for nv, ov in zip(new_vals, bop.values, strict=True)))
        return node if same_vals else ast.copy_location(ast.BoolOp(op=bop.op, values=new_vals), node)
    if (cmp_node := as_ast(node, ast.Compare)):
        new_lhs = _substitute_ssa_expr(cmp_node.left, ssa_exprs)
        new_comps = [_substitute_ssa_expr(c, ssa_exprs) for c in cmp_node.comparators]
        same_cmp = new_lhs is cmp_node.left and all((nc is oc for nc, oc in zip(new_comps, cmp_node.comparators, strict=True)))
        return node if same_cmp else ast.copy_location(ast.Compare(left=new_lhs, ops=list(cmp_node.ops), comparators=new_comps), node)
    if (call := as_ast(node, ast.Call)):
        new_fn = _substitute_ssa_expr(call.func, ssa_exprs)
        new_args = [_substitute_ssa_expr(a, ssa_exprs) for a in call.args]
        same_call = new_fn is call.func and all((na is oa for na, oa in zip(new_args, call.args, strict=True)))
        return node if same_call else ast.copy_location(ast.Call(func=new_fn, args=new_args, keywords=list(call.keywords)), node)
    return node

def _build_block_ssa_parse_test(container: Sequence[ast.stmt], index: int, class_object_names: frozenset[str]) -> tuple[Callable[[ast.expr], ParsedTypeTest | None], dict[str, int]]:
    prefix = container[:index]
    if not prefix:
        def _direct_parse(expr: ast.expr) -> ParsedTypeTest | None:
            parsed = _parse_type_test(expr)
            return parsed.upgraded_for_class_objects(class_object_names) if parsed else None
        return (_direct_parse, {})
    store_counts: dict[str, int] = {}
    for s in prefix:
        for nm in names_stored_in((s,)):
            store_counts[nm] = store_counts.get(nm, 0) + 1
    ssa_exprs: dict[str, ast.expr] = {}
    ssa_stmt_idx: dict[str, int] = {}
    for k, s in enumerate(prefix):
        pair = _extract_named_value_binding(s)
        if not pair:
            continue
        lhs_name, rhs_val = pair
        if store_counts.get(lhs_name, 0) != 1:
            continue
        if not names_loaded_in((rhs_val,)).isdisjoint(names_stored_in(prefix[k + 1:])):
            continue
        if _is_ssa_dispatch_probe_rhs(rhs_val):
            ssa_exprs[lhs_name] = rhs_val
            ssa_stmt_idx[lhs_name] = k
    def _contextual_parse(expr: ast.expr) -> ParsedTypeTest | None:
        has_ssa = bool(ssa_exprs) and bool(names_loaded_in((expr,)) & frozenset(ssa_exprs))
        target_expr = _substitute_ssa_expr(expr, ssa_exprs) if has_ssa else expr
        parsed = _parse_type_test(target_expr)
        if not parsed:
            return None
        if target_expr is not expr:
            parsed = replace(parsed, test_node=expr)
        return parsed.upgraded_for_class_objects(class_object_names)
    return (_contextual_parse, ssa_stmt_idx)

def _maybe_absorb_adjacent_dead_ssa_binding(function: FunctionNode, body: list[ast.stmt], container: list[ast.stmt], index: int, stmt: ast.If, site: DispatchSite, ssa_stmt_idx: Mapping[str, int]) -> DispatchSite:
    if index < 1 or not ssa_stmt_idx:
        return site
    replaced = site.replaced_ast_nodes()
    if not replaced or replaced[0] is not stmt:
        return site
    adj_vars = [nm for nm, k in ssa_stmt_idx.items() if k == index - 1]
    if len(adj_vars) != 1:
        return site
    dead_var = adj_vars[0]
    if any((dead_var in names_loaded_in(b) for b in (*(a.body for a in site.arms), site.default_body))):
        return site
    replaced_ids = {id(container[index - 1]), *(id(n) for n in replaced)}
    stack: list[ast.AST] = [function]
    while stack:
        cur = stack.pop()
        if id(cur) in replaced_ids:
            continue
        if (nm_node := as_ast(cur, ast.Name)) and is_load_context(nm_node.ctx):
            if nm_node.id == dead_var:
                return site
        stack.extend(ast.iter_child_nodes(cur))
    at_body_start = container is body and index == 1
    new_whole = at_body_start and (len(replaced) + 1) == len(body)
    return site.with_prepended_replaced_node(container[index - 1], new_whole)

def _find_dispatch_site_pass(function: FunctionNode, test_line: int, preferred_tested_names: frozenset[str]) -> DispatchSite | None:
    body = _body_without_docstring(function)
    used_local_names = _function_local_names(function)
    class_object_names = _function_names_declared_as_class_objects(function)
    children = _statement_list_children_with_fallthrough(body)
    elif_if_ids = frozenset(id(s.orelse[0]) for _c, _i, s, _l, _f in children if isinstance(s, ast.If) and len(s.orelse) == 1 and isinstance(s.orelse[0], ast.If) and s.orelse[0].col_offset == s.col_offset)
    for container, index, stmt, in_loop, ft_returns in children:
        if isinstance(stmt, ast.If) and (ast_node_covers_line(stmt.test, test_line) or (isinstance(stmt.test, ast.BoolOp) and any(ast_node_covers_line(v, test_line) for v in stmt.test.values))):
            ctx_parse, ssa_idx = _build_block_ssa_parse_test(container, index, class_object_names)
            if (ex := _extract_if_site(container, index, stmt, body, test_line, in_loop_body=in_loop, preferred_tested_names=preferred_tested_names, fallthrough_returns=ft_returns, used_local_names=used_local_names, parse_test=ctx_parse)) and ex.has_single_evaluation_subject():
                if id(stmt) in elif_if_ids:
                    if ex.replaced_ast_nodes() == (stmt,):
                        return ElifDispatchSite.wrapping(ex)
                    continue
                return _maybe_absorb_adjacent_dead_ssa_binding(function, body, container, index, stmt, ex, ssa_idx)
        if isinstance(stmt, ast.Match) and (stmt.lineno == test_line or any(c.pattern.lineno == test_line for c in stmt.cases)) and (ex := _extract_match_site(container, index, stmt, body, in_loop_body=in_loop, fallthrough_returns=ft_returns)) is not None and (not preferred_tested_names or bool(frozenset().union(*(_tested_leaf_names(a.tested_exprs) for a in ex.arms)) & preferred_tested_names)):
            return ex
        if isinstance(stmt, ast.Return) and isinstance((ret := stmt.value), ast.expr):
            is_whole = container is body and len(body) == 1
            if isinstance(ret, ast.IfExp) and ret.test.lineno <= test_line <= (ret.test.end_lineno or ret.test.lineno) and (ex := _extract_ternary_site(ret, is_whole, test_line=test_line, preferred_tested_names=preferred_tested_names)) is not None and ex.has_single_evaluation_subject():
                return ex
            if (ast_node_covers_line(ret, test_line) or (isinstance(ret, ast.BoolOp) and any(ast_node_covers_line(v, test_line) for v in ret.values))) and (ex := _extract_boolean_expr_site(ret, is_whole, test_line, preferred_tested_names=preferred_tested_names)) is not None and ex.has_single_evaluation_subject():
                return ex
    walked = list(ast.walk(function))
    branch_tests: set[int] = set()
    excluded_bare: set[int] = set()
    for node in walked:
        if isinstance(node, CONDITIONAL_BRANCH_NODES):
            branch_tests.add(id(node.test))
            excluded_bare.add(id(node.test))
            if isinstance(node.test, ast.BoolOp):
                excluded_bare.update(id(v) for v in node.test.values)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not) and _parse_type_test(node) is not None:
            excluded_bare.add(id(node.operand))
    for node in walked:
        if isinstance(node, ast.IfExp) and node.test.lineno <= test_line <= (node.test.end_lineno or node.test.lineno) and (ex := _extract_ternary_site(node, False, test_line=test_line, preferred_tested_names=preferred_tested_names)) is not None and ex.has_single_evaluation_subject():
            return ex
    for node in walked:
        if isinstance(node, ast.BoolOp) and any(ast_node_covers_line(v, test_line) for v in node.values) and (ex := _extract_boolean_expr_site(node, False, test_line=test_line, preferred_tested_names=preferred_tested_names)) is not None and ex.has_single_evaluation_subject() and (id(node) not in branch_tests or not ex.returns_constant_bool):
            return ex
    for node in walked:
        if isinstance(node, ast.expr) and id(node) not in excluded_bare and ast_node_covers_line(node, test_line) and _parse_type_test(node) is not None and (ex := _extract_boolean_expr_site(node, False, test_line=test_line, preferred_tested_names=preferred_tested_names)) is not None and ex.has_single_evaluation_subject():
            return ex
    return None

def find_dispatch_site(function: FunctionNode, test_line: int, *, preferred_tested_names: frozenset[str]=frozenset()) -> DispatchSite | None:
    return found if (found := _find_dispatch_site_pass(function, test_line, preferred_tested_names)) is not None or not preferred_tested_names else _find_dispatch_site_pass(function, test_line, frozenset())

def _function_declared_outer_scope_names(function: FunctionNode) -> tuple[frozenset[str], frozenset[str]]:
    global_names: set[str] = set()
    nonlocal_names: set[str] = set()
    stack: list[ast.AST] = list(function.body)
    while stack:
        if isinstance((node := stack.pop()), NestedScope.__args__):
            continue
        if isinstance(node, ast.Global):
            global_names.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            nonlocal_names.update(node.names)
        else:
            stack.extend(ast.iter_child_nodes(node))
    return (frozenset(global_names), frozenset(nonlocal_names))

def _body_mutated_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    names: set[str] = set()
    stack: list[ast.AST] = list(body)
    while stack:
        match (node := stack.pop()):
            case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n):
                names.add(n)
                continue
            case ast.Lambda():
                continue
            case ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                names.update(c.target.id for c in ast.walk(node) if isinstance(c, ast.NamedExpr) and isinstance(c.target, ast.Name))
                continue
            case ast.Name(id=n, ctx=ast.Store() | ast.Del()) | ast.AugAssign(target=ast.Name(id=n)) | ast.TypeAlias(name=ast.Name(id=n)):
                names.add(n)
            case ast.ExceptHandler(name=str() as n) | ast.MatchAs(name=str() as n) | ast.MatchStar(name=str() as n) | ast.MatchMapping(rest=str() as n):
                names.add(n)
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names.update(b for a in aliases if (b := (a.asname or a.name.partition('.')[0])) != '*')
        stack.extend(ast.iter_child_nodes(node))
    return frozenset(names)

def _function_local_names(function: FunctionNode) -> frozenset[str]:
    global_names, _ = _function_declared_outer_scope_names(function)
    return ({a.arg for a in ast.walk(function.args) if isinstance(a, ast.arg)} | _body_mutated_names(function.body)) - global_names

@dataclass(frozen=True)
class CapturedArgument:
    call_expr: str
    param_name: str
    @classmethod
    def passthrough(cls, name): return cls(call_expr=name, param_name=name)
@dataclass(frozen=True)
class OuterReceiverAlias:
    source_name: str
    param_name: str

def _site_comprehension_locals(function: FunctionNode, site: DispatchSite) -> frozenset[str]:
    if not site.test_nodes:
        return frozenset()
    target_ids = frozenset(id(n) for n in site.test_nodes)
    return frozenset(t.id for node in ast.walk(function) if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)) and any(id(sub) in target_ids for sub in ast.walk(node)) for gen in node.generators for t in ast.walk(gen.target) if isinstance(t, ast.Name) and isinstance(t.ctx, ast.Store))

def _outer_receiver_aliases(function: FunctionNode, site: DispatchSite, raw_bodies: Sequence[tuple[ast.stmt, ...]], enclosing_locals: frozenset[str]=frozenset()) -> tuple[OuterReceiverAlias, ...]:
    receiver = site.kind.receiver
    subject_name = site.subject.id if isinstance(site.subject, ast.Name) else None
    fn_locals = _function_local_names(function) | enclosing_locals | _site_comprehension_locals(function, site)
    if not (candidates := tuple((src for src in (receiver, 'cls' if receiver == 'self' else 'self') if src in fn_locals and src != subject_name))):
        return ()
    subject_dump = ast.dump(site.subject)
    referenced: set[str] = set()
    stack: list[ast.AST] = [stmt for body in raw_bodies for stmt in body]
    while stack:
        if isinstance((node := stack.pop()), ast.expr) and ast.dump(node) == subject_dump:
            continue
        if isinstance(node, ast.Name) and node.id in candidates:
            referenced.add(node.id)
            continue
        stack.extend(ast.iter_child_nodes(node))
    if not referenced:
        return ()
    used_names = set(fn_locals) | {n.id for b in raw_bodies for s in b for n in ast.walk(s) if isinstance(n, ast.Name)}
    aliases: list[OuterReceiverAlias] = []
    for src in candidates:
        if src in referenced:
            chosen = require_fresh_declaration_name('owner', used_names, kind='parameter', alternatives=('caller', 'other', 'host', 'context', f'outer_{src}'))
            used_names.add(chosen)
            aliases.append(OuterReceiverAlias(source_name=src, param_name=chosen))
    return tuple(aliases)

def _rewrite_subject_to_receiver(statements: tuple[ast.stmt, ...], subject: ast.expr, receiver: str, alias: str | None=None, outer_receiver_aliases: tuple[OuterReceiverAlias, ...]=()) -> tuple[ast.stmt, ...]:
    subject_dump = ast.dump(subject)
    outer_map = {item.source_name: item.param_name for item in outer_receiver_aliases}
    def _tr(node: ast.AST) -> ast.AST | None:
        if isinstance(node, ast.expr) and ast.dump(node) == subject_dump:
            return ast.Name(id=receiver, ctx=ast.Load())
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id == alias:
                return ast.Name(id=receiver, ctx=ast.Load())
            if node.id in outer_map:
                return ast.Name(id=outer_map[node.id], ctx=ast.Load())
        return None
    return _transform_stmts(statements, _tr)

def _iter_arm_scope_nodes(body: Sequence[ast.stmt]) -> list[tuple[ast.AST, bool]]:
    result: list[tuple[ast.AST, bool]] = []
    stack: list[tuple[ast.AST, bool]] = [(s, False) for s in reversed(body)]
    while stack:
        node, in_loop = stack.pop()
        result.append((node, in_loop))
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                stack.extend((c, in_loop) for c in (*node.decorator_list, *node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)))
                for declared_annotation in declared_annotations(node):
                    stack.append((declared_annotation, in_loop))
            case ast.ClassDef():
                stack.extend((c, in_loop) for c in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords)))
            case ast.Lambda():
                stack.extend((c, in_loop) for c in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)))
            case ast.GeneratorExp():
                if node.generators:
                    stack.append((node.generators[0].iter, in_loop))
            case ast.For() | ast.AsyncFor():
                stack.extend((*((c, in_loop) for c in reversed(node.orelse)), *((c, True) for c in reversed(node.body)), (node.iter, in_loop), (node.target, in_loop)))
            case ast.While():
                stack.extend((*((c, in_loop) for c in reversed(node.orelse)), *((c, True) for c in reversed(node.body)), (node.test, in_loop)))
            case _:
                stack.extend((c, in_loop) for c in reversed(list(ast.iter_child_nodes(node))))
    return result

def _has_top_level_yield(body: Sequence[ast.stmt]) -> bool:
    return any(isinstance(n, YIELD_EXPRESSION_NODES) for n, _ in _iter_arm_scope_nodes(body))

def _ensure_generator_body(body: tuple[ast.stmt, ...]) -> tuple[ast.stmt, ...]:
    if _has_top_level_yield(body):
        return body
    empty_yield = ast.Expr(value=ast.YieldFrom(value=ast.Tuple(elts=[], ctx=ast.Load())))
    return (empty_yield,) if len(body) == 1 and isinstance(body[0], ast.Pass) else (*body, empty_yield)

def _analyze_arm_bodies(function: FunctionNode, site: DispatchSite, rewritten_bodies: Sequence[tuple[ast.stmt, ...]], outer_receiver_aliases: tuple[OuterReceiverAlias, ...]=(), enclosing_locals: frozenset[str]=frozenset()) -> tuple[tuple[CapturedArgument, ...], bool]:
    fn_locals = _function_local_names(function) | enclosing_locals | _site_comprehension_locals(function, site)
    declared_outer = frozenset().union(*_function_declared_outer_scope_names(function))
    receiver = site.kind.receiver
    alias_to_source = {item.param_name: item.source_name for item in outer_receiver_aliases}
    captured: list[CapturedArgument] = []
    seen_captured: set[str] = set()
    uses_await = False
    reassigned = site.reassigned_targets
    for body in rewritten_bodies:
        if declared_outer and (rebound := sorted(declared_outer & _body_mutated_names(body))):
            raise NeedsInput(f"`{function.name}` rebinds `global`/`nonlocal` {', '.join(rebound)} inside a pushed arm", NeededInput.SOURCE_CHANGE)
        body_live_in = live_in_names(body) | (reassigned & names_loaded_in(body))
        for node, in_loop in _iter_arm_scope_nodes(body):
            if isinstance(node, LOOP_CONTROL_NODES) and not in_loop:
                raise NeedsInput(f'`{function.name}` uses `{type(node).__name__}` inside a type-test arm, which cannot be moved into a separate method', NeededInput.SOURCE_CHANGE)
            if isinstance(node, YIELD_EXPRESSION_NODES) and not site.is_yielding:
                raise NeedsInput(f'`{function.name}` uses `{type(node).__name__}` inside a type-test arm, which cannot be moved into a separate method', NeededInput.SOURCE_CHANGE)
            if isinstance(node, ast.Await):
                uses_await = True
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'super':
                raise NeedsInput(f'`{function.name}` calls `super()` inside a type-test arm', NeededInput.SOURCE_CHANGE)
        for stmt in body:
            for node in ast.walk(stmt):
                NeedsInput.fail_if(isinstance(node, SCOPE_DECLARATION_NODES), f'`{function.name}` uses `global`/`nonlocal` inside a type-test arm', NeededInput.SOURCE_CHANGE)
                match node:
                    case ast.Name(id=n, ctx=ast.Load()) if n in alias_to_source and n in body_live_in and n not in seen_captured:
                        seen_captured.add(n)
                        captured.append(CapturedArgument(call_expr=alias_to_source[n], param_name=n))
                    case ast.Name(id=n, ctx=ast.Load()) if n != receiver and n in fn_locals and n in body_live_in and n not in seen_captured:
                        seen_captured.add(n)
                        captured.append(CapturedArgument.passthrough(n))
                    case ast.Name(id=n, ctx=ast.Store() | ast.Del()) if n == receiver:
                        raise NeedsInput(f'`{function.name}` rebinds the tested subject `{ast.unparse(site.subject)}`', NeededInput.SOURCE_CHANGE)
                    case ast.AugAssign(target=ast.Name(id=n)) if not site.is_whole_function and n in fn_locals and n not in reassigned:
                        raise NeedsInput(f'`{function.name}` mutates outer local `{n}` inside a type-test arm', NeededInput.SOURCE_CHANGE)
    if site.checks_local_store_escapes and (escaping := escaping_local_stores(function, site.replaced_ast_nodes(), rewritten_bodies)):
        raise NeedsInput(f"`{function.name}` assigns outer local(s) {', '.join(escaping)} inside a dispatch arm", NeededInput.SOURCE_CHANGE)
    if uses_await and not isinstance(function, ast.AsyncFunctionDef):
        raise NeedsInput(f'`{function.name}` uses `await` outside an async function', NeededInput.PROOF)
    if site.is_yielding and (uses_await or isinstance(function, ast.AsyncFunctionDef)):
        raise NeedsInput(f'`{function.name}` is an async generator; `yield from` is not valid in async def', NeededInput.SOURCE_CHANGE)
    return (tuple(captured), uses_await)

def _unpack_union_annotations(expr: ast.expr) -> tuple[ast.expr, ...]:
    match expr:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return (*_unpack_union_annotations(left), *_unpack_union_annotations(right))
        case ast.Subscript(value=ast.Name(id='Union') | ast.Attribute(attr='Union'), slice=ast.Tuple(elts=elts)):
            return tuple(elts)
    return (expr,)

@dataclass(frozen=True, kw_only=True)
class FunctionEnclosure(ABC):
    def body_statements(self, module: ast.Module) -> list[ast.stmt]: return self._fn_body_statements(module)
    _fn_body_statements: object = None
    def receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return None
    def field_annotation(self, field_name: str) -> ast.expr | None:
        return None
    def enclosing_local_names(self) -> frozenset[str]:
        return frozenset()
    def enclosing_function_chain(self) -> tuple[FunctionNode, ...]:
        return ()
    def enclosing_receiver_annotation(self, function: FunctionNode, receiver: str) -> ast.expr | None:
        return None
    def enclosing_type_param_names(self) -> frozenset[str]:
        return frozenset()
    def class_receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return None
    def declaring_class_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return None
    def dispatch_kind_for_receiver(self, subject: ast.expr, first_param: str | None, function: FunctionNode, source_path: str, snapshot: CodemodSourceSnapshot) -> DispatchKind:
        declared = ProbeOwnerResolver.of(snapshot.parsed_module_for_source_path(source_path)).builder.path_of(subject).declared(snapshot.declared_receiver_typing)
        if isinstance(declared, DeclaredClassObject):
            return ClassDispatchKind()
        if isinstance(declared, DeclaredInstance):
            return InstanceDispatchKind()
        span = ReceiverSpan.of(source_path, subject)
        if isinstance((inferred := snapshot.type_checker.receiver_types((span,)).get(span)), InferredReceiverType):
            if inferred.instances:
                return InstanceDispatchKind()
            if inferred.families:
                return ClassDispatchKind()
        raise NeedsInput(f'cannot determine whether `{ast.unparse(subject)}` at {source_path}:{subject.lineno} is a class object (`type[...]`) or an instance', NeededInput.PROOF)

ModuleEnclosure = partial(FunctionEnclosure, _fn_body_statements=lambda module: module.body)
def _is_staticmethod(function: FunctionNode) -> bool:
    return any(isinstance(d, ast.Name) and d.id == 'staticmethod' for d in function.decorator_list)
@dataclass(frozen=True)
class StaticMethodEnclosure(FunctionEnclosure):
    owner: ResolvedClassTarget
    def body_statements(self, module): return self.owner.node.body
    def enclosing_type_param_names(self): return frozenset(TYPE_PARAMETERS.names(self.owner.node))
    def declaring_class_symbol(self, snapshot): return self.owner.required_symbol(snapshot)

@dataclass(frozen=True)
class ClassEnclosure(StaticMethodEnclosure):
    def receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return self.owner.required_symbol(snapshot)
    def field_annotation(self, field_name: str) -> ast.expr | None:
        return next((s.annotation for s in self.owner.node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name) and s.target.id == field_name), None)
    def class_receiver_symbol(self, snapshot: CodemodSourceSnapshot) -> str | None:
        return self.receiver_symbol(snapshot)
    def enclosing_receiver_annotation(self, function: FunctionNode, receiver: str) -> ast.expr | None:
        if not (pos := (*function.args.posonlyargs, *function.args.args)) or pos[0].arg != receiver:
            return None
        parts = [p for p in self.owner.qualname.split('.') if p]
        owner_expr: ast.expr = ast.Name(id=parts[0], ctx=ast.Load())
        for part in parts[1:]:
            owner_expr = ast.Attribute(value=owner_expr, attr=part, ctx=ast.Load())
        return ast.Subscript(value=ast.Name(id='type', ctx=ast.Load()), slice=owner_expr, ctx=ast.Load()) if any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in function.decorator_list) else owner_expr
    def dispatch_kind_for_receiver(self, subject: ast.expr, first_param: str | None, function: FunctionNode, source_path: str, snapshot: CodemodSourceSnapshot) -> DispatchKind:
        if isinstance(subject, ast.Name) and subject.id == first_param:
            return ClassDispatchKind() if any(isinstance(d, ast.Name) and d.id == 'classmethod' for d in function.decorator_list) else InstanceDispatchKind()
        return super().dispatch_kind_for_receiver(subject, first_param, function, source_path, snapshot)

@dataclass(frozen=True)
class NestedFunctionEnclosure(FunctionEnclosure):
    enclosing_functions: tuple[FunctionNode, ...]
    enclosing_class: StaticMethodEnclosure | None = None
    def body_statements(self, module: ast.Module) -> list[ast.stmt]:
        return self.enclosing_functions[-1].body
    def enclosing_local_names(self) -> frozenset[str]:
        return frozenset().union(*(_function_local_names(fn) for fn in self.enclosing_functions))
    def enclosing_function_chain(self) -> tuple[FunctionNode, ...]:
        return self.enclosing_functions
    def enclosing_receiver_annotation(self, function: FunctionNode, receiver: str) -> ast.expr | None:
        return None if self.enclosing_class is None or not self.enclosing_functions else self.enclosing_class.enclosing_receiver_annotation(self.enclosing_functions[0], receiver)
    def enclosing_type_param_names(self) -> frozenset[str]:
        names = set(self.enclosing_class.enclosing_type_param_names() if self.enclosing_class is not None else ())
        for fn in self.enclosing_functions:
            names.update(TYPE_PARAMETERS.names(fn))
        return frozenset(names)

def _find_child_function(statements: list[ast.stmt], name: str, *, test_line: int | None=None, search_nested_blocks: bool=False) -> FunctionNode | None:
    if len((cands := [s for s in ((s for _c, _i, s, _l in _statement_list_children(statements)) if search_nested_blocks else statements) if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == name])) == 1:
        return cands[0]
    if test_line is not None and len((hit := [fn for fn in cands if fn.lineno <= test_line <= (fn.end_lineno or fn.lineno)])) == 1:
        return hit[0]
    return None

def _declared_subject_annotation(subject: ast.expr, first_param: str | None, positional: tuple[ast.arg, ...], kwonlyargs: Sequence[ast.arg], enclosure: FunctionEnclosure) -> ast.expr | None:
    match subject:
        case ast.Name(id=name):
            if (arg := next((a for a in (*positional, *kwonlyargs) if a.arg == name), None)) is not None:
                return anns[0] if (anns := declared_annotations(arg)) else None
        case ast.Attribute(value=ast.Name(id=name), attr=field_name) if name == first_param:
            return enclosure.field_annotation(field_name)
    return None

def _subscript_element_annotations(container_annotation: ast.expr) -> tuple[ast.expr, ...]:
    elements: list[ast.expr] = []
    for branch in _unpack_union_annotations(container_annotation):
        if not isinstance(branch, ast.Subscript):
            return ()
        base_name = branch.value.id if isinstance(branch.value, ast.Name) else branch.value.attr if isinstance(branch.value, ast.Attribute) else None
        if base_name in ('list', 'List', 'Sequence', 'MutableSequence'):
            elements.append(branch.slice)
        elif base_name in ('tuple', 'Tuple'):
            match branch.slice:
                case ast.Tuple(elts=[elt, ast.Constant(value=Ellipsis)]):
                    elements.append(elt)
                case ast.Tuple(elts=elts) if elts and not any(isinstance(i, ast.Constant) and i.value is Ellipsis for i in elts):
                    elements.extend(elts)
                case _:
                    return ()
        else:
            return ()
    return tuple(elements)

def _resolve_subject_roots(snapshot: CodemodSourceSnapshot, resolver: AnsweredMethod, enclosure: FunctionEnclosure, function: FunctionNode, site: DispatchSite, parents: AstParentIndex, source_path: str) -> tuple[tuple[str, ...], ...]:
    positional = (*function.args.posonlyargs, *function.args.args)
    first_param = positional[0].arg if positional else None
    annotations: tuple[ast.expr, ...] = ()
    branches: list[tuple[str, ...]] = []
    if (direct_symbol := site.kind.direct_subject_symbol(resolver, source_path, site.subject, parents)) is not None:
        return ((direct_symbol,),)
    match site.subject:
        case ast.Name(id=name) if name == first_param:
            if (owner_symbol := enclosure.receiver_symbol(snapshot)) is not None:
                branches.append((owner_symbol,))
            elif (ann := _declared_subject_annotation(site.subject, first_param, positional, function.args.kwonlyargs, enclosure)) is not None:
                annotations = (ann,)
        case ast.Subscript(value=container_expr, slice=index_expr) if not isinstance(index_expr, ast.Slice):
            if (c_ann := _declared_subject_annotation(container_expr, first_param, positional, function.args.kwonlyargs, enclosure)) is not None:
                annotations = _subscript_element_annotations(c_ann)
        case _:
            if (ann := _declared_subject_annotation(site.subject, first_param, positional, function.args.kwonlyargs, enclosure)) is not None:
                annotations = (ann,)
    if not branches and annotations:
        for ann in annotations:
            for br in _unpack_union_annotations(ann):
                if (unwrapped := site.kind.unwrap_annotation(br)) is None or (sym := resolver.class_symbol(source_path, unwrapped, cast(dict[ast.AST, ast.AST], parents))) is None:
                    branches.clear()
                    break
                branches.append((sym,))
            else:
                continue
            break
    if not branches:
        parsed = snapshot.parsed_module_for_source_path(source_path)
        if isinstance(site.subject, ast.Name) and not parsed.fact(ModuleNodeIndex).bound_once(site.subject):
            raise NeedsInput(f'`{site.subject.id}` is bound more than once in `{function.name}`, so no single inferred type holds every value it reaches', NeededInput.PROOF)
        span = ReceiverSpan.of(source_path, site.subject)
        answer = snapshot.type_checker.receiver_types((span,)).get(span)
        classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
        if not isinstance(answer, InferredReceiverType) or not answer.classes:
            fallback_branches: list[tuple[str, ...]] = []
            match site.subject:
                case ast.Name() as subject_name if (call_spans := closed_parameter_call_argument_spans(snapshot, parsed, subject_name)) is not None:
                    call_answers = snapshot.type_checker.receiver_types(call_spans)
                    if all(isinstance(call_answers.get(cs), InferredReceiverType) and bool(cast(InferredReceiverType, call_answers[cs]).classes) for cs in call_spans):
                        for cs in call_spans:
                            cs_ans = cast(InferredReceiverType, call_answers[cs])
                            site.kind.require_inferred_compatible(cs_ans, ast.unparse(site.subject))
                            for conj in cs_ans.branch_conjunctions():
                                if not (scanned := tuple(s for s in conj if s in classes_by_symbol)):
                                    fallback_branches.clear()
                                    break
                                fallback_branches.append(scanned)
                            else:
                                continue
                            break
                case ast.Attribute(value=ast.Name() as root_name, attr=attr_name) if (call_spans := closed_parameter_call_argument_spans(snapshot, parsed, root_name)) is not None:
                    call_answers = snapshot.type_checker.receiver_types(call_spans)
                    typing_ctx = snapshot.declared_receiver_typing
                    if all(isinstance(call_answers.get(cs), InferredReceiverType) and bool(cast(InferredReceiverType, call_answers[cs]).classes) for cs in call_spans):
                        ok = True
                        for cs in call_spans:
                            for cls_sym in cast(InferredReceiverType, call_answers[cs]).classes:
                                if cls_sym not in classes_by_symbol or not (attr_syms := tuple(s for s in DeclaredInstance((cls_sym,)).attribute(typing_ctx, attr_name).class_symbols() if s in classes_by_symbol)):
                                    ok = False
                                    break
                                fallback_branches.extend((s,) for s in attr_syms)
                            if not ok:
                                fallback_branches.clear()
                                break
            if not fallback_branches:
                raise NeedsInput(f'`{ast.unparse(site.subject)}` has no declared or inferred scanned class family', NeededInput.SOURCE_CHANGE)
            branches.extend(fallback_branches)
        else:
            scanned_branches: list[tuple[str, ...]] = []
            for conj in answer.branch_conjunctions():
                NeedsInput.fail_if(not (scanned := tuple(s for s in conj if s in classes_by_symbol)), f'the type checker infers `{answer.spelled}` for `{ast.unparse(site.subject)}`, which includes classes outside the scanned repository', NeededInput.SOURCE_CHANGE)
                scanned_branches.append(scanned)
            site.kind.require_inferred_compatible(answer, ast.unparse(site.subject))
            branches.extend(scanned_branches)
    return tuple(dict.fromkeys(branches))

def _nearest_shared_ancestor(snapshot: CodemodSourceSnapshot, branches: Sequence[tuple[str, ...]]) -> str | None:
    index = snapshot.required_class_family_index
    if not branches:
        return None
    covered = [frozenset().union(*(frozenset((s, *index.ancestor_symbols(s))) for s in br if s in index.classes_by_symbol)) for br in branches]
    if any(not c for c in covered) or not (scanned := [s for s in frozenset.intersection(*covered) if s in index.classes_by_symbol]):
        return None
    return max(scanned, key=lambda s: (len(index.ancestor_symbols(s)), s))

def _module_binds_top_level(module: ast.Module, attr_name: str) -> bool:
    for stmt in module.body:
        match stmt:
            case ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.ClassDef(name=n) | ast.AnnAssign(target=ast.Name(id=n)) | ast.TypeAlias(name=ast.Name(id=n)) if n == attr_name:
                return True
            case ast.Assign(targets=targets) if any(isinstance(n, ast.Name) and n.id == attr_name for t in targets for n in ast.walk(t)):
                return True
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases) if any((a.asname or a.name.partition('.')[0]) == attr_name for a in aliases):
                return True
    return False

def _import_source_for_binding(snapshot: CodemodSourceSnapshot, source_module: ParsedModule, destination_file_path: str, name: str, expected: ModuleNominalBindingWitness, scanned_module_names: frozenset[str]) -> str | None:
    import_graph = snapshot.module_import_graph
    if len((targets := snapshot.source_index.targets_matching_repository_symbol(expected.qualified_name))) == 1:
        if (t := targets[0]).node_kind is AstTargetNodeKind.MODULE:
            return import_graph.required_module_import_source(importing_file_path=destination_file_path, imported_file_path=t.file_path, bound_name=name)
        return None if '.' in t.qualname else import_graph.required_import_source(importing_file_path=destination_file_path, imported_file_path=t.file_path, imported_name=t.qualname, bound_name=name)
    mod_name, sep, attr_name = expected.qualified_name.rpartition('.')
    if sep and mod_name in scanned_module_names and attr_name.isidentifier() and (imp_file := import_graph.unique_source_file_for_module_name(mod_name)) is not None and _module_binds_top_level(snapshot.parsed_module_for_source_path(imp_file.file_path).module, attr_name):
        return import_graph.required_import_source(importing_file_path=destination_file_path, imported_file_path=imp_file.file_path, imported_name=attr_name, bound_name=name)
    return _external_import_source_for_name(source_module.module, name, scanned_module_names)

def _imported_file_for_binding(snapshot: CodemodSourceSnapshot, expected: ModuleNominalBindingWitness, scanned_module_names: frozenset[str]) -> str | None:
    import_graph = snapshot.module_import_graph
    if len((targets := snapshot.source_index.targets_matching_repository_symbol(expected.qualified_name))) == 1:
        t = targets[0]
        return t.file_path if t.node_kind is AstTargetNodeKind.MODULE or '.' not in t.qualname else None
    mod_name, sep, attr_name = expected.qualified_name.rpartition('.')
    if sep and mod_name in scanned_module_names and attr_name.isidentifier() and (imp_file := import_graph.unique_source_file_for_module_name(mod_name)) is not None and _module_binds_top_level(snapshot.parsed_module_for_source_path(imp_file.file_path).module, attr_name):
        return imp_file.file_path
    return None

def _annotation_loaded_names(body: tuple[ast.stmt, ...]) -> frozenset[str]:
    names: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            match node:
                case ast.AnnAssign(annotation=ann) | ast.arg(annotation=ann) if ann is not None:
                    names.update(names_loaded_in((ann,)))
                case ast.FunctionDef(returns=ret) | ast.AsyncFunctionDef(returns=ret) if ret is not None:
                    names.update(names_loaded_in((ret,)))
    return frozenset(names)

def _strip_cyclic_local_annotations(body: tuple[ast.stmt, ...], cyclic_names: frozenset[str]) -> tuple[ast.stmt, ...]:
    if not cyclic_names:
        return body
    def _strip(node: ast.AST) -> ast.AST | None:
        if isinstance(node, ast.AnnAssign):
            for optional_value in optional_values(node):
                if names_loaded_in((node.annotation,)) & cyclic_names:
                    return ast.copy_location(ast.Assign(targets=[node.target], value=cast(ast.expr, _transform_ast(optional_value, _strip, stop_types=(ast.ClassDef,)))), node)
        return None
    return _transform_stmts(body, _strip, stop_types=(ast.ClassDef,))

def _forward_unimportable_consumer_globals(snapshot: CodemodSourceSnapshot, source_module: ParsedModule, source_line: int, function: FunctionNode, receiver: str, enclosing_locals: frozenset[str], captured_args: tuple[CapturedArgument, ...], targets_and_bodies: Sequence[tuple[ResolvedClassTarget, tuple[ast.stmt, ...]]], *, forward_unindexed_module_globals: bool=False) -> tuple[tuple[CapturedArgument, ...], frozenset[str]]:
    bindings, import_graph = snapshot.module_binding_proof, snapshot.module_import_graph
    scanned_module_names = frozenset(import_graph.source_files_by_module_name)
    classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
    source_module_class_names = frozenset(idx.simple_name for idx in classes_by_symbol.values() if idx.file_path == source_module.file_path)
    existing_params = frozenset((receiver, *(arg.param_name for arg in captured_args)))
    all_body_bound = frozenset().union(*(body_bound_names(b) for _, b in targets_and_bodies))
    function_locals = enclosing_locals | body_bound_names(tuple(function.body))
    source_top_level = frozenset(n for n in body_bound_names(tuple(source_module.module.body)) if n not in builtins.__dict__) if forward_unindexed_module_globals else frozenset()
    forwarded_names: set[str] = set()
    forbidden_forwarded_names: set[str] = set()
    for dest, body in targets_and_bodies:
        if dest.file_path == source_module.file_path:
            continue
        dest_module = snapshot.parsed_module_for_source_path(dest.file_path)
        dest_mod_name = import_graph.module_name_for_file_path(dest.file_path)
        dest_end_line = max((s.end_lineno or s.lineno for s in dest_module.module.body), default=dest.node.lineno) + 1
        for name in names_loaded_in(body) - (existing_params | body_bound_names(body)):
            ref = ast.Name(id=name, ctx=ast.Load())
            if (expected := bindings.reference_or_builtin_witness_at(source_module, ref, line=source_line)) is None:
                if name in source_top_level:
                    forwarded_names.add(name)
                    if name.startswith('_') or name in source_module_class_names:
                        forbidden_forwarded_names.add(name)
                continue
            if bindings.reference_or_builtin_witness_at(dest_module, ref, line=dest_end_line) is not None or (dest_mod_name is not None and expected.qualified_name == f'{dest_mod_name}.{name}' and _module_binds_top_level(dest_module.module, name)):
                continue
            if (imp_file := _imported_file_for_binding(snapshot, expected, scanned_module_names)) is not None and import_graph.import_would_create_cycle(importing_file_path=dest.file_path, imported_file_path=imp_file):
                forwarded_names.add(name)
                if name.startswith('_') or expected.qualified_name in classes_by_symbol:
                    forbidden_forwarded_names.add(name)
    if not forwarded_names:
        return (captured_args, frozenset())
    frozen_forwarded = frozenset(forwarded_names)
    stripped_bodies = tuple(_strip_cyclic_local_annotations(b, frozen_forwarded) for _, b in targets_and_bodies)
    remaining_annotations = frozenset().union(*(_annotation_loaded_names(b) for b in stripped_bodies))
    remaining_loads = frozenset().union(*(names_loaded_in(b) for b in stripped_bodies))
    extra_captures = tuple(CapturedArgument.passthrough(n) for n in sorted(forwarded_names) if n in remaining_loads and n not in existing_params and n not in all_body_bound and n not in function_locals and n not in remaining_annotations)
    if (forbidden := tuple(a.param_name for a in extra_captures if a.param_name in forbidden_forwarded_names)):
        raise NeedsInput(f"pushing `{function.name}` would forward class or private module binding(s) ({', '.join(forbidden)}) as positional parameters to work around an import cycle; break the module cycle or move the consumer helper onto its owner instead", NeededInput.SOURCE_CHANGE)
    if len(extra_captures) > MAX_CYCLE_BREAKING_FORWARDED_GLOBALS:
        raise NeedsInput(f"pushing `{function.name}` would inject {len(extra_captures)} cycle-breaking foreign bindings ({', '.join(a.param_name for a in extra_captures)}) as positional parameters (limit {MAX_CYCLE_BREAKING_FORWARDED_GLOBALS}); break the module cycle first", NeededInput.SOURCE_CHANGE)
    return ((*captured_args, *extra_captures), frozen_forwarded)

def _cross_module_imports_for_body(snapshot: CodemodSourceSnapshot, source_module: ParsedModule, source_line: int, destination: ResolvedClassTarget, body: tuple[ast.stmt, ...], local_exclusions: frozenset[str], rationale: str) -> tuple[ModuleImportMutation, ...]:
    if source_module.file_path == destination.file_path:
        return ()
    bindings, import_graph = snapshot.module_binding_proof, snapshot.module_import_graph
    scanned_module_names = frozenset(import_graph.source_files_by_module_name)
    dest_module = snapshot.parsed_module_for_source_path(destination.file_path)
    excluded = local_exclusions | body_bound_names(body)
    dest_end_line = max((next(iter(end_line_numbers(s)), s.lineno) for s in dest_module.module.body), default=destination.node.lineno) + 1
    dest_mod_name = import_graph.module_name_for_file_path(destination.file_path)
    imports: list[ModuleImportMutation] = []
    for name in sorted(names_loaded_in(body) - excluded):
        ref = ast.Name(id=name, ctx=ast.Load())
        if (expected := bindings.reference_or_builtin_witness_at(source_module, ref, line=source_line)) is None:
            if name in builtins.__dict__:
                continue
            raise NeedsInput(f'free name `{name}` in {source_module.file_path} has no proved cross-module import for {destination.file_path}', NeededInput.SOURCE_CHANGE)
        if (actual := bindings.reference_or_builtin_witness_at(dest_module, ref, line=dest_end_line)) is not None:
            if actual.qualified_name != expected.qualified_name:
                raise NeedsInput(f'`{name}` is `{actual.qualified_name}` in {destination.file_path}, not `{expected.qualified_name}`', NeededInput.SOURCE_CHANGE)
            continue
        if dest_mod_name is not None and expected.qualified_name == f'{dest_mod_name}.{name}' and _module_binds_top_level(dest_module.module, name):
            continue
        if (import_source := _import_source_for_binding(snapshot, source_module, destination.file_path, name, expected, scanned_module_names)) is None:
            raise NeedsInput(f'`{expected.qualified_name}` has no single scanned declaration to import', NeededInput.PROOF)
        if (extra_deps := import_graph.introduced_external_roots_for_import_source(importing_file_path=destination.file_path, import_source=import_source)):
            raise NeedsInput(f"importing `{name}` into {destination.file_path} would introduce external dependency {', '.join(extra_deps)}", NeededInput.SOURCE_CHANGE)
        imports.append(ModuleImportMutation.from_source(file_path=destination.file_path, import_source=import_source, rationale=rationale))
    return tuple(imports)

def _is_bound_before_line(module: ast.Module, name: str, line: int) -> bool:
    for stmt in module.body:
        if stmt.lineno >= line:
            break
        match stmt:
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases) if any((a.asname or a.name.split('.', 1)[0]) == name for a in aliases):
                return True
            case ast.ClassDef(name=n) | ast.FunctionDef(name=n) | ast.AsyncFunctionDef(name=n) | ast.AnnAssign(target=ast.Name(id=n)) | ast.TypeAlias(name=ast.Name(id=n)) if n == name:
                return True
            case ast.Assign(targets=targets) if any(isinstance(t, ast.Name) and t.id == name for t in targets):
                return True
    return False

def _module_typevar_names(module: ast.Module) -> frozenset[str]:
    ctors = frozenset(('TypeVar', 'ParamSpec', 'TypeVarTuple'))
    names: set[str] = set()
    for stmt in module.body:
        match stmt:
            case ast.Assign(targets=[ast.Name(id=b)], value=ast.Call(func=ast.Name(id=c) | ast.Attribute(attr=c))) if c in ctors:
                names.add(b)
            case ast.AnnAssign(target=ast.Name(id=b), value=ast.Call(func=ast.Name(id=c) | ast.Attribute(attr=c))) if c in ctors:
                names.add(b)
    return frozenset(names)

def _contains_forward_ref_string(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant(value=str()):
            return True
        case ast.Subscript(value=ast.Name(id='Literal') | ast.Attribute(attr='Literal')):
            return False
    return any(_contains_forward_ref_string(c) for c in ast.iter_child_nodes(expr) if isinstance(c, ast.expr))

def _function_has_yield(function: FunctionNode) -> bool:
    stack: list[ast.AST] = list(function.body)
    while stack:
        if isinstance((node := stack.pop()), YIELD_EXPRESSION_NODES):
            return True
        if not isinstance(node, NestedScope.__args__):
            stack.extend(ast.iter_child_nodes(node))
    return False

def _external_import_source_for_name(module: ast.Module, name: str, scanned_module_names: frozenset[str]) -> str | None:
    for stmt in module.body:
        match stmt:
            case ast.Import(names=aliases):
                for a in aliases:
                    if (a.asname or a.name.split('.', 1)[0]) == name:
                        return None if a.name in scanned_module_names or a.name.split('.', 1)[0] in scanned_module_names else (f'import {a.name} as {a.asname}' if a.asname else f'import {a.name}')
            case ast.ImportFrom(module=mod_name, names=aliases, level=0) if mod_name is not None and mod_name != '__future__':
                for a in aliases:
                    if a.name != '*' and (a.asname or a.name) == name:
                        return None if mod_name in scanned_module_names or mod_name.split('.', 1)[0] in scanned_module_names else (f'from {mod_name} import {a.name} as {a.asname}' if a.asname else f'from {mod_name} import {a.name}')
    return None

def _parameter_annotation_in_scope(function: FunctionNode, enclosing_functions: tuple[FunctionNode, ...], name: str) -> ast.expr | None:
    for fn in (function, *reversed(enclosing_functions)):
        for arg in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs):
            if arg.arg == name:
                return arg.annotation
        if any(vp.arg == name for vp in variadic_parameters(fn.args)):
            return None
        ann_cands: list[ast.expr] = []
        assigned_without_ann = False
        for _c, _i, stmt, _l in _statement_list_children(fn.body):
            match stmt:
                case ast.AnnAssign(target=ast.Name(id=tn), annotation=ann) if tn == name:
                    ann_cands.append(ann)
                case ast.Assign(targets=targets) if any(isinstance(n, ast.Name) and n.id == name for t in targets for n in ast.walk(t)):
                    assigned_without_ann = True
        if ann_cands:
            return ann_cands[0] if len({ast.dump(a) for a in ann_cands}) == 1 else None
        if assigned_without_ann:
            return None
    return None

@dataclass(frozen=True)
class ResolvedMethodAnnotations:
    param_annotations: tuple[tuple[str, ast.expr], ...] = ()
    return_annotation: ast.expr | None = None
    import_edits: tuple[ModuleImportMutation, ...] = ()
    type_parameters: tuple[ast.type_param, ...] = ()
    def preserving_tuple_item(self, parameters: tuple[str, ...], bodies: Sequence[tuple[ast.stmt, ...]]) -> ResolvedMethodAnnotations:
        if self.return_annotation is not None:
            return self
        returned_names: set[str] = set()
        for body in bodies:
            returns = tuple(ast_within(body, ast.Return))
            if len(body) != 1 or len(returns) != 1 or (elts := _SequenceDisplay.decoded(returns[0].value).tuple_elements) is None:
                return self
            if not elts:
                continue
            if len(elts) != 1 or not isinstance(elts[0], ast.Name):
                return self
            returned_names.add(elts[0].id)
        if len(returned_names) != 1 or (item_name := returned_names.pop()) not in parameters:
            return self
        annotations, type_params = self.param_map, self.type_parameters
        if item_name not in annotations:
            occupied = set(parameters) | {n.id for node in (*self.annotation_nodes(), *(s for b in bodies for s in b)) for n in ast_within(ast.walk(node), ast.Name)}
            type_name, suffix = 'Item', 0
            while type_name in occupied:
                suffix += 1
                type_name = f'Item{suffix}'
            annotations[item_name] = ast.Name(id=type_name, ctx=ast.Load())
            type_params = (ast.TypeVar(name=type_name, bound=None),)
        return replace(self, param_annotations=tuple(annotations.items()), return_annotation=ast.parse(f'tuple[{ast.unparse(annotations[item_name])}, ...]', mode='eval').body, type_parameters=type_params)
    @property
    def param_map(self) -> dict[str, ast.expr]:
        return dict(self.param_annotations)
    def annotation_nodes(self) -> tuple[ast.expr, ...]:
        return (*(ann for _, ann in self.param_annotations), *((self.return_annotation,) if self.return_annotation is not None else ()))
    @classmethod
    def for_push(cls, snapshot: CodemodSourceSnapshot, source_module: ParsedModule, source_line: int, enclosure: FunctionEnclosure, function: FunctionNode, outer_receiver_aliases: tuple[OuterReceiverAlias, ...], captured_args: tuple[CapturedArgument, ...], destinations: Sequence[ResolvedClassTarget], *, propagates_function_return_type: bool, is_void_method: bool, constant_bool_return: bool=False, insertion_line: int | None=None, rationale: str) -> ResolvedMethodAnnotations:
        bindings = snapshot.module_binding_proof
        scanned_module_names = frozenset(snapshot.module_import_graph.source_files_by_module_name)
        enclosing_chain = enclosure.enclosing_function_chain()
        forbidden = frozenset(TYPE_PARAMETERS.names(function)) | enclosure.enclosing_type_param_names() | _module_typevar_names(source_module.module)
        def resolve_expr(expr: ast.expr) -> tuple[ast.expr, dict[tuple[str, str], ModuleImportMutation]] | None:
            if _contains_forward_ref_string(expr):
                return None
            names = sorted(names_loaded_in((expr,)))
            if any(n in forbidden for n in names):
                return None
            needed: dict[tuple[str, str], ModuleImportMutation] = {}
            for name in names:
                ref = ast.Name(id=name, ctx=ast.Load())
                if (expected := bindings.reference_or_builtin_witness_at(source_module, ref, line=source_line)) is None:
                    if name in builtins.__dict__:
                        continue
                    return None
                if is_typing_self_qualified_name(expected.qualified_name) or (not destinations and insertion_line is not None and not _has_future_annotations(source_module.module) and name not in builtins.__dict__ and not _is_bound_before_line(source_module.module, name, insertion_line)):
                    return None
                for dest in destinations:
                    dest_mod = snapshot.parsed_module_for_source_path(dest.file_path)
                    future_ann = _has_future_annotations(dest_mod.module)
                    probe_line = dest_mod.module.body[-1].end_lineno or dest_mod.module.body[-1].lineno if future_ann and dest_mod.module.body else dest.node.lineno
                    if (actual := bindings.reference_or_builtin_witness_at(dest_mod, ref, line=probe_line)) is not None:
                        if actual.qualified_name != expected.qualified_name or (not future_ann and name not in builtins.__dict__ and not _is_bound_before_line(dest_mod.module, name, dest.node.lineno)):
                            return None
                        continue
                    if dest.file_path == source_module.file_path:
                        return None
                    try:
                        imp_src = _import_source_for_binding(snapshot, source_module, dest.file_path, name, expected, scanned_module_names)
                    except ValueError:
                        return None
                    if not imp_src or snapshot.module_import_graph.introduced_external_roots_for_import_source(importing_file_path=dest.file_path, import_source=imp_src):
                        return None
                    if (imp_file := _imported_file_for_binding(snapshot, expected, scanned_module_names)) and snapshot.module_import_graph.import_would_create_cycle(importing_file_path=dest.file_path, imported_file_path=imp_file):
                        return None
                    needed.setdefault((dest.file_path, imp_src), ModuleImportMutation.from_source(file_path=dest.file_path, import_source=imp_src, rationale=rationale))
            return (expr, needed)
        all_imports: dict[tuple[str, str], ModuleImportMutation] = {}
        alias_by_param = {item.param_name: item.source_name for item in outer_receiver_aliases}
        resolved_params: list[tuple[str, ast.expr]] = []
        for arg in captured_args:
            if (outer_src := alias_by_param.get(arg.param_name)) is not None:
                cand = _parameter_annotation_in_scope(function, enclosing_chain, outer_src) or enclosure.enclosing_receiver_annotation(function, outer_src)
            else:
                cand = _parameter_annotation_in_scope(function, enclosing_chain, arg.call_expr)
            if cand is not None and (res := resolve_expr(cand)) is not None:
                resolved_params.append((arg.param_name, res[0]))
                for k, m in res[1].items():
                    all_imports.setdefault(k, m)
        ret_cand: ast.expr | None = ast.Constant(value=None) if is_void_method else function.returns if propagates_function_return_type and function.returns is not None and not _function_has_yield(function) else ast.Name(id='bool', ctx=ast.Load()) if constant_bool_return else None
        resolved_return: ast.expr | None = None
        if ret_cand is not None and (res := resolve_expr(ret_cand)) is not None:
            resolved_return = res[0]
            for k, m in res[1].items():
                all_imports.setdefault(k, m)
        return cls(tuple(resolved_params), resolved_return, tuple(all_imports.values()))

def _function_signature_param_names(args: ast.arguments) -> tuple[str, ...]:
    return tuple(a.arg for a in (*(*args.posonlyargs, *args.args)[1:], *variadic_parameters(args), *args.kwonlyargs))

def _function_signature_default_exprs(args: ast.arguments) -> tuple[ast.expr, ...]:
    return (*args.defaults, *(d for d in args.kw_defaults if isinstance(d, ast.expr)))

def _forward_call_arguments(args: ast.arguments) -> tuple[list[ast.expr], list[ast.keyword]]:
    call_args: list[ast.expr] = [*(ast.Name(id=a.arg, ctx=ast.Load()) for a in (*args.posonlyargs, *args.args)[1:]), *(ast.Starred(value=ast.Name(id=v.arg, ctx=ast.Load()), ctx=ast.Load()) for v in vararg_parameters(args))]
    call_kws = [*(ast.keyword(arg=k.arg, value=ast.Name(id=k.arg, ctx=ast.Load())) for k in args.kwonlyargs), *(ast.keyword(arg=None, value=ast.Name(id=k.arg, ctx=ast.Load())) for k in kwarg_parameters(args))]
    return (call_args, call_kws)

def _render_method_with_signature(decorators: Sequence[str], receiver: str, method_name: str, fn_args: ast.arguments, body: tuple[ast.stmt, ...], *, is_async: bool, param_annotations: Mapping[str, ast.expr]={}, return_annotation: ast.expr | None=None) -> str:
    cloned = copy.deepcopy(fn_args)
    if (pos := (*cloned.posonlyargs, *cloned.args)):
        pos[0].arg, pos[0].annotation = receiver, None
    for arg in (*pos[1:], *cloned.kwonlyargs, *variadic_parameters(cloned)):
        arg.annotation = param_annotations.get(arg.arg)
    rendered = ast.unparse(ast.fix_missing_locations((ast.AsyncFunctionDef if is_async else ast.FunctionDef)(name=method_name, args=cloned, body=[copy.deepcopy(s) for s in body], decorator_list=[], returns=copy.deepcopy(return_annotation) if return_annotation is not None else None, type_params=[])))
    return rendered if not decorators else '\n'.join((*decorators, rendered))

def _render_method(kind: DispatchKind, method_name: str, params: tuple[str, ...], body: tuple[ast.stmt, ...], *, is_async: bool, docstring: str | None=None, param_annotations: Mapping[str, ast.expr]={}, return_annotation: ast.expr | None=None, type_parameters: tuple[ast.type_param, ...]=()) -> str:
    type_suffix = f"[{', '.join(ast.unparse(p) for p in type_parameters)}]" if type_parameters else ''
    sig_params = ', '.join((kind.receiver, *(n if (ann := param_annotations.get(n)) is None else f'{n}: {ast.unparse(ann)}' for n in params)))
    lines = [*kind.decorators, f"{('async def' if is_async else 'def')} {method_name}{type_suffix}({sig_params}){('' if return_annotation is None else f' -> {ast.unparse(return_annotation)}')}:"]
    if docstring:
        lines.append(f'    """{docstring}"""')
    lines.extend(f'    {raw}' if raw else '' for stmt in body for raw in ast.unparse(ast.fix_missing_locations(stmt)).splitlines())
    return '\n'.join(lines)

def _is_pass_only_class_body(node: ast.ClassDef) -> bool:
    return isinstance(node.body[-1], ast.Pass) and (len(node.body) == 1 or (len(node.body) == 2 and _is_docstring_stmt(node.body[0])))

def _class_append_edits(file_path: str, geometry: SourceTextGeometry, node: ast.ClassDef, member_source: str, *, member_names: tuple[str, ...], rationale: str) -> tuple[PhysicalSourceEdit, ...]:
    last = node.body[-1]
    start, end = geometry.required_node_offsets(last)
    last_end_line = geometry.line_number_for_offset(max(0, end - 1))
    logical_lines = geometry.logical_lines
    indent = ' ' * last.col_offset
    if last.lineno == node.lineno or last_end_line < 1 or last_end_line > len(logical_lines) or not logical_lines[last_end_line - 1].endswith('\n'):
        if _is_pass_only_class_body(node):
            span = (start, end, '\n'.join(f'{indent}{l}' if i > 0 and l else l for i, l in enumerate(member_source.splitlines())))
        else:
            span = (end, end, ''.join(f'\n{indent}{l}' if l else '\n' for l in ('', *member_source.splitlines())))
        return tuple(geometry.physical_edits(file_path=file_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=span[0], end_offset=span[1], replacement_source=span[2]),), rationale=rationale))
    body_lines = tuple(f'{indent}{l}\n' if l else '\n' for l in member_source.splitlines())
    if _is_pass_only_class_body(node):
        return (SourceSpanDeletion(file_path=file_path, span=SourceLineSpan(last.lineno, last.lineno), rationale=rationale), SourceInsertion(file_path=file_path, insertion_line=last.lineno + 1, inserted_lines=body_lines, leading_boundary=SourceInsertionBoundary.PRESERVE, layer=SourceInsertionLayer.CLASS_MEMBER, declared_member_names=member_names, enclosing_header_lines=(node.lineno,), rationale=rationale))
    while last_end_line < len(logical_lines):
        nxt = logical_lines[last_end_line]
        stripped = nxt.lstrip(' \t')
        if not stripped.startswith('#') or not nxt.endswith('\n') or len(nxt) - len(stripped) <= node.col_offset:
            break
        last_end_line += 1
    return (SourceInsertion(file_path=file_path, insertion_line=last_end_line + 1, inserted_lines=('\n', *body_lines), leading_boundary=SourceInsertionBoundary.ONE_BLANK_LINE, layer=SourceInsertionLayer.CLASS_MEMBER, declared_member_names=member_names, enclosing_header_lines=(node.lineno,), rationale=rationale),)

@dataclass(frozen=True)
class ResolvedTargetArm:
    targets: tuple[ResolvedClassTarget, ...]
    symbols: tuple[str, ...]
    body: tuple[ast.stmt, ...]
    exact: bool

@dataclass(frozen=True, kw_only=True)
class TargetBaseSelection(ABC):
    def preferred_tested_names(self, snapshot: CodemodSourceSnapshot) -> frozenset[str]: return self._fn_preferred_tested_names(self, snapshot) if self._fn_preferred_tested_names is not None else frozenset()
    _fn_resolver_class: object = None
    _fn_select_base: object = None
    _state: tuple[object, ...] = ()
    _fn_preferred_tested_names: object = None
    def resolver_class(self, snapshot: CodemodSourceSnapshot) -> ResolvedClassTarget: return self._fn_resolver_class(self, snapshot)
    def select_base(self, snapshot: CodemodSourceSnapshot, subject_roots: tuple[tuple[str, ...], ...], arms: Sequence[TypeTestArm], resolved_arm_symbols: Sequence[tuple[str, ...]], spelled_subject: str) -> tuple[ResolvedClassTarget, str]: return self._fn_select_base(self, snapshot, subject_roots, arms, resolved_arm_symbols, spelled_subject)
    def __call__(self): return self

def _explicitbaseselection_preferred_tested_names(self, snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    try:
        symbol = self.resolver_class(snapshot).required_symbol(snapshot)
    except ValueError:
        return frozenset()
    index = snapshot.required_class_family_index
    family = (symbol, *index.descendant_symbols(symbol))
    return frozenset(i.rsplit('.', 1)[-1] for i in (*family, *(a for m in family for a in index.ancestor_symbols(m))))
def _explicitbaseselection_select_base(self, snapshot: CodemodSourceSnapshot, subject_roots: tuple[tuple[str, ...], ...], arms: Sequence[TypeTestArm], resolved_arm_symbols: Sequence[tuple[str, ...]], spelled_subject: str) -> tuple[ResolvedClassTarget, str]:
    resolved = self.resolver_class(snapshot)
    return (resolved, resolved.required_symbol(snapshot))
def ExplicitBaseSelection(target: SourceRewriteTarget) -> TargetBaseSelection: return TargetBaseSelection(_state=(target,), _fn_resolver_class=lambda self, snapshot: ResolvedClassTarget.from_rewrite_target(snapshot, self._state[0]), _fn_preferred_tested_names=_explicitbaseselection_preferred_tested_names, _fn_select_base=_explicitbaseselection_select_base)
def _sharedancestorbaseselection_resolver_class(self, snapshot: CodemodSourceSnapshot) -> ResolvedClassTarget:
    classes = snapshot.required_class_family_index.classes_by_symbol
    decl = classes[NeedsInput.require_some(next(iter(classes), None), 'scan has no declared classes', NeededInput.SOURCE_CHANGE)]
    return ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname))
def _sharedancestorbaseselection_select_base(self, snapshot: CodemodSourceSnapshot, subject_roots: tuple[tuple[str, ...], ...], arms: Sequence[TypeTestArm], resolved_arm_symbols: Sequence[tuple[str, ...]], spelled_subject: str) -> tuple[ResolvedClassTarget, str]:
    tested_symbols = tuple(s for arm_syms in resolved_arm_symbols for s in arm_syms)
    index = snapshot.required_class_family_index
    shared_base = _nearest_shared_ancestor(snapshot, (*subject_roots, *((s,) for s in tested_symbols)))
    if shared_base is None and (subject_base := _nearest_shared_ancestor(snapshot, subject_roots)) is not None:
        family = frozenset((subject_base, *index.descendant_symbols(subject_base)))
        if tested_symbols and all(any(t in (m, *index.ancestor_symbols(m)) for m in family) for t in tested_symbols):
            shared_base = subject_base
    if shared_base is None and len(subject_roots) >= 2 and tested_symbols:
        branch_families = [frozenset.intersection(*(frozenset((s, *index.descendant_symbols(s))) for s in br)) for br in subject_roots]
        subject_family = frozenset().union(*branch_families)
        if all(any(t in (m, *index.ancestor_symbols(m)) for m in subject_family) for t in tested_symbols) and (uncovered := [br for br, members in zip(subject_roots, branch_families, strict=True) if not all(any(m in arm_syms if arm.exact else any(t in (m, *index.ancestor_symbols(m)) for t in arm_syms) for arm, arm_syms in zip(arms, resolved_arm_symbols, strict=True)) for m in members)]):
            shared_base = _nearest_shared_ancestor(snapshot, uncovered)
    NeedsInput.fail_if(shared_base is None, f'`{spelled_subject}` and its tested classes share no scanned base class', NeededInput.SOURCE_CHANGE)
    decl = index.classes_by_symbol[shared_base]
    return (ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)), shared_base)
SharedAncestorBaseSelection = TargetBaseSelection(_fn_resolver_class=_sharedancestorbaseselection_resolver_class, _fn_select_base=_sharedancestorbaseselection_select_base)
@dataclass(frozen=True)
class BaseReorderPlan:
    target: ResolvedClassTarget
    symbol: str
    new_base_order: tuple[int, ...]
@dataclass(frozen=True)
class PrecedenceOverridePlan:
    target: ResolvedClassTarget
    symbol: str
    winner_target: ResolvedClassTarget
    winner_symbol: str
    expected_arm: int
    import_source: str | None = None
    def import_mutations(self, rationale): return () if self.import_source is None else (ModuleImportMutation.from_source(file_path=self.target.file_path, import_source=self.import_source, rationale=rationale),)
@dataclass(frozen=True)
class _MroDispatchPlan:
    super_safe_arms: frozenset[int] = frozenset()
    base_reorders: tuple[BaseReorderPlan, ...] = ()
    precedence_overrides: tuple[PrecedenceOverridePlan, ...] = ()
    exact_base_arm_idx: int | None = None
    default_override_targets: tuple[ResolvedClassTarget, ...] = ()
    def base_body_for(self, arms, default_body): return arms[self.exact_base_arm_idx].body if self.exact_base_arm_idx is not None else default_body
    def arm_override_targets(self, arm_idx, arm, base): return arm.targets if arm_idx != self.exact_base_arm_idx else tuple((t for t in arm.targets if t != base))

def _has_nonempty_slots(snapshot: CodemodSourceSnapshot, decl: CompactIndexedClass) -> bool:
    if '__slots__' not in decl.member_binding_names:
        return False
    if decl.file_path not in snapshot.sources_by_file_path:
        return True
    for stmt in ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)).node.body:
        match stmt:
            case ast.Assign(targets=targets, value=rhs) if any(isinstance(t, ast.Name) and t.id == '__slots__' for t in targets):
                value: ast.expr | None = rhs
            case ast.AnnAssign(target=ast.Name(id='__slots__'), value=rhs):
                value = rhs
            case _:
                value = None
        if value is not None and not (isinstance(value, (ast.Tuple, ast.List)) and not value.elts):
            return True
    return False

def _has_annotated_instance_fields(snapshot: CodemodSourceSnapshot, decl: CompactIndexedClass) -> bool:
    if decl.file_path not in snapshot.sources_by_file_path:
        return True
    for stmt in ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname)).node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            match stmt.annotation:
                case ast.Subscript(value=ast.Name(id='ClassVar') | ast.Attribute(attr='ClassVar')) | ast.Name(id='ClassVar') | ast.Attribute(attr='ClassVar'):
                    continue
            return True
    return False

def _super_precedence_statement(winner_name: str, receiver: str, method_name: str, param_names: Sequence[str], *, is_async: bool, is_void: bool) -> ast.stmt:
    call: ast.expr = ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[ast.Name(id=winner_name, ctx=ast.Load()), ast.Name(id=receiver, ctx=ast.Load())], keywords=[]), attr=method_name, ctx=ast.Load()), args=[ast.Name(id=n, ctx=ast.Load()) for n in param_names], keywords=[])
    if is_async:
        call = ast.Await(value=call)
    return ast.Expr(value=call) if is_void else ast.Return(value=call)

def _normalized_body_dumps(body: Sequence[ast.stmt], param_names: Sequence[str]) -> tuple[str, ...] | None:
    stripped = tuple(body[1:]) if len(body) > 1 and _is_docstring_stmt(body[0]) else tuple(body)
    pset = frozenset(param_names)
    if any(isinstance(tn, ast.Name) and tn.id in pset for s in stripped for n in ast.walk(s) if isinstance(n, ast.comprehension) for tn in ast.walk(n.target)):
        return None
    rmap = {n: f'__p{i}' for i, n in enumerate(param_names)}
    renamed = _transform_stmts(stripped, lambda n: ast.copy_location(ast.Name(id=m, ctx=n.ctx), n) if isinstance(n, ast.Name) and (m := rmap.get(n.id)) is not None else None, stop_types=(*_SCOPE_STOP_NODES, ast.Lambda))
    return tuple(ast.dump(s, include_attributes=False) for s in renamed)

def _free_module_bindings_match(snapshot: CodemodSourceSnapshot, source_module: ParsedModule, source_line: int, dest_module: ParsedModule, dest_line: int, expected_body: tuple[ast.stmt, ...], local_exclusions: frozenset[str]) -> bool:
    if source_module.file_path == dest_module.file_path:
        return True
    bindings = snapshot.module_binding_proof
    for name in names_loaded_in(expected_body) - (local_exclusions | body_bound_names(expected_body)):
        ref = ast.Name(id=name, ctx=ast.Load())
        if (expected := bindings.reference_or_builtin_witness_at(source_module, ref, line=source_line)) is None:
            if name in builtins.__dict__:
                if (actual := bindings.reference_or_builtin_witness_at(dest_module, ref, line=dest_line)) is not None and not actual.qualified_name.startswith('builtins.'):
                    return False
                continue
            return False
        if (actual := bindings.reference_or_builtin_witness_at(dest_module, ref, line=dest_line)) is None or actual.qualified_name != expected.qualified_name:
            return False
    return True

def _matching_existing_dispatch_methods(snapshot: CodemodSourceSnapshot, source_module: ParsedModule, test_line: int, subject_family: frozenset[str], base: ResolvedClassTarget, base_symbol: str, checked_arms: tuple[TypeTestArm, ...], checked_arm_symbols: list[tuple[str, ...]], kind: DispatchKind, rewritten_default: tuple[ast.stmt, ...], rewritten_arm_bodies: Sequence[tuple[ast.stmt, ...]], captured_args: tuple[CapturedArgument, ...], is_async: bool, site_is_yielding: bool=False) -> tuple[str, ...]:
    param_names = tuple(a.param_name for a in captured_args)
    gen_params = (kind.receiver, *param_names)
    local_exclusions = frozenset(gen_params)
    if (default_dumps := _normalized_body_dumps(rewritten_default, gen_params)) is None:
        return ()
    arm_full_bodies = [(*b, *rewritten_default) if a.falls_through_to_default else b for a, b in zip(checked_arms, rewritten_arm_bodies, strict=True)]
    arm_full_dumps = [_normalized_body_dumps(fb, gen_params) for fb in arm_full_bodies]
    if any(d is None for d in arm_full_dumps):
        return ()
    def _sig_matches(fn: FunctionNode) -> bool:
        a = fn.args
        return isinstance(fn, ast.AsyncFunctionDef) == is_async and kind.matches_method_decorators(fn.decorator_list) and not (a.posonlyargs or a.kwonlyargs or variadic_parameters(a) or a.defaults) and len(a.args) == len(gen_params)
    if not (cands := [s.name for s in ast_within(base.node.body, FunctionDefinition) if not (s.name.startswith('__') and s.name.endswith('__')) and _sig_matches(s)]):
        return ()
    authority = snapshot.compact_class_index.declared_mro_authority
    family_mros: list[tuple[str, tuple[CompactIndexedClass, ...], int | None]] = []
    for sym in sorted(subject_family):
        if (mro := authority.resolve(sym).mro_type) is None:
            return ()
        order = tuple(d.symbol for d in mro.declarations)
        exp = next((i for i, (a, syms) in enumerate(zip(checked_arms, checked_arm_symbols, strict=True)) if (sym in syms if a.exact else any(t in order for t in syms))), None)
        family_mros.append((sym, mro.declarations, exp))
    method_cache: dict[tuple[str, str], tuple[ParsedModule, FunctionNode] | None] = {}
    matched: list[str] = []
    for cand in cands:
        ok = True
        for _sym, decls, exp in family_mros:
            if (w_idx := next((i for i, d in enumerate(decls) if cand in d.member_binding_names), None)) is None:
                ok = False
                break
            w_decl = decls[w_idx]
            if (ck := (w_decl.symbol, cand)) not in method_cache:
                if w_decl.file_path not in snapshot.sources_by_file_path:
                    method_cache[ck] = None
                else:
                    hits = [s for s in ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=w_decl.file_path, qualname=w_decl.qualname)).node.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef)) and s.name == cand]
                    method_cache[ck] = (snapshot.parsed_module_for_source_path(w_decl.file_path), hits[0]) if len(hits) == 1 else None
            if (located := method_cache[ck]) is None:
                ok = False
                break
            dest_mod, existing_fn = located
            if not _sig_matches(existing_fn) or (existing_dumps := _normalized_body_dumps(existing_fn.body, tuple(a.arg for a in existing_fn.args.args))) is None:
                ok = False
                break
            if exp is None:
                expected_body, expected_opts = rewritten_default, (default_dumps,)
            else:
                expected_body, arm_dump = arm_full_bodies[exp], arm_full_dumps[exp]
                assert arm_dump is not None
                if checked_arms[exp].falls_through_to_default and next((l.symbol for l in decls[w_idx + 1:] if cand in l.member_binding_names), None) == base_symbol and (sd := _normalized_body_dumps((*rewritten_arm_bodies[exp], _super_fallback_return(cand, param_names, is_async=is_async, is_yielding=site_is_yielding)), gen_params)) is not None:
                    expected_opts: tuple[tuple[str, ...], ...] = (arm_dump, sd)
                else:
                    expected_opts = (arm_dump,)
            if existing_dumps not in expected_opts or not _free_module_bindings_match(snapshot, source_module, test_line, dest_mod, existing_fn.lineno, expected_body, local_exclusions):
                ok = False
                break
        if ok:
            matched.append(cand)
    return tuple(matched)

@dataclass(frozen=True)
class DispatchMethodTarget(ABC):
    method_name: str
    _state: tuple[object, ...] = ()
    docstring: str | None = None
    _fn_member_and_import_edits: object = None
    _fn_rationale: object = None
    _fn_consumer_replacement: object = None
    def rationale(self, proof: TypeTestDispatchProof) -> str: return self._fn_rationale(self, proof)
    def consumer_replacement(self, proof: TypeTestDispatchProof, line_indent: str) -> str:
        if self._fn_consumer_replacement is not None: return self._fn_consumer_replacement(self, proof, line_indent)
        call_args = ', '.join(arg.call_expr for arg in proof.captured_args)
        subject, method_name = proof.site.subject, self.method_name
        subject_src = ast.unparse(subject)
        call = f'{subject_src}.{method_name}({call_args})' if isinstance(subject, RECEIVER_EXPRESSION_NODES) else f'({subject_src}).{method_name}({call_args})'
        return proof.site.render_call_replacement(f'await {call}' if proof.is_async else call, line_indent)
    def member_and_import_edits(self, proof: TypeTestDispatchProof, snapshot: CodemodSourceSnapshot, geometry: object, param_names: tuple[str, ...], rationale: str) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]: return self._fn_member_and_import_edits(self, proof, snapshot, geometry, param_names, rationale)
    def _append_method(self, target_cls: ResolvedClassTarget, method_src: str, geometry: object, rationale: str) -> tuple[NominalSourceEdit, ...]:
        return _class_append_edits(target_cls.file_path, geometry(target_cls.file_path), target_cls.node, method_src, member_names=(self.method_name,), rationale=rationale)  # type: ignore[operator]
    def _emit_member_and_import_edits(self, proof: TypeTestDispatchProof, snapshot: CodemodSourceSnapshot, geometry: object, rationale: str, *, all_destinations: tuple[ResolvedClassTarget, ...], outer_aliases: tuple[tuple[str, ast.AST], ...], captured_args: tuple[CapturedArgument, ...], body_targets: Sequence[tuple[tuple[ResolvedClassTarget, ...], tuple[ast.stmt, ...], str | None]], render_body: Callable[[tuple[ast.stmt, ...], str | None, Mapping[str, str], str | None], str], render_po_stmt: Callable[[PrecedenceOverridePlan], ast.stmt], local_exclusions: frozenset[str], default_expr_stmts: tuple[ast.stmt, ...]=()) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
        parsed_source = snapshot.parsed_module_for_source_path(proof.source_path)
        method_anns = ResolvedMethodAnnotations.for_push(snapshot, parsed_source, proof.test_line, proof.enclosure, proof.function, outer_aliases, captured_args, all_destinations, propagates_function_return_type=proof.site.propagates_function_return_type, is_void_method=proof.site.is_void_method, constant_bool_return=proof.site.returns_constant_bool, rationale=rationale)
        p_ann, r_ann = method_anns.param_map, method_anns.return_annotation
        member_edits: list[NominalSourceEdit] = []
        for targets, body, doc in body_targets:
            if targets:
                rendered = render_body(body, doc, p_ann, r_ann)
                for tc in targets:
                    member_edits.extend(self._append_method(tc, rendered, geometry, rationale))
        for reorder in proof.mro_plan.base_reorders:
            header = ClassHeaderSpanSourceAuthority(node=reorder.target.node, source=snapshot.sources_by_file_path[reorder.target.file_path])
            member_edits.extend(header.source_edits(header.with_base_items(tuple(header.base_items[i] for i in reorder.new_base_order)), file_path=reorder.target.file_path, rationale=rationale))
        po_imports: list[NominalSourceEdit] = []
        for po in proof.mro_plan.precedence_overrides:
            member_edits.extend(self._append_method(po.target, render_body((render_po_stmt(po),), None, p_ann, r_ann), geometry, rationale))
            po_imports.extend(po.import_mutations(rationale))
        extra_edits: list[NominalSourceEdit] = [*member_edits, *po_imports, *method_anns.import_edits]
        for targets, body, _doc in body_targets:
            imp_body = (*body, *default_expr_stmts) if default_expr_stmts else body
            for tc in targets:
                extra_edits.extend(_cross_module_imports_for_body(snapshot, parsed_source, proof.test_line, tc, imp_body, local_exclusions, rationale))
        if default_expr_stmts:
            for po in proof.mro_plan.precedence_overrides:
                extra_edits.extend(_cross_module_imports_for_body(snapshot, parsed_source, proof.test_line, po.target, default_expr_stmts, local_exclusions, rationale))
        retained: set[str] = set()
        if any(d.file_path == proof.source_path for d in all_destinations):
            retained.update(names_loaded_in(method_anns.annotation_nodes()))
        retained.update(po.winner_target.qualname for po in proof.mro_plan.precedence_overrides if po.target.file_path == proof.source_path)
        for targets, body, _doc in body_targets:
            if any(tc.file_path == proof.source_path for tc in targets):
                retained.update(names_loaded_in(body))
        return (tuple(extra_edits), frozenset(retained))

ExistingDispatchMethod = partial(DispatchMethodTarget, _fn_member_and_import_edits=lambda self, proof, snapshot, geometry, param_names, rationale: ((), frozenset()), _fn_rationale=lambda self, proof: f'Reuses existing `{proof.base.qualname}.{self.method_name}` for the type test in `{proof.function.name}`.')
def _newdispatchmethod_member_and_import_edits(self, proof: TypeTestDispatchProof, snapshot: CodemodSourceSnapshot, geometry: object, param_names: tuple[str, ...], rationale: str) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
    base_body = proof.mro_plan.base_body_for(proof.arms, proof.default_body)
    arm_target_pairs = [(proof.mro_plan.arm_override_targets(i, a, proof.base), a.body, None) for i, a in enumerate(proof.arms)]
    body_targets = [((proof.base,), base_body, self._state[0]), *arm_target_pairs, (proof.mro_plan.default_override_targets, proof.default_body, None)]
    all_dests = (proof.base, *(t for ts, _, _ in arm_target_pairs for t in ts), *proof.mro_plan.default_override_targets, *(po.target for po in proof.mro_plan.precedence_overrides))
    return self._emit_member_and_import_edits(proof, snapshot, geometry, rationale, all_destinations=all_dests, outer_aliases=proof.outer_receiver_aliases, captured_args=proof.captured_args, body_targets=body_targets, render_body=lambda body, doc, p_ann, r_ann: _render_method(proof.site.kind, self.method_name, param_names, body, is_async=proof.is_async, docstring=doc, param_annotations=p_ann, return_annotation=r_ann), render_po_stmt=lambda po: _super_precedence_statement(po.winner_target.qualname, proof.site.kind.receiver, self.method_name, param_names, is_async=proof.is_async, is_void=proof.site.is_void_method), local_exclusions=frozenset((proof.site.kind.receiver, *param_names)))
def _newdispatchmethod_rationale(self, proof: TypeTestDispatchProof) -> str:
    targets = ', '.join(f'`{cls.qualname}`' for cls in (*(c for i, a in enumerate(proof.arms) for c in proof.mro_plan.arm_override_targets(i, a, proof.base)), *proof.mro_plan.default_override_targets))
    return f'Pushes the type test in `{proof.function.name}` onto `{proof.base.qualname}.{self.method_name}`.' if not targets else f'Pushes the type test in `{proof.function.name}` onto `{proof.base.qualname}.{self.method_name}` with overrides on {targets}.'
def NewDispatchMethod(method_name, _docstring: str | None = None) -> DispatchMethodTarget: return DispatchMethodTarget(method_name=method_name, _state=(_docstring,), docstring=_docstring, _fn_member_and_import_edits=_newdispatchmethod_member_and_import_edits, _fn_rationale=_newdispatchmethod_rationale)
def _inplacebasedispatchmethod_member_and_import_edits(self, proof: TypeTestDispatchProof, snapshot: CodemodSourceSnapshot, geometry: object, param_names: tuple[str, ...], rationale: str) -> tuple[tuple[NominalSourceEdit, ...], frozenset[str]]:
    del param_names
    override_dests = (*(t for a in proof.arms for t in a.targets), *(po.target for po in proof.mro_plan.precedence_overrides))
    all_sig_params = _function_signature_param_names(proof.function.args)
    fwd_args, fwd_kws = _forward_call_arguments(proof.function.args)
    def _po_stmt(po: PrecedenceOverridePlan) -> ast.stmt:
        call: ast.expr = ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[ast.Name(id=po.winner_target.qualname, ctx=ast.Load()), ast.Name(id=proof.site.kind.receiver, ctx=ast.Load())], keywords=[]), attr=self.method_name, ctx=ast.Load()), args=copy.deepcopy(fwd_args), keywords=copy.deepcopy(fwd_kws))
        if proof.is_async:
            call = ast.Await(value=call)
        return ast.Expr(value=call) if proof.site.is_void_method else ast.Return(value=call)
    return self._emit_member_and_import_edits(proof, snapshot, geometry, rationale, all_destinations=override_dests, outer_aliases=(), captured_args=tuple(CapturedArgument.passthrough(n) for n in all_sig_params), body_targets=[(a.targets, a.body, None) for a in proof.arms], render_body=lambda body, _doc, p_ann, r_ann: _render_method_with_signature(self._state[0], proof.site.kind.receiver, self.method_name, proof.function.args, body, is_async=proof.is_async, param_annotations=p_ann, return_annotation=r_ann), render_po_stmt=_po_stmt, local_exclusions=frozenset((proof.site.kind.receiver, *all_sig_params)), default_expr_stmts=tuple(ast.Expr(value=e) for e in _function_signature_default_exprs(proof.function.args)))
def _inplacebasedispatchmethod_rationale(self, proof: TypeTestDispatchProof) -> str: return f"Splits `{proof.base.qualname}.{self.method_name}` in place with overrides on {', '.join(f'`{c.qualname}`' for a in proof.arms for c in a.targets)}."
def _inplacebasedispatchmethod_consumer_replacement(self, proof: TypeTestDispatchProof, line_indent: str) -> str:
    rendered = proof.site.render_in_place_default(proof.default_body, line_indent)
    assert rendered is not None
    return rendered
def InPlaceBaseDispatchMethod(method_name, override_decorators: tuple[str, ...] = ()) -> DispatchMethodTarget: return DispatchMethodTarget(method_name=method_name, _state=(override_decorators,), _fn_member_and_import_edits=_inplacebasedispatchmethod_member_and_import_edits, _fn_rationale=_inplacebasedispatchmethod_rationale, _fn_consumer_replacement=_inplacebasedispatchmethod_consumer_replacement)
def _rewrite_body_for_assigning_targets(body: tuple[ast.stmt, ...], target_names: tuple[str, ...], *, allow_target_store: bool, allow_bare_return_rewrite: bool=False) -> tuple[ast.stmt, ...] | None:
    if _is_pass_only(body):
        return (ast.Return(value=_assigning_return_expr(target_names)),)
    if _has_any_return(body):
        if not allow_bare_return_rewrite or (body := _rewrite_bare_returns_for_assigning_targets(body, target_names)) is None:  # type: ignore[assignment]
            return None
    if _always_terminates(body):
        return None if not allow_target_store and bool(frozenset(target_names) & names_stored_in(body)) else body
    if len(target_names) == 1 and body and isinstance(body[-1], ast.Assign) and len(body[-1].targets) == 1 and isinstance(body[-1].targets[0], ast.Name) and body[-1].targets[0].id == target_names[0] and target_names[0] not in names_stored_in(body[:-1]):
        return (*body[:-1], ast.Return(value=body[-1].value))
    return None if not allow_target_store else (*body, ast.Return(value=_assigning_return_expr(target_names)))

def _upgrade_dispatch_site_to_assigning(function: FunctionNode, site: DispatchSite, escaping: Sequence[str]) -> DispatchSite | None:
    if not escaping:
        return None
    target_names = tuple(escaping)
    is_single_subject = len(target_names) == 1 and isinstance(site.subject, ast.Name) and site.subject.id == target_names[0]
    if not (replaced := site.replaced_ast_nodes()) or any(a.embeds_default or a.falls_through_to_default for a in site.arms) or (not is_single_subject and any(n in _RECEIVER_PARAM_NAMES for n in target_names)) or any(isinstance(n, SCOPE_DECLARATION_NODES) and any(t in n.names for t in target_names) for n in ast.walk(function)):
        return None
    all_bodies = (*(a.body for a in site.arms), site.default_body)
    target_set = frozenset(target_names)
    if any(isinstance(n, ast.Name) and isinstance(n.ctx, ast.Del) and n.id in target_set for b in all_bodies for s in b for n in ast.walk(s)):
        return None
    def build(*, allow_target_store: bool, reassigned_targets: frozenset[str], allow_bare_return_rewrite: bool) -> DispatchSite | None:
        new_arms: list[TypeTestArm] = []
        for arm in site.arms:
            if (rw := _rewrite_body_for_assigning_targets(arm.body, target_names, allow_target_store=allow_target_store, allow_bare_return_rewrite=allow_bare_return_rewrite)) is None:
                return None
            new_arms.append(replace(arm, body=rw))
        if (new_def := _rewrite_body_for_assigning_targets(site.default_body, target_names, allow_target_store=allow_target_store, allow_bare_return_rewrite=allow_bare_return_rewrite)) is None:
            return None
        return site.with_assigning_targets(target_names, tuple(new_arms), new_def, reassigned_targets=reassigned_targets)
    def _is_fresh(name: str) -> bool:
        return not _is_pass_only(site.default_body) and all(_definitely_assigns_in_block(b, name) or _always_terminates(b) for b in all_bodies) and not any(_reads_before_assign_in_block(b, name) for b in all_bodies)
    if not is_single_subject and all(_is_fresh(n) for n in target_names):
        return build(allow_target_store=True, reassigned_targets=frozenset(), allow_bare_return_rewrite=False)
    reassigned: set[str] = set()
    for name in target_names:
        if not is_single_subject and _is_fresh(name):
            continue
        if not _is_definitely_bound_before(function, replaced[0], name):
            return None
        if not is_single_subject:
            reassigned.add(name)
    return None if _has_any_return(replaced) else build(allow_target_store=not is_single_subject, reassigned_targets=frozenset(reassigned), allow_bare_return_rewrite=True)

def _expr_name_id(node: ast.AST) -> str | None:
    return name_id(node)

def _expr_call(node: ast.AST) -> ast.Call | None:
    return as_ast(node, ast.Call)

def _is_none_const_expr(node: ast.AST) -> bool:
    return isinstance(node, ast.Constant) and node.value is None

def _church_body_role(statements: tuple[ast.stmt, ...], param_names: frozenset[str], receiver: str) -> tuple[type[ChurchDispatchRole], str] | None:
    if not (effective := effective_method_statements(list(statements), param_names)):
        return (NoOpChurchRole, '')
    if len(effective) != 1:
        return None
    stmt, allowed = effective[0], param_names | {receiver}
    if isinstance(stmt, ast.Pass):
        return (NoOpChurchRole, '')
    if isinstance(stmt, ast.Return):
        if all(
            (
                _is_none_const_expr(optional_value)
                for optional_value in optional_values(stmt)
            )
        ):
            return (NoOpChurchRole, '')
        if (sel := name_id(stmt.value)) is not None and sel in param_names:
            return (ParametricReturnChurchRole, sel)
        expr = stmt.value
    elif isinstance(stmt, ast.Expr):
        expr = stmt.value
    else:
        return None
    if isinstance(expr, ast.Call) and (called := name_id(expr.func)) is not None and called in param_names and all((an := name_id(a)) is not None and an in allowed for a in (*expr.args, *(kw.value for kw in expr.keywords))):
        return (CallParamChurchRole, called)
    return None

def _require_non_church_dispatch(base_qualname: str, arm_bodies: tuple[tuple[ast.stmt, ...], ...], param_names: frozenset[str], receiver: str) -> None:
    if not param_names or len(arm_bodies) < 2:
        return
    called_per_arm = [frozenset(c for s in body for n in ast.walk(s) if isinstance(n, ast.Call) and (c := ExpressionReference.decoded(n.func).identifier) in param_names) for body in arm_bodies]
    if (selective := sorted(n for n in frozenset().union(*called_per_arm) if any(n not in arm for arm in called_per_arm))):
        raise NeedsInput(f"pushing this branch onto `{base_qualname}` would synthesize a Church-encoded callback trampoline invoking {', '.join(f'`{n}`' for n in selective)} only in selected subtypes (Pattern 81); move the actual domain behavior or value onto `{base_qualname}` and its subtypes instead", NeededInput.SOURCE_CHANGE)
    summary = ChurchFamilySummary()
    for body in arm_bodies:
        if (classified := _church_body_role(body, param_names, receiver)) is None:
            return
        classified[0].record_in(summary, classified[1])
    if summary.is_church_encoded():
        raise NeedsInput(f"pushing this type test onto `{base_qualname}` would synthesize a Church-encoded selector or callback trampoline (Pattern 81) that keeps the caller's branches at the call site; move the actual domain behavior or value onto `{base_qualname}` and its subtypes instead", NeededInput.SOURCE_CHANGE)

def require_non_trampoline_dispatch(base_qualname: str, arm_bodies: tuple[tuple[ast.stmt, ...], ...], captured_args: tuple[CapturedArgument, ...], receiver: str, *, check_church: bool=True) -> None:
    if len(captured_args) > MAX_DISPATCH_CAPTURED_ARGS:
        raise NeedsInput(f"pushing this branch onto `{base_qualname}` would synthesize a {len(captured_args)}-parameter trampoline ({', '.join(a.param_name for a in captured_args)}; limit {MAX_DISPATCH_CAPTURED_ARGS}); move the owning state onto `{base_qualname}` or split the consumer helper first", NeededInput.SOURCE_CHANGE)
    if check_church:
        _require_non_church_dispatch(base_qualname, arm_bodies, frozenset(a.param_name for a in captured_args), receiver)

@dataclass(frozen=True, kw_only=True)
class EnclosedFunctionMixin:
    function: FunctionNode
    enclosure: FunctionEnclosure = ModuleEnclosure()
    @staticmethod
    def is_non_dunder_identifier(name): return name.isidentifier() and (not keyword_module.iskeyword(name)) and (not (name.startswith('__') and name.endswith('__')))


@dataclass(frozen=True, kw_only=True)
class PushedBranchCallCaptureMixin:
    captured_args: tuple[CapturedArgument, ...]
    is_async: bool
    outer_receiver_aliases: tuple[OuterReceiverAlias, ...] = ()
@dataclass(frozen=True, kw_only=True)
class ConsumerBranchProofBase(EnclosedFunctionMixin, PushedBranchCallCaptureMixin):
    source_path: str
    test_line: int
@dataclass(frozen=True, kw_only=True)
class MethodTargetProofABC(ConsumerBranchProofBase, ABC):
    def rationale(self): return self.method_target.rationale(self)

    @abstractmethod
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        raise NotImplementedError

def _static_class_tag_on_node(cls_node: ast.ClassDef, attr_name: str) -> tuple[bool, str | None]:
    if attr_name == 'declared_name':
        for kw in cls_node.keywords:
            if kw.arg == 'declared_name':
                s = constant_str(kw.value)
                return (True, s if s else None)
    is_dc = is_dataclass_class(cls_node)
    for stmt in cls_node.body:
        if (tgt := single_assign_target(stmt)) and name_id(tgt) == attr_name:
            assign_st = as_ast(stmt, ast.Assign)
            if assign_st and not is_dc:
                if (s := constant_str(assign_st.value)):
                    return (True, s)
        if (ann_st := as_ast(stmt, ast.AnnAssign)) and name_id(ann_st.target) == attr_name:
            if not is_dc or is_classvar_annotation(ann_st.annotation):
                if ann_st.value and (s := constant_str(ann_st.value)):
                    return (True, s)
    return (False, None)

def _derived_affix_tag(class_name: str, affix: str) -> str:
    has_affix = bool(affix) and class_name.endswith(affix)
    stem = class_name[:-len(affix)] if (has_affix and len(class_name) > len(affix)) else class_name
    return _CAMEL_TAG_BOUNDARY_RE.sub('_', stem).lower()

def _resolve_string_tag_arms_for_family(snapshot: CodemodSourceSnapshot, site: DispatchSite, subject_family: frozenset[str]) -> tuple[DispatchSite, list[tuple[str, ...]], list[str]]:
    NeedsInput.fail_if(len(subject_family) < 2, f'`{ast.unparse(site.subject)}` has no multi-class nominal family for string-tag dispatch', NeededInput.SOURCE_CHANGE)
    index = snapshot.required_class_family_index
    compact_classes = snapshot.compact_class_index.classes_by_symbol
    authority = snapshot.compact_class_index.declared_mro_authority
    first_decoded = NeedsInput.require_some(_decode_string_tag_arm_key(site.arms[0].arm_key), 'expected string-tag dispatch arm', NeededInput.SOURCE_CHANGE)
    attr_name = first_decoded[0]
    cls_nodes: dict[str, ast.ClassDef] = {}
    for sym in subject_family:
        if (decl := compact_classes.get(sym)) and decl.file_path in snapshot.sources_by_file_path:
            cls_nodes[sym] = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(decl.file_path, decl.qualname)).node
    tags_by_sym: dict[str, str | None] = {}
    for sym in sorted(subject_family):
        mro = authority.resolve(sym).mro_type
        if not mro:
            raise NeedsInput(f'cannot resolve MRO of `{sym}` for `{attr_name}` tag dispatch', NeededInput.PROOF)
        sym_node = cls_nodes.get(sym)
        if not sym_node:
            raise NeedsInput(f'`{sym}` is outside the writable source snapshot for `{attr_name}` tag dispatch', NeededInput.SOURCE_CHANGE)
        found, tag_val = _static_class_tag_on_node(sym_node, attr_name)
        if not found:
            for anc_decl in mro.declarations[1:]:
                if (anc_node := cls_nodes.get(anc_decl.symbol)):
                    anc_found, anc_val = _static_class_tag_on_node(anc_node, attr_name)
                    if anc_found and anc_val:
                        found, tag_val = (True, anc_val)
                        break
        if not found and attr_name == 'declared_name':
            inherited_affix: str | None = None
            is_declared_family = False
            for d in mro.declarations:
                if (dn := cls_nodes.get(d.symbol)):
                    if any(('DeclaredFamily' in ast.unparse(b) for b in dn.bases)) or any((kw.arg in ('declared_name', 'affix') for kw in dn.keywords)):
                        is_declared_family = True
                    for kw in dn.keywords:
                        if kw.arg == 'affix':
                            if (afx := constant_str(kw.value)) is not None:
                                inherited_affix = afx
                            break
                    if inherited_affix is not None:
                        break
            if is_declared_family:
                is_abs = any((b_src in ('ABC', 'abc.ABC') for b_src in (ast.unparse(b) for b in sym_node.bases))) or bool(compact_classes[sym].abstract_method_names)
                if not is_abs:
                    found, tag_val = (True, _derived_affix_tag(sym_node.name, inherited_affix or ''))
        tags_by_sym[sym] = tag_val if found else None
    tagged_members = {sym: tag for sym, tag in tags_by_sym.items() if tag}
    NeedsInput.fail_if(not tagged_members, f'no scanned class in `{ast.unparse(site.subject)}` declares static `{attr_name}` string tags', NeededInput.SOURCE_CHANGE)
    for sym in sorted(subject_family):
        has_family_children = bool(frozenset(index.descendant_symbols(sym)) & (subject_family - {sym}))
        if not has_family_children and sym not in tagged_members:
            raise NeedsInput(f'leaf class `{sym}` has no static `{attr_name}` tag, so `{attr_name}` dispatch cannot be proved exhaustive', NeededInput.PROOF)
    all_tagged_syms = frozenset(tagged_members)
    updated_arms: list[TypeTestArm] = []
    resolved_arm_symbols: list[tuple[str, ...]] = []
    all_tested_symbols: list[str] = []
    for arm in site.arms:
        decoded = NeedsInput.require_some(_decode_string_tag_arm_key(arm.arm_key), 'mixed tag and non-tag dispatch arms are unsupported', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(decoded[0] != attr_name or not decoded[1], 'mixed tag and non-tag dispatch arms are unsupported', NeededInput.SOURCE_CHANGE)
        literals = decoded[1]
        for lit in literals:
            if not any((t == lit for t in tagged_members.values())):
                raise NeedsInput(f'`{attr_name}` literal {lit!r} does not match any scanned member of `{ast.unparse(site.subject)}`', NeededInput.SOURCE_CHANGE)
        matched = frozenset((sym for sym, t in tagged_members.items() if t in literals))
        valid_covers: set[str] = set()
        for cand in subject_family:
            closure_tagged = frozenset((cand, *index.descendant_symbols(cand))) & all_tagged_syms
            if not closure_tagged or not (closure_tagged <= matched):
                continue
            if cand in tagged_members and cand not in matched:
                continue
            if closure_tagged == all_tagged_syms and matched != all_tagged_syms:
                continue
            if matched == all_tagged_syms and len(subject_family) > 1:
                if not (frozenset(index.ancestor_symbols(cand)) & subject_family):
                    continue
            valid_covers.add(cand)
        maximal_covers = tuple(sorted((c for c in valid_covers if not (frozenset(index.ancestor_symbols(c)) & valid_covers))))
        covered_union = frozenset().union(*(frozenset((c, *index.descendant_symbols(c))) & all_tagged_syms for c in maximal_covers)) if maximal_covers else frozenset()
        exact_cover = bool(maximal_covers) and covered_union == matched
        unmatched_tags = all_tagged_syms - matched
        disjoint_from_unmatched = all((not (frozenset((c, *index.descendant_symbols(c))) & unmatched_tags) for c in maximal_covers))
        if exact_cover and disjoint_from_unmatched:
            chosen_syms = maximal_covers
            is_exact = False
        else:
            chosen_syms = tuple(sorted(matched))
            is_exact = True
        updated_arms.append(replace(arm, exact=is_exact, arm_key=None))
        resolved_arm_symbols.append(chosen_syms)
        all_tested_symbols.extend(chosen_syms)
    return (replace(site, arms=tuple(updated_arms)), resolved_arm_symbols, all_tested_symbols)

def _extract_subject_narrowing_alias(first_stmt: ast.stmt, subject_dump: str) -> str | None:
    pair = _extract_named_value_binding(first_stmt)
    if not pair:
        return None
    alias_name, rhs = pair
    if alias_name in _RECEIVER_PARAM_NAMES:
        return None
    if ast.dump(rhs) == subject_dump:
        return alias_name
    call = as_ast(rhs, ast.Call)
    if not call or call.keywords:
        return None
    if len(call.args) != 2 or ast.dump(call.args[1]) != subject_dump:
        return None
    if name_id(call.func) == 'cast':
        return alias_name
    cattr = as_ast(call.func, ast.Attribute)
    return alias_name if (cattr and cattr.attr == 'cast') else None

def _unwrap_body_leading_subject_alias(body: tuple[ast.stmt, ...], subject: ast.expr, subject_dump: str, escaping_names: frozenset[str]) -> tuple[ast.stmt, ...]:
    if len(body) < 2:
        return body
    alias_name = _extract_subject_narrowing_alias(body[0], subject_dump)
    if not alias_name or alias_name in escaping_names:
        return body
    if alias_name in names_stored_in(body[1:]):
        return body
    def _replace_alias_load(n: ast.AST) -> ast.AST | None:
        nm_node = as_ast(n, ast.Name)
        if not nm_node or not is_load_context(nm_node.ctx):
            return None
        return copy.deepcopy(subject) if nm_node.id == alias_name else None
    return _transform_stmts(body[1:], _replace_alias_load)

def _unwrap_leading_narrowing_aliases(function: FunctionNode, site: DispatchSite) -> DispatchSite:
    if not _is_pure_subject(site.subject):
        return site
    subject_dump = ast.dump(site.subject)
    escaping = frozenset(escaping_local_stores(function, site.replaced_ast_nodes(), (*(a.body for a in site.arms), site.default_body)))
    new_arms: list[TypeTestArm] = []
    changed = False
    for arm in site.arms:
        unwrapped = _unwrap_body_leading_subject_alias(arm.body, site.subject, subject_dump, escaping)
        if unwrapped is not arm.body:
            changed = True
            new_arms.append(replace(arm, body=unwrapped))
        else:
            new_arms.append(arm)
    new_default = _unwrap_body_leading_subject_alias(site.default_body, site.subject, subject_dump, escaping)
    if new_default is not site.default_body:
        changed = True
    return site.with_unwrapped_arm_bodies(tuple(new_arms), new_default) if changed else site

@dataclass(frozen=True, kw_only=True)
class TypeTestDispatchProof(MethodTargetProofABC):
    site: DispatchSite
    base: ResolvedClassTarget
    base_symbol: str
    arms: tuple[ResolvedTargetArm, ...]
    default_body: tuple[ast.stmt, ...]
    method_target: DispatchMethodTarget
    matching_existing_methods: tuple[str, ...] = ()
    mro_plan: _MroDispatchPlan = field(default_factory=_MroDispatchPlan)
    @classmethod
    def locate_function(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, *, test_line: int | None=None) -> tuple[str, FunctionEnclosure, FunctionNode]:
        NeedsInput.fail_if(not (source_path := target.file_path) or source_path not in snapshot.module_nodes_by_file_path, 'target module is not in the source snapshot', NeededInput.SOURCE_CHANGE)
        qualname = target.qualname or ''
        NeedsInput.fail_if(not (parts := [p for p in qualname.split('.') if p and p != '<locals>']), f'`{qualname}` is not a top-level function or method in `{source_path}`', NeededInput.SOURCE_CHANGE)
        owner_parts = parts[:-1]
        enclosing_class: ClassEnclosure | None = None
        enclosing_functions: list[FunctionNode] = []
        current_body: list[ast.stmt] = snapshot.module_nodes_by_file_path[source_path].body
        class_prefix: list[str] = []
        for part in owner_parts:
            if not enclosing_functions:
                try:
                    owner = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(source_path, '.'.join((*class_prefix, part))))
                except ValueError:
                    owner = None
                if owner is not None:
                    class_prefix.append(part)
                    enclosing_class = ClassEnclosure(owner)
                    current_body = owner.node.body
                    continue
            outer_fn = NeedsInput.require_some(_find_child_function(current_body, part, test_line=test_line, search_nested_blocks=bool(enclosing_functions)), f"`{qualname}` is nested inside non-class `{'.'.join(owner_parts)}`", NeededInput.SOURCE_CHANGE)
            enclosing_functions.append(outer_fn)
            current_body = outer_fn.body
        function = NeedsInput.require_some(_find_child_function(current_body, parts[-1], test_line=test_line, search_nested_blocks=bool(enclosing_functions)), f'`{qualname}` is not a top-level function or method in `{source_path}`', NeededInput.SOURCE_CHANGE)
        if enclosing_functions:
            nested_class: StaticMethodEnclosure | None = StaticMethodEnclosure(enclosing_class.owner) if enclosing_class is not None and _is_staticmethod(enclosing_functions[0]) else enclosing_class
            enclosure: FunctionEnclosure = NestedFunctionEnclosure(tuple(enclosing_functions), nested_class)
        else:
            enclosure = (StaticMethodEnclosure(enclosing_class.owner) if _is_staticmethod(function) else enclosing_class) if enclosing_class is not None else ModuleEnclosure()
        return (source_path, enclosure, function)
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, test_line: int, base_selection: TargetBaseSelection, method_name: str, docstring: str | None=None, *, required_tested_symbols: Sequence[str]=()) -> TypeTestDispatchProof:
        NeedsInput.fail_if(not cls.is_non_dunder_identifier(method_name), f'`{method_name}` is not a valid non-dunder method name', NeededInput.OWNER_PICK)
        source_path, enclosure, function = cls.locate_function(snapshot, target, test_line=test_line)
        pref_names = frozenset(s.rsplit('.', 1)[-1] for s in required_tested_symbols) if required_tested_symbols else base_selection.preferred_tested_names(snapshot)
        site = NeedsInput.require_some(find_dispatch_site(function, test_line, preferred_tested_names=pref_names), f'type test at {source_path}:{test_line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE)
        parsed_module = snapshot.parsed_module_for_source_path(source_path)
        parents = parsed_module.fact(ModuleNodeIndex).parents
        index = snapshot.required_class_family_index
        classes_by_symbol = index.classes_by_symbol
        resolver = AnsweredMethod(snapshot, base_selection.resolver_class(snapshot), function)
        has_string_tag_arms = any(bool(_decode_string_tag_arm_key(arm.arm_key)) for arm in site.arms)
        if has_string_tag_arms:
            try:
                subject_roots = _resolve_subject_roots(snapshot, resolver, enclosure, function, site, parents, source_path)
            except ValueError:
                if site.kind.receiver == 'self':
                    site = replace(site, kind=ClassDispatchKind())
                    subject_roots = _resolve_subject_roots(snapshot, resolver, enclosure, function, site, parents, source_path)
                else:
                    raise
            subject_family = frozenset().union(*(frozenset.intersection(*(frozenset((s, *index.descendant_symbols(s))) for s in br)) for br in subject_roots))
            site, resolved_arm_symbols, all_tested_symbols = _resolve_string_tag_arms_for_family(snapshot, site, subject_family)
        else:
            resolved_arm_symbols = []
            all_tested_symbols = []
            for arm in site.arms:
                arm_syms: list[str] = []
                for expr in arm.tested_exprs:
                    if not (sym := resolver.class_symbol(source_path, expr, cast(dict[ast.AST, ast.AST], parents))) or sym not in classes_by_symbol:
                        raise NeedsInput(f'`{ast.unparse(expr)}` is not a class declared in the scan', NeededInput.SOURCE_CHANGE)
                    arm_syms.append(sym)
                    all_tested_symbols.append(sym)
                resolved_arm_symbols.append(tuple(arm_syms))
            subject_roots = _resolve_subject_roots(snapshot, resolver, enclosure, function, site, parents, source_path)
            subject_family = frozenset().union(*(frozenset.intersection(*(frozenset((s, *index.descendant_symbols(s))) for s in br)) for br in subject_roots))
        NeedsInput.fail_if(required_tested_symbols and not frozenset(required_tested_symbols).issubset(all_tested_symbols), f'type test at {source_path}:{test_line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE)
        base, base_symbol = base_selection.select_base(snapshot, subject_roots, site.arms, resolved_arm_symbols, ast.unparse(site.subject))
        NeedsInput.fail_if(PythonSourcePathPolicy.crosses_test_to_production_boundary(source_path, base.file_path) or any(PythonSourcePathPolicy.crosses_test_to_production_boundary(source_path, classes_by_symbol[s].file_path) for s in all_tested_symbols), f'test module {source_path} cannot push dispatch `{method_name}` onto production class `{base.qualname}` in {base.file_path}', NeededInput.SOURCE_CHANGE)
        site = _unwrap_leading_narrowing_aliases(function, site)
        folds_onto_base = len(site.arms) == 1 and resolved_arm_symbols == [(base_symbol,)] and not site.arms[0].exact and site.arms[0].embeds_default
        if site.checks_local_store_escapes and not folds_onto_base and (escaping := escaping_local_stores(function, site.replaced_ast_nodes(), (*(a.body for a in site.arms), site.default_body))) and (upgraded := _upgrade_dispatch_site_to_assigning(function, site, escaping)):
            site = upgraded
        all_site_bodies = (*(a.body for a in site.arms), site.default_body)
        if not folds_onto_base and not isinstance(function, ast.AsyncFunctionDef) and any(_has_top_level_yield(b) for b in all_site_bodies) and not any(isinstance(n, ast.Return) and optional_values(n) for b in all_site_bodies for n, _ in _iter_arm_scope_nodes(b)) and (upgraded_y := site.with_yielding_arms(tuple(replace(a, body=_ensure_generator_body(a.body)) for a in site.arms), _ensure_generator_body(site.default_body))) is not None:
            site = upgraded_y
        checked_arms = () if folds_onto_base else site.arms
        checked_arm_symbols: list[tuple[str, ...]] = [] if folds_onto_base else resolved_arm_symbols
        receiver = site.kind.receiver
        enclosing_locals = enclosure.enclosing_local_names() | (_enclosing_comprehension_locals(site.test_nodes[0], function, parents) if site.test_nodes else frozenset())
        outer_aliases = _outer_receiver_aliases(function, site, (site.arms[0].body,) if folds_onto_base else (*(a.body for a in site.arms), site.default_body), enclosing_locals=enclosing_locals)
        rewritten_arms: list[ResolvedTargetArm] = []
        if folds_onto_base:
            rewritten_default = _rewrite_subject_to_receiver(site.arms[0].body, site.subject, receiver, alias=site.arms[0].alias, outer_receiver_aliases=outer_aliases)
        else:
            rewritten_arms = [ResolvedTargetArm(tuple(ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes_by_symbol[s].file_path, classes_by_symbol[s].qualname)) for s in syms), syms, _rewrite_subject_to_receiver(arm.body, site.subject, receiver, alias=arm.alias, outer_receiver_aliases=outer_aliases), arm.exact) for arm, syms in zip(site.arms, resolved_arm_symbols)]
            rewritten_default = _rewrite_subject_to_receiver(site.default_body, site.subject, receiver, outer_receiver_aliases=outer_aliases)
        captured_args, is_async = _analyze_arm_bodies(function, site, (*(a.body for a in rewritten_arms), rewritten_default), outer_receiver_aliases=outer_aliases, enclosing_locals=enclosing_locals)
        if method_name in (matching := _matching_existing_dispatch_methods(snapshot, parsed_module, test_line, subject_family, base, base_symbol, checked_arms, checked_arm_symbols, site.kind, rewritten_default, tuple(a.body for a in rewritten_arms), captured_args, is_async, site.is_yielding)):
            return cls(source_path=source_path, test_line=test_line, function=function, site=site, base=base, base_symbol=base_symbol, arms=tuple(rewritten_arms), default_body=rewritten_default, captured_args=captured_args, is_async=is_async, method_target=ExistingDispatchMethod(method_name), matching_existing_methods=matching, enclosure=enclosure, outer_receiver_aliases=outer_aliases)
        pos_params = (*function.args.posonlyargs, *function.args.args)
        override_decorators = site.kind.in_place_override_decorators(function, base.node) if site.is_whole_function and not folds_onto_base and not outer_aliases and method_name == function.name and enclosure.class_receiver_symbol(snapshot) == base_symbol and bool(pos_params) and isinstance(site.subject, ast.Name) and site.subject.id == pos_params[0].arg and site.render_in_place_default(rewritten_default) is not None else None
        is_in_place = override_decorators is not None
        mro_plan = cls._require_dispatch_mro_safe(snapshot, subject_family, base, base_symbol, checked_arms, checked_arm_symbols, method_name, allow_existing_base_binding=is_in_place)
        if not is_in_place:
            updated_args, frozen_cyclic = _forward_unimportable_consumer_globals(snapshot, parsed_module, test_line, function, receiver, enclosing_locals, captured_args, [(base, mro_plan.base_body_for(rewritten_arms, rewritten_default)), *((tc, ra.body) for i, ra in enumerate(rewritten_arms) for tc in mro_plan.arm_override_targets(i, ra, base)), *((tc, rewritten_default) for tc in mro_plan.default_override_targets)])
            if frozen_cyclic:
                captured_args = updated_args
                rewritten_arms = [replace(a, body=_strip_cyclic_local_annotations(a.body, frozen_cyclic)) for a in rewritten_arms]
                rewritten_default = _strip_cyclic_local_annotations(rewritten_default, frozen_cyclic)
        if not folds_onto_base:
            param_names = tuple(a.param_name for a in captured_args)
            fwd_args, fwd_kws = _forward_call_arguments(function.args) if is_in_place else ([], [])
            finalized: list[ResolvedTargetArm] = []
            for arm_idx, (arm, ra) in enumerate(zip(site.arms, rewritten_arms, strict=True)):
                if not arm.falls_through_to_default:
                    finalized.append(ra)
                    continue
                if arm_idx in mro_plan.super_safe_arms:
                    if is_in_place:
                        sc: ast.expr = ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super', ctx=ast.Load()), args=[], keywords=[]), attr=method_name, ctx=ast.Load()), args=copy.deepcopy(fwd_args), keywords=copy.deepcopy(fwd_kws))
                        fb: tuple[ast.stmt, ...] = (ast.Expr(value=ast.YieldFrom(value=sc)),) if site.is_yielding else (ast.Return(value=ast.Await(value=sc) if is_async else sc),)
                    else:
                        fb = (_super_fallback_return(method_name, param_names, is_async=is_async, is_yielding=site.is_yielding),)
                else:
                    fb = rewritten_default
                finalized.append(replace(ra, body=(*ra.body, *fb)))
            rewritten_arms = finalized
            NeedsInput.fail_if(has_numbered_declaration_suffix(method_name), f'method name `{method_name}` uses a numbered suffix; choose a domain method name', NeededInput.OWNER_PICK)
            arm_bodies = (*(a.body for a in rewritten_arms), rewritten_default)
            if is_in_place:
                _require_non_church_dispatch(base.qualname, arm_bodies, frozenset(p for p in _function_signature_param_names(function.args) if p != receiver), receiver)
            else:
                require_non_trampoline_dispatch(base.qualname, arm_bodies, captured_args, receiver)
        if is_in_place:
            local_exclusions = frozenset((receiver, *_function_signature_param_names(function.args)))
            default_expr_stmts = tuple(ast.Expr(value=e) for e in _function_signature_default_exprs(function.args))
            probe_rat = f'Split `{base.qualname}.{method_name}` in place.'
            for ra in rewritten_arms:
                for tc in ra.targets:
                    _cross_module_imports_for_body(snapshot, parsed_module, test_line, tc, (*ra.body, *default_expr_stmts), local_exclusions, probe_rat)
            if default_expr_stmts:
                for po in mro_plan.precedence_overrides:
                    _cross_module_imports_for_body(snapshot, parsed_module, test_line, po.target, default_expr_stmts, local_exclusions, probe_rat)
            assert override_decorators is not None
            method_target: DispatchMethodTarget = InPlaceBaseDispatchMethod(method_name, override_decorators)
        else:
            local_exclusions = frozenset((receiver, *(a.param_name for a in captured_args)))
            probe_rat = f'Push `{method_name}` onto `{base.qualname}`.'
            _cross_module_imports_for_body(snapshot, parsed_module, test_line, base, mro_plan.base_body_for(rewritten_arms, rewritten_default), local_exclusions, probe_rat)
            for arm_idx, ra in enumerate(rewritten_arms):
                for tc in mro_plan.arm_override_targets(arm_idx, ra, base):
                    _cross_module_imports_for_body(snapshot, parsed_module, test_line, tc, ra.body, local_exclusions, probe_rat)
            for tc in mro_plan.default_override_targets:
                _cross_module_imports_for_body(snapshot, parsed_module, test_line, tc, rewritten_default, local_exclusions, probe_rat)
            method_target = NewDispatchMethod(method_name, docstring.strip() if docstring else None)
        return cls(source_path=source_path, test_line=test_line, function=function, site=site, base=base, base_symbol=base_symbol, arms=tuple(rewritten_arms), default_body=rewritten_default, captured_args=captured_args, is_async=is_async, method_target=method_target, matching_existing_methods=matching, enclosure=enclosure, outer_receiver_aliases=outer_aliases, mro_plan=mro_plan)
    @staticmethod
    def _reordered_base_permutation(snapshot: CodemodSourceSnapshot, authority: ClassMroAuthority, compact_classes: Mapping[str, CompactIndexedClass], decl: CompactIndexedClass, winner_symbol: str, arm_symbols: tuple[str, ...]) -> tuple[ResolvedClassTarget, tuple[int, ...]] | None:
        if not decl.base_references_are_complete or not decl.class_header_is_reconstructible or not authority.bases.creation_is_static(decl) or decl.file_path not in snapshot.sources_by_file_path:
            return None
        target_cls = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname))
        if len(target_cls.node.bases) != len(decl.base_references) or not ClassHeaderSpanSourceAuthority(node=target_cls.node, source=snapshot.sources_by_file_path[target_cls.file_path]).can_rewrite:
            return None
        win_idx: int | None = None
        arm_idx: int | None = None
        for idx, ref in enumerate(decl.base_references):
            if (b_sym := ref.qualified_name) not in compact_classes:
                continue
            if (b_mro := authority.resolve(b_sym).mro_type) is None:
                return None
            b_order = frozenset(d.symbol for d in b_mro.declarations)
            if win_idx is None and winner_symbol in b_order:
                win_idx = idx
            if arm_idx is None and any(s in b_order for s in arm_symbols):
                arm_idx = idx
        return None if win_idx is None or arm_idx is None or arm_idx <= win_idx else (target_cls, (*range(win_idx), arm_idx, *range(win_idx, arm_idx), *range(arm_idx + 1, len(decl.base_references))))
    @staticmethod
    def _verify_reorder_lookup_neutral(snapshot: CodemodSourceSnapshot, old_authority: ClassMroAuthority, new_authority: ClassMroAuthority, compact_classes: Mapping[str, CompactIndexedClass], affected_symbols: Sequence[str]) -> bool:
        slots_cache: dict[str, bool] = {}
        fields_cache: dict[str, bool] = {}
        def nonempty_slots(d: CompactIndexedClass) -> bool:
            if d.symbol not in slots_cache:
                slots_cache[d.symbol] = _has_nonempty_slots(snapshot, d)
            return slots_cache[d.symbol]
        def annotated_fields(d: CompactIndexedClass) -> bool:
            if d.symbol not in fields_cache:
                fields_cache[d.symbol] = _has_annotated_instance_fields(snapshot, d)
            return fields_cache[d.symbol]
        for sym in affected_symbols:
            old_mro, new_mro = old_authority.resolve(sym).mro_type, new_authority.resolve(sym).mro_type
            if old_mro is None or new_mro is None or tuple(e for e in old_mro.__mro__ if not isinstance(e, DeclarationMroType)) != tuple(e for e in new_mro.__mro__ if not isinstance(e, DeclarationMroType)):
                return False
            old_decls, new_decls = old_mro.declarations, new_mro.declarations
            for name in {n for d in old_decls for n in d.member_binding_names}:
                pred = nonempty_slots if name == '__slots__' else (lambda d, n=name: n in d.member_binding_names)
                if tuple(d.symbol for d in old_decls if pred(d)) != tuple(d.symbol for d in new_decls if pred(d)):
                    return False
            if (decl_obj := compact_classes.get(sym)) is not None and decl_obj.dataclass_declaration.generates_construction and tuple(d.symbol for d in old_decls if annotated_fields(d)) != tuple(d.symbol for d in new_decls if annotated_fields(d)):
                return False
        return True
    @classmethod
    def _require_dispatch_mro_safe(cls, snapshot: CodemodSourceSnapshot, subject_family: frozenset[str], base: ResolvedClassTarget, base_symbol: str, arms: tuple[TypeTestArm, ...], resolved_arm_symbols: list[tuple[str, ...]], method_name: str, *, allow_existing_base_binding: bool=False) -> _MroDispatchPlan:
        classes_by_symbol = snapshot.required_class_family_index.classes_by_symbol
        exact_base_arm_idx: int | None = None
        if not allow_existing_base_binding and len((base_arm_indices := [i for i, syms in enumerate(resolved_arm_symbols) if base_symbol in syms])) == 1 and arms[base_arm_indices[0]].is_exact_base_arm():
            exact_base_arm_idx = base_arm_indices[0]
        owner_arm: dict[str, int | None] = {base_symbol: exact_base_arm_idx}
        arm_targets: list[tuple[str, ResolvedClassTarget]] = []
        for arm_idx, syms in enumerate(resolved_arm_symbols):
            for sym in syms:
                if sym == base_symbol and arm_idx == exact_base_arm_idx:
                    continue
                NeedsInput.fail_if(sym in owner_arm, f'`{classes_by_symbol[sym].qualname}` is tested in conflicting arms', NeededInput.PROOF)
                arm_targets.append((sym, ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes_by_symbol[sym].file_path, classes_by_symbol[sym].qualname))))
                owner_arm[sym] = arm_idx
        compact_index = snapshot.compact_class_index
        compact_classes = compact_index.classes_by_symbol
        authority = compact_index.declared_mro_authority
        def expected_arm_for(symbol: str, order: tuple[str, ...]) -> int | None:
            return next((i for i, (a, syms) in enumerate(zip(arms, resolved_arm_symbols)) if (symbol in syms if a.exact else any(t in order for t in syms))), None)
        default_override_targets: list[tuple[str, ResolvedClassTarget]] = []
        if exact_base_arm_idx is not None:
            default_decls: dict[str, tuple[CompactIndexedClass, ...]] = {}
            for sym in sorted(subject_family):
                mro = NeedsInput.require_some(authority.resolve(sym).mro_type, f'`{sym}` has an open MRO, so dispatch of `{method_name}` cannot be proved', NeededInput.PROOF)
                if expected_arm_for(sym, tuple(d.symbol for d in mro.declarations)) is None:
                    default_decls[sym] = mro.declarations
            default_set = frozenset(default_decls)
            for sym in sorted(default_decls):
                if any(d.symbol in default_set for d in default_decls[sym][1:]):
                    continue
                NeedsInput.fail_if(sym in owner_arm, f'`{classes_by_symbol[sym].qualname}` is tested in conflicting arms', NeededInput.PROOF)
                default_override_targets.append((sym, ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget.for_symbol(classes_by_symbol[sym].file_path, classes_by_symbol[sym].qualname))))
                owner_arm[sym] = None
        def evaluate_family(active_auth: ClassMroAuthority) -> tuple[list[tuple[str, tuple[CompactIndexedClass, ...], str, int | None]], dict[str, tuple[str, int | None, tuple[CompactIndexedClass, ...]]]]:
            evaluated: list[tuple[str, tuple[CompactIndexedClass, ...], str, int | None]] = []
            mismatches: dict[str, tuple[str, int | None, tuple[CompactIndexedClass, ...]]] = {}
            for sym in sorted(subject_family):
                mro = NeedsInput.require_some(active_auth.resolve(sym).mro_type, f'`{sym}` has an open MRO, so dispatch of `{method_name}` cannot be proved', NeededInput.PROOF)
                exp = expected_arm_for(sym, tuple(d.symbol for d in mro.declarations))
                if (winner := next((d.symbol for d in mro.declarations if d.symbol in owner_arm), None)) is None:
                    raise NeedsInput(f'`{sym}` reaches neither `{base.qualname}` nor any tested class', NeededInput.PROOF)
                if owner_arm[winner] != exp:
                    mismatches[sym] = (winner, exp, mro.declarations)
                evaluated.append((sym, mro.declarations, winner, exp))
            return (evaluated, mismatches)
        def raise_mismatch(symbol: str, winner: str) -> None:
            raise NeedsInput(f'`{symbol}` would dispatch `{method_name}` via `{winner}`, which disagrees with the original type-test branch order', NeededInput.PROOF)
        evaluated, conflicts = evaluate_family(authority)
        base_reorders: list[BaseReorderPlan] = []
        precedence_overrides: list[PrecedenceOverridePlan] = []
        if conflicts:
            for sym, (winner, exp, _decls) in conflicts.items():
                if exp is None or arms[exp].exact or winner == sym or any(t in compact_index.ancestor_symbols(winner) for t in resolved_arm_symbols[exp]):
                    raise_mismatch(sym, winner)
            c_exp = {s: e for s, (_w, e, _d) in conflicts.items()}
            minimal = [s for s in sorted(conflicts) if not any(c_exp.get(d.symbol) == c_exp[s] for d in conflicts[s][2][1:])]
            accepted: dict[str, tuple[BaseReorderPlan, CompactIndexedClass]] = {}
            for sym in minimal:
                winner, exp, _ = conflicts[sym]
                assert exp is not None
                if (decl := compact_classes.get(sym)) is None or (cand := cls._reordered_base_permutation(snapshot, authority, compact_classes, decl, winner, resolved_arm_symbols[exp])) is None:
                    continue
                tc, perm = cand
                new_refs = tuple(decl.base_references[i] for i in perm)
                patched = replace(decl, base_references=new_refs, resolved_base_symbols=tuple(r.qualified_name for r in new_refs if r.qualified_name in compact_classes))
                if cls._verify_reorder_lookup_neutral(snapshot, authority, ClassMroAuthority({**compact_classes, sym: patched}, bases=authority.bases), compact_classes, (sym, *compact_index.descendant_symbols(sym))):
                    accepted[sym] = (BaseReorderPlan(tc, sym, perm), patched)
            if accepted and cls._verify_reorder_lookup_neutral(snapshot, authority, (joint_auth := ClassMroAuthority({**compact_classes, **{s: pd for s, (_p, pd) in accepted.items()}}, bases=authority.bases)), compact_classes, sorted(frozenset().union(*((s, *compact_index.descendant_symbols(s)) for s in accepted)))):
                base_reorders = [plan for _, (plan, _) in sorted(accepted.items())]
                evaluated, conflicts = evaluate_family(joint_auth)
            if conflicts:
                r_exp = {s: e for s, (_w, e, _d) in conflicts.items()}
                tier2_min = [s for s in sorted(conflicts) if not any(r_exp.get(d.symbol) == r_exp[s] for d in conflicts[s][2][1:])]
                tier2_set = frozenset(tier2_min)
                bindings, import_graph = snapshot.module_binding_proof, snapshot.module_import_graph
                tier2_plans: dict[str, PrecedenceOverridePlan] = {}
                for sym in tier2_min:
                    winner, exp, _ = conflicts[sym]
                    decl, w_decl = compact_classes.get(sym), compact_classes.get(winner)
                    if exp is None or arms[exp].exact or decl is None or w_decl is None or '.' in w_decl.qualname or decl.file_path not in snapshot.sources_by_file_path or w_decl.file_path not in snapshot.sources_by_file_path:
                        raise_mismatch(sym, winner)
                    tc = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=decl.file_path, qualname=decl.qualname))
                    wt = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=w_decl.file_path, qualname=w_decl.qualname))
                    actual = bindings.reference_or_builtin_witness_at(snapshot.parsed_module_for_source_path(tc.file_path), ast.Name(id=w_decl.qualname, ctx=ast.Load()), line=tc.node.lineno)
                    imp_src: str | None = None
                    if actual is not None:
                        if actual.qualified_name != winner:
                            raise_mismatch(sym, winner)
                    elif wt.file_path == tc.file_path:
                        raise_mismatch(sym, winner)
                    else:
                        try:
                            imp_src = import_graph.required_import_source(importing_file_path=tc.file_path, imported_file_path=wt.file_path, imported_name=w_decl.qualname)
                        except ValueError:
                            raise_mismatch(sym, winner)
                    tier2_plans[sym] = PrecedenceOverridePlan(tc, sym, wt, winner, exp, imp_src)
                updated_eval: list[tuple[str, tuple[CompactIndexedClass, ...], str, int | None]] = []
                for sym, decls, winner, exp in evaluated:
                    if (fh := next((d.symbol for d in decls if d.symbol in tier2_set or d.symbol in owner_arm), None)) in tier2_plans:
                        plan = tier2_plans[fh]
                        seen_w, delegated = False, None
                        for d in decls:
                            if not seen_w:
                                if d.symbol == plan.winner_symbol:
                                    seen_w = True
                                continue
                            if d.symbol in owner_arm:
                                delegated = d.symbol
                                break
                        if delegated is None or owner_arm[delegated] != exp:
                            raise_mismatch(sym, winner)
                        updated_eval.append((sym, decls, delegated, exp))
                    else:
                        if owner_arm[winner] != exp:
                            raise_mismatch(sym, winner)
                        updated_eval.append((sym, decls, winner, exp))
                evaluated = updated_eval
                precedence_overrides = [tier2_plans[s] for s in sorted(tier2_plans)]
        resolved_mros = [(s, d, w) for s, d, w, _ in evaluated]
        if not allow_existing_base_binding and method_name in base.bound_names:
            raise NeedsInput(f'`{base.qualname}` already binds `{method_name}`', NeededInput.OWNER_PICK)
        for sym, tc in arm_targets:
            NeedsInput.fail_if(method_name in tc.bound_names, f'`{tc.qualname}` already binds `{method_name}`', NeededInput.OWNER_PICK)
            if base_symbol not in (sym, *compact_index.ancestor_symbols(sym)):
                for rel in (*compact_index.ancestor_symbols(sym), *compact_index.descendant_symbols(sym)):
                    if (rd := compact_classes.get(rel)) is not None and method_name in rd.member_binding_names:
                        raise NeedsInput(f"`{rd.qualname}` already declares `{method_name}` along mixin `{tc.qualname}`'s hierarchy", NeededInput.OWNER_PICK)
        for tc in (*(t for _, t in default_override_targets), *(po.target for po in precedence_overrides)):
            NeedsInput.fail_if(method_name in tc.bound_names, f'`{tc.qualname}` already binds `{method_name}`', NeededInput.OWNER_PICK)
        added_override_syms = frozenset((*(s for s, _ in arm_targets), *(s for s, _ in default_override_targets), *(po.symbol for po in precedence_overrides)))
        po_by_sym = {po.symbol: po for po in precedence_overrides}
        for sym, decls, winner in resolved_mros:
            active_po = next((po_by_sym[d.symbol] for d in decls if d.symbol in po_by_sym), None)
            skipping = False
            for d in decls:
                if d.symbol == winner:
                    break
                if active_po is not None:
                    if d.symbol == active_po.symbol:
                        skipping = True
                        continue
                    if skipping:
                        if d.symbol == active_po.winner_symbol:
                            skipping = False
                        continue
                if method_name in d.member_binding_names:
                    if allow_existing_base_binding and winner == base_symbol and not any(x.symbol in added_override_syms for x in decls):
                        break
                    raise NeedsInput(f'`{d.symbol}` already declares `{method_name}` ahead of `{base.qualname}` for `{sym}`', NeededInput.OWNER_PICK)
        arm_has_member: set[int] = set()
        super_unsafe: set[int] = set()
        for _sym, decls, winner in resolved_mros:
            if (wa := owner_arm.get(winner)) is None:
                continue
            arm_has_member.add(wa)
            after_w, next_owner, conflict = False, None, False
            for d in decls:
                if not after_w:
                    if d.symbol == winner:
                        after_w = True
                    continue
                if d.symbol in owner_arm:
                    next_owner = d.symbol
                    break
                if method_name in d.member_binding_names:
                    conflict = True
                    break
            if next_owner != base_symbol or conflict:
                super_unsafe.add(wa)
        return _MroDispatchPlan(frozenset(arm_has_member - super_unsafe), tuple(base_reorders), tuple(precedence_overrides), exact_base_arm_idx, tuple(t for _, t in default_override_targets))
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        geoms: dict[str, SourceTextGeometry] = {}
        def geometry(fp: str) -> SourceTextGeometry: return geoms.setdefault(fp, SourceTextGeometry(snapshot.sources_by_file_path[fp]))
        param_names = tuple(a.param_name for a in self.captured_args)
        src_geom = geometry(self.source_path)
        start, end = self.site.replaced_offsets(src_geom)
        if not (line_indent := src_geom.source[src_geom.source.rfind('\n', 0, start) + 1:start]).isspace():
            line_indent = ''
        rep_text = self.method_target.consumer_replacement(self, line_indent)
        target_edits, target_retained = self.method_target.member_and_import_edits(self, snapshot, geometry, param_names, rationale)
        retained = set(names_loaded_in_source(line_indent + rep_text)) | set(target_retained)
        obsolete = (*self.site.tested_expr_nodes(), *self.site.replaced_ast_nodes())
        return (*src_geom.physical_edits(file_path=self.source_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=rep_text),), rationale=rationale), *target_edits, *obsolete_import_edits(snapshot, self.source_path, obsolete, rationale, retained_names=frozenset(retained)))

def _enclosing_comprehension_locals(node: ast.AST, function: FunctionNode, parents: AstParentIndex) -> frozenset[str]:
    names: set[str] = set()
    cur = parents.get(node)
    while cur is not None and cur is not function:
        if isinstance(cur, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            names.update(c.id for g in cur.generators for c in ast.walk(g.target) if isinstance(c, ast.Name))
        cur = parents.get(cur)
    return frozenset(names)

@dataclass(frozen=True)
class TautologicalTypeTestProof:
    source_path: str
    function_name: str
    tested_qualname: str
    replace_start: int
    replace_end: int
    replacement_text: str
    obsolete_nodes: tuple[ast.AST, ...]
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, test_line: int, *, required_tested_symbols: Sequence[str]=()) -> TautologicalTypeTestProof:
        source_path, enclosure, function = TypeTestDispatchProof.locate_function(snapshot, target, test_line=test_line)
        site = find_dispatch_site(function, test_line, preferred_tested_names=frozenset(s.rsplit('.', 1)[-1] for s in required_tested_symbols))
        NeedsInput.fail_if(site is None or len(site.arms) != 1, f'type test at {source_path}:{test_line} is not a tautological guard', NeededInput.PROOF)
        site = site.with_tautological_conjunction()
        arm = site.arms[0]
        NeedsInput.fail_if(not arm.is_plain_tautological_arm() or not _is_pure_subject(site.subject), f'type test at {source_path}:{test_line} is not a tautological guard', NeededInput.PROOF)
        if isinstance(site.subject, ast.Name) and site.subject.id in LEXICAL_SCOPE_BINDING_AUTHORITY.argument_names(function):
            raise NeedsInput(f'`{site.subject.id}` is a function parameter; defensive runtime guards on parameters are retained', NeededInput.PROOF)
        parents = snapshot.parsed_module_for_source_path(source_path).fact(ModuleNodeIndex).parents
        index = snapshot.required_class_family_index
        classes_by_symbol = index.classes_by_symbol
        resolver = AnsweredMethod(snapshot, SharedAncestorBaseSelection().resolver_class(snapshot), function)
        tested_symbols: list[str] = []
        for expr in (*arm.tested_exprs, *site.extra_conjunctive_tested_exprs):
            if (sym := resolver.class_symbol(source_path, expr, cast(dict[ast.AST, ast.AST], parents))) is None or sym not in classes_by_symbol:
                raise NeedsInput(f'`{ast.unparse(expr)}` is not a class declared in the scan', NeededInput.SOURCE_CHANGE)
            tested_symbols.append(sym)
        NeedsInput.fail_if(required_tested_symbols and not frozenset(required_tested_symbols).issubset(tested_symbols), f'type test at {source_path}:{test_line} does not match required tested class', NeededInput.PROOF)
        subject_roots = _resolve_subject_roots(snapshot, resolver, enclosure, function, site, parents, source_path)
        subject_family = frozenset().union(*(frozenset.intersection(*(frozenset((s, *index.descendant_symbols(s))) for s in br)) for br in subject_roots))
        for sym in tested_symbols:
            if not subject_family or not all(sym in (m, *index.ancestor_symbols(m)) for m in subject_family):
                raise NeedsInput(f'`{ast.unparse(site.subject)}` is not proved to inhabit `{classes_by_symbol[sym].qualname}`', NeededInput.PROOF)
        start, end, text, obs = NeedsInput.require_some(site.tautological_unwrap_edit(SourceTextGeometry(snapshot.sources_by_file_path[source_path])), f'tautological type test at {source_path}:{test_line} cannot be unwrapped cleanly', NeededInput.PROOF)
        return cls(source_path, function.name, classes_by_symbol[tested_symbols[0]].qualname, start, end, text, obs)
    @classmethod
    def try_proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, test_line: int, *, required_tested_symbols: Sequence[str]=()) -> TautologicalTypeTestProof | None:
        try:
            return cls.proved(snapshot, target, test_line, required_tested_symbols=required_tested_symbols)
        except ValueError:
            return None
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        geom = SourceTextGeometry(snapshot.sources_by_file_path[self.source_path])
        if not (line_indent := geom.source[geom.source.rfind('\n', 0, self.replace_start) + 1:self.replace_start]).isspace():
            line_indent = ''
        return (*geom.physical_edits(file_path=self.source_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=self.replace_start, end_offset=self.replace_end, replacement_source=self.replacement_text),), rationale=rationale), *obsolete_import_edits(snapshot, self.source_path, self.obsolete_nodes, rationale, retained_names=frozenset(names_loaded_in_source(line_indent + self.replacement_text)) if self.replacement_text else frozenset()))
    def rationale(self) -> str:
        return f'Removes the tautological `{self.tested_qualname}` type test in `{self.function_name}` because its subject is already proved to inherit `{self.tested_qualname}`.'

@dataclass(frozen=True, kw_only=True)
class EliminateTautologicalTypeTestOperation(RepositorySourceReprovedOperation):
    test_line: int
    def __post_init__(self) -> None:
        if self.test_line < 1:
            raise ValueError('test_line must be a positive line number')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        proof = TautologicalTypeTestProof.proved(snapshot, self.target, self.test_line)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))

@dataclass(frozen=True, kw_only=True)
class PushTypeTestDispatchOperation(RepositorySourceReprovedOperation):
    test_line: int
    base: SourceRewriteTarget
    method_name: str
    docstring: str | None = None
    def __post_init__(self) -> None:
        if self.test_line < 1:
            raise ValueError('test_line must be a positive line number')
        if not self.method_name.isidentifier() or keyword_module.iskeyword(self.method_name):
            raise ValueError('method_name must be a Python identifier')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        proof = TypeTestDispatchProof.proved(snapshot, self.target, self.test_line, ExplicitBaseSelection(self.base), self.method_name, self.docstring)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))

@dataclass(frozen=True, kw_only=True)
class PushInferredTypeTestDispatchOperation(RepositorySourceReprovedOperation):
    test_line: int
    base_file_path: str = codemod_payload_field(RequiredStringPayloadValueCodec(), default='')
    base_qualname: str = codemod_payload_field(RequiredStringPayloadValueCodec(), default='')
    method_name: str = codemod_payload_field(RequiredStringPayloadValueCodec(), default='')
    docstring: str = codemod_payload_field(RequiredStringPayloadValueCodec(), default='')
    def __post_init__(self) -> None:
        if self.test_line < 1:
            raise ValueError('test_line must be a positive line number')
        if self.method_name and (not self.method_name.isidentifier() or keyword_module.iskeyword(self.method_name)):
            raise ValueError('method_name must be a Python identifier')
        if bool(self.base_file_path) != bool(self.base_qualname):
            raise ValueError('base_file_path and base_qualname must both be set or both be empty')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base_selection: TargetBaseSelection = ExplicitBaseSelection(SourceRewriteTarget(file_path=self.base_file_path, qualname=self.base_qualname)) if self.base_file_path else SharedAncestorBaseSelection()
        explicit_doc = self.docstring or None
        if self.method_name:
            proof = TypeTestDispatchProof.proved(snapshot, self.target, self.test_line, base_selection, self.method_name, explicit_doc)
            return proof.edits(snapshot, self.rationale_text(proof.rationale()))
        if (probe := TypeTestDispatchProof.proved(snapshot, self.target, self.test_line, base_selection, '__nra_probe_method', None)).matching_existing_methods:
            resolved_method, resolved_doc = probe.matching_existing_methods[0], explicit_doc
        else:
            _, _, fn = TypeTestDispatchProof.locate_function(snapshot, self.target)
            if probe.site.is_whole_function and not (fn.name.startswith('__') and fn.name.endswith('__')):
                resolved_method, resolved_doc = fn.name, explicit_doc or ast.get_docstring(fn)
            else:
                raise NeedsInput(f'embedded type test in `{self.target.qualname}` can push onto `{probe.base.qualname}`; pass `--method <name>`', NeededInput.OWNER_PICK)
        proof = TypeTestDispatchProof.proved(snapshot, self.target, self.test_line, ExplicitBaseSelection(SourceRewriteTarget(file_path=probe.base.file_path, qualname=probe.base.qualname)), resolved_method, resolved_doc)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))

class OwnTypeTestFindingRecipeSynthesizer(FindingEvidenceActionKeysMixin, FindingRecipeSynthesizer, PrewarmTypeCheckerMixin, TypeTestDispatchConcept):
    def evaluate_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext | None=None) -> FindingRecipeEvaluation:
        if context is None or not finding.evidence:
            return self.rejected_evaluation('pushing a type test onto its class family needs source context and evidence', (NeededInput.PROOF,))
        snapshot, primary = context.execution_snapshot(), finding.evidence[0]
        target = SourceRewriteTarget(file_path=primary.file_path, qualname=primary.symbol)
        try:
            _, _, function = TypeTestDispatchProof.locate_function(snapshot, target, test_line=primary.line)
        except ValueError as error:
            return self.stopped_evaluation(error)
        req_syms = finding.metrics.handle_evaluate_recipe_for_finding()
        pref_names = frozenset(s.rsplit('.', 1)[-1] for s in req_syms)
        cand_lines = tuple(dict.fromkeys(ev.line for ev in finding.evidence))
        line_req_syms = req_syms if len(cand_lines) == 1 else ()
        stopped: list[FindingRecipeEvaluation] = []
        covered: set[int] = set()
        for test_line in cand_lines:
            if test_line in covered:
                continue
            if (site := find_dispatch_site(function, test_line, preferred_tested_names=pref_names)) is None:
                stopped.append(self.stopped_evaluation(NeedsInput(f'type test at {primary.file_path}:{test_line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE)))
                continue
            for tn in site.test_nodes:
                covered.update(range(tn.lineno, (tn.end_lineno or tn.lineno) + 1))
            if (ev := self._evaluate_line(finding, context, snapshot, primary.symbol, target, function, test_line, site, line_req_syms)).candidate_recipes:
                return ev
            stopped.append(ev)
        return min(stopped, key=lambda e: NeededInput.priority_rank(e.needs))
    def _evaluate_line(self, finding: RefactorFinding, context: CodemodSelectorContext, snapshot: CodemodSourceSnapshot, primary_symbol: str, target: SourceRewriteTarget, function: FunctionNode, test_line: int, site: DispatchSite, req_syms: tuple[str, ...]) -> FindingRecipeEvaluation:
        if (taut := TautologicalTypeTestProof.try_proved(snapshot, target, test_line, required_tested_symbols=req_syms)) is not None:
            return self.prove_operation_for_finding(finding, context, EliminateTautologicalTypeTestOperation(target=target, test_line=test_line), taut.rationale())
        def _probe_existing() -> tuple[str, ...]:
            return TypeTestDispatchProof.proved(snapshot, target, test_line, SharedAncestorBaseSelection(), '__nra_probe_method', None, required_tested_symbols=req_syms).matching_existing_methods
        if (pick := finding.metrics.picked_base) is not None:
            try:
                method_name, docstring = pick.dispatch_method_selection(_probe_existing)
            except ValueError as error:
                return self.stopped_evaluation(error)
        else:
            try:
                probe = TypeTestDispatchProof.proved(snapshot, target, test_line, SharedAncestorBaseSelection(), '__nra_probe_method', None, required_tested_symbols=req_syms)
            except ValueError as error:
                return self.stopped_evaluation(error)
            if probe.matching_existing_methods:
                method_name, docstring = probe.matching_existing_methods[0], None
            elif site.is_whole_function and not (function.name.startswith('__') and function.name.endswith('__')):
                method_name, docstring = function.name, ast.get_docstring(function)
            else:
                return self.stopped_evaluation(NeedsInput(f'embedded type test in `{primary_symbol}` can push onto `{probe.base.qualname}`; supply `owner` `{primary_symbol}` with a method name and one-line judgement in `--codemod-owner-picks`', NeededInput.OWNER_PICK))
        try:
            proof = TypeTestDispatchProof.proved(snapshot, target, test_line, SharedAncestorBaseSelection(), method_name, docstring, required_tested_symbols=req_syms)
            op2 = PushTypeTestDispatchOperation(target=target, test_line=test_line, base=SourceRewriteTarget(file_path=proof.base.file_path, qualname=proof.base.qualname), method_name=method_name, docstring=docstring)
            return self.prove_operation_for_finding(finding, context, op2, proof.rationale())
        except ValueError as error:
            return self.stopped_evaluation(error)

__all__ = ('BoolOpSuffixDispatchSite', 'BooleanPredicateDispatchSite', 'ClassDispatchKind', 'DispatchKind', 'DispatchSite', 'EliminateTautologicalTypeTestOperation', 'InstanceDispatchKind', 'OwnTypeTestFindingRecipeSynthesizer', 'ParsedTypeTest', 'PushInferredTypeTestDispatchOperation', 'PushTypeTestDispatchOperation', 'ResolvedTargetArm', 'ReturningStatementDispatchSite', 'StatementDispatchSite', 'TautologicalTypeTestProof', 'TernaryDispatchSite', 'TypeTestArm', 'TypeTestDispatchProof', 'find_dispatch_site')
