"""Boundary decoding for raw mapping reads (`unmodeled_record_shape` and `MAPPING_READ` mirrors).

Two sibling codemod operations share one source-reproved AST proof (`MappingReadSiteProof`):
- `ExtractUnmodeledRecordOperation`: declares one `@dataclass(frozen=True)` with pure fields
  for an unmodeled 3+-key raw mapping shape, decodes the mapping once at the first safe
  statement before all reads, and replaces every key subscript/get with typed attribute access.
  The record declares only its fields: it inherits its decode classmethod, missing-key sentinel
  and required-key accessor from one `_MappingRecordBase` the scan declares, or from the package's
  copy of `mapping_record.MappingRecord` written the first time no declared base is importable.
- `DecodeMappingReadOperation` + `MappingReadDecodeRecipeBuilder`: decodes a raw mapping read
  that mirrors an already-declared concrete `@dataclass` (no `__post_init__`, no custom
  `__init__`, cycle-free import) directly into that authority at the boundary so NRA's
  semantic-descent graph marks the site `DERIVED`.
"""
from __future__ import annotations
from nominal_refactor_advisor.codemod_payload import PayloadObject
import ast
import copy
import inspect
import keyword
import re
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import ClassVar, Self
from nominal_refactor_advisor.ast_annotation_types import _parse_annotation_expr
from nominal_refactor_advisor.ast_projection import ExpressionReference
from nominal_refactor_advisor.class_families.parsed_index import IndexedClass
from nominal_refactor_advisor.codemod_authority_claims import ast_target_authority_claim_from_target
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import CodemodPayloadRecord
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.ast_tools import rewrite_ast
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, RefactorRecipe
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext, ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceFileCreation, SourceInsertion, SourceTargetEditor, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.foreign_family import AssignmentStatement, FunctionDefinition, ast_within
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.fresh_names import require_fresh_declaration_name
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors import mapping_record
from nominal_refactor_advisor.refactors.dataclass_projection import DataclassPayloadAuthorityTarget
from nominal_refactor_advisor.refactors.semantic_mirror import MappingSemanticMirrorRecipeBuilder, SemanticMirrorImportBoundary, SemanticMirrorOperationTargets, SemanticMirrorRecipeSeedLocations
from nominal_refactor_advisor.semantic_descent import PresentationProjectionKind
from nominal_refactor_advisor.source_location import SourceLocation
from nominal_refactor_advisor.refactor_concepts import NominalBoundaryConcept
_MUTATING_MAPPING_METHODS = frozenset({'clear', 'pop', 'popitem', 'setdefault', 'update'})
_BUILTIN_IGNORED_BASES = frozenset({'ABC', DeclaredFamily.__name__, 'Generic', 'Protocol', 'object'})
_FIELD_DEFAULT_KWARGS = frozenset({'default', 'default_factory'})
_FALSY_DEFAULT_REPRS = frozenset({'None', "''", '""', '0', '0.0', 'False', '[]', '{}', '()'})
_PURE_BUILTIN_CALLS = frozenset({'abs', 'bool', 'float', 'frozenset', 'int', 'len', 'list', 'max', 'min', 'round', 'set', 'sorted', 'str', 'sum', 'tuple'})
_MAPPING_ANNOTATION_NAMES = frozenset({'Mapping', 'MutableMapping', 'dict', 'Dict', 'JsonDict', PayloadObject.__name__})
_NON_MAPPING_ANNOTATION_NAMES = frozenset({'DataFrame', 'Match', 'Namespace', 'Row', 'Series', 'Tensor', 'ndarray'})
_NON_IDENT_RE = re.compile('[^A-Za-z0-9]+')
_ComprehensionNode = ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp

@dataclass(frozen=True)
class MappingReadSiteSpec(CodemodPayloadRecord):
    file_path: str
    line: int
    function_name: str
    subject_expr: str

    @classmethod
    def from_source_location(cls, location: SourceLocation, resolved_file_path: str) -> MappingReadSiteSpec | None:
        func_name, sep, subject = location.symbol.partition(':')
        return None if not sep or not func_name or (not subject) else cls(file_path=resolved_file_path, line=location.line, function_name=func_name, subject_expr=subject)
_NONE_CONST_AST = ast.Constant(value=None)

def _lazy_get_ast(decoded_var: str, field_name: str, sentinel_expr: str, default_ast: ast.expr) -> ast.expr:

    def _attr() -> ast.Attribute:
        return ast.Attribute(value=ast.Name(id=decoded_var, ctx=ast.Load()), attr=field_name, ctx=ast.Load())
    return ast.IfExp(test=ast.Compare(left=_attr(), ops=[ast.IsNot()], comparators=[ast.parse(sentinel_expr, mode='eval').body]), body=_attr(), orelse=copy.deepcopy(default_ast))

@dataclass(frozen=True, kw_only=True)
class _DirectReadAccess:

    def render_source(self, decoded_var: str, occ: _ReadOccurrence, *, default_source: str='None') -> str:
        return self._fn_render_source(self, decoded_var, occ, default_source=default_source) if self._fn_render_source is not None else self._base_render_source(decoded_var, occ, default_source=default_source)
    _state: tuple[object, ...] = ()
    _fn_render_source: object = None
    _fn_render_ast: object = None

    def render_ast(self, decoded_var: str, occ: _ReadOccurrence, *, default_ast: ast.expr=_NONE_CONST_AST) -> ast.expr:
        return self._fn_render_ast(self, decoded_var, occ, default_ast=default_ast) if self._fn_render_ast is not None else self._base_render_ast(decoded_var, occ, default_ast=default_ast)

    def _base_render_source(self, decoded_var: str, occ: _ReadOccurrence, *, default_source: str='None') -> str:
        return f'{decoded_var}.{_field_name_for_key(occ.key)}'

    def _base_render_ast(self, decoded_var: str, occ: _ReadOccurrence, *, default_ast: ast.expr=_NONE_CONST_AST) -> ast.expr:
        return ast.Attribute(value=ast.Name(id=decoded_var, ctx=ast.Load()), attr=_field_name_for_key(occ.key), ctx=ast.Load())

def _MethodRequireReadAccess(required_keys: frozenset[str], require_method: str, sentinel_expr: str) -> _DirectReadAccess:
    return _DirectReadAccess(_state=(required_keys, require_method, sentinel_expr), _fn_render_source=lambda self, decoded_var, occ, *, default_source='None': (f'({decoded_var}.{occ.field_name} if {decoded_var}.{occ.field_name} is not {self._state[2]} else {default_source})' if occ.is_get else f'{decoded_var}.{self._state[1]}({occ.field_name!r})') if occ.key in self._state[0] else self._base_render_source(decoded_var, occ, default_source=default_source), _fn_render_ast=lambda self, decoded_var, occ, *, default_ast=_NONE_CONST_AST: (_lazy_get_ast(decoded_var, occ.field_name, self._state[2], default_ast) if occ.is_get else ast.Call(func=ast.Attribute(value=ast.Name(id=decoded_var, ctx=ast.Load()), attr=self._state[1], ctx=ast.Load()), args=[ast.Constant(value=occ.field_name)], keywords=[])) if occ.key in self._state[0] else self._base_render_ast(decoded_var, occ, default_ast=default_ast))

@dataclass(frozen=True, kw_only=True)
class _BoundaryDecodeCall(ABC):

    def render_statement(self, indent: str, decoded_var: str, subject_expr: str) -> str:
        return self._fn_render_statement(self, indent, decoded_var, subject_expr)
    _state: tuple[object, ...] = ()
    _fn_render_statement: object = None
    _fn_render_expression: object = None

    def render_expression(self, subject_expr: str) -> str:
        return self._fn_render_expression(self, subject_expr)

def __classmethodboundarydecode_render_statement(self, indent: str, decoded_var: str, subject_expr: str) -> str:
    return f'{indent}{decoded_var} = {self._state[0]}.{self._state[1]}({subject_expr})\n'

def __classmethodboundarydecode_render_expression(self, subject_expr: str) -> str:
    return f'{self._state[0]}.{self._state[1]}({subject_expr})'

def _ClassmethodBoundaryDecode(class_name: str, method_name: str) -> _BoundaryDecodeCall:
    return _BoundaryDecodeCall(_state=(class_name, method_name), _fn_render_statement=__classmethodboundarydecode_render_statement, _fn_render_expression=__classmethodboundarydecode_render_expression)

def __inlineconstructorboundarydecode_render_statement(self, indent: str, decoded_var: str, subject_expr: str) -> str:
    inner_indent = f'{indent}    '
    return f"{indent}{decoded_var} = {self._state[0]}(\n{'\n'.join((f'{inner_indent}{ks.field_name}={ks.decode_value_expr(subject_expr, self._state[2])},' for ks in self._state[1]))}\n{indent})\n"

def __inlineconstructorboundarydecode_render_expression(self, subject_expr: str) -> str:
    return f"{self._state[0]}({', '.join((f'{ks.field_name}={ks.decode_value_expr(subject_expr, self._state[2])}' for ks in self._state[1]))})"

def _InlineConstructorBoundaryDecode(class_name: str, ordered_decode_specs: tuple[_ReadOccurrence, ...], sentinel_expr: str) -> _BoundaryDecodeCall:
    return _BoundaryDecodeCall(_state=(class_name, ordered_decode_specs, sentinel_expr), _fn_render_statement=__inlineconstructorboundarydecode_render_statement, _fn_render_expression=__inlineconstructorboundarydecode_render_expression)

@dataclass(frozen=True)
class _ExprGuardStep:
    positive_tests: tuple[ast.expr, ...] = ()
    negative_tests: tuple[ast.expr, ...] = ()

    def proves_key_present(self, canonical_subject: str, key: str) -> bool:
        return any((_test_proves_key_present(expr, canonical_subject, key) for expr in self.positive_tests)) or any((_test_proves_key_absent(expr, canonical_subject, key) for expr in self.negative_tests))

@dataclass(frozen=True, kw_only=True)
class _DecodeScopeSite(ABC):

    def is_occ_presence_guarded(self, occ: _ReadOccurrence, canonical_subject: str) -> bool:
        return self._fn_is_occ_presence_guarded(occ, canonical_subject)
    _state: tuple[object, ...] = ()
    _fn_is_occ_presence_guarded: object = None
    _fn_validate_expr_default_hoist: object = None
    _fn_build_site_edits: object = None

    def validate_expr_default_hoist(self, spec: MappingReadSiteSpec, key: str, first_get: _ReadOccurrence, default_node: ast.expr, loaded_names: frozenset[str], uncond_all_ids: set[int]) -> None:
        return self._fn_validate_expr_default_hoist(self, spec, key, first_get, default_node, loaded_names, uncond_all_ids)

    def build_site_edits(self, geometry: SourceTextGeometry, spec: MappingReadSiteSpec, scope_plan: _ScopedDecodePlan, decode_call: _BoundaryDecodeCall, read_access: _DirectReadAccess, rationale: str) -> tuple[list[SourceInsertion], list[SourceTextSpanReplacement]]:
        return self._fn_build_site_edits(self, geometry, spec, scope_plan, decode_call, read_access, rationale)

def __statementdecodesite_validate_expr_default_hoist(self, spec: MappingReadSiteSpec, key: str, first_get: _ReadOccurrence, default_node: ast.expr, loaded_names: frozenset[str], uncond_all_ids: set[int]) -> None:
    NeedsInput.fail_if(_stmts_modify_any_name((intervening := self._state[1][self._state[3]:first_get.stmt_chain[self._state[2] - 1][2]]), loaded_names), f'key {key!r} default reads a variable modified before `{spec.subject_expr}.get({key!r}, ...)`', NeededInput.SOURCE_CHANGE)
    if any((isinstance(node, ast.Call | ast.Subscript) for node in ast.walk(default_node))):
        is_pure_read = _is_pure_hoistable_expr(default_node)
        NeedsInput.fail_if(id(first_get.node) not in uncond_all_ids or (not is_pure_read and any((isinstance(node, ast.Call) for stmt in intervening for node in ast.walk(stmt)))), f'key {key!r} expression default cannot be hoisted safely before intervening calls or branches', NeededInput.SOURCE_CHANGE)

def __statementdecodesite_build_site_edits(self, geometry: SourceTextGeometry, spec: MappingReadSiteSpec, scope_plan: _ScopedDecodePlan, decode_call: _BoundaryDecodeCall, read_access: _DirectReadAccess, rationale: str) -> tuple[list[SourceInsertion], list[SourceTextSpanReplacement]]:
    insert_line = _stmt_start_line(geometry, self._state[0])
    insertion = SourceInsertion(file_path=spec.file_path, insertion_line=insert_line, inserted_lines=SourceTargetEditor.source_lines(decode_call.render_statement(geometry.line_indent(geometry.line_anchor_offset(insert_line)), scope_plan.decoded_var, spec.subject_expr)), declared_member_names=(scope_plan.decoded_var,), rationale=rationale)
    occ_spans = [(geometry.required_node_offsets(occ.node), occ) for occ in scope_plan.occurrences]

    def _render_occ(occ: _ReadOccurrence) -> str:
        default_src = 'None'
        if (def_offsets := occ.default_expr_offsets(geometry)) is not None:
            def_start, def_end = def_offsets
            nested = [(c_span, c_occ) for c_span, c_occ in occ_spans if c_occ is not occ and c_span[0] >= def_start and (c_span[1] <= def_end)]
            direct_children = [(c_span, c_occ) for c_span, c_occ in nested if not any((o_occ is not c_occ and o_span[0] <= c_span[0] and (o_span[1] >= c_span[1]) and (o_span != c_span) for o_span, o_occ in nested))]
            raw_def = geometry.source[def_start:def_end]
            for c_span, c_occ in sorted(direct_children, key=lambda item: item[0][0], reverse=True):
                raw_def = raw_def[:c_span[0] - def_start] + _render_occ(c_occ) + raw_def[c_span[1] - def_start:]
            default_src = raw_def
        return read_access.render_source(scope_plan.decoded_var, occ, default_source=default_src)
    return ([insertion], [SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=_render_occ(occ)) for (start, end), occ in [(span, occ) for span, occ in occ_spans if not any((o_occ is not occ and o_span[0] <= span[0] and (o_span[1] >= span[1]) and (o_span != span) for o_span, o_occ in occ_spans))]])

def _StatementDecodeSite(insert_stmt: ast.stmt, container_body: tuple[ast.stmt, ...], lca_depth: int, first_idx: int) -> _DecodeScopeSite:
    return _DecodeScopeSite(_state=(insert_stmt, container_body, lca_depth, first_idx), _fn_is_occ_presence_guarded=lambda occ, canonical_subject: _occurrence_is_presence_guarded(occ, canonical_subject), _fn_validate_expr_default_hoist=__statementdecodesite_validate_expr_default_hoist, _fn_build_site_edits=__statementdecodesite_build_site_edits)

@dataclass(frozen=True)
class _CompDecodeSite(_DecodeScopeSite):
    comp_node: _ComprehensionNode
    generator_index: int
    pre_ifs: tuple[ast.expr, ...]
    post_ifs: tuple[ast.expr, ...]
    later_bound: frozenset[str]

    def is_occ_presence_guarded(self, occ: _ReadOccurrence, canonical_subject: str) -> bool:
        comp_site = self
        if _occurrence_is_presence_guarded(occ, canonical_subject):
            return True
        occ_id_set = frozenset({id(occ.node)})
        for idx, clause in enumerate(comp_site.post_ifs):
            if _comp_node_contains_id(clause, occ_id_set):
                return any((_test_proves_key_present(prev, canonical_subject, occ.key) for prev in comp_site.post_ifs[:idx]))
        return any((_test_proves_key_present(clause, canonical_subject, occ.key) for clause in comp_site.post_ifs))

    def validate_expr_default_hoist(self, spec: MappingReadSiteSpec, key: str, first_get: _ReadOccurrence, default_node: ast.expr, loaded_names: frozenset[str], uncond_all_ids: set[int]) -> None:
        NeedsInput.fail_if(loaded_names & self.later_bound, f'key {key!r} default references comprehension variable bound after `{spec.subject_expr}`', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(id(first_get.node) not in uncond_all_ids and (not _is_pure_name_or_attr_expr(default_node)), f'key {key!r} expression default is evaluated conditionally inside comprehension', NeededInput.SOURCE_CHANGE)

    def build_site_edits(self, geometry: SourceTextGeometry, spec: MappingReadSiteSpec, scope_plan: _ScopedDecodePlan, decode_call: _BoundaryDecodeCall, read_access: _DirectReadAccess, rationale: str) -> tuple[list[SourceInsertion], list[SourceTextSpanReplacement]]:
        start, end = geometry.required_node_offsets(self.comp_node)
        return ([], [SourceTextSpanReplacement.from_offsets(start_offset=start, end_offset=end, replacement_source=_render_comp_decode_source(comp_site=self, decoded_var=scope_plan.decoded_var, decode_call=decode_call, read_access=read_access, subject_expr=spec.subject_expr, occurrences=scope_plan.occurrences))])

@dataclass(frozen=True)
class _ReadOccurrence:
    key: str
    is_get: bool
    default_repr: str
    mutable_empty_default: bool
    conditional_required: bool
    is_expr_default: bool
    node: ast.Subscript | ast.Call | None = None
    stmt_chain: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...] = ()
    expr_chain: tuple[_ExprGuardStep, ...] = ()
    default_expr_node: ast.expr | None = None
    binding_comp: tuple[_ComprehensionNode, int] | None = None
    binding_for: ast.For | ast.AsyncFor | None = None
    lazy_default: bool = False

    @classmethod
    def required(cls, key: str) -> _ReadOccurrence:
        return cls(key=key, is_get=False, default_repr='', mutable_empty_default=False, conditional_required=False, is_expr_default=False)

    @classmethod
    def conditional_subscript(cls, key: str) -> _ReadOccurrence:
        return cls(key=key, is_get=False, default_repr='', mutable_empty_default=False, conditional_required=True, is_expr_default=False)

    @classmethod
    def optional_get(cls, key: str, default_repr: str, mutable_empty_default: bool, *, is_expr_default: bool=False) -> _ReadOccurrence:
        return cls(key=key, is_get=True, default_repr=default_repr, mutable_empty_default=mutable_empty_default, conditional_required=False, is_expr_default=is_expr_default)

    @property
    def field_name(self) -> str:
        return _field_name_for_key(self.key)

    def decode_value_expr(self, subject_expr: str, sentinel_expr: str) -> str:
        return f'{subject_expr}.get({self.key!r}, {sentinel_expr})' if self.conditional_required else f'{subject_expr}[{self.key!r}]' if not self.is_get else f'{subject_expr}.get({self.key!r})' if self.default_repr == 'None' else f'{subject_expr}.get({self.key!r}, {self.default_repr})'

    def has_immutable_field_default(self) -> bool:
        return self.is_get and (not self.mutable_empty_default) and (not self.conditional_required) and (not self.is_expr_default)

    def default_expr_offsets(self, geometry: SourceTextGeometry) -> tuple[int, int] | None:
        if not self.is_get:
            return None
        match self.default_expr_node:
            case ast.expr() as def_node:
                return geometry.required_node_offsets(def_node)
        return None

@dataclass(frozen=True)
class _ScopedDecodePlan:
    decode_site: _DecodeScopeSite
    key_specs: tuple[_ReadOccurrence, ...]
    occurrences: tuple[_ReadOccurrence, ...]
    decoded_var: str

@dataclass(frozen=True)
class _MappingReadSiteProof:
    spec: MappingReadSiteSpec
    function_node: ast.FunctionDef | ast.AsyncFunctionDef
    top_level_stmt: ast.stmt
    scopes: tuple[_ScopedDecodePlan, ...]
    key_specs: tuple[_ReadOccurrence, ...]
    local_names: frozenset[str]

@dataclass(frozen=True)
class _DataclassAuthoritySchema:
    required_fields: frozenset[str]
    all_init_fields: frozenset[str]
    ordered_fields: tuple[str, ...]
    nullable_fields: frozenset[str] = frozenset()

def _stmt_start_line(geometry: SourceTextGeometry, stmt: ast.stmt) -> int:
    return geometry.decorated_node_start_line(stmt) if isinstance(stmt, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) else stmt.lineno

def _field_name_for_key(key: str) -> str:
    return f'{key}_' if keyword.iskeyword(key) else key

def _subject_expr_parts(expr: ast.expr) -> tuple[str, tuple[str, ...]] | None:
    steps: list[str] = []
    current: ast.expr = expr
    while True:
        match current:
            case ast.Name(id=name):
                root = name
                break
            case ast.Attribute(value=inner, attr=attr):
                steps.append(f'.{attr}')
                current = inner
            case ast.Subscript(value=inner, slice=ast.Constant(value=str() | int() as key)) if not isinstance(key, bool):
                steps.append(f'[{key!r}]')
                current = inner
            case _:
                return None
    steps.reverse()
    return (root, tuple(steps))

def _subject_expr_text(expr: ast.expr) -> str | None:
    if (parts := _subject_expr_parts(expr)) is None:
        return None
    root, steps = parts
    return root + ''.join(steps)

def _immutable_constant_repr(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Constant):
        return repr(expr.value) if isinstance(expr.value, type(None) | bool | int | float | str | bytes) else None
    match expr:
        case ast.UnaryOp(op=ast.UAdd() | ast.USub() as op, operand=ast.Constant(value=int() | float() as num)) if not isinstance(num, bool):
            return repr(num if isinstance(op, ast.UAdd) else -num)
        case ast.Tuple(elts=elts):
            parts: list[str] = []
            for elt in elts:
                if (elt_repr := _immutable_constant_repr(elt)) is None:
                    return None
                parts.append(elt_repr)
            return f'({parts[0]},)' if len(parts) == 1 else f"({', '.join(parts)})"
    return None

def _safe_get_default(expr: ast.expr) -> tuple[str, bool] | None:
    if (imm := _immutable_constant_repr(expr)) is not None:
        return (imm, False)
    match expr:
        case ast.List(elts=[]):
            return ('[]', True)
        case ast.Dict(keys=[], values=[]):
            return ('{}', True)
    return None

def _is_pure_name_or_attr_expr(expr: ast.expr) -> bool:
    current: ast.expr = expr
    while isinstance(current, ast.Attribute):
        current = current.value
    return isinstance(current, ast.Name)

def _is_pure_hoistable_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Constant() | ast.Name():
            return True
        case ast.Attribute(value=inner) | ast.UnaryOp(operand=inner) | ast.FormattedValue(value=inner):
            return _is_pure_hoistable_expr(inner)
        case ast.BinOp(left=left, right=right):
            return _is_pure_hoistable_expr(left) and _is_pure_hoistable_expr(right)
        case ast.BoolOp(values=values) | ast.JoinedStr(values=values):
            return all((_is_pure_hoistable_expr(v) for v in values))
        case ast.Compare(left=left, comparators=comps):
            return _is_pure_hoistable_expr(left) and all((_is_pure_hoistable_expr(c) for c in comps))
        case ast.IfExp(test=test, body=body, orelse=orelse):
            return _is_pure_hoistable_expr(test) and _is_pure_hoistable_expr(body) and _is_pure_hoistable_expr(orelse)
        case ast.Tuple(elts=elts) | ast.List(elts=elts) | ast.Set(elts=elts):
            return all((_is_pure_hoistable_expr(e) for e in elts))
        case ast.Dict(keys=keys, values=values):
            return all(((k is None or _is_pure_hoistable_expr(k)) and _is_pure_hoistable_expr(v) for k, v in zip(keys, values, strict=True)))
        case ast.Subscript(value=value, slice=slc):
            return _is_pure_hoistable_expr(value) and _is_pure_hoistable_expr(slc)
        case ast.Call(func=ast.Name(id=fn_name), args=args, keywords=keywords) if fn_name in _PURE_BUILTIN_CALLS:
            return all((_is_pure_hoistable_expr(a) for a in args)) and all((_is_pure_hoistable_expr(kw.value) for kw in keywords))
    return False
_OBJECT_SAFE_ATTRS: frozenset[str] = frozenset({'__class__', '__dir__', '__doc__', '__eq__', '__format__', '__getstate__', '__hash__', '__ne__', '__reduce__', '__reduce_ex__', '__repr__', '__sizeof__', '__str__'})
_OBJECT_OR_ANY_ANNOTATION_NAMES: frozenset[str] = frozenset({'object', 'Any'})

def _annotation_terminal_name(ann: ast.expr) -> str | None:
    return chain[-1] if (chain := ExpressionReference.decoded(ann).attribute_chain) else None

def _return_annotation_requires_narrow_type(function_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    args_prefix = f'({ast.unparse(function_node.args)})'
    for line in ast.unparse(function_node).splitlines():
        if (stripped := line.strip()).startswith(('def ', 'async def ')) and args_prefix in stripped:
            return False if not (tail := stripped.split(args_prefix, 1)[1].strip()).startswith('->') else False if not (ret_text := tail[2:].rstrip(':').strip().strip('\'"')) else ret_text.rsplit('.', 1)[-1] not in _OBJECT_OR_ANY_ANNOTATION_NAMES
    return False

def _annotation_text_is_object_valued_mapping(ann_text: str) -> bool:
    if '[' not in (text := ann_text.strip().strip('\'"')) or not text.endswith(']'):
        return False
    base_text, inner_text = text.split('[', 1)
    return False if base_text.strip().rsplit('.', 1)[-1] not in _MAPPING_ANNOTATION_NAMES else False if len((parts := [part.strip() for part in inner_text[:-1].split(',')])) != 2 else parts[1].rsplit('.', 1)[-1] == 'object'

def _subject_value_type_is_object(function_node: ast.FunctionDef | ast.AsyncFunctionDef, root_name: str, canonical_subject: str) -> bool:
    if canonical_subject != root_name:
        return False
    args = function_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        if arg.arg == root_name and ':' in (arg_text := ast.unparse(arg)) and _annotation_text_is_object_valued_mapping(arg_text.split(':', 1)[1]):
            return True
    prefix = f'{root_name}: '
    for stmt in function_node.body:
        if (first_line := ast.unparse(stmt).splitlines()[0]).startswith(prefix) and _annotation_text_is_object_valued_mapping(first_line[len(prefix):].split('=', 1)[0].strip()):
            return True
    return False

def _narrowed_consumer_refusal_reason(function_node: ast.FunctionDef | ast.AsyncFunctionDef, occurrences: Sequence[_ReadOccurrence], subject_expr: str) -> str | None:
    return_narrow = _return_annotation_requires_narrow_type(function_node)
    narrowed_names: set[str] = set()
    store_counts: dict[str, int] = {}
    loads_by_name: dict[str, list[ast.AST]] = {}
    simple_alias: dict[int, str] = {}
    violations: dict[int, str] = {}
    transparent_parent: dict[int, int] = {}
    for node in ast.walk(function_node):
        match node:
            case ast.Name(ctx=ast.Store()):
                store_counts[node.id] = store_counts.get(node.id, 0) + 1
            case ast.Name(ctx=ast.Load()):
                loads_by_name.setdefault(node.id, []).append(node)
            case ast.BoolOp():
                nid = id(node)
                for val in node.values:
                    transparent_parent[id(val)] = nid
            case ast.IfExp():
                nid = id(node)
                transparent_parent[id(node.body)] = nid
                transparent_parent[id(node.orelse)] = nid
            case ast.Assign(targets=[ast.Name() as tgt]):
                simple_alias[id(node.value)] = tgt.id
            case ast.Attribute() if node.attr not in _OBJECT_SAFE_ATTRS:
                violations.setdefault(id(node.value), f'attribute access `.{node.attr}`')
            case ast.Subscript():
                violations.setdefault(id(node.value), 'subscripting (`[...]`)')
            case ast.Call():
                if ast.unparse(node.func) == 'isinstance' and node.args and (first := ast.unparse(node.args[0])).isidentifier():
                    narrowed_names.add(first)
                violations.setdefault(id(node.func), 'calling (`(...)`)')
            case ast.For() | ast.AsyncFor() | ast.comprehension():
                violations.setdefault(id(node.iter), 'iteration')
            case ast.Starred():
                violations.setdefault(id(node.value), 'iterable unpacking (`*...`)')
            case ast.keyword() if node.arg is None:
                violations.setdefault(id(node.value), 'mapping unpacking (`**...`)')
            case ast.BinOp():
                violations.setdefault(id(node.left), 'a binary operator')
                violations.setdefault(id(node.right), 'a binary operator')
            case ast.UnaryOp() if not isinstance(node.op, ast.Not):
                violations.setdefault(id(node.operand), 'a unary operator')
            case ast.Compare():
                for cmp_op, comp in zip(node.ops, node.comparators):
                    if isinstance(cmp_op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                        violations.setdefault(id(node.left), 'an ordering comparison')
                        violations.setdefault(id(comp), 'an ordering comparison')
                    elif isinstance(cmp_op, (ast.In, ast.NotIn)):
                        violations.setdefault(id(comp), 'a membership test (`in`)')
            case ast.Await():
                violations.setdefault(id(node.value), '`await`')
            case ast.YieldFrom():
                violations.setdefault(id(node.value), '`yield from`')
            case ast.withitem():
                violations.setdefault(id(node.context_expr), 'a `with` context manager')
            case ast.AnnAssign() if node.value is not None and _annotation_terminal_name(node.annotation) not in _OBJECT_OR_ANY_ANNOTATION_NAMES:
                violations.setdefault(id(node.value), f'typed assignment (`{ast.unparse(node.annotation)}`)')
            case ast.Return() if return_narrow and node.value is not None:
                violations.setdefault(id(node.value), 'a typed return value')

    def violation_for(target: ast.AST | None) -> str | None:
        if target is None:
            return None
        cur, seen = (id(target), set())
        while cur not in seen:
            seen.add(cur)
            if (reason := violations.get(cur)) is not None:
                return reason
            if (parent := transparent_parent.get(cur)) is None:
                return None
            cur = parent
        return None
    for occ in occurrences:
        if (direct := violation_for(occ.node)) is not None:
            return f"decoded read `{subject_expr}[{occ.key!r}]` is consumed by {direct}, which requires a narrower static type than `MappingRecord`'s `object` field/accessor"
        if (alias := simple_alias.get(id(occ.node))) is not None and alias not in narrowed_names and (store_counts.get(alias, 0) == 1):
            for load_node in loads_by_name.get(alias, ()):
                if (alias_v := violation_for(load_node)) is not None:
                    return f"decoded read `{subject_expr}[{occ.key!r}]` (bound to `{alias}`) is consumed by {alias_v}, which requires a narrower static type than `MappingRecord`'s `object` field/accessor"
    return None

def _subject_annotation_excludes_get(function_node: ast.FunctionDef | ast.AsyncFunctionDef, root_name: str, canonical_subject: str) -> bool:
    if canonical_subject != root_name:
        return False
    args = function_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        if arg.arg == root_name:
            match arg:
                case ast.arg(annotation=ast.expr() as ann):
                    if (chain := ExpressionReference.decoded(ann.value if isinstance(ann, ast.Subscript) else ann).attribute_chain) and chain[-1] in _NON_MAPPING_ANNOTATION_NAMES:
                        return True
    return False

def _stmts_modify_any_name(stmts: Sequence[ast.stmt], names: frozenset[str]) -> bool:
    if not names:
        return False
    for stmt in stmts:
        for node in ast.walk(stmt):
            match node:
                case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name in names:
                    return True
                case ast.Subscript(value=value, ctx=ast.Store() | ast.Del()):
                    if (parts := _subject_expr_parts(value)) is not None and parts[0] in names:
                        return True
                case ast.Attribute(value=value, ctx=ast.Store() | ast.Del()):
                    if (parts := _subject_expr_parts(value)) is not None and parts[0] in names:
                        return True
                case ast.Call(func=ast.Attribute(value=value, attr=attr)) if attr in _MUTATING_MAPPING_METHODS:
                    if (parts := _subject_expr_parts(value)) is not None and parts[0] in names:
                        return True
    return False

def _subject_root_and_prefixes(subject_expr: str) -> tuple[str, str, frozenset[str]] | None:
    try:
        parsed = ast.parse(subject_expr, mode='eval').body
    except SyntaxError:
        return None
    if (parts := _subject_expr_parts(parsed)) is None:
        return None
    root, steps = parts
    acc = root
    prefixes = [acc]
    for step in steps:
        acc = acc + step
        prefixes.append(acc)
    return (root, acc, frozenset(prefixes))

def _find_function_and_top_level(module_node: ast.Module, func_name: str, fn_line: int) -> tuple[ast.FunctionDef | ast.AsyncFunctionDef, ast.stmt] | None:
    return None if len((matches := [(node, top_stmt) for top_stmt in module_node.body for node in ast.walk(top_stmt) if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name == func_name and (node.lineno == fn_line)])) != 1 else matches[0]

def _bound_target_names(target: ast.AST) -> frozenset[str]:
    return frozenset((node.id for node in ast.walk(target) if isinstance(node, ast.Name)))

def _alias_bound_name(alias: ast.alias) -> str:
    return alias.asname or alias.name.split('.')[0]

def _child_statement_lists(stmt: ast.stmt) -> tuple[tuple[ast.AST, list[ast.stmt]], ...]:
    match stmt:
        case ast.If(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.For(body=body, orelse=orelse) | ast.AsyncFor(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.While(body=body, orelse=orelse):
            return ((stmt, body), (stmt, orelse))
        case ast.With(body=body) | ast.AsyncWith(body=body):
            return ((stmt, body),)
        case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody):
            lists: list[tuple[ast.AST, list[ast.stmt]]] = [(stmt, body)]
            lists.extend(((handler, handler.body) for handler in handlers))
            lists.append((stmt, orelse))
            lists.append((stmt, finalbody))
            return tuple(lists)
        case ast.Match(cases=cases):
            return tuple(((case, case.body) for case in cases))
        case _:
            return ()

def _statement_header_nodes(stmt: ast.stmt) -> tuple[ast.AST, ...]:
    match stmt:
        case ast.If(test=test) | ast.While(test=test):
            return (test,)
        case ast.For(target=target, iter=iter_expr) | ast.AsyncFor(target=target, iter=iter_expr):
            return (target, iter_expr)
        case ast.With(items=items) | ast.AsyncWith(items=items):
            return tuple(items)
        case ast.Match(subject=subject, cases=cases):
            headers: list[ast.AST] = [subject]
            for case in cases:
                headers.append(case.pattern)
                match case:
                    case ast.match_case(guard=ast.expr() as guard):
                        headers.append(guard)
            return tuple(headers)
        case ast.Try() | ast.TryStar():
            return ()
        case _:
            return (stmt,)

def _decode_mapping_read_node(node: ast.AST, canonical_subject: str) -> tuple[ast.Subscript | ast.Call, str, bool, ast.expr | None] | None:
    match node:
        case ast.Subscript(value=value, slice=ast.Constant(value=str() as key), ctx=ast.Load()) if _subject_expr_text(value) == canonical_subject:
            return (node, key, False, None)
        case ast.Call(func=ast.Attribute(value=value, attr='get'), args=[ast.Constant(value=str() as key)], keywords=[]) if _subject_expr_text(value) == canonical_subject:
            return (node, key, True, None)
        case ast.Call(func=ast.Attribute(value=value, attr='get'), args=[ast.Constant(value=str() as key), default_expr], keywords=[]) if _subject_expr_text(value) == canonical_subject:
            return (node, key, True, default_expr)
    return None

def _subject_proved_mapping(function_node: ast.FunctionDef | ast.AsyncFunctionDef, container_body: Sequence[ast.stmt], first_idx: int, root_name: str, canonical_subject: str) -> bool:
    if canonical_subject != root_name:
        return False
    args = function_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        if arg.arg == root_name:
            match arg:
                case ast.arg(annotation=ast.expr() as ann):
                    if (chain := ExpressionReference.decoded(ann.value if isinstance(ann, ast.Subscript) else ann).attribute_chain) and chain[-1] in _MAPPING_ANNOTATION_NAMES:
                        return True
    for stmt in reversed(container_body[:first_idx]):
        match stmt:
            case ast.Assign(targets=[ast.Name(id=name)], value=val) if name == root_name:
                return _expr_constructs_mapping(val)
            case ast.AnnAssign(target=ast.Name(id=name), value=ast.expr() as val) if name == root_name:
                return _expr_constructs_mapping(val)
    return False

def _expr_constructs_mapping(expr: ast.expr) -> bool:
    match expr:
        case ast.Dict() | ast.DictComp():
            return True
        case ast.Call(func=ast.Name(id='dict')):
            return True
        case ast.BoolOp(op=ast.Or(), values=[*_, ast.Dict() | ast.DictComp()]):
            return True
    return False

def _stmt_unconditionally_checks_key_in_subject(stmt: ast.stmt, canonical_subject: str) -> bool:
    uncond_ids: set[int] = set()
    _unconditional_node_ids_for_stmt(stmt, uncond_ids)
    for node in ast.walk(stmt):
        if id(node) in uncond_ids:
            match node:
                case ast.Compare(left=ast.Constant(value=str()), ops=[ast.In() | ast.NotIn()], comparators=[comp]) if _subject_expr_text(comp) == canonical_subject:
                    return True
    return False

def _collect_mapping_reads(function_node: ast.FunctionDef | ast.AsyncFunctionDef, canonical_subject: str, root_name: str, prefixes: frozenset[str]) -> tuple[tuple[_ReadOccurrence, ...], str | None]:
    occurrences: list[_ReadOccurrence] = []
    failure: list[str] = []

    def _visit_expr(node: ast.AST, chain: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...], expr_chain: tuple[_ExprGuardStep, ...], comp_bindings: dict[str, tuple[_ComprehensionNode, int]], for_binding: ast.For | ast.AsyncFor | None) -> None:
        if failure or isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | ast.Lambda):
            return
        if isinstance(node, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
            scoped = dict(comp_bindings)
            for gen_idx, gen in enumerate(node.generators):
                _visit_expr(gen.iter, chain, expr_chain, scoped, for_binding)
                for name in _bound_target_names(gen.target):
                    scoped[name] = (node, gen_idx)
                for if_expr in gen.ifs:
                    _visit_expr(if_expr, chain, expr_chain, scoped, for_binding)
            if isinstance(node, ast.DictComp):
                _visit_expr(node.key, chain, expr_chain, scoped, for_binding)
                _visit_expr(node.value, chain, expr_chain, scoped, for_binding)
            else:
                _visit_expr(node.elt, chain, expr_chain, scoped, for_binding)
            return
        if (decoded := _decode_mapping_read_node(node, canonical_subject)) is not None:
            read_node, key, is_get, default_expr = decoded
            if not (False if not key.isidentifier() else not (key.startswith('__') and key.endswith('__'))):
                failure.append(f'mapping key {key!r} is not a valid dataclass field name')
                return
            is_expr_default = False
            lazy_default = False
            if not is_get:
                default_repr = ''
                mutable_empty = False
            elif default_expr is None:
                default_repr = 'None'
                mutable_empty = False
            elif (maybe_default := _safe_get_default(default_expr)) is not None:
                default_repr, mutable_empty = maybe_default
            elif not any((isinstance(node, ast.Yield | ast.YieldFrom | ast.Await | ast.NamedExpr | ast.Lambda | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef) for node in ast.walk(default_expr))) and (not _expr_references_prefixes(default_expr, prefixes)):
                default_repr = ast.unparse(default_expr)
                mutable_empty = True
                is_expr_default = True
            else:
                default_repr = ast.unparse(default_expr)
                mutable_empty = True
                lazy_default = True
            comp_bind = comp_bindings.get(root_name)
            occurrences.append(_ReadOccurrence(key=key, is_get=is_get, default_repr=default_repr, mutable_empty_default=mutable_empty, conditional_required=False, node=read_node, stmt_chain=chain, expr_chain=expr_chain, default_expr_node=default_expr, is_expr_default=is_expr_default, binding_comp=comp_bind, binding_for=None if comp_bind is not None else for_binding, lazy_default=lazy_default))
            if lazy_default and default_expr is not None:
                _visit_expr(default_expr, chain, expr_chain, comp_bindings, for_binding)
            return
        match node:
            case ast.BoolOp(op=ast.And(), values=values):
                for idx, val in enumerate(values):
                    _visit_expr(val, chain, (*expr_chain, _ExprGuardStep(positive_tests=tuple(values[:idx]))), comp_bindings, for_binding)
                return
            case ast.IfExp(test=test, body=body, orelse=orelse):
                _visit_expr(test, chain, expr_chain, comp_bindings, for_binding)
                _visit_expr(body, chain, (*expr_chain, _ExprGuardStep(positive_tests=(test,))), comp_bindings, for_binding)
                _visit_expr(orelse, chain, (*expr_chain, _ExprGuardStep(negative_tests=(test,))), comp_bindings, for_binding)
                return
        for child in ast.iter_child_nodes(node):
            _visit_expr(child, chain, expr_chain, comp_bindings, for_binding)

    def _visit_stmts(parent: ast.AST, stmts: list[ast.stmt], prefix: tuple[tuple[ast.AST, tuple[ast.stmt, ...], int], ...], for_binding: ast.For | ast.AsyncFor | None) -> None:
        stmts_tuple = tuple(stmts)
        for idx, stmt in enumerate(stmts):
            if failure:
                return
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                continue
            stmt_chain = (*prefix, (parent, stmts_tuple, idx))
            if (nested_lists := _child_statement_lists(stmt)):
                for header_node in _statement_header_nodes(stmt):
                    _visit_expr(header_node, stmt_chain, (), {}, for_binding)
                binds_root = isinstance(stmt, ast.For | ast.AsyncFor) and root_name in _bound_target_names(stmt.target)
                for child_parent, child_body in nested_lists:
                    _visit_stmts(child_parent, child_body, stmt_chain, stmt if binds_root and isinstance(stmt, ast.For | ast.AsyncFor) and (child_body is stmt.body) else for_binding)
            else:
                _visit_expr(stmt, stmt_chain, (), {}, for_binding)
    _visit_stmts(function_node, function_node.body, (), None)
    return (tuple(occurrences), failure[0] if failure else None)

def _match_none_default_get(expr: ast.expr, canonical_subject: str, key: str) -> bool:
    if (decoded := _decode_mapping_read_node(expr, canonical_subject)) is None:
        return False
    _, read_key, is_get, default_expr = decoded
    if not is_get or read_key != key:
        return False
    if default_expr is None:
        return True
    match default_expr:
        case ast.Constant(value=None):
            return True
    return False

def _match_falsy_default_get(expr: ast.expr, canonical_subject: str, key: str) -> bool:
    if (decoded := _decode_mapping_read_node(expr, canonical_subject)) is None:
        return False
    _, read_key, is_get, default_expr = decoded
    return False if not is_get or read_key != key else True if default_expr is None else False if (maybe_default := _safe_get_default(default_expr)) is None else maybe_default[0] in _FALSY_DEFAULT_REPRS

def _is_non_none_type_expr(expr: ast.expr) -> bool:
    match expr:
        case ast.Name(id='str' | 'int' | 'float' | 'bool' | 'list' | 'dict' | 'tuple' | 'set' | 'bytes'):
            return True
        case ast.Tuple(elts=elts) if elts:
            return all((_is_non_none_type_expr(elt) for elt in elts))
    return False

def _test_proves_key_present(test: ast.expr, canonical_subject: str, key: str) -> bool:
    if _match_falsy_default_get(test, canonical_subject, key):
        return True
    match test:
        case ast.BoolOp(op=ast.And(), values=values):
            return any((_test_proves_key_present(v, canonical_subject, key) for v in values))
        case ast.Compare(left=ast.Constant(value=str() as k), ops=[ast.In()], comparators=[comp]) if k == key and _subject_expr_text(comp) == canonical_subject:
            return True
        case ast.Compare(left=left, ops=[ast.IsNot() | ast.NotEq()], comparators=[ast.Constant(value=None)]) if _match_none_default_get(left, canonical_subject, key):
            return True
        case ast.Compare(left=ast.Call(func=ast.Name(id='type'), args=[arg], keywords=[]), ops=[ast.Is() | ast.Eq()], comparators=[rhs]) if _match_none_default_get(arg, canonical_subject, key) and _is_non_none_type_expr(rhs):
            return True
        case ast.Compare(left=left, ops=[ast.Eq() | ast.Is()], comparators=[ast.Constant(value=val)]) if val is not None and _match_none_default_get(left, canonical_subject, key):
            return True
        case ast.Call(func=ast.Name(id='isinstance'), args=[arg, type_arg], keywords=[]) if _match_none_default_get(arg, canonical_subject, key) and _is_non_none_type_expr(type_arg):
            return True
        case ast.Call(func=ast.Attribute(value=recv, attr='startswith' | 'endswith'), args=[ast.Constant(value=str() as prefix)], keywords=[]) if bool(prefix) and _match_falsy_default_get(recv, canonical_subject, key):
            return True
    return False

def _test_proves_key_absent(test: ast.expr, canonical_subject: str, key: str) -> bool:
    match test:
        case ast.BoolOp(op=ast.Or(), values=values):
            return any((_test_proves_key_absent(v, canonical_subject, key) for v in values))
        case ast.Compare(left=ast.Constant(value=str() as k), ops=[ast.NotIn()], comparators=[comp]) if k == key and _subject_expr_text(comp) == canonical_subject:
            return True
        case ast.UnaryOp(op=ast.Not(), operand=inner):
            return _test_proves_key_present(inner, canonical_subject, key)
        case ast.Compare(left=left, ops=[ast.Is() | ast.Eq()], comparators=[ast.Constant(value=None)]) if _match_none_default_get(left, canonical_subject, key):
            return True
    return False

def _block_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    for stmt in stmts:
        match stmt:
            case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                return True
            case ast.If(body=body, orelse=orelse) if orelse:
                if _block_always_exits(body) and _block_always_exits(orelse):
                    return True
    return False

def _stmt_can_exit_or_yield(stmt: ast.stmt) -> bool:
    return any((isinstance(node, ast.Return | ast.Raise | ast.Break | ast.Continue | ast.Yield | ast.YieldFrom) for node in ast.walk(stmt) if not isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)))

def _occurrence_is_presence_guarded(occ: _ReadOccurrence, canonical_subject: str) -> bool:
    if any((step.proves_key_present(canonical_subject, occ.key) for step in occ.expr_chain)):
        return True
    for parent, stmts_tuple, stmt_idx in occ.stmt_chain:
        if isinstance(parent, ast.If) and (tuple(parent.body) == stmts_tuple and _test_proves_key_present(parent.test, canonical_subject, occ.key) or (tuple(parent.orelse) == stmts_tuple and _test_proves_key_absent(parent.test, canonical_subject, occ.key))):
            return True
        for prev_stmt in stmts_tuple[:stmt_idx]:
            match prev_stmt:
                case ast.If(test=test, body=body, orelse=[]) if _block_always_exits(body):
                    if _test_proves_key_absent(test, canonical_subject, occ.key):
                        return True
    return False

def _stmt_list_uncond_sub_keys(stmts: Sequence[ast.stmt], sub_keys_by_node_id: dict[int, str]) -> tuple[frozenset[str], bool]:
    keys: set[str] = set()
    for idx, stmt in enumerate(stmts):
        if not isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            match stmt:
                case ast.If(test=test, body=body, orelse=orelse):
                    test_ids: set[int] = set()
                    _unconditional_node_ids_in_expr(test, test_ids)
                    keys.update((sub_keys_by_node_id[nid] for nid in test_ids if nid in sub_keys_by_node_id))
                    body_keys, body_exits = _stmt_list_uncond_sub_keys(body, sub_keys_by_node_id)
                    else_keys, else_exits = _stmt_list_uncond_sub_keys(orelse, sub_keys_by_node_id)
                    if orelse:
                        keys.update(body_keys & else_keys)
                        if body_exits and else_exits:
                            return (frozenset(keys), True)
                        if not _stmt_can_exit_or_yield(stmt):
                            continue
                        rest_keys, rest_exits = _stmt_list_uncond_sub_keys(stmts[idx + 1:], sub_keys_by_node_id)
                        if body_exits and (not else_exits):
                            keys.update(body_keys & (else_keys | rest_keys))
                            return (frozenset(keys), rest_exits)
                        if else_exits and (not body_exits):
                            keys.update(else_keys & (body_keys | rest_keys))
                            return (frozenset(keys), rest_exits)
                        return (frozenset(keys), False)
                    if not _stmt_can_exit_or_yield(stmt):
                        continue
                    if body_exits:
                        rest_keys, rest_exits = _stmt_list_uncond_sub_keys(stmts[idx + 1:], sub_keys_by_node_id)
                        keys.update(body_keys & rest_keys)
                        return (frozenset(keys), rest_exits)
                    return (frozenset(keys), False)
                case _:
                    stmt_ids: set[int] = set()
                    fallthrough = _unconditional_node_ids_for_stmt(stmt, stmt_ids)
                    keys.update((sub_keys_by_node_id[nid] for nid in stmt_ids if nid in sub_keys_by_node_id))
                    if not fallthrough:
                        return (frozenset(keys), isinstance(stmt, ast.Return | ast.Raise | ast.Break | ast.Continue))
    return (frozenset(keys), False)

def _flatten_and_clauses(exprs: Sequence[ast.expr]) -> tuple[ast.expr, ...]:
    flat: list[ast.expr] = []
    for expr in exprs:
        if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
            flat.extend(_flatten_and_clauses(expr.values))
        else:
            flat.append(expr)
    return tuple(flat)

def _expr_references_prefixes(node: ast.AST, prefixes: frozenset[str]) -> bool:
    for sub in ast.walk(node):
        if (text := (_subject_expr_text(sub) if isinstance(sub, ast.expr) else None)) is not None and text in prefixes:
            return True
    return False

def _stmt_guards_subject(stmt: ast.stmt, prefixes: frozenset[str]) -> bool:
    match stmt:
        case ast.If(test=test) | ast.While(test=test):
            return _expr_references_prefixes(test, prefixes)
        case ast.Match(subject=subject):
            return _expr_references_prefixes(subject, prefixes)
        case _:
            return _expr_references_prefixes(stmt, prefixes)

def _node_span_key(node: ast.expr) -> tuple[int, int, int | None, int | None]:
    return (node.lineno, node.col_offset, node.end_lineno, node.end_col_offset)

def _replace_ast_read_nodes(root: ast.AST, span_to_occ: dict[tuple[int, int, int, int], _ReadOccurrence], read_access: _DirectReadAccess, decoded_var: str) -> ast.AST:

    def _replace(node: ast.AST) -> ast.AST | None:
        if isinstance(node, ast.Subscript) and (occ := span_to_occ.get(_node_span_key(node))) is not None:
            return read_access.render_ast(decoded_var, occ)
        if isinstance(node, ast.Call) and (occ := span_to_occ.get(_node_span_key(node))) is not None:
            default_ast: ast.expr = _NONE_CONST_AST
            if len(node.args) >= 2:
                if isinstance((visited := rewrite_ast(copy.deepcopy(node.args[1]), _replace, preorder=True)), ast.expr):
                    default_ast = visited
            else:
                for kw in node.keywords:
                    if kw.arg == 'default':
                        if isinstance((visited := rewrite_ast(copy.deepcopy(kw.value), _replace, preorder=True)), ast.expr):
                            default_ast = visited
                        break
            return read_access.render_ast(decoded_var, occ, default_ast=default_ast)
        return None
    return rewrite_ast(root, _replace, preorder=True)

def _unconditional_node_ids_in_expr(expr: ast.AST, out: set[int]) -> None:
    out.add(id(expr))
    if isinstance(expr, ast.Lambda | ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return
    if isinstance(expr, ast.BoolOp):
        if expr.values:
            _unconditional_node_ids_in_expr(expr.values[0], out)
        return
    if isinstance(expr, ast.IfExp):
        _unconditional_node_ids_in_expr(expr.test, out)
        return
    if isinstance(expr, ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
        if expr.generators:
            _unconditional_node_ids_in_expr(expr.generators[0].iter, out)
        return
    for child in ast.iter_child_nodes(expr):
        _unconditional_node_ids_in_expr(child, out)

def _unconditional_node_ids_for_stmt(stmt: ast.stmt, out: set[int]) -> bool:
    if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        return True
    match stmt:
        case ast.If(test=test) | ast.While(test=test):
            _unconditional_node_ids_in_expr(test, out)
            return False
        case ast.For(iter=iter_expr) | ast.AsyncFor(iter=iter_expr):
            _unconditional_node_ids_in_expr(iter_expr, out)
            return False
        case ast.With(items=items) | ast.AsyncWith(items=items):
            if items:
                _unconditional_node_ids_in_expr(items[0].context_expr, out)
            return False
        case ast.Match(subject=subject):
            _unconditional_node_ids_in_expr(subject, out)
            return False
        case ast.Try() | ast.TryStar():
            return False
        case ast.Return(value=ast.expr() as value):
            _unconditional_node_ids_in_expr(value, out)
            return False
        case ast.Return():
            return False
        case ast.Raise(exc=exc, cause=cause):
            if isinstance(exc, ast.expr):
                _unconditional_node_ids_in_expr(exc, out)
            if isinstance(cause, ast.expr):
                _unconditional_node_ids_in_expr(cause, out)
            return False
        case ast.Break() | ast.Continue():
            return False
        case ast.Assert(test=test):
            _unconditional_node_ids_in_expr(test, out)
            return False
        case _:
            _unconditional_node_ids_in_expr(stmt, out)
            return not any((isinstance(sub, ast.Yield | ast.YieldFrom) for sub in ast.walk(stmt)))

def _is_mutating_mapping_call(node: ast.AST, prefixes: frozenset[str]) -> bool:
    match node:
        case ast.Call(func=ast.Attribute(value=value, attr=attr)) if attr in _MUTATING_MAPPING_METHODS:
            return chain_text in prefixes if (chain_text := _subject_expr_text(value)) is not None else False
    return False

def _node_mutates_subject(node: ast.AST, prefixes: frozenset[str], root_name: str) -> bool:
    match node:
        case ast.Name(id=name, ctx=ast.Store() | ast.Del()) if name == root_name:
            return True
        case ast.Subscript(value=value, ctx=ast.Store() | ast.Del()):
            return chain_text in prefixes if (chain_text := _subject_expr_text(value)) is not None else False
        case ast.Attribute(ctx=ast.Store() | ast.Del()):
            return chain_text in prefixes if (chain_text := _subject_expr_text(node)) is not None else False
    return _is_mutating_mapping_call(node, prefixes)

def _has_subject_mutation_in_stmts(stmts: Sequence[ast.stmt], prefixes: frozenset[str], root_name: str) -> bool:
    return any((_node_mutates_subject(node, prefixes, root_name) for stmt in stmts for node in ast.walk(stmt)))

def _has_nested_subject_mutation(function_node: ast.FunctionDef | ast.AsyncFunctionDef, prefixes: frozenset[str], root_name: str) -> bool:
    for node in ast.walk(function_node):
        if node is not function_node:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                if _has_subject_mutation_in_stmts(node.body, prefixes, root_name):
                    return True
                for inner in ast.walk(node):
                    if isinstance(inner, ast.Global | ast.Nonlocal) and root_name in inner.names:
                        return True
            elif isinstance(node, ast.Lambda) and any((_is_mutating_mapping_call(inner, prefixes) for inner in ast.walk(node.body))):
                return True
    return False

def _module_top_level_names(module_node: ast.Module) -> frozenset[str]:
    names: set[str] = set()
    for stmt in module_node.body:
        match stmt:
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                names.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    names.update(_bound_target_names(target))
            case ast.AnnAssign(target=target):
                names.update(_bound_target_names(target))
            case ast.Import(names=aliases) | ast.ImportFrom(names=aliases):
                names.update((_alias_bound_name(alias) for alias in aliases))
    return frozenset(names)

def _comp_node_contains_id(expr: ast.AST, target_ids: frozenset[int]) -> bool:
    return any((id(sub) in target_ids for sub in ast.walk(expr)))

def _stmt_reads_subject_on_all_paths(insert_stmt: ast.stmt, container_body: Sequence[ast.stmt], first_idx: int, occurrences: Sequence[_ReadOccurrence]) -> bool:
    match insert_stmt:
        case ast.If(body=if_body, orelse=if_orelse):
            occ_ids = {id(occ.node) for occ in occurrences}
            body_uncond: set[int] = set()
            for stmt in if_body:
                if not _unconditional_node_ids_for_stmt(stmt, body_uncond) and _stmt_can_exit_or_yield(stmt):
                    break
            if not body_uncond & occ_ids:
                return False
            else_uncond: set[int] = set()
            else_falls_through = not any((not _unconditional_node_ids_for_stmt(stmt, else_uncond) and _stmt_can_exit_or_yield(stmt) for stmt in if_orelse))
            if else_uncond & occ_ids:
                return True
            if not else_falls_through:
                return False
            tail_uncond: set[int] = set()
            for stmt in container_body[first_idx + 1:]:
                if not _unconditional_node_ids_for_stmt(stmt, tail_uncond) and _stmt_can_exit_or_yield(stmt):
                    break
            return bool(tail_uncond & occ_ids)
    return False

def _first_statement_permits_decode(function_node: ast.FunctionDef | ast.AsyncFunctionDef, container_body: Sequence[ast.stmt], first_idx: int, insert_stmt: ast.stmt, occurrences: Sequence[_ReadOccurrence], first_stmt_uncond: set[int], uncond_all_ids: set[int], prefixes: frozenset[str], root_name: str, canonical_subject: str) -> bool:
    if any((id(occ.node) in first_stmt_uncond for occ in occurrences)):
        return True
    return bool(not (guards_subject := _stmt_guards_subject(insert_stmt, prefixes)) and (not _stmt_can_exit_or_yield(insert_stmt)) and any((id(occ.node) in uncond_all_ids for occ in occurrences)) or (not guards_subject and _stmt_reads_subject_on_all_paths(insert_stmt, container_body, first_idx, occurrences)) or (_stmt_unconditionally_checks_key_in_subject(insert_stmt, canonical_subject) and (not _subject_annotation_excludes_get(function_node, root_name, canonical_subject))) or (not guards_subject and _subject_proved_mapping(function_node, container_body, first_idx, root_name, canonical_subject)))

def _unify_key_specs_for_site(spec: MappingReadSiteSpec, ordered_keys: Sequence[str], occs_by_key: dict[str, list[_ReadOccurrence]], uncond_sub_keys: frozenset[str], uncond_all_ids: set[int], canonical_subject: str, decode_site: _DecodeScopeSite, allow_conditional_required: bool) -> tuple[_ReadOccurrence, ...]:
    resolved: list[_ReadOccurrence] = []
    for key in ordered_keys:
        occs = occs_by_key[key]
        sub_occs = [occ for occ in occs if not occ.is_get]
        get_occs = [occ for occ in occs if occ.is_get]
        if sub_occs and (not get_occs):
            if key in uncond_sub_keys:
                resolved.append(_ReadOccurrence.required(key))
            elif all((decode_site.is_occ_presence_guarded(occ, canonical_subject) for occ in sub_occs)):
                resolved.append(_ReadOccurrence.optional_get(key, 'None', False))
            elif allow_conditional_required:
                resolved.append(_ReadOccurrence.conditional_subscript(key))
            else:
                raise NeedsInput(f'subscript `{spec.subject_expr}[{key!r}]` is conditional; hoisting could raise KeyError', NeededInput.SOURCE_CHANGE)
            continue
        if sub_occs and get_occs:
            if key in uncond_sub_keys:
                resolved.append(_ReadOccurrence.required(key))
                continue
            if not all((decode_site.is_occ_presence_guarded(occ, canonical_subject) for occ in sub_occs)):
                if allow_conditional_required:
                    resolved.append(_ReadOccurrence.conditional_subscript(key))
                    continue
                raise NeedsInput(f'key {key!r} on `{spec.subject_expr}` mixes subscript/get or conflicting defaults', NeededInput.SOURCE_CHANGE)
        if any((occ.lazy_default for occ in get_occs)):
            if allow_conditional_required:
                resolved.append(_ReadOccurrence.conditional_subscript(key))
                continue
            raise NeedsInput(f'`{spec.subject_expr}.get({key!r}, ...)` default contains unsupported control flow or nested subject reads', NeededInput.SOURCE_CHANGE)
        first_get = get_occs[0]
        if any((occ.default_repr != first_get.default_repr or occ.mutable_empty_default != first_get.mutable_empty_default or occ.is_expr_default != first_get.is_expr_default for occ in get_occs[1:])):
            if allow_conditional_required:
                resolved.append(_ReadOccurrence.conditional_subscript(key))
                continue
            raise NeedsInput(f'key {key!r} on `{spec.subject_expr}` mixes subscript/get or conflicting defaults', NeededInput.SOURCE_CHANGE)
        if first_get.is_expr_default:
            NeedsInput.fail_if((default_node := first_get.default_expr_node) is None, f'`{spec.subject_expr}.get({key!r}, ...)` default expression is unavailable', NeededInput.PROOF)
            if len(get_occs) > 1 and (not _is_pure_name_or_attr_expr(default_node)):
                if allow_conditional_required:
                    resolved.append(_ReadOccurrence.conditional_subscript(key))
                    continue
                raise NeedsInput(f'key {key!r} on `{spec.subject_expr}` evaluates expression default at multiple reads', NeededInput.SOURCE_CHANGE)
            try:
                decode_site.validate_expr_default_hoist(spec=spec, key=key, first_get=first_get, default_node=default_node, loaded_names=frozenset((node.id for node in ast.walk(default_node) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load))), uncond_all_ids=uncond_all_ids)
            except NeedsInput:
                if allow_conditional_required:
                    resolved.append(_ReadOccurrence.conditional_subscript(key))
                    continue
                raise
        elif first_get.mutable_empty_default and len(get_occs) > 1:
            if allow_conditional_required:
                resolved.append(_ReadOccurrence.conditional_subscript(key))
                continue
            raise NeedsInput(f'key {key!r} on `{spec.subject_expr}` uses mutable default `{first_get.default_repr}` at multiple reads', NeededInput.SOURCE_CHANGE)
        resolved.append(_ReadOccurrence.optional_get(key, first_get.default_repr, first_get.mutable_empty_default, is_expr_default=first_get.is_expr_default))
    return tuple(resolved)

def _prove_single_decode_scope(*, spec: MappingReadSiteSpec, function_node: ast.FunctionDef | ast.AsyncFunctionDef, scope_occurrences: tuple[_ReadOccurrence, ...], canonical_subject: str, prefixes: frozenset[str], root_name: str, can_use_conditional_required: bool, decoded_var: str) -> _ScopedDecodePlan:
    ordered_keys: list[str] = []
    occs_by_key: dict[str, list[_ReadOccurrence]] = {}
    for occ in scope_occurrences:
        if occ.key not in occs_by_key:
            ordered_keys.append(occ.key)
            occs_by_key[occ.key] = []
        occs_by_key[occ.key].append(occ)
    decode_site: _DecodeScopeSite
    if (comp_binding := scope_occurrences[0].binding_comp) is not None:
        comp_node, gen_idx = comp_binding
        gen = comp_node.generators[gen_idx]
        later_gens = comp_node.generators[gen_idx + 1:]
        comp_body_nodes: list[ast.AST] = [*gen.ifs]
        for later in later_gens:
            comp_body_nodes.append(later.iter)
            comp_body_nodes.extend(later.ifs)
        if isinstance(comp_node, ast.DictComp):
            comp_body_nodes.append(comp_node.key)
            comp_body_nodes.append(comp_node.value)
        else:
            comp_body_nodes.append(comp_node.elt)
        for node in comp_body_nodes:
            for sub in ast.walk(node):
                NeedsInput.fail_if(_node_mutates_subject(sub, prefixes, root_name), f'mapping subject `{spec.subject_expr}` is mutated inside comprehension', NeededInput.SOURCE_CHANGE)
        later_bound: set[str] = {_item for later in later_gens for _item in _bound_target_names(later.target)}
        flat_ifs = _flatten_and_clauses(gen.ifs)
        occ_ids = frozenset((id(_occ.node) for _occ in scope_occurrences))
        split_idx = len(flat_ifs)
        for idx, clause in enumerate(flat_ifs):
            if _comp_node_contains_id(clause, occ_ids):
                split_idx = idx
                break
        post_ifs = flat_ifs[split_idx:]
        comp_site = _CompDecodeSite(comp_node=comp_node, generator_index=gen_idx, pre_ifs=flat_ifs[:split_idx], post_ifs=post_ifs, later_bound=frozenset(later_bound))
        uncond_ids: set[int] = set()
        if post_ifs:
            _unconditional_node_ids_in_expr(post_ifs[0], uncond_ids)
        elif later_gens:
            _unconditional_node_ids_in_expr(later_gens[0].iter, uncond_ids)
        elif isinstance(comp_node, ast.DictComp):
            _unconditional_node_ids_in_expr(comp_node.key, uncond_ids)
            _unconditional_node_ids_in_expr(comp_node.value, uncond_ids)
        else:
            _unconditional_node_ids_in_expr(comp_node.elt, uncond_ids)
        NeedsInput.fail_if(not any((id(_occ.node) in uncond_ids for _occ in scope_occurrences)), f'comprehension body gates every read of `{spec.subject_expr}` behind a conditional or short-circuit', NeededInput.SOURCE_CHANGE)
        decode_site, uncond_sub_keys, uncond_all_ids = (comp_site, frozenset((_occ.key for _occ in scope_occurrences if not _occ.is_get and id(_occ.node) in uncond_ids)), uncond_ids)
    else:
        lca_depth = 0
        common_len = min((len(occ.stmt_chain) for occ in scope_occurrences))
        while lca_depth < common_len:
            first_parent, first_body, _ = scope_occurrences[0].stmt_chain[lca_depth]
            if all((occ.stmt_chain[lca_depth][0] is first_parent and occ.stmt_chain[lca_depth][1] == first_body for occ in scope_occurrences[1:])):
                lca_depth += 1
            else:
                break
        NeedsInput.fail_if(lca_depth == 0, f'reads of `{spec.subject_expr}` share no common statement block in `{spec.function_name}`', NeededInput.PROOF)
        container_parent, container_body, _ = scope_occurrences[0].stmt_chain[lca_depth - 1]
        indices = [occ.stmt_chain[lca_depth - 1][2] for occ in scope_occurrences]
        first_idx = min(indices)
        last_idx = max(indices)
        insert_stmt = container_body[first_idx]
        if isinstance(container_parent, ast.stmt) and insert_stmt.lineno == container_parent.lineno:
            raise NeedsInput(f'cannot insert boundary decode into single-line block at {spec.file_path}:{insert_stmt.lineno}', NeededInput.SOURCE_CHANGE)
        if first_idx > 0 and container_body[first_idx - 1].end_lineno == insert_stmt.lineno:
            raise NeedsInput(f'cannot insert boundary decode before semicolon-joined statement at {spec.file_path}:{insert_stmt.lineno}', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_has_subject_mutation_in_stmts((live_span := container_body[first_idx:last_idx + 1]), prefixes, root_name), f'mapping subject `{spec.subject_expr}` is reassigned or mutated across its read span', NeededInput.SOURCE_CHANGE)
        first_stmt_uncond: set[int] = set()
        first_fallthrough = _unconditional_node_ids_for_stmt(insert_stmt, first_stmt_uncond)
        uncond_all_ids = set(first_stmt_uncond)
        if first_fallthrough or not _stmt_can_exit_or_yield(insert_stmt):
            for stmt in container_body[first_idx + 1:last_idx + 1]:
                if not _unconditional_node_ids_for_stmt(stmt, uncond_all_ids) and _stmt_can_exit_or_yield(stmt):
                    break
        NeedsInput.fail_if(not _first_statement_permits_decode(function_node=function_node, container_body=container_body, first_idx=first_idx, insert_stmt=insert_stmt, occurrences=scope_occurrences, first_stmt_uncond=first_stmt_uncond, uncond_all_ids=uncond_all_ids, prefixes=prefixes, root_name=root_name, canonical_subject=canonical_subject), f'first statement using `{spec.subject_expr}` gates its read behind a conditional or short-circuit', NeededInput.SOURCE_CHANGE)
        uncond_sub_keys, _ = _stmt_list_uncond_sub_keys(live_span, {id(occ.node): occ.key for occ in scope_occurrences if not occ.is_get})
        decode_site = _StatementDecodeSite(insert_stmt=insert_stmt, container_body=container_body, lca_depth=lca_depth, first_idx=first_idx)
    return _ScopedDecodePlan(decode_site=decode_site, key_specs=_unify_key_specs_for_site(spec=spec, ordered_keys=ordered_keys, occs_by_key=occs_by_key, uncond_sub_keys=uncond_sub_keys, uncond_all_ids=uncond_all_ids, canonical_subject=canonical_subject, decode_site=decode_site, allow_conditional_required=can_use_conditional_required), occurrences=scope_occurrences, decoded_var=decoded_var)

def _unify_scopes_key_specs(scopes: Sequence[_ScopedDecodePlan]) -> tuple[_ReadOccurrence, ...]:
    if len(scopes) == 1:
        return scopes[0].key_specs
    ordered_keys: list[str] = []
    by_key: dict[str, list[_ReadOccurrence]] = {}
    for scope in scopes:
        for ks in scope.key_specs:
            if ks.key not in by_key:
                ordered_keys.append(ks.key)
                by_key[ks.key] = []
            by_key[ks.key].append(ks)
    unified: list[_ReadOccurrence] = []
    scope_count = len(scopes)
    for key in ordered_keys:
        if len((items := by_key[key])) < scope_count or any((item.conditional_required for item in items)):
            unified.append(_ReadOccurrence.conditional_subscript(key))
        elif all((not item.is_get for item in items)) or any((item.is_expr_default for item in items)):
            unified.append(_ReadOccurrence.required(key))
        elif all((item.is_get for item in items)):
            if len((defaults := {(item.default_repr, item.mutable_empty_default) for item in items})) == 1:
                default_repr, mutable_empty = next(iter(defaults))
                unified.append(_ReadOccurrence.optional_get(key, default_repr, mutable_empty))
            else:
                unified.append(_ReadOccurrence.conditional_subscript(key))
        else:
            unified.append(_ReadOccurrence.conditional_subscript(key))
    return tuple(unified)

def _prove_mapping_read_site(snapshot: CodemodSourceSnapshot, spec: MappingReadSiteSpec, *, allow_conditional_required: bool, require_object_safe_consumers: bool=False) -> _MappingReadSiteProof:
    if (module_node := snapshot.module_nodes_by_file_path.get(spec.file_path)) is None or spec.file_path not in snapshot.sources_by_file_path:
        raise NeedsInput(f'source for {spec.file_path} is unavailable', NeededInput.PROOF)
    if (found := _find_function_and_top_level(module_node, spec.function_name, spec.line)) is None:
        raise NeedsInput(f'no unique function `{spec.function_name}` at {spec.file_path}:{spec.line}', NeededInput.PROOF)
    function_node, top_level_stmt = found
    if (parsed_subject := _subject_root_and_prefixes(spec.subject_expr)) is None:
        raise NeedsInput(f'mapping subject `{spec.subject_expr}` is not a pure name, attribute, or constant-subscript chain', NeededInput.SOURCE_CHANGE)
    root_name, canonical_subject, prefixes = parsed_subject
    for node in ast.walk(function_node):
        NeedsInput.fail_if(isinstance(node, ast.Global | ast.Nonlocal) and root_name in node.names, f'mapping subject root `{root_name}` is declared global/nonlocal in `{spec.function_name}`', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(_has_nested_subject_mutation(function_node, prefixes, root_name), f'mapping subject `{spec.subject_expr}` is mutated inside a nested scope in `{spec.function_name}`', NeededInput.SOURCE_CHANGE)
    occurrences, collect_failure = _collect_mapping_reads(function_node, canonical_subject, root_name, prefixes)
    NeedsInput.fail_if(collect_failure is not None, collect_failure, NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(len(occurrences) < 2, f'fewer than 2 literal-key reads of `{spec.subject_expr}` found in `{spec.function_name}`', NeededInput.PROOF)
    if require_object_safe_consumers and (not _subject_value_type_is_object(function_node, root_name, canonical_subject)) and ((narrowed_reason := _narrowed_consumer_refusal_reason(function_node, occurrences, spec.subject_expr)) is not None):
        raise NeedsInput(narrowed_reason, NeededInput.PROOF)
    can_use_conditional_required = allow_conditional_required and (not _subject_annotation_excludes_get(function_node, root_name, canonical_subject))
    all_names: set[str] = set()
    _local_names: set[str] = set()
    args = function_node.args
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        all_names.add(arg.arg)
        _local_names.add(arg.arg)
    match args:
        case ast.arguments(vararg=ast.arg(arg=vararg_name)):
            all_names.add(vararg_name)
            _local_names.add(vararg_name)
    match args:
        case ast.arguments(kwarg=ast.arg(arg=kwarg_name)):
            all_names.add(kwarg_name)
            _local_names.add(kwarg_name)
    for _node in ast.walk(function_node):
        match _node:
            case ast.Name(id=name, ctx=ctx):
                all_names.add(name)
                if isinstance(ctx, ast.Store):
                    _local_names.add(name)
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name) if _node is not function_node:
                all_names.add(name)
                _local_names.add(name)
            case ast.ExceptHandler(name=str() as exc_name):
                all_names.add(exc_name)
                _local_names.add(exc_name)
            case ast.alias() as alias:
                bound = _alias_bound_name(alias)
                all_names.add(bound)
                _local_names.add(bound)
    all_used_names, local_names = (frozenset(all_names), frozenset(_local_names))
    taken_names = set(all_used_names | _module_top_level_names(module_node))
    scope_groups: dict[tuple[tuple[_ComprehensionNode, int] | None, ast.For | ast.AsyncFor | None], list[_ReadOccurrence]] = {}
    for occ in occurrences:
        scope_groups.setdefault((occ.binding_comp, occ.binding_for), []).append(occ)
    if len(scope_groups) > 1:
        comp_nodes = [scope_key[0][0] for scope_key in scope_groups if scope_key[0] is not None]
        for outer_comp in comp_nodes:
            nested_ids = {id(sub) for sub in ast.walk(outer_comp) if sub is not outer_comp}
            NeedsInput.fail_if(any((id(other) in nested_ids for other in comp_nodes if other is not outer_comp)), f'mapping subject `{spec.subject_expr}` is bound in nested comprehensions', NeededInput.SOURCE_CHANGE)
    proved_scopes: list[_ScopedDecodePlan] = []
    for group_occs in scope_groups.values():
        used_names, subject_expr = (frozenset(taken_names), canonical_subject)
        slug = 'record' if not (slug := '_'.join([part.lower() for part in _NON_IDENT_RE.split(subject_expr) if part])) or not slug[0].isalpha() else slug
        decoded_var = require_fresh_declaration_name(f'_decoded_{slug}', used_names, kind='local variable', alternatives=(f'_{slug}_record', '_decoded_record', '_decoded_payload'))
        taken_names.add(decoded_var)
        proved_scopes.append(_prove_single_decode_scope(spec=spec, function_node=function_node, scope_occurrences=tuple(group_occs), canonical_subject=canonical_subject, prefixes=prefixes, root_name=root_name, can_use_conditional_required=can_use_conditional_required, decoded_var=decoded_var))
    unified_key_specs = _unify_scopes_key_specs(proved_scopes)
    seen_field_names: set[str] = set()
    for ks in unified_key_specs:
        if (fname := ks.field_name) in seen_field_names:
            raise NeedsInput(f'mapping key {ks.key!r} collides with sibling field `{fname}` in `{spec.function_name}`', NeededInput.SOURCE_CHANGE)
        seen_field_names.add(fname)
    return _MappingReadSiteProof(spec=MappingReadSiteSpec(file_path=spec.file_path, line=spec.line, function_name=spec.function_name, subject_expr=canonical_subject), function_node=function_node, top_level_stmt=top_level_stmt, scopes=tuple(proved_scopes), key_specs=unified_key_specs, local_names=local_names)

def _pascal_words(raw: str) -> str:
    parts = [part for part in _NON_IDENT_RE.split(raw.strip('_')) if part]
    return ''.join((part[0].upper() + part[1:] for part in parts if part))

def _pick_record_name(snapshot: CodemodSourceSnapshot, declaring_file_path: str, site_proofs: Sequence[_MappingReadSiteProof]) -> str:
    first_proof = site_proofs[0]
    first = first_proof.spec
    owner_stem = _pascal_words(first_proof.top_level_stmt.name) if isinstance(first_proof.top_level_stmt, ast.ClassDef) else ''
    func_stem = _pascal_words(first.function_name)
    subj_stem = _pascal_words(first.subject_expr)
    prefix_stem = f'{owner_stem}{func_stem}' if owner_stem else func_stem
    base = f'_{prefix_stem}{subj_stem}Record' if subj_stem and (not prefix_stem.lower().endswith(subj_stem.lower())) else f'_{prefix_stem}Record' if prefix_stem else '_DecodedMappingRecord'
    taken: set[str] = set(_module_top_level_names(snapshot.module_nodes_by_file_path[declaring_file_path]))
    for sp in site_proofs:
        taken.update(sp.local_names)
        taken.update(_module_top_level_names(snapshot.module_nodes_by_file_path[sp.spec.file_path]))
    taken.update((qualname.rsplit('.', 1)[-1] for qualname in snapshot.source_index.targets_by_qualname))
    return require_fresh_declaration_name(base, taken, kind='record class')

def _dataclasses_member_ref(snapshot: CodemodSourceSnapshot, file_path: str, member: str, rationale: str) -> tuple[str, NominalSourceEdit | None]:
    module_node = snapshot.module_nodes_by_file_path[file_path]
    _imported_from: set[tuple[str | None, str]] = set()
    _imported_modules: set[str] = set()
    _top_defined: set[str] = set()
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(module=mod, names=aliases):
                _imported_from.update(((mod, alias.name) for alias in aliases if not alias.asname))
            case ast.Import(names=aliases):
                _imported_modules.update((alias.name for alias in aliases if not alias.asname))
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                _top_defined.add(name)
            case ast.Assign(targets=targets):
                for target in targets:
                    _top_defined.update(_bound_target_names(target))
            case ast.AnnAssign(target=target):
                _top_defined.update(_bound_target_names(target))
    imported_from, imported_modules, top_defined = (_imported_from, _imported_modules, _top_defined)
    member_shadowed = member in top_defined
    module_shadowed = 'dataclasses' in top_defined
    if ('dataclasses', member) in imported_from and (not member_shadowed):
        return (member, None)
    if 'dataclasses' in imported_modules and (not module_shadowed):
        return (f'dataclasses.{member}', None)
    if not member_shadowed:
        return (member, ModuleImportMutation.from_source(file_path=file_path, import_source=f'from dataclasses import {member}', rationale=rationale))
    if not module_shadowed:
        return (f'dataclasses.{member}', ModuleImportMutation.from_source(file_path=file_path, import_source='import dataclasses', rationale=rationale))
    raise NeedsInput(f'both `{member}` and `dataclasses` are shadowed in `{file_path}`', NeededInput.SOURCE_CHANGE)

def _render_comp_decode_source(comp_site: _CompDecodeSite, decoded_var: str, decode_call: _BoundaryDecodeCall, read_access: _DirectReadAccess, subject_expr: str, occurrences: Sequence[_ReadOccurrence]) -> str:
    span_to_occ = {_node_span_key(occ.node): occ for occ in occurrences}
    decode_call_ast = ast.parse(decode_call.render_expression(subject_expr), mode='eval').body
    rewritten = copy.deepcopy(comp_site.comp_node)
    pre_ifs = [copy.deepcopy(expr) for expr in comp_site.pre_ifs]
    post_ifs = [_replace_ast_read_nodes(copy.deepcopy(expr), span_to_occ, read_access, decoded_var) for expr in comp_site.post_ifs]
    g_idx = comp_site.generator_index
    rewritten.generators[g_idx].ifs = pre_ifs
    for later in rewritten.generators[g_idx + 1:]:
        later.iter = _replace_ast_read_nodes(later.iter, span_to_occ, read_access, decoded_var)
        later.ifs = [_replace_ast_read_nodes(if_expr, span_to_occ, read_access, decoded_var) for if_expr in later.ifs]
    if isinstance(rewritten, ast.DictComp):
        rewritten.key = _replace_ast_read_nodes(rewritten.key, span_to_occ, read_access, decoded_var)
        rewritten.value = _replace_ast_read_nodes(rewritten.value, span_to_occ, read_access, decoded_var)
    else:
        rewritten.elt = _replace_ast_read_nodes(rewritten.elt, span_to_occ, read_access, decoded_var)
    decode_gen = ast.comprehension(target=ast.Name(id=decoded_var, ctx=ast.Store()), iter=ast.Tuple(elts=[decode_call_ast], ctx=ast.Load()), ifs=post_ifs, is_async=0)
    rewritten.generators.insert(g_idx + 1, decode_gen)
    ast.fix_missing_locations(rewritten)
    rendered = ast.unparse(rewritten)
    ast.parse(rendered, mode='eval')
    return rendered

def _build_site_edits(geometry: SourceTextGeometry, spec: MappingReadSiteSpec, scope_plan: _ScopedDecodePlan, decode_call: _BoundaryDecodeCall, read_access: _DirectReadAccess, rationale: str) -> tuple[list[SourceInsertion], list[SourceTextSpanReplacement]]:
    return scope_plan.decode_site.build_site_edits(geometry=geometry, spec=spec, scope_plan=scope_plan, decode_call=decode_call, read_access=read_access, rationale=rationale)

def _union_allows_none(inner: ast.expr) -> bool:
    match inner:
        case ast.Tuple(elts=arms):
            return any((_annotation_allows_none(arm) for arm in arms))
    return _annotation_allows_none(inner)

def _annotated_allows_none(inner: ast.expr) -> bool:
    match inner:
        case ast.Tuple(elts=[first, *_]):
            return _annotation_allows_none(first)
    return _annotation_allows_none(inner)
_NULLABLE_SUBSCRIPT_CHECKERS: dict[str, Callable[[ast.expr], bool]] = {'Optional': lambda _inner: True, 'Union': _union_allows_none, 'Annotated': _annotated_allows_none}

def _annotation_allows_none(annotation: ast.expr) -> bool:
    match _parse_annotation_expr(annotation):
        case ast.Constant(value=None):
            return True
        case ast.Name(id='None' | 'object' | 'Any'):
            return True
        case ast.Attribute(attr='Any'):
            return True
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            return _annotation_allows_none(left) or _annotation_allows_none(right)
        case ast.Subscript(value=base, slice=inner):
            chain = ExpressionReference.decoded(base).attribute_chain
            return checker(inner) if (checker := (_NULLABLE_SUBSCRIPT_CHECKERS.get(chain[-1]) if chain else None)) is not None else False
    return False

def _annotation_is_classvar_or_initvar(annotation: ast.expr) -> tuple[bool, bool]:
    return (False, False) if not (chain := ExpressionReference.decoded(annotation.value if isinstance(annotation, ast.Subscript) else annotation).attribute_chain) else ((leaf := chain[-1]) == 'ClassVar', leaf == 'InitVar')

def _dataclass_decorator_disables_init(class_node: ast.ClassDef) -> bool:
    for decorator in class_node.decorator_list:
        if isinstance(decorator, ast.Call) and (chain := ExpressionReference.decoded(decorator.func).attribute_chain) and (chain[-1] == 'dataclass'):
            for kw in decorator.keywords:
                if kw.arg == 'init' and isinstance(kw.value, ast.Constant) and (kw.value.value is False):
                    return True
    return False

def dataclass_field_properties(stmt: ast.AnnAssign) -> tuple[bool, bool]:
    match stmt:
        case ast.AnnAssign(value=ast.Call(func=func, keywords=keywords)):
            if (chain := ExpressionReference.decoded(func).attribute_chain) and chain[-1] == 'field':
                kw_map = {kw.arg: kw.value for kw in keywords if kw.arg}
                return (bool(_FIELD_DEFAULT_KWARGS & kw_map.keys()), not (isinstance((init_val := kw_map.get('init')), ast.Constant) and init_val.value is False))
            return (True, True)
        case ast.AnnAssign(value=ast.expr()):
            return (True, True)
    return (False, True)

def _is_zero_field_mixin_base(snapshot: CodemodSourceSnapshot, base_name: str, seen: frozenset[str]) -> bool:
    if base_name in _BUILTIN_IGNORED_BASES:
        return True
    if base_name in seen or len((matching := [cls for cls in snapshot.required_class_family_index.classes_by_symbol.values() if cls.simple_name == base_name and '.' not in cls.qualname])) != 1 or DataclassPayloadAuthorityTarget.node_is_dataclass((cls_node := matching[0].node)):
        return False
    for stmt in cls_node.body:
        match stmt:
            case ast.FunctionDef(name='__post_init__' | '__init__') | ast.AsyncFunctionDef(name='__post_init__' | '__init__'):
                return False
            case ast.FunctionDef(decorator_list=decorators) | ast.AsyncFunctionDef(decorator_list=decorators):
                for dec in decorators:
                    if (dec_chain := ExpressionReference.decoded(dec).attribute_chain) and dec_chain[-1] == 'abstractmethod':
                        return False
    next_seen = seen | {base_name}
    for base in cls_node.bases:
        if not (base_chain := ExpressionReference.decoded(base.value if isinstance(base, ast.Subscript) else base).attribute_chain) or not _is_zero_field_mixin_base(snapshot, base_chain[-1], next_seen):
            return False
    return True

def _import_edit_for_class(snapshot: CodemodSourceSnapshot, consumer_file_path: str, authority_file_path: str, authority_name: str, rationale: str) -> NominalSourceEdit | None:
    if authority_file_path == consumer_file_path:
        return None
    NeedsInput.fail_if(snapshot.module_import_graph.import_would_create_cycle(importing_file_path=consumer_file_path, imported_file_path=authority_file_path), f'importing `{authority_name}` into `{consumer_file_path}` would create a module cycle', NeededInput.SOURCE_CHANGE)
    if (extra_deps := snapshot.module_import_graph.introduced_external_roots(importing_file_path=consumer_file_path, imported_file_path=authority_file_path)):
        raise NeedsInput(f'importing `{authority_name}` from `{authority_file_path}` into `{consumer_file_path}` would introduce external dependencies {list(extra_deps)}; move the shared declaration into a lightweight shared module first', NeededInput.SOURCE_CHANGE)
    consumer_module = snapshot.module_nodes_by_file_path[consumer_file_path]
    authority_module = snapshot.module_import_graph.module_name_for_file_path(authority_file_path)
    for stmt in consumer_module.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == authority_module and any((alias.name == authority_name and (not alias.asname) for alias in stmt.names)):
            return None
    return ModuleImportMutation.from_source(file_path=consumer_file_path, import_source=snapshot.module_import_graph.required_import_source(importing_file_path=consumer_file_path, imported_file_path=authority_file_path, imported_name=authority_name, bound_name=authority_name), rationale=rationale)

def _name_conflicts_in_module(snapshot: CodemodSourceSnapshot, consumer_file_path: str, authority_file_path: str, authority_name: str) -> bool:
    if consumer_file_path == authority_file_path:
        return False
    module_node = snapshot.module_nodes_by_file_path[consumer_file_path]
    authority_module = snapshot.module_import_graph.module_name_for_file_path(authority_file_path)
    for stmt in module_node.body:
        match stmt:
            case ast.ImportFrom(module=mod, names=aliases):
                for alias in aliases:
                    if _alias_bound_name(alias) == authority_name and (mod != authority_module or alias.name != authority_name or bool(alias.asname)):
                        return True
            case ast.Import(names=aliases):
                for alias in aliases:
                    if _alias_bound_name(alias) == authority_name:
                        return True
            case ast.ClassDef(name=name) | ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
                if name == authority_name:
                    return True
            case ast.Assign(targets=targets):
                for target in targets:
                    if authority_name in _bound_target_names(target):
                        return True
            case ast.AnnAssign(target=target):
                if authority_name in _bound_target_names(target):
                    return True
    return False

def _unify_multi_site_schema(site_proofs: Sequence[_MappingReadSiteProof]) -> tuple[_ReadOccurrence, ...]:
    first_keys = frozenset((ks.key for ks in site_proofs[0].key_specs))
    for proof in site_proofs[1:]:
        NeedsInput.fail_if(frozenset((ks.key for ks in proof.key_specs)) != first_keys, 'unmodeled record sites do not read identical key sets', NeededInput.PROOF)
    no_default_specs: list[_ReadOccurrence] = []
    defaulted_specs: list[_ReadOccurrence] = []
    for ks in site_proofs[0].key_specs:
        key = ks.key
        per_site = [next((item for item in proof.key_specs if item.key == key)) for proof in site_proofs]
        if any((item.conditional_required for item in per_site)):
            defaulted_specs.append(_ReadOccurrence.conditional_subscript(key))
        elif all((not item.is_get for item in per_site)) or any((item.is_expr_default for item in per_site)):
            no_default_specs.append(_ReadOccurrence.required(key))
        elif all((item.is_get for item in per_site)):
            if len((defaults := {(item.default_repr, item.mutable_empty_default) for item in per_site})) == 1:
                default_repr, mutable_empty = next(iter(defaults))
                unified_spec = _ReadOccurrence.optional_get(key, default_repr, mutable_empty)
                if mutable_empty:
                    no_default_specs.append(unified_spec)
                else:
                    defaulted_specs.append(unified_spec)
            else:
                defaulted_specs.append(_ReadOccurrence.conditional_subscript(key))
        else:
            defaulted_specs.append(_ReadOccurrence.conditional_subscript(key))
    return (*no_default_specs, *defaulted_specs)

def _object_sentinel_name(stmt: ast.stmt) -> str | None:
    return None if (assignment := AssignmentStatement.decoded(stmt)) is None or not any((ExpressionReference.decoded(call).callee.identifier == 'object' and (not ExpressionReference.decoded(call).arguments) for call in ast_within(assignment.values, ast.Call))) else assignment.single_name
_DECODE_PARAMETER_NAMES: frozenset[str | None] = frozenset({None, *_MAPPING_ANNOTATION_NAMES})
"What a decode classmethod's parameter may be annotated as: a mapping, or nothing it names."

def _body_nodes(function: FunctionDefinition) -> Iterator[ast.AST]:
    return (node for stmt in function.body for node in ast.walk(stmt))

def _takes_one_parameter(function: FunctionDefinition) -> bool:
    return len(function.args.args) == 2

def _is_mapping_decode_classmethod(function: FunctionDefinition) -> bool:
    if tuple((ExpressionReference.decoded(decorator).terminal_name or '' for decorator in function.decorator_list)) != ('classmethod',) or not _takes_one_parameter(function):
        return False
    owner, raw = function.args.args
    return False if ExpressionReference.decoded(raw.annotation).terminal_name not in _DECODE_PARAMETER_NAMES else any((ExpressionReference.decoded(call).callee.identifier == owner.arg for returned in ast_within(_body_nodes(function), ast.Return) for call in ast_within((returned.value,), ast.Call)))

def _is_required_accessor(function: FunctionDefinition, sentinel_attr: str) -> bool:
    if function.decorator_list or not _takes_one_parameter(function):
        return False
    nodes = tuple(_body_nodes(function))
    return any((ExpressionReference.decoded(call).called_name == 'KeyError' for call in ast_within(nodes, ast.Call))) and any((attribute.attr == sentinel_attr for attribute in ast_within(nodes, ast.Attribute)))

@dataclass(frozen=True)
class _MappingRecordBase:
    file_path: str
    class_name: str
    decode_method: str
    sentinel_attr: str
    require_method: str
    member_names: frozenset[str]
    generated_module_stem: ClassVar[str] = 'mapping_record'

    @classmethod
    def declared_by(cls, indexed: IndexedClass) -> _MappingRecordBase | None:
        if '.' in indexed.qualname or DataclassPayloadAuthorityTarget.node_is_dataclass((node := indexed.node)):
            return None
        sentinels = [name for stmt in node.body if (name := _object_sentinel_name(stmt))]
        if len(sentinels) != 1:
            return None
        methods = tuple(ast_within(node.body, FunctionDefinition))
        decoders = [method.name for method in methods if _is_mapping_decode_classmethod(method)]
        accessors = [method.name for method in methods if _is_required_accessor(method, sentinels[0])]
        return None if len(decoders) != 1 or len(accessors) != 1 else cls(file_path=indexed.file_path, class_name=indexed.simple_name, decode_method=decoders[0], sentinel_attr=sentinels[0], require_method=accessors[0], member_names=indexed.member_binding_names)

    @classmethod
    def declared_in(cls, snapshot: CodemodSourceSnapshot) -> tuple[_MappingRecordBase, ...]:
        return snapshot.derived((cls, 'declared_in'), lambda: tuple((base for indexed in snapshot.required_class_family_index.classes_by_symbol.values() if (base := cls.declared_by(indexed)) is not None)))

    @classmethod
    def importable_into(cls, snapshot: CodemodSourceSnapshot, declaring_file: str, rationale: str) -> tuple[_MappingRecordBase, NominalSourceEdit | None] | None:
        declaring_dir = Path(declaring_file).parent
        for base in sorted(cls.declared_in(snapshot), key=lambda base: (Path(base.file_path).parent != declaring_dir, base.file_path)):
            if _name_conflicts_in_module(snapshot, declaring_file, base.file_path, base.class_name):
                continue
            try:
                import_edit = _import_edit_for_class(snapshot, declaring_file, base.file_path, base.class_name, rationale)
            except NeedsInput:
                continue
            return (base, import_edit)
        return None

    @classmethod
    def generated_path(cls, snapshot: CodemodSourceSnapshot, declaring_file: str) -> str:
        declaring_dir = Path(declaring_file).parent
        return str(declaring_dir / f"{require_fresh_declaration_name(cls.generated_module_stem, {Path(path).stem for path in snapshot.sources_by_file_path if Path(path).parent == declaring_dir}, kind='module', alternatives=(f'_{cls.generated_module_stem}', f'boundary_{cls.generated_module_stem}'))}.py")

    @staticmethod
    def generated_source() -> str:
        return inspect.getsource(mapping_record)

    def sentinel_expr(self, owner_name: str) -> str:
        return f'{owner_name}.{self.sentinel_attr}'

    def record_declaration(self, decorator_line: str, record_name: str, schema_specs: Sequence[_ReadOccurrence], field_ref: str) -> str:
        required_lines: list[str] = []
        defaulted_lines: list[str] = []
        for ks in schema_specs:
            if ks.conditional_required:
                defaulted_lines.append(f'    {ks.field_name}: object = {self.sentinel_expr(self.class_name)}')
            elif ks.has_immutable_field_default():
                defaulted_lines.append(f'    {ks.field_name}: object = {ks.default_repr}')
            elif ks.is_get and ks.mutable_empty_default:
                defaulted_lines.append(f'    {ks.field_name}: object = {field_ref}(default_factory={_MUTABLE_EMPTY_FACTORIES[ks.default_repr]})')
            else:
                required_lines.append(f'    {ks.field_name}: object')
        return '\n'.join((decorator_line, f'class {record_name}({self.class_name}):', *required_lines, *defaulted_lines))
_MUTABLE_EMPTY_FACTORIES = {'[]': 'list', '{}': 'dict'}

def _render_plain_record_declaration(decorator_line: str, record_name: str, schema_specs: Sequence[_ReadOccurrence]) -> str:
    lines: list[str] = [decorator_line, f'class {record_name}:']
    lines.extend((f'    {ks.field_name}: object = {ks.default_repr}' if ks.has_immutable_field_default() else f'    {ks.field_name}: object' for ks in schema_specs))
    return '\n'.join(lines)

def _coalesce_replacements(replacements: Sequence[SourceTextSpanReplacement]) -> tuple[SourceTextSpanReplacement, ...]:
    ordered = sorted(replacements, key=lambda r: (r.start_offset, r.end_offset))
    merged: list[SourceTextSpanReplacement] = []
    for rep in ordered:
        if merged and merged[-1].end_offset > rep.start_offset:
            raise NeedsInput(f'overlapping mapping-read replacement spans at offsets {merged[-1].start_offset}:{merged[-1].end_offset} and {rep.start_offset}:{rep.end_offset}', NeededInput.PROOF)
        merged.append(rep)
    return tuple(merged)

@dataclass(frozen=True, kw_only=True)
class ExtractUnmodeledRecordOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'extract_unmodeled_record'
    target: SourceRewriteTarget
    record_name: str
    sites: tuple[MappingReadSiteSpec, ...]

    def _declaring_file(self, snapshot: CodemodSourceSnapshot) -> str:
        NeedsInput.fail_if(not self.sites, 'extract_unmodeled_record requires at least one site', NeededInput.PROOF)
        NeedsInput.fail_if((declaring_file := self.target.file_path) is None or declaring_file not in snapshot.sources_by_file_path, f'declaring module `{declaring_file}` is unavailable', NeededInput.PROOF)
        return declaring_file

    def _site_proofs(self, snapshot: CodemodSourceSnapshot) -> tuple[_MappingReadSiteProof, ...]:
        return tuple((_prove_mapping_read_site(snapshot, site, allow_conditional_required=True, require_object_safe_consumers=True) for site in self.sites))

    @staticmethod
    def _decodes_through_base(site_proofs: Sequence[_MappingReadSiteProof]) -> bool:
        return not any((ks.is_expr_default for sp in site_proofs for scope_plan in sp.scopes for ks in scope_plan.key_specs))

    def _needs_record_base(self, site_proofs: Sequence[_MappingReadSiteProof], schema_specs: Sequence[_ReadOccurrence]) -> bool:
        return self._decodes_through_base(site_proofs) or any((ks.conditional_required for ks in schema_specs))

    def source_file_creations(self, context: CodemodSelectorContext) -> tuple[SourceFileCreation, ...]:
        snapshot = context.execution_snapshot()
        return self.required_reproof(lambda: tuple(self._record_base_creations(snapshot)))

    def _record_base_creations(self, snapshot: CodemodSourceSnapshot) -> Iterator[SourceFileCreation]:
        declaring_file = self._declaring_file(snapshot)
        if self._needs_record_base((site_proofs := self._site_proofs(snapshot)), _unify_multi_site_schema(site_proofs)) and (not _MappingRecordBase.importable_into(snapshot, declaring_file, '')):
            yield SourceFileCreation.from_operation(self, requested_path=_MappingRecordBase.generated_path(snapshot, declaring_file), source_index=snapshot.source_index, source=_MappingRecordBase.generated_source())

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        declaring_file = self._declaring_file(snapshot)
        site_proofs = self._site_proofs(snapshot)
        schema_specs = _unify_multi_site_schema(site_proofs)
        schema_order = tuple((ks.key for ks in schema_specs))
        required_keys = frozenset((ks.key for ks in schema_specs if ks.conditional_required))
        use_from_mapping = self._decodes_through_base(site_proofs)
        NeedsInput.fail_if(self.record_name in _module_top_level_names(snapshot.module_nodes_by_file_path[declaring_file]), f'record name `{self.record_name}` already exists in `{declaring_file}`', NeededInput.PROOF)
        for sp in site_proofs:
            NeedsInput.fail_if(self.record_name in sp.local_names, f'record name `{self.record_name}` is shadowed locally in `{sp.spec.function_name}`', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(_name_conflicts_in_module(snapshot, sp.spec.file_path, declaring_file, self.record_name), f'record name `{self.record_name}` conflicts with an existing binding in `{sp.spec.file_path}`', NeededInput.SOURCE_CHANGE)
        rationale = self.rationale_text(f"Declare frozen dataclass `{self.record_name}` for raw keys {', '.join(schema_order)} and decode at the boundary.")
        import_edits: list[NominalSourceEdit] = []
        record_base: _MappingRecordBase | None = None
        if self._needs_record_base(site_proofs, schema_specs):
            chosen = NeedsInput.require_some(_MappingRecordBase.importable_into(snapshot, declaring_file, rationale), f'`{declaring_file}` can import no declared mapping-record base', NeededInput.SOURCE_CHANGE)
            record_base, base_import_edit = chosen
            if base_import_edit is not None:
                import_edits.append(base_import_edit)
            if (shadowed := sorted({ks.field_name for ks in schema_specs} & record_base.member_names)):
                raise NeedsInput(f'record field(s) {shadowed} would shadow `{record_base.class_name}` members', NeededInput.SOURCE_CHANGE)
        decorator_ref, dc_import_edit = _dataclasses_member_ref(snapshot, declaring_file, 'dataclass', rationale)
        if dc_import_edit is not None:
            import_edits.append(dc_import_edit)
        field_ref = ''
        if record_base is not None and any((ks.is_get and ks.mutable_empty_default for ks in schema_specs)):
            field_ref, field_import_edit = _dataclasses_member_ref(snapshot, declaring_file, 'field', rationale)
            if field_import_edit is not None:
                import_edits.append(field_import_edit)
        decorator_line = f'@{decorator_ref}(frozen=True)'
        class_source = _render_plain_record_declaration(decorator_line, self.record_name, schema_specs) if record_base is None else record_base.record_declaration(decorator_line, self.record_name, schema_specs, field_ref)
        sentinel_expr = '' if record_base is None else record_base.sentinel_expr(self.record_name)
        replacements_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        insertions: list[NominalSourceEdit] = []
        imported_files: set[str] = {declaring_file}
        NeedsInput.fail_if(not (declaring_sites := [sp for sp in site_proofs if sp.spec.file_path == declaring_file]), f'declaring module `{declaring_file}` must own at least one site', NeededInput.PROOF)
        declaring_geometry = SourceTextGeometry(snapshot.sources_by_file_path[declaring_file])
        insertions.append(SourceInsertion(file_path=declaring_file, insertion_line=_stmt_start_line(declaring_geometry, min((sp.top_level_stmt for sp in declaring_sites), key=lambda stmt: _stmt_start_line(declaring_geometry, stmt))), inserted_lines=SourceTargetEditor.source_lines(f'{class_source}\n\n\n'), declared_member_names=(self.record_name,), rationale=rationale))
        for sp in site_proofs:
            if (site_file := sp.spec.file_path) not in imported_files:
                if (imp_edit := _import_edit_for_class(snapshot, site_file, declaring_file, self.record_name, rationale)) is not None:
                    import_edits.append(imp_edit)
                imported_files.add(site_file)
            site_geometry = SourceTextGeometry(snapshot.sources_by_file_path[site_file])
            for scope_plan in sp.scopes:
                scope_spec_by_key = {ks.key: ks for ks in scope_plan.key_specs}
                ordered_scope_specs = tuple((scope_spec_by_key[k] for k in schema_order if k in scope_spec_by_key))
                scope_required_keys = frozenset((k for k in required_keys if k in scope_spec_by_key and (use_from_mapping or scope_spec_by_key[k].conditional_required)))
                read_access: _DirectReadAccess = _MethodRequireReadAccess(scope_required_keys, record_base.require_method, sentinel_expr) if record_base is not None and scope_required_keys else _DirectReadAccess()
                site_insertions, site_reps = _build_site_edits(site_geometry, sp.spec, scope_plan, _ClassmethodBoundaryDecode(self.record_name, record_base.decode_method) if record_base is not None and use_from_mapping else _InlineConstructorBoundaryDecode(self.record_name, ordered_scope_specs, sentinel_expr), read_access, rationale)
                insertions.extend(site_insertions)
                replacements_by_file.setdefault(site_file, []).extend(site_reps)
        edits: list[NominalSourceEdit] = [SourceTextGeometry(snapshot.sources_by_file_path[file_path]).nominal_edit(file_path=file_path, replacements=_coalesce_replacements(replacements_by_file[file_path]), rationale=rationale) for file_path in sorted(replacements_by_file)]
        edits.extend(insertions)
        edits.extend(import_edits)
        return tuple(edits)

def _pick_declaring_file(snapshot: CodemodSourceSnapshot, unique_specs: tuple[MappingReadSiteSpec, ...]) -> str:
    if len((candidates := tuple(dict.fromkeys((spec.file_path for spec in unique_specs))))) <= 1:
        return candidates[0]
    graph = snapshot.module_import_graph
    return next((candidate for candidate in candidates if all((other == candidate or (not graph.import_would_create_cycle(importing_file_path=other, imported_file_path=candidate) and (not graph.introduced_external_roots(importing_file_path=other, imported_file_path=candidate))) for other in candidates))), candidates[0])

@dataclass(frozen=True, kw_only=True)
class DecodeMappingReadOperation(RepositorySourceReprovedOperation):
    operation_key_value: ClassVar[str] = 'decode_mapping_read'
    target: SourceRewriteTarget
    site: MappingReadSiteSpec

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        authority = ResolvedClassTarget.from_rewrite_target(snapshot, self.target)
        NeedsInput.fail_if('.' in authority.qualname, f'authority `{authority.qualname}` is not a top-level class', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(not DataclassPayloadAuthorityTarget.node_is_dataclass(authority.node), f'authority `{authority.qualname}` is not a `@dataclass`', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_dataclass_decorator_disables_init(authority.node), f'authority `{authority.qualname}` disables dataclass `__init__`', NeededInput.SOURCE_CHANGE)
        if (authority_symbol := (class_index := snapshot.required_class_family_index).symbol_for(file_path=authority.file_path, qualname=authority.qualname)) is None:
            raise NeedsInput(f'authority `{authority.qualname}` is missing from the class index', NeededInput.PROOF)
        NeedsInput.fail_if(class_index.class_for(authority_symbol) is None, f'authority `{authority.qualname}` could not be resolved in the class index', NeededInput.PROOF)
        ancestor_syms = list(reversed(class_index.ancestor_symbols(authority_symbol)))
        mro_classes: list[tuple[IndexedClass, ast.ClassDef]] = []
        for sym in (*ancestor_syms, authority_symbol):
            NeedsInput.fail_if((indexed := class_index.class_for(sym)) is None, f'ancestor `{sym}` of `{authority.qualname}` is unresolved in this scan', NeededInput.PROOF)
            mro_classes.append((indexed, indexed.node))
        resolved_base_names = {idx.simple_name for idx, _ in mro_classes} | _BUILTIN_IGNORED_BASES
        for _indexed, cls_node in mro_classes:
            for base in cls_node.bases:
                if not (base_chain := ExpressionReference.decoded(base.value if isinstance(base, ast.Subscript) else base).attribute_chain) or (base_chain[-1] not in resolved_base_names and (not _is_zero_field_mixin_base(snapshot, base_chain[-1], frozenset()))):
                    raise NeedsInput(f'authority `{authority.qualname}` inherits unresolved base `{ast.unparse(base)}`', NeededInput.PROOF)
        fields_required: dict[str, bool] = {}
        fields_nullable: dict[str, bool] = {}
        ordered_fields: list[str] = []
        abstract_methods: set[str] = set()
        for indexed, cls_node in mro_classes:
            for stmt in cls_node.body:
                match stmt:
                    case ast.FunctionDef(name='__post_init__' | '__init__' as method_name) | ast.AsyncFunctionDef(name='__post_init__' | '__init__' as method_name):
                        raise NeedsInput(f'authority `{authority.qualname}` defines `{method_name}` on `{indexed.qualname}`', NeededInput.SOURCE_CHANGE)
                    case ast.FunctionDef(name=method_name, decorator_list=decorators) | ast.AsyncFunctionDef(name=method_name, decorator_list=decorators):
                        is_abstract = any(((dec_chain := ExpressionReference.decoded(dec).attribute_chain) and dec_chain[-1] == 'abstractmethod' for dec in decorators))
                        if is_abstract:
                            abstract_methods.add(method_name)
                        else:
                            abstract_methods.discard(method_name)
                    case ast.Assign(targets=targets):
                        for target in targets:
                            match target:
                                case ast.Name(id=attr_name):
                                    abstract_methods.discard(attr_name)
                    case ast.AnnAssign(target=ast.Name(id=attr_name)):
                        abstract_methods.discard(attr_name)
            if not DataclassPayloadAuthorityTarget.node_is_dataclass(cls_node):
                continue
            for stmt in cls_node.body:
                if not isinstance(stmt, ast.AnnAssign) or not isinstance(stmt.target, ast.Name):
                    continue
                is_classvar, is_initvar = _annotation_is_classvar_or_initvar(stmt.annotation)
                if is_classvar:
                    continue
                NeedsInput.fail_if(is_initvar, f'authority `{authority.qualname}` declares InitVar `{stmt.target.id}`', NeededInput.SOURCE_CHANGE)
                has_default, init_enabled = dataclass_field_properties(stmt)
                name = stmt.target.id
                if not init_enabled:
                    fields_required.pop(name, None)
                    fields_nullable.pop(name, None)
                    continue
                if name not in fields_required:
                    ordered_fields.append(name)
                fields_required[name] = not has_default
                fields_nullable[name] = _annotation_allows_none(stmt.annotation)
        if abstract_methods:
            raise NeedsInput(f'authority `{authority.qualname}` has unimplemented abstract method `{sorted(abstract_methods)[0]}`', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(not fields_required, f'authority `{authority.qualname}` has no init dataclass fields', NeededInput.SOURCE_CHANGE)
        schema = _DataclassAuthoritySchema(required_fields=frozenset((_k for _k, req in fields_required.items() if req)), all_init_fields=frozenset(fields_required), ordered_fields=tuple((_k for _k in ordered_fields if _k in fields_required)), nullable_fields=frozenset((_k for _k, nullable in fields_nullable.items() if nullable)))
        site_proof = _prove_mapping_read_site(snapshot, self.site, allow_conditional_required=False)
        if (extra_keys := ((read_keys := frozenset((ks.key for ks in site_proof.key_specs))) - schema.all_init_fields)):
            raise NeedsInput(f'mapping reads keys {sorted(extra_keys)} not declared on `{authority.qualname}`', NeededInput.SOURCE_CHANGE)
        if not (matching_scopes := tuple((scope_plan for scope_plan in site_proof.scopes if not schema.required_fields - frozenset((ks.key for ks in scope_plan.key_specs))))):
            if not (missing_required := (schema.required_fields - read_keys)):
                missing_required = min((schema.required_fields - frozenset((ks.key for ks in sp.key_specs)) for sp in site_proof.scopes), key=len)
            raise NeedsInput(f'mapping read does not supply required `{authority.qualname}` field(s) {sorted(missing_required)}', NeededInput.SOURCE_CHANGE)
        for scope_plan in matching_scopes:
            for ks in scope_plan.key_specs:
                if ks.is_get and ks.default_repr == 'None' and (ks.key not in schema.nullable_fields):
                    raise NeedsInput(f'mapping read `.get({ks.key!r})` may produce `None` for non-optional `{authority.qualname}.{ks.key}`', NeededInput.PROOF)
        NeedsInput.fail_if(authority.name in site_proof.local_names, f'authority name `{authority.name}` is shadowed locally in `{self.site.function_name}`', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(_name_conflicts_in_module(snapshot, self.site.file_path, authority.file_path, authority.name), f'authority name `{authority.name}` conflicts with an existing binding in `{self.site.file_path}`', NeededInput.SOURCE_CHANGE)
        rationale = self.rationale_text(f'Decode `{self.site.subject_expr}` into `{authority.qualname}` at the boundary in `{self.site.function_name}`.')
        import_edit = _import_edit_for_class(snapshot, self.site.file_path, authority.file_path, authority.name, rationale)
        geometry = SourceTextGeometry(snapshot.sources_by_file_path[self.site.file_path])
        all_insertions: list[SourceInsertion] = []
        all_replacements: list[SourceTextSpanReplacement] = []
        for scope_plan in matching_scopes:
            scope_spec_by_key = {ks.key: ks for ks in scope_plan.key_specs}
            site_insertions, replacements = _build_site_edits(geometry, site_proof.spec, scope_plan, _InlineConstructorBoundaryDecode(authority.name, tuple((scope_spec_by_key[k] for k in schema.ordered_fields if k in scope_spec_by_key)), ''), _DirectReadAccess(), rationale)
            all_insertions.extend(site_insertions)
            all_replacements.extend(replacements)
        edits: list[NominalSourceEdit] = [geometry.nominal_edit(file_path=self.site.file_path, replacements=_coalesce_replacements(all_replacements), rationale=rationale), *all_insertions]
        if import_edit is not None:
            edits.append(import_edit)
        return tuple(edits)

@dataclass(frozen=True)
class SemanticMirrorBuilderOutcome:
    recipe: RefactorRecipe | None
    rejection_reason: str
    rejection_needs: tuple[NeededInput, ...]

class OutcomeBackedSemanticMirrorRecipeBuilder:

    @property
    @abstractmethod
    def _outcome(self) -> SemanticMirrorBuilderOutcome:
        raise NotImplementedError

    def recipe(self) -> RefactorRecipe | None:
        return self._outcome.recipe

    def rejection_reason(self) -> str:
        return self._outcome.rejection_reason

    def rejection_needs(self) -> tuple[NeededInput, ...]:
        return self._outcome.rejection_needs

@dataclass(frozen=True, kw_only=True)
class MappingReadDecodeRecipeBuilder(OutcomeBackedSemanticMirrorRecipeBuilder, MappingSemanticMirrorRecipeBuilder, NominalBoundaryConcept):

    @classmethod
    def for_finding(cls, finding: RefactorFinding, context: CodemodSelectorContext) -> Self | None:
        return None if not finding.relation_context.startswith(f'{PresentationProjectionKind.MAPPING_READ.value} ') else super().for_finding(finding, context)

    @cached_property
    def _outcome(self) -> SemanticMirrorBuilderOutcome:
        if not self.finding.relation_context.startswith(f'{PresentationProjectionKind.MAPPING_READ.value} '):
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='mapping read decode applies only to MAPPING_READ mirror findings', rejection_needs=(NeededInput.PROOF,))
        if (seed := SemanticMirrorRecipeSeedLocations.from_finding(self.finding)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='mapping read decode requires projection and authority locations', rejection_needs=(NeededInput.PROOF,))
        if (import_boundary := SemanticMirrorImportBoundary.from_seed(seed, self)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='mapping read decode requires source-index-resolved files', rejection_needs=(NeededInput.PROOF,))
        if import_boundary.import_would_create_cycle(self):
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='importing the semantic authority for boundary decoding would create a module cycle', rejection_needs=(NeededInput.SOURCE_CHANGE,))
        if (targets := SemanticMirrorOperationTargets.from_finding(self, self.finding)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason='mapping read authority class could not be resolved in the source index', rejection_needs=(NeededInput.PROOF,))
        if (site_spec := MappingReadSiteSpec.from_source_location(seed.projection, targets.projection_path)) is None:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason=f'projection location `{seed.projection.symbol}` is not a function:subject mapping read', rejection_needs=(NeededInput.PROOF,))
        operation = DecodeMappingReadOperation(target=SourceRewriteTarget(file_path=targets.authority.file_path, qualname=targets.authority.qualname), site=site_spec)
        try:
            recipe = RefactorRecipe(recipe_id=f'{self.finding.stable_id}-{operation.operation_key()}', reason=f'Decode raw mapping `{site_spec.subject_expr}` into `{targets.authority.qualname}` at the boundary in `{site_spec.function_name}`.').with_proved_operation(operation, self).with_authority_claim(ast_target_authority_claim_from_target(targets.authority))
        except ValueError as error:
            return SemanticMirrorBuilderOutcome(recipe=None, rejection_reason=str(error), rejection_needs=NeedsInput.needs_of(error) or (NeededInput.PROOF,))
        return SemanticMirrorBuilderOutcome(recipe=recipe, rejection_reason='mapping read decode has an executable boundary-decode recipe', rejection_needs=())
__all__ = ('DecodeMappingReadOperation', 'ExtractUnmodeledRecordOperation', 'MappingReadDecodeRecipeBuilder', 'MappingReadSiteSpec', 'dataclass_field_properties', 'OutcomeBackedSemanticMirrorRecipeBuilder', 'SemanticMirrorBuilderOutcome', 'UnmodeledRecordShapeFindingRecipeSynthesizer')
