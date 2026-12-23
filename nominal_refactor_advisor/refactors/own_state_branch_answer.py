from __future__ import annotations
import ast
import builtins
import copy
import keyword as keyword_module
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from nominal_refactor_advisor.ast_field_decoders import optional_values
from nominal_refactor_advisor.ast_projection import CallKeywords, ExpressionReference
from nominal_refactor_advisor.ast_tools import AstParentIndex, ParsedModule
from nominal_refactor_advisor.audit.family import Family
from nominal_refactor_advisor.class_index import PROPERTY_DECORATORS, ModuleNominalBindingAuthority
from nominal_refactor_advisor.class_symbols import ClassSymbolResolutionAuthority
from nominal_refactor_advisor.codemod_imports import ModuleImportMutation
from nominal_refactor_advisor.codemod_payload import BooleanPayloadValueCodec, RequiredStringPayloadValueCodec, codemod_payload_field
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selection_context import ResolvedClassTarget
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.codemod_statement_source import StatementDeletionSource
from nominal_refactor_advisor.declared_root import DeclaredRoot
from nominal_refactor_advisor.descriptor_algebra import AliasProperty
from nominal_refactor_advisor.expression_span import ReceiverSpan
from nominal_refactor_advisor.foreign_family import FunctionDefinition, ast_within
from nominal_refactor_advisor.installed_source import InstalledModule
from nominal_refactor_advisor.local_dataflow import escaping_local_stores
from nominal_refactor_advisor.module_node_index import ModuleNodeIndex
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.probe_owner import ProbeOwnerResolver, ReceiverType
from nominal_refactor_advisor.refactors.class_creation import installed_class_node
from nominal_refactor_advisor.refactors.class_overlap import obsolete_import_edits
from nominal_refactor_advisor.refactors.constant_subtype_answer import AnswerBranchPushProofABC, AnswerBranchSite, _contains_super_call, _indent_methods, _method_header_text, _parse_answer_test, _render_in_place_override, _statement_full_line_span, _subject_allowed_for_site, find_answer_dispatch_site
from nominal_refactor_advisor.refactors.foreign_absence_branch import PushForeignAbsenceBranchOperation
from nominal_refactor_advisor.refactors.restated_overrides import NamespaceReaders
from nominal_refactor_advisor.refactors.threaded_absence import _module_exports_name, _module_top_level_bound_names
from nominal_refactor_advisor.refactors.type_test_dispatch import CapturedArgument, InstanceDispatchKind, OuterReceiverAlias, ResolvedMethodAnnotations, TypeTestDispatchProof, _analyze_arm_bodies, _class_append_edits, _cross_module_imports_for_body, _forward_unimportable_consumer_globals, _has_future_annotations, _outer_receiver_aliases, _render_method, _rewrite_subject_to_receiver, _strip_cyclic_local_annotations, _upgrade_dispatch_site_to_assigning, require_non_trampoline_dispatch
from nominal_refactor_advisor.relocation_observations import calls_only_pure_builtins, statements_after_docstring, takes_only_receiver

_NON_DATACLASS_BASE_SYMBOLS = frozenset(('builtins.object', 'abc.ABC', 'typing.Generic'))
_NON_FIELD_ANNOTATION_NAMES = ('ClassVar', 'InitVar')
_PROVABLY_NON_NONE_LITERAL_NODES = (ast.Constant, ast.List, ast.Tuple, ast.Set, ast.Dict, ast.JoinedStr)
_UNSET = object()

@dataclass(frozen=True, kw_only=True)
class _FieldDefault(ABC):
    def bind_missing(self, field_name: str, file_path: str, line: int) -> ast.expr | None:
        if self._fn_bind_missing is not None: return self._fn_bind_missing(self, field_name, file_path, line)
        raise NotImplementedError
    _state: tuple[object, ...] = ()
    _fn_bind_missing: object = None
    _fn_render_param: object = None
    def require_factory_compatible(self, record_qualname: str, field_name: str, factory_name: str, record_file_path: str, record_bound_names: frozenset[str]) -> None: pass
    def render_param(self, name: str, ann_src: str) -> str: return self._fn_render_param(self, name, ann_src) if self._fn_render_param is not None else f'{name}: {ann_src}'
    def render_factory_prelude(self, name: str) -> tuple[str, ...]: return ()
    def needs_missing_imports(self) -> bool: return False

def __requiredfielddefault_bind_missing(self, field_name: str, file_path: str, line: int) -> ast.expr | None: raise NeedsInput(f'constructor call at {file_path}:{line} omits required field `{field_name}`', NeededInput.PROOF)
def _RequiredFieldDefault() -> _FieldDefault: return _FieldDefault(_fn_bind_missing=__requiredfielddefault_bind_missing)
def _ExprFieldDefault(expr: ast.expr) -> _FieldDefault: return _FieldDefault(_state=(expr,), _fn_bind_missing=lambda self, field_name, file_path, line: self._state[0], _fn_render_param=lambda self, name, ann_src: f'{name}: {ann_src} = {ast.unparse(self._state[0])}')
@dataclass(frozen=True)
class _FactoryFieldDefault(_FieldDefault):
    factory: ast.expr
    declaring_file_path: str
    def bind_missing(self, field_name: str, file_path: str, line: int) -> ast.expr | None: return None
    def require_factory_compatible(self, record_qualname: str, field_name: str, factory_name: str, record_file_path: str, record_bound_names: frozenset[str]) -> None:
        if self.declaring_file_path == record_file_path: return
        builtin_names = frozenset(vars(builtins))
        if (missing := sorted(n.id for n in ast.walk(self.factory) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id not in record_bound_names and n.id not in builtin_names)):
            raise NeedsInput(f"field `{field_name}` on `{record_qualname}` uses `default_factory` referencing {', '.join(f'`{name}`' for name in missing)} not bound in `{record_file_path}`; cannot synthesize `{factory_name}`", NeededInput.PROOF)
    def render_param(self, name: str, ann_src: str) -> str: return f'{name}: {ann_src} | _MISSING_TYPE = MISSING'
    def render_factory_prelude(self, name: str) -> tuple[str, ...]: return (f'    if isinstance({name}, _MISSING_TYPE):', f'        {name} = {ast.unparse(self.factory)}()')
    def needs_missing_imports(self) -> bool: return True

@dataclass(frozen=True)
class _DataclassFieldSpec:
    name: str
    annotation: ast.expr
    default: _FieldDefault
    kw_only: bool
@dataclass
class _DataclassFieldArgState:
    init_enabled: bool = True
    kw_only: bool = False
    default: _FieldDefault = field(default_factory=_RequiredFieldDefault)

class _DataclassFieldKeywordRule(Family, ABC, root=True, affix='FieldKeyword'):
    @classmethod
    @abstractmethod
    def apply(cls, state: _DataclassFieldArgState, value: ast.expr, declaring_file_path: str) -> None: raise NotImplementedError
    @classmethod
    def apply_keyword(cls, state: _DataclassFieldArgState, name: str, value: ast.expr, declaring_file_path: str) -> None:
        try: rule = cls.decode(name)
        except LookupError: return
        rule.apply(state, value, declaring_file_path)

class _InitFieldKeyword(_DataclassFieldKeywordRule, name='init'):
    @classmethod
    def apply(cls, state: _DataclassFieldArgState, value: ast.expr, declaring_file_path: str) -> None:
        if isinstance(value, ast.Constant) and value.value is False: state.init_enabled = False

class _KwOnlyFieldKeyword(_DataclassFieldKeywordRule, name='kw_only'):
    @classmethod
    def apply(cls, state: _DataclassFieldArgState, value: ast.expr, declaring_file_path: str) -> None:
        if isinstance(value, ast.Constant) and value.value is True: state.kw_only = True

class _DefaultFieldKeyword(_DataclassFieldKeywordRule, name='default'):
    @classmethod
    def apply(cls, state: _DataclassFieldArgState, value: ast.expr, declaring_file_path: str) -> None: state.default = _ExprFieldDefault(value)

class _DefaultFactoryFieldKeyword(_DataclassFieldKeywordRule, name='default_factory'):
    @classmethod
    def apply(cls, state: _DataclassFieldArgState, value: ast.expr, declaring_file_path: str) -> None: state.default = _FactoryFieldDefault(factory=value, declaring_file_path=declaring_file_path)

def _is_none_const(node: ast.AST) -> bool: return isinstance(node, ast.Constant) and node.value is None

def _find_frozen_dataclass_decorator(class_node: ast.ClassDef, bindings_snapshot) -> tuple[ast.Call, bool] | None:
    for dec in class_node.decorator_list:
        if not isinstance(dec, ast.Call) or (parts := ExpressionReference.decoded(ClassSymbolResolutionAuthority.reference_node(dec.func)).attribute_chain) is None or not bindings_snapshot.reference_for(parts).has_bound_name('dataclasses.dataclass'):
            continue
        frozen, kw_only = False, False
        for kw in CallKeywords.of(dec.keywords).named:
            if kw.name == 'frozen' and isinstance(kw.value, ast.Constant) and kw.value.value is True: frozen = True
            elif kw.name == _KwOnlyFieldKeyword.family_name and isinstance(kw.value, ast.Constant) and kw.value.value is True: kw_only = True
        if frozen: return (dec, kw_only)
    return None

def _rewrite_self_fields(node: ast.AST, init_field_names: frozenset[str]) -> ast.AST:
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == 'self' and node.attr in init_field_names:
        return ast.copy_location(ast.Name(id=node.attr, ctx=ast.Load()), node)
    for fname, val in ast.iter_fields(node):
        if isinstance(val, list): setattr(node, fname, [_rewrite_self_fields(x, init_field_names) if isinstance(x, ast.AST) else x for x in val])
        elif isinstance(val, ast.AST): setattr(node, fname, _rewrite_self_fields(val, init_field_names))
    return node

def _swap_names(stmt: ast.stmt, mapping: Mapping[str, str]) -> ast.stmt:
    cloned = copy.deepcopy(stmt)
    for n in ast.walk(cloned):
        if isinstance(n, ast.Name) and (rep := mapping.get(n.id)) is not None: n.id = rep
    return cloned

def _bind_ctor_args(call: ast.Call, fields: Sequence[_DataclassFieldSpec], file_path: str) -> dict[str, ast.expr | None]:
    if any(isinstance(a, ast.Starred) for a in call.args) or CallKeywords.of(call.keywords).splats:
        raise NeedsInput(f'constructor call at {file_path}:{call.lineno} uses `*args` or `**kwargs`; cannot classify statically or forward safely', NeededInput.PROOF)
    pos_fields = [f for f in fields if not f.kw_only]
    bound: dict[str, ast.expr | None] = {}
    for idx, arg in enumerate(call.args):
        NeedsInput.fail_if(idx >= len(pos_fields), f'constructor call at {file_path}:{call.lineno} passes too many positional arguments', NeededInput.PROOF)
        bound[pos_fields[idx].name] = arg
    bound.update({kw.name: kw.value for kw in CallKeywords.of(call.keywords).named})
    for spec in fields:
        if spec.name not in bound: bound[spec.name] = spec.default.bind_missing(spec.name, file_path, call.lineno)
    return bound

def _static_literal(expr: ast.expr) -> object:
    match expr:
        case ast.Constant(value=val): return val
        case ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=int() | float() as val)): return -val
        case ast.Tuple(elts=elts):
            items = [_static_literal(e) for e in elts]
            return tuple(items) if all(i is not _UNSET for i in items) else _UNSET
        case ast.List(elts=elts):
            items = [_static_literal(e) for e in elts]
            return items if all(i is not _UNSET for i in items) else _UNSET
    return _UNSET

def _is_expr_provably_non_none(expr: ast.expr, file_path: str, inferred_types: Mapping[ReceiverSpan, ReceiverType]) -> bool:
    if _is_none_const(expr): return False
    if isinstance(expr, _PROVABLY_NON_NONE_LITERAL_NODES): return True
    return (ans := inferred_types.get(ReceiverSpan.of(file_path, expr))) is not None and ans.is_provably_non_none()

def _eval_predicate_statically(expr: ast.expr, bound: Mapping[str, ast.expr | None], file_path: str, inferred_types: Mapping[ReceiverSpan, ReceiverType]) -> bool | None:
    match expr:
        case ast.Constant(value=val): return bool(val)
        case ast.Name(id=name) if name in bound:
            return None if (arg := bound[name]) is None or (lit := _static_literal(arg)) is _UNSET else bool(lit)
        case ast.UnaryOp(op=ast.Not(), operand=operand):
            return None if (inner := _eval_predicate_statically(operand, bound, file_path, inferred_types)) is None else not inner
        case ast.BoolOp(op=ast.And() | ast.Or() as op, values=values):
            is_and, all_settled = isinstance(op, ast.And), True
            for val in values:
                if (res := _eval_predicate_statically(val, bound, file_path, inferred_types)) is (not is_and): return not is_and
                if res is None: all_settled = False
            return is_and if all_settled else None
        case ast.Compare(left=ast.Name(id=name), ops=[ast.Is() | ast.IsNot() as op], comparators=[ast.Constant(value=None)]) if name in bound:
            if (arg := bound[name]) is None: return None
            is_is = isinstance(op, ast.Is)
            return is_is if _is_none_const(arg) else not is_is if _is_expr_provably_non_none(arg, file_path, inferred_types) else None
        case ast.Compare(left=ast.Name(id=name), ops=[ast.Eq() | ast.NotEq() | ast.Is() | ast.IsNot() as op], comparators=[ast.Constant(value=const)]) if name in bound:
            if (arg := bound[name]) is None or (lit := _static_literal(arg)) is _UNSET: return None
            return bool(lit == const) if isinstance(op, ast.Eq) else bool(lit != const) if isinstance(op, ast.NotEq) else bool(lit is const) if isinstance(op, ast.Is) else bool(lit is not const)
        case ast.Call(func=ast.Name(id='bool'), args=[arg], keywords=[]): return _eval_predicate_statically(arg, bound, file_path, inferred_types)
    return None

def _is_in_annotation_or_type_check(node: ast.AST, parents: AstParentIndex) -> bool:
    child: ast.AST = node
    parent = parents.get(child)
    in_slice = False
    while parent is not None:
        match parent:
            case ast.AnnAssign(annotation=a) | ast.arg(annotation=a) if a is child: return True
            case ast.FunctionDef(returns=r) | ast.AsyncFunctionDef(returns=r) if r is child: return True
            case ast.TypeAlias(value=v) if v is child: return True
            case ast.Call(func=fn, args=[a0, a1]):
                idx = 1 if isinstance(fn, ast.Name) and fn.id in {'isinstance', 'issubclass'} else 0 if (isinstance(fn, ast.Name) and fn.id == 'cast') or (isinstance(fn, ast.Attribute) and fn.attr == 'cast') else -1
                if idx >= 0 and (a0, a1)[idx] is child: return True
            case ast.Subscript(slice=s) if s is child: in_slice = True
            case ast.ClassDef(bases=bases) if in_slice and any(b is child for b in bases): return True
        child = parent
        parent = parents.get(child)
    return False

def _class_attribute_binding_label(node: ast.AST, parents: AstParentIndex) -> str | None:
    match parents.get(node):
        case ast.Assign(targets=[ast.Name(id=attr)], value=v) if v is node: attr_name, stmt = attr, parents.get(node)
        case ast.AnnAssign(target=ast.Name(id=attr), value=v) if v is node: attr_name, stmt = attr, parents.get(node)
        case _: return None
    owner = parents.get(stmt) if stmt is not None else None
    return f'{owner.name}.{attr_name}' if isinstance(owner, ast.ClassDef) else None

def _replace_call_mutates_predicate_fields(call: ast.Call, predicate_fields: frozenset[str]) -> bool:
    return bool((kw := CallKeywords.of(call.keywords)).splats) or any(named.name in predicate_fields for named in kw.named)

def _replace_or_delete_stmt(snapshot: CodemodSourceSnapshot, target: ResolvedClassTarget, stmt: ast.stmt, methods: Sequence[tuple[str, str]], geometry: Callable[[str], SourceTextGeometry], add_span: Callable[[str, int, int, str], None], dropped_by_file: dict[str, list[ast.AST]]) -> None:
    if methods:
        ls, end, indent = _statement_full_line_span(geometry(target.file_path), stmt)
        add_span(target.file_path, ls, end, _indent_methods([r for _n, r in methods], indent))
    else:
        for sr in StatementDeletionSource(source=snapshot.sources_by_file_path[target.file_path], node=target.node, file_path=target.file_path).replacements_for_statements((stmt,)):
            add_span(target.file_path, sr.start_offset, sr.end_offset, sr.replacement_source)
    dropped_by_file.setdefault(target.file_path, []).append(stmt)

@dataclass(frozen=True)
class _DoubleDispatchSecondStage:
    method_name: str
    first_param_name: str
    remaining_args: tuple[CapturedArgument, ...]
    false_body: tuple[ast.stmt, ...]
    true_body: tuple[ast.stmt, ...]
    consumed_test_node: ast.expr

def _fold_second_stage(snapshot: CodemodSourceSnapshot, parsed_source: ParsedModule, member_name: str, receiver: str, raw_body: tuple[ast.stmt, ...], rewritten_body: tuple[ast.stmt, ...], captured_args: tuple[CapturedArgument, ...], method_name: str, base_owner_target: ResolvedClassTarget, record_target: ResolvedClassTarget, base_owner_symbol: str, record_symbol: str, is_async: bool) -> tuple[tuple[ast.stmt, ...], tuple[_DoubleDispatchSecondStage, ...]]:
    is_return_expr = False
    match (raw_body, rewritten_body):
        case [[ast.Return(value=ast.IfExp(test=orig_t))], [ast.Return(value=ast.IfExp(test=rw_t, body=rw_then, orelse=rw_else))]]:
            is_return_expr, orig_test, rw_test = True, orig_t, rw_t
            then_stmts: tuple[ast.stmt, ...] = (ast.Return(value=rw_then),)
            else_stmts: tuple[ast.stmt, ...] = (ast.Return(value=rw_else),)
        case [[ast.If(test=orig_t)], [ast.If(test=rw_t, body=rw_then_list, orelse=rw_else_list)]] if rw_then_list and rw_else_list:
            orig_test, rw_test = orig_t, rw_t
            then_stmts, else_stmts = tuple(rw_then_list), tuple(rw_else_list)
        case _: return (rewritten_body, ())
    orig_parsed, rw_parsed = _parse_answer_test(orig_test, member_name), _parse_answer_test(rw_test, member_name)
    if orig_parsed is None or rw_parsed is None or orig_parsed.tested_value is not True or not isinstance(orig_parsed.subject, ast.Name) or not isinstance(rw_parsed.subject, ast.Name) or (other_name := rw_parsed.subject.id) == receiver or not any(a.param_name == other_name for a in captured_args):
        return (rewritten_body, ())
    if any(isinstance(n, ast.Name) and not isinstance(n.ctx, ast.Load) and n.id in (receiver, other_name) for stmt in (*then_stmts, *else_stmts) for n in ast.walk(stmt)):
        return (rewritten_body, ())
    owner_symbols = ProbeOwnerResolver.of(parsed_source).owner(orig_parsed.subject).resolved(snapshot.declared_receiver_typing).class_symbols()
    if not owner_symbols or not all(sym in (record_symbol, base_owner_symbol) for sym in owner_symbols) or (second_name := f'_{method_name}_other') in base_owner_target.bound_names or second_name in record_target.bound_names:
        return (rewritten_body, ())
    remaining_args = tuple(a for a in captured_args if a.param_name != other_name)
    used_params = {receiver, *(a.param_name for a in remaining_args)}
    first_param = '_first'
    while first_param in used_params: first_param = f'{first_param}_receiver'
    swap_map = {receiver: first_param, other_name: receiver}
    swapped_then = tuple(_swap_names(s, swap_map) for s in then_stmts)
    swapped_else = tuple(_swap_names(s, swap_map) for s in else_stmts)
    true_stmts, false_stmts = (swapped_else, swapped_then) if rw_parsed.negated else (swapped_then, swapped_else)
    stage = _DoubleDispatchSecondStage(method_name=second_name, first_param_name=first_param, remaining_args=remaining_args, false_body=false_stmts, true_body=true_stmts, consumed_test_node=orig_parsed.test_node)
    call = ast.Call(func=ast.Attribute(value=ast.Name(id=other_name, ctx=ast.Load()), attr=second_name, ctx=ast.Load()), args=[ast.Name(id=receiver, ctx=ast.Load()), *(ast.Name(id=a.param_name, ctx=ast.Load()) for a in remaining_args)], keywords=[])
    expr: ast.expr = ast.Await(value=call) if is_async else call
    return ((ast.Return(value=expr) if is_return_expr else ast.Expr(value=expr),), (stage,))

@dataclass(frozen=True, kw_only=True)
class _OwnStateConsumerProof(AnswerBranchPushProofABC):
    false_body: tuple[ast.stmt, ...]
    true_body: tuple[ast.stmt, ...]
    second_stages: tuple[_DoubleDispatchSecondStage, ...] = ()
    in_place_default_body = AliasProperty[tuple[ast.stmt, ...]]('false_body')
    def consumed_attribute_ids(self, member_name: str) -> frozenset[int]:
        return frozenset(id(n) for tn in (*self.branch_site.dispatch.test_nodes, *(s.consumed_test_node for s in self.second_stages)) for n in ast.walk(tn) if isinstance(n, ast.Attribute) and n.attr == member_name)
    def render_methods_and_imports(self, snapshot: CodemodSourceSnapshot, base_owner_target: ResolvedClassTarget, record_target: ResolvedClassTarget, rationale: str) -> tuple[tuple[tuple[str, str], ...], tuple[str, ...], tuple[NominalSourceEdit, ...]]:
        source_geom = SourceTextGeometry(snapshot.sources_by_file_path[self.source_path])
        parsed_source = snapshot.parsed_module_for_source_path(self.source_path)
        if self.in_place_base_method: return ((), (_render_in_place_override(_method_header_text(self.function, source_geom), self.true_body),), ())
        site = self.branch_site.dispatch
        param_names = tuple(a.param_name for a in self.captured_args)
        resolved_anns = ResolvedMethodAnnotations.for_push(snapshot, parsed_source, self.test_line, self.enclosure, self.function, self.outer_receiver_aliases, self.captured_args, (base_owner_target,) if base_owner_target.file_path == record_target.file_path else (base_owner_target, record_target), propagates_function_return_type=site.propagates_function_return_type, is_void_method=site.is_void_method, constant_bool_return=site.returns_constant_bool, rationale=rationale)
        base_methods: list[tuple[str, str]] = [(self.method_name, _render_method(site.kind, self.method_name, param_names, self.false_body, is_async=self.is_async, docstring=self.docstring, param_annotations=resolved_anns.param_map, return_annotation=resolved_anns.return_annotation))]
        subtype_methods: list[str] = [_render_method(site.kind, self.method_name, param_names, self.true_body, is_async=self.is_async, param_annotations=resolved_anns.param_map, return_annotation=resolved_anns.return_annotation)]
        local_excl = frozenset((site.kind.receiver, *param_names))
        imports: list[NominalSourceEdit] = [*resolved_anns.import_edits, *_cross_module_imports_for_body(snapshot, parsed_source, self.test_line, base_owner_target, self.false_body, local_excl, rationale), *_cross_module_imports_for_body(snapshot, parsed_source, self.test_line, record_target, self.true_body, local_excl, rationale)]
        for st in self.second_stages:
            sp = (st.first_param_name, *(a.param_name for a in st.remaining_args))
            sanns = {a.param_name: resolved_anns.param_map[a.param_name] for a in st.remaining_args if a.param_name in resolved_anns.param_map}
            sanns[st.first_param_name] = ast.parse(base_owner_target.qualname, mode='eval').body
            base_methods.append((st.method_name, _render_method(site.kind, st.method_name, sp, st.false_body, is_async=self.is_async, docstring=None, param_annotations=sanns, return_annotation=resolved_anns.return_annotation)))
            subtype_methods.append(_render_method(site.kind, st.method_name, sp, st.true_body, is_async=self.is_async, docstring=None, param_annotations=sanns, return_annotation=resolved_anns.return_annotation))
            sexcl = frozenset((site.kind.receiver, *sp))
            imports.extend(_cross_module_imports_for_body(snapshot, parsed_source, self.test_line, base_owner_target, st.false_body, sexcl, rationale))
            imports.extend(_cross_module_imports_for_body(snapshot, parsed_source, self.test_line, record_target, st.true_body, sexcl, rationale))
        return (tuple(base_methods), tuple(subtype_methods), tuple(imports))

def _resolve_constant_false_ancestor(snapshot: CodemodSourceSnapshot, record_symbol: str, member_name: str) -> tuple[str, ResolvedClassTarget, ast.FunctionDef] | None:
    index = snapshot.overlap_class_index
    classes = index.classes_by_symbol
    declaring = [anc for anc in index.ancestor_symbols(record_symbol) if (idx := classes.get(anc)) is not None and member_name in idx.member_binding_names]
    if not declaring: return None
    NeedsInput.fail_if(len(declaring) > 1, f'multiple ancestors of `{record_symbol}` declare `{member_name}`', NeededInput.PROOF)
    anc_sym = declaring[0]
    anc_idx = classes[anc_sym]
    anc_target = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=anc_idx.file_path, qualname=anc_idx.qualname))
    if (anc_stmt := next((s for s in anc_target.node.body if isinstance(s, ast.FunctionDef) and s.name == member_name), None)) is None:
        raise NeedsInput(f'ancestor `{anc_target.qualname}` declares `{member_name}` as non-method; cannot push onto it', NeededInput.PROOF)
    match statements_after_docstring(anc_stmt.body):
        case [ast.Return(value=ast.Constant(value=False))]: pass
        case _: raise NeedsInput(f'ancestor `{anc_target.qualname}.{member_name}` is not a constant `False` default', NeededInput.PROOF)
    for desc in index.descendant_symbols(anc_sym):
        if desc != record_symbol and (di := classes.get(desc)) is not None and member_name in di.member_binding_names:
            raise NeedsInput(f'sibling `{di.qualname}` also overrides `{member_name}`', NeededInput.PROOF)
    return (anc_sym, anc_target, anc_stmt)

def _prove_consumer(snapshot: CodemodSourceSnapshot, consumer: PushForeignAbsenceBranchOperation, member_name: str, base_owner_symbol: str, base_owner_target: ResolvedClassTarget, record_symbol: str, record_target: ResolvedClassTarget) -> _OwnStateConsumerProof:
    NeedsInput.fail_if(not (method_name := consumer.method_name).isidentifier() or keyword_module.iskeyword(method_name) or (method_name.startswith('__') and method_name.endswith('__')), f'`{method_name}` is not a valid non-dunder method name', NeededInput.OWNER_PICK)
    source_path, enclosure, function = TypeTestDispatchProof.locate_function(snapshot, consumer.target, test_line=consumer.test_line)
    raw_site = NeedsInput.require_some(find_answer_dispatch_site(function, consumer.test_line, member_name, InstanceDispatchKind()), f'branch on `{member_name}` at {source_path}:{consumer.test_line} is not a pushable dispatch shape', NeededInput.SOURCE_CHANGE)
    NeedsInput.fail_if(not _subject_allowed_for_site((site := raw_site.dispatch)), f'branch subject `{ast.unparse(site.subject)}` at {source_path}:{consumer.test_line} is not safely rewritable', NeededInput.SOURCE_CHANGE)
    positional = (*function.args.posonlyargs, *function.args.args)
    in_place = enclosure.class_receiver_symbol(snapshot) == record_symbol and base_owner_symbol == record_symbol and isinstance(site.subject, ast.Name) and site.subject.id == (positional[0].arg if positional else None) and site.is_whole_function and method_name == function.name
    if not in_place and site.checks_local_store_escapes and (rn := site.replaced_ast_nodes()) and (esc := escaping_local_stores(function, rn, (*(a.body for a in site.arms), site.default_body))) and (up := _upgrade_dispatch_site_to_assigning(function, site, esc)) is not None:
        site, raw_site = up, AnswerBranchSite(up, raw_site.arm_values)
    if not in_place:
        for tc in (base_owner_target, record_target): NeedsInput.fail_if(method_name in tc.bound_names, f'`{tc.qualname}` already binds `{method_name}`', NeededInput.OWNER_PICK)
    body_by_val = {val: arm.body for val, arm in zip(raw_site.arm_values, site.arms, strict=True)}
    raw_true, raw_false = body_by_val.get(True, site.default_body), body_by_val.get(False, site.default_body)
    NeedsInput.fail_if(ast.dump(ast.Module(body=list(raw_true), type_ignores=[])) == ast.dump(ast.Module(body=list(raw_false), type_ignores=[])), f'both arms of `{member_name}` at {source_path}:{consumer.test_line} are identical', NeededInput.PROOF)
    outer_aliases: tuple[OuterReceiverAlias, ...] = ()
    second_stages: tuple[_DoubleDispatchSecondStage, ...] = ()
    if in_place:
        NeedsInput.fail_if(_contains_super_call(raw_false) or _contains_super_call(raw_true), f'`{function.name}` calls `super()`, which cannot move onto subtypes automatically', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if(site.render_in_place_default((false_body := raw_false)) is None, f'`{function.name}` branch shape at {source_path}:{consumer.test_line} cannot render in place', NeededInput.SOURCE_CHANGE)
        true_body, captured_args, is_async = raw_true, (), isinstance(function, ast.AsyncFunctionDef)
    else:
        receiver, enc_locals = site.kind.receiver, enclosure.enclosing_local_names()
        outer_aliases = _outer_receiver_aliases(function, site, (raw_false, raw_true), enclosing_locals=enc_locals)
        false_body = _rewrite_subject_to_receiver(raw_false, site.subject, receiver, outer_receiver_aliases=outer_aliases)
        true_body = _rewrite_subject_to_receiver(raw_true, site.subject, receiver, outer_receiver_aliases=outer_aliases)
        captured_args, is_async = _analyze_arm_bodies(function, site, (false_body, true_body), outer_receiver_aliases=outer_aliases, enclosing_locals=enc_locals)
        parsed_source = snapshot.parsed_module_for_source_path(source_path)
        captured_args, fwd = _forward_unimportable_consumer_globals(snapshot, parsed_source, consumer.test_line, function, receiver, enc_locals, captured_args, ((base_owner_target, false_body), (record_target, true_body)), forward_unindexed_module_globals=True)
        if fwd: false_body, true_body = _strip_cyclic_local_annotations(false_body, fwd), _strip_cyclic_local_annotations(true_body, fwd)
        require_non_trampoline_dispatch(base_owner_target.qualname, (false_body, true_body), captured_args, receiver)
        false_body, second_stages = _fold_second_stage(snapshot, parsed_source, member_name, receiver, raw_false, false_body, captured_args, method_name, base_owner_target, record_target, base_owner_symbol, record_symbol, is_async)
        if not second_stages:
            true_body, second_stages = _fold_second_stage(snapshot, parsed_source, member_name, receiver, raw_true, true_body, captured_args, method_name, base_owner_target, record_target, base_owner_symbol, record_symbol, is_async)
        local_excl = frozenset((receiver, *(a.param_name for a in captured_args)))
        probe_rat = f'Push `{member_name}` branch onto `{base_owner_target.qualname}.{method_name}`.'
        _cross_module_imports_for_body(snapshot, parsed_source, consumer.test_line, base_owner_target, false_body, local_excl, probe_rat)
        _cross_module_imports_for_body(snapshot, parsed_source, consumer.test_line, record_target, true_body, local_excl, probe_rat)
    return _OwnStateConsumerProof(source_path=source_path, test_line=consumer.test_line, function=function, enclosure=enclosure, branch_site=raw_site, in_place_base_method=in_place, false_body=false_body, true_body=true_body, captured_args=captured_args, is_async=is_async, method_name=method_name, docstring=consumer.docstring.strip() if consumer.docstring else None, outer_receiver_aliases=outer_aliases, second_stages=second_stages)

@dataclass(frozen=True)
class OwnStateBranchAnswerProof:
    record_symbol: str
    record_target: ResolvedClassTarget
    record_decorator: ast.Call
    fields: tuple[_DataclassFieldSpec, ...]
    member_name: str
    member_stmt: ast.FunctionDef
    is_property: bool
    rewritten_predicate: ast.expr
    base_owner_symbol: str
    base_owner_target: ResolvedClassTarget
    ancestor_decl: tuple[str, ResolvedClassTarget, ast.FunctionDef] | None
    subtype_name: str
    subtype_docstring: str
    factory_name: str
    subtype_ctors: tuple[tuple[str, ast.expr], ...]
    factory_ctors: tuple[tuple[str, ast.expr], ...]
    consumers: tuple[_OwnStateConsumerProof, ...]
    delete_member: bool
    @classmethod
    def proved(cls, snapshot: CodemodSourceSnapshot, target: SourceRewriteTarget, member_name: str, subtype_name: str, subtype_docstring: str, consumers: Sequence[PushForeignAbsenceBranchOperation], *, factory_name: str='classified', delete_if_unread: bool=True) -> OwnStateBranchAnswerProof:
        for label, ident in (('subtype_name', subtype_name), ('factory_name', factory_name)):
            NeedsInput.fail_if(not ident.isidentifier() or keyword_module.iskeyword(ident) or (ident.startswith('__') and ident.endswith('__')), f'`{ident}` is not a valid non-dunder {label}', NeededInput.OWNER_PICK)
        NeedsInput.fail_if(not consumers, f'no branch consumers supplied for `{member_name}`', NeededInput.PROOF)
        record_target = ResolvedClassTarget.from_rewrite_target(snapshot, target)
        record_symbol = record_target.required_symbol(snapshot)
        NeedsInput.fail_if(bool(snapshot.overlap_class_index.descendant_symbols(record_symbol)), f'`{record_target.qualname}` already has subclasses; cannot split directly into one subtype', NeededInput.SOURCE_CHANGE)
        record_module = snapshot.parsed_module_for_source_path(record_target.file_path)
        NeedsInput.fail_if(subtype_name in _module_top_level_bound_names(record_module.module), f'`{subtype_name}` is already bound in {record_target.file_path}', NeededInput.OWNER_PICK)
        verdicts = snapshot.class_overlap_verdicts
        classes = verdicts.class_index.classes_by_symbol
        fields_by_name: dict[str, _DataclassFieldSpec] = {}
        record_decorator: ast.Call | None = None
        for sym in reversed(verdicts.linearized(record_symbol)):
            if sym in _NON_DATACLASS_BASE_SYMBOLS: continue
            if (indexed := classes.get(sym)) is not None:
                ct = ResolvedClassTarget.from_rewrite_target(snapshot, SourceRewriteTarget(file_path=indexed.file_path, qualname=indexed.qualname))
                cls_node, cls_qual, cls_fp, parsed = ct.node, ct.qualname, ct.file_path, snapshot.parsed_module_for_source_path(indexed.file_path)
            else:
                ext = NeedsInput.require_some(verdicts.ancestor(sym), f'ancestor `{sym}` of `{record_symbol}` is outside the scanned repository', NeededInput.PROOF)
                repo_root = DeclaredRoot.enclosing_repo_root(Path(ext.file_path))
                parsed = NeedsInput.require_some(InstalledModule.parsed(ext.module_name, repo_root=repo_root), f'ancestor `{sym}` of `{record_symbol}` is outside the scanned repository', NeededInput.PROOF)
                cls_node, cls_qual, cls_fp = installed_class_node(ext, repo_root=repo_root), ext.qualname, ext.file_path
            b_snap = ModuleNominalBindingAuthority(parsed).snapshot_before(cls_node.lineno)
            for st in ast_within(cls_node.body, FunctionDefinition):
                NeedsInput.fail_if(st.name in ('__init__', '__new__'), f'`{cls_qual}` declares custom `{st.name}`; cannot synthesize subtype factory', NeededInput.PROOF)
            dc_info = _find_frozen_dataclass_decorator(cls_node, b_snap)
            if sym == record_symbol:
                NeedsInput.fail_if(dc_info is None, f'`{cls_qual}` is not a `@dataclass(frozen=True)`', NeededInput.PROOF)
                record_decorator = dc_info[0]
            elif dc_info is None and not cls_node.decorator_list: continue
            class_kw_only, after_kw = dc_info[1] if dc_info is not None else False, False
            for st in cls_node.body:
                if not isinstance(st, ast.AnnAssign) or not isinstance(st.target, ast.Name): continue
                if (term := ExpressionReference.decoded(st.annotation).terminal_name) == 'KW_ONLY': after_kw = True; continue
                if term in _NON_FIELD_ANNOTATION_NAMES: continue
                NeedsInput.fail_if(dc_info is None, f'non-dataclass ancestor `{cls_qual}` declares annotated attribute `{st.target.id}`', NeededInput.PROOF)
                fname, fstate = st.target.id, _DataclassFieldArgState(kw_only=class_kw_only or after_kw)
                if (vals := tuple(optional_values(st))):
                    if isinstance((rv := vals[0]), ast.Call) and (cp := ExpressionReference.decoded(rv.func).attribute_chain) is not None and b_snap.reference_for(cp).has_bound_name('dataclasses.field'):
                        NeedsInput.fail_if(bool(CallKeywords.of(rv.keywords).splats or rv.args), f'field `{fname}` on `{cls_qual}` uses complex `field(...)` arguments', NeededInput.PROOF)
                        for kw in CallKeywords.of(rv.keywords).named: _DataclassFieldKeywordRule.apply_keyword(fstate, kw.name, kw.value, cls_fp)
                    else: fstate.default = _ExprFieldDefault(rv)
                if not fstate.init_enabled: fields_by_name.pop(fname, None); continue
                fields_by_name[fname] = _DataclassFieldSpec(name=fname, annotation=st.annotation, default=fstate.default, kw_only=fstate.kw_only)
        NeedsInput.fail_if(record_decorator is None, f'`{record_symbol}` is not a `@dataclass(frozen=True)`', NeededInput.PROOF)
        fields = (*[f for f in fields_by_name.values() if not f.kw_only], *[f for f in fields_by_name.values() if f.kw_only])
        member_stmt = next((s for s in record_target.node.body if isinstance(s, ast.FunctionDef) and s.name == member_name), None)
        NeedsInput.fail_if(member_stmt is None or not takes_only_receiver(member_stmt), f'`{record_target.qualname}` declares no zero-argument `{member_name}` method/property', NeededInput.PROOF)
        bindings = ModuleNominalBindingAuthority(record_module).snapshot_before(record_target.node.lineno)
        match statements_after_docstring(member_stmt.body):
            case [ast.Return(value=ast.expr() as pred_expr)] if calls_only_pure_builtins(pred_expr, bindings): pass
            case _: raise NeedsInput(f'`{record_target.qualname}.{member_name}` is not a single pure boolean return expression', NeededInput.PROOF)
        is_property = bindings.decorated_by(member_stmt, PROPERTY_DECORATORS)
        init_field_names = frozenset(s.name for s in fields)
        rewritten_pred = _rewrite_self_fields(copy.deepcopy(pred_expr), init_field_names)
        assert isinstance(rewritten_pred, ast.expr)
        ast.fix_missing_locations(rewritten_pred)
        for n in ast.walk(rewritten_pred): NeedsInput.fail_if(isinstance(n, ast.Name) and n.id == 'self', f'`{record_target.qualname}.{member_name}` reads non-init attribute or method off `self`', NeededInput.PROOF)
        ancestor_decl = _resolve_constant_false_ancestor(snapshot, record_symbol, member_name)
        base_owner_symbol = ancestor_decl[0] if ancestor_decl is not None else record_symbol
        base_owner_target = ancestor_decl[1] if ancestor_decl is not None else record_target
        NeedsInput.fail_if(_module_exports_name(record_module.module, record_target.qualname), f'`{record_target.qualname}` is listed in `__all__`; construction sites are not closed', NeededInput.PROOF)
        pred_fields = frozenset(n.id for n in ast.walk(rewritten_pred) if isinstance(n, ast.Name) and n.id in init_field_names)
        raw_ctors: list[tuple[str, ast.Call, dict[str, ast.expr | None]]] = []
        rec_auth = ModuleNominalBindingAuthority(record_module)
        for fn in ast_within(record_target.node.body, FunctionDefinition):
            is_cm = any((isinstance(d, ast.Name) and d.id == 'classmethod') or (isinstance(d, ast.Attribute) and d.attr == 'classmethod') for d in fn.decorator_list)
            pos = (*fn.args.posonlyargs, *fn.args.args)
            first_name = pos[0].arg if pos else None
            for n in (sub for bs in fn.body for sub in ast.walk(bs) if isinstance(sub, ast.Call)):
                if (cp := ExpressionReference.decoded(n.func).attribute_chain) is not None and rec_auth.snapshot_before(n.lineno).reference_for(cp).has_bound_name('dataclasses.replace') and _replace_call_mutates_predicate_fields(n, pred_fields):
                    raise NeedsInput(f'{record_target.file_path}:{n.lineno} calls `dataclasses.replace` on predicate field(s) inside `{record_target.qualname}`', NeededInput.PROOF)
                if is_cm and first_name is not None and isinstance(n.func, ast.Name) and n.func.id == first_name:
                    raw_ctors.append((record_target.file_path, n, _bind_ctor_args(n, fields, record_target.file_path)))
        short_name = record_target.qualname.rsplit('.', 1)[-1]
        pending_replace: list[tuple[str, ast.Call, ReceiverSpan]] = []
        mod_proof = snapshot.module_binding_proof
        for mod in snapshot.parsed_modules:
            has_rec, has_rep = short_name in mod.source, 'replace' in mod.source
            if not has_rec and not has_rep: continue
            ni = mod.fact(ModuleNodeIndex)
            if has_rep:
                mb: ModuleNominalBindingAuthority | None = None
                for call in ni.calls:
                    if not call.args or not _replace_call_mutates_predicate_fields(call, pred_fields) or (cp := ExpressionReference.decoded(call.func).attribute_chain) is None: continue
                    mb = mb or ModuleNominalBindingAuthority(mod)
                    if mb.snapshot_before(call.lineno).reference_for(cp).has_bound_name('dataclasses.replace'):
                        pending_replace.append((mod.file_path, call, ReceiverSpan.of(mod.file_path, call.args[0])))
            if not has_rec: continue
            for n in (*(x for x in ni.names_by_id.get(short_name, ()) if isinstance(x.ctx, ast.Load)), *ni.attributes_by_attr.get(short_name, ())):
                if _is_in_annotation_or_type_check(n, ni.parents) or (w := mod_proof.reference_or_builtin_witness_at(mod, n, line=n.lineno)) is None or w.qualified_name != record_symbol: continue
                if isinstance((parent := ni.parents.get(n)), ast.Call) and parent.func is n:
                    raw_ctors.append((mod.file_path, parent, _bind_ctor_args(parent, fields, mod.file_path))); continue
                if isinstance(parent, ast.Attribute) and parent.value is n:
                    NeedsInput.fail_if(parent.attr == '__new__', f'{mod.file_path}:{n.lineno} accesses `{record_target.qualname}.__new__`', NeededInput.PROOF); continue
                if (bl := _class_attribute_binding_label(n, ni.parents)) is not None:
                    raise NeedsInput(f'{mod.file_path}:{n.lineno} binds `{record_target.qualname}` on `{bl}`; construction sites are not closed — bind a consumer-owned `{record_target.qualname}` subtype on `{bl}` (and any matching generic base/accumulator type) and move the consumer policy onto that subtype', NeededInput.PROOF)
                raise NeedsInput(f'{mod.file_path}:{n.lineno} references `{record_target.qualname}` as a value; construction sites are not closed', NeededInput.PROOF)
        if pending_replace:
            rep_types = snapshot.type_checker.receiver_types(tuple(dict.fromkeys(s for _, _, s in pending_replace)))
            for fp, call, span in pending_replace:
                if (ans := rep_types.get(span)) is not None and ans.reaches_method_owner(frozenset((record_symbol,)), file_path=fp, line=call.lineno, method_name='__replace__'):
                    raise NeedsInput(f'{fp}:{call.lineno} calls `dataclasses.replace` on predicate field(s) of `{record_target.qualname}`', NeededInput.PROOF)
        NeedsInput.fail_if(not raw_ctors, f'`{record_target.qualname}` has no scanned construction sites; cannot prove construction is closed', NeededInput.PROOF)
        none_params = frozenset(n.left.id for n in ast.walk(rewritten_pred) if isinstance(n, ast.Compare) and isinstance(n.left, ast.Name) and len(n.ops) == 1 and isinstance(n.ops[0], (ast.Is, ast.IsNot)) and len(n.comparators) == 1 and _is_none_const(n.comparators[0]))
        pending_spans = [ReceiverSpan.of(fp, arg) for fp, _, bnd in raw_ctors for pn in none_params if (arg := bnd.get(pn)) is not None and not _is_none_const(arg) and not isinstance(arg, _PROVABLY_NON_NONE_LITERAL_NODES)]
        inferred = snapshot.type_checker.receiver_types(tuple(dict.fromkeys(pending_spans))) if pending_spans else {}
        subtype_ctors: list[tuple[str, ast.expr]] = []
        factory_ctors: list[tuple[str, ast.expr]] = []
        for fp, call, bnd in raw_ctors:
            if (res := _eval_predicate_statically(rewritten_pred, bnd, fp, inferred)) is True: subtype_ctors.append((fp, call.func))
            elif res is None: factory_ctors.append((fp, call.func))
        if factory_ctors:
            NeedsInput.fail_if(factory_name in record_target.bound_names, f'`{record_target.qualname}` already binds `{factory_name}`', NeededInput.OWNER_PICK)
            rec_bound = _module_top_level_bound_names(record_module.module)
            for spec in fields: spec.default.require_factory_compatible(record_target.qualname, spec.name, factory_name, record_target.file_path, rec_bound)
        ig = snapshot.module_import_graph
        for fp, _ in subtype_ctors:
            if fp == record_target.file_path: continue
            NeedsInput.fail_if(subtype_name in _module_top_level_bound_names(snapshot.parsed_module_for_source_path(fp).module), f'`{subtype_name}` is already bound in caller {fp}', NeededInput.OWNER_PICK)
            try: ig.required_import_source(importing_file_path=fp, imported_file_path=record_target.file_path, imported_name=subtype_name)
            except ValueError as err: raise NeedsInput(str(err), NeededInput.SOURCE_CHANGE) from err
        proved_consumers: list[_OwnStateConsumerProof] = []
        seen_names: set[str] = set()
        for consumer in consumers:
            NeedsInput.fail_if(consumer.method_name in seen_names, f'duplicate method name `{consumer.method_name}` for consumers of `{record_target.qualname}.{member_name}`', NeededInput.OWNER_PICK)
            seen_names.add(consumer.method_name)
            proved_consumers.append(_prove_consumer(snapshot, consumer, member_name, base_owner_symbol, base_owner_target, record_symbol, record_target))
        spans_by_file: dict[str, list[tuple[int, int, str]]] = {}
        for pc in proved_consumers:
            rs, re_ = pc.branch_site.dispatch.replaced_offsets(SourceTextGeometry(snapshot.sources_by_file_path[pc.source_path]))
            for ps, pe, pn in spans_by_file.get(pc.source_path, ()):
                NeedsInput.fail_if(rs < pe and ps < re_, f'consumers `{pn}` and `{pc.method_name}` of `{record_target.qualname}.{member_name}` overlap the same source span in {pc.source_path}', NeededInput.SOURCE_CHANGE)
            spans_by_file.setdefault(pc.source_path, []).append((rs, re_, pc.method_name))
        check_syms = (record_symbol, ancestor_decl[0]) if ancestor_decl is not None else (record_symbol,)
        return cls(record_symbol=record_symbol, record_target=record_target, record_decorator=record_decorator, fields=fields, member_name=member_name, member_stmt=member_stmt, is_property=is_property, rewritten_predicate=rewritten_pred, base_owner_symbol=base_owner_symbol, base_owner_target=base_owner_target, ancestor_decl=ancestor_decl, subtype_name=subtype_name, subtype_docstring=subtype_docstring, factory_name=factory_name, subtype_ctors=tuple(subtype_ctors), factory_ctors=tuple(factory_ctors), consumers=tuple(proved_consumers), delete_member=delete_if_unread and _can_delete_own_state_member(snapshot, check_syms, member_name, frozenset().union(*(c.consumed_attribute_ids(member_name) for c in proved_consumers))))
    def rationale(self) -> str:
        return f"Splits `{self.record_target.qualname}` via `{self.subtype_name}`, pushes `{self.member_name}` branch(es) onto {', '.join(f'`{c.method_name}`' for c in self.consumers)}, and {('deletes' if self.delete_member else 'constantizes')} `{self.member_name}`."
    def _render_factory_method(self, future_ann: bool) -> str:
        pos, kw, fwd, prelude = ['cls'], [], [], []
        for spec in self.fields:
            (kw if spec.kw_only else pos).append(spec.default.render_param(spec.name, ast.unparse(spec.annotation)))
            prelude.extend(spec.default.render_factory_prelude(spec.name))
            fwd.append(f'{spec.name}={spec.name}')
        sig = ', '.join((*pos, '*', *kw)) if kw else ', '.join(pos)
        ret = self.record_target.qualname if future_ann else repr(self.record_target.qualname)
        pre = '\n'.join(prelude) + '\n' if prelude else ''
        return f"@classmethod\ndef {self.factory_name}({sig}) -> {ret}:\n{pre}    return (\n        {self.subtype_name}({', '.join(fwd)})\n        if {ast.unparse(self.rewritten_predicate)}\n        else cls({', '.join(fwd)})\n    )"
    def edits(self, snapshot: CodemodSourceSnapshot, rationale: str) -> tuple[NominalSourceEdit, ...]:
        geoms: dict[str, SourceTextGeometry] = {}
        reps_by_file: dict[str, list[SourceTextSpanReplacement]] = {}
        def geom(fp: str) -> SourceTextGeometry: return geoms.setdefault(fp, SourceTextGeometry(snapshot.sources_by_file_path[fp]))
        def add_span(fp: str, s: int, e: int, txt: str) -> None: reps_by_file.setdefault(fp, []).append(SourceTextSpanReplacement.from_offsets(start_offset=s, end_offset=e, replacement_source=txt))
        extra_edits: list[NominalSourceEdit] = []
        base_methods: list[tuple[str, str]] = []
        sub_methods: list[str] = []
        for consumer in self.consumers:
            s, e, rep = consumer.consumer_replacement(geom(consumer.source_path))
            add_span(consumer.source_path, s, e, rep)
            bm, sm, imps = consumer.render_methods_and_imports(snapshot, self.base_owner_target, self.record_target, rationale)
            base_methods.extend(bm); sub_methods.extend(sm); extra_edits.extend(imps)
        if not self.delete_member: sub_methods.insert(0, f'@property\ndef {self.member_name}(self) -> bool:\n    return True' if self.is_property else f'def {self.member_name}(self) -> bool:\n    return True')
        ig, imported_files = snapshot.module_import_graph, set()
        for fp, callee in self.subtype_ctors:
            s, e = geom(fp).required_node_offsets(callee)
            add_span(fp, s, e, self.subtype_name)
            if fp != self.record_target.file_path and fp not in imported_files:
                imported_files.add(fp)
                extra_edits.append(ModuleImportMutation.from_source(file_path=fp, import_source=ig.required_import_source(importing_file_path=fp, imported_file_path=self.record_target.file_path, imported_name=self.subtype_name), rationale=rationale))
        for fp, callee in self.factory_ctors:
            g = geom(fp)
            s, e = g.required_node_offsets(callee)
            add_span(fp, s, e, f'{g.source[s:e]}.{self.factory_name}')
        rec_mod = snapshot.parsed_module_for_source_path(self.record_target.file_path)
        rec_methods: list[tuple[str, str]] = []
        if self.factory_ctors:
            rec_methods.append((self.factory_name, self._render_factory_method(_has_future_annotations(rec_mod.module))))
            if any(spec.default.needs_missing_imports() for spec in self.fields):
                rec_bound = _module_top_level_bound_names(rec_mod.module)
                if (needed_dc := tuple(n for n in ('MISSING', '_MISSING_TYPE') if n not in rec_bound)):
                    extra_edits.append(ModuleImportMutation.from_source(file_path=self.record_target.file_path, import_source=f"from dataclasses import {', '.join(needed_dc)}", rationale=rationale))
        if self.base_owner_symbol == self.record_symbol:
            rec_methods.extend(base_methods); anc_methods: list[tuple[str, str]] = []
        else: anc_methods = list(base_methods)
        dropped: dict[str, list[ast.AST]] = {}
        rem_rec, rem_anc = tuple(rec_methods), tuple(anc_methods)
        if self.delete_member:
            _replace_or_delete_stmt(snapshot, self.record_target, self.member_stmt, rem_rec, geom, add_span, dropped)
            rem_rec = ()
            if self.ancestor_decl is not None:
                _replace_or_delete_stmt(snapshot, self.ancestor_decl[1], self.ancestor_decl[2], rem_anc, geom, add_span, dropped)
                rem_anc = ()
        elif self.ancestor_decl is not None:
            _replace_or_delete_stmt(snapshot, self.record_target, self.member_stmt, rem_rec, geom, add_span, dropped)
            rem_rec = ()
        else:
            rg = geom(self.record_target.file_path)
            bs = statements_after_docstring(self.member_stmt.body)
            add_span(self.record_target.file_path, rg.required_node_offsets(bs[0])[0], rg.required_node_offsets(bs[-1])[1], 'return False')
        rec_geom = geom(self.record_target.file_path)
        _, rec_end = rec_geom.required_node_offsets(self.record_target.node)
        nl_after = rec_geom.source.find('\n', rec_end)
        ins_off = nl_after + 1 if nl_after != -1 else len(rec_geom.source)
        dec_s, dec_e = rec_geom.required_node_offsets(self.record_decorator)
        lines = ['', '', f'@{rec_geom.source[dec_s:dec_e]}', f'class {self.subtype_name}({self.record_target.qualname}):', f'    """{self.subtype_docstring}"""']
        for rendered in sub_methods:
            lines.append('')
            lines.extend(f'    {line}' if line else '' for line in rendered.splitlines())
        sub_block = '\n'.join(lines) + '\n'
        if rem_rec:
            rec_s, _ = rec_geom.required_node_offsets(self.record_target.node)
            rec_ind = rec_geom.source[rec_geom.source.rfind('\n', 0, rec_s) + 1:rec_s]
            add_span(self.record_target.file_path, ins_off, ins_off, ('\n' + _indent_methods([r for _n, r in rem_rec], f"{rec_ind if rec_ind.isspace() else ''}    ") + '\n') + sub_block)
        else: add_span(self.record_target.file_path, ins_off, ins_off, sub_block)
        for mname, rendered in rem_anc:
            extra_edits.extend(_class_append_edits(self.base_owner_target.file_path, geom(self.base_owner_target.file_path), self.base_owner_target.node, rendered, member_names=(mname,), rationale=rationale))
        for fp, drp in dropped.items(): extra_edits.extend(obsolete_import_edits(snapshot, fp, tuple(drp), rationale))
        return (*tuple(geom(fp).nominal_edit(file_path=fp, replacements=tuple(sorted(reps, key=lambda r: (r.start_offset, r.end_offset))), rationale=rationale) for fp, reps in reps_by_file.items()), *extra_edits)

def _can_delete_own_state_member(snapshot: CodemodSourceSnapshot, symbols: tuple[str, ...], member_name: str, consumed_ids: frozenset[int]) -> bool:
    for parsed in snapshot.parsed_modules:
        if member_name in parsed.source and any(id(n) not in consumed_ids for n in parsed.fact(ModuleNodeIndex).attributes_by_attr.get(member_name, ())): return False
    classes = snapshot.overlap_class_index.classes_by_symbol
    for sym in symbols:
        try: NamespaceReaders(snapshot).require_unread(classes[sym], frozenset((member_name,)))
        except ValueError: return False
    return True

@dataclass(frozen=True, kw_only=True)
class OwnStateBranchAnswerOperation(RepositorySourceReprovedOperation):
    member_name: str
    subtype_name: str
    subtype_docstring: str
    consumers: tuple[PushForeignAbsenceBranchOperation, ...]
    factory_name: str = codemod_payload_field(RequiredStringPayloadValueCodec(), default='classified')
    delete_if_unread: bool = codemod_payload_field(BooleanPayloadValueCodec(), default=True)
    def __post_init__(self) -> None:
        for label, val in (('member_name', self.member_name), ('subtype_name', self.subtype_name), ('factory_name', self.factory_name)):
            if not val.isidentifier() or keyword_module.iskeyword(val): raise ValueError(f'{label} must be a Python identifier')
        if not self.consumers: raise ValueError('consumers must be non-empty')
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        proof = OwnStateBranchAnswerProof.proved(snapshot, self.target, self.member_name, self.subtype_name, self.subtype_docstring, self.consumers, factory_name=self.factory_name, delete_if_unread=self.delete_if_unread)
        return proof.edits(snapshot, self.rationale_text(proof.rationale()))

__all__ = ('OwnStateBranchAnswerFindingRecipeSynthesizer', 'OwnStateBranchAnswerOperation', 'OwnStateBranchAnswerProof')
