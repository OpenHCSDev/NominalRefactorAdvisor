from __future__ import annotations
import ast
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, FindingRecipeEvaluation
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, _ancestor_init_subclass_is_non_enumerating, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _declared_member_names, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _TopLevelBindingsCollector, init_subclass_is_validation_only
from nominal_refactor_advisor.refactors.collapse_protocol import _decorator_leaf_name, _has_dataclass_decorator
from nominal_refactor_advisor.refactors.finding_recipes import PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer
from nominal_refactor_advisor.refactors.horizontal_collapse import CollapseHollowSubclassesOperation, _NON_ENUM_DECLARED_FAMILY_APIS, _active_targets_in_module, _coalesce_line_span_edits, _collect_enum_compat_df_apis, _extra_imports_for_expr_sources, _find_declared_family_usage_hit, _module_calls_subclasses_on_names, _node_accesses_subclasses_dunder, _normalize_type_expr, _prune_all_exports_edits, _prune_dropped_imports_and_add_canonical, _source_segment_single_line, _TextSpanEdit
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.semantic_match import as_ast, name_id

_ENUM_BASE_NAMES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})
_EXCEPTION_BASE_NAMES: frozenset[str] = frozenset({'Exception', 'BaseException'})
_DECLARED_FAMILY_BASE_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
_NON_DECLARED_FAMILY_REGISTERING_BASES: frozenset[str] = _REGISTERING_FAMILY_BASE_NAMES - _DECLARED_FAMILY_BASE_NAMES
_REGISTRY_CLASS_KEYWORDS: frozenset[str] = frozenset({'registry_key', 'registry_config', 'declared_name'})
_STANDARD_METACLASS_NAMES: frozenset[str] = frozenset({'ABCMeta', 'type'})
_REGISTRATION_MEMBER_NAMES: frozenset[str] = frozenset({'__registry_config__', '__registry_key__', '__registry_family__', '__registry__'})
_CAMEL_SPLIT_RE = re.compile('(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_INDENT = '    '

def _upper_snake(name: str) -> str:
    return 'MEMBER' if not (cleaned := name.lstrip('_')) else _CAMEL_SPLIT_RE.sub('_', cleaned).replace('__', '_').upper()

def _is_pure_constant_expr(node: ast.expr) -> bool:
    allowed_sets: set[int] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'frozenset' and not sub.keywords and len(sub.args) <= 1:
            if sub.args and isinstance(sub.args[0], (ast.Set, ast.Tuple)):
                allowed_sets.add(id(sub.args[0]))
            continue
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr, ast.List, ast.Dict, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.Lambda)): return False
        if isinstance(sub, ast.Set) and id(sub) not in allowed_sets: return False
        if isinstance(sub, ast.Call):
            if not (isinstance(sub.func, ast.Name) and sub.func.id == 'frozenset' and not sub.keywords and len(sub.args) <= 1 and (not sub.args or id(sub.args[0]) in allowed_sets)):
                return False
        if isinstance(sub, ast.Name) and sub.id in ('self', 'cls'): return False
    return True

@dataclass(frozen=True, slots=True)
class TrivialReturnMethodDecl:
    name: str
    kind: str  # 'property' | 'method' | 'classmethod' | 'staticmethod'
    param_names: tuple[str, ...]
    kwonly_names: tuple[str, ...]
    has_vararg: bool
    has_kwarg: bool
    sig_params_src: str
    call_args_src: str
    lambda_params_src: str
    return_type_src: str
    normalized_return_type: str
    return_expr_src: str
    return_expr_node: ast.expr
    is_constant_value: bool
    is_void_expr: bool = False
    uses_recv: bool = False
    recv_name: str = ''
    def sig_shape(self) -> tuple[str, int, tuple[str, ...], bool, bool, bool]:
        return (self.kind, len(self.param_names), self.kwonly_names, self.has_vararg, self.has_kwarg, self.is_void_expr)

def _format_func_params(node: ast.FunctionDef, source: str, *, kind: str, uses_recv: bool) -> tuple[str, str, str, tuple[str, ...], tuple[str, ...], bool, bool] | None:
    args = node.args
    if args.posonlyargs: return None
    recv = '' if kind == 'staticmethod' else args.args[0].arg
    extra_args = args.args if kind == 'staticmethod' else args.args[1:]
    extra_names = tuple(a.arg for a in extra_args)
    kwonly_names = tuple(a.arg for a in args.kwonlyargs)
    has_vararg = args.vararg is not None
    has_kwarg = args.kwarg is not None
    n_pos = len(extra_args)
    n_def = len(args.defaults)
    def_start = n_pos - n_def
    sig_parts: list[str] = []
    lam_parts: list[str] = [recv] if uses_recv and recv else []
    call_parts: list[str] = ['self'] if uses_recv and recv else []
    for idx, a in enumerate(extra_args):
        ann_s = _source_segment_single_line(source, a.annotation) if a.annotation is not None else ''
        if '\n' in ann_s: ann_s = ''
        has_d = idx >= def_start
        def_s = ast.unparse(args.defaults[idx - def_start]) if has_d else ''
        if has_d and '\n' in def_s: return None
        sig_parts.append(f'{a.arg}: {ann_s} = {def_s}' if ann_s and has_d else f'{a.arg}: {ann_s}' if ann_s else f'{a.arg}={def_s}' if has_d else a.arg)
        lam_parts.append(f'{a.arg}={def_s}' if has_d else a.arg)
        call_parts.append(a.arg)
    if args.vararg is not None:
        vann = _source_segment_single_line(source, args.vararg.annotation) if args.vararg.annotation is not None else ''
        sig_parts.append(f'*{args.vararg.arg}: {vann}' if vann and '\n' not in vann else f'*{args.vararg.arg}')
        lam_parts.append(f'*{args.vararg.arg}')
        call_parts.append(f'*{args.vararg.arg}')
    elif args.kwonlyargs:
        sig_parts.append('*')
        lam_parts.append('*')
    for a, kd in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        ann_s = _source_segment_single_line(source, a.annotation) if a.annotation is not None else ''
        if '\n' in ann_s: ann_s = ''
        def_s = ast.unparse(kd) if kd is not None else ''
        if kd is not None and '\n' in def_s: return None
        sig_parts.append(f'{a.arg}: {ann_s} = {def_s}' if ann_s and kd is not None else f'{a.arg}: {ann_s}' if ann_s else f'{a.arg}={def_s}' if kd is not None else a.arg)
        lam_parts.append(f'{a.arg}={def_s}' if kd is not None else a.arg)
        call_parts.append(f'{a.arg}={a.arg}')
    if args.kwarg is not None:
        kann = _source_segment_single_line(source, args.kwarg.annotation) if args.kwarg.annotation is not None else ''
        sig_parts.append(f'**{args.kwarg.arg}: {kann}' if kann and '\n' not in kann else f'**{args.kwarg.arg}')
        lam_parts.append(f'**{args.kwarg.arg}')
        call_parts.append(f'**{args.kwarg.arg}')
    return (', '.join(sig_parts), ', '.join(lam_parts), ', '.join(call_parts), extra_names, kwonly_names, has_vararg, has_kwarg)

def merge_base_method_signature(base_fn: ast.FunctionDef, decl: TrivialReturnMethodDecl, base_src: str, *, force_uses_recv: bool) -> TrivialReturnMethodDecl:
    fmt = _format_func_params(base_fn, base_src, kind=decl.kind, uses_recv=force_uses_recv)
    if fmt is None: return decl
    sig_params, _, call_args, extra_names, kwonly_names, has_vararg, has_kwarg = fmt
    if (len(extra_names), kwonly_names, has_vararg, has_kwarg) != (len(decl.param_names), decl.kwonly_names, decl.has_vararg, decl.has_kwarg):
        return decl
    ret_ann_src = _source_segment_single_line(base_src, base_fn.returns) if base_fn.returns is not None else decl.return_type_src
    if '\n' in ret_ann_src: ret_ann_src = decl.return_type_src
    return replace(decl, param_names=extra_names, sig_params_src=sig_params, call_args_src=call_args, return_type_src=ret_ann_src, uses_recv=force_uses_recv)

def extract_trivial_return_method_decl(node: ast.FunctionDef, source: str) -> TrivialReturnMethodDecl | None:
    if node.name.startswith('__') and node.name.endswith('__'): return None
    args = node.args
    if args.posonlyargs: return None
    kind = 'method'
    eff_decs = [d for d in node.decorator_list if _decorator_leaf_name(d) != 'override']
    if eff_decs:
        if len(eff_decs) != 1: return None
        dec_leaf = _decorator_leaf_name(eff_decs[0])
        if dec_leaf not in ('property', 'classmethod', 'staticmethod'): return None
        kind = dec_leaf
    if kind == 'property' and (len(args.args) != 1 or args.kwonlyargs or args.vararg or args.kwarg or args.defaults): return None
    if kind in ('method', 'classmethod') and len(args.args) < 1: return None
    body = list(node.body)
    if len(body) == 2 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str): body = [body[1]]
    if len(body) != 1: return None
    is_void = False
    if isinstance(body[0], ast.Return):
        ret_node = body[0].value if body[0].value is not None else ast.Constant(value=None)
    elif isinstance(body[0], ast.Expr) and not (isinstance(body[0].value, ast.Constant) and (body[0].value.value is Ellipsis or isinstance(body[0].value.value, str))):
        ret_node = body[0].value
        is_void = True
    else:
        return None
    if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await)) for n in ast.walk(ret_node)): return None
    if any(isinstance(n, ast.Call) and name_id(n.func) == 'super' for n in ast.walk(ret_node)): return None
    raw_seg = _source_segment_single_line(source, ret_node)
    ret_expr_src = raw_seg if raw_seg and '\n' not in raw_seg else ast.unparse(ret_node)
    if not ret_expr_src or '\n' in ret_expr_src: return None
    if isinstance(ret_node, ast.NamedExpr): ret_expr_src = f'({ret_expr_src})'
    recv = '' if kind == 'staticmethod' else args.args[0].arg
    uses_recv = bool(recv) and any(isinstance(n, ast.Name) and n.id == recv for n in ast.walk(ret_node))
    if (fmt := _format_func_params(node, source, kind=kind, uses_recv=uses_recv)) is None: return None
    sig_params_src, lambda_params_src, call_args_src, extra_names, kwonly_names, has_vararg, has_kwarg = fmt
    is_const = not is_void and not extra_names and not kwonly_names and not has_vararg and not has_kwarg and not uses_recv and _is_pure_constant_expr(ret_node)
    ret_ann_src = _source_segment_single_line(source, node.returns) if node.returns is not None else ''
    if '\n' in ret_ann_src: ret_ann_src = ''
    norm_ret = _normalize_type_expr(node.returns) if node.returns is not None and ret_ann_src else ''
    return TrivialReturnMethodDecl(name=node.name, kind=kind, param_names=extra_names, kwonly_names=kwonly_names, has_vararg=has_vararg, has_kwarg=has_kwarg, sig_params_src=sig_params_src, call_args_src=call_args_src, lambda_params_src=lambda_params_src, return_type_src=ret_ann_src, normalized_return_type=norm_ret, return_expr_src=ret_expr_src, return_expr_node=ret_node, is_constant_value=is_const, is_void_expr=is_void, uses_recv=uses_recv, recv_name=recv)

def _class_deletion_end_line(source_lines: Sequence[str], start_line: int, end_line: int) -> int:
    end = end_line
    total = len(source_lines)
    while end < total and not source_lines[end].strip():
        end += 1
    if end > end_line and start_line > 1 and source_lines[start_line - 2].strip() and end < total:
        end -= 1
    return end

def _is_zero_field_dataclass_leaf(cls_node: ast.ClassDef, body: _ClassBodyAttrs) -> bool:
    if not cls_node.decorator_list: return False
    if not all(_decorator_leaf_name(d) == 'dataclass' for d in cls_node.decorator_list): return False
    for stmt in cls_node.body:
        if isinstance(stmt, ast.AnnAssign):
            ann_text = ast.unparse(stmt.annotation)
            if not (ann_text == 'ClassVar' or ann_text.startswith('ClassVar[') or '.ClassVar[' in ann_text or ann_text.endswith('KW_ONLY')):
                return False
    return not body.unsupported_reason

@dataclass(frozen=True, slots=True)
class _ClassBodyAttrs:
    docstring: str
    attr_order: tuple[str, ...]
    attr_annotations: dict[str, str]
    attr_values: dict[str, str]
    attr_is_pure: dict[str, bool]
    attr_is_tuple: dict[str, bool]
    methods: tuple[ast.FunctionDef | ast.AsyncFunctionDef, ...]
    unsupported_reason: str
    attr_nodes: dict[str, ast.expr]
    descriptor_properties: dict[str, TrivialReturnMethodDecl] = field(default_factory=dict)

_DESCRIPTOR_FACTORY_NAMES: frozenset[str] = frozenset({
    'property', 'cached_property', 'classmethod', 'staticmethod',
    'ConstantProperty', 'AliasProperty', 'ClassAliasProperty',
    'CollectionAttributeProjection',
    'property', 'cached_property', 'AliasProperty',
    'attrgetter', 'itemgetter',
})


def _is_descriptor_factory_call(val: ast.expr) -> bool:
    if not isinstance(val, ast.Call):
        return False
    fn = val.func
    if isinstance(fn, ast.Subscript):
        fn = fn.value
    nm = name_id(fn) or (fn.attr if isinstance(fn, ast.Attribute) else '')
    return nm in _DESCRIPTOR_FACTORY_NAMES


def extract_descriptor_property_decl(name: str, val: ast.expr, source: str, ann_src: str = '') -> TrivialReturnMethodDecl | None:
    if not isinstance(val, ast.Call) or val.keywords:
        return None
    fn = val.func
    sub_ann = ''
    if isinstance(fn, ast.Subscript):
        sub_ann = ast.unparse(fn.slice)
        fn = fn.value
    nm = name_id(fn) or (fn.attr if isinstance(fn, ast.Attribute) else '')
    if nm == 'ConstantProperty' and len(val.args) == 1:
        v = val.args[0]
        if any(isinstance(n, (ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)) for n in ast.walk(v)):
            return None
        seg = _source_segment_single_line(source, v)
        if not seg or '\n' in seg:
            return None
        return TrivialReturnMethodDecl(
            name=name, kind='property', param_names=(), kwonly_names=(), has_vararg=False, has_kwarg=False,
            sig_params_src='', call_args_src='self', lambda_params_src='', return_type_src=sub_ann,
            normalized_return_type='', return_expr_src=seg, return_expr_node=v,
            is_constant_value=_is_pure_constant_expr(v), is_void_expr=False, uses_recv=False, recv_name='self',
        )
    if nm == 'AliasProperty' and len(val.args) == 1:
        path = _string_constant(val.args[0])
        if not path or not all(p.isidentifier() for p in path.split('.')):
            return None
        expr_src = f'self.{path}'
        return TrivialReturnMethodDecl(
            name=name, kind='property', param_names=(), kwonly_names=(), has_vararg=False, has_kwarg=False,
            sig_params_src='', call_args_src='self', lambda_params_src='self', return_type_src=sub_ann,
            normalized_return_type='', return_expr_src=expr_src, return_expr_node=ast.parse(expr_src, mode='eval').body,
            is_constant_value=False, is_void_expr=False, uses_recv=True, recv_name='self',
        )
    if nm == 'CollectionAttributeProjection' and len(val.args) == 2:
        coll = _string_constant(val.args[0])
        attr = _string_constant(val.args[1])
        if not coll or not attr or not all(p.isidentifier() for p in coll.split('.')) or not all(p.isidentifier() for p in attr.split('.')):
            return None
        expr_src = f'tuple(_m.{attr} for _m in self.{coll})'
        ret_ann = f'tuple[{sub_ann}, ...]' if sub_ann else ''
        return TrivialReturnMethodDecl(
            name=name, kind='property', param_names=(), kwonly_names=(), has_vararg=False, has_kwarg=False,
            sig_params_src='', call_args_src='self', lambda_params_src='self', return_type_src=ret_ann,
            normalized_return_type='', return_expr_src=expr_src, return_expr_node=ast.parse(expr_src, mode='eval').body,
            is_constant_value=False, is_void_expr=False, uses_recv=True, recv_name='self',
        )
    return None


_SOURCE_LINES_CACHE: dict[int, tuple[str, list[str]]] = {}


def _fast_source_segment(source: str, node: ast.expr | ast.stmt | ast.keyword) -> str | None:
    """O(1) replacement for `ast.get_source_segment` caching `source.splitlines()` by object identity."""
    lineno = node.lineno
    end_lineno = node.end_lineno or 0
    col = node.col_offset
    end_col = -1 if node.end_col_offset == 0 else (node.end_col_offset or 0)
    if not end_lineno or not end_col:
        return None
    if end_col < 0:
        end_col = 0
    key = id(source)
    if key in _SOURCE_LINES_CACHE and _SOURCE_LINES_CACHE[key][0] is source:
        lines = _SOURCE_LINES_CACHE[key][1]
    else:
        if len(_SOURCE_LINES_CACHE) >= 128:
            _SOURCE_LINES_CACHE.clear()
        lines = source.splitlines()
        _SOURCE_LINES_CACHE[key] = (source, lines)
    if lineno < 1 or end_lineno > len(lines):
        return None
    if lineno == end_lineno:
        ln = lines[lineno - 1]
        return ln[col:end_col] if ln.isascii() else ln.encode('utf-8')[col:end_col].decode('utf-8')
    l0 = lines[lineno - 1]
    l1 = lines[end_lineno - 1]
    first = l0[col:] if l0.isascii() else l0.encode('utf-8')[col:].decode('utf-8')
    last = l1[:end_col] if l1.isascii() else l1.encode('utf-8')[:end_col].decode('utf-8')
    return '\n'.join((first, *lines[lineno:end_lineno - 1], last))


def _extract_class_body_attrs(cls_node: ast.ClassDef, source: str, *, lower_descriptor_properties: bool = False, unwrap_staticmethod: bool = False) -> _ClassBodyAttrs:
    docstring = ''
    attr_order: list[str] = []
    attr_annotations: dict[str, str] = {}
    attr_values: dict[str, str] = {}
    attr_is_pure: dict[str, bool] = {}
    attr_is_tuple: dict[str, bool] = {}
    attr_nodes: dict[str, ast.expr] = {}
    descriptor_properties: dict[str, TrivialReturnMethodDecl] = {}
    methods: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
    def _record_value(name: str, value: ast.expr) -> None:
        seg = _fast_source_segment(source, value)
        attr_values[name] = seg if seg and '\n' not in seg else ast.unparse(value)
        attr_is_pure[name] = _is_pure_constant_expr(value)
        attr_is_tuple[name] = isinstance(value, ast.Tuple)
        attr_nodes[name] = value
    for idx, stmt in enumerate(cls_node.body):
        match stmt:
            case ast.Pass(): continue
            case ast.Expr(value=val):
                if idx == 0 and _string_constant(val) is not None:
                    raw = _fast_source_segment(source, stmt)
                    docstring = raw if raw is not None else ast.unparse(stmt)
                elif isinstance(val, ast.Constant) and val.value is Ellipsis:
                    continue
                else:
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'contains non-docstring expression at line {stmt.lineno}', attr_nodes, descriptor_properties)
            case ast.AnnAssign(target=target, annotation=ann, value=val):
                if (name := name_id(target)) is None:
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'unsupported annotated target at line {stmt.lineno}', attr_nodes, descriptor_properties)
                if name == '__slots__' and isinstance(val, ast.Tuple) and not val.elts:
                    continue
                if name.startswith('__') and name.endswith('__'):
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'declares dunder attribute `{name}`', attr_nodes, descriptor_properties)
                stripped = (_fast_source_segment(source, ann) or ast.unparse(ann)).strip()
                unwrapped_ann = next((stripped[len(p):-1].strip() for p in ('ClassVar[', 'typing.ClassVar[') if stripped.startswith(p) and stripped.endswith(']')), stripped)
                if unwrap_staticmethod and isinstance(val, ast.Call) and name_id(val.func) == 'staticmethod' and len(val.args) == 1 and not val.keywords:
                    val = val.args[0]
                if val is not None and _is_descriptor_factory_call(val):
                    if lower_descriptor_properties and (desc_prop := extract_descriptor_property_decl(name, val, source, unwrapped_ann)) is not None:
                        descriptor_properties[name] = desc_prop
                        continue
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'declares descriptor attribute `{name}`', attr_nodes, descriptor_properties)
                if name not in attr_order: attr_order.append(name)
                attr_annotations[name] = unwrapped_ann
                if val is not None:
                    _record_value(name, val)
            case ast.Assign(targets=targets, value=val):
                if len(targets) != 1:
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'multi-target assignment at line {stmt.lineno}', attr_nodes, descriptor_properties)
                tgt = targets[0]
                if isinstance(tgt, (ast.Tuple, ast.List)) and isinstance(val, (ast.Tuple, ast.List)) and len(tgt.elts) == len(val.elts) and all(name_id(e) is not None for e in tgt.elts):
                    for te, ve in zip(tgt.elts, val.elts, strict=True):
                        name = name_id(te)
                        assert name is not None
                        if name.startswith('__') and name.endswith('__'):
                            return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'declares dunder attribute `{name}`', attr_nodes, descriptor_properties)
                        if name not in attr_order: attr_order.append(name)
                        _record_value(name, ve)
                    continue
                if (name := name_id(tgt)) is None:
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'non-name assignment target at line {stmt.lineno}', attr_nodes, descriptor_properties)
                if name == '__slots__' and isinstance(val, ast.Tuple) and not val.elts:
                    continue
                if name.startswith('__') and name.endswith('__'):
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'declares dunder attribute `{name}`', attr_nodes, descriptor_properties)
                if isinstance(val, ast.Call) and ((name_id(val.func) or '').rsplit('.', 1)[-1] == 'abstractmethod' or (isinstance(val.func, ast.Attribute) and val.func.attr == 'abstractmethod')):
                    continue
                if unwrap_staticmethod and isinstance(val, ast.Call) and name_id(val.func) == 'staticmethod' and len(val.args) == 1 and not val.keywords:
                    val = val.args[0]
                if _is_descriptor_factory_call(val):
                    if lower_descriptor_properties and (desc_prop := extract_descriptor_property_decl(name, val, source)) is not None:
                        descriptor_properties[name] = desc_prop
                        continue
                    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), f'declares descriptor attribute `{name}`', attr_nodes, descriptor_properties)
                if name not in attr_order: attr_order.append(name)
                _record_value(name, val)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                methods.append(stmt)
            case _:
                return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), 'unsupported statement in class body', attr_nodes, descriptor_properties)
    return _ClassBodyAttrs(docstring, tuple(attr_order), attr_annotations, attr_values, attr_is_pure, attr_is_tuple, tuple(methods), '', attr_nodes, descriptor_properties)

def _classmethod_body_refusal(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    if not fn.args.args: return f'base declares `@classmethod def {fn.name}` without receiver parameter'
    cls_param = fn.args.args[0].arg
    for node in ast.walk(fn):
        if isinstance(node, ast.Call) and name_id(node.func) == cls_param:
            return f'base declares `@classmethod def {fn.name}` instantiating `{cls_param}(...)`'
        if isinstance(node, ast.Attribute) and name_id(node.value) == cls_param and node.attr in _NON_ENUM_DECLARED_FAMILY_APIS:
            return f'base declares `@classmethod def {fn.name}` reading `{cls_param}.{node.attr}`'
    return ''

def _base_method_refusal(methods: Sequence[ast.FunctionDef | ast.AsyncFunctionDef], *, allow_classmethods: bool = True) -> str:
    for fn in methods:
        if fn.name == '__init_subclass__' and isinstance(fn, ast.FunctionDef) and init_subclass_is_validation_only(fn):
            continue
        if fn.name in ('__init__', '__new__', '__init_subclass__'): return f'base declares `{fn.name}`'
        if any(_decorator_leaf_name(dec) == 'classmethod' for dec in fn.decorator_list):
            if not allow_classmethods: return f'base declares `@classmethod def {fn.name}`'
            if (cm_ref := _classmethod_body_refusal(fn)): return cm_ref
    return ''

def _extract_declared_name(cls_node: ast.ClassDef, leaf_name: str, affix: str, body: _ClassBodyAttrs) -> str:
    for kw in cls_node.keywords:
        if kw.arg == 'declared_name' and (val := _string_constant(kw.value)) is not None: return val
    if 'declared_name' in body.attr_values:
        try:
            lit = ast.literal_eval(body.attr_values['declared_name'])
            if isinstance(lit, str): return lit
        except (ValueError, SyntaxError): pass
    stem = leaf_name[:-len(affix)] if affix and leaf_name.endswith(affix) and len(leaf_name) > len(affix) else leaf_name
    return _upper_snake(stem).lower()

def _rewrite_method_lines_for_enum(method_node: ast.FunctionDef | ast.AsyncFunctionDef, base_source: str, *, convert_classmethod: bool, member_by_leaf: Mapping[str, str], base_name: str) -> list[str]:
    src_lines = base_source.splitlines()
    start_ln = statement_start_line(method_node)
    end_ln = method_node.end_lineno or method_node.lineno
    drop_lines: set[int] = set()
    if convert_classmethod:
        for dec in method_node.decorator_list:
            if _decorator_leaf_name(dec) == 'classmethod':
                drop_lines.update(range(dec.lineno, (dec.end_lineno or dec.lineno) + 1))
    span_edits: list[_TextSpanEdit] = []
    if convert_classmethod and method_node.args.args:
        cls_arg = method_node.args.args[0]
        cls_param = cls_arg.arg
        if cls_param != 'self' and cls_arg.end_col_offset is not None:
            span_edits.append(_TextSpanEdit(cls_arg.lineno, cls_arg.col_offset, cls_arg.col_offset + len(cls_param), 'self', end_lineno=cls_arg.lineno))
        def _visit_cls(node: ast.AST) -> None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not method_node:
                arg_names = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
                if cls_param in arg_names: return
            if isinstance(node, ast.Name) and node.id == cls_param and cls_param != 'self' and node.end_col_offset is not None:
                span_edits.append(_TextSpanEdit.for_node(node, 'self'))
                return
            visit_children(node, _visit_cls)
        for st in method_node.body: _visit_cls(st)
    if member_by_leaf:
        _, ref_spans, type_spans, unsafe, _ = _hollow_enum_ref_rewriter(method_node, member_by_leaf=member_by_leaf, excluded_class_ids=frozenset(), base_name=base_name)
        if not unsafe:
            span_edits.extend(ref_spans)
            span_edits.extend(type_spans)
    edits_by_line: dict[int, list[_TextSpanEdit]] = defaultdict(list)
    for ed in span_edits:
        if ed.lineno == ed.end_lineno: edits_by_line[ed.lineno].append(ed)
    out: list[str] = []
    for ln in range(start_ln, end_ln + 1):
        if ln in drop_lines: continue
        line_text = src_lines[ln - 1]
        if (les := edits_by_line.get(ln)):
            for ed in sorted(les, key=lambda e: (e.col_offset, e.end_col_offset), reverse=True):
                line_text = line_text[:ed.col_offset] + ed.replacement + line_text[ed.end_col_offset:]
        out.append(line_text)
    return out

def _hollow_enum_ref_rewriter(root: ast.AST, *, member_by_leaf: Mapping[str, str], excluded_class_ids: frozenset[int], base_name: str):
    span_edits: list[_TextSpanEdit] = []
    type_base_edits: list[_TextSpanEdit] = []
    rewritten_leaves: set[str] = set()
    used_bare_class_ref = False
    unsafe_reason = ''
    in_annotation = False
    def _fail(lineno: int, reason: str) -> None:
        nonlocal unsafe_reason
        if not unsafe_reason: unsafe_reason = f'line {lineno}: {reason}'
    def _record(node: ast.expr, replacement: str, target_list: list[_TextSpanEdit] | None = None) -> None:
        if node.end_col_offset is None or node.lineno != node.end_lineno:
            _fail(node.lineno, f'multi-line expression `{ast.unparse(node)}` cannot be rewritten inline')
            return
        (span_edits if target_list is None else target_list).append(_TextSpanEdit.for_node(node, replacement))
    def _visit_ann(ann: ast.expr) -> None:
        nonlocal in_annotation
        prev, in_annotation = in_annotation, True
        try: _visit(ann)
        finally: in_annotation = prev
    def _visit(node: ast.AST) -> None:
        nonlocal used_bare_class_ref
        match node:
            case ast.ClassDef():
                if id(node) in excluded_class_ids: return
                for base in node.bases:
                    if (bname := name_id(base)) in member_by_leaf:
                        _fail(node.lineno, f'class `{node.name}` inherits from hollow leaf `{bname}`')
                        return
                visit_children(node, _visit)
            case ast.Import() | ast.ImportFrom(): return
            case ast.AnnAssign():
                _visit_ann(node.annotation)
                if node.value is not None: _visit(node.value)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list: _visit(dec)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *((node.args.vararg,) if node.args.vararg else ()), *((node.args.kwarg,) if node.args.kwarg else ())):
                    if arg.annotation is not None: _visit_ann(arg.annotation)
                for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): _visit(default)
                if node.returns is not None: _visit_ann(node.returns)
                for stmt in node.body: _visit(stmt)
            case ast.Subscript():
                if in_annotation and name_id(node.value) in ('type', 'Type'):
                    inner = name_id(node.slice)
                    if inner == base_name:
                        _record(node, base_name, type_base_edits)
                        return
                    if inner is not None and inner in member_by_leaf:
                        _record(node, base_name)
                        rewritten_leaves.add(inner)
                        return
                visit_children(node, _visit)
            case ast.Call():
                callee = name_id(node.func)
                if callee is not None and callee in member_by_leaf:
                    if node.args or node.keywords:
                        _fail(node.lineno, f'hollow leaf `{callee}(...)` is instantiated with arguments; use `collapse-hollow-subclasses` instead')
                        return
                    _record(node, f'{base_name}.{member_by_leaf[callee]}')
                    rewritten_leaves.add(callee)
                    return
                if len(node.args) == 2 and not node.keywords:
                    second = name_id(node.args[1])
                    if callee == 'isinstance' and second is not None and second in member_by_leaf:
                        _record(node, f'({ast.unparse(node.args[0])} is {base_name}.{member_by_leaf[second]})')
                        rewritten_leaves.add(second)
                        _visit(node.args[0])
                        return
                    if callee == 'issubclass' and (second in member_by_leaf or name_id(node.args[0]) in member_by_leaf):
                        _fail(node.lineno, '`issubclass(...)` inspects hollow leaf identity')
                        return
                visit_children(node, _visit)
            case ast.Attribute():
                if (owner := name_id(node.value)) is not None and owner in member_by_leaf:
                    _record(node.value, f'{base_name}.{member_by_leaf[owner]}')
                    rewritten_leaves.add(owner)
                    used_bare_class_ref = True
                    return
                visit_children(node, _visit)
            case ast.Name():
                if node.id not in member_by_leaf: return
                rewritten_leaves.add(node.id)
                if in_annotation:
                    _record(node, base_name)
                else:
                    _record(node, f'{base_name}.{member_by_leaf[node.id]}')
                    used_bare_class_ref = True
            case _: visit_children(node, _visit)
    _visit(root)
    return (rewritten_leaves, span_edits, type_base_edits, unsafe_reason, used_bare_class_ref)

@dataclass(frozen=True, slots=True)
class _HollowEnumLeafSpec:
    cls_obj: OverlapClass
    module_name: str
    simple_name: str
    member_name: str
    declared_name: str
    attr_values: Mapping[str, str]
    attr_is_tuple: Mapping[str, bool]
    attr_nodes: Mapping[str, ast.expr]
    trivial_methods: Mapping[str, TrivialReturnMethodDecl]

def _extract_affix_keyword(cls_node: ast.ClassDef) -> str:
    return '' if (affix_node := {kw.arg: kw.value for kw in cls_node.keywords if kw.arg}.get('affix')) is None else _string_constant(affix_node) or ''

def _class_keyword_refusal_reason(cls_node: ast.ClassDef, *, allow_standard_metaclass: bool, allow_declared_name: bool=False, allow_autoregister_meta: bool=False) -> str:
    kw_by_name = {kw.arg: kw.value for kw in cls_node.keywords if kw.arg}
    if (reg_kws := sorted(set(kw_by_name) & (_REGISTRY_CLASS_KEYWORDS - {'declared_name'} if allow_declared_name else _REGISTRY_CLASS_KEYWORDS))):
        return f'passes registration keyword `{reg_kws[0]}=...`'
    if (meta_node := kw_by_name.get('metaclass')) is not None:
        meta_name = name_id(meta_node) or ''
        allowed_meta = (_STANDARD_METACLASS_NAMES | {'AutoRegisterMeta'}) if allow_autoregister_meta else _STANDARD_METACLASS_NAMES
        if not allow_standard_metaclass or meta_name not in allowed_meta: return f'uses custom metaclass `{meta_name}`'
    return ''

def _derive_member_names(leaf_names: Sequence[str], base_name: str, affix: str) -> dict[str, str]:
    if not (suffix := affix) and len(base_name) >= 4 and all(name.endswith(base_name) and len(name) > len(base_name) for name in leaf_names): suffix = base_name
    result: dict[str, str] = {}
    used: set[str] = set()
    for leaf_name in leaf_names:
        candidate = _upper_snake(leaf_name[:-len(suffix)] if suffix and leaf_name.endswith(suffix) and len(leaf_name) > len(suffix) else leaf_name)
        if not candidate.isidentifier() or candidate in used: candidate = _upper_snake(leaf_name)
        if not candidate.isidentifier() or candidate in used: return {}
        used.add(candidate)
        result[leaf_name] = candidate
    return result

def _render_enum_class_lines(*, base: OverlapClass, base_source: str, specs: Sequence[_HollowEnumLeafSpec], schema_order: Sequence[str], schema_annotations: Mapping[str, str], base_body: _ClassBodyAttrs, uses_df: bool = False, used_df_apis: frozenset[str] = frozenset(), base_called_classmethods: frozenset[str] = frozenset(), member_by_leaf: Mapping[str, str] = (), trivial_method_order: Sequence[str] = (), trivial_method_meta: Mapping[str, TrivialReturnMethodDecl] = ()) -> tuple[str, ...]:
    base_simple = base.facts.simple_name
    lines: list[str] = [f'class {base_simple}(Enum):']
    if base_body.docstring:
        lines.extend(f'{_INDENT}{doc_line.lstrip()}' if doc_line.strip() else '' for doc_line in base_body.docstring.splitlines())
    needs_declared_name = uses_df and bool(used_df_apis) and 'declared_name' not in schema_order
    all_slots = [*(['declared_name'] if needs_declared_name else []), *schema_order, *(f'_m_{m}' for m in trivial_method_order)]
    if not all_slots:
        if needs_declared_name and len({s.declared_name for s in specs}) == len(specs):
            lines.extend(f'{_INDENT}{spec.member_name} = {spec.declared_name!r}' for spec in specs)
            lines.append(f'{_INDENT}declared_name = property(lambda self: self.value)')
        else:
            lines.extend(f'{_INDENT}{spec.member_name} = {spec.member_name.lower()!r}' for spec in specs)
    else:
        eff_anns = dict(schema_annotations)
        if needs_declared_name: eff_anns.setdefault('declared_name', 'str')
        def _slot_val(sp: _HollowEnumLeafSpec, slot: str) -> str:
            if needs_declared_name and slot == 'declared_name': return repr(sp.declared_name)
            if slot.startswith('_m_'):
                mname = slot[3:]
                decl = sp.trivial_methods[mname]
                meta = trivial_method_meta[mname]
                if all(s.trivial_methods[mname].is_constant_value for s in specs): return decl.return_expr_src
                lp = decl.lambda_params_src
                if meta.uses_recv and not decl.uses_recv:
                    r = decl.recv_name or 'self'
                    lp = f'{r}, {lp}' if lp else r
                return f'lambda {lp}: {decl.return_expr_src}' if lp else f'lambda: {decl.return_expr_src}'
            return sp.attr_values[slot]
        val_tuples = [tuple(_slot_val(spec, slot) for slot in all_slots) for spec in specs]
        all_distinct = len(set(val_tuples)) == len(val_tuples)
        single_non_tuple = len(all_slots) == 1 and not all_slots[0].startswith('_m_') and all_distinct and not any(spec.attr_is_tuple.get(all_slots[0], False) for spec in specs)
        needs_key_prefix = not all_distinct or bool(trivial_method_order)
        for spec in specs:
            vals = ', '.join(_slot_val(spec, slot) for slot in all_slots)
            rhs = _slot_val(spec, all_slots[0]) if single_non_tuple else f'({spec.member_name.lower()!r}, {vals})' if needs_key_prefix else f'({vals},)' if len(all_slots) == 1 else f'({vals})'
            lines.append(f'{_INDENT}{spec.member_name} = {rhs}')
        init_params = ['self', *(['_key: str'] if needs_key_prefix else []), *(f'{a}: {ann}' if (ann := eff_anns.get(a, '')) else a for a in all_slots)]
        lines.append(f"{_INDENT}def __init__({', '.join(init_params)}) -> None:")
        if len(all_slots) == 1:
            lines.append(f'{_INDENT}{_INDENT}self.{all_slots[0]} = {all_slots[0]}')
        else:
            lines.append(f"{_INDENT}{_INDENT}{', '.join(f'self.{a}' for a in all_slots)} = {', '.join(all_slots)}")
        for mname in trivial_method_order:
            meta = trivial_method_meta[mname]
            ret_ann = f' -> {meta.return_type_src}' if meta.return_type_src else ''
            all_const = all(sp.trivial_methods[mname].is_constant_value for sp in specs)
            prefix = '' if meta.is_void_expr else 'return '
            if meta.kind == 'property':
                lines.append(f'{_INDENT}@property')
                lines.append(f'{_INDENT}def {mname}(self){ret_ann}: return self._m_{mname}' if all_const else f'{_INDENT}def {mname}(self){ret_ann}: {prefix}self._m_{mname}({meta.call_args_src})')
            else:
                params_str = f'self, {meta.sig_params_src}' if meta.sig_params_src else 'self'
                lines.append(f'{_INDENT}def {mname}({params_str}){ret_ann}: return self._m_{mname}' if all_const else f'{_INDENT}def {mname}({params_str}){ret_ann}: {prefix}self._m_{mname}({meta.call_args_src})')
    if uses_df:
        existing_meths = {m.name for m in base_body.methods}
        if '__call__' not in existing_meths:
            lines.append(f'{_INDENT}def __call__(self): return self')
    if uses_df and used_df_apis:
        existing_meths = {m.name for m in base_body.methods}
        if 'members' in used_df_apis and 'members' not in existing_meths:
            lines.append(f'{_INDENT}members = classmethod(lambda cls: tuple(cls))')
        if 'member_names' in used_df_apis and 'member_names' not in existing_meths:
            lines.append(f'{_INDENT}member_names = classmethod(lambda cls: tuple(m.declared_name for m in cls))')
        if 'declared_names' in used_df_apis and 'declared_names' not in existing_meths:
            lines.append(f'{_INDENT}declared_names = classmethod(lambda cls: tuple(m.declared_name for m in cls))')
        if 'names' in used_df_apis and 'names' not in existing_meths:
            lines.append(f'{_INDENT}names = classmethod(lambda cls: tuple(m.declared_name for m in cls))')
        if 'by_name' in used_df_apis and 'by_name' not in existing_meths:
            lines.append(f'{_INDENT}by_name = classmethod(lambda cls: {{m.declared_name: m for m in cls}})')
        if ('member_named' in used_df_apis or 'recorded_member' in used_df_apis or 'decode' in used_df_apis) and 'member_named' not in existing_meths:
            lines.extend([f'{_INDENT}@classmethod', f'{_INDENT}def member_named(cls, name: object) -> {base_simple}:', f'{_INDENT}{_INDENT}if (hit := next((m for m in cls if m.declared_name == name), None)) is None: raise ValueError(f"Unknown {{cls.__name__}} name: {{name!r}}")', f'{_INDENT}{_INDENT}return hit'])
        if 'recorded_member' in used_df_apis and 'recorded_member' not in existing_meths:
            lines.append(f'{_INDENT}recorded_member = classmethod(lambda cls, name: cls.member_named(name))')
        if 'decode' in used_df_apis and 'decode' not in existing_meths:
            lines.append(f'{_INDENT}decode = classmethod(lambda cls, name: cls.member_named(name))')
        if 'members_with' in used_df_apis and 'members_with' not in existing_meths:
            lines.append(f'{_INDENT}members_with = classmethod(lambda cls, capability: tuple(cls) if issubclass(cls, capability) else ())')
        if 'display_label' in used_df_apis and 'display_label' not in existing_meths:
            lines.append(f'{_INDENT}def display_label(self) -> str: return self.declared_name.replace("_", " ").replace("-", " ").title()')
        if 'compact_name' in used_df_apis and 'compact_name' not in existing_meths:
            lines.append(f'{_INDENT}def compact_name(self) -> str: return self.declared_name')
        if 'selection_key' in used_df_apis and 'selection_key' not in existing_meths:
            lines.append(f'{_INDENT}def selection_key(self) -> str: return self.declared_name')
    for method_node in base_body.methods:
        if method_node.name == '__init_subclass__' and isinstance(method_node, ast.FunctionDef) and init_subclass_is_validation_only(method_node):
            continue
        if method_node.name in trivial_method_order: continue
        is_cm = any(_decorator_leaf_name(d) == 'classmethod' for d in method_node.decorator_list)
        convert_cm = uses_df and is_cm and method_node.name not in base_called_classmethods
        lines.extend(_rewrite_method_lines_for_enum(method_node, base_source, convert_classmethod=convert_cm, member_by_leaf=member_by_leaf, base_name=base_simple))
    return tuple(f'{line}\n' for line in lines)

@dataclass(frozen=True, kw_only=True)
class CollapseHollowHierarchyToEnumOperation(DynamicTargetLoweringOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        verdicts = snapshot.class_overlap_verdicts
        for reason in (_registered_family_refusal_reason(snapshot, base, allow_declared_family=True), _open_extension_ancestor_refusal_reason(snapshot, base)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
        try: lineage = [base.symbol, *(sym for sym in verdicts.linearized(base.symbol) if sym != base.symbol)]
        except (ValueError, NeedsInput) as error: raise NeedsInput(f'`{base.qualname}` has no proved MRO: {error}', NeededInput.PROOF) from error
        uses_df = any(sym.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES or ((anc_f := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None and any(raw_b.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES for raw_b in anc_f.declared_base_names)) for sym in lineage)
        lineage_names: set[str] = {base.facts.simple_name}
        for sym in lineage:
            if sym in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'): continue
            leaf = sym.rsplit('.', 1)[-1]
            if leaf in _DECLARED_FAMILY_BASE_NAMES:
                uses_df = True
                continue
            NeedsInput.fail_if(leaf in _ENUM_BASE_NAMES, f'`{base.qualname}` is already an `Enum` (`{leaf}`).', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(leaf in _EXCEPTION_BASE_NAMES, f'`{base.qualname}` is an exception hierarchy (`{leaf}`).', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(sym != base.symbol, f'`{base.qualname}` inherits nominal provider `{sym}`; replacing its bases with `Enum` would erase that ancestry and its inherited contract.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(leaf in _NON_DECLARED_FAMILY_REGISTERING_BASES, f'`{base.qualname}` inherits registering family `{leaf}`; cannot collapse to `Enum`.', NeededInput.PROOF)
            if (facts := (index.classes_by_symbol.get(sym) or verdicts.ancestor(sym))) is not None:
                lineage_names.add(facts.simple_name)
                NeedsInput.fail_if((facts.declares_autoregister_meta or facts.is_registration_authority) and not any(b.rsplit('.', 1)[-1] in _DECLARED_FAMILY_BASE_NAMES for b in facts.declared_base_names), f'`{facts.qualname}` uses custom registration authority; cannot collapse to `Enum`.', NeededInput.PROOF)
                for raw_base in facts.declared_base_names:
                    bleaf = raw_base.rsplit('.', 1)[-1]
                    NeedsInput.fail_if(bleaf in _ENUM_BASE_NAMES, f'`{base.qualname}` is already an `Enum`.', NeededInput.SOURCE_CHANGE)
                    NeedsInput.fail_if(bleaf in _EXCEPTION_BASE_NAMES, f'`{base.qualname}` is an exception hierarchy.', NeededInput.SOURCE_CHANGE)
                    if bleaf in _DECLARED_FAMILY_BASE_NAMES: uses_df = True
                    else: NeedsInput.fail_if(bleaf in _NON_DECLARED_FAMILY_REGISTERING_BASES, f'`{facts.qualname}` inherits registering family `{bleaf}`.', NeededInput.PROOF)
                NeedsInput.fail_if('__init_subclass__' in facts.method_names and not uses_df and not _ancestor_init_subclass_is_non_enumerating(snapshot, sym), f'`{facts.qualname}` defines `__init_subclass__`; cannot collapse to `Enum`.', NeededInput.PROOF)
            if sym in index.classes_by_symbol:
                anc_obj = OverlapClass.for_symbol(snapshot, sym)
                anc_members = _declared_member_names(anc_obj.node)
                NeedsInput.fail_if('__init_subclass__' in anc_members and not _ancestor_init_subclass_is_non_enumerating(snapshot, sym), f'`{anc_obj.qualname}` defines `__init_subclass__`.', NeededInput.PROOF)
                if (reg_members := sorted(anc_members & _REGISTRATION_MEMBER_NAMES)): raise NeedsInput(f'`{anc_obj.qualname}` declares `{reg_members[0]}`.', NeededInput.PROOF)
                if (kw_refusal := _class_keyword_refusal_reason(anc_obj.node, allow_standard_metaclass=True, allow_declared_name=uses_df)): raise NeedsInput(f'`{anc_obj.qualname}` {kw_refusal}.', NeededInput.PROOF)
                NeedsInput.fail_if(_node_accesses_subclasses_dunder(anc_obj.node), f'`{anc_obj.qualname}` uses `.__subclasses__()`.', NeededInput.PROOF)
        NeedsInput.fail_if(_has_dataclass_decorator(base.node), f'`{base.qualname}` is a dataclass with instance construction; use `collapse-hollow-subclasses` instead.', NeededInput.SOURCE_CHANGE)
        base_body = _extract_class_body_attrs(base.node, base_parsed.source)
        NeedsInput.fail_if(base_body.unsupported_reason, f'base `{base.qualname}` {base_body.unsupported_reason}.', NeededInput.SOURCE_CHANGE)
        NeedsInput.fail_if((method_refusal := _base_method_refusal(base_body.methods, allow_classmethods=True)), f'base `{base.qualname}` cannot collapse to `Enum`: {method_refusal}.', NeededInput.SOURCE_CHANGE)
        if len((direct_children := index.children_by_symbol.get(base.symbol, ()))) < 2:
            raise NeedsInput(f'`{base.qualname}` needs at least 2 direct concrete leaf subclasses to collapse to `Enum`.', NeededInput.SOURCE_CHANGE)
        leaf_objs: list[OverlapClass] = []
        leaf_bodies: list[_ClassBodyAttrs] = []
        leaf_trivial_methods: list[dict[str, TrivialReturnMethodDecl]] = []
        schema_order: list[str] = list(base_body.attr_order)
        schema_annotations: dict[str, str] = dict(base_body.attr_annotations)
        for child_sym in sorted(direct_children, key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line)):
            if (child_facts := index.classes_by_symbol.get(child_sym)) is None: continue
            NeedsInput.fail_if(index.children_by_symbol.get(child_sym), f'subclass `{child_facts.qualname}` has its own subclasses; cannot flatten to `Enum`.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(child_facts.is_abstract, f'subclass `{child_facts.qualname}` is abstract.', NeededInput.SOURCE_CHANGE)
            child_obj = OverlapClass.for_symbol(snapshot, child_sym)
            for reason in (_registered_family_refusal_reason(snapshot, child_obj, allow_declared_family=True), _open_extension_ancestor_refusal_reason(snapshot, child_obj)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(len(child_obj.node.bases) != 1 or [kw for kw in child_obj.node.keywords if not (uses_df and kw.arg == 'declared_name')], f'subclass `{child_obj.qualname}` has multiple bases or class keywords.', NeededInput.SOURCE_CHANGE)
            child_src = parsed_by_path[child_obj.file_path].source
            body = _extract_class_body_attrs(child_obj.node, child_src, lower_descriptor_properties=True)
            NeedsInput.fail_if(child_obj.node.decorator_list and not _is_zero_field_dataclass_leaf(child_obj.node, body), f'subclass `{child_obj.qualname}` carries decorators.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(body.unsupported_reason, f'subclass `{child_obj.qualname}` {body.unsupported_reason}.', NeededInput.SOURCE_CHANGE)
            triv_map: dict[str, TrivialReturnMethodDecl] = {}
            for dname, ddecl in body.descriptor_properties.items():
                if not ddecl.is_constant_value: raise NeedsInput(f'subclass `{child_obj.qualname}` defines non-constant descriptor `{dname}`; keep nominal class.', NeededInput.SOURCE_CHANGE)
                triv_map[dname] = ddecl
            for mfn in body.methods:
                decl = extract_trivial_return_method_decl(mfn, child_src) if isinstance(mfn, ast.FunctionDef) else None
                if decl is None or not decl.is_constant_value: raise NeedsInput(f'subclass `{child_obj.qualname}` defines behavioral method `{mfn.name}`; keep nominal class.', NeededInput.SOURCE_CHANGE)
                triv_map[decl.name] = decl
            for attr in body.attr_order:
                NeedsInput.fail_if(not body.attr_is_pure.get(attr, False), f'subclass `{child_obj.qualname}` binds non-constant expression on `{attr}`.', NeededInput.PROOF)
                if child_obj.file_path == base.file_path and (anode := body.attr_nodes.get(attr)) is not None:
                    base_mod_body = base_parsed.syntax_index.module.body
                    defined_before = {nm for st_b in base_mod_body if st_b.lineno < base.node.lineno for nm in ((st_b.name,) if isinstance(st_b, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else tuple(n.id for t in st_b.targets for n in ast.walk(t) if isinstance(n, ast.Name)) if isinstance(st_b, ast.Assign) else ((st_b.target.id,) if isinstance(st_b, ast.AnnAssign) and isinstance(st_b.target, ast.Name) else ()))}
                    defined_after = {nm for st_b in base_mod_body if st_b.lineno > base.node.lineno for nm in ((st_b.name,) if isinstance(st_b, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) else tuple(n.id for t in st_b.targets for n in ast.walk(t) if isinstance(n, ast.Name)) if isinstance(st_b, ast.Assign) else ((st_b.target.id,) if isinstance(st_b, ast.AnnAssign) and isinstance(st_b.target, ast.Name) else ()))} - defined_before
                    for ref_n in ast.walk(anode):
                        if isinstance(ref_n, ast.Name) and isinstance(ref_n.ctx, ast.Load) and ref_n.id in defined_after:
                            raise NeedsInput(f'subclass `{child_obj.qualname}` references `{ref_n.id}` defined after `{base.qualname}`; cannot hoist into `Enum` body.', NeededInput.PROOF)
                if attr not in schema_order: schema_order.append(attr)
                if attr not in schema_annotations and attr in body.attr_annotations: schema_annotations[attr] = body.attr_annotations[attr]
            leaf_objs.append(child_obj)
            leaf_bodies.append(body)
            leaf_trivial_methods.append(triv_map)
        base_trivial_methods: dict[str, TrivialReturnMethodDecl] = {}
        base_fn_by_name: dict[str, ast.FunctionDef] = {}
        for mfn in base_body.methods:
            if isinstance(mfn, ast.FunctionDef):
                base_fn_by_name[mfn.name] = mfn
                if (bdecl := extract_trivial_return_method_decl(mfn, base_parsed.source)) is not None:
                    base_trivial_methods[bdecl.name] = bdecl
        trivial_method_order = list(dict.fromkeys(m for tm in leaf_trivial_methods for m in tm))
        trivial_method_meta: dict[str, TrivialReturnMethodDecl] = {}
        for mname in trivial_method_order:
            for tm in leaf_trivial_methods:
                if mname not in tm:
                    if mname in base_trivial_methods: tm[mname] = base_trivial_methods[mname]
                    else: raise NeedsInput(f'method `{mname}` is not defined on all leaves of `{base.qualname}` with no trivial base default.', NeededInput.SOURCE_CHANGE)
            decls = [tm[mname] for tm in leaf_trivial_methods]
            first_d = base_trivial_methods.get(mname) or decls[0]
            if any(d.sig_shape() != first_d.sig_shape() for d in decls):
                raise NeedsInput(f'method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            any_recv = any(d.uses_recv for d in decls)
            if (bfn := base_fn_by_name.get(mname)) is not None:
                first_d = merge_base_method_signature(bfn, first_d, base_parsed.source, force_uses_recv=any_recv)
            elif any_recv and not first_d.uses_recv:
                first_d = replace(first_d, uses_recv=True, call_args_src=f'self, {first_d.call_args_src}' if first_d.call_args_src else 'self')
            trivial_method_meta[mname] = first_d
        if trivial_method_order:
            triv_set = frozenset(trivial_method_order)
            schema_order = [a for a in schema_order if a not in triv_set]
        for attr in schema_order:
            NeedsInput.fail_if(attr in vars(Enum) or re.fullmatch('_[^_](?:.*[^_])?_', attr), f"`{base.qualname}` requires attribute `{attr}` in Enum's reserved namespace; the generated initializer cannot preserve that attribute contract.", NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(attr in base_body.attr_values and not base_body.attr_is_pure.get(attr, False), f'base `{base.qualname}` default for `{attr}` is not a pure constant.', NeededInput.PROOF)
        affix = _extract_affix_keyword(base.node)
        if not (member_names := _derive_member_names([obj.facts.simple_name for obj in leaf_objs], base.facts.simple_name, affix)):
            raise NeedsInput(f'could not derive unique `Enum` member names for subclasses of `{base.qualname}`.', NeededInput.OPERATION)
        specs: list[_HollowEnumLeafSpec] = []
        for child_obj, body, triv_map in zip(leaf_objs, leaf_bodies, leaf_trivial_methods, strict=True):
            resolved_vals: dict[str, str] = {}
            resolved_is_tuple: dict[str, bool] = {}
            resolved_nodes: dict[str, ast.expr] = {}
            for attr in schema_order:
                src_body = body if attr in body.attr_values else base_body if attr in base_body.attr_values else None
                if src_body is None: raise NeedsInput(f'subclass `{child_obj.qualname}` omits required attribute `{attr}` with no base default.', NeededInput.SOURCE_CHANGE)
                resolved_vals[attr] = src_body.attr_values[attr]
                resolved_is_tuple[attr] = src_body.attr_is_tuple.get(attr, False)
                if attr in src_body.attr_nodes: resolved_nodes[attr] = src_body.attr_nodes[attr]
            specs.append(_HollowEnumLeafSpec(cls_obj=child_obj, module_name=parsed_by_path[child_obj.file_path].module_name, simple_name=child_obj.facts.simple_name, member_name=member_names[child_obj.facts.simple_name], declared_name=_extract_declared_name(child_obj.node, child_obj.facts.simple_name, affix, body), attr_values=resolved_vals, attr_is_tuple=resolved_is_tuple, attr_nodes=resolved_nodes, trivial_methods=triv_map))
        all_tracked_names = frozenset(lineage_names | {s.simple_name for s in specs})
        for parsed in snapshot.parsed_modules:
            if '__subclasses__' in parsed.source and any(n in parsed.source for n in all_tracked_names) and (hit_line := _module_calls_subclasses_on_names(parsed.module, all_tracked_names)):
                raise NeedsInput(f'`{parsed.file_path}:{hit_line}` enumerates `{base.qualname}` via `.__subclasses__()`.', NeededInput.PROOF)
        if uses_df and (usage_hit := _find_declared_family_usage_hit(snapshot, all_tracked_names, allow_enum_compat_apis=True)) is not None:
            raise NeedsInput(f'`{usage_hit[0]}:{usage_hit[1]}` {usage_hit[2]}; cannot collapse `DeclaredFamily` `{base.qualname}` to plain `Enum`.', NeededInput.PROOF)
        used_df_apis = _collect_enum_compat_df_apis(snapshot, all_tracked_names, extra_nodes=base_body.methods) if uses_df else frozenset()
        base_called_cms: set[str] = set()
        if uses_df and base_body.methods:
            cm_names = {m.name for m in base_body.methods if any(_decorator_leaf_name(d) == 'classmethod' for d in m.decorator_list)}
            if cm_names:
                bname = base.facts.simple_name
                for parsed in snapshot.parsed_modules:
                    if bname not in parsed.source or (tm := as_ast(parsed.module, ast.Module)) is None: continue
                    for node in ast.walk(tm):
                        if isinstance(node, ast.Attribute) and name_id(node.value) == bname and node.attr in cm_names:
                            base_called_cms.add(node.attr)
        snapshot.retained_operation_derivation((RecordContractIndex,), lambda: RecordContractIndex.from_modules(ParsedModuleSet.of(snapshot.parsed_modules))).require_consumers_preserved(frozenset({base.symbol, *(s.cls_obj.symbol for s in specs)}))
        rationale = self.rationale_text(f'Collapses {len(specs)} stateless hollow subclass(es) of `{base.qualname}` into a single `Enum` owner and rewrites all references (Paper1 Thm 4.6; P158).')
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        member_by_leaf: dict[str, str] = {}
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        edits: list[NominalSourceEdit] = []
        total_deleted_lines = 0
        for spec in specs:
            dropped_by_module[spec.module_name].add(spec.simple_name)
            member_by_leaf[spec.simple_name] = spec.member_name
            del_start, raw_del_end = _class_line_bounds(spec.cls_obj.node)
            del_end = _class_deletion_end_line(parsed_by_path[spec.cls_obj.file_path].source.splitlines(), del_start, raw_del_end)
            total_deleted_lines += del_end - del_start + 1
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
        frozen_dropped_by_mod = {mod: frozenset(names) for mod, names in dropped_by_module.items()}
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, frozen_dropped_by_mod, {s.simple_name: s.cls_obj.file_path for s in specs})), non_direct_reason, NeededInput.PROOF)
        base_start, base_end = _class_line_bounds(base.node)
        total_deleted_lines += base_end - base_start + 1
        deleted_lines_by_file[base.file_path].update(range(base_start, base_end + 1))
        enum_lines = _render_enum_class_lines(base=base, base_source=base_parsed.source, specs=specs, schema_order=schema_order, schema_annotations=schema_annotations, base_body=base_body, uses_df=uses_df, used_df_apis=used_df_apis, base_called_classmethods=frozenset(base_called_cms), member_by_leaf=member_by_leaf, trivial_method_order=trivial_method_order, trivial_method_meta=trivial_method_meta)
        base_extra_imports: list[str] = []
        if (base_tree := as_ast(base_parsed.module, ast.Module)) is not None:
            base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
            base_bindings.collect_module(base_tree)
            if 'Enum' not in base_bindings.all_bound: base_extra_imports.append('from enum import Enum')
            for spec in specs:
                if spec.cls_obj.file_path == base.file_path: continue
                exprs = [*spec.attr_nodes.values(), *(d.return_expr_node for d in spec.trivial_methods.values())]
                if exprs and (src_tree := as_ast((src_parsed := parsed_by_path[spec.cls_obj.file_path]).module, ast.Module)) is not None:
                    src_bindings = _bindings_for_parsed_module(src_parsed, src_parsed.module_name, src_parsed.file_path)
                    src_bindings.collect_module(src_tree)
                    for imp in _extra_imports_for_expr_sources(exprs=exprs, src_bindings=src_bindings, src_module=src_parsed.module_name, dst_bindings=base_bindings):
                        if imp not in base_extra_imports: base_extra_imports.append(imp)
            if base_extra_imports:
                edits.append(_append_import_lines_edit(base.file_path, base_parsed.source, base_tree, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(deleted_lines_by_file.get(base.file_path, ())), rationale))
        max_setup_overhead = min(10, len(specs) * 2) if len(specs) >= 3 else 0
        if (net_est := len(enum_lines) + len(base_extra_imports) - total_deleted_lines) > max_setup_overhead:
            raise NeedsInput(f'collapsing {len(specs)} hollow leaf(ves) of `{base.qualname}` is non-compressing ({net_est:+d} net LOC); skip.', NeededInput.PROOF)
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_end, replacement_lines=enum_lines, rationale=rationale))
        all_names = frozenset(member_by_leaf) | {base.facts.simple_name}
        used_bare_anywhere = False
        pending: list[tuple[str, ParsedModule, ast.Module, _TopLevelBindingsCollector, dict[str, str], set[str], list[_TextSpanEdit], list[_TextSpanEdit]]] = []
        for parsed in snapshot.parsed_modules:
            if not any(name in parsed.source for name in all_names) or (tree_mod := as_ast(parsed.module, ast.Module)) is None: continue
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            if not (active_members := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=member_by_leaf, dropped_by_module=frozen_dropped_by_mod)) and base.facts.simple_name not in parsed.source:
                continue
            excluded_ids = frozenset([*(id(s.cls_obj.node) for s in specs if s.cls_obj.file_path == parsed.file_path), *([id(base.node)] if parsed.file_path == base.file_path else [])])
            rewritten_leaves, span_edits, type_base_edits, unsafe_reason, used_bare = _hollow_enum_ref_rewriter(tree_mod, member_by_leaf=active_members, excluded_class_ids=excluded_ids, base_name=base.facts.simple_name)
            NeedsInput.fail_if(unsafe_reason, f'`{parsed.file_path}`: {unsafe_reason}', NeededInput.PROOF)
            if used_bare: used_bare_anywhere = True
            pending.append((parsed.file_path, parsed, tree_mod, bindings, active_members, rewritten_leaves, span_edits, type_base_edits))
        for file_path, parsed, tree_mod, bindings, active_members, rewritten_leaves, span_edits, type_base_edits in pending:
            all_spans = [*span_edits, *(type_base_edits if used_bare_anywhere else ())]
            edits.extend(_coalesce_line_span_edits(file_path, parsed.source, all_spans, frozenset(deleted_lines_by_file.get(file_path, ())), rationale))
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped_by_mod, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=base.facts.simple_name, needs_canonical_import=bool(rewritten_leaves), extra_import_lines=(), rationale=rationale))
            if file_path in deleted_lines_by_file and active_members: edits.extend(_prune_all_exports_edits(file_path, tree_mod, frozenset(active_members), rationale))
        return tuple(edits)

def is_stateless_hollow_enum_candidate_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> bool:
    base_names = tuple(ast.unparse(b).split('[', 1)[0].rsplit('.', 1)[-1] for b in base_node.bases)
    uses_df = any(bn in _DECLARED_FAMILY_BASE_NAMES for bn in base_names)
    allowed_base_names = frozenset({'object', 'ABC', 'Generic', *_DECLARED_FAMILY_BASE_NAMES})
    if len(leaf_nodes_and_sources) < 2 or base_node.decorator_list or any(bn not in allowed_base_names for bn in base_names) or _class_keyword_refusal_reason(base_node, allow_standard_metaclass=True, allow_declared_name=uses_df): return False
    base_body = _extract_class_body_attrs(base_node, base_source)
    if base_body.unsupported_reason or _base_method_refusal(base_body.methods, allow_classmethods=True): return False
    base_triv = {m.name for m in base_body.methods if isinstance(m, ast.FunctionDef) and extract_trivial_return_method_decl(m, base_source) is not None}
    schema_attrs: set[str] = set(base_body.attr_order)
    leaf_attr_sets: list[set[str]] = []
    leaf_meth_sigs: list[dict[str, tuple[str, tuple[str, ...]]]] = []
    for leaf_node, leaf_source in leaf_nodes_and_sources:
        if len(leaf_node.bases) != 1 or _class_keyword_refusal_reason(leaf_node, allow_standard_metaclass=False, allow_declared_name=uses_df): return False
        leaf_body = _extract_class_body_attrs(leaf_node, leaf_source, lower_descriptor_properties=True)
        if leaf_node.decorator_list and not _is_zero_field_dataclass_leaf(leaf_node, leaf_body): return False
        if leaf_body.unsupported_reason: return False
        msigs: dict[str, tuple[str, int, tuple[str, ...], bool, bool, bool]] = {}
        for dname, ddecl in leaf_body.descriptor_properties.items():
            if not ddecl.is_constant_value: return False
            msigs[dname] = ddecl.sig_shape()
        for mfn in leaf_body.methods:
            if not isinstance(mfn, ast.FunctionDef) or (decl := extract_trivial_return_method_decl(mfn, leaf_source)) is None or not decl.is_constant_value: return False
            msigs[decl.name] = decl.sig_shape()
        for attr in leaf_body.attr_order:
            if attr not in leaf_body.attr_values or not leaf_body.attr_is_pure.get(attr, False): return False
            schema_attrs.add(attr)
        leaf_attr_sets.append(set(leaf_body.attr_order))
        leaf_meth_sigs.append(msigs)
    if not all((attr in base_body.attr_values and base_body.attr_is_pure.get(attr, False)) or all(attr in aset for aset in leaf_attr_sets) for attr in schema_attrs): return False
    all_mnames = {m for ms in leaf_meth_sigs for m in ms}
    for mname in all_mnames:
        if mname not in base_triv and not all(mname in ms for ms in leaf_meth_sigs): return False
        sigs = {ms[mname] for ms in leaf_meth_sigs if mname in ms}
        if len(sigs) > 1: return False
    return True

def collapse_hollow_hierarchy_to_enum_operation(file_path: str, base_class: str, *, rationale: str='') -> CollapseHollowHierarchyToEnumOperation:
    return CollapseHollowHierarchyToEnumOperation(target=SourceRewriteTarget.for_symbol(file_path, base_class), rationale=rationale)

class HorizontalSubclassExplosionFindingRecipeSynthesizer(PrimaryEvidenceActionKeysMixin, SourceContextFindingRecipeSynthesizer):
    target_detector_names = ('horizontal_subclass_explosion',)
    requires_evidence = True
    def synthesize_recipe_for_finding(self, finding: RefactorFinding, context: CodemodSelectorContext) -> FindingRecipeEvaluation:
        primary = finding.evidence[0]
        base_target = SourceRewriteTarget.for_symbol(primary.file_path, primary.symbol)
        enum_op = CollapseHollowHierarchyToEnumOperation(target=base_target)
        try:
            return self.prove_operation_for_finding(finding, context, enum_op, f'Collapses hollow subclasses of `{primary.symbol}` into a single `Enum` owner (P158).')
        except (NeedsInput, ValueError): pass
        param_op = CollapseHollowSubclassesOperation(target=base_target)
        return self.prove_operation_for_finding(finding, context, param_op, f'Collapses hollow subclasses of `{primary.symbol}` into parameterized base calls (P158).', recipe_id=f'{finding.stable_id}-{param_op.operation_key()}')

__all__ = ('CollapseHollowHierarchyToEnumOperation', 'HorizontalSubclassExplosionFindingRecipeSynthesizer', 'collapse_hollow_hierarchy_to_enum_operation', 'is_stateless_hollow_enum_candidate_ast')
