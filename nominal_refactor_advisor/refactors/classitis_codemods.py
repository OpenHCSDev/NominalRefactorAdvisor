from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children
import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from nominal_refactor_advisor.ast_field_decoders import PositionedAstNode, declared_annotations, end_column_offsets, end_line_numbers, optional_values, variadic_parameters
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_receivers import DeclaredInstance, DeclaredReceiverTyping
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryClassRecord
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _REGISTERING_FAMILY_BASE_NAMES, _ancestor_init_subclass_is_non_enumerating, _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.collapse_protocol import _decorator_leaf_name
from nominal_refactor_advisor.refactors.hollow_enum_collapse import CollapseHollowHierarchyToEnumOperation, TrivialReturnMethodDecl, _class_deletion_end_line, _class_keyword_refusal_reason, _derive_member_names, _extract_affix_keyword, _extract_class_body_attrs, _extract_declared_name, _format_func_params, _is_zero_field_dataclass_leaf, extract_trivial_return_method_decl, merge_base_method_signature
from nominal_refactor_advisor.refactors.horizontal_collapse import _active_targets_in_module, _all_mro_non_init_method_names, _annotation_is_classvar_or_initvar, _coalesce_line_span_edits, _collect_enum_compat_df_apis, _CollapsedClassTarget, _dataclass_field_is_kw_only, _dataclass_params_for_class, _dataclass_rhs_flags, _extra_imports_for_expr_sources, _find_declared_family_usage_hit, _has_dataclass_decorator, _node_accesses_subclasses_dunder, _normalize_type_expr, _ParamSpec, _prune_all_exports_edits, _prune_dropped_imports_and_add_canonical, _source_segment_single_line, _TextSpanEdit
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name as _base_simple_name, is_load_context, name_id

_MAX_STATEFUL_LEAF_EXTRA_FIELDS = 6
_MAX_BODY_METHOD_STMTS = 45
_MAX_BODY_METHODS_PER_LEAF = 4
_MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS = 2
_DECLARED_FAMILY_STRIPPED_KEYWORDS: frozenset[str] = frozenset({'affix', 'declared_name', 'discovery_package'})
_ENUM_BASES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})

@dataclass(frozen=True, slots=True)
class _BodyMethodDecl:
    name: str
    kind: str  # 'method' | 'property'
    recv_name: str
    param_names: tuple[str, ...]
    kwonly_names: tuple[str, ...]
    has_vararg: bool
    has_kwarg: bool
    sig_params_src: str
    return_type_src: str
    body_lines: tuple[str, ...]
    body_nodes: tuple[ast.stmt, ...]
    bound_local_names: frozenset[str]
    call_args_src: str = ''
    super_attrs: tuple[str, ...] = ()
    def sig_key(self) -> tuple[str, str, tuple[str, ...], tuple[str, ...], bool, bool]:
        return (self.kind, self.recv_name, self.param_names, self.kwonly_names, self.has_vararg, self.has_kwarg)

def _fn_is_abstract(fn: ast.FunctionDef) -> bool:
    return any(_decorator_leaf_name(d) == 'abstractmethod' for d in fn.decorator_list)

def _extract_dedented_body_lines(stmts: Sequence[ast.stmt], source_lines: Sequence[str]) -> tuple[str, ...] | None:
    if not stmts: return None
    s_ln, e_ln = stmts[0].lineno, stmts[-1].end_lineno or stmts[-1].lineno
    if s_ln < 1 or e_ln > len(source_lines): return None
    raw = list(source_lines[s_ln - 1:e_ln])
    if s_ln == e_ln and ':' in raw[0] and stmts[0].col_offset > 0:
        # Handle single-line `def foo(self): return 1` where body starts on the def line (col_offset is UTF-8 byte offset)!
        raw_b = raw[0].encode('utf-8')
        tail = raw_b[stmts[0].col_offset:].decode('utf-8').strip()
        return (tail,) if tail else None
    indents = [len(ln) - len(ln.lstrip(' ')) for ln in raw if ln.strip()]
    if not indents: return None
    min_ind = min(indents)
    return tuple(ln[min_ind:] if ln.strip() else '' for ln in raw)

def _bound_names_in_fn(fn: ast.FunctionDef) -> frozenset[str]:
    names: set[str] = {a.arg for a in (*fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs)}
    if fn.args.vararg is not None: names.add(fn.args.vararg.arg)
    if fn.args.kwarg is not None: names.add(fn.args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)): names.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name: names.add(node.name)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node is not fn: names.add(node.name)
        elif isinstance(node, ast.alias): names.add(node.asname or node.name.split('.', 1)[0])
    return frozenset(names)

def _is_leaf_super_call(node: ast.Call, *, leaf_class_name: str, recv_name: str) -> bool:
    if name_id(node.func) != 'super' or node.keywords:
        return False
    if not node.args:
        return True
    if len(node.args) == 2 and leaf_class_name and recv_name:
        a0, a1 = node.args
        return isinstance(a0, ast.Name) and a0.id == leaf_class_name and isinstance(a1, ast.Name) and a1.id == recv_name
    return False

def _extract_dispatchable_method_decl(node: ast.FunctionDef, source: str, source_lines: Sequence[str], *, allow_classmethod: bool = False, allow_staticmethod: bool = False, allow_super: bool = False, leaf_class_name: str = '') -> _BodyMethodDecl | None:
    if node.name.startswith('__') and node.name.endswith('__'): return None
    args = node.args
    if args.posonlyargs: return None
    eff_decs = [d for d in node.decorator_list if _decorator_leaf_name(d) != 'override']
    kind = 'method'
    if eff_decs:
        if len(eff_decs) != 1: return None
        dec_name = _decorator_leaf_name(eff_decs[0])
        if dec_name == 'property':
            if len(args.args) != 1 or args.kwonlyargs or args.vararg or args.kwarg or args.defaults: return None
            kind = 'property'
        elif dec_name == 'classmethod' and allow_classmethod:
            if len(args.args) < 1: return None
            kind = 'classmethod'
        elif dec_name == 'staticmethod' and allow_staticmethod:
            kind = 'staticmethod'
        else:
            return None
    elif len(args.args) < 1:
        return None
    body = list(node.body)
    if len(body) >= 2 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if not (1 <= len(body) <= _MAX_BODY_METHOD_STMTS): return None
    if len(body) == 1 and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and body[0].value.value is Ellipsis:
        return None
    recv_name = '' if kind == 'staticmethod' else args.args[0].arg
    super_attr_list: list[str] = []
    valid_super_ids: set[int] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Await): return None
        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Call) and name_id(sub.value.func) == 'super':
            if not (allow_super and kind in ('method', 'property') and _is_leaf_super_call(sub.value, leaf_class_name=leaf_class_name, recv_name=recv_name)):
                return None
            if sub.end_lineno != sub.lineno or sub.end_col_offset is None or sub.value.end_lineno != sub.value.lineno or sub.value.end_col_offset is None:
                return None
            valid_super_ids.add(id(sub.value))
            if sub.attr not in super_attr_list:
                super_attr_list.append(sub.attr)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call) and name_id(sub.func) == 'super' and id(sub) not in valid_super_ids:
            return None
    if (blines := _extract_dedented_body_lines(body, source_lines)) is None: return None
    if (fmt := _format_func_params(node, source, kind=kind, uses_recv=(kind != 'staticmethod'))) is None: return None
    sig_params_src, _, call_args_src, extra_names, kwonly_names, has_vararg, has_kwarg = fmt
    ret_ann_src = _source_segment_single_line(source, node.returns) if node.returns is not None else ''
    if '\n' in ret_ann_src: ret_ann_src = ''
    return _BodyMethodDecl(name=node.name, kind=kind, recv_name=recv_name, param_names=extra_names, kwonly_names=kwonly_names, has_vararg=has_vararg, has_kwarg=has_kwarg, sig_params_src=sig_params_src, return_type_src=ret_ann_src, body_lines=blines, body_nodes=tuple(body), bound_local_names=_bound_names_in_fn(node), call_args_src=call_args_src, super_attrs=tuple(super_attr_list))


def rewrite_method_body_spans(
    mnode: ast.FunctionDef,
    source_lines: Sequence[str],
    *,
    private_idx: Mapping[str, int] | None = None,
    leaf_name: str = '',
    base_name: str = '',
    base_dispatched_methods: frozenset[str] = frozenset(),
    base_concrete_methods: frozenset[str] = frozenset(),
    anc_concrete_methods: frozenset[str] = frozenset(),
    state_field_name: str = '_state',
) -> tuple[str, ...] | None:
    """Extract dedented body lines of `mnode` with `self.<priv>` and `super().attr` rewritten in one byte-offset pass."""
    if not mnode.args.args:
        return None
    recv_name = mnode.args.args[0].arg
    stmts = list(mnode.body)
    if len(stmts) >= 2 and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
        stmts = stmts[1:]
    if not stmts:
        return None
    s_ln, e_ln = stmts[0].lineno, stmts[-1].end_lineno or stmts[-1].lineno
    if s_ln < 1 or e_ln > len(source_lines):
        return None

    replacements_by_line: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    bad = False

    def _walk_stmt(node: ast.AST) -> None:
        nonlocal bad
        if bad:
            return
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node is not mnode:
            bound_params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
            if node.args.vararg: bound_params.add(node.args.vararg.arg)
            if node.args.kwarg: bound_params.add(node.args.kwarg.arg)
            if recv_name in bound_params:
                return
        elif isinstance(node, ast.Lambda):
            bound_params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
            if node.args.vararg: bound_params.add(node.args.vararg.arg)
            if node.args.kwarg: bound_params.add(node.args.kwarg.arg)
            if recv_name in bound_params:
                return
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Call) and name_id(node.value.func) == 'super':
            if not _is_leaf_super_call(node.value, leaf_class_name=leaf_name, recv_name=recv_name):
                bad = True
                return
            if node.end_lineno != node.lineno or node.end_col_offset is None or node.value.end_lineno != node.value.lineno or node.value.end_col_offset is None:
                bad = True
                return
            attr = node.attr
            if attr in base_dispatched_methods:
                if attr in base_concrete_methods:
                    replacements_by_line[node.lineno].append((node.col_offset, node.end_col_offset, f'{recv_name}._base_{attr}'))
                elif attr in anc_concrete_methods:
                    replacements_by_line[node.lineno].append((node.value.col_offset, node.value.end_col_offset, f'super({base_name}, {recv_name})'))
                else:
                    bad = True
                    return
            elif attr in base_concrete_methods:
                replacements_by_line[node.lineno].append((node.value.col_offset, node.value.end_col_offset, recv_name))
            elif attr in anc_concrete_methods:
                replacements_by_line[node.lineno].append((node.value.col_offset, node.value.end_col_offset, f'super({base_name}, {recv_name})'))
            else:
                bad = True
                return
            return
        elif private_idx and isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == recv_name and node.attr in private_idx:
            if not isinstance(node.ctx, ast.Load):
                bad = True
                return
            if node.end_lineno != node.lineno or node.end_col_offset is None:
                bad = True
                return
            replacements_by_line[node.lineno].append((node.col_offset, node.end_col_offset, f'{recv_name}.{state_field_name}[{private_idx[node.attr]}]'))
            return
        visit_children(node, _walk_stmt)

    for st in stmts:
        _walk_stmt(st)
    if bad:
        return None

    patched_lines = list(source_lines[s_ln - 1:e_ln])
    for ln_no, spans in replacements_by_line.items():
        idx_l = ln_no - s_ln
        if not (0 <= idx_l < len(patched_lines)):
            return None
        line_bytes = patched_lines[idx_l].encode('utf-8')
        for c_s, c_e, rep in sorted(spans, key=lambda t: (t[0], t[1]), reverse=True):
            line_bytes = line_bytes[:c_s] + rep.encode('utf-8') + line_bytes[c_e:]
        patched_lines[idx_l] = line_bytes.decode('utf-8')

    if s_ln == e_ln and ':' in patched_lines[0] and stmts[0].col_offset > 0:
        raw_orig_b = source_lines[s_ln - 1].encode('utf-8')
        colon_pos = raw_orig_b.find(b':')
        if colon_pos >= 0 and stmts[0].col_offset > colon_pos:
            tail_orig = patched_lines[0].encode('utf-8')[stmts[0].col_offset:].decode('utf-8').strip()
            return (tail_orig,) if tail_orig else None
    indents = [len(ln) - len(ln.lstrip(' ')) for ln in patched_lines if ln.strip()]
    if not indents:
        return None
    min_ind = min(indents)
    return tuple(ln[min_ind:] if ln.strip() else '' for ln in patched_lines)

def _single_line_end_col(node: PositionedAstNode) -> int | None:
    end_lines, end_cols = end_line_numbers(node), end_column_offsets(node)
    return None if not end_lines or not end_cols or end_lines[0] != node.lineno else end_cols[0]

@dataclass(frozen=True, slots=True)
class _DataclassFieldDecl:
    name: str
    annotation_src: str
    normalized_type: str = ''
    default_src: str = ''
    has_default: bool = False
    kw_only: bool = False
    lineno: int = 0
    end_lineno: int = 0
    source_line: str = ''
    source_module_path: str = ''
    source_expr_nodes: tuple[ast.AST, ...] = ()
    def constructor_contract(self) -> tuple[bool, str, bool]: return (self.has_default, self.default_src, self.kw_only)
    def require_initializer_identity(self) -> None:
        if not self.default_src: return
        try: hash(ast.literal_eval(self.default_src))
        except (ValueError, TypeError) as error:
            raise NeedsInput(f'Field `{self.name}` needs the identity and descriptor/default protocol of its initializer; equal source spelling is not a proof.', NeededInput.PROOF) from error

@dataclass(frozen=True, slots=True)
class _StatefulLeafSpec(_CollapsedClassTarget):
    enum_member: str
    tag_value: str
    declared_name: str
    extra_fields: tuple[_DataclassFieldDecl, ...]
    constructor_params: tuple[_ParamSpec, ...]
    class_attrs: Mapping[str, str]
    class_attr_types: Mapping[str, str]
    class_attr_nodes: Mapping[str, ast.expr]
    is_frozen: bool
    trivial_methods: Mapping[str, TrivialReturnMethodDecl] = field(default_factory=dict)
    body_methods: Mapping[str, _BodyMethodDecl] = field(default_factory=dict)

def _is_simple_subject(expr: ast.expr) -> bool:
    while isinstance(expr, ast.Attribute): expr = expr.value
    return isinstance(expr, ast.Name)

def _is_simple_post_init(cls_node: ast.ClassDef) -> bool:
    fn = next((st for st in cls_node.body if isinstance(st, ast.FunctionDef) and st.name == '__post_init__'), None)
    if fn is None: return False
    args = fn.args
    if len(args.args) != 1 or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg: return False
    for stmt in cls_node.body:
        if isinstance(stmt, ast.AnnAssign) and _annotation_is_classvar_or_initvar(stmt.annotation):
            ann_s = ast.unparse(stmt.annotation)
            if 'InitVar' in ann_s: return False
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and node.attr in ('__name__', '__qualname__'): return False
    return True

def _leaf_extra_bases(leaf_node: ast.ClassDef, base_simple_name: str) -> tuple[ast.expr, ...] | None:
    found_base = False
    extras: list[ast.expr] = []
    for b in leaf_node.bases:
        bs = _base_simple_name(b)
        if bs == base_simple_name and not found_base:
            found_base = True
        elif bs in _REGISTERING_FAMILY_BASE_NAMES:
            return None
        else:
            extras.append(b)
    return tuple(extras) if found_base else None

def _extract_dataclass_body_parts(cls_node: ast.ClassDef, source: str) -> tuple[tuple[_DataclassFieldDecl, ...], tuple[str, ...], tuple[TrivialReturnMethodDecl, ...], tuple[_BodyMethodDecl, ...], str]:
    src_lines = source.splitlines()
    cls_kw_only = _dataclass_field_is_kw_only(cls_node)
    fields: list[_DataclassFieldDecl] = []
    methods: list[str] = []
    trivial_decls: list[TrivialReturnMethodDecl] = []
    body_decls: list[_BodyMethodDecl] = []
    for stmt in cls_node.body:
        match stmt:
            case ast.Pass() | ast.Assign(): continue
            case ast.Expr(value=ast.Constant(value=val)) if val is Ellipsis or type(val) is str: continue
            case ast.Expr(): return ((), (), (), (), f'unsupported expression statement at line {stmt.lineno}')
            case ast.AnnAssign(target=target, annotation=ann):
                if (field_name := name_id(target)) is None: return ((), (), (), (), f'non-name annotated assignment at line {stmt.lineno}')
                ann_src = _source_segment_single_line(source, ann)
                if _annotation_is_classvar_or_initvar(ann) or (field_name.startswith('__') and field_name.endswith('__')) or (ann_src and (ann_src == 'ClassVar' or ann_src.startswith('ClassVar[') or '.ClassVar[' in ann_src)): continue
                if not ann_src: return ((), (), (), (), f'multiline annotation on field `{field_name}`')
                default_src, has_default, field_kw_only = '', False, cls_kw_only
                if (opt_vals := optional_values(stmt)):
                    if not (default_src := _source_segment_single_line(source, opt_vals[0])): return ((), (), (), (), f'multiline default on field `{field_name}`')
                    has_default, field_kw_only, _ = _dataclass_rhs_flags(opt_vals[0], cls_kw_only)
                end_lines = end_line_numbers(stmt)
                fields.append(_DataclassFieldDecl(name=field_name, annotation_src=ann_src, normalized_type=_normalize_type_expr(ann), default_src=default_src, has_default=has_default, kw_only=field_kw_only, lineno=stmt.lineno, end_lineno=end_lines[0] if end_lines else stmt.lineno, source_line=src_lines[stmt.lineno - 1].strip()))
            case ast.FunctionDef():
                if (decl := extract_trivial_return_method_decl(stmt, source)) is not None: trivial_decls.append(decl)
                elif (bdecl := _extract_dispatchable_method_decl(stmt, source, src_lines)) is not None: body_decls.append(bdecl)
                else: methods.append(stmt.name)
            case ast.AsyncFunctionDef(): methods.append(stmt.name)
            case _: return ((), (), (), (), f'unsupported statement `{type(stmt).__name__}` in class body')
    if len(body_decls) > _MAX_BODY_METHODS_PER_LEAF:
        methods.extend(d.name for d in body_decls)
        body_decls.clear()
    return (tuple(fields), tuple(methods), tuple(trivial_decls), tuple(body_decls), '')

def _class_has_dataclass_flag(cls_node: ast.ClassDef, flag: str) -> bool:
    for dec in cls_node.decorator_list:
        if isinstance(dec, ast.Call):
            for kw in dec.keywords:
                if kw.arg == flag and isinstance(kw.value, ast.Constant) and type(kw.value.value) is bool: return kw.value.value
    return False

def _class_is_frozen_dataclass(cls_node: ast.ClassDef) -> bool:
    return _class_has_dataclass_flag(cls_node, 'frozen')

def _partition_base_body(body: Sequence[ast.stmt], src_lines: Sequence[str], cls_kw_only: bool, *, skip_methods: frozenset[str] = frozenset()) -> tuple[list[str], list[str], list[str], list[str]]:
    doc_lines, other_lines, req_lines, opt_lines = [], [], [], []
    for idx, stmt in enumerate(body):
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in skip_methods: continue
        chunk = list(src_lines[stmt.lineno - 1:stmt.end_lineno or stmt.lineno])
        match stmt:
            case ast.Pass(): continue
            case ast.Expr(value=ast.Constant(value=val)) if val is Ellipsis: continue
            case ast.Expr(value=ast.Constant(value=str())) if idx == 0: doc_lines.extend(chunk)
            case ast.AnnAssign(target=target, annotation=ann) if name_id(target) is not None and not _annotation_is_classvar_or_initvar(ann):
                has_def = _dataclass_rhs_flags(opt_vals[0], cls_kw_only)[0] if (opt_vals := optional_values(stmt)) else False
                (opt_lines if has_def else req_lines).extend(chunk)
            case _: other_lines.extend(chunk)
    return (doc_lines, other_lines, req_lines, opt_lines)

def _flatten_union_expr_nodes(expr: ast.expr) -> tuple[bool, list[ast.expr]] | None:
    match expr:
        case ast.BinOp(op=ast.BitOr(), left=left, right=right):
            arms: list[ast.expr] = []
            for side in (left, right):
                if (nested := _flatten_union_expr_nodes(side)) is not None and nested[0]: arms.extend(nested[1])
                else: arms.append(side)
            return (True, arms)
        case ast.Subscript(value=val, slice=sl) if name_id(val) == 'Union' or (isinstance(val, ast.Attribute) and val.attr == 'Union'):
            return (False, list(sl.elts) if isinstance(sl, ast.Tuple) else [sl])
    return None

def _expr_is_pure_type_union_with_leaf(expr: ast.expr, leaf_names: frozenset[str]) -> bool:
    return (fl := _flatten_union_expr_nodes(expr)) is not None and any((m := name_id(arm)) is not None and m in leaf_names for arm in fl[1])

def _find_open_paren_after_name(source_lines: Sequence[str], lineno: int, end_col: int) -> int | None:
    if not (1 <= lineno <= len(source_lines)): return None
    tail = source_lines[lineno - 1][end_col:]
    return end_col + (len(tail) - len(stripped)) + 1 if (stripped := tail.lstrip(' \t')).startswith('(') else None

def _deduce_variant_class_name(base_name: str, bound_names: frozenset[str]) -> str:
    for candidate in (f'{base_name}Variant', f'{base_name}Leaf', f'{base_name}Entry'):
        if candidate not in bound_names: return candidate
    idx = 2
    while f'{base_name}Variant{idx}' in bound_names: idx += 1
    return f'{base_name}Variant{idx}'

def _stateful_leaf_ref_rewriter(root: ast.AST, *, specs_by_leaf: Mapping[str, _StatefulLeafSpec], all_collapsed_leaves: frozenset[str], excluded_class_ids: frozenset[int], source: str, base_name: str, kind_enum_name: str, kind_field_name: str, kind_attr_names: frozenset[str] = frozenset()):
    source_lines = source.splitlines()
    leaf_keys = frozenset(specs_by_leaf)
    annotation_depth = 0
    span_edits: list[_TextSpanEdit] = []
    needs_base_import = needs_kind_import = False
    rewritten_leaves: set[str] = set()
    unsafe_reason = ''
    def _rewrite_type_expr(expr: ast.expr) -> None:
        nonlocal annotation_depth
        annotation_depth += 1
        try: _visit(expr)
        finally: annotation_depth -= 1
    def _try_rewrite_union_annotation(node: ast.expr) -> bool:
        nonlocal needs_base_import, unsafe_reason
        if annotation_depth <= 0 or (flattened := _flatten_union_expr_nodes(node)) is None: return False
        is_pipe, arms = flattened
        has_leaf = seen_base = False
        rewritten_arms: list[str] = []
        for arm in arms:
            if (arm_name := name_id(arm)) is not None and arm_name in leaf_keys:
                has_leaf = True
                rewritten_leaves.add(arm_name)
                if not seen_base:
                    rewritten_arms.append(base_name)
                    seen_base = True
            else:
                if not (arm_src := _source_segment_single_line(source, arm)):
                    unsafe_reason = f'multiline union annotation at line {node.lineno} cannot be safely rewritten.'
                    return True
                if arm_src == base_name:
                    if not seen_base:
                        rewritten_arms.append(arm_src)
                        seen_base = True
                else: rewritten_arms.append(arm_src)
        if not has_leaf: return False
        if _single_line_end_col(node) is None:
            unsafe_reason = f'multiline union annotation at line {node.lineno} cannot be safely rewritten.'
            return True
        replacement = rewritten_arms[0] if len(rewritten_arms) == 1 else ' | '.join(rewritten_arms) if is_pipe else f"Union[{', '.join(rewritten_arms)}]"
        span_edits.append(_TextSpanEdit.for_node(node, replacement))
        needs_base_import = True
        return True
    def _rewrite_isinstance_call(node: ast.Call) -> bool:
        nonlocal needs_base_import, needs_kind_import, unsafe_reason
        if len(node.args) != 2 or node.keywords: return False
        subject_expr, classinfo = node.args
        if isinstance(classinfo, ast.Name) and classinfo.id in leaf_keys: target_names, other_exprs = [classinfo.id], []
        elif isinstance(classinfo, ast.Tuple):
            target_names = [n for e in classinfo.elts if (n := name_id(e)) is not None and n in leaf_keys]
            other_exprs = [e for e in classinfo.elts if not ((n := name_id(e)) is not None and n in leaf_keys)]
        else: return False
        if not target_names: return False
        if _single_line_end_col(node) is None:
            unsafe_reason = f'multiline `isinstance(...)` at line {node.lineno} cannot be safely rewritten.'
            return True
        if not _is_simple_subject(subject_expr):
            unsafe_reason = f'`isinstance(...)` at line {node.lineno} tests a non-trivial expression; bind it to a local variable first.'
            return True
        subj_src = _source_segment_single_line(source, subject_expr)
        _visit(subject_expr)
        for other in other_exprs: _visit(other)
        if unsafe_reason: return True
        rewritten_leaves.update(target_names)
        needs_base_import = True
        if frozenset(target_names) >= all_collapsed_leaves and not other_exprs: replacement = f'isinstance({subj_src}, {base_name})'
        else:
            needs_kind_import = True
            if len(target_names) == 1: kind_check = f'(isinstance({subj_src}, {base_name}) and {subj_src}.{kind_field_name} is {kind_enum_name}.{specs_by_leaf[target_names[0]].enum_member})'
            else: kind_check = f"(isinstance({subj_src}, {base_name}) and {subj_src}.{kind_field_name} in ({', '.join(f'{kind_enum_name}.{specs_by_leaf[n].enum_member}' for n in target_names)}))"
            if other_exprs:
                other_segs = [_source_segment_single_line(source, e) for e in other_exprs]
                other_check = f'isinstance({subj_src}, {other_segs[0]})' if len(other_segs) == 1 else f"isinstance({subj_src}, ({', '.join(other_segs)}))"
                replacement = f'({kind_check} or {other_check})'
            else: replacement = kind_check
        span_edits.append(_TextSpanEdit.for_node(node, replacement))
        return True
    def _rewrite_leaf_application(node: ast.Call | ast.MatchClass, ident: str, head_node: ast.expr, pos_items: Sequence[ast.AST], kw_items: Sequence[ast.AST], label: str) -> None:
        nonlocal needs_base_import, needs_kind_import, unsafe_reason
        spec = specs_by_leaf[ident]
        pos_params = tuple(p.name for p in spec.constructor_params if not p.kw_only)
        if len(pos_items) > len(pos_params):
            unsafe_reason = f'positional {label} `{ident}(...)` at line {node.lineno} has {len(pos_items)} item(s) but only {len(pos_params)} positional param(s) known.'
            return
        for item in (*pos_items, *kw_items): _visit(item)
        if unsafe_reason: return
        rewritten_leaves.add(ident)
        needs_base_import = needs_kind_import = True
        kind_arg = f'{kind_field_name}={kind_enum_name}.{spec.enum_member}'
        if not pos_items and not kw_items:
            if (end_col := _single_line_end_col(node)) is None:
                unsafe_reason = f'multiline empty {label} `{ident}()` at line {node.lineno} cannot be rewritten.'
                return
            span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, end_col, f'{base_name}({kind_arg})'))
            return
        if (open_end := _find_open_paren_after_name(source_lines, head_node.lineno, head_node.col_offset + len(ident))) is None:
            unsafe_reason = f'{label} `{ident}(...)` at line {node.lineno} has unexpected syntax.'
            return
        span_edits.append(_TextSpanEdit(head_node.lineno, head_node.col_offset, open_end, f'{base_name}({kind_arg}, '))
        span_edits.extend(_TextSpanEdit(item.lineno, item.col_offset, item.col_offset, f'{pname}=') for pname, item in zip(pos_params, pos_items, strict=False))
    def _visit(node: ast.AST) -> None:
        nonlocal needs_base_import, unsafe_reason
        match node:
            case ast.ClassDef():
                if id(node) in excluded_class_ids: return
                for child in (*node.decorator_list, *node.bases, *(kw.value for kw in node.keywords), *node.body): _visit(child)
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                for dec in node.decorator_list: _visit(dec)
                for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)):
                    for ann in declared_annotations(arg): _rewrite_type_expr(ann)
                for ret_ann in declared_annotations(node): _rewrite_type_expr(ret_ann)
                for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): _visit(default)
                for stmt in node.body: _visit(stmt)
            case ast.AnnAssign():
                _visit(node.target)
                _rewrite_type_expr(node.annotation)
                for val in optional_values(node):
                    (_rewrite_type_expr if _expr_is_pure_type_union_with_leaf(val, leaf_keys) else _visit)(val)
            case ast.TypeAlias(): _rewrite_type_expr(node.value)
            case ast.Assign():
                for tgt in node.targets: _visit(tgt)
                (_rewrite_type_expr if _expr_is_pure_type_union_with_leaf(node.value, leaf_keys) else _visit)(node.value)
            case ast.BinOp() | ast.Subscript():
                if not _try_rewrite_union_annotation(node): visit_children(node, _visit)
            case ast.Call():
                if (func_name := name_id(node.func)) == 'isinstance' and _rewrite_isinstance_call(node): return
                if func_name is not None and func_name in specs_by_leaf:
                    if any(isinstance(arg, ast.Starred) for arg in node.args):
                        unsafe_reason = f'starred positional call `{func_name}(*...)` at line {node.lineno} cannot be rewritten safely.'
                        return
                    _rewrite_leaf_application(node, func_name, node.func, node.args, [kw.value for kw in node.keywords], 'call')
                    return
                visit_children(node, _visit)
            case ast.Attribute(value=ast.Name(id=ident), attr=attr) if ident in specs_by_leaf and attr in kind_attr_names and is_load_context(node.ctx):
                rewritten_leaves.add(ident)
                needs_kind_import = True
                span_edits.append(_TextSpanEdit(node.value.lineno, node.value.col_offset, node.value.col_offset + len(ident), f'{kind_enum_name}.{specs_by_leaf[ident].enum_member}'))
            case ast.MatchClass():
                if (cls_name := name_id(node.cls)) is not None and cls_name in specs_by_leaf:
                    _rewrite_leaf_application(node, cls_name, node.cls, node.patterns, node.kwd_patterns, 'match pattern')
                    return
                visit_children(node, _visit)
            case ast.Name():
                if node.id not in specs_by_leaf: return
                if not is_load_context(node.ctx):
                    unsafe_reason = f'`{node.id}` is rebound at line {node.lineno} and cannot be safely collapsed.'
                    return
                if annotation_depth > 0:
                    rewritten_leaves.add(node.id)
                    needs_base_import = True
                    span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(node.id), base_name))
                    return
                unsafe_reason = f'bare runtime class reference `{node.id}` at line {node.lineno} (outside annotation, constructor, `isinstance`, or `match`).'
            case _: visit_children(node, _visit)
    _visit(root)
    return (unsafe_reason, span_edits, needs_kind_import, needs_base_import)

def _render_tag_enum_lines(*, base_indent: str, kind_enum_name: str, specs: Sequence[_StatefulLeafSpec], class_attr_order: Sequence[str], class_attr_types: Mapping[str, str], trivial_method_order: Sequence[str], trivial_method_meta: Mapping[str, tuple[TrivialReturnMethodDecl, bool, bool]], needs_declared_name: bool = False) -> list[str]:
    bi = base_indent + '    '
    slots: list[str] = [*(['declared_name'] if needs_declared_name else []), *class_attr_order, *(f'_m_{m}' for m in trivial_method_order)]
    out = [f'{base_indent}class {kind_enum_name}(Enum):']
    if not slots:
        out.extend(f'{bi}{s.enum_member} = {s.tag_value!r}' for s in specs)
        return out
    eff_anns = dict(class_attr_types)
    if needs_declared_name: eff_anns.setdefault('declared_name', 'str')
    def _slot_val(sp: _StatefulLeafSpec, slot: str) -> str:
        if needs_declared_name and slot == 'declared_name': return repr(sp.declared_name)
        if slot.startswith('_m_'):
            mname = slot[3:]
            meta, all_def, all_const = trivial_method_meta[mname]
            if mname not in sp.trivial_methods: return 'None'
            decl = sp.trivial_methods[mname]
            if all_def and all_const: return decl.return_expr_src
            lp = decl.lambda_params_src
            if meta.uses_recv and not decl.uses_recv:
                r = decl.recv_name or 'self'
                lp = f'{r}, {lp}' if lp else r
            return f'lambda {lp}: {decl.return_expr_src}' if lp else f'lambda: {decl.return_expr_src}'
        return sp.class_attrs[slot]
    for s in specs:
        vals = ', '.join(_slot_val(s, slot) for slot in slots)
        out.append(f'{bi}{s.enum_member} = ({s.tag_value!r}, {vals})')
    init_params = ['self', '_key: str', *(f'{a}: {ann}' if (ann := eff_anns.get(a, '')) else a for a in slots)]
    out.append(f"{bi}def __init__({', '.join(init_params)}) -> None:")
    if len(slots) == 1:
        out.append(f'{bi}    self.{slots[0]} = {slots[0]}')
    else:
        out.append(f"{bi}    {', '.join(f'self.{a}' for a in slots)} = {', '.join(slots)}")
    return out

def _render_owner_forwarding_lines(*, body_indent: str, kind_field_name: str, kind_enum_name: str, specs: Sequence[_StatefulLeafSpec], class_attr_order: Sequence[str], class_attr_types: Mapping[str, str], trivial_method_order: Sequence[str], trivial_method_meta: Mapping[str, tuple[TrivialReturnMethodDecl, bool, bool]], body_method_order: Sequence[str] = (), body_method_meta: Mapping[str, tuple[_BodyMethodDecl, bool, ast.FunctionDef | None]] = (), base_fn_by_name: Mapping[str, ast.FunctionDef] = (), base_source: str = '', inline_default_trivial: frozenset[str] = frozenset(), include_partial: bool, needs_declared_name: bool = False) -> list[str]:
    out: list[str] = []
    if needs_declared_name:
        if 'declared_name' in base_fn_by_name:
            out.extend([f'{body_indent}@property', f'{body_indent}def declared_name(self) -> str: return self.{kind_field_name}.declared_name'])
        else:
            out.append(f'{body_indent}declared_name = property(lambda self: self.{kind_field_name}.declared_name)')
    for attr in class_attr_order:
        if (bfn := base_fn_by_name.get(attr)) is not None:
            ret_ann = f' -> {_source_segment_single_line(base_source, bfn.returns)}' if bfn.returns is not None and base_source else (f' -> {t}' if (t := class_attr_types.get(attr, '')) else '')
            out.extend([f'{body_indent}@property', f'{body_indent}def {attr}(self){ret_ann}: return self.{kind_field_name}.{attr}'])
        else:
            out.append(f'{body_indent}{attr} = property(lambda self: self.{kind_field_name}.{attr})')
    for mname in trivial_method_order:
        if mname in inline_default_trivial: continue
        meta, all_def, all_const = trivial_method_meta[mname]
        if not all_def and not include_partial: continue
        ret_ann = f' -> {meta.return_type_src}' if meta.return_type_src else ''
        prefix = '' if meta.is_void_expr else 'return '
        if meta.kind == 'property':
            out.append(f'{body_indent}@property')
            if all_def:
                out.append(f'{body_indent}def {mname}(self){ret_ann}: return self.{kind_field_name}._m_{mname}' if all_const else f'{body_indent}def {mname}(self){ret_ann}: {prefix}self.{kind_field_name}._m_{mname}({meta.call_args_src})')
            else:
                out.append(f'{body_indent}def {mname}(self){ret_ann}: return super().{mname} if (fn := self.{kind_field_name}._m_{mname}) is None else fn({meta.call_args_src})')
        else:
            params_str = f'self, {meta.sig_params_src}' if meta.sig_params_src else 'self'
            super_call_parts = [*meta.param_names, *(f'*{meta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_vararg), *(f'{k}={k}' for k in meta.kwonly_names), *(f'**{meta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if meta.has_kwarg)]
            super_args = ', '.join(super_call_parts)
            if all_def:
                out.append(f'{body_indent}def {mname}({params_str}){ret_ann}: return self.{kind_field_name}._m_{mname}' if all_const else f'{body_indent}def {mname}({params_str}){ret_ann}: {prefix}self.{kind_field_name}._m_{mname}({meta.call_args_src})')
            elif meta.is_void_expr:
                out.append(f'{body_indent}def {mname}({params_str}){ret_ann}:')
                out.append(f'{body_indent}    if (fn := self.{kind_field_name}._m_{mname}) is None: super().{mname}({super_args})')
                out.append(f'{body_indent}    else: fn({meta.call_args_src})')
            else:
                out.append(f'{body_indent}def {mname}({params_str}){ret_ann}: return super().{mname}({super_args}) if (fn := self.{kind_field_name}._m_{mname}) is None else fn({meta.call_args_src})')
    base_src_lines = base_source.splitlines() if base_source else ()
    for mname in body_method_order:
        bmeta, all_def, bfn_default = body_method_meta[mname]
        if bmeta.kind == 'property': out.append(f'{body_indent}@property')
        if (bfn := base_fn_by_name.get(mname)) is not None and base_source and (bfmt := _format_func_params(bfn, base_source, kind=bmeta.kind, uses_recv=True)) is not None and (bfmt[3], bfmt[4], bfmt[5], bfmt[6]) == (bmeta.param_names, bmeta.kwonly_names, bmeta.has_vararg, bmeta.has_kwarg):
            sig_p = f'{bmeta.recv_name}, {bfmt[0]}' if bfmt[0] else bmeta.recv_name
            ret_s = _source_segment_single_line(base_source, bfn.returns) if bfn.returns is not None else bmeta.return_type_src
            ret_ann = f' -> {ret_s}' if ret_s and '\n' not in ret_s else ''
        else:
            sig_p = f'{bmeta.recv_name}, {bmeta.sig_params_src}' if bmeta.sig_params_src else bmeta.recv_name
            ret_ann = f' -> {bmeta.return_type_src}' if bmeta.return_type_src else ''
        out.append(f'{body_indent}def {mname}({sig_p}){ret_ann}:')
        out.append(f'{body_indent}    match {bmeta.recv_name}.{kind_field_name}:')
        for sp in specs:
            if mname not in sp.body_methods: continue
            bd = sp.body_methods[mname]
            out.append(f'{body_indent}        case {kind_enum_name}.{sp.enum_member}:')
            for bl in bd.body_lines:
                out.append(f'{body_indent}            {bl}' if bl else '')
        if not all_def:
            out.append(f'{body_indent}        case _:')
            if bfn_default is not None and (def_lines := _extract_dedented_body_lines(bfn_default.body[1:] if len(bfn_default.body) >= 2 and isinstance(bfn_default.body[0], ast.Expr) and isinstance(bfn_default.body[0].value, ast.Constant) and isinstance(bfn_default.body[0].value.value, str) else bfn_default.body, base_src_lines)):
                for dl in def_lines:
                    out.append(f'{body_indent}            {dl}' if dl else '')
            else:
                super_call_parts = [*bmeta.param_names, *(f'*{bmeta.sig_params_src.split("*", 1)[1].split(",", 1)[0].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_vararg), *(f'{k}={k}' for k in bmeta.kwonly_names), *(f'**{bmeta.sig_params_src.rsplit("**", 1)[1].split(":", 1)[0].strip()}' for _ in (1,) if bmeta.has_kwarg)]
                s_call = f'super().{mname}' if bmeta.kind == 'property' else f"super().{mname}({', '.join(super_call_parts)})"
                out.append(f'{body_indent}            return {s_call}')
        else:
            out.append(f'{body_indent}        case _:')
            out.append(f'{body_indent}            raise AssertionError(f"Unhandled {{{bmeta.recv_name}.{kind_field_name}!r}}")')
    return out

@dataclass(frozen=True, kw_only=True)
class CollapseStatefulLeavesToEnumOperation(RepositorySourceReprovedOperation):
    subclasses: tuple[SourceRewriteTarget, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        linearized_mro = snapshot.class_overlap_verdicts.linearized(base.symbol)
        uses_df = any(ast.unparse(b).split('[', 1)[0].rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember') for b in base.node.bases) or any(sym.rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember') or ((af := index.classes_by_symbol.get(sym)) is not None and any(rb.rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember') for rb in af.declared_base_names)) for sym in linearized_mro)
        if (kw_refusal := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=uses_df)):
            raise NeedsInput(f'`{base.qualname}` {kw_refusal}', NeededInput.PROOF)
        for reason in (_registered_family_refusal_reason(snapshot, base, allow_declared_family=True), _open_extension_ancestor_refusal_reason(snapshot, base)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
        for anc_sym in linearized_mro:
            if (anc_facts := index.classes_by_symbol.get(anc_sym)) is None:
                if anc_sym in ('builtins.object', 'abc.ABC', 'typing.Generic'): continue
                if anc_sym.rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember'):
                    uses_df = True
                    continue
                raise NeedsInput(f'Inherited provider `{anc_sym}` needs its complete constructor and record protocol before adding a tag.', NeededInput.PROOF)
            anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
            for hook in ('__init__', '__new__', '__post_init__'):
                if hook in anc_facts.method_names:
                    if hook == '__post_init__' and _is_simple_post_init(anc_cls.node): continue
                    raise NeedsInput(f'`{anc_facts.qualname}.{hook}` needs its complete constructor binding proof before adding a tag.', NeededInput.PROOF)
            if (anc_leaf := anc_facts.simple_name) in ('DeclaredFamily', 'FamilyMember'):
                uses_df = True
                continue
            NeedsInput.fail_if(anc_leaf in _ENUM_BASES, f'`{base.qualname}` already inherits from `{anc_leaf}`.', NeededInput.PROOF)
            NeedsInput.fail_if(_node_accesses_subclasses_dunder(anc_cls.node), f'`{anc_cls.qualname}` calls `.__subclasses__()`; collapsing leaves would break discovery.', NeededInput.PROOF)
            NeedsInput.fail_if(any(isinstance(s, ast.FunctionDef) and s.name == '__init_subclass__' for s in anc_cls.node.body) and not _ancestor_init_subclass_is_non_enumerating(snapshot, anc_sym), f'`{anc_cls.qualname}` defines `__init_subclass__`; collapsing leaves would break registration.', NeededInput.PROOF)
        all_direct_syms = sorted((sym for sym in index.children_by_symbol.get(base.symbol, ()) if sym != base.symbol and sym in index.classes_by_symbol), key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line))
        leaf_objs = tuple(OverlapClass.require(snapshot, tgt) for tgt in self.subclasses) if self.subclasses else tuple(OverlapClass.for_symbol(snapshot, sym) for sym in all_direct_syms)
        is_subset = bool(self.subclasses) and frozenset(leaf.symbol for leaf in leaf_objs) < frozenset(all_direct_syms)
        if len(leaf_objs) < 2: raise NeedsInput(f'`{base.qualname}` needs at least 2 thin leaf subclasses (found {len(leaf_objs)}).', NeededInput.PROOF)
        base_has_dc_mro = any(sym in index.classes_by_symbol and _has_dataclass_decorator(OverlapClass.for_symbol(snapshot, sym).node) for sym in linearized_mro)
        base_params = _dataclass_params_for_class(snapshot, base) if base_has_dc_mro else ()
        base_param_names = frozenset(p.name for p in base_params)
        if not is_subset and not base_params and all((not _has_dataclass_decorator(leaf.node) or _is_zero_field_dataclass_leaf(leaf.node, _extract_class_body_attrs(leaf.node, parsed_by_path[leaf.file_path].source))) and not _extract_dataclass_body_parts(leaf.node, parsed_by_path[leaf.file_path].source)[3] for leaf in leaf_objs):
            try: return CollapseHollowHierarchyToEnumOperation(target=self.target, rationale=self.rationale).source_edits_from_snapshot(snapshot)
            except NeedsInput: pass
        used_df_apis: frozenset[str] = frozenset()
        if uses_df:
            raise NeedsInput(f'`{base.qualname}` inherits `DeclaredFamily`; collapse via `collapse-family-to-instances` to preserve `members_with`/`member_named` registration.', NeededInput.PROOF)
        raw_leaf_info: list[tuple[OverlapClass, ParsedModule, tuple[_DataclassFieldDecl, ...], tuple[_ParamSpec, ...], Mapping[str, str], Mapping[str, str], Mapping[str, ast.expr], bool, dict[str, TrivialReturnMethodDecl], dict[str, _BodyMethodDecl]]] = []
        class_attr_order: list[str] = []
        class_attr_types: dict[str, str] = {}
        all_non_dc_class_attr = True
        base_attr_ext = _extract_class_body_attrs(base.node, base_parsed.source)
        common_extra_bases_src: tuple[str, ...] | None = None
        common_extra_base_nodes: tuple[ast.expr, ...] = ()
        common_extra_base_file: str = ''
        for leaf in leaf_objs:
            NeedsInput.fail_if(index.descendant_symbols(leaf.symbol), f'Leaf `{leaf.qualname}` has subclasses; collapse or flatten them first.', NeededInput.PROOF)
            extras = _leaf_extra_bases(leaf.node, base.facts.simple_name)
            NeedsInput.fail_if(extras is None, f'Leaf `{leaf.qualname}` has incompatible base list; cannot collapse into single owner.', NeededInput.PROOF)
            assert extras is not None
            extras_src = tuple(ast.unparse(b) for b in extras)
            if common_extra_bases_src is None:
                common_extra_bases_src = extras_src
                common_extra_base_nodes = extras
                common_extra_base_file = leaf.file_path
            elif extras_src != common_extra_bases_src:
                raise NeedsInput(f'Leaf `{leaf.qualname}` has different extra bases {extras_src} vs {common_extra_bases_src}.', NeededInput.PROOF)
            if (leaf_kw_refusal := _class_keyword_refusal_reason(leaf.node, allow_standard_metaclass=False, allow_declared_name=uses_df)): raise NeedsInput(f'Leaf `{leaf.qualname}` {leaf_kw_refusal}', NeededInput.PROOF)
            NeedsInput.fail_if((reg_reason := _registered_family_refusal_reason(snapshot, leaf, allow_declared_family=True)), reg_reason, NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if((open_reason := _open_extension_ancestor_refusal_reason(snapshot, leaf)), open_reason, NeededInput.SOURCE_CHANGE)
            leaf_parsed = parsed_by_path[leaf.file_path]
            NeedsInput.fail_if((str_reason := _string_import_refusal_reason(snapshot, leaf_parsed.module_name, leaf.facts.simple_name)), str_reason, NeededInput.PROOF)
            fields, methods, trivial_decls, body_decls, unsupported = _extract_dataclass_body_parts(leaf.node, leaf_parsed.source)
            NeedsInput.fail_if(unsupported, f'Leaf `{leaf.qualname}` has {unsupported}.', NeededInput.PROOF)
            if methods: raise NeedsInput(f"Leaf `{leaf.qualname}` defines method(s) {', '.join(methods)}; lift shared behavior to base before collapsing.", NeededInput.PROOF)
            leaf_is_dc = _has_dataclass_decorator(leaf.node)
            if leaf_is_dc:
                all_non_dc_class_attr = False
                NeedsInput.fail_if((overridden := tuple(f.name for f in fields if f.name in base_param_names)), f'Leaf `{leaf.qualname}` overrides inherited fields {overridden}; the renderer retains the base declarations, so their variant-specific descriptor/default contracts need a preservation proof.', NeededInput.PROOF)
                if len((extra_fields := tuple(f for f in fields if f.name not in base_param_names))) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS:
                    raise NeedsInput(f'Leaf `{leaf.qualname}` declares {len(extra_fields)} extra fields (max {_MAX_STATEFUL_LEAF_EXTRA_FIELDS}).', NeededInput.PROOF)
                dc_field_names = {f.name for f in fields}
            else:
                unconstructed = tuple(f for f in fields if not f.has_default)
                NeedsInput.fail_if(bool(unconstructed), f'Leaf `{leaf.qualname}` needs its actual dataclass constructor, equality and mutability metadata before tagging; annotations alone do not declare instance fields or generated methods.', NeededInput.PROOF)
                extra_fields = ()
                dc_field_names = set()
            attr_ext = _extract_class_body_attrs(leaf.node, leaf_parsed.source)
            leaf_class_attrs: dict[str, str] = {}
            leaf_class_attr_types: dict[str, str] = {}
            leaf_class_attr_nodes: dict[str, ast.expr] = {}
            for attr_name in attr_ext.attr_order:
                if attr_name in dc_field_names: continue
                NeedsInput.fail_if(attr_name not in attr_ext.attr_values or not attr_ext.attr_is_pure.get(attr_name, False), f'Leaf `{leaf.qualname}` has non-constant class attribute `{attr_name}`.', NeededInput.SOURCE_CHANGE)
                leaf_class_attrs[attr_name] = attr_ext.attr_values[attr_name]
                if attr_name in attr_ext.attr_nodes: leaf_class_attr_nodes[attr_name] = attr_ext.attr_nodes[attr_name]
                if (ann_t := attr_ext.attr_annotations.get(attr_name, '')):
                    leaf_class_attr_types[attr_name] = ann_t
                    class_attr_types.setdefault(attr_name, ann_t)
                if attr_name not in class_attr_order: class_attr_order.append(attr_name)
            ctor_params = _dataclass_params_for_class(snapshot, leaf) if leaf_is_dc else base_params
            is_frz = _class_is_frozen_dataclass(leaf.node) if leaf_is_dc else True
            raw_leaf_info.append((leaf, leaf_parsed, extra_fields, ctor_params, leaf_class_attrs, leaf_class_attr_types, leaf_class_attr_nodes, is_frz, {d.name: d for d in trivial_decls}, {d.name: d for d in body_decls}))
        if common_extra_bases_src:
            is_subset = True
        if is_subset and len(leaf_objs) < 3:
            raise NeedsInput(f'`{base.qualname}` subset collapse creates 2 classes (Kind + Variant) and needs at least 3 thin leaves to reduce class count (found {len(leaf_objs)}).', NeededInput.PROOF)
        if not all_non_dc_class_attr and any(not _has_dataclass_decorator(info[0].node) for info in raw_leaf_info):
            non_dc = next(info[0] for info in raw_leaf_info if not _has_dataclass_decorator(info[0].node))
            raise NeedsInput(f'Leaf `{non_dc.qualname}` mixes non-dataclass class-attribute leaves with `@dataclass` leaves.', NeededInput.PROOF)
        mro_default_attr_vals: dict[str, str] = {}
        mro_default_attr_anns: dict[str, str] = {}
        mro_default_attr_nodes: dict[str, tuple[str, ast.expr]] = {}
        base_trivial_methods: dict[str, TrivialReturnMethodDecl] = {}
        proper_anc_method_names: set[str] = set()
        for anc_sym in reversed(linearized_mro):
            if anc_sym not in index.classes_by_symbol: continue
            anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
            anc_src = parsed_by_path[anc_cls.file_path].source
            anc_ext = _extract_class_body_attrs(anc_cls.node, anc_src)
            for aname in anc_ext.attr_order:
                if aname in anc_ext.attr_values and anc_ext.attr_is_pure.get(aname, False):
                    mro_default_attr_vals[aname] = anc_ext.attr_values[aname]
                    if aname in anc_ext.attr_nodes: mro_default_attr_nodes[aname] = (anc_cls.file_path, anc_ext.attr_nodes[aname])
                if (aann := anc_ext.attr_annotations.get(aname, '')):
                    mro_default_attr_anns[aname] = aann
            for mfn in anc_ext.methods:
                if anc_sym != base.symbol: proper_anc_method_names.add(mfn.name)
                if isinstance(mfn, ast.FunctionDef) and (bdecl := extract_trivial_return_method_decl(mfn, anc_src)) is not None:
                    base_trivial_methods[bdecl.name] = bdecl
        for attr_name in class_attr_order:
            for info in raw_leaf_info:
                if attr_name not in info[4]:
                    if attr_name in mro_default_attr_vals:
                        info[4][attr_name] = mro_default_attr_vals[attr_name]  # type: ignore[index]
                        if attr_name not in class_attr_types and (bann := mro_default_attr_anns.get(attr_name, '')):
                            class_attr_types[attr_name] = bann
                    else:
                        raise NeedsInput(f'Class attribute `{attr_name}` is not defined on all collapsed leaves of `{base.qualname}`.', NeededInput.PROOF)
        affix = _extract_affix_keyword(base.node) if uses_df else ''
        if len((member_name_map := _derive_member_names(tuple(info[0].facts.simple_name for info in raw_leaf_info), base.facts.simple_name, affix))) != len(raw_leaf_info):
            raise NeedsInput(f'Could not derive unique Enum member names for leaves of `{base.qualname}`.', NeededInput.PROOF)
        specs = tuple(_StatefulLeafSpec(cls_obj=leaf, module_name=lp.module_name, enum_member=(mn := member_name_map[leaf.facts.simple_name]), tag_value=mn.lower(), declared_name=_extract_declared_name(leaf.node, leaf.facts.simple_name, affix, _extract_class_body_attrs(leaf.node, lp.source)), extra_fields=ef, constructor_params=cp, class_attrs=ca, class_attr_types=ct, class_attr_nodes=cn, is_frozen=frz, trivial_methods=tm, body_methods=bm) for leaf, lp, ef, cp, ca, ct, cn, frz, tm, bm in raw_leaf_info)
        first_leaf = specs[0]
        first_schema = tuple(d.name for d in first_leaf.extra_fields)
        for sp in specs[1:]:
            if (schema := tuple(d.name for d in sp.extra_fields)) != first_schema:
                raise NeedsInput(f'`{first_leaf.simple_name}` declares payload fields {first_schema}, but `{sp.simple_name}` declares {schema}; one tagged owner would erase per-variant field presence or order. Keep the nominal variants.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(sp.is_frozen != first_leaf.is_frozen, f'`{first_leaf.simple_name}` and `{sp.simple_name}` have different dataclass mutability contracts; one owner cannot preserve both.', NeededInput.SOURCE_CHANGE)
        field_order: list[str] = []
        decls_by_field: dict[str, list[tuple[_StatefulLeafSpec, _DataclassFieldDecl]]] = defaultdict(list)
        for sp in specs:
            for fdecl in sp.extra_fields:
                if fdecl.name not in decls_by_field: field_order.append(fdecl.name)
                decls_by_field[fdecl.name].append((sp, fdecl))
        unified_fields: list[_DataclassFieldDecl] = []
        receiver_types = snapshot.retained_operation_derivation((DeclaredReceiverTyping, 'builtins'), lambda: DeclaredReceiverTyping.from_modules(ParsedModuleSet.of(snapshot.parsed_modules)).scanned_instance_typing(allowed_stub_roots=frozenset({'builtins'}))) if field_order else None
        for fname in field_order:
            assert receiver_types is not None
            entries = decls_by_field[fname]
            first_spec, first_decl = entries[0]
            for _, declaration in entries: declaration.require_initializer_identity()
            if not (first_type := receiver_types.member_read(first_spec.cls_obj.symbol, fname, DeclaredInstance((first_spec.cls_obj.symbol,)))).declared_items():
                raise NeedsInput(f'Field `{first_spec.simple_name}.{fname}` needs its declared type identity before sharing an annotation.', NeededInput.PROOF)
            for other_spec, other_decl in entries[1:]:
                if first_decl.normalized_type != other_decl.normalized_type:
                    raise NeedsInput(f'Field `{fname}` has incompatible types across leaves: `{first_spec.simple_name}` ({first_decl.annotation_src}) vs `{other_spec.simple_name}` ({other_decl.annotation_src}).', NeededInput.PROOF)
                if first_type != receiver_types.member_read(other_spec.cls_obj.symbol, fname, DeclaredInstance((other_spec.cls_obj.symbol,))):
                    raise NeedsInput(f'Field `{fname}` has different or unprojected declared type identities on `{first_spec.simple_name}` and `{other_spec.simple_name}`; equal annotation spelling does not prove one field contract.', NeededInput.PROOF)
                NeedsInput.fail_if(other_decl.constructor_contract() != first_decl.constructor_contract(), f'Field `{fname}` has different default or keyword-only contracts on `{first_spec.simple_name}` and `{other_spec.simple_name}`; one owner cannot replace those constructor obligations.', NeededInput.SOURCE_CHANGE)
            expr_nodes = next(((s.annotation, *optional_values(s)) for s in ast.walk(first_spec.cls_obj.node) if isinstance(s, ast.AnnAssign) and name_id(s.target) == fname), ())
            unified_fields.append(replace(first_decl, source_module_path=first_spec.cls_obj.file_path, source_expr_nodes=expr_nodes))
        if uses_df and (used_df_apis - frozenset({'declared_name', 'display_label', 'compact_name', 'selection_key'})):
            raise NeedsInput(f'`{base.qualname}` uses family-level `DeclaredFamily` APIs ({sorted(used_df_apis)}); collapse via `collapse-family-to-instances` instead.', NeededInput.PROOF)
        base_fn_by_name = {stmt.name: stmt for stmt in base.node.body if isinstance(stmt, ast.FunctionDef)}
        base_member_names = _all_mro_non_init_method_names(snapshot, base)
        def _promote_trivial_to_body(td: TrivialReturnMethodDecl) -> _BodyMethodDecl | None:
            if td.kind not in ('method', 'property'): return None
            stmt_src = td.return_expr_src if td.is_void_expr else f'return {td.return_expr_src}'
            return _BodyMethodDecl(name=td.name, kind=td.kind, recv_name=td.recv_name or 'self', param_names=td.param_names, kwonly_names=td.kwonly_names, has_vararg=td.has_vararg, has_kwarg=td.has_kwarg, sig_params_src=td.sig_params_src, return_type_src=td.return_type_src, body_lines=(stmt_src,), body_nodes=(ast.Expr(value=td.return_expr_node),), bound_local_names=frozenset((*td.param_names, *td.kwonly_names, td.recv_name or 'self')))
        body_method_order = list(dict.fromkeys(m for sp in specs for m in sp.body_methods))
        for mname in list(body_method_order):
            for sp in specs:
                if mname not in sp.body_methods and mname in sp.trivial_methods:
                    if (prom := _promote_trivial_to_body(sp.trivial_methods[mname])) is not None:
                        sp.body_methods[mname] = prom  # type: ignore[index]
                        del sp.trivial_methods[mname]  # type: ignore[attr-defined]
        trivial_method_order: list[str] = []
        trivial_method_meta: dict[str, tuple[TrivialReturnMethodDecl, bool, bool]] = {}
        for mname in list(dict.fromkeys(m for sp in specs for m in sp.trivial_methods)):
            for sp in specs:
                if mname not in sp.trivial_methods and mname in base_trivial_methods:
                    sp.trivial_methods[mname] = base_trivial_methods[mname]  # type: ignore[index]
            defining = [sp.trivial_methods[mname] for sp in specs if mname in sp.trivial_methods]
            first_d = base_trivial_methods.get(mname) or defining[0]
            NeedsInput.fail_if(first_d.kind == 'classmethod', f'Trivial `@classmethod` `{mname}` on non-Enum `{base.qualname}` cannot collapse to instance method without breaking class-level callers.', NeededInput.PROOF)
            NeedsInput.fail_if(any(d.sig_shape() != first_d.sig_shape() for d in defining), f'Trivial method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            bfn = base_fn_by_name.get(mname)
            base_is_concrete = bfn is not None and not _fn_is_abstract(bfn)
            all_define = len(defining) == len(specs)
            if not is_subset and not all_define and base_is_concrete and all(d.kind in ('method', 'property') for d in defining):
                if all((_promote_trivial_to_body(sp.trivial_methods[mname]) is not None) for sp in specs if mname in sp.trivial_methods):
                    for sp in specs:
                        if mname in sp.trivial_methods:
                            sp.body_methods[mname] = _promote_trivial_to_body(sp.trivial_methods[mname])  # type: ignore[index,assignment]
                            del sp.trivial_methods[mname]  # type: ignore[attr-defined]
                    if mname not in body_method_order: body_method_order.append(mname)
                    continue
            can_super = (is_subset and mname in base_member_names) or (not is_subset and mname in proper_anc_method_names)
            if not all_define and not can_super:
                raise NeedsInput(f"Trivial method `{mname}` is missing on leaf(ves) {', '.join(s.simple_name for s in specs if mname not in s.trivial_methods)} and not defined on `{base.qualname}`.", NeededInput.PROOF)
            any_recv = any(d.uses_recv for d in defining)
            if bfn is not None:
                rep_decl = merge_base_method_signature(bfn, first_d, base_parsed.source, force_uses_recv=any_recv)
            else:
                ret_t = next((d.return_type_src for d in defining if d.return_type_src), '') if len({d.normalized_return_type for d in defining if d.normalized_return_type}) == 1 else ''
                rep_decl = replace(first_d, return_type_src=ret_t, uses_recv=any_recv, call_args_src=(f'self, {first_d.call_args_src}' if first_d.call_args_src else 'self') if any_recv and not first_d.uses_recv else first_d.call_args_src)
            trivial_method_order.append(mname)
            trivial_method_meta[mname] = (rep_decl, all_define, all(d.is_constant_value for d in defining))
        body_method_meta: dict[str, tuple[_BodyMethodDecl, bool, ast.FunctionDef | None]] = {}
        for mname in body_method_order:
            defining_b = [sp.body_methods[mname] for sp in specs if mname in sp.body_methods]
            first_bd = defining_b[0]
            NeedsInput.fail_if(any(d.sig_key() != first_bd.sig_key() for d in defining_b), f'Method `{mname}` has inconsistent signatures across leaves of `{base.qualname}`.', NeededInput.PROOF)
            all_def_b = len(defining_b) == len(specs)
            bfn_b = base_fn_by_name.get(mname)
            base_is_concrete_b = bfn_b is not None and not _fn_is_abstract(bfn_b)
            can_super_b = (is_subset and mname in base_member_names) or (not is_subset and (mname in proper_anc_method_names or base_is_concrete_b))
            if not all_def_b and not can_super_b:
                raise NeedsInput(f"Method `{mname}` is missing on leaf(ves) {', '.join(s.simple_name for s in specs if mname not in s.body_methods)} and not defined on `{base.qualname}`.", NeededInput.PROOF)
            body_method_meta[mname] = (first_bd, all_def_b, bfn_b if (not is_subset and not all_def_b and base_is_concrete_b) else None)
        contracts = snapshot.retained_operation_derivation((RecordContractIndex,), lambda: RecordContractIndex.from_modules(ParsedModuleSet.of(snapshot.parsed_modules)))
        if not is_subset:
            if contracts.constructors_by_class.get(base.symbol) and len(leaf_objs) >= 3:
                is_subset = True
            else:
                contracts.require_base_constructor_preserved(base.symbol)
        contracts.require_consumers_preserved(frozenset({base.symbol, *(s.cls_obj.symbol for s in specs)}))
        NeedsInput.fail_if((base_tree := as_ast(base_parsed.module, ast.Module)) is None, f'Could not parse `{base.file_path}`.', NeededInput.PROOF)
        base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
        base_bindings.collect_module(base_tree)
        used_fields = base_param_names | frozenset(u.name for u in unified_fields) | frozenset(class_attr_order)
        base_name = base.facts.simple_name
        used_names = frozenset(base_bindings.all_bound)
        NeedsInput.fail_if((kind_enum_name := f'{base_name}Kind') in used_names and (kind_enum_name := f'{base_name}Variant') in used_names, f'Both `{base_name}Kind` and `{base_name}Variant` already exist in module.', NeededInput.PROOF)
        NeedsInput.fail_if((kind_field_name := 'kind' if 'kind' not in used_fields else 'variant') in used_fields, f'Both `kind` and `variant` fields already exist on `{base_name}` hierarchy.', NeededInput.PROOF)
        owner_name = _deduce_variant_class_name(base_name, used_names | {kind_enum_name}) if is_subset else base_name
        rationale = self.rationale_text(f'Collapses {len(specs)} stateful thin-leaf subclass(es) of `{base.qualname}` into parameterized `{base_name}` + `{kind_enum_name}` Enum tag and rewrites annotations, constructors, `isinstance`, and `match` sites.')
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        specs_by_leaf: dict[str, _StatefulLeafSpec] = {}
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        edits: list[NominalSourceEdit] = []
        total_deleted_lines = 0
        for spec in specs:
            NeedsInput.fail_if(spec.simple_name in specs_by_leaf, f'duplicate leaf simple name `{spec.simple_name}` in collapse batch.', NeededInput.OPERATION)
            specs_by_leaf[spec.simple_name] = spec
            dropped_by_module[spec.module_name].add(spec.simple_name)
            del_start, raw_del_end = _class_line_bounds(spec.cls_obj.node)
            del_end = _class_deletion_end_line(parsed_by_path[spec.cls_obj.file_path].source.splitlines(), del_start, raw_del_end)
            total_deleted_lines += del_end - del_start + 1
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
        frozen_dropped_by_mod = {mod: frozenset(names) for mod, names in dropped_by_module.items()}
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, frozen_dropped_by_mod, {s.simple_name: s.cls_obj.file_path for s in specs})), non_direct_reason, NeededInput.PROOF)
        base_start, base_end = _class_line_bounds(base.node)
        deleted_lines_by_file[base.file_path].update(range(base_start, base_end + 1))
        src_lines = base_parsed.source.splitlines()
        base_indent = ' ' * base.node.col_offset
        body_indent = base_indent + '    '
        needs_declared_name = uses_df and bool(used_df_apis) and 'declared_name' not in class_attr_order
        kind_attr_names = frozenset((*class_attr_order, *(['declared_name'] if needs_declared_name else [])))
        out: list[str] = [*src_lines[base_start - 1:base_end]] if is_subset else []
        out.extend(_render_tag_enum_lines(base_indent=base_indent, kind_enum_name=kind_enum_name, specs=specs, class_attr_order=class_attr_order, class_attr_types=class_attr_types, trivial_method_order=trivial_method_order, trivial_method_meta=trivial_method_meta, needs_declared_name=needs_declared_name))
        all_frozen = all(s.is_frozen for s in specs)
        all_slots = all(_class_has_dataclass_flag(s.cls_obj.node, 'slots') for s in specs)
        has_kw_only_unified = any(u.kw_only for u in unified_fields)
        pos_unified = [u for u in unified_fields if not u.kw_only]
        kw_unified = [u for u in unified_fields if u.kw_only]
        needs_kw_only_import = False
        if is_subset:
            dc_args = [*(['frozen=True'] if all_frozen else []), *(['slots=True'] if all_slots else []), *(['kw_only=True'] if any(p.has_default for p in base_params) or (has_kw_only_unified and not pos_unified) else [])]
            variant_bases = ', '.join((base_name, *(common_extra_bases_src or ())))
            out.extend([f"{base_indent}{f'@dataclass({', '.join(dc_args)})' if dc_args else '@dataclass'}", f'{base_indent}class {owner_name}({variant_bases}):', f'{body_indent}{kind_field_name}: {kind_enum_name}'])
            out.extend(f'{body_indent}{u.name}: {u.annotation_src}' for u in pos_unified if not u.has_default)
            out.extend(f'{body_indent}{u.name}: {u.annotation_src} = {u.default_src}' for u in pos_unified if u.has_default)
            if kw_unified:
                if 'kw_only=True' not in dc_args:
                    out.append(f'{body_indent}_: KW_ONLY')
                    needs_kw_only_import = True
                out.extend(f'{body_indent}{u.name}: {u.annotation_src}' for u in kw_unified if not u.has_default)
                out.extend(f'{body_indent}{u.name}: {u.annotation_src} = {u.default_src}' for u in kw_unified if u.has_default)
            out.extend(_render_owner_forwarding_lines(body_indent=body_indent, kind_field_name=kind_field_name, kind_enum_name=kind_enum_name, specs=specs, class_attr_order=class_attr_order, class_attr_types=class_attr_types, trivial_method_order=trivial_method_order, trivial_method_meta=trivial_method_meta, body_method_order=body_method_order, body_method_meta=body_method_meta, base_fn_by_name=base_fn_by_name, base_source=base_parsed.source, include_partial=True, needs_declared_name=needs_declared_name))
            added_dataclass = True
        else:
            added_dataclass = not _has_dataclass_decorator(base.node)
            base_is_kw_only = _dataclass_field_is_kw_only(base.node)
            for dec in base.node.decorator_list: out.extend(src_lines[dec.lineno - 1:dec.end_lineno or dec.lineno])
            if added_dataclass:
                dc_args = [*(['frozen=True'] if all_frozen else []), *(['slots=True'] if all_slots else []), *(['kw_only=True'] if has_kw_only_unified and not pos_unified else [])]
                out.append(f"{base_indent}{f'@dataclass({', '.join(dc_args)})' if dc_args else '@dataclass'}")
                base_is_kw_only = 'kw_only=True' in dc_args
            kept_bases = [seg for b in base.node.bases if not (uses_df and ast.unparse(b).split('[', 1)[0].rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember')) and (seg := _source_segment_single_line(base_parsed.source, b))]
            kept_kws = [f'{kw.arg}={seg}' if kw.arg else f'**{seg}' for kw in base.node.keywords if not (uses_df and kw.arg in _DECLARED_FAMILY_STRIPPED_KEYWORDS) and (seg := _source_segment_single_line(base_parsed.source, kw.value))]
            header_parts = [*kept_bases, *kept_kws]
            out.append(f"{base_indent}class {base_name}({', '.join(header_parts)}):" if header_parts else f'{base_indent}class {base_name}:')
            skip_base_methods = frozenset((*trivial_method_order, *body_method_order, *(a for a in class_attr_order if a in base_fn_by_name)))
            doc_lines, other_body_lines, req_lines, opt_lines = _partition_base_body(base.node.body, src_lines, _dataclass_field_is_kw_only(base.node), skip_methods=skip_base_methods)
            if doc_lines: out.extend(doc_lines)
            out.extend([*req_lines, f'{body_indent}{kind_field_name}: {kind_enum_name}'])
            out.extend(f'{body_indent}{u.name}: {u.annotation_src}' for u in pos_unified if not u.has_default)
            out.extend(opt_lines)
            out.extend(f'{body_indent}{u.name}: {u.annotation_src} = {u.default_src}' for u in pos_unified if u.has_default)
            if kw_unified:
                if not base_is_kw_only:
                    out.append(f'{body_indent}_: KW_ONLY')
                    needs_kw_only_import = True
                out.extend(f'{body_indent}{u.name}: {u.annotation_src}' for u in kw_unified if not u.has_default)
                out.extend(f'{body_indent}{u.name}: {u.annotation_src} = {u.default_src}' for u in kw_unified if u.has_default)
            out.extend(_render_owner_forwarding_lines(body_indent=body_indent, kind_field_name=kind_field_name, kind_enum_name=kind_enum_name, specs=specs, class_attr_order=class_attr_order, class_attr_types=class_attr_types, trivial_method_order=trivial_method_order, trivial_method_meta=trivial_method_meta, body_method_order=body_method_order, body_method_meta=body_method_meta, base_fn_by_name=base_fn_by_name, base_source=base_parsed.source, include_partial=True, needs_declared_name=needs_declared_name))
            if uses_df and used_df_apis:
                if 'members' in used_df_apis: out.append(f'{body_indent}members = classmethod(lambda cls: tuple(cls({kind_field_name}=m) for m in {kind_enum_name}))')
                if 'names' in used_df_apis: out.append(f'{body_indent}names = classmethod(lambda cls: tuple(m.declared_name for m in {kind_enum_name}))')
                if 'member_names' in used_df_apis: out.append(f'{body_indent}member_names = classmethod(lambda cls: tuple(m.declared_name for m in {kind_enum_name}))')
                if 'declared_names' in used_df_apis: out.append(f'{body_indent}declared_names = classmethod(lambda cls: tuple(m.declared_name for m in {kind_enum_name}))')
                if 'by_name' in used_df_apis: out.append(f'{body_indent}by_name = classmethod(lambda cls: {{m.declared_name: cls({kind_field_name}=m) for m in {kind_enum_name}}})')
                if 'member_named' in used_df_apis or 'recorded_member' in used_df_apis or 'decode' in used_df_apis:
                    out.extend([f'{body_indent}@classmethod', f'{body_indent}def member_named(cls, name: object) -> {base_name}:', f'{body_indent}    if (hit := next((m for m in {kind_enum_name} if m.declared_name == name), None)) is None: raise ValueError(f"Unknown {{cls.__name__}} name: {{name!r}}")', f'{body_indent}    return cls({kind_field_name}=hit)'])
                if 'recorded_member' in used_df_apis: out.append(f'{body_indent}recorded_member = classmethod(lambda cls, name: cls.member_named(name))')
                if 'decode' in used_df_apis: out.append(f'{body_indent}decode = classmethod(lambda cls, name: cls.member_named(name))')
                if 'members_with' in used_df_apis: out.append(f'{body_indent}members_with = classmethod(lambda cls, cap: tuple(cls({kind_field_name}=m) for m in {kind_enum_name}) if issubclass(cls, cap) else ())')
                if 'display_label' in used_df_apis: out.append(f'{body_indent}def display_label(self) -> str: return self.{kind_field_name}.declared_name.replace("_", " ").replace("-", " ").title()')
                if 'compact_name' in used_df_apis: out.append(f'{body_indent}def compact_name(self) -> str: return self.{kind_field_name}.declared_name')
                if 'selection_key' in used_df_apis: out.append(f'{body_indent}def selection_key(self) -> str: return self.{kind_field_name}.declared_name')
            if other_body_lines:
                b_src_lines = list(src_lines)
                base_body_spans: list[_TextSpanEdit] = []
                for stmt in base.node.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        bu, bspans, _, _ = _stateful_leaf_ref_rewriter(stmt, specs_by_leaf=specs_by_leaf, all_collapsed_leaves=frozenset(specs_by_leaf), excluded_class_ids=frozenset(), source=base_parsed.source, base_name=owner_name, kind_enum_name=kind_enum_name, kind_field_name=kind_field_name, kind_attr_names=kind_attr_names)
                        NeedsInput.fail_if(bu, f'`{base.file_path}`: {bu}', NeededInput.SOURCE_CHANGE)
                        base_body_spans.extend(bspans)
                if base_body_spans:
                    by_ln: dict[int, list[_TextSpanEdit]] = defaultdict(list)
                    for sp in base_body_spans: by_ln[sp.lineno].append(sp)
                    for ln, sps in by_ln.items():
                        lt = b_src_lines[ln - 1]
                        for sp in sorted(sps, key=lambda e: (e.col_offset, e.end_col_offset), reverse=True):
                            lt = lt[:sp.col_offset] + sp.replacement + lt[sp.end_col_offset:]
                        b_src_lines[ln - 1] = lt
                    _, other_body_lines, _, _ = _partition_base_body(base.node.body, b_src_lines, _dataclass_field_is_kw_only(base.node), skip_methods=skip_base_methods)
                out.extend(other_body_lines)
        base_extra_imports: list[str] = []
        if 'Enum' not in base_bindings.all_bound: base_extra_imports.append('from enum import Enum')
        if added_dataclass and 'dataclass' not in base_bindings.all_bound: base_extra_imports.append('from dataclasses import dataclass')
        if needs_kw_only_import and 'KW_ONLY' not in base_bindings.all_bound: base_extra_imports.append('from dataclasses import KW_ONLY')
        for ufield in unified_fields:
            if ufield.source_module_path != base.file_path and ufield.source_expr_nodes and (src_tree := as_ast((src_parsed := parsed_by_path[ufield.source_module_path]).module, ast.Module)) is not None:
                src_bindings = _bindings_for_parsed_module(src_parsed, src_parsed.module_name, src_parsed.file_path)
                src_bindings.collect_module(src_tree)
                for imp in _extra_imports_for_expr_sources(exprs=ufield.source_expr_nodes, src_bindings=src_bindings, src_module=src_parsed.module_name, dst_bindings=base_bindings):
                    if imp not in base_extra_imports: base_extra_imports.append(imp)
        if common_extra_base_nodes and common_extra_base_file and common_extra_base_file != base.file_path and (eb_tree := as_ast((eb_parsed := parsed_by_path[common_extra_base_file]).module, ast.Module)) is not None:
            eb_bindings = _bindings_for_parsed_module(eb_parsed, eb_parsed.module_name, eb_parsed.file_path)
            eb_bindings.collect_module(eb_tree)
            for imp in _extra_imports_for_expr_sources(exprs=common_extra_base_nodes, src_bindings=eb_bindings, src_module=eb_parsed.module_name, dst_bindings=base_bindings):
                if imp not in base_extra_imports: base_extra_imports.append(imp)
        for spec in specs:
            if spec.cls_obj.file_path == base.file_path: continue
            exprs = [*spec.class_attr_nodes.values(), *(d.return_expr_node for d in spec.trivial_methods.values())]
            has_body_nodes = any(bd.body_nodes for bd in spec.body_methods.values())
            if (exprs or has_body_nodes) and (src_tree := as_ast((src_parsed := parsed_by_path[spec.cls_obj.file_path]).module, ast.Module)) is not None:
                src_bindings = _bindings_for_parsed_module(src_parsed, src_parsed.module_name, src_parsed.file_path)
                src_bindings.collect_module(src_tree)
                for imp in _extra_imports_for_expr_sources(exprs=exprs, src_bindings=src_bindings, src_module=src_parsed.module_name, dst_bindings=base_bindings):
                    if imp not in base_extra_imports: base_extra_imports.append(imp)
                for bd in spec.body_methods.values():
                    for bnode_st in bd.body_nodes:
                        for nm in sorted(n.id for n in ast.walk(bnode_st) if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id not in bd.bound_local_names and n.id not in base_bindings.all_bound and n.id in src_bindings.all_bound):
                            imp_line = src_bindings.import_stmt_by_name.get(nm) or f'from {src_parsed.module_name} import {nm}'
                            if imp_line not in base_extra_imports: base_extra_imports.append(imp_line)
        base_span_len = base_end - base_start + 1
        net_est = (len(out) - base_span_len) + len(base_extra_imports) - total_deleted_lines
        max_setup_overhead = min(10, len(specs) * 2) if len(specs) >= 3 else 0
        if net_est > max_setup_overhead:
            raise NeedsInput(f'collapsing {len(specs)} leaf(ves) of `{base.qualname}` is non-compressing ({net_est:+d} net LOC); skip.', NeededInput.PROOF)
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_end, replacement_lines=tuple(f'{ln}\n' for ln in out), rationale=rationale))
        all_leaf_names = frozenset(specs_by_leaf)
        handled_base_imports = False
        for parsed in snapshot.parsed_modules:
            if parsed.file_path != base.file_path and not any(name in parsed.source for name in all_leaf_names): continue
            syntax_index = parsed.syntax_index
            tree_mod = syntax_index.module
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            if not (active_specs := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_leaf, dropped_by_module=frozen_dropped_by_mod)) and parsed.file_path != base.file_path: continue
            excluded_positions = {(s.cls_obj.node.lineno, s.cls_obj.node.col_offset) for s in specs if s.cls_obj.file_path == parsed.file_path}
            if parsed.file_path == base.file_path: excluded_positions.add((base.node.lineno, base.node.col_offset))
            unsafe_reason, span_edits, needs_kind_imp, needs_base_imp = _stateful_leaf_ref_rewriter(tree_mod, specs_by_leaf=active_specs, all_collapsed_leaves=all_leaf_names, excluded_class_ids=frozenset(id(syntax_index.classes_by_line[line]) for line, _ in excluded_positions), source=parsed.source, base_name=owner_name, kind_enum_name=kind_enum_name, kind_field_name=kind_field_name, kind_attr_names=kind_attr_names)
            NeedsInput.fail_if(unsafe_reason, f'`{parsed.file_path}`: {unsafe_reason}', NeededInput.SOURCE_CHANGE)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, span_edits, frozenset(deleted_lines_by_file.get(parsed.file_path, ())), rationale))
            extra_imps: list[str] = []
            if parsed.file_path == base.file_path:
                extra_imps.extend(base_extra_imports)
                handled_base_imports = True
            elif needs_kind_imp and kind_enum_name not in bindings.all_bound: extra_imps.append(f'from {base_parsed.module_name} import {kind_enum_name}')
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped_by_mod, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=owner_name, needs_canonical_import=needs_base_imp, extra_import_lines=tuple(extra_imps), rationale=rationale))
            if parsed.file_path in deleted_lines_by_file and active_specs: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(active_specs), rationale))
        if base_extra_imports and not handled_base_imports:
            edits.append(_append_import_lines_edit(base.file_path, base_parsed.source, base_tree, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(deleted_lines_by_file.get(base.file_path, ())), rationale))
        return tuple(edits)

def partition_all_stateful_thin_leaf_groups_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]], *, ancestor_default_attrs: frozenset[str] = frozenset(), uses_df: bool = False) -> tuple[tuple[tuple[int, ...], bool], ...]:
    uses_df = uses_df or any(ast.unparse(b).split('[', 1)[0].rsplit('.', 1)[-1] in ('DeclaredFamily', 'FamilyMember') for b in base_node.bases)
    if len(leaf_nodes_and_sources) < 2 or _class_keyword_refusal_reason(base_node, allow_standard_metaclass=True, allow_declared_name=uses_df): return ()
    base_fields = _extract_dataclass_body_parts(base_node, base_source)[0]
    base_field_names = {f.name for f in base_fields}
    base_attr_ext = _extract_class_body_attrs(base_node, base_source)
    base_default_attrs = ancestor_default_attrs | frozenset(a for a in base_attr_ext.attr_order if a in base_attr_ext.attr_values and base_attr_ext.attr_is_pure.get(a, False))
    schema_groups: dict[tuple[bool, tuple[str, ...], tuple[tuple[str, str, bool, str, bool], ...], bool, tuple[str, ...]], list[tuple[int, bool]]] = defaultdict(list)
    for idx, (leaf_node, leaf_source) in enumerate(leaf_nodes_and_sources):
        extras = _leaf_extra_bases(leaf_node, base_node.name)
        if extras is None or _class_keyword_refusal_reason(leaf_node, allow_standard_metaclass=False, allow_declared_name=uses_df): continue
        extras_sig = tuple(ast.unparse(b) for b in extras)
        fields, methods, trivial_decls, body_decls, unsupported = _extract_dataclass_body_parts(leaf_node, leaf_source)
        if unsupported or methods: continue
        if _has_dataclass_decorator(leaf_node):
            if any(f.name in base_field_names for f in fields): continue
            extra = tuple(f for f in fields if f.name not in base_field_names)
            if len(extra) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS: continue
            sig = (True, extras_sig, tuple((f.name, f.normalized_type, f.has_default, f.default_src, f.kw_only) for f in extra), _class_is_frozen_dataclass(leaf_node), ())
            schema_groups[sig].append((idx, bool(trivial_decls or body_decls)))
        else:
            if any(not f.has_default for f in fields): continue
            attr_ext = _extract_class_body_attrs(leaf_node, leaf_source)
            if attr_ext.unsupported_reason: continue
            if any(a not in attr_ext.attr_values or not attr_ext.attr_is_pure.get(a, False) for a in attr_ext.attr_order): continue
            eff_attrs = tuple(sorted(set(attr_ext.attr_order) | base_default_attrs))
            sig = (False, extras_sig, (), True, eff_attrs)
            schema_groups[sig].append((idx, bool(trivial_decls or body_decls)))
    groups = sorted((grp for grp in schema_groups.values() if len(grp) >= 2), key=lambda grp: (-len(grp), -sum(1 for _, t in grp if t)))
    return tuple((tuple(i for i, _ in grp), any(t for _, t in grp)) for grp in groups)

def partition_stateful_thin_leaf_candidates_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> tuple[tuple[int, ...], bool]:
    groups = partition_all_stateful_thin_leaf_groups_ast(base_node, base_source, leaf_nodes_and_sources)
    return groups[0] if groups else ((), False)

def is_stateful_thin_leaf_enum_candidate_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> bool:
    qualifying, has_trivial = partition_stateful_thin_leaf_candidates_ast(base_node, base_source, leaf_nodes_and_sources)
    return not has_trivial and len(qualifying) == len(leaf_nodes_and_sources)

@dataclass(frozen=True, slots=True)
class SchemaSupersetDtoPair:
    keep_rec: QueryClassRecord
    drop_recs: tuple[QueryClassRecord, ...]
    jaccard: float

def is_schema_superset_dto_merge_compatible(*, keep_fields: Mapping[str, tuple[bool, str]], dup_fields: Mapping[str, tuple[bool, str]], keep_members: frozenset[str], dup_methods: frozenset[str], min_shared: int=3, max_extra_optional_on_dup: int=_MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS) -> bool:
    if not keep_fields or not dup_fields or len((shared_names := set(keep_fields) & set(dup_fields))) < min_shared or any(not has_def and (fn not in dup_fields or dup_fields[fn][0]) for fn, (has_def, _) in keep_fields.items()) or len((extra_on_dup := set(dup_fields) - set(keep_fields))) > max_extra_optional_on_dup or any(not dup_fields[fn][0] for fn in extra_on_dup):
        return False
    return dup_methods.issubset(keep_members) and all(not (dup_fields[fn][1] and keep_fields[fn][1] and dup_fields[fn][1] != keep_fields[fn][1]) for fn in shared_names)

def select_schema_superset_dto_pairs(*, index: RepositoryQueryIndex, recs: Sequence[QueryClassRecord], jaccard: float, claimed_drops: set[str], sibling_used_fqns: frozenset[str], sibling_used_names: frozenset[str], field_map_fn: Mapping[str, Mapping[str, tuple[bool, str]]], member_names_fn: Mapping[str, frozenset[str]], method_names_fn: Mapping[str, frozenset[str]], non_collapsible_fqns: frozenset[str]) -> tuple[SchemaSupersetDtoPair, ...]:
    pairs: list[SchemaSupersetDtoPair] = []
    used_as_keep: set[str] = set()
    for idx_keep, keep_rec in enumerate(recs):
        if keep_rec.fqn in claimed_drops or not (keep_fields := field_map_fn.get(keep_rec.fqn, {})): continue
        keep_members = member_names_fn.get(keep_rec.fqn, frozenset())
        if (drops := [d for i, d in enumerate(recs) if i != idx_keep and d.fqn not in claimed_drops and d.fqn not in used_as_keep and d.fqn not in sibling_used_fqns and d.short_name not in sibling_used_names and d.fqn not in non_collapsible_fqns and not index.all_subclasses(d.fqn) and keep_rec.is_dataclass_class == d.is_dataclass_class and is_schema_superset_dto_merge_compatible(keep_fields=keep_fields, dup_fields=field_map_fn.get(d.fqn, {}), keep_members=keep_members, dup_methods=method_names_fn.get(d.fqn, frozenset()))]):
            used_as_keep.add(keep_rec.fqn)
            claimed_drops.update(d.fqn for d in drops)
            pairs.append(SchemaSupersetDtoPair(keep_rec=keep_rec, drop_recs=tuple(drops), jaccard=jaccard))
    return tuple(pairs)

def collapse_stateful_leaves_to_enum_operation(file_path: str, base_class: str, *, subclasses: Sequence[tuple[str, str]]=(), rationale: str='') -> CollapseStatefulLeavesToEnumOperation:
    return CollapseStatefulLeavesToEnumOperation(target=SourceRewriteTarget(file_path=file_path, qualname=base_class), subclasses=tuple(SourceRewriteTarget(file_path=p, qualname=q) for p, q in subclasses), rationale=rationale)

__all__ = ['CollapseStatefulLeavesToEnumOperation', 'SchemaSupersetDtoPair', 'collapse_stateful_leaves_to_enum_operation', 'is_schema_superset_dto_merge_compatible', 'is_stateful_thin_leaf_enum_candidate_ast', 'partition_all_stateful_thin_leaf_groups_ast', 'partition_stateful_thin_leaf_candidates_ast', 'select_schema_superset_dto_pairs']
