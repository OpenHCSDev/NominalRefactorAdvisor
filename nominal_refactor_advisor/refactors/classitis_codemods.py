from __future__ import annotations
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.class_families.declarative import declare_record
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
from nominal_refactor_advisor.refactors.collapse_mixin import _append_import_lines_edit, _bindings_for_parsed_module, _class_line_bounds, _non_direct_import_refusal_reason, _open_extension_ancestor_refusal_reason, _registered_family_refusal_reason, _string_import_refusal_reason
from nominal_refactor_advisor.refactors.hollow_enum_collapse import _class_keyword_refusal_reason, _ClassBodyAttrExtractor, _derive_member_names, _extract_affix_keyword
from nominal_refactor_advisor.refactors.horizontal_collapse import _active_targets_in_module, _all_mro_non_init_method_names, _annotation_is_classvar_or_initvar, _coalesce_line_span_edits, _CollapsedClassTarget, _dataclass_field_is_kw_only, _dataclass_params_for_class, _dataclass_rhs_flags, _extra_imports_for_expr_sources, _find_declared_family_usage_hit, _has_dataclass_decorator, _node_accesses_subclasses_dunder, _normalize_type_expr, _ParamSpec, _prune_all_exports_edits, _prune_dropped_imports_and_add_canonical, _source_segment_single_line, _TextSpanEdit
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from nominal_refactor_advisor.semantic_match import iter_ast_nodes, as_ast, is_load_context, name_id
_MAX_STATEFUL_LEAF_EXTRA_FIELDS = 2
_MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS = 2
_DECLARED_FAMILY_STRIPPED_KEYWORDS: frozenset[str] = frozenset({'affix', 'declared_name', 'discovery_package'})
_ENUM_BASES: frozenset[str] = frozenset({'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum'})

def _single_line_end_col(node: PositionedAstNode) -> int | None:
    end_lines = end_line_numbers(node)
    end_cols = end_column_offsets(node)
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

_TrivialTagMethodDecl = declare_record('_TrivialTagMethodDecl', [('name', 'str'), ('is_property', 'bool'), ('return_type_src', 'str'), ('normalized_return_type', 'str'), ('return_expr_src', 'str')], slots=True)
_StatefulLeafFamilyPlan = declare_record('_StatefulLeafFamilyPlan', [('specs', 'tuple[_StatefulLeafSpec, ...]'), ('unified_fields', 'tuple[_DataclassFieldDecl, ...]'), ('class_attr_order', 'tuple[str, ...]'), ('class_attr_types', 'Mapping[str, str]'), ('trivial_method_order', 'tuple[str, ...]'), ('trivial_method_meta', 'Mapping[str, tuple[bool, str, bool]]'), ('uses_df', 'bool'), ('is_subset', 'bool')])
_StatefulLeafSpec = declare_record('_StatefulLeafSpec', [('enum_member', 'str'), ('tag_value', 'str'), ('extra_fields', 'tuple[_DataclassFieldDecl, ...]'), ('constructor_params', 'tuple[_ParamSpec, ...]'), ('class_attrs', 'Mapping[str, str]'), ('class_attr_types', 'Mapping[str, str]'), ('is_frozen', 'bool'), ('trivial_methods', 'Mapping[str, _TrivialTagMethodDecl]', field(default_factory=dict))], _bases=(_CollapsedClassTarget,), slots=True)

def _constant_kind_probe(root: ast.AST):
    _r_is_str: bool = False
    _r_is_ellipsis: bool = False
    _r_has_bool: bool = False
    _r_bool_value: bool = False
    for node in iter_ast_nodes(root, ast.Constant):
        if (val := node.value) is Ellipsis: _r_is_ellipsis = True
        elif val is True:
            _r_has_bool = True
            _r_bool_value = True
        elif val is False:
            _r_has_bool = True
            _r_bool_value = False
        elif str(val) == val: _r_is_str = True
    return (_r_is_str, _r_is_ellipsis, _r_has_bool, _r_bool_value)

def _is_docstring_or_ellipsis_expr(node: ast.Expr) -> bool:
    _probe_is_str, _probe_is_ellipsis, _, _ = _constant_kind_probe(node.value)
    return _probe_is_str or _probe_is_ellipsis

def _frozen_decorator_probe_fn(_target: ast.AST) -> tuple[bool, bool]:
    match _target:
        case ast.Call() as node:
            for kw in node.keywords:
                if kw.arg == 'frozen':
                    _, _, _probe_has_bool, _probe_bool_value = _constant_kind_probe(kw.value)
                    if _probe_has_bool: return (True, _probe_bool_value)
    return (False, False)

def _simple_subject_visitor(_root):
    (is_simple): bool = False
    def _visit(_node):
        nonlocal is_simple
        match _node:
            case ast.Name(): is_simple = True
            case ast.Attribute() as node: _visit(node.value)
            case _: visit_children(_node, _visit)
    _visit(_root)
    return is_simple

class _BitOrOpProbe(ast.NodeVisitor):
    def __init__(self) -> None: self.is_bitor: bool = False
    def visit_BitOr(self, node: ast.BitOr) -> None: self.is_bitor = True

def _union_name_probe_fn(_target: ast.AST) -> bool:
    is_union: bool = False
    match _target:
        case ast.Name() as node: is_union = node.id == 'Union'
        case ast.Attribute() as node: is_union = node.attr == 'Union'
    return is_union

def _init_subclass_finder(_roots):
    (found): bool = False
    def _visit(_node):
        nonlocal found
        match _node:
            case ast.FunctionDef() as node:
                if node.name == '__init_subclass__': found = True
            case _: visit_children(_node, _visit)
    for _item in _roots: _visit(_item)
    return found

def _field_ann_assign_finder(_root, field_name: str):
    _s_expr_nodes = []
    def _visit(_node):
        match _node:
            case ast.AnnAssign() as node:
                if _s_expr_nodes: return
                if name_id(node.target) == field_name:
                    _s_expr_nodes.append(node.annotation)
                    _s_expr_nodes.extend(optional_values(node))
            case _: visit_children(_node, _visit)
    for _item in _root: _visit(_item)
    return _s_expr_nodes

def _base_body_partitioner(_root, src_lines: Sequence[str], cls_kw_only: bool):
    _s_docstring_lines = []
    _s_req_field_lines = []
    _s_opt_field_lines = []
    _s_other_body_lines = []
    _s__current_index = 0
    _s__current_stmt_lines = []
    def _h_partition(body: Sequence[ast.stmt]) -> None:
        nonlocal _s__current_index, _s__current_stmt_lines
        for idx, stmt in enumerate(body):
            _s__current_index = idx
            _s__current_stmt_lines = list(src_lines[stmt.lineno - 1:stmt.end_lineno or stmt.lineno])
            _visit(stmt)
    def _generic_visit(node: ast.AST) -> None:
        nonlocal _s__current_stmt_lines
        _s_other_body_lines.extend(_s__current_stmt_lines)
    def _visit(_node):
        nonlocal _s__current_index, _s__current_stmt_lines
        match _node:
            case ast.Pass() as node: return
            case ast.Expr() as node:
                _probe_is_str, _probe_is_ellipsis, _, _ = _constant_kind_probe(node.value)
                if _s__current_index == 0 and _probe_is_str:
                    _s_docstring_lines.extend(_s__current_stmt_lines)
                    return
                if _probe_is_ellipsis: return
                _s_other_body_lines.extend(_s__current_stmt_lines)
            case ast.AnnAssign() as node:
                if name_id(node.target) is not None and (not _annotation_is_classvar_or_initvar(node.annotation)):
                    opt_vals = optional_values(node)
                    has_def, _kw, _is_init = _dataclass_rhs_flags(opt_vals[0], cls_kw_only) if opt_vals else (False, cls_kw_only, True)
                    if has_def: _s_opt_field_lines.extend(_s__current_stmt_lines)
                    else: _s_req_field_lines.extend(_s__current_stmt_lines)
                    return
                _s_other_body_lines.extend(_s__current_stmt_lines)
            case _: _generic_visit(_node)
    if isinstance(_root, ast.AST): _h_partition(_root)
    else:
        for _item in _root: _h_partition(_item)
    return (_s_docstring_lines, _s_other_body_lines, _s_req_field_lines, _s_opt_field_lines)

def _class_info_unpacker_fn(_target: ast.AST, leaf_names: frozenset[str]) -> tuple[list[str], list[ast.expr], bool]:
    target_names: list[str] = []
    other_exprs: list[ast.expr] = []
    matched: bool = False
    match _target:
        case ast.Name() as node:
            if node.id in leaf_names:
                target_names.append(node.id)
                matched = True
        case ast.Tuple() as node:
            matched = True
            for elt in node.elts:
                if (elt_name := name_id(elt)) is not None and elt_name in leaf_names: target_names.append(elt_name)
                else: other_exprs.append(elt)
    return (target_names, other_exprs, matched)

def _starred_arg_probe_fn(_target: ast.AST) -> bool:
    is_starred: bool = False
    match _target:
        case ast.Starred() as node: is_starred = True
    return is_starred

class _DataclassBodyFieldVisitor(ast.NodeVisitor):
    def __init__(self, source: str, cls_kw_only: bool) -> None:
        self._source = source
        self._src_lines = source.splitlines()
        self._cls_kw_only = cls_kw_only
        self.fields: list[_DataclassFieldDecl] = []
        self.methods: list[str] = []
        self.trivial_tag_methods: list[str] = []
        self.trivial_tag_decls: list[_TrivialTagMethodDecl] = []
        self.unsupported: str = ''
    def visit_Pass(self, node: ast.Pass) -> None: return
    def visit_Expr(self, node: ast.Expr) -> None:
        if _is_docstring_or_ellipsis_expr(node): return
        self.unsupported = f'unsupported expression statement at line {node.lineno}'
    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (field_name := name_id(node.target)) is None:
            self.unsupported = f'non-name annotated assignment at line {node.lineno}'
            return
        if _annotation_is_classvar_or_initvar(node.annotation) or (field_name.startswith('__') and field_name.endswith('__')) or (False if not (ann_src := _source_segment_single_line(self._source, node.annotation)) else ann_src == 'ClassVar' or ann_src.startswith('ClassVar[') or '.ClassVar[' in ann_src):
            return
        if not ann_src:
            self.unsupported = f'multiline annotation on field `{field_name}`'
            return
        opt_vals = optional_values(node)
        default_src = ''
        has_default = False
        field_kw_only = self._cls_kw_only
        if opt_vals:
            if not (default_src := _source_segment_single_line(self._source, (val := opt_vals[0]))):
                self.unsupported = f'multiline default on field `{field_name}`'
                return
            has_default, field_kw_only, _is_init = _dataclass_rhs_flags(val, self._cls_kw_only)
        end_lines = end_line_numbers(node)
        self.fields.append(_DataclassFieldDecl(name=field_name, annotation_src=ann_src, normalized_type=_normalize_type_expr(node.annotation), default_src=default_src, has_default=has_default, kw_only=field_kw_only, lineno=node.lineno, end_lineno=end_lines[0] if end_lines else node.lineno, source_line=self._src_lines[node.lineno - 1].strip()))
    def visit_Assign(self, node: ast.Assign) -> None: return
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if (decl := _extract_trivial_tag_method_decl(node, self._source)) is not None:
            self.trivial_tag_methods.append(node.name)
            self.trivial_tag_decls.append(decl)
            return
        self.methods.append(node.name)
    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None: self.methods.append(node.name)
    def generic_visit(self, node: ast.AST) -> None: self.unsupported = f'unsupported statement `{type(node).__name__}` in class body'

def _constant_return_value_probe(node: ast.AST):
    match node:
        case ast.Constant(): return True
        case ast.Name(): return node.id not in ('self', 'cls')
        case ast.Attribute(): return _constant_return_value_probe(node.value) and _simple_subject_visitor(node)
        case _: return False

def _trivial_return_stmt_probe(node: ast.AST):
    match node:
        case ast.Expr():
            _r_is_docstring = False
            _r_is_constant_return = False
            _r_return_values: list[ast.expr] = []
            if _constant_return_value_probe(node.value): _r_is_docstring = True
            return (_r_is_docstring, _r_is_constant_return, _r_return_values)
        case ast.Return():
            _r_is_docstring = False
            _r_is_constant_return = False
            _r_return_values: list[ast.expr] = []
            if len((opt_vals := optional_values(node))) != 1: return (_r_is_docstring, _r_is_constant_return, _r_return_values)
            if _constant_return_value_probe((ret_val := opt_vals[0])):
                _r_is_constant_return = True
                _r_return_values.append(ret_val)
            return (_r_is_docstring, _r_is_constant_return, _r_return_values)
        case _: return (False, False, [])

def _extract_trivial_tag_method_decl(node: ast.FunctionDef, source: str) -> _TrivialTagMethodDecl | None:
    if len((args := node.args).args) != 1 or any((args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg)): return None
    is_property = False
    if node.decorator_list:
        if len(node.decorator_list) != 1 or (name_id(node.decorator_list[0]) or '').rsplit('.', 1)[-1] != 'property': return None
        is_property = True
    if len((body := list(node.body))) == 2:
        _doc_probe_is_docstring, _, _ = _trivial_return_stmt_probe(body[0])
        if _doc_probe_is_docstring: body = [body[1]]
    if len(body) != 1: return None
    _, _ret_probe_is_constant_return, _ret_probe_return_values = _trivial_return_stmt_probe(body[0])
    if not _ret_probe_is_constant_return or len(_ret_probe_return_values) != 1 or (not (ret_expr_src := _source_segment_single_line(source, _ret_probe_return_values[0]))): return None
    ret_ann_src = ''
    norm_ret = _normalize_type_expr(ret_anns[0]) if (ret_anns := declared_annotations(node)) and (ret_ann_src := _source_segment_single_line(source, ret_anns[0])) else ''
    return _TrivialTagMethodDecl(name=node.name, is_property=is_property, return_type_src=ret_ann_src, normalized_return_type=norm_ret, return_expr_src=ret_expr_src)

def _extract_dataclass_body_parts(cls_node: ast.ClassDef, source: str) -> tuple[tuple[_DataclassFieldDecl, ...], tuple[str, ...], tuple[str, ...], str]:
    visitor = _DataclassBodyFieldVisitor(source, _dataclass_field_is_kw_only(cls_node))
    for stmt in cls_node.body:
        visitor.visit(stmt)
        if visitor.unsupported: return ((), (), (), visitor.unsupported)
    return (tuple(visitor.fields), tuple(visitor.methods), tuple(visitor.trivial_tag_methods), '')

def _extract_dataclass_body_parts_with_decls(cls_node: ast.ClassDef, source: str) -> tuple[tuple[_DataclassFieldDecl, ...], tuple[str, ...], tuple[_TrivialTagMethodDecl, ...], str]:
    visitor = _DataclassBodyFieldVisitor(source, _dataclass_field_is_kw_only(cls_node))
    for stmt in cls_node.body:
        visitor.visit(stmt)
        if visitor.unsupported: return ((), (), (), visitor.unsupported)
    return (tuple(visitor.fields), tuple(visitor.methods), tuple(visitor.trivial_tag_decls), '')

def _class_is_frozen_dataclass(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        _probe_found, _probe_frozen = _frozen_decorator_probe_fn(dec)
        if _probe_found: return _probe_frozen
    return False

def _flatten_union_expr_nodes(expr: ast.expr) -> tuple[bool, list[ast.expr]] | None:
    result: tuple[bool, list[ast.expr]] | None = None
    match expr:
        case ast.BinOp() as node:
            op_probe = _BitOrOpProbe()
            op_probe.visit(node.op)
            if not op_probe.is_bitor: return result
            arms: list[ast.expr] = []
            for side in (node.left, node.right):
                if (nested := _flatten_union_expr_nodes(side)) is not None and nested[0]: arms.extend(nested[1])
                else: arms.append(side)
            result = (True, arms)
        case ast.Subscript() as node:
            if not _union_name_probe_fn(node.value): return result
            is_tuple: bool = False
            elts: list[ast.expr] = []
            match node.slice:
                case ast.Tuple() as _node:
                    is_tuple = True
                    elts = list(_node.elts)
            _tuple_probe_is_tuple, _tuple_probe_elts = (is_tuple, elts)
            result = (False, _tuple_probe_elts) if _tuple_probe_is_tuple else (False, [node.slice])
    return result

def _expr_is_pure_type_union_with_leaf(expr: ast.expr, leaf_names: frozenset[str]) -> bool:
    if (flattened := _flatten_union_expr_nodes(expr)) is None: return False
    _style, arms = flattened
    return any((match_name in leaf_names for arm in arms if (match_name := name_id(arm)) is not None))

def _find_open_paren_after_name(source_lines: Sequence[str], lineno: int, end_col: int) -> int | None:
    if lineno < 1 or lineno > len(source_lines): return None
    tail = source_lines[lineno - 1][end_col:]
    return end_col + (len(tail) - len(stripped)) + 1 if (stripped := tail.lstrip(' \t')).startswith('(') else None

def _deduce_variant_class_name(base_name: str, bound_names: frozenset[str]) -> str:
    for candidate in (f'{base_name}Variant', f'{base_name}Leaf', f'{base_name}Entry'):
        if candidate not in bound_names: return candidate
    idx = 2
    while f'{base_name}Variant{idx}' in bound_names:
        idx += 1
    return f'{base_name}Variant{idx}'

def _stateful_leaf_ref_rewriter(_root, *, specs_by_leaf: Mapping[str, _StatefulLeafSpec], all_collapsed_leaves: frozenset[str], excluded_class_ids: frozenset[int], source: str, base_name: str, kind_enum_name: str, kind_field_name: str):
    _specs_by_leaf = specs_by_leaf
    _all_collapsed_leaves = all_collapsed_leaves
    _excluded_class_ids = excluded_class_ids
    _source = source
    _source_lines = source.splitlines()
    _base_name = base_name
    _kind_enum_name = kind_enum_name
    _kind_field_name = kind_field_name
    _annotation_depth = 0
    (span_edits): list[_TextSpanEdit] = []
    needs_base_import = False
    needs_kind_import = False
    (rewritten_leaves): set[str] = set()
    unsafe_reason = ''
    def _rewrite_type_expr(expr: ast.expr) -> None:
        nonlocal _annotation_depth
        _annotation_depth += 1
        try: _visit(expr)
        finally: _annotation_depth -= 1
    def _visit_fn_signature_and_body(node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list: _visit(dec)
        for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs, *variadic_parameters(node.args)):
            for ann in declared_annotations(arg): _rewrite_type_expr(ann)
        for ret_ann in declared_annotations(node): _rewrite_type_expr(ret_ann)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)): _visit(default)
        for stmt in node.body: _visit(stmt)
    def _try_rewrite_union_annotation(node: ast.expr) -> bool:
        nonlocal needs_base_import, unsafe_reason
        if _annotation_depth <= 0 or (flattened := _flatten_union_expr_nodes(node)) is None: return False
        is_pipe_union, arms = flattened
        leaf_keys = frozenset(_specs_by_leaf)
        has_leaf = False
        rewritten_arms: list[str] = []
        seen_base = False
        for arm in arms:
            if (arm_name := name_id(arm)) is not None and arm_name in leaf_keys:
                has_leaf = True
                rewritten_leaves.add(arm_name)
                if not seen_base:
                    rewritten_arms.append(_base_name)
                    seen_base = True
            else:
                if not (arm_src := _source_segment_single_line(_source, arm)):
                    unsafe_reason = f'multiline union annotation at line {node.lineno} cannot be safely rewritten.'
                    return True
                if arm_src == _base_name:
                    if not seen_base:
                        rewritten_arms.append(arm_src)
                        seen_base = True
                else: rewritten_arms.append(arm_src)
        if not has_leaf: return False
        if _single_line_end_col(node) is None:
            unsafe_reason = f'multiline union annotation at line {node.lineno} cannot be safely rewritten.'
            return True
        replacement = rewritten_arms[0] if len(rewritten_arms) == 1 else ' | '.join(rewritten_arms) if is_pipe_union else f"Union[{', '.join(rewritten_arms)}]"
        span_edits.append(_TextSpanEdit.for_node(node, replacement))
        needs_base_import = True
        return True
    def _rewrite_isinstance_call(node: ast.Call) -> bool:
        nonlocal needs_base_import, needs_kind_import, unsafe_reason
        if len(node.args) != 2 or node.keywords: return False
        subject_expr, classinfo = node.args
        _unpacker_target_names, _unpacker_other_exprs, _unpacker_matched = _class_info_unpacker_fn(classinfo, frozenset(_specs_by_leaf))
        if not _unpacker_matched: return False
        target_names = _unpacker_target_names
        other_exprs = _unpacker_other_exprs
        if not target_names: return False
        if _single_line_end_col(node) is None:
            unsafe_reason = f'multiline `isinstance(...)` at line {node.lineno} cannot be safely rewritten.'
            return True
        if not _simple_subject_visitor(subject_expr):
            unsafe_reason = f'`isinstance(...)` at line {node.lineno} tests a non-trivial expression; bind it to a local variable first.'
            return True
        subj_src = _source_segment_single_line(_source, subject_expr)
        _visit(subject_expr)
        for other in other_exprs: _visit(other)
        if unsafe_reason: return True
        rewritten_leaves.update(target_names)
        needs_base_import = True
        if frozenset(target_names) >= _all_collapsed_leaves and (not other_exprs): replacement = f'isinstance({subj_src}, {_base_name})'
        else:
            needs_kind_import = True
            if len(target_names) == 1: kind_check = f'(isinstance({subj_src}, {_base_name}) and {subj_src}.{_kind_field_name} is {_kind_enum_name}.{_specs_by_leaf[target_names[0]].enum_member})'
            else:
                members_csv = ', '.join((f'{_kind_enum_name}.{_specs_by_leaf[n].enum_member}' for n in target_names))
                kind_check = f'(isinstance({subj_src}, {_base_name}) and {subj_src}.{_kind_field_name} in ({members_csv}))'
            if other_exprs:
                other_segs = [_source_segment_single_line(_source, e) for e in other_exprs]
                other_check = f'isinstance({subj_src}, {other_segs[0]})' if len(other_segs) == 1 else f"isinstance({subj_src}, ({', '.join(other_segs)}))"
                replacement = f'({kind_check} or {other_check})'
            else: replacement = kind_check
        span_edits.append(_TextSpanEdit.for_node(node, replacement))
        return True
    def _visit(_node):
        nonlocal needs_base_import, needs_kind_import, unsafe_reason
        match _node:
            case ast.ClassDef() as node:
                if id(node) in _excluded_class_ids: return
                for dec in node.decorator_list: _visit(dec)
                for base_expr in node.bases: _visit(base_expr)
                for kw in node.keywords: _visit(kw.value)
                for stmt in node.body: _visit(stmt)
            case ast.FunctionDef() | ast.AsyncFunctionDef() as node: _visit_fn_signature_and_body(node)
            case ast.AnnAssign() as node:
                _visit(node.target)
                _rewrite_type_expr(node.annotation)
                for val in optional_values(node):
                    if _expr_is_pure_type_union_with_leaf(val, frozenset(_specs_by_leaf)): _rewrite_type_expr(val)
                    else: _visit(val)
            case ast.TypeAlias() as node: _rewrite_type_expr(node.value)
            case ast.Assign() as node:
                for tgt in node.targets: _visit(tgt)
                if _expr_is_pure_type_union_with_leaf(node.value, frozenset(_specs_by_leaf)): _rewrite_type_expr(node.value)
                else: _visit(node.value)
            case ast.BinOp() as node:
                if _try_rewrite_union_annotation(node): return
                visit_children(node, _visit)
            case ast.Subscript() as node:
                if _try_rewrite_union_annotation(node): return
                visit_children(node, _visit)
            case ast.Call() as node:
                if (func_name := name_id(node.func)) == 'isinstance':
                    if _rewrite_isinstance_call(node): return
                elif func_name is not None and func_name in _specs_by_leaf:
                    ident = func_name
                    spec = _specs_by_leaf[ident]
                    for arg in node.args:
                        if _starred_arg_probe_fn(arg):
                            unsafe_reason = f'starred positional call `{ident}(*...)` at line {node.lineno} cannot be rewritten safely.'
                            return
                    pos_params = tuple((p.name for p in spec.constructor_params if not p.kw_only))
                    if len(node.args) > len(pos_params):
                        unsafe_reason = f'positional call `{ident}(...)` at line {node.lineno} passes {len(node.args)} arg(s) but only {len(pos_params)} positional param(s) known.'
                        return
                    for arg in node.args: _visit(arg)
                    for kw in node.keywords: _visit(kw.value)
                    if unsafe_reason: return
                    rewritten_leaves.add(ident)
                    needs_base_import = True
                    needs_kind_import = True
                    kind_arg = f'{_kind_field_name}={_kind_enum_name}.{spec.enum_member}'
                    if not node.args and (not node.keywords):
                        if _single_line_end_col(node) is None:
                            unsafe_reason = f'multiline 0-arg call `{ident}()` at line {node.lineno} cannot be rewritten.'
                            return
                        span_edits.append(_TextSpanEdit.for_node(node, f'{_base_name}({kind_arg})'))
                        return
                    if (open_end := _find_open_paren_after_name(_source_lines, node.func.lineno, node.func.col_offset + len(ident))) is None:
                        unsafe_reason = f'call `{ident}(...)` at line {node.lineno} has unexpected call syntax.'
                        return
                    span_edits.append(_TextSpanEdit(node.func.lineno, node.func.col_offset, open_end, f'{_base_name}({kind_arg}, '))
                    span_edits.extend((_TextSpanEdit(arg.lineno, arg.col_offset, arg.col_offset, f'{pname}=') for pname, arg in zip(pos_params, node.args, strict=False)))
                    return
                visit_children(node, _visit)
            case ast.MatchClass() as node:
                if (cls_name := name_id(node.cls)) is not None and cls_name in _specs_by_leaf:
                    spec = _specs_by_leaf[cls_name]
                    pos_params = tuple((p.name for p in spec.constructor_params if not p.kw_only))
                    if len(node.patterns) > len(pos_params):
                        unsafe_reason = f'positional match pattern `{cls_name}(...)` at line {node.lineno} has {len(node.patterns)} pattern(s) but only {len(pos_params)} positional field(s).'
                        return
                    for pat in node.patterns: _visit(pat)
                    for kwd_pat in node.kwd_patterns: _visit(kwd_pat)
                    if unsafe_reason: return
                    rewritten_leaves.add(cls_name)
                    needs_base_import = True
                    needs_kind_import = True
                    kind_pat = f'{_kind_field_name}={_kind_enum_name}.{spec.enum_member}'
                    if not node.patterns and (not node.kwd_patterns):
                        if (end_col := _single_line_end_col(node)) is None:
                            unsafe_reason = f'multiline empty match pattern `{cls_name}()` at line {node.lineno}.'
                            return
                        span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, end_col, f'{_base_name}({kind_pat})'))
                        return
                    if (open_end := _find_open_paren_after_name(_source_lines, node.cls.lineno, node.cls.col_offset + len(cls_name))) is None:
                        unsafe_reason = f'match pattern `{cls_name}(...)` at line {node.lineno} has unexpected syntax.'
                        return
                    span_edits.append(_TextSpanEdit(node.cls.lineno, node.cls.col_offset, open_end, f'{_base_name}({kind_pat}, '))
                    span_edits.extend((_TextSpanEdit(pat.lineno, pat.col_offset, pat.col_offset, f'{pname}=') for pname, pat in zip(pos_params, node.patterns, strict=False)))
                    return
                visit_children(node, _visit)
            case ast.Name() as node:
                if node.id not in _specs_by_leaf: return
                if not is_load_context(node.ctx):
                    unsafe_reason = f'`{node.id}` is rebound at line {node.lineno} and cannot be safely collapsed.'
                    return
                if _annotation_depth > 0:
                    rewritten_leaves.add(node.id)
                    needs_base_import = True
                    span_edits.append(_TextSpanEdit(node.lineno, node.col_offset, node.col_offset + len(node.id), _base_name))
                    return
                unsafe_reason = f'bare runtime class reference `{node.id}` at line {node.lineno} (outside annotation, constructor, `isinstance`, or `match`).'
            case _: visit_children(_node, _visit)
    _visit(_root)
    return (unsafe_reason, span_edits, needs_kind_import, needs_base_import)

@dataclass(frozen=True, kw_only=True)
class CollapseStatefulLeavesToEnumOperation(RepositorySourceReprovedOperation):
    subclasses: tuple[SourceRewriteTarget, ...] = ()
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]
        index = snapshot.overlap_class_index
        if (kw_refusal := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=(_uses_df := any(((name_id(b) or '').rsplit('.', 1)[-1] == DeclaredFamily.__name__ for b in base.node.bases))))):
            raise NeedsInput(f'`{base.qualname}` {kw_refusal}', NeededInput.PROOF)
        for reason in (_registered_family_refusal_reason(snapshot, base), _open_extension_ancestor_refusal_reason(snapshot, base)): NeedsInput.fail_if(reason, reason, NeededInput.SOURCE_CHANGE)
        for anc_sym in snapshot.class_overlap_verdicts.linearized(base.symbol):
            if (anc_facts := index.classes_by_symbol.get(anc_sym)) is None:
                if anc_sym == 'builtins.object': continue
                raise NeedsInput(f'Inherited provider `{anc_sym}` needs its complete constructor and record protocol before adding a tag.', NeededInput.PROOF)
            for constructor_hook in ('__init__', '__new__', '__post_init__'):
                NeedsInput.fail_if(constructor_hook in anc_facts.method_names, f'`{anc_facts.qualname}.{constructor_hook}` needs its complete constructor binding proof before adding a tag.', NeededInput.PROOF)
            if (anc_leaf := anc_facts.simple_name) == DeclaredFamily.__name__:
                _uses_df = True
                continue
            NeedsInput.fail_if(anc_leaf in _ENUM_BASES, f'`{base.qualname}` already inherits from `{anc_leaf}`.', NeededInput.PROOF)
            if _node_accesses_subclasses_dunder((anc_cls := OverlapClass.for_symbol(snapshot, anc_sym)).node):
                raise NeedsInput(f'`{anc_cls.qualname}` calls `.__subclasses__()`; collapsing leaves would break discovery.', NeededInput.PROOF)
            if (_init_sub_finder_found := _init_subclass_finder(anc_cls.node.body)): raise NeedsInput(f'`{anc_cls.qualname}` defines `__init_subclass__`; collapsing leaves would break registration.', NeededInput.PROOF)
        if _uses_df and (df_hit := _find_declared_family_usage_hit(snapshot, frozenset({base.facts.simple_name}))) is not None:
            hit_path, hit_line, hit_expr = df_hit
            raise NeedsInput(f'`{hit_path}:{hit_line}` calls/reads `DeclaredFamily` API `{hit_expr}`; collapsing leaves of `{base.qualname}` would break `DeclaredFamily` registration.', NeededInput.PROOF)
        all_direct_syms = sorted((sym for sym in index.children_by_symbol.get(base.symbol, ()) if sym != base.symbol and sym in index.classes_by_symbol), key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line))
        leaf_objs = tuple((OverlapClass.require(snapshot, tgt) for tgt in self.subclasses)) if self.subclasses else tuple((OverlapClass.for_symbol(snapshot, sym) for sym in all_direct_syms))
        _is_subset = bool(self.subclasses) and frozenset((leaf.symbol for leaf in leaf_objs)) < frozenset(all_direct_syms)
        if len(leaf_objs) < 2: raise NeedsInput(f'`{base.qualname}` needs at least 2 thin leaf subclasses (found {len(leaf_objs)}).', NeededInput.PROOF)
        _base_params = _dataclass_params_for_class(snapshot, base) if _has_dataclass_decorator(base.node) else ()
        base_param_names = frozenset((_p.name for _p in _base_params))
        raw_leaf_info: list[tuple[OverlapClass, ParsedModule, tuple[_DataclassFieldDecl, ...], tuple[_ParamSpec, ...], Mapping[str, str], Mapping[str, str], bool, Mapping[str, _TrivialTagMethodDecl]]] = []
        _class_attr_order: list[str] = []
        _class_attr_types: dict[str, str] = {}
        for leaf in leaf_objs:
            NeedsInput.fail_if(index.descendant_symbols(leaf.symbol), f'Leaf `{leaf.qualname}` has subclasses; collapse or flatten them first.', NeededInput.PROOF)
            NeedsInput.fail_if(len(leaf.node.bases) != 1, f'Leaf `{leaf.qualname}` has multiple bases; cannot collapse into single owner.', NeededInput.PROOF)
            if (leaf_kw_refusal := _class_keyword_refusal_reason(leaf.node, allow_standard_metaclass=False, allow_declared_name=_uses_df)): raise NeedsInput(f'Leaf `{leaf.qualname}` {leaf_kw_refusal}', NeededInput.PROOF)
            NeedsInput.fail_if((reg_reason := _registered_family_refusal_reason(snapshot, leaf)), reg_reason, NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if((open_reason := _open_extension_ancestor_refusal_reason(snapshot, leaf)), open_reason, NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if((str_reason := _string_import_refusal_reason(snapshot, (leaf_parsed := parsed_by_path[leaf.file_path]).module_name, leaf.facts.simple_name)), str_reason, NeededInput.PROOF)
            fields, methods, trivial_decls, unsupported = _extract_dataclass_body_parts_with_decls(leaf.node, leaf_parsed.source)
            NeedsInput.fail_if(unsupported, f'Leaf `{leaf.qualname}` has {unsupported}.', NeededInput.PROOF)
            if methods: raise NeedsInput(f"Leaf `{leaf.qualname}` defines method(s) {', '.join(methods)}; lift shared behavior to base before collapsing.", NeededInput.PROOF)
            trivial_by_name = {d.name: d for d in trivial_decls}
            NeedsInput.fail_if((overridden := tuple((f.name for f in fields if f.name in base_param_names))), f'Leaf `{leaf.qualname}` overrides inherited fields {overridden}; the renderer retains the base declarations, so their variant-specific descriptor/default contracts need a preservation proof.', NeededInput.PROOF)
            if len((extra_fields := tuple((f for f in fields if f.name not in base_param_names)))) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS:
                raise NeedsInput(f'Leaf `{leaf.qualname}` declares {len(extra_fields)} extra fields (max {_MAX_STATEFUL_LEAF_EXTRA_FIELDS}).', NeededInput.PROOF)
            attr_extractor = _ClassBodyAttrExtractor(leaf_parsed.source)
            attr_extractor.inspect_class(leaf.node)
            leaf_class_attrs: dict[str, str] = {}
            leaf_class_attr_types: dict[str, str] = {}
            dc_field_names = {f.name for f in fields}
            for attr_name in attr_extractor.attr_order:
                if attr_name in dc_field_names: continue
                NeedsInput.fail_if(attr_name not in attr_extractor.attr_values or not attr_extractor.attr_is_pure.get(attr_name, False), f'Leaf `{leaf.qualname}` has non-constant class attribute `{attr_name}`.', NeededInput.SOURCE_CHANGE)
                leaf_class_attrs[attr_name] = attr_extractor.attr_values[attr_name]
                if (ann_t := attr_extractor.attr_annotations.get(attr_name, '')):
                    leaf_class_attr_types[attr_name] = ann_t
                    if attr_name not in _class_attr_types: _class_attr_types[attr_name] = ann_t
                if attr_name not in _class_attr_order: _class_attr_order.append(attr_name)
            NeedsInput.fail_if(not _has_dataclass_decorator(leaf.node), f'Leaf `{leaf.qualname}` needs its actual dataclass constructor, equality and mutability metadata before tagging; annotations alone do not declare instance fields or generated methods.', NeededInput.PROOF)
            ctor_params = _dataclass_params_for_class(snapshot, leaf) if _has_dataclass_decorator(leaf.node) else _base_params
            raw_leaf_info.append((leaf, leaf_parsed, extra_fields, ctor_params, leaf_class_attrs, leaf_class_attr_types, _class_is_frozen_dataclass(leaf.node), trivial_by_name))
        for attr_name in _class_attr_order:
            NeedsInput.fail_if(not all((attr_name in info[4] for info in raw_leaf_info)), f'Class attribute `{attr_name}` is not defined on all collapsed leaves of `{base.qualname}`.', NeededInput.PROOF)
        if len((member_name_map := _derive_member_names(tuple((info[0].facts.simple_name for info in raw_leaf_info)), base.facts.simple_name, _extract_affix_keyword(base.node) if _uses_df else ''))) != len(raw_leaf_info):
            raise NeedsInput(f'Could not derive unique Enum member names for leaves of `{base.qualname}`.', NeededInput.PROOF)
        _specs: list[_StatefulLeafSpec] = []
        for info in raw_leaf_info:
            member_name = member_name_map[info[0].facts.simple_name]
            leaf, leaf_parsed, extra_fields, ctor_params, c_attrs, c_types, is_frozen, triv_map = info
            _specs.append(_StatefulLeafSpec(cls_obj=leaf, module_name=leaf_parsed.module_name, enum_member=member_name, tag_value=member_name.lower(), extra_fields=extra_fields, constructor_params=ctor_params, class_attrs=c_attrs, class_attr_types=c_types, is_frozen=is_frozen, trivial_methods=triv_map))
        first_leaf = _specs[0]
        first_schema = tuple((decl.name for decl in first_leaf.extra_fields))
        for _spec_2 in _specs[1:]:
            if (schema := tuple((decl.name for decl in _spec_2.extra_fields))) != first_schema:
                raise NeedsInput(f'`{first_leaf.simple_name}` declares payload fields {first_schema}, but `{_spec_2.simple_name}` declares {schema}; one tagged owner would erase per-variant field presence or order. Keep the nominal variants.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(_spec_2.is_frozen != first_leaf.is_frozen, f'`{first_leaf.simple_name}` and `{_spec_2.simple_name}` have different dataclass mutability contracts; one owner cannot preserve both.', NeededInput.SOURCE_CHANGE)
        field_order: list[str] = []
        decls_by_field: dict[str, list[tuple[_StatefulLeafSpec, _DataclassFieldDecl]]] = defaultdict(list)
        for _spec_2 in _specs:
            for fdecl in _spec_2.extra_fields:
                if fdecl.name not in decls_by_field: field_order.append(fdecl.name)
                decls_by_field[fdecl.name].append((_spec_2, fdecl))
        _unified_fields: list[_DataclassFieldDecl] = []
        receiver_types = DeclaredReceiverTyping.from_modules(ParsedModuleSet.of(snapshot.parsed_modules)).scanned_instance_typing(allowed_stub_roots=frozenset({'builtins'}))
        for fname in field_order:
            entries = decls_by_field[fname]
            first_spec, first_decl = entries[0]
            for _spec, declaration in entries: declaration.require_initializer_identity()
            for other_spec, other_decl in entries[1:]:
                if first_decl.normalized_type != other_decl.normalized_type:
                    raise NeedsInput(f'Field `{fname}` has incompatible types across leaves: `{first_spec.simple_name}` ({first_decl.annotation_src}) vs `{other_spec.simple_name}` ({other_decl.annotation_src}).', NeededInput.PROOF)
            if not (first_type := receiver_types.member_read(first_spec.cls_obj.symbol, fname, DeclaredInstance((first_spec.cls_obj.symbol,)))).declared_items():
                raise NeedsInput(f'Field `{first_spec.simple_name}.{fname}` needs its declared type identity before sharing an annotation.', NeededInput.PROOF)
            for other_spec, other_decl in entries[1:]:
                if first_type != receiver_types.member_read(other_spec.cls_obj.symbol, fname, DeclaredInstance((other_spec.cls_obj.symbol,))):
                    raise NeedsInput(f'Field `{fname}` has different or unprojected declared type identities on `{first_spec.simple_name}` and `{other_spec.simple_name}`; equal annotation spelling does not prove one field contract.', NeededInput.PROOF)
                NeedsInput.fail_if(other_decl.constructor_contract() != first_decl.constructor_contract(), f'Field `{fname}` has different default or keyword-only contracts on `{first_spec.simple_name}` and `{other_spec.simple_name}`; one owner cannot replace those constructor obligations.', NeededInput.SOURCE_CHANGE)
            NeedsInput.fail_if(first_decl.kw_only, f'Field `{first_spec.simple_name}.{fname}` is keyword-only; this owner renderer does not preserve that constructor protocol.', NeededInput.SOURCE_CHANGE)
            _ann_finder_expr_nodes = _field_ann_assign_finder(first_spec.cls_obj.node.body, fname)
            _unified_fields.append(replace(first_decl, source_module_path=first_spec.cls_obj.file_path, source_expr_nodes=tuple(_ann_finder_expr_nodes)))
        base_member_names = _all_mro_non_init_method_names(snapshot, base)
        _trivial_method_order: list[str] = []
        for _spec_2 in _specs:
            for mname in _spec_2.trivial_methods:
                if mname not in _trivial_method_order: _trivial_method_order.append(mname)
        _trivial_method_meta: dict[str, tuple[bool, str, bool]] = {}
        for mname in _trivial_method_order:
            defining = [_spec_2.trivial_methods[mname] for _spec_2 in _specs if mname in _spec_2.trivial_methods]
            NeedsInput.fail_if(len((prop_flags := {d.is_property for d in defining})) > 1, f'Trivial method `{mname}` mixes `@property` and plain method across leaves of `{base.qualname}`.', NeededInput.PROOF)
            is_prop = next(iter(prop_flags))
            if not (all_define := (len(defining) == len(_specs))) and (not (_is_subset and mname in base_member_names)):
                raise NeedsInput(f"Trivial method `{mname}` is missing on leaf(ves) {', '.join([s.simple_name for s in _specs if mname not in s.trivial_methods])} and not defined on `{base.qualname}`.", NeededInput.PROOF)
            _trivial_method_meta[mname] = (is_prop, next((d.return_type_src for d in defining if d.return_type_src), '') if len({d.normalized_return_type for d in defining if d.normalized_return_type}) == 1 else '', all_define)
        plan = _StatefulLeafFamilyPlan(specs=tuple(_specs), unified_fields=tuple(_unified_fields), class_attr_order=tuple(_class_attr_order), class_attr_types=_class_attr_types, trivial_method_order=tuple(_trivial_method_order), trivial_method_meta=_trivial_method_meta, uses_df=_uses_df, is_subset=_is_subset)
        specs = plan.specs
        contracts = RecordContractIndex.from_modules(ParsedModuleSet.of(snapshot.parsed_modules))
        if not plan.is_subset: contracts.require_base_constructor_preserved(base.symbol)
        contracts.require_consumers_preserved(frozenset({base.symbol, *(spec.cls_obj.symbol for spec in specs)}))
        unified_fields = plan.unified_fields
        class_attr_order = plan.class_attr_order
        class_attr_types = plan.class_attr_types
        trivial_method_order = plan.trivial_method_order
        trivial_method_meta = plan.trivial_method_meta
        uses_df = plan.uses_df
        is_subset = plan.is_subset
        NeedsInput.fail_if((base_tree := as_ast(base_parsed.module, ast.Module)) is None, f'Could not parse `{base.file_path}`.', NeededInput.PROOF)
        base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
        base_bindings.collect_module(base_tree)
        base_params = _dataclass_params_for_class(snapshot, base) if _has_dataclass_decorator(base.node) else ()
        used_fields = frozenset((p.name for p in base_params)) | frozenset((u.name for u in unified_fields)) | frozenset(class_attr_order)
        base_name = base.facts.simple_name
        used_names = frozenset(base_bindings.all_bound)
        NeedsInput.fail_if((enum_name := f'{base_name}Kind') in used_names and (enum_name := f'{base_name}Variant') in used_names, f'Both `{base_name}Kind` and `{base_name}Variant` already exist in module.', NeededInput.PROOF)
        NeedsInput.fail_if((field_name := ('kind' if 'kind' not in used_fields else 'variant')) in used_fields, f'Both `kind` and `variant` fields already exist on `{base_name}` hierarchy.', NeededInput.PROOF)
        kind_enum_name, kind_field_name = (enum_name, field_name)
        owner_name = _deduce_variant_class_name(base.facts.simple_name, frozenset(base_bindings.all_bound) | {kind_enum_name}) if is_subset else base.facts.simple_name
        rationale = self.rationale_text(f'Collapses {len(specs)} stateful thin-leaf subclass(es) of `{base.qualname}` into parameterized `{base.facts.simple_name}` + `{kind_enum_name}` Enum tag and rewrites annotations, constructors, `isinstance`, and `match` sites.')
        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        specs_by_leaf: dict[str, _StatefulLeafSpec] = {}
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        edits: list[NominalSourceEdit] = []
        for spec in specs:
            NeedsInput.fail_if(spec.simple_name in specs_by_leaf, f'duplicate leaf simple name `{spec.simple_name}` in collapse batch.', NeededInput.OPERATION)
            specs_by_leaf[spec.simple_name] = spec
            dropped_by_module[spec.module_name].add(spec.simple_name)
            del_start, del_end = _class_line_bounds(spec.cls_obj.node)
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=spec.cls_obj.file_path, start_line=del_start, end_line=del_end, replacement_lines=(), rationale=rationale))
        NeedsInput.fail_if((non_direct_reason := _non_direct_import_refusal_reason(snapshot, (frozen_dropped_by_mod := {mod: frozenset(names) for mod, names in dropped_by_module.items()}), {spec.simple_name: spec.cls_obj.file_path for spec in specs})), non_direct_reason, NeededInput.PROOF)
        base_start, base_end = _class_line_bounds(base.node)
        deleted_lines_by_file[base.file_path].update(range(base_start, base_end + 1))
        if is_subset:
            base_has_defaults = any((p.has_default for p in base_params))
            _src_lines = base_parsed.source.splitlines()
            _base_indent = ' ' * base.node.col_offset
            _body_indent = _base_indent + '    '
            _out: list[str] = list(_src_lines[base_start - 1:base_end])
            _out.append('')
            _out.append('')
            _out.append(f'{_base_indent}class {kind_enum_name}(Enum):')
            _out.append(f'{_body_indent}"""Variant tag for collapsed thin leaves of `{base.facts.simple_name}`."""')
            _out.append('')
            _out.extend((f'{_body_indent}{_spec_4.enum_member} = {_spec_4.tag_value!r}' for _spec_4 in specs))
            for _attr_name_2 in class_attr_order:
                _ret_type = class_attr_types.get(_attr_name_2, '')
                _ret_ann = f' -> {_ret_type}' if _ret_type else ''
                _out.append('')
                _out.append(f'{_body_indent}@property')
                _out.append(f'{_body_indent}def {_attr_name_2}(self){_ret_ann}:')
                _out.append(f'{_body_indent}    match self:')
                for _spec_4 in specs:
                    _out.append(f'{_body_indent}        case {kind_enum_name}.{_spec_4.enum_member}:')
                    _out.append(f'{_body_indent}            return {_spec_4.class_attrs[_attr_name_2]}')
            for _mname_2 in trivial_method_order:
                _is_prop_2, _ret_type, _all_define_2 = trivial_method_meta[_mname_2]
                if not _all_define_2: continue
                _ret_ann = f' -> {_ret_type}' if _ret_type else ''
                _out.append('')
                if _is_prop_2: _out.append(f'{_body_indent}@property')
                _out.append(f'{_body_indent}def {_mname_2}(self){_ret_ann}:')
                _out.append(f'{_body_indent}    match self:')
                for _spec_4 in specs:
                    _out.append(f'{_body_indent}        case {kind_enum_name}.{_spec_4.enum_member}:')
                    _out.append(f'{_body_indent}            return {_spec_4.trivial_methods[_mname_2].return_expr_src}')
            _out.append('')
            _out.append('')
            all_frozen = all((_spec_4.is_frozen for _spec_4 in specs))
            dc_args: list[str] = []
            if all_frozen: dc_args.append('frozen=True')
            if base_has_defaults: dc_args.append('kw_only=True')
            _out.append(f"""{_base_indent}{(f"@dataclass({', '.join(dc_args)})" if dc_args else '@dataclass')}""")
            _out.append(f'{_base_indent}class {owner_name}({base.facts.simple_name}):')
            _out.append(f'{_body_indent}"""Parameterized thin-leaf subclass of `{base.facts.simple_name}`."""')
            _out.append('')
            _out.append(f'{_body_indent}{kind_field_name}: {kind_enum_name}')
            _out.extend((f'{_body_indent}{_ufield_2.name}: {_ufield_2.annotation_src}' for _ufield_2 in unified_fields if not _ufield_2.has_default))
            _out.extend((f'{_body_indent}{_ufield_2.name}: {_ufield_2.annotation_src} = {_ufield_2.default_src}' for _ufield_2 in unified_fields if _ufield_2.has_default))
            for _attr_name_2 in class_attr_order:
                _ret_type = class_attr_types.get(_attr_name_2, '')
                _ret_ann = f' -> {_ret_type}' if _ret_type else ''
                _out.append('')
                _out.append(f'{_body_indent}@property')
                _out.append(f'{_body_indent}def {_attr_name_2}(self){_ret_ann}:')
                _out.append(f'{_body_indent}    return self.{kind_field_name}.{_attr_name_2}')
            for _mname_2 in trivial_method_order:
                _is_prop_2, _ret_type, _all_define_2 = trivial_method_meta[_mname_2]
                _ret_ann = f' -> {_ret_type}' if _ret_type else ''
                _out.append('')
                if _all_define_2:
                    if _is_prop_2:
                        _out.append(f'{_body_indent}@property')
                        _out.append(f'{_body_indent}def {_mname_2}(self){_ret_ann}:')
                        _out.append(f'{_body_indent}    return self.{kind_field_name}.{_mname_2}')
                    else:
                        _out.append(f'{_body_indent}def {_mname_2}(self){_ret_ann}:')
                        _out.append(f'{_body_indent}    return self.{kind_field_name}.{_mname_2}()')
                else:
                    if _is_prop_2: _out.append(f'{_body_indent}@property')
                    _out.append(f'{_body_indent}def {_mname_2}(self){_ret_ann}:')
                    _out.append(f'{_body_indent}    match self.{kind_field_name}:')
                    for _spec_4 in specs:
                        if _mname_2 in _spec_4.trivial_methods:
                            _out.append(f'{_body_indent}        case {kind_enum_name}.{_spec_4.enum_member}:')
                            _out.append(f'{_body_indent}            return {_spec_4.trivial_methods[_mname_2].return_expr_src}')
                    _out.append(f'{_body_indent}        case _:')
                    _out.append(f"{_body_indent}            return {(f'super().{_mname_2}' if _is_prop_2 else f'super().{_mname_2}()')}")
            owner_lines = tuple((f'{_line_2}\n' for _line_2 in _out))
            added_dataclass = True
        else:
            src_lines = base_parsed.source.splitlines()
            base_indent = ' ' * base.node.col_offset
            body_indent = base_indent + '    '
            out: list[str] = []
            out.append(f'{base_indent}class {kind_enum_name}(Enum):')
            out.append(f'{body_indent}"""Variant tag for `{base.facts.simple_name}`."""')
            out.append('')
            out.extend((f'{body_indent}{_spec_3.enum_member} = {_spec_3.tag_value!r}' for _spec_3 in specs))
            for _attr_name in class_attr_order:
                ret_type = class_attr_types.get(_attr_name, '')
                ret_ann = f' -> {ret_type}' if ret_type else ''
                out.append('')
                out.append(f'{body_indent}@property')
                out.append(f'{body_indent}def {_attr_name}(self){ret_ann}:')
                out.append(f'{body_indent}    match self:')
                for _spec_3 in specs:
                    out.append(f'{body_indent}        case {kind_enum_name}.{_spec_3.enum_member}:')
                    out.append(f'{body_indent}            return {_spec_3.class_attrs[_attr_name]}')
            for _mname in trivial_method_order:
                _is_prop, ret_type, _all_define = trivial_method_meta[_mname]
                if not _all_define: continue
                ret_ann = f' -> {ret_type}' if ret_type else ''
                out.append('')
                if _is_prop: out.append(f'{body_indent}@property')
                out.append(f'{body_indent}def {_mname}(self){ret_ann}:')
                out.append(f'{body_indent}    match self:')
                for _spec_3 in specs:
                    out.append(f'{body_indent}        case {kind_enum_name}.{_spec_3.enum_member}:')
                    out.append(f'{body_indent}            return {_spec_3.trivial_methods[_mname].return_expr_src}')
            out.append('')
            out.append('')
            _added_dataclass = not _has_dataclass_decorator(base.node)
            for dec in base.node.decorator_list: out.extend((_line for _line in src_lines[dec.lineno - 1:dec.end_lineno or dec.lineno]))
            if _added_dataclass: out.append(f"{base_indent}{('@dataclass(frozen=True)' if all((_spec_3.is_frozen for _spec_3 in specs)) else '@dataclass')}")
            kept_bases: list[str] = [b_seg for b_node in base.node.bases if not (uses_df and (name_id(b_node) or '').rsplit('.', 1)[-1] == DeclaredFamily.__name__) if (b_seg := _source_segment_single_line(base_parsed.source, b_node))]
            kept_kws: list[str] = []
            for kw in base.node.keywords:
                if uses_df and kw.arg in _DECLARED_FAMILY_STRIPPED_KEYWORDS: continue
                val_seg = _source_segment_single_line(base_parsed.source, kw.value)
                if kw.arg: kept_kws.append(f'{kw.arg}={val_seg}')
                elif val_seg: kept_kws.append(f'**{val_seg}')
            if (header_parts := [*kept_bases, *kept_kws]): out.append(f"{base_indent}class {base.facts.simple_name}({', '.join(header_parts)}):")
            else: out.append(f'{base_indent}class {base.facts.simple_name}:')
            docstring_lines: list[str] = []
            _partitioner_docstring_lines, _partitioner_other_body_lines, _partitioner_req_field_lines, _partitioner_opt_field_lines = _base_body_partitioner(base.node.body, src_lines, _dataclass_field_is_kw_only(base.node))
            docstring_lines.extend(_partitioner_docstring_lines)
            other_body_lines = _partitioner_other_body_lines
            if docstring_lines:
                out.extend(docstring_lines)
                out.append('')
            out.extend(_partitioner_req_field_lines)
            out.append(f'{body_indent}{kind_field_name}: {kind_enum_name}')
            out.extend((f'{body_indent}{_ufield.name}: {_ufield.annotation_src}' for _ufield in unified_fields if not _ufield.has_default))
            out.extend(_partitioner_opt_field_lines)
            out.extend((f'{body_indent}{_ufield.name}: {_ufield.annotation_src} = {_ufield.default_src}' for _ufield in unified_fields if _ufield.has_default))
            for _attr_name in class_attr_order:
                ret_type = class_attr_types.get(_attr_name, '')
                ret_ann = f' -> {ret_type}' if ret_type else ''
                out.append('')
                out.append(f'{body_indent}@property')
                out.append(f'{body_indent}def {_attr_name}(self){ret_ann}:')
                out.append(f'{body_indent}    return self.{kind_field_name}.{_attr_name}')
            for _mname in trivial_method_order:
                _is_prop, ret_type, _all_define = trivial_method_meta[_mname]
                if not _all_define: continue
                ret_ann = f' -> {ret_type}' if ret_type else ''
                out.append('')
                if _is_prop:
                    out.append(f'{body_indent}@property')
                    out.append(f'{body_indent}def {_mname}(self){ret_ann}:')
                    out.append(f'{body_indent}    return self.{kind_field_name}.{_mname}')
                else:
                    out.append(f'{body_indent}def {_mname}(self){ret_ann}:')
                    out.append(f'{body_indent}    return self.{kind_field_name}.{_mname}()')
            if other_body_lines:
                out.append('')
                out.extend(other_body_lines)
            owner_lines, added_dataclass = (tuple((f'{_line}\n' for _line in out)), _added_dataclass)
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_end, replacement_lines=owner_lines, rationale=rationale))
        base_extra_imports: list[str] = []
        if 'Enum' not in base_bindings.all_bound: base_extra_imports.append('from enum import Enum')
        if added_dataclass and 'dataclass' not in base_bindings.all_bound: base_extra_imports.append('from dataclasses import dataclass')
        for ufield in unified_fields:
            if (ufield.source_module_path != base.file_path and ufield.source_expr_nodes) and (src_tree := as_ast((src_parsed := parsed_by_path[ufield.source_module_path]).module, ast.Module)) is not None:
                src_bindings = _bindings_for_parsed_module(src_parsed, src_parsed.module_name, src_parsed.file_path)
                src_bindings.collect_module(src_tree)
                for imp in _extra_imports_for_expr_sources(exprs=ufield.source_expr_nodes, src_bindings=src_bindings, src_module=src_parsed.module_name, dst_bindings=base_bindings):
                    if imp not in base_extra_imports: base_extra_imports.append(imp)
        all_leaf_names = frozenset(specs_by_leaf)
        handled_base_imports = False
        for parsed in snapshot.parsed_modules:
            if parsed.file_path != base.file_path and (not any((name in parsed.source for name in all_leaf_names))): continue
            syntax_index = parsed.syntax_index
            tree_mod = syntax_index.module
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            if not (active_specs := _active_targets_in_module(parsed=parsed, bindings=bindings, specs_by_name=specs_by_leaf, dropped_by_module=frozen_dropped_by_mod)) and parsed.file_path != base.file_path: continue
            excluded_positions = {(spec.cls_obj.node.lineno, spec.cls_obj.node.col_offset) for spec in specs if spec.cls_obj.file_path == parsed.file_path}
            if parsed.file_path == base.file_path: excluded_positions.add((base.node.lineno, base.node.col_offset))
            _rewriter_unsafe_reason, _rewriter_span_edits, _rewriter_needs_kind_import, _rewriter_needs_base_import = _stateful_leaf_ref_rewriter(tree_mod, specs_by_leaf=active_specs, all_collapsed_leaves=all_leaf_names, excluded_class_ids=frozenset((id(syntax_index.classes_by_line[line]) for line, _column in excluded_positions)), source=parsed.source, base_name=owner_name, kind_enum_name=kind_enum_name, kind_field_name=kind_field_name)
            NeedsInput.fail_if(_rewriter_unsafe_reason, f'`{parsed.file_path}`: {_rewriter_unsafe_reason}', NeededInput.SOURCE_CHANGE)
            edits.extend(_coalesce_line_span_edits(parsed.file_path, parsed.source, _rewriter_span_edits, frozenset(deleted_lines_by_file.get(parsed.file_path, ())), rationale))
            extra_imps: list[str] = []
            if parsed.file_path == base.file_path:
                extra_imps.extend(base_extra_imports)
                handled_base_imports = True
            elif _rewriter_needs_kind_import and kind_enum_name not in bindings.all_bound: extra_imps.append(f'from {base_parsed.module_name} import {kind_enum_name}')
            edits.extend(_prune_dropped_imports_and_add_canonical(file_path=parsed.file_path, source=parsed.source, tree_mod=tree_mod, bindings=bindings, dropped_by_module=frozen_dropped_by_mod, canonical_file_path=base.file_path, canonical_module=base_parsed.module_name, canonical_name=owner_name, needs_canonical_import=_rewriter_needs_base_import, extra_import_lines=tuple(extra_imps), rationale=rationale))
            if parsed.file_path in deleted_lines_by_file and active_specs: edits.extend(_prune_all_exports_edits(parsed.file_path, tree_mod, frozenset(active_specs), rationale))
        if base_extra_imports and (not handled_base_imports):
            edits.append(_append_import_lines_edit(base.file_path, base_parsed.source, base_tree, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(deleted_lines_by_file.get(base.file_path, ())), rationale))
        return tuple(edits)

def partition_stateful_thin_leaf_candidates_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> tuple[tuple[int, ...], bool]:
    if len(leaf_nodes_and_sources) < 2 or _class_keyword_refusal_reason(base_node, allow_standard_metaclass=True, allow_declared_name=(uses_df := any(((name_id(b) or '').rsplit('.', 1)[-1] == DeclaredFamily.__name__ for b in base_node.bases)))):
        return ((), False)
    base_fields, _base_methods, _base_trivial, _base_unsupported = _extract_dataclass_body_parts(base_node, base_source)
    base_field_names = {f.name for f in base_fields}
    field_types: dict[str, str] = {}
    qualifying: list[int] = []
    any_dataclass_or_stateful = _has_dataclass_decorator(base_node)
    has_trivial_tag_methods = False
    for idx, (leaf_node, leaf_source) in enumerate(leaf_nodes_and_sources):
        if len(leaf_node.bases) != 1 or _class_keyword_refusal_reason(leaf_node, allow_standard_metaclass=False, allow_declared_name=uses_df): continue
        fields, methods, trivial_methods, unsupported = _extract_dataclass_body_parts(leaf_node, leaf_source)
        if unsupported or methods or len((extra := [f for f in fields if f.name not in base_field_names])) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS or any((field_types.get(fdecl.name) not in (None, fdecl.normalized_type) for fdecl in extra)) or (len(field_types | {fdecl.name: fdecl.normalized_type for fdecl in extra}) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS):
            continue
        if _has_dataclass_decorator(leaf_node) or extra: any_dataclass_or_stateful = True
        if trivial_methods: has_trivial_tag_methods = True
        for fdecl in extra: field_types[fdecl.name] = fdecl.normalized_type
        qualifying.append(idx)
    return ((), False) if len(qualifying) < 2 or not any_dataclass_or_stateful else ((), False) if not base_field_names and field_types and all((leaf_field_sets := [frozenset((f.name for f in _extract_dataclass_body_parts(leaf_nodes_and_sources[i][0], leaf_nodes_and_sources[i][1])[0])) for i in qualifying])) and (not frozenset.intersection(*leaf_field_sets)) else (tuple(qualifying), has_trivial_tag_methods)

def is_stateful_thin_leaf_enum_candidate_ast(base_node: ast.ClassDef, base_source: str, leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]]) -> bool:
    qualifying, has_trivial_methods = partition_stateful_thin_leaf_candidates_ast(base_node, base_source, leaf_nodes_and_sources)
    return not has_trivial_methods and len(qualifying) == len(leaf_nodes_and_sources)

# ---------------------------------------------------------------------------
# Stage 1, Item 3: Schema-superset DTO merging beyond `jaccard >= 0.75`
# ---------------------------------------------------------------------------
SchemaSupersetDtoPair = declare_record('SchemaSupersetDtoPair', [('keep_rec', 'QueryClassRecord'), ('drop_recs', 'tuple[QueryClassRecord, ...]'), ('jaccard', 'float')], slots=True)

def is_schema_superset_dto_merge_compatible(*, keep_fields: Mapping[str, tuple[bool, str]], dup_fields: Mapping[str, tuple[bool, str]], keep_members: frozenset[str], dup_methods: frozenset[str], min_shared: int=3, max_extra_optional_on_dup: int=_MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS) -> bool:
    if not keep_fields or not dup_fields or len((shared_names := (set(keep_fields) & set(dup_fields)))) < min_shared or any((not has_def and (fname not in dup_fields or dup_fields[fname][0]) for fname, (has_def, _keep_type) in keep_fields.items())) or (len((extra_on_dup := (set(dup_fields) - set(keep_fields)))) > max_extra_optional_on_dup) or any((not dup_fields[fname][0] for fname in extra_on_dup)):
        return False
    for fname in shared_names:
        _dup_def, dup_type = dup_fields[fname]
        _keep_def, keep_type = keep_fields[fname]
        if dup_type and keep_type and (dup_type != keep_type): return False
    return dup_methods.issubset(keep_members)

def select_schema_superset_dto_pairs(*, index: RepositoryQueryIndex, recs: Sequence[QueryClassRecord], jaccard: float, claimed_drops: set[str], sibling_used_fqns: frozenset[str], sibling_used_names: frozenset[str], field_map_fn: Mapping[str, Mapping[str, tuple[bool, str]]], member_names_fn: Mapping[str, frozenset[str]], method_names_fn: Mapping[str, frozenset[str]], non_collapsible_fqns: frozenset[str]) -> tuple[SchemaSupersetDtoPair, ...]:
    pairs: list[SchemaSupersetDtoPair] = []
    used_as_keep: set[str] = set()
    for idx_keep, keep_rec in enumerate(recs):
        if keep_rec.fqn in claimed_drops or not (keep_fields := field_map_fn.get(keep_rec.fqn, {})): continue
        keep_members = member_names_fn.get(keep_rec.fqn, frozenset())
        if (drops := [dup_rec for idx_dup, dup_rec in enumerate(recs) if idx_dup != idx_keep if not (dup_rec.fqn in claimed_drops or dup_rec.fqn in used_as_keep) if not (dup_rec.fqn in sibling_used_fqns or dup_rec.short_name in sibling_used_names) if not (dup_rec.fqn in non_collapsible_fqns or index.all_subclasses(dup_rec.fqn)) if keep_rec.is_dataclass_class == dup_rec.is_dataclass_class if is_schema_superset_dto_merge_compatible(keep_fields=keep_fields, dup_fields=field_map_fn.get(dup_rec.fqn, {}), keep_members=keep_members, dup_methods=method_names_fn.get(dup_rec.fqn, frozenset()))]):
            used_as_keep.add(keep_rec.fqn)
            claimed_drops.update((d.fqn for d in drops))
            pairs.append(SchemaSupersetDtoPair(keep_rec=keep_rec, drop_recs=tuple(drops), jaccard=jaccard))
    return tuple(pairs)

def collapse_stateful_leaves_to_enum_operation(file_path: str, base_class: str, *, subclasses: Sequence[tuple[str, str]]=(), rationale: str='') -> CollapseStatefulLeavesToEnumOperation:
    return CollapseStatefulLeavesToEnumOperation(target=SourceRewriteTarget(file_path=file_path, qualname=base_class), subclasses=tuple((SourceRewriteTarget(file_path=p, qualname=q) for p, q in subclasses)), rationale=rationale)

__all__ = ['CollapseStatefulLeavesToEnumOperation', 'SchemaSupersetDtoPair', 'collapse_stateful_leaves_to_enum_operation', 'is_schema_superset_dto_merge_compatible', 'is_stateful_thin_leaf_enum_candidate_ast', 'partition_stateful_thin_leaf_candidates_ast', 'select_schema_superset_dto_pairs']
