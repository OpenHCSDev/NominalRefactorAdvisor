from __future__ import annotations
import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _class_line_bounds
from nominal_refactor_advisor.semantic_match import as_ast, attribute_name, collect_ast_nodes, constant_bool, constant_str, is_ast, is_none_constant, name_id, self_attr_name, statements_after_docstring

_CAMEL_1 = re.compile('(.)([A-Z][a-z]+)')
_CAMEL_2 = re.compile('([a-z0-9])([A-Z])')
_AST_NODE_TYPES: frozenset[str] = frozenset(n for n in dir(ast) if n and n[0].isupper())
_SHALLOW_BASE_NAMES: frozenset[str] = frozenset({'ShallowAstNodeProbe', '_TupleDescentProbe', '_ShallowNodeProbe', '_ShallowNodeVisitor'})
_VISITOR_BASE_NAMES: frozenset[str] = frozenset({'ast.NodeVisitor', 'NodeVisitor', 'AstNodeVisitor', 'NonNestedScopeVisitor'})
_VISITOR_MIXIN_BASE_NAMES: frozenset[str] = frozenset({'FunctionDefVisitorMixin', 'object'})
_LEAF_AST_TYPES: frozenset[str] = frozenset({'Name', 'Constant', 'Import', 'ImportFrom', 'Pass', 'Break', 'Continue', 'Global', 'Nonlocal'})
type _SpanEdit = tuple[int, int, str]
type _CmWrap = tuple[str, int, str, str, tuple[str, ...], tuple[str, ...]]


def _camel_to_snake(name: str) -> str:
    return f"_{_CAMEL_2.sub(r'\1_\2', _CAMEL_1.sub(r'\1_\2', name.lstrip('_'))).lower()}"


def _probe_helper_name(class_name: str, *, suffix: str = '_probe') -> str:
    stem = _camel_to_snake(class_name)
    return f"{stem[:-len(suffix)] if suffix and stem.endswith(suffix) else stem}{suffix}"


def _is_noop_generic_visit(fn: ast.FunctionDef) -> bool:
    if not (body := statements_after_docstring(fn.body)): return True
    if len(body) != 1: return False
    s = body[0]
    return isinstance(s, (ast.Pass, ast.Delete)) or (isinstance(s, ast.Return) and (s.value is None or is_none_constant(s.value))) or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))


def _is_self_generic_visit_call(stmt: ast.stmt, param_name: str) -> bool:
    return isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and not stmt.value.keywords and len(stmt.value.args) == 1 and self_attr_name(stmt.value.func) == 'generic_visit' and name_id(stmt.value.args[0]) == param_name


def _has_self_visit_call(node: ast.AST) -> bool:
    return any(self_attr_name(c.func) in {'visit', 'generic_visit'} for c in collect_ast_nodes(node, ast.Call))


def _has_super_or_cls_self_escape(node: ast.AST, allowed_attrs: frozenset[str]) -> bool:
    if any(n.id == 'super' for n in collect_ast_nodes(node, ast.Name)): return True
    parent_attrs: set[int] = set()
    for attr in collect_ast_nodes(node, ast.Attribute):
        if name_id(attr.value) == 'self':
            if attr.attr not in allowed_attrs: return True
            parent_attrs.add(id(attr.value))
    return any(n.id == 'self' and id(n) not in parent_attrs for n in collect_ast_nodes(node, ast.Name))


def _strip_param_del_stmts(stmts: Sequence[ast.stmt], param_name: str) -> list[ast.stmt]:
    return [s for s in stmts if not (isinstance(s, ast.Delete) and len(s.targets) == 1 and name_id(s.targets[0]) == param_name)]


def _has_return_stmt(stmts: Sequence[ast.stmt]) -> bool:
    return any(collect_ast_nodes(s, ast.Return) for s in stmts)


def _is_empty_list_expr(expr: ast.expr) -> bool:
    return isinstance(expr, ast.List) and not expr.elts


@dataclass(frozen=True)
class _ProbePlan:
    class_name: str
    mode: str
    ast_type_name: str
    result_attr: str
    result_attrs: tuple[str, ...]
    getter_methods: frozenset[str]
    default_expr_src: str
    init_params: tuple[tuple[str, str | None, str], ...]
    mutates_param_attr: str | None
    needed_semantic_imports: frozenset[str]
    needs_singledispatch: bool
    helper_name: str
    helper_source: str
    classmethods: tuple[_CmWrap, ...]
    list_mode: bool


def _parse_classmethod_wrapper(fn: ast.FunctionDef, result_attr: str, init_param_count: int) -> _CmWrap | None:
    if fn.args.vararg or fn.args.kwarg or len((pos_args := [*fn.args.posonlyargs, *fn.args.args])) < 2 or len((body := list(statements_after_docstring(fn.body)))) != 3: return None
    assign, visit_stmt, ret = body
    if not (isinstance(assign, ast.Assign) and len(assign.targets) == 1 and (probe_var := name_id(assign.targets[0])) and isinstance(assign.value, ast.Call) and name_id(assign.value.func) == pos_args[0].arg and len(assign.value.args) + len(assign.value.keywords) == init_param_count):
        return None
    if not (isinstance(visit_stmt, ast.Expr) and isinstance(visit_stmt.value, ast.Call) and attribute_name(visit_stmt.value.func, owner_name=probe_var) == 'visit' and len(visit_stmt.value.args) == 1 and not visit_stmt.value.keywords and (visited_arg := name_id(visit_stmt.value.args[0])) in (pnames := [a.arg for a in pos_args[1:]])):
        return None
    if not (isinstance(ret, ast.Return) and ret.value is not None): return None
    if attribute_name(ret.value, owner_name=probe_var) == result_attr: wrap_kind = 'raw'
    elif isinstance(ret.value, ast.Call) and not ret.value.keywords and len(ret.value.args) == 1 and (wfn := name_id(ret.value.func)) in {'tuple', 'bool', 'list'} and attribute_name(ret.value.args[0], owner_name=probe_var) == result_attr:
        wrap_kind = wfn
    else: return None
    init_arg_names = tuple(name_id(a) or '' for a in assign.value.args)
    return None if any(not n for n in init_arg_names) else (fn.name, pnames.index(visited_arg), wrap_kind, result_attr, init_arg_names, tuple(a.arg for a in fn.args.kwonlyargs))


class _SelfAttrRewriter(ast.NodeTransformer):
    def __init__(self, attr_map: dict[str, str], bare_return: ast.stmt | None = None) -> None:
        self._attr_map = attr_map
        self._bare_return = bare_return

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        return ast.Name(id=self._attr_map[node.attr], ctx=node.ctx) if name_id(node.value) == 'self' and node.attr in self._attr_map else node

    def visit_Return(self, node: ast.Return) -> ast.AST:
        self.generic_visit(node)
        return self._bare_return if self._bare_return is not None and node.value is None else node


def _rewrite_self_attrs(stmts: Sequence[ast.stmt], attr_map: dict[str, str], *, bare_return_expr: str | None = None, bare_return_continue: bool = False) -> list[str]:
    bare: ast.stmt | None = ast.Continue() if bare_return_continue else ast.Return(value=ast.parse(bare_return_expr, mode='eval').body) if bare_return_expr is not None else None
    rewriter = _SelfAttrRewriter(attr_map, bare)
    return [ast.unparse(rewriter.visit(ast.fix_missing_locations(ast.parse(ast.unparse(s)).body[0]))) for s in stmts]


def _render_single_res_body(raw_stmts: Sequence[ast.stmt], vparam: str, res_attr: str, res_ann: str | None, default_src: str, attr_map: dict[str, str]) -> list[str]:
    stmts = _strip_param_del_stmts(raw_stmts, vparam)
    if len(stmts) == 1 and isinstance((a0 := stmts[0]), ast.Assign) and len(a0.targets) == 1 and self_attr_name(a0.targets[0]) == res_attr and not any(self_attr_name(at) == res_attr for at in collect_ast_nodes(a0.value, ast.Attribute)):
        rewritten_ret = _rewrite_self_attrs([ast.Return(value=a0.value)], attr_map)
        if len(rewritten_ret) == 1 and rewritten_ret[0].startswith('return '): return rewritten_ret
    rewritten = _rewrite_self_attrs(stmts, attr_map, bare_return_expr='_result')
    if rewritten and rewritten[-1].startswith('_result = ') and all('_result' not in line for line in rewritten[:-1]) and not _has_return_stmt(stmts):
        return [*rewritten[:-1], f"return {rewritten[-1][len('_result = '):]}"]
    return [f"_result{(f': {res_ann}' if res_ann else '')} = {default_src}", *(sub for rs in rewritten for sub in rs.splitlines()), 'return _result']


def _extract_init_params_and_defaults(init_fn: ast.FunctionDef | None, class_default_attrs: list[tuple[str, ast.expr, str | None]]) -> tuple[list[tuple[str, str | None, str]], list[tuple[str, ast.expr, str | None]]] | None:
    stored_params: list[tuple[str, str | None, str]] = []
    default_attrs = list(class_default_attrs)
    if init_fn is None: return (stored_params, default_attrs)
    if init_fn.args.vararg or init_fn.args.kwarg or init_fn.args.defaults or init_fn.args.kw_defaults or init_fn.args.kwonlyargs: return None
    raw_params = [*init_fn.args.posonlyargs, *init_fn.args.args][1:]
    param_by_name = {p.arg: p for p in raw_params}
    for stmt in statements_after_docstring(init_fn.body):
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1: attr, val, ann_src = self_attr_name(stmt.targets[0]), stmt.value, None
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None: attr, val, ann_src = self_attr_name(stmt.target), stmt.value, ast.unparse(stmt.annotation)
        else: return None
        if attr is None or val is None: return None
        if (rhs := name_id(val)) in param_by_name:
            p = param_by_name[rhs]
            stored_params.append((rhs, None if p.annotation is None else ast.unparse(p.annotation), attr))
        else:
            default_attrs = [d for d in default_attrs if d[0] != attr]
            default_attrs.append((attr, val, ann_src))
    return (stored_params, default_attrs) if len(stored_params) == len(raw_params) else None


def _emit_probe_helper(helper_name: str, visit_fns: list[tuple[str, ast.FunctionDef]], stored_params: Sequence[tuple[str, str | None, str]], *, ret_ann: str, default_expr: str | None, body_for: object) -> tuple[str, bool]:
    extra_params = [f'{n}: {ann}' if ann else n for n, ann, _ in stored_params]
    sig_str = ', '.join(['node: ast.AST', *extra_params])
    if len(visit_fns) == 1:
        ast_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        body_lines: list[str] = body_for(ast_name, vfn, vparam)  # type: ignore[operator]
        if default_expr is not None and len(body_lines) == 1 and body_lines[0].startswith('return '):
            lines = [f'def {helper_name}({sig_str}){ret_ann}:', f'    {vparam} = as_ast(node, ast.{ast_name})', f"    return {default_expr} if {vparam} is None else ({body_lines[0][len('return '):]})"]
        else:
            lines = [f'def {helper_name}({sig_str}){ret_ann}:', f'    {vparam} = as_ast(node, ast.{ast_name})', f'    if {vparam} is None:', f"        return{f' {default_expr}' if default_expr is not None else ''}", *(f'    {bl}' for bl in body_lines)]
        return ('\n'.join(lines), False)
    del_names = ', '.join(['node', *(n for n, _, _ in stored_params)])
    lines = ['@singledispatch', f'def {helper_name}({sig_str}){ret_ann}:', f'    del {del_names}']
    if default_expr is not None: lines.append(f'    return {default_expr}')
    rendered = [(ast_name, vfn.args.args[1].arg, body_for(ast_name, vfn, vfn.args.args[1].arg), any(n.id == vfn.args.args[1].arg for s in _strip_param_del_stmts(statements_after_docstring(vfn.body), vfn.args.args[1].arg) for n in collect_ast_nodes(s, ast.Name))) for ast_name, vfn in visit_fns]  # type: ignore[operator]
    grouped_const: dict[tuple[str, ...], list[str]] = {}
    for ast_name, _, blines, uses_vp in rendered:
        if not uses_vp and default_expr is not None: grouped_const.setdefault(tuple(blines), []).append(ast_name)
    emitted_const: set[tuple[str, ...]] = set()
    for ast_name, vparam, blines, uses_vp in rendered:
        if not uses_vp and default_expr is not None:
            key = tuple(blines)
            if key in emitted_const: continue
            emitted_const.add(key)
            ast_names = grouped_const[key]
            lines.extend(['', *(f'@{helper_name}.register(ast.{an})' for an in ast_names), f"def {helper_name}_{ast_names[0].lower()}({', '.join([f'''node: {' | '.join(f'ast.{an}' for an in ast_names)}''', *extra_params])}){ret_ann}:", '    del node', *(f'    {bl}' for bl in blines)])
            continue
        lines.extend(['', f'@{helper_name}.register(ast.{ast_name})', f"def {helper_name}_{ast_name.lower()}({', '.join([f'{vparam}: ast.{ast_name}', *extra_params])}){ret_ann}:", *(f'    {bl}' for bl in blines)])
    return ('\n'.join(lines), True)


def _inspect_probe_class(cls_node: ast.ClassDef) -> _ProbePlan | None:
    if cls_node.decorator_list or cls_node.keywords or not cls_node.bases: return None
    base_names = tuple(b if (b := name_id(e)) is not None else f'{o}.{e.attr}' if isinstance(e, ast.Attribute) and (o := name_id(e.value)) else '' for e in cls_node.bases)
    if any(bn not in (_SHALLOW_BASE_NAMES | _VISITOR_BASE_NAMES | _VISITOR_MIXIN_BASE_NAMES) for bn in base_names): return None
    is_shallow = any(bn in _SHALLOW_BASE_NAMES for bn in base_names)
    is_visitor = not is_shallow and any(bn in _VISITOR_BASE_NAMES for bn in base_names)
    if not is_shallow and not is_visitor: return None
    init_fn: ast.FunctionDef | None = None
    generic_visit_fn: ast.FunctionDef | None = None
    visit_fns: list[tuple[str, ast.FunctionDef]] = []
    classmethod_fns: list[ast.FunctionDef] = []
    other_methods: list[ast.FunctionDef] = []
    class_default_attrs: list[tuple[str, ast.expr, str | None]] = []
    for item in statements_after_docstring(cls_node.body):
        if isinstance(item, ast.FunctionDef):
            decs = [name_id(d) for d in item.decorator_list]
            if item.name == '__init__':
                if decs: return None
                init_fn = item
            elif item.name == 'generic_visit':
                if decs or not _is_noop_generic_visit(item): return None
                generic_visit_fn = item
            elif item.name.startswith('visit_'):
                if decs or (an := item.name[6:]) not in _AST_NODE_TYPES: return None
                visit_fns.append((an, item))
            elif decs == ['classmethod']: classmethod_fns.append(item)
            else: other_methods.append(item)
        elif isinstance(item, ast.AnnAssign) and item.value is not None and (cn := name_id(item.target)):
            class_default_attrs.append((cn, item.value, ast.unparse(item.annotation)))
        elif isinstance(item, ast.Assign) and len(item.targets) == 1 and (cn := name_id(item.targets[0])):
            class_default_attrs.append((cn, item.value, None))
        else: return None
    if 'FunctionDefVisitorMixin' in base_names and any(an == 'FunctionDef' for an, _ in visit_fns) and not any(an == 'AsyncFunctionDef' for an, _ in visit_fns):
        visit_fns.append(('AsyncFunctionDef', next(fn for an, fn in visit_fns if an == 'FunctionDef')))
    if not visit_fns or any(n.id == cls_node.name for _, fn in visit_fns for n in collect_ast_nodes(fn, ast.Name)): return None
    if is_visitor and generic_visit_fn is None:
        if other_methods: return None
        return _inspect_dfs_or_collector(cls_node, init_fn, visit_fns, class_default_attrs, classmethod_fns)
    if (extracted := _extract_init_params_and_defaults(init_fn, class_default_attrs)) is None: return None
    stored_params, default_attrs = extracted
    if len(default_attrs) > 16: return None
    allowed_attrs = frozenset([*(a for _, _, a in stored_params), *(a for a, _, _ in default_attrs)])
    if any(len(fn.args.args) != 2 or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg or _has_self_visit_call(fn) or _has_super_or_cls_self_escape(fn, allowed_attrs) for _, fn in visit_fns): return None
    helper_name = _probe_helper_name(cls_node.name)
    if not default_attrs:
        if len(stored_params) != 1 or classmethod_fns or other_methods: return None
        p_name, p_ann, p_attr = stored_params[0]
        attr_map = {p_attr: p_name}
        src, is_sd = _emit_probe_helper(helper_name, visit_fns, stored_params, ret_ann=' -> None', default_expr=None, body_for=lambda _an, vfn, _vp: [sub for rs in _rewrite_self_attrs(statements_after_docstring(vfn.body), attr_map) for sub in rs.splitlines()])
        return _ProbePlan(cls_node.name, 'singledispatch_fn' if is_sd else 'single_fn', '' if is_sd else visit_fns[0][0], '', (), frozenset(), 'None', ((p_name, p_ann, p_attr),), p_attr, frozenset() if is_sd else frozenset({'as_ast'}), is_sd, helper_name, src, (), False)
    if len(default_attrs) > 1:
        if classmethod_fns or other_methods: return None
        res_attrs = tuple(a for a, _, _ in default_attrs)
        attr_map = {**{a: f'_r_{a}' for a in res_attrs}, **{pa: pn for pn, _, pa in stored_params}}
        default_tuple = f"({', '.join(ast.unparse(val) for _, val, _ in default_attrs)})"
        ret_tuple = f"({', '.join(f'_r_{a}' for a in res_attrs)})"
        init_lines = [f"_r_{a}{(f': {ann}' if ann else '')} = {ast.unparse(val)}" for a, val, ann in default_attrs]
        src, is_sd = _emit_probe_helper(helper_name, visit_fns, stored_params, ret_ann='', default_expr=default_tuple, body_for=lambda _an, vfn, vp: [*init_lines, *(sub for rs in _rewrite_self_attrs(_strip_param_del_stmts(statements_after_docstring(vfn.body), vp), attr_map, bare_return_expr=ret_tuple) for sub in rs.splitlines()), f'return {ret_tuple}'])
        return _ProbePlan(cls_node.name, 'multi_attr_fn', '' if is_sd else visit_fns[0][0], '', res_attrs, frozenset(), default_tuple, tuple(stored_params), None, frozenset() if is_sd else frozenset({'as_ast'}), is_sd, helper_name, src, (), False)
    res_attr, default_expr, res_ann = default_attrs[0]
    default_src = ast.unparse(default_expr)
    getters = [om.name for om in other_methods if not om.decorator_list and not om.args.kwonlyargs and not om.args.vararg and not om.args.kwarg and len(om.args.args) == 1 and len((ob := statements_after_docstring(om.body))) == 1 and isinstance(ob[0], ast.Return) and ob[0].value is not None and self_attr_name(ob[0].value) == res_attr]
    if len(getters) != len(other_methods): return None
    parsed_cms: list[_CmWrap] = []
    for cm in classmethod_fns:
        if (pcm := _parse_classmethod_wrapper(cm, res_attr, len(stored_params))) is None: return None
        parsed_cms.append(pcm)
    if not stored_params and len(visit_fns) == 1:
        ast_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        if len((vbody := _strip_param_del_stmts(statements_after_docstring(vfn.body), vparam))) == 1 and isinstance((a0 := vbody[0]), ast.Assign) and len(a0.targets) == 1 and self_attr_name(a0.targets[0]) == res_attr:
            inline_mode = (
                ('inline_is_ast', 'is_ast') if constant_bool(default_expr) is False and constant_bool(a0.value) is True else
                ('inline_as_ast', 'as_ast') if is_none_constant(default_expr) and name_id(a0.value) == vparam else
                ('inline_name_id', 'name_id') if ast_name == 'Name' and (is_none_constant(default_expr) or constant_str(default_expr) == '') and attribute_name(a0.value, owner_name=vparam) == 'id' else
                ('inline_attr_name', 'attribute_name') if ast_name == 'Attribute' and (is_none_constant(default_expr) or constant_str(default_expr) == '') and attribute_name(a0.value, owner_name=vparam) == 'attr' else None
            )
            if inline_mode is not None:
                return _ProbePlan(cls_node.name, inline_mode[0], ast_name, res_attr, (res_attr,), frozenset(getters), default_src, (), None, frozenset({inline_mode[1]}), False, '', '', tuple(parsed_cms), False)
    attr_map = {res_attr: '_result', **{pa: pn for pn, _, pa in stored_params}}
    src, is_sd = _emit_probe_helper(helper_name, visit_fns, stored_params, ret_ann=f' -> {res_ann}' if res_ann else '', default_expr=default_src, body_for=lambda _an, vfn, vp: _render_single_res_body(statements_after_docstring(vfn.body), vp, res_attr, res_ann, default_src, attr_map))
    return _ProbePlan(cls_node.name, 'singledispatch_fn' if is_sd else 'single_fn', '' if is_sd else visit_fns[0][0], res_attr, (res_attr,), frozenset(getters), default_src, tuple(stored_params), None, frozenset() if is_sd else frozenset({'as_ast'}), is_sd, helper_name, src, tuple(parsed_cms), _is_empty_list_expr(default_expr))


def _inspect_dfs_or_collector(cls_node: ast.ClassDef, init_fn: ast.FunctionDef | None, visit_fns: list[tuple[str, ast.FunctionDef]], class_default_attrs: list[tuple[str, ast.expr, str | None]], classmethod_fns: list[ast.FunctionDef]) -> _ProbePlan | None:
    if any(len(fn.args.args) != 2 or fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg for _, fn in visit_fns): return None
    if (extracted := _extract_init_params_and_defaults(init_fn, class_default_attrs)) is None: return None
    stored_params, default_attrs = extracted
    if not default_attrs or len(default_attrs) > 16: return None
    parsed_cms: list[_CmWrap] = []
    if classmethod_fns:
        if len(default_attrs) != 1: return None
        for cm in classmethod_fns:
            if (pcm := _parse_classmethod_wrapper(cm, default_attrs[0][0], len(stored_params))) is None: return None
            parsed_cms.append(pcm)
    if len(visit_fns) == 1 and not stored_params and len(default_attrs) == 1 and _is_empty_list_expr(default_attrs[0][1]) and not class_default_attrs:
        ast_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        res_attr = default_attrs[0][0]
        vbody = statements_after_docstring(vfn.body)
        if len(vbody) == 2 and _is_self_generic_visit_call(vbody[1], vparam) and isinstance(vbody[0], ast.Expr) and isinstance((ac := vbody[0].value), ast.Call) and not ac.keywords and len(ac.args) == 1 and isinstance(ac.func, ast.Attribute) and ac.func.attr == 'append' and self_attr_name(ac.func.value) == res_attr and name_id(ac.args[0]) == vparam:
            return _ProbePlan(cls_node.name, 'inline_collect', ast_name, res_attr, (res_attr,), frozenset(), '[]', (), None, frozenset({'collect_ast_nodes'}), False, '', '', tuple(parsed_cms), True)
    allowed = frozenset([*(a for _, _, a in stored_params), *(a for a, _, _ in default_attrs), 'generic_visit'])
    checked: list[tuple[str, str, list[ast.stmt]]] = []
    for ast_name, vfn in visit_fns:
        vparam = vfn.args.args[1].arg
        if _has_super_or_cls_self_escape(vfn, allowed) or not (vbody := list(statements_after_docstring(vfn.body))): return None
        is_leaf = ast_name in _LEAF_AST_TYPES
        if _is_self_generic_visit_call(vbody[-1], vparam): core = vbody[:-1]
        elif is_leaf: core = vbody
        else: return None
        if not core or any(_has_self_visit_call(st) or (not is_leaf and _has_return_stmt([st])) for st in core): return None
        if is_leaf and _has_return_stmt(core) and any(collect_ast_nodes(loop, ast.Return) for st in core for loop in (*collect_ast_nodes(st, ast.For), *collect_ast_nodes(st, ast.While))): return None
        checked.append((ast_name, vparam, core))
    helper_name = _camel_to_snake(cls_node.name)
    res_attrs = tuple(a for a, _, _ in default_attrs)
    single = len(res_attrs) == 1
    attr_map = {**({res_attrs[0]: '_result'} if single else {a: f'_r_{a}' for a in res_attrs}), **{pa: pn for pn, _, pa in stored_params}}
    sig_str = ', '.join(['root: ast.AST', *(f'{n}: {ann}' if ann else n for n, ann, _ in stored_params)])
    init_lines = [f"    _result{(f': {default_attrs[0][2]}' if default_attrs[0][2] else '')} = {ast.unparse(default_attrs[0][1])}"] if single else [f"    _r_{a}{(f': {ann}' if ann else '')} = {ast.unparse(val)}" for a, val, ann in default_attrs]
    ret_line = '    return _result' if single else f"    return ({', '.join(f'_r_{a}' for a in res_attrs)})"
    ret_ann = f' -> {default_attrs[0][2]}' if single and default_attrs[0][2] else ''
    default_src = ast.unparse(default_attrs[0][1]) if single else f"({', '.join(ast.unparse(val) for _, val, _ in default_attrs)})"
    if len(checked) == 1:
        ast_name, vparam, core = checked[0]
        lines = [f'def {helper_name}({sig_str}){ret_ann}:', *init_lines, f'    for {vparam} in iter_ast_nodes(root, ast.{ast_name}):', *(f'        {sub}' for rs in _rewrite_self_attrs(core, attr_map, bare_return_continue=True) for sub in rs.splitlines()), ret_line]
        return _ProbePlan(cls_node.name, 'dfs_fn', ast_name, res_attrs[0] if single else '', res_attrs, frozenset(), default_src, tuple(stored_params), None, frozenset({'iter_ast_nodes'}), False, helper_name, '\n'.join(lines), tuple(parsed_cms), single and _is_empty_list_expr(default_attrs[0][1]))
    lines = [f'def {helper_name}({sig_str}){ret_ann}:', *init_lines, '    for _ast_node in ast.walk(root):', '        match _ast_node:']
    for ast_name, vparam, core in checked:
        lines.extend([f'            case ast.{ast_name}() as {vparam}:', *(f'                {sub}' for rs in _rewrite_self_attrs(core, attr_map, bare_return_continue=True) for sub in rs.splitlines())])
    lines.append(ret_line)
    return _ProbePlan(cls_node.name, 'dfs_fn', '', res_attrs[0] if single else '', res_attrs, frozenset(), default_src, tuple(stored_params), None, frozenset(), False, helper_name, '\n'.join(lines), tuple(parsed_cms), single and _is_empty_list_expr(default_attrs[0][1]))


def _render_call_expr(plan: _ProbePlan, node_src: str, extra_args: Sequence[str], wrap_kind: str = 'raw') -> str:
    if plan.mode == 'inline_is_ast': expr = f'is_ast({node_src}, ast.{plan.ast_type_name})'
    elif plan.mode == 'inline_as_ast': expr = f'as_ast({node_src}, ast.{plan.ast_type_name})'
    elif plan.mode == 'inline_name_id': expr = f"(name_id({node_src}) or '')" if plan.default_expr_src in {"''", '""'} else f'name_id({node_src})'
    elif plan.mode == 'inline_attr_name': expr = f"(attribute_name({node_src}) or '')" if plan.default_expr_src in {"''", '""'} else f'attribute_name({node_src})'
    elif plan.mode == 'inline_collect':
        base = f'collect_ast_nodes({node_src}, ast.{plan.ast_type_name})'
        return base if wrap_kind == 'tuple' else f'bool({base})' if wrap_kind == 'bool' else f'list({base})'
    else: expr = f"{plan.helper_name}({', '.join([node_src, *extra_args])})"
    return f'{wrap_kind}({expr})' if wrap_kind in {'tuple', 'bool', 'list'} else expr


def _stmt_suites(node: ast.AST) -> tuple[list[ast.stmt], ...]:
    match node:
        case ast.Module() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.With() | ast.AsyncWith() | ast.ExceptHandler() | ast.match_case(): return (node.body,)
        case ast.If() | ast.For() | ast.AsyncFor() | ast.While(): return (node.body, node.orelse)
        case ast.Try() | ast.TryStar(): return (node.body, *(h.body for h in node.handlers), node.orelse, node.finalbody)
        case ast.Match(): return tuple(c.body for c in node.cases)
        case _: return ()


def _compute_line_starts(source: str) -> tuple[int, ...]:
    starts = [0]
    for line in source.splitlines(keepends=True): starts.append(starts[-1] + len(line))
    return tuple(starts)


def _node_span(starts: Sequence[int], node: ast.AST) -> tuple[int, int] | None:
    if not isinstance(node, (ast.expr, ast.stmt)) or node.end_lineno is None or node.end_col_offset is None: return None
    return (starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset)


def _seg(source: str, node: ast.AST) -> str: return ast.get_source_segment(source, node) or ast.unparse(node)


def _apply_edits(source: str, edits: Sequence[_SpanEdit]) -> str:
    ordered = sorted(edits, key=lambda e: (e[0], e[1]), reverse=True)
    for start, end, text in ordered: source = source[:start] + text + source[end:]
    return source


def _collect_caller_rewrites(tree: ast.Module, source: str, cls_node: ast.ClassDef, plan: _ProbePlan) -> list[_SpanEdit] | None:
    starts = _compute_line_starts(source)
    cls_start, cls_end = _class_line_bounds(cls_node)
    cm_by_name = {cm[0]: cm for cm in plan.classmethods}
    all_refs = {id(n): n for n in collect_ast_nodes(tree, ast.Name) if n.id == plan.class_name and not cls_start <= n.lineno <= cls_end}
    handled: set[int] = set()
    edits: list[_SpanEdit] = []
    for call in collect_ast_nodes(tree, ast.Call):
        if cls_start <= call.lineno <= cls_end or not isinstance(call.func, ast.Attribute): continue
        if isinstance(call.func.value, ast.Name) and call.func.value.id == plan.class_name:
            if (cm := cm_by_name.get(call.func.attr)) is None or call.keywords or len(call.args) != 1 + len(plan.init_params) or (span := _node_span(starts, call)) is None: return None
            edits.append((span[0], span[1], _render_call_expr(plan, _seg(source, call.args[cm[1]]), [_seg(source, a) for i, a in enumerate(call.args) if i != cm[1]], cm[2])))
            handled.add(id(call.func.value))
        elif call.func.attr == 'visit' and not call.keywords and len(call.args) == 1 and isinstance((ic := call.func.value), ast.Call) and not ic.keywords and isinstance(ic.func, ast.Name) and ic.func.id == plan.class_name:
            if plan.mutates_param_attr is None or len(ic.args) != len(plan.init_params) or (span := _node_span(starts, call)) is None: return None
            edits.append((span[0], span[1], _render_call_expr(plan, _seg(source, call.args[0]), [_seg(source, a) for a in ic.args])))
            handled.add(id(ic.func))
    pending: list[ast.AST] = [tree]
    while pending:
        for suite in _stmt_suites(pending.pop()):
            idx = 0
            while idx < len(suite):
                stmt = suite[idx]
                if not cls_start <= stmt.lineno <= cls_end and idx + 1 < len(suite) and isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and (pvar := name_id(stmt.targets[0])) and isinstance((ic := stmt.value), ast.Call) and not ic.keywords and isinstance(ic.func, ast.Name) and ic.func.id == plan.class_name and len(ic.args) == len(plan.init_params):
                    nxt = suite[idx + 1]
                    if isinstance(nxt, ast.Expr) and isinstance((vc := nxt.value), ast.Call) and not vc.keywords and len(vc.args) == 1 and attribute_name(vc.func, owner_name=pvar) == 'visit':
                        call_expr = _render_call_expr(plan, _seg(source, vc.args[0]), [_seg(source, a) for a in ic.args])
                        s0_start = starts[stmt.lineno - 1]
                        s1_end_line = nxt.end_lineno or nxt.lineno
                        s1_end = starts[s1_end_line - 1] + (nxt.end_col_offset or 0)
                        s1_line_end = starts[s1_end_line] if s1_end_line < len(starts) else len(source)
                        indent = ' ' * stmt.col_offset
                        if plan.mutates_param_attr is not None:
                            if not any(n.id == pvar for s in suite[idx + 2:] for n in collect_ast_nodes(s, ast.Name)):
                                edits.append((s0_start, s1_end, f'{indent}{call_expr}'))
                                handled.add(id(ic.func))
                                idx += 2
                                continue
                        else:
                            allowed_res = frozenset(plan.result_attrs)
                            reads: list[tuple[ast.expr, str]] = []
                            valid, first_only = True, False
                            for tail_i, tail in enumerate(suite[idx + 2:]):
                                reassigned = isinstance(tail, ast.Assign) and len(tail.targets) == 1 and name_id(tail.targets[0]) == pvar
                                scan_root: ast.AST = tail.value if reassigned and isinstance(tail, ast.Assign) else tail
                                c_names: set[int] = set()
                                c_attrs: set[int] = set()
                                for cn in collect_ast_nodes(scan_root, ast.Call):
                                    if not cn.args and not cn.keywords and isinstance((fa := cn.func), ast.Attribute) and name_id(fa.value) == pvar and fa.attr in plan.getter_methods:
                                        c_names.add(id(fa.value))
                                        c_attrs.add(id(fa))
                                        reads.append((cn, plan.result_attr))
                                for at in collect_ast_nodes(scan_root, ast.Attribute):
                                    if id(at) not in c_attrs and name_id(at.value) == pvar:
                                        if at.attr not in allowed_res: valid = False; break
                                        c_names.add(id(at.value))
                                        reads.append((at, at.attr))
                                if not valid or any(n.id == pvar and id(n) not in c_names for n in collect_ast_nodes(scan_root, ast.Name)): valid = False; break
                                if tail_i == 0 and len(reads) == 1: first_only = True
                                if reassigned: break
                            if valid and reads:
                                if len(plan.result_attrs) == 1:
                                    if len(reads) == 1 and first_only and '#' not in source[s0_start:s1_line_end] and not isinstance(suite[idx + 2], (ast.For, ast.While)):
                                        if (rspan := _node_span(starts, reads[0][0])) is None: return None
                                        edits.extend([(s0_start, s1_line_end, ''), (rspan[0], rspan[1], call_expr)])
                                    else:
                                        edits.append((s0_start, s1_end, f'{indent}{pvar} = {call_expr}'))
                                        for rn, _ in reads:
                                            if (rspan := _node_span(starts, rn)) is None: return None
                                            edits.append((rspan[0], rspan[1], pvar))
                                else:
                                    read_attrs = {a for _, a in reads}
                                    lhs = ', '.join(f'_{pvar}_{a}' if a in read_attrs else '_' for a in plan.result_attrs)
                                    edits.append((s0_start, s1_end, f'{indent}{lhs} = {call_expr}'))
                                    for rn, an in reads:
                                        if (rspan := _node_span(starts, rn)) is None: return None
                                        edits.append((rspan[0], rspan[1], f'_{pvar}_{an}'))
                                handled.add(id(ic.func))
                                idx += 2
                                continue
                pending.append(stmt)
                idx += 1
    return None if set(all_refs) != handled else edits


def _sync_imports(source: str, semantic_names: frozenset[str], needs_sd: bool) -> str:
    tree = ast.parse(source)
    existing_sem: set[str] = set()
    has_sd, last_end, seen = False, 0, False
    for stmt in statements_after_docstring(tree.body):
        if isinstance(stmt, ast.ImportFrom):
            seen, last_end = True, max(last_end, stmt.end_lineno or stmt.lineno)
            if stmt.module == 'nominal_refactor_advisor.semantic_match': existing_sem.update(a.name for a in stmt.names if a.asname is None)
            elif stmt.module == 'functools' and any(a.name == 'singledispatch' and a.asname is None for a in stmt.names): has_sd = True
        elif isinstance(stmt, ast.Import): seen, last_end = True, max(last_end, stmt.end_lineno or stmt.lineno)
        elif seen: break
    add = ([('from functools import singledispatch')] if needs_sd and not has_sd else []) + ([f"from nominal_refactor_advisor.semantic_match import {', '.join(sorted(semantic_names - existing_sem))}"] if semantic_names - existing_sem else [])
    if add:
        lines = source.splitlines(keepends=True)
        source = ''.join(lines[:last_end]) + ''.join(f'{ln}\n' for ln in add) + ''.join(lines[last_end:])
        tree = ast.parse(source)
    if any(n.id == 'ShallowAstNodeProbe' for n in collect_ast_nodes(tree, ast.Name)): return source
    starts = _compute_line_starts(source)
    prune: list[_SpanEdit] = []
    for stmt in tree.body:
        if isinstance(stmt, ast.ImportFrom) and stmt.module == 'nominal_refactor_advisor.ast_projection' and len((keep := [a for a in stmt.names if a.name != 'ShallowAstNodeProbe'])) != len(stmt.names):
            end_ln = stmt.end_lineno or stmt.lineno
            prune.append((starts[stmt.lineno - 1], starts[end_ln] if end_ln < len(starts) else len(source), '' if not keep else f"from nominal_refactor_advisor.ast_projection import {', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in keep)}\n"))
    if not prune: return source
    updated = _apply_edits(source, prune)
    ast.parse(updated)
    return updated


def collapse_probes_in_source(source: str, target_names: frozenset[str] | None = None, externally_referenced: frozenset[str] = frozenset()) -> tuple[str, tuple[str, ...]]:
    current, collapsed, needed_sem, needs_sd = source, [], set(), False
    while True:
        tree = ast.parse(current)
        found = False
        for stmt in tree.body:
            if not isinstance(stmt, ast.ClassDef) or (target_names is not None and stmt.name not in target_names) or stmt.name in externally_referenced: continue
            if (plan := _inspect_probe_class(stmt)) is None or (rewrites := _collect_caller_rewrites(tree, current, stmt, plan)) is None: continue
            starts = _compute_line_starts(current)
            c_start, c_end = _class_line_bounds(stmt)
            all_edits = sorted([*rewrites, (starts[c_start - 1], starts[c_end] if c_end < len(starts) else len(current), f'{plan.helper_source}\n' if plan.helper_source else '')], key=lambda e: (e[0], e[1]), reverse=True)
            if any(all_edits[i][0] < all_edits[i + 1][1] for i in range(len(all_edits) - 1)): continue
            updated = _apply_edits(current, all_edits)
            ast.parse(updated)
            current, found = updated, True
            collapsed.append(stmt.name)
            needed_sem.update(plan.needed_semantic_imports)
            needs_sd = needs_sd or plan.needs_singledispatch
            break
        if not found: break
    if not collapsed: return (source, ())
    current = _sync_imports(current, frozenset(needed_sem), needs_sd)
    ast.parse(current)
    return (current, tuple(collapsed))


@dataclass(frozen=True, kw_only=True)
class CollapseShallowAstProbeOperation(RepositorySourceReprovedOperation):
    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        NeedsInput.fail_if(not (qualname := self.target.qualname) or '.' in qualname, 'collapse-ast-probe requires a top-level class name', NeededInput.OPERATION)
        cls_obj = OverlapClass.require(snapshot, self.target)
        parsed = snapshot.parsed_module_for_source_path(source_path)
        if (descendants := snapshot.compact_class_index.descendant_symbols(cls_obj.facts.symbol)):
            raise NeedsInput(f'`{qualname}` has {len(descendants)} subclass(es); not a leaf probe.', NeededInput.PROOF)
        for mod in snapshot.parsed_modules:
            NeedsInput.fail_if(mod.file_path != source_path and qualname in mod.source, f'`{qualname}` is referenced outside `{source_path}` (in `{mod.file_path}`).', NeededInput.PROOF)
        updated, collapsed = collapse_probes_in_source(parsed.source, target_names=frozenset({qualname}))
        NeedsInput.fail_if(qualname not in collapsed or updated == parsed.source, f'`{qualname}` does not match a provable collapsible AST probe pattern.', NeededInput.PROOF)
        return (SourceTextGeometry(parsed.source).nominal_edit(file_path=source_path, replacements=(SourceTextSpanReplacement.from_offsets(start_offset=0, end_offset=len(parsed.source), replacement_source=updated),), rationale=self.rationale_text(f'Collapse `{qualname}` AST probe onto direct `semantic_match` / `@singledispatch`.')),)


__all__ = ['CollapseShallowAstProbeOperation', 'collapse_probes_in_source']
