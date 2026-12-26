from __future__ import annotations

import ast
import copy
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit, SourceTextGeometry, SourceTextSpanReplacement
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _class_line_bounds
from nominal_refactor_advisor.refactors.singledispatch_to_match import _check_zero_laundering_and_compression
from nominal_refactor_advisor.semantic_match import attribute_name, collect_ast_nodes, name_id, self_attr_name, statements_after_docstring

_CAMEL_1 = re.compile(r'(.)([A-Z][a-z]+)')
_CAMEL_2 = re.compile(r'([a-z0-9])([A-Z])')
_AST_NODE_TYPES: frozenset[str] = frozenset(n for n in dir(ast) if n and n[0].isupper())
_VISITOR_BASES: frozenset[str] = frozenset({'ast.NodeVisitor', 'NodeVisitor', 'AstNodeVisitor'})
_LEAF_AST_TYPES: frozenset[str] = frozenset({
    'Name', 'Constant', 'Import', 'ImportFrom', 'Pass', 'Break', 'Continue', 'Global', 'Nonlocal',
})


def _camel_to_snake(name: str) -> str:
    prefix = '_' if name.startswith('_') else '_'
    stem = _CAMEL_2.sub(r'\1_\2', _CAMEL_1.sub(r'\1_\2', name.lstrip('_'))).lower()
    return f'{prefix}{stem}'


def _base_dotted_name(expr: ast.expr) -> str:
    match expr:
        case ast.Name(id=nm):
            return nm
        case ast.Attribute(value=ast.Name(id=owner), attr=attr):
            return f'{owner}.{attr}'
    return ''


def _stmt_suites(node: ast.AST) -> tuple[list[ast.stmt], ...]:
    match node:
        case ast.Module() | ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.With() | ast.AsyncWith() | ast.ExceptHandler() | ast.match_case():
            return (node.body,)
        case ast.If() | ast.For() | ast.AsyncFor() | ast.While():
            return (node.body, node.orelse)
        case ast.Try() | ast.TryStar():
            return (node.body, *(h.body for h in node.handlers), node.orelse, node.finalbody)
        case ast.Match():
            return tuple(c.body for c in node.cases)
        case _:
            return ()


def _compute_line_starts(source: str) -> tuple[int, ...]:
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return tuple(starts)


def _node_span(starts: Sequence[int], node: ast.AST) -> tuple[int, int] | None:
    if not isinstance(node, (ast.expr, ast.stmt)) or node.end_lineno is None or node.end_col_offset is None:
        return None
    return (starts[node.lineno - 1] + node.col_offset, starts[node.end_lineno - 1] + node.end_col_offset)


def _seg(source: str, node: ast.AST) -> str:
    return ast.get_source_segment(source, node) or ast.unparse(node)


def _is_generic_visit_call(stmt: ast.stmt, param_name: str) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and not stmt.value.keywords
        and len(stmt.value.args) == 1
        and self_attr_name(stmt.value.func) == 'generic_visit'
        and name_id(stmt.value.args[0]) == param_name
    )


def _is_order_insensitive_init(expr: ast.expr) -> bool:
    match expr:
        case ast.Call(func=ast.Name(id='set'), args=[], keywords=[]):
            return True
        case ast.Constant(value=bool()):
            return True
    return False


def _extract_constant_generic_return(fn: ast.FunctionDef) -> tuple[str, str] | None:
    if fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs or len(fn.args.args) != 2:
        return None
    p1 = fn.args.args[1].arg
    stmts = [
        s for s in statements_after_docstring(fn.body)
        if not (isinstance(s, ast.Delete) and len(s.targets) == 1 and name_id(s.targets[0]) == p1)
    ]
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return):
        return None
    val = stmts[0].value
    val_src = 'None' if val is None else ast.unparse(val)
    if val is not None and any(isinstance(n, ast.Name) and n.id in ('self', p1) for n in ast.walk(val)):
        return None
    ret_ann = ast.unparse(fn.returns) if fn.returns is not None else ''
    return (val_src, ret_ann)


def _merge_return_annotations(anns: Sequence[str]) -> str:
    parts: list[str] = []
    for raw in anns:
        if not raw:
            continue
        for piece in (p.strip() for p in raw.split('|')):
            if piece and piece not in parts:
                parts.append(piece)
    return ' | '.join(parts)


@dataclass(frozen=True, slots=True)
class VisitorToMatchCandidate:
    """Strictly typed leverage candidate handed from discovery to CLI chain emission."""

    location: str
    estimated_net_loc: int
    net_classes: int
    file_path: str
    class_qualname: str
    visit_method_count: int
    command: str
    step: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class VisitorParamSpec:
    name: str
    annotation: str
    attr_name: str


@dataclass(frozen=True, slots=True)
class VisitorStateSpec:
    attr_name: str
    local_name: str
    init_expr_src: str
    annotation: str
    is_rebound: bool


@dataclass(frozen=True, slots=True)
class VisitorMatchArm:
    ast_types: tuple[str, ...]
    param_name: str
    body_stmts: tuple[ast.stmt, ...]
    appends_generic_visit: bool


@dataclass(frozen=True, slots=True)
class VisitorHelperMethod:
    name: str
    fn_node: ast.FunctionDef


class _VisitorRenderMode(ABC):
    @abstractmethod
    def render_function(self, plan: VisitorToMatchPlan) -> str: ...


@dataclass(frozen=True, slots=True)
class _ReturnMatchVisitorMode(_VisitorRenderMode):
    default_return_src: str
    return_annotation: str

    def render_function(self, plan: VisitorToMatchPlan) -> str:
        sig_parts = ['node: ast.AST', *(f'{p.name}: {p.annotation}' if p.annotation else p.name for p in plan.params)]
        ret_sig = f' -> {self.return_annotation}' if self.return_annotation else ''
        lines = [f"def {plan.helper_name}({', '.join(sig_parts)}){ret_sig}:", '    match node:']
        for arm in plan.arms:
            pat = ' | '.join(f'ast.{at}()' for at in arm.ast_types)
            case_hdr = f'        case {pat}:' if arm.param_name == 'node' else f'        case {pat} as {arm.param_name}:'
            lines.append(case_hdr)
            rewritten = _rewrite_visitor_stmts(
                arm.body_stmts,
                attr_map=plan.attr_map,
                const_map=plan.const_exprs,
                visit_fn_name=plan.helper_name,
                visit_extra_args=tuple(p.name for p in plan.params),
                helper_names=frozenset(),
                expand_generic_visit=False,
            )
            for stmt_src in rewritten:
                lines.extend(f'            {sub}' for sub in stmt_src.splitlines())
        lines.append('        case _:')
        lines.append(f'            return {self.default_return_src}')
        return '\n'.join(lines)


@dataclass(frozen=True, slots=True)
class _FlatWalkCollectorMode(_VisitorRenderMode):
    accepts_iterable: bool

    def render_function(self, plan: VisitorToMatchPlan) -> str:
        root_param = 'roots: Sequence[ast.AST]' if self.accepts_iterable else 'root: ast.AST'
        sig_parts = [root_param, *(f'{p.name}: {p.annotation}' if p.annotation else p.name for p in plan.params)]
        ret_sig = _collector_return_annotation(plan)
        lines = [f"def {plan.helper_name}({', '.join(sig_parts)}){ret_sig}:"]
        for st in plan.state_attrs:
            ann = f': {st.annotation}' if st.annotation else ''
            lines.append(f'    {st.local_name}{ann} = {st.init_expr_src}')
        if self.accepts_iterable:
            lines.append('    for _root in roots:')
            lines.append('        for _node in ast.walk(_root):')
            lines.append('            match _node:')
            case_indent = '                '
            body_indent = '                    '
        else:
            lines.append('    for _node in ast.walk(root):')
            lines.append('        match _node:')
            case_indent = '            '
            body_indent = '                '
        for arm in plan.arms:
            pat = ' | '.join(f'ast.{at}()' for at in arm.ast_types)
            lines.append(f'{case_indent}case {pat} as {arm.param_name}:')
            rewritten = _rewrite_visitor_stmts(
                arm.body_stmts,
                attr_map=plan.attr_map,
                const_map=plan.const_exprs,
                visit_fn_name='_visit',
                visit_extra_args=(),
                helper_names=frozenset(),
                expand_generic_visit=False,
                bare_return_continue=True,
            )
            for stmt_src in rewritten:
                lines.extend(f'{body_indent}{sub}' for sub in stmt_src.splitlines())
        lines.append(f'    {_collector_return_stmt(plan)}')
        return '\n'.join(lines)


@dataclass(frozen=True, slots=True)
class _RecursiveDfsVisitorMode(_VisitorRenderMode):
    accepts_iterable: bool

    def render_function(self, plan: VisitorToMatchPlan) -> str:
        root_param = 'roots: Sequence[ast.AST]' if self.accepts_iterable else 'root: ast.AST'
        sig_parts = [root_param, *(f'{p.name}: {p.annotation}' if p.annotation else p.name for p in plan.params)]
        ret_sig = _collector_return_annotation(plan)
        lines = [f"def {plan.helper_name}({', '.join(sig_parts)}){ret_sig}:"]
        for st in plan.state_attrs:
            ann = f': {st.annotation}' if st.annotation else ''
            lines.append(f'    {st.local_name}{ann} = {st.init_expr_src}')
        rebound_names = tuple(st.local_name for st in plan.state_attrs if st.is_rebound)
        helper_names = frozenset(h.name for h in plan.helper_methods)
        for h in plan.helper_methods:
            h_args = _format_helper_args(h.fn_node.args)
            h_ret = f' -> {ast.unparse(h.fn_node.returns)}' if h.fn_node.returns is not None else ''
            lines.append(f'    def {h.name}({h_args}){h_ret}:')
            if rebound_names:
                lines.append(f"        nonlocal {', '.join(rebound_names)}")
            h_body = _rewrite_visitor_stmts(
                statements_after_docstring(h.fn_node.body),
                attr_map=plan.attr_map,
                const_map=plan.const_exprs,
                visit_fn_name='_visit',
                visit_extra_args=(),
                helper_names=helper_names,
                expand_generic_visit=True,
            )
            for stmt_src in h_body:
                lines.extend(f'        {sub}' for sub in stmt_src.splitlines())
        lines.append('    def _visit(_node: ast.AST) -> None:')
        if rebound_names:
            lines.append(f"        nonlocal {', '.join(rebound_names)}")
        lines.append('        match _node:')
        for arm in plan.arms:
            pat = ' | '.join(f'ast.{at}()' for at in arm.ast_types)
            lines.append(f'            case {pat} as {arm.param_name}:')
            rewritten = _rewrite_visitor_stmts(
                arm.body_stmts,
                attr_map=plan.attr_map,
                const_map=plan.const_exprs,
                visit_fn_name='_visit',
                visit_extra_args=(),
                helper_names=helper_names,
                expand_generic_visit=True,
            )
            for stmt_src in rewritten:
                lines.extend(f'                {sub}' for sub in stmt_src.splitlines())
            if arm.appends_generic_visit:
                lines.append(f'                for _child in ast.iter_child_nodes({arm.param_name}):')
                lines.append('                    _visit(_child)')
        lines.append('            case _:')
        lines.append('                for _child in ast.iter_child_nodes(_node):')
        lines.append('                    _visit(_child)')
        if self.accepts_iterable:
            lines.append('    for _root in roots:')
            lines.append('        _visit(_root)')
        else:
            lines.append('    _visit(root)')
        if plan.state_attrs:
            lines.append(f'    {_collector_return_stmt(plan)}')
        return '\n'.join(lines)


@dataclass(frozen=True, slots=True)
class VisitorToMatchPlan:
    """Canonical IR shared by proof/validation and source-edit emission for collapse-visitor-to-match."""

    cls_obj: OverlapClass
    parsed: ParsedModule
    helper_name: str
    mode: _VisitorRenderMode
    params: tuple[VisitorParamSpec, ...]
    state_attrs: tuple[VisitorStateSpec, ...]
    const_exprs: Mapping[str, ast.expr]
    attr_map: Mapping[str, str]
    arms: tuple[VisitorMatchArm, ...]
    helper_methods: tuple[VisitorHelperMethod, ...]
    caller_edits: tuple[tuple[int, int, str], ...]
    needs_sequence_import: bool


def _collector_return_annotation(plan: VisitorToMatchPlan) -> str:
    if not plan.state_attrs:
        return ' -> None'
    if len(plan.state_attrs) == 1:
        ann = plan.state_attrs[0].annotation
        return f' -> {ann}' if ann else ''
    if all(st.annotation for st in plan.state_attrs):
        return f" -> tuple[{', '.join(st.annotation for st in plan.state_attrs)}]"
    return ''


def _collector_return_stmt(plan: VisitorToMatchPlan) -> str:
    if len(plan.state_attrs) == 1:
        return f'return {plan.state_attrs[0].local_name}'
    return f"return ({', '.join(st.local_name for st in plan.state_attrs)})"


def _format_helper_args(fn_args: ast.arguments) -> str:
    stripped = ast.arguments(
        posonlyargs=list(fn_args.posonlyargs),
        args=list(fn_args.args[1:]),
        vararg=fn_args.vararg,
        kwonlyargs=list(fn_args.kwonlyargs),
        kw_defaults=list(fn_args.kw_defaults),
        kwarg=fn_args.kwarg,
        defaults=list(fn_args.defaults),
    )
    return ast.unparse(stripped)


def _rewrite_visitor_stmts(
    stmts: Sequence[ast.stmt],
    *,
    attr_map: Mapping[str, str],
    const_map: Mapping[str, ast.expr],
    visit_fn_name: str,
    visit_extra_args: Sequence[str],
    helper_names: frozenset[str],
    expand_generic_visit: bool,
    bare_return_continue: bool = False,
) -> list[str]:
    def _rep_expr(node: ast.AST) -> ast.AST | None:
        match node:
            case ast.Call(func=ast.Attribute(value=ast.Name(id='self'), attr='visit'), args=[arg0], keywords=[]):
                extra = [ast.Name(id=a, ctx=ast.Load()) for a in visit_extra_args]
                return ast.Call(func=ast.Name(id=visit_fn_name, ctx=ast.Load()), args=[arg0, *extra], keywords=[])
            case ast.Call(func=ast.Attribute(value=ast.Name(id='self'), attr=hname), args=args, keywords=kws) if hname in helper_names:
                return ast.Call(func=ast.Name(id=hname, ctx=ast.Load()), args=args, keywords=kws)
            case ast.Attribute(value=ast.Name(id='self'), attr=aname) if aname in attr_map:
                return ast.Name(id=attr_map[aname], ctx=node.ctx)
            case ast.Attribute(value=ast.Name(id='self'), attr=cname) if cname in const_map and isinstance(node.ctx, ast.Load):
                return copy.deepcopy(const_map[cname])
            case ast.Return(value=None) if bare_return_continue:
                return ast.Continue()
        return None

    out: list[str] = []
    for st in stmts:
        if expand_generic_visit and isinstance(st, ast.Expr) and isinstance(st.value, ast.Call) and not st.value.keywords and len(st.value.args) == 1 and self_attr_name(st.value.func) == 'generic_visit':
            arg_src = ast.unparse(rewrite_ast(copy.deepcopy(st.value.args[0]), _rep_expr, preorder=True))
            out.append(f'for _child in ast.iter_child_nodes({arg_src}):\n    {visit_fn_name}(_child)')
            continue
        rewritten = rewrite_ast(copy.deepcopy(st), _rep_expr, preorder=True)
        ast.fix_missing_locations(rewritten)
        out.append(ast.unparse(rewritten))
    return out


def _self_usage_unsafe_reason(
    fns: Sequence[ast.FunctionDef],
    *,
    allowed_attrs: frozenset[str],
    allowed_methods: frozenset[str],
    allow_visit: bool,
    allow_generic_visit: bool,
) -> str | None:
    valid_attrs = allowed_attrs | allowed_methods | ({'visit'} if allow_visit else set()) | ({'generic_visit'} if allow_generic_visit else set())
    for fn in fns:
        if any(n.id == 'super' for n in collect_ast_nodes(fn, ast.Name)):
            return f'`{fn.name}` calls `super()`'
        parent_attrs: set[int] = set()
        for attr in collect_ast_nodes(fn, ast.Attribute):
            if name_id(attr.value) == 'self':
                if attr.attr not in valid_attrs:
                    return f'`{fn.name}` accesses unsupported `self.{attr.attr}`'
                parent_attrs.add(id(attr.value))
        if any(n.id == 'self' and id(n) not in parent_attrs for n in collect_ast_nodes(fn, ast.Name)):
            return f'`{fn.name}` escapes bare `self`'
        for call in collect_ast_nodes(fn, ast.Call):
            if self_attr_name(call.func) == 'visit' and (len(call.args) != 1 or call.keywords):
                return f'`{fn.name}` calls `self.visit(...)` with non-unary arguments'
            if self_attr_name(call.func) == 'generic_visit' and (len(call.args) != 1 or call.keywords):
                return f'`{fn.name}` calls `self.generic_visit(...)` with non-unary arguments'
    return None


def _rebound_self_attrs(fns: Sequence[ast.FunctionDef], state_attrs: frozenset[str]) -> frozenset[str]:
    rebound: set[str] = set()
    for fn in fns:
        for sub in ast.walk(fn):
            match sub:
                case ast.Assign(targets=tgts):
                    for t in tgts:
                        if (an := self_attr_name(t)) in state_attrs:
                            rebound.add(an)
                case ast.AugAssign(target=t) | ast.AnnAssign(target=t):
                    if (an := self_attr_name(t)) in state_attrs:
                        rebound.add(an)
    return frozenset(rebound)


def _extract_visitor_init(
    init_fn: ast.FunctionDef | None,
) -> tuple[list[VisitorParamSpec], list[tuple[str, ast.expr, str]]] | None:
    params: list[VisitorParamSpec] = []
    states: list[tuple[str, ast.expr, str]] = []
    if init_fn is None:
        return (params, states)
    if init_fn.args.vararg or init_fn.args.kwarg or init_fn.args.defaults or init_fn.args.kw_defaults or init_fn.args.kwonlyargs:
        return None
    raw_params = [*init_fn.args.posonlyargs, *init_fn.args.args][1:]
    param_by_name = {p.arg: p for p in raw_params}
    for stmt in statements_after_docstring(init_fn.body):
        match stmt:
            case ast.Assign(targets=[tgt], value=val):
                attr = self_attr_name(tgt)
                ann = ''
            case ast.AnnAssign(target=tgt, annotation=ann_node, value=val) if val is not None:
                attr = self_attr_name(tgt)
                ann = ast.unparse(ann_node)
            case _:
                return None
        if attr is None:
            return None
        if (rhs := name_id(val)) in param_by_name:
            p = param_by_name[rhs]
            p_ann = ast.unparse(p.annotation) if p.annotation is not None else ann
            params.append(VisitorParamSpec(name=rhs, annotation=p_ann, attr_name=attr))
        else:
            if any(isinstance(n, ast.Name) and n.id == 'self' for n in ast.walk(val)):
                return None
            states = [s for s in states if s[0] != attr]
            states.append((attr, val, ann))
    if len(params) != len(raw_params):
        return None
    return (params, states)


def _extract_visitor_structure(
    cls_node: ast.ClassDef,
) -> tuple[
    list[VisitorParamSpec],
    list[VisitorStateSpec],
    dict[str, ast.expr],
    list[VisitorMatchArm],
    list[VisitorHelperMethod],
    tuple[str, str] | None,
] | None:
    if cls_node.decorator_list or cls_node.keywords or not cls_node.bases:
        return None
    if not all(_base_dotted_name(b) in (_VISITOR_BASES | {'object'}) for b in cls_node.bases):
        return None
    if not any(_base_dotted_name(b) in _VISITOR_BASES for b in cls_node.bases):
        return None

    init_fn: ast.FunctionDef | None = None
    generic_visit_fn: ast.FunctionDef | None = None
    visit_by_name: dict[str, ast.FunctionDef] = {}
    visit_order: list[str] = []
    aliases: dict[str, str] = {}
    helper_methods: list[VisitorHelperMethod] = []
    const_exprs: dict[str, ast.expr] = {}

    for item in statements_after_docstring(cls_node.body):
        match item:
            case ast.FunctionDef(name='__init__', decorator_list=[]):
                init_fn = item
            case ast.FunctionDef(name='generic_visit', decorator_list=[]):
                generic_visit_fn = item
            case ast.FunctionDef(name=fn_name, decorator_list=[]) if fn_name.startswith('visit_'):
                an = fn_name[6:]
                if an not in _AST_NODE_TYPES or len(item.args.args) != 2 or item.args.kwonlyargs or item.args.vararg or item.args.kwarg:
                    return None
                visit_by_name[an] = item
                visit_order.append(an)
            case ast.FunctionDef(name=fn_name, decorator_list=[]) if fn_name.startswith('_') and not fn_name.startswith('__'):
                if not item.args.args:
                    return None
                helper_methods.append(VisitorHelperMethod(name=fn_name, fn_node=item))
            case ast.Assign(targets=[ast.Name(id=lhs)], value=ast.Name(id=rhs)) if lhs.startswith('visit_') and rhs.startswith('visit_'):
                lhs_an, rhs_an = lhs[6:], rhs[6:]
                if lhs_an not in _AST_NODE_TYPES or rhs_an not in _AST_NODE_TYPES:
                    return None
                aliases[lhs_an] = rhs_an
            case ast.AnnAssign(target=ast.Name(id=cname), value=cval) if cval is not None:
                const_exprs[cname] = cval
            case ast.Assign(targets=[ast.Name(id=cname)], value=cval):
                const_exprs[cname] = cval
            case _:
                return None

    if not visit_order:
        return None
    for src_an, dst_an in aliases.items():
        if dst_an not in visit_by_name:
            return None

    extracted_init = _extract_visitor_init(init_fn)
    if extracted_init is None:
        return None
    params, raw_states = extracted_init

    all_fns = [*visit_by_name.values(), *(h.fn_node for h in helper_methods)]
    if any(n.id == cls_node.name for fn in all_fns for n in collect_ast_nodes(fn, ast.Name)):
        return None

    const_ret = _extract_constant_generic_return(generic_visit_fn) if generic_visit_fn is not None else None
    if generic_visit_fn is not None and const_ret is None:
        return None
    if const_ret is not None and (raw_states or helper_methods):
        return None

    state_names = frozenset(s[0] for s in raw_states)
    rebound = _rebound_self_attrs(all_fns, state_names)
    used_locals = {p.name for p in params}
    state_specs: list[VisitorStateSpec] = []
    for attr_name, init_expr, ann in raw_states:
        loc = attr_name.lstrip('_') or attr_name
        if loc in used_locals or loc in ('root', 'roots', 'node', '_node', '_child', '_root', '_visit'):
            loc = f'_s_{loc}'
        used_locals.add(loc)
        state_specs.append(VisitorStateSpec(
            attr_name=attr_name,
            local_name=loc,
            init_expr_src=ast.unparse(init_expr),
            annotation=ann,
            is_rebound=attr_name in rebound,
        ))

    unsafe = _self_usage_unsafe_reason(
        all_fns,
        allowed_attrs=frozenset(p.attr_name for p in params) | state_names | frozenset(const_exprs),
        allowed_methods=frozenset(h.name for h in helper_methods),
        allow_visit=True,
        allow_generic_visit=const_ret is None,
    )
    if unsafe is not None:
        return None

    grouped_aliases: dict[str, list[str]] = defaultdict(list)
    for lhs_an, rhs_an in aliases.items():
        grouped_aliases[rhs_an].append(lhs_an)

    arms: list[VisitorMatchArm] = []
    for an in visit_order:
        fn = visit_by_name[an]
        vparam = fn.args.args[1].arg
        body = list(statements_after_docstring(fn.body))
        if not body:
            return None
        ast_types = (an, *grouped_aliases.get(an, ()))
        appends_gv = False
        if const_ret is None and _is_generic_visit_call(body[-1], vparam):
            body = body[:-1]
            appends_gv = True
        if not body:
            return None
        arms.append(VisitorMatchArm(
            ast_types=ast_types,
            param_name=vparam,
            body_stmts=tuple(body),
            appends_generic_visit=appends_gv,
        ))

    return (params, state_specs, const_exprs, arms, helper_methods, const_ret)


def _collect_visitor_caller_rewrites(
    tree: ast.Module,
    source: str,
    cls_node: ast.ClassDef,
    *,
    helper_name: str,
    params: Sequence[VisitorParamSpec],
    state_attrs: Sequence[VisitorStateSpec],
    is_return_mode: bool,
) -> tuple[list[tuple[int, int, str]], bool, bool] | None:
    starts = _compute_line_starts(source)
    cls_start, cls_end = _class_line_bounds(cls_node)
    cls_name = cls_node.name
    all_refs = {id(n): n for n in collect_ast_nodes(tree, ast.Name) if n.id == cls_name and not cls_start <= n.lineno <= cls_end}
    if not all_refs:
        return None
    handled: set[int] = set()
    edits: list[tuple[int, int, str]] = []
    saw_single_call = False
    saw_loop_call = False
    state_attr_names = frozenset(st.attr_name for st in state_attrs)

    def _call_str(root_src: str, extra_args: Sequence[str]) -> str:
        return f"{helper_name}({', '.join([root_src, *extra_args])})"

    # 1. Inline `Visitor(args...).visit(root)` calls (return-value visitors & void mutators)
    if is_return_mode or not state_attrs:
        for call in collect_ast_nodes(tree, ast.Call):
            if cls_start <= call.lineno <= cls_end:
                continue
            if (
                isinstance(call.func, ast.Attribute)
                and call.func.attr == 'visit'
                and not call.keywords
                and len(call.args) == 1
                and isinstance((ic := call.func.value), ast.Call)
                and not ic.keywords
                and isinstance(ic.func, ast.Name)
                and ic.func.id == cls_name
                and len(ic.args) == len(params)
            ):
                span = _node_span(starts, call)
                if span is None:
                    return None
                edits.append((span[0], span[1], _call_str(_seg(source, call.args[0]), [_seg(source, a) for a in ic.args])))
                handled.add(id(ic.func))
                saw_single_call = True

    # 2. Statement-sequence callers: `v = Visitor(...); v.visit(x)` OR `v = Visitor(...); for it in seq: v.visit(it)`
    if not is_return_mode:
        pending: list[ast.AST] = [tree]
        while pending:
            for suite in _stmt_suites(pending.pop()):
                idx = 0
                while idx < len(suite):
                    stmt = suite[idx]
                    if (
                        not cls_start <= stmt.lineno <= cls_end
                        and idx + 1 < len(suite)
                        and isinstance(stmt, ast.Assign)
                        and len(stmt.targets) == 1
                        and (pvar := name_id(stmt.targets[0]))
                        and isinstance((ic := stmt.value), ast.Call)
                        and not ic.keywords
                        and isinstance(ic.func, ast.Name)
                        and ic.func.id == cls_name
                        and len(ic.args) == len(params)
                    ):
                        nxt = suite[idx + 1]
                        root_src: str | None = None
                        is_loop = False
                        if (
                            isinstance(nxt, ast.Expr)
                            and isinstance((vc := nxt.value), ast.Call)
                            and not vc.keywords
                            and len(vc.args) == 1
                            and attribute_name(vc.func, owner_name=pvar) == 'visit'
                        ):
                            root_src = _seg(source, vc.args[0])
                        elif (
                            isinstance(nxt, ast.For)
                            and not nxt.orelse
                            and isinstance(nxt.target, ast.Name)
                            and len(nxt.body) == 1
                            and isinstance(nxt.body[0], ast.Expr)
                            and isinstance((lvc := nxt.body[0].value), ast.Call)
                            and not lvc.keywords
                            and len(lvc.args) == 1
                            and attribute_name(lvc.func, owner_name=pvar) == 'visit'
                            and name_id(lvc.args[0]) == nxt.target.id
                        ):
                            root_src = _seg(source, nxt.iter)
                            is_loop = True
                        if root_src is not None:
                            s0_start = starts[stmt.lineno - 1]
                            s1_end_line = nxt.end_lineno or nxt.lineno
                            s1_end = starts[s1_end_line - 1] + (nxt.end_col_offset or 0)
                            s1_line_end = starts[s1_end_line] if s1_end_line < len(starts) else len(source)
                            indent = ' ' * stmt.col_offset
                            call_expr = _call_str(root_src, [_seg(source, a) for a in ic.args])
                            if not state_attrs:
                                if not any(n.id == pvar for s in suite[idx + 2:] for n in collect_ast_nodes(s, ast.Name)):
                                    edits.append((s0_start, s1_end, f'{indent}{call_expr}'))
                                    handled.add(id(ic.func))
                                    saw_loop_call = saw_loop_call or is_loop
                                    saw_single_call = saw_single_call or (not is_loop)
                                    idx += 2
                                    continue
                            else:
                                reads: list[tuple[ast.expr, str]] = []
                                valid, first_only = True, False
                                for tail_i, tail in enumerate(suite[idx + 2:]):
                                    reassigned = isinstance(tail, ast.Assign) and len(tail.targets) == 1 and name_id(tail.targets[0]) == pvar
                                    scan_root: ast.AST = tail.value if reassigned and isinstance(tail, ast.Assign) else tail
                                    c_names: set[int] = set()
                                    for at in collect_ast_nodes(scan_root, ast.Attribute):
                                        if name_id(at.value) == pvar:
                                            if at.attr not in state_attr_names:
                                                valid = False
                                                break
                                            c_names.add(id(at.value))
                                            reads.append((at, at.attr))
                                    if not valid or any(n.id == pvar and id(n) not in c_names for n in collect_ast_nodes(scan_root, ast.Name)):
                                        valid = False
                                        break
                                    if tail_i == 0 and len(reads) == 1:
                                        first_only = True
                                    if reassigned:
                                        break
                                if valid and reads:
                                    if len(state_attrs) == 1:
                                        if len(reads) == 1 and first_only and '#' not in source[s0_start:s1_line_end] and not isinstance(suite[idx + 2], (ast.For, ast.While)):
                                            rspan = _node_span(starts, reads[0][0])
                                            if rspan is None:
                                                return None
                                            edits.extend([(s0_start, s1_line_end, ''), (rspan[0], rspan[1], call_expr)])
                                        else:
                                            edits.append((s0_start, s1_end, f'{indent}{pvar} = {call_expr}'))
                                            for rn, _ in reads:
                                                rspan = _node_span(starts, rn)
                                                if rspan is None:
                                                    return None
                                                edits.append((rspan[0], rspan[1], pvar))
                                    else:
                                        read_attrs = {a for _, a in reads}
                                        lhs = ', '.join(f'_{pvar}_{st.attr_name}' if st.attr_name in read_attrs else '_' for st in state_attrs)
                                        edits.append((s0_start, s1_end, f'{indent}{lhs} = {call_expr}'))
                                        for rn, an in reads:
                                            rspan = _node_span(starts, rn)
                                            if rspan is None:
                                                return None
                                            edits.append((rspan[0], rspan[1], f'_{pvar}_{an}'))
                                    handled.add(id(ic.func))
                                    saw_loop_call = saw_loop_call or is_loop
                                    saw_single_call = saw_single_call or (not is_loop)
                                    idx += 2
                                    continue
                    pending.append(stmt)
                    idx += 1

    if set(all_refs) != handled:
        return None
    if saw_single_call and saw_loop_call:
        return None
    return (edits, saw_loop_call, saw_single_call)


def is_visitor_to_match_compatible(cls_node: ast.ClassDef, source: str) -> bool:
    parts = _extract_visitor_structure(cls_node)
    if parts is None:
        return False
    params, state_attrs, _consts, _arms, _helpers, const_ret = parts
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return False
    return _collect_visitor_caller_rewrites(
        tree,
        source,
        cls_node,
        helper_name=_camel_to_snake(cls_node.name),
        params=params,
        state_attrs=state_attrs,
        is_return_mode=const_ret is not None,
    ) is not None


def plan_visitor_to_match(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
) -> VisitorToMatchPlan:
    """Build and validate the single canonical VisitorToMatchPlan IR for collapse-visitor-to-match."""
    NeedsInput.fail_if(target.qualname is None or '.' in target.qualname, 'collapse-visitor-to-match requires a top-level class name.', NeededInput.OPERATION)
    cls_obj = OverlapClass.require(snapshot, target)
    parsed = snapshot.parsed_module_for_source_path(cls_obj.file_path)
    descendants = snapshot.compact_class_index.descendant_symbols(cls_obj.facts.symbol)
    NeedsInput.fail_if(bool(descendants), f'`{cls_obj.qualname}` has {len(descendants)} subclass(es); not a leaf visitor.', NeededInput.PROOF)
    cls_name = cls_obj.facts.simple_name
    for mod in snapshot.parsed_modules:
        if mod.file_path != cls_obj.file_path and cls_name in mod.source:
            if any(isinstance(n, ast.Name) and n.id == cls_name for n in ast.walk(mod.syntax_index.module)) or any(
                isinstance(n, ast.ImportFrom) and any(a.name == cls_name for a in n.names)
                for n in ast.walk(mod.syntax_index.module)
            ):
                raise NeedsInput(f'`{cls_name}` is referenced outside `{cls_obj.file_path}` (in `{mod.file_path}`).', NeededInput.PROOF)

    parts = _extract_visitor_structure(cls_obj.node)
    NeedsInput.fail_if(parts is None, f'`{cls_obj.qualname}` does not match a provable collapsible `ast.NodeVisitor` pattern.', NeededInput.PROOF)
    assert parts is not None
    params, state_attrs, const_exprs, arms, helper_methods, const_ret = parts

    helper_name = _camel_to_snake(cls_name)
    # Reject helper name collision with existing module-level bindings
    existing_top = {
        nm for st in parsed.syntax_index.module.body
        for nm in (
            [st.name] if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            else [t.id for t in st.targets if isinstance(t, ast.Name)] if isinstance(st, ast.Assign)
            else [st.target.id] if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
            else []
        )
    }
    if helper_name in existing_top:
        helper_name = f'{helper_name}_ast'
        NeedsInput.fail_if(helper_name in existing_top, f'Generated helper name `{helper_name}` collides in `{cls_obj.file_path}`.', NeededInput.SOURCE_CHANGE)

    caller_res = _collect_visitor_caller_rewrites(
        parsed.syntax_index.module,
        parsed.source,
        cls_obj.node,
        helper_name=helper_name,
        params=params,
        state_attrs=state_attrs,
        is_return_mode=const_ret is not None,
    )
    NeedsInput.fail_if(caller_res is None, f'Could not prove all call sites of `{cls_obj.qualname}` in `{cls_obj.file_path}`.', NeededInput.PROOF)
    assert caller_res is not None
    caller_edits, accepts_iterable, _ = caller_res

    attr_map = {**{p.attr_name: p.name for p in params}, **{st.attr_name: st.local_name for st in state_attrs}}

    if const_ret is not None:
        default_ret_src, gv_ann = const_ret
        arm_anns = [ast.unparse(st.returns) for st in cls_obj.node.body if isinstance(st, ast.FunctionDef) and st.name.startswith('visit_') and st.returns is not None]
        ret_ann = _merge_return_annotations([*arm_anns, gv_ann])
        mode: _VisitorRenderMode = _ReturnMatchVisitorMode(default_return_src=default_ret_src, return_annotation=ret_ann)
    else:
        can_flat_walk = (
            bool(state_attrs)
            and not helper_methods
            and all(all(at in _LEAF_AST_TYPES for at in arm.ast_types) and not arm.appends_generic_visit for arm in arms)
            and all(not any(self_attr_name(c.func) in ('visit', 'generic_visit') for st in arm.body_stmts for c in collect_ast_nodes(st, ast.Call)) for arm in arms)
            and all(_is_order_insensitive_init(ast.parse(st.init_expr_src, mode='eval').body) for st in state_attrs)
        )
        if can_flat_walk:
            mode = _FlatWalkCollectorMode(accepts_iterable=accepts_iterable)
        else:
            mode = _RecursiveDfsVisitorMode(accepts_iterable=accepts_iterable)

    needs_seq_imp = accepts_iterable and not any(
        isinstance(st, ast.ImportFrom) and any((a.asname or a.name) == 'Sequence' for a in st.names)
        for st in parsed.syntax_index.module.body
    )

    return VisitorToMatchPlan(
        cls_obj=cls_obj,
        parsed=parsed,
        helper_name=helper_name,
        mode=mode,
        params=tuple(params),
        state_attrs=tuple(state_attrs),
        const_exprs=const_exprs,
        attr_map=attr_map,
        arms=tuple(arms),
        helper_methods=tuple(helper_methods),
        caller_edits=tuple(caller_edits),
        needs_sequence_import=needs_seq_imp,
    )


def render_visitor_to_match_edits(
    snapshot: CodemodSourceSnapshot,
    plan: VisitorToMatchPlan,
    *,
    rationale: str = '',
) -> tuple[NominalSourceEdit, ...]:
    """Emit source edits directly from the validated VisitorToMatchPlan IR and enforce zero-laundering + compression."""
    source = plan.parsed.source
    starts = _compute_line_starts(source)
    c_start, c_end = _class_line_bounds(plan.cls_obj.node)
    helper_src = plan.mode.render_function(plan)
    cls_start_off = starts[c_start - 1]
    cls_end_off = starts[c_end] if c_end < len(starts) else len(source)
    all_raw = sorted([*plan.caller_edits, (cls_start_off, cls_end_off, f'{helper_src}\n')], key=lambda e: (e[0], e[1]), reverse=True)
    for i in range(len(all_raw) - 1):
        NeedsInput.fail_if(all_raw[i][0] < all_raw[i + 1][1], f'Overlapping source edits while collapsing `{plan.cls_obj.qualname}`.', NeededInput.PROOF)
    updated = source
    for s_off, e_off, text in all_raw:
        updated = updated[:s_off] + text + updated[e_off:]
    if plan.needs_sequence_import:
        lines = updated.splitlines(keepends=True)
        imp_idx = 0
        for i, st in enumerate(ast.parse(updated).body):
            if isinstance(st, (ast.Import, ast.ImportFrom)):
                imp_idx = st.end_lineno or st.lineno
            elif imp_idx:
                break
        updated = ''.join(lines[:imp_idx]) + 'from collections.abc import Sequence\n' + ''.join(lines[imp_idx:])
    ast.parse(updated)
    use_rationale = rationale or f'Collapse `{plan.cls_obj.qualname}` `ast.NodeVisitor` into native `match` function `{plan.helper_name}`.'
    edit = SourceTextGeometry(source).nominal_edit(
        file_path=plan.cls_obj.file_path,
        replacements=(SourceTextSpanReplacement.from_offsets(start_offset=0, end_offset=len(source), replacement_source=updated),),
        rationale=use_rationale,
    )
    # Enforce hard zero-laundering (on emitted lines) + strictly negative net LOC & net chars gate
    before_lines = len(source.splitlines())
    after_lines = len(updated.splitlines())
    net_loc = after_lines - before_lines
    net_chars = len(updated) - len(source)
    if net_loc >= 0 or net_chars >= 0:
        raise NeedsInput(
            f'Collapsing `{plan.cls_obj.qualname}` into `{plan.helper_name}` is non-compressing ({net_loc:+d} net LOC, {net_chars:+d} net chars).',
            NeededInput.PROOF,
        )
    _check_zero_laundering_and_compression(
        {plan.cls_obj.file_path: source},
        (SourceSpanEdit.from_replacement_lines(file_path=plan.cls_obj.file_path, start_line=c_start, end_line=c_end, replacement_lines=tuple(f'{ln}\n' for ln in helper_src.splitlines()), rationale=use_rationale),),
        plan.cls_obj.qualname,
        1,
    )
    return (edit,)


@dataclass(frozen=True, kw_only=True)
class CollapseVisitorToMatchOperation(DynamicTargetLoweringOperation):
    """Collapse an `ast.NodeVisitor` subclass into a plain function using native `match node: case ast.X():`."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        plan = plan_visitor_to_match(snapshot, self.target)
        return render_visitor_to_match_edits(
            snapshot,
            plan,
            rationale=self.rationale_text(f'Collapse `{plan.cls_obj.qualname}` `ast.NodeVisitor` into native `match` function `{plan.helper_name}`.'),
        )


def collapse_visitor_to_match_operation(file_path: str, class_qualname: str) -> CollapseVisitorToMatchOperation:
    return CollapseVisitorToMatchOperation(target=SourceRewriteTarget(file_path=file_path, qualname=class_qualname))


__all__ = (
    'CollapseVisitorToMatchOperation',
    'VisitorHelperMethod',
    'VisitorMatchArm',
    'VisitorParamSpec',
    'VisitorStateSpec',
    'VisitorToMatchCandidate',
    'VisitorToMatchPlan',
    'collapse_visitor_to_match_operation',
    'is_visitor_to_match_compatible',
    'plan_visitor_to_match',
    'render_visitor_to_match_edits',
)
