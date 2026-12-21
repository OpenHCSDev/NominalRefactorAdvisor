"""Collapse single-purpose `ShallowAstNodeProbe` and leaf `ast.NodeVisitor` classes.

Paper1 Theorem 4.6: wrapping a leaf AST type check or single-node extraction in a
15-line allocating `ShallowAstNodeProbe` subclass adds an outside handler class for a
dispatch that `semantic_match.as_ast` / `is_ast` or `@functools.singledispatch`
already expresses directly with zero per-call object allocation.

`CollapseShallowAstProbeOperation` (`collapse-ast-probe`):
1. Proves the target is a top-level module-local class inheriting `ShallowAstNodeProbe`
   (or an `ast.NodeVisitor` with a no-op `generic_visit` or single-node collector) with
   zero subclasses and zero external module references.
2. Classifies the probe into:
   - Direct `semantic_match` inline (`is_ast`, `as_ast`, `name_id`, `attribute_name`,
     `constant_str`, `collect_ast_nodes`) — zero replacement helper needed.
   - Single-visit custom extractor — one compact module-level helper using `as_ast`.
   - Multi-visit shallow probe — one zero-allocation `@functools.singledispatch` helper
     (deduplicating identical visit bodies with stacked `.register(...)` decorators).
3. Proves every module-local use of the class matches an admitted caller form
   (`Cls.classmethod(...)`, `Cls(...).visit(x)`, or `p = Cls(...); p.visit(x); ... p.attr`
   / `p.getter()`), inlines single-use reads directly, adds required imports, deletes the
   class, and prunes newly unused `ShallowAstNodeProbe` imports.
"""

from __future__ import annotations

import ast
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import singledispatch

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import _class_line_bounds
from nominal_refactor_advisor.semantic_match import (
    as_ast,
    attribute_name,
    collect_ast_nodes,
    constant_bool,
    constant_str,
    is_ast,
    is_none_constant,
    name_id,
    self_attr_name,
    statements_after_docstring,
)

_CAMEL_1 = re.compile(r"(.)([A-Z][a-z]+)")
_CAMEL_2 = re.compile(r"([a-z0-9])([A-Z])")
_AST_NODE_TYPES: frozenset[str] = frozenset(
    name for name in dir(ast) if name and name[0].isupper()
)
_SHALLOW_BASE_NAMES: frozenset[str] = frozenset(
    {"ShallowAstNodeProbe", "_TupleDescentProbe"}
)
_VISITOR_BASE_NAMES: frozenset[str] = frozenset(
    {"ast.NodeVisitor", "NodeVisitor", "AstNodeVisitor"}
)


_LEAF_AST_TYPES: frozenset[str] = frozenset(
    {"Name", "Constant", "Import", "ImportFrom", "Pass", "Break", "Continue", "Global", "Nonlocal"}
)


def _camel_to_snake(name: str) -> str:
    stripped = name.lstrip("_")
    s1 = _CAMEL_1.sub(r"\1_\2", stripped)
    s2 = _CAMEL_2.sub(r"\1_\2", s1).lower()
    return f"_{s2}"


def _base_spelling(expr: ast.expr) -> str:
    bare = name_id(expr)
    if bare is not None:
        return bare
    attr = as_ast(expr, ast.Attribute)
    if attr is not None:
        owner = name_id(attr.value)
        if owner is not None:
            return f"{owner}.{attr.attr}"
    return ""


def _is_noop_generic_visit(fn: ast.FunctionDef) -> bool:
    body = statements_after_docstring(fn.body)
    if not body:
        return True
    if len(body) != 1:
        return False
    stmt = body[0]
    if is_ast(stmt, ast.Pass) or is_ast(stmt, ast.Delete):
        return True
    ret = as_ast(stmt, ast.Return)
    if ret is not None and (ret.value is None or is_none_constant(ret.value)):
        return True
    expr_stmt = as_ast(stmt, ast.Expr)
    return expr_stmt is not None and is_ast(expr_stmt.value, ast.Constant)


def _is_self_generic_visit_call(stmt: ast.stmt, param_name: str) -> bool:
    expr_stmt = as_ast(stmt, ast.Expr)
    if expr_stmt is None:
        return False
    call = as_ast(expr_stmt.value, ast.Call)
    if call is None or call.keywords or len(call.args) != 1:
        return False
    return (
        self_attr_name(call.func) == "generic_visit"
        and name_id(call.args[0]) == param_name
    )


def _has_self_visit_call(node: ast.AST) -> bool:
    for call in collect_ast_nodes(node, ast.Call):
        if self_attr_name(call.func) in {"visit", "generic_visit"}:
            return True
    return False


def _has_super_or_cls_self_escape(node: ast.AST, allowed_attrs: frozenset[str]) -> bool:
    for name in collect_ast_nodes(node, ast.Name):
        if name.id == "super":
            return True
    parent_attrs: set[int] = set()
    for attr in collect_ast_nodes(node, ast.Attribute):
        if name_id(attr.value) == "self":
            if attr.attr not in allowed_attrs:
                return True
            parent_attrs.add(id(attr.value))
    for name in collect_ast_nodes(node, ast.Name):
        if name.id == "self" and id(name) not in parent_attrs:
            return True
    return False


def _strip_param_del_stmts(stmts: Sequence[ast.stmt], param_name: str) -> list[ast.stmt]:
    out: list[ast.stmt] = []
    for s in stmts:
        del_stmt = as_ast(s, ast.Delete)
        if (
            del_stmt is not None
            and len(del_stmt.targets) == 1
            and name_id(del_stmt.targets[0]) == param_name
        ):
            continue
        out.append(s)
    return out


def _has_return_stmt(stmts: Sequence[ast.stmt]) -> bool:
    for s in stmts:
        if collect_ast_nodes(s, ast.Return):
            return True
    return False


@dataclass(frozen=True)
class _ClassMethodWrapper:
    name: str
    node_arg_index: int
    wrap_kind: str  # "raw" | "tuple" | "bool" | "list"
    result_attr: str
    init_arg_names: tuple[str, ...]
    kwonly_arg_names: tuple[str, ...]


@dataclass(frozen=True)
class _ProbePlan:
    class_name: str
    mode: str  # "inline_is_ast" | "inline_as_ast" | "inline_name_id" | "inline_attr_name" | "inline_collect" | "single_fn" | "singledispatch_fn" | "multi_attr_fn" | "dfs_fn"
    ast_type_name: str
    result_attr: str
    result_attrs: tuple[str, ...]
    getter_methods: frozenset[str]
    default_expr_src: str
    init_params: tuple[tuple[str, str | None, str | None], ...]  # (name, ann_src, attr_name)
    mutates_param_attr: str | None
    needed_semantic_imports: frozenset[str]
    needs_singledispatch: bool
    helper_name: str
    helper_source: str
    classmethods: tuple[_ClassMethodWrapper, ...]
    list_mode: bool


def _is_empty_list_expr(expr: ast.expr) -> bool:
    lst = as_ast(expr, ast.List)
    return lst is not None and not lst.elts


def _parse_simple_getter(fn: ast.FunctionDef, result_attr: str) -> bool:
    """Return True if `fn` is `def getter(self) -> T: return self.<result_attr>`."""

    if (
        fn.decorator_list
        or fn.args.kwonlyargs
        or fn.args.vararg is not None
        or fn.args.kwarg is not None
        or len(fn.args.args) != 1
    ):
        return False
    body = statements_after_docstring(fn.body)
    if len(body) != 1:
        return False
    ret = as_ast(body[0], ast.Return)
    return ret is not None and ret.value is not None and self_attr_name(ret.value) == result_attr


def _parse_classmethod_wrapper(
    fn: ast.FunctionDef,
    result_attr: str,
    init_param_count: int,
) -> _ClassMethodWrapper | None:
    if fn.args.vararg is not None or fn.args.kwarg is not None:
        return None
    pos_args = [*fn.args.posonlyargs, *fn.args.args]
    if len(pos_args) < 2:
        return None
    body = list(statements_after_docstring(fn.body))
    if len(body) != 3:
        return None
    assign = as_ast(body[0], ast.Assign)
    if assign is None or len(assign.targets) != 1:
        return None
    probe_var = name_id(assign.targets[0])
    init_call = as_ast(assign.value, ast.Call)
    if probe_var is None or init_call is None or name_id(init_call.func) != pos_args[0].arg:
        return None
    if len(init_call.args) + len(init_call.keywords) != init_param_count:
        return None
    visit_stmt = as_ast(body[1], ast.Expr)
    visit_call = None if visit_stmt is None else as_ast(visit_stmt.value, ast.Call)
    if (
        visit_call is None
        or attribute_name(visit_call.func, owner_name=probe_var) != "visit"
        or len(visit_call.args) != 1
        or visit_call.keywords
    ):
        return None
    visited_arg = name_id(visit_call.args[0])
    if visited_arg is None:
        return None
    param_names = [a.arg for a in pos_args[1:]]
    if visited_arg not in param_names:
        return None
    node_arg_index = param_names.index(visited_arg)
    ret = as_ast(body[2], ast.Return)
    if ret is None or ret.value is None:
        return None
    wrap_kind = ""
    if attribute_name(ret.value, owner_name=probe_var) == result_attr:
        wrap_kind = "raw"
    else:
        wrap_call = as_ast(ret.value, ast.Call)
        if wrap_call is not None and not wrap_call.keywords and len(wrap_call.args) == 1:
            wrapper_fn = name_id(wrap_call.func)
            if (
                wrapper_fn in {"tuple", "bool", "list"}
                and attribute_name(wrap_call.args[0], owner_name=probe_var) == result_attr
            ):
                wrap_kind = wrapper_fn
    if not wrap_kind:
        return None
    init_arg_names = tuple(name_id(arg) or "" for arg in init_call.args)
    if any(not n for n in init_arg_names):
        return None
    kwonly_names = tuple(a.arg for a in fn.args.kwonlyargs)
    return _ClassMethodWrapper(
        name=fn.name,
        node_arg_index=node_arg_index,
        wrap_kind=wrap_kind,
        result_attr=result_attr,
        init_arg_names=init_arg_names,
        kwonly_arg_names=kwonly_names,
    )


def _rewrite_self_attrs_in_stmt_src(
    stmts: Sequence[ast.stmt],
    attr_replacements: dict[str, str],
    bare_return_replacement: str | None = None,
) -> list[str]:
    """Rewrite `self.<attr>` (and optionally bare `return`) inside AST statements."""

    class _SelfRewriter(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            self.generic_visit(node)
            if name_id(node.value) == "self" and node.attr in attr_replacements:
                return ast.Name(id=attr_replacements[node.attr], ctx=node.ctx)
            return node

        def visit_Return(self, node: ast.Return) -> ast.AST:
            self.generic_visit(node)
            if bare_return_replacement is not None and node.value is None:
                return ast.Return(value=ast.parse(bare_return_replacement, mode="eval").body)
            return node

    out: list[str] = []
    for stmt in stmts:
        cloned = _SelfRewriter().visit(
            ast.fix_missing_locations(ast.parse(ast.unparse(stmt)).body[0])
        )
        out.append(ast.unparse(cloned))
    return out


def _single_result_assign_rhs(
    stmts: Sequence[ast.stmt],
    res_attr: str,
    attr_map: dict[str, str],
) -> str | None:
    """If `stmts` is a single `self.<res_attr> = <expr>` not reading `self.<res_attr>`, return `<expr>`."""

    if len(stmts) != 1:
        return None
    assign = as_ast(stmts[0], ast.Assign)
    if assign is None or len(assign.targets) != 1 or self_attr_name(assign.targets[0]) != res_attr:
        return None
    # Make sure RHS doesn't read self.<res_attr>
    for attr in collect_ast_nodes(assign.value, ast.Attribute):
        if self_attr_name(attr) == res_attr:
            return None
    rewritten = _rewrite_self_attrs_in_stmt_src([ast.Return(value=assign.value)], attr_map)
    if len(rewritten) == 1 and rewritten[0].startswith("return "):
        return rewritten[0][len("return ") :]
    return None


def _render_handler_body(
    raw_stmts: Sequence[ast.stmt],
    vparam: str,
    res_attr: str,
    res_ann: str | None,
    default_src: str,
    attr_map: dict[str, str],
) -> list[str]:
    """Render minimal return-oriented body lines for a single `visit_*` handler."""

    stmts = _strip_param_del_stmts(raw_stmts, vparam)
    direct_rhs = _single_result_assign_rhs(stmts, res_attr, attr_map)
    if direct_rhs is not None:
        return [f"return {direct_rhs}"]
    # If there are early bare `return` statements, rewrite `return` -> `return <default_src>` ONLY
    # when `_result` hasn't been assigned yet, or safely keep `_result` and rewrite bare `return` -> `return _result`.
    rewritten = _rewrite_self_attrs_in_stmt_src(
        stmts,
        attr_map,
        bare_return_replacement="_result",
    )
    # Check if `_result` is read before assignment (e.g. `_result.append(...)` or `return _result`)
    # If the last statement is `_result = <expr>` and `_result` isn't referenced earlier, fold into `return <expr>`!
    if (
        rewritten
        and rewritten[-1].startswith("_result = ")
        and all("_result" not in line for line in rewritten[:-1])
        and not _has_return_stmt(stmts)
    ):
        return [*rewritten[:-1], f"return {rewritten[-1][len('_result = ') :]}"]
    lines = [f"_result{f': {res_ann}' if res_ann else ''} = {default_src}"]
    for rs in rewritten:
        lines.extend(rs.splitlines())
    lines.append("return _result")
    return lines


def _inspect_probe_class(cls_node: ast.ClassDef) -> _ProbePlan | None:
    """Analyze a top-level `ShallowAstNodeProbe` or leaf `ast.NodeVisitor` class."""

    if cls_node.decorator_list or cls_node.keywords or len(cls_node.bases) != 1:
        return None
    base_name = _base_spelling(cls_node.bases[0])
    is_shallow_base = base_name in _SHALLOW_BASE_NAMES
    is_visitor_base = base_name in _VISITOR_BASE_NAMES
    if not is_shallow_base and not is_visitor_base:
        return None

    init_fn: ast.FunctionDef | None = None
    generic_visit_fn: ast.FunctionDef | None = None
    visit_fns: list[tuple[str, ast.FunctionDef]] = []
    classmethod_fns: list[ast.FunctionDef] = []
    other_methods: list[ast.FunctionDef] = []
    class_default_attrs: list[tuple[str, ast.expr, str | None]] = []

    for item in statements_after_docstring(cls_node.body):
        fn = as_ast(item, ast.FunctionDef)
        if fn is not None:
            decs = [name_id(d) for d in fn.decorator_list]
            if fn.name == "__init__":
                if decs:
                    return None
                init_fn = fn
            elif fn.name == "generic_visit":
                if decs or not _is_noop_generic_visit(fn):
                    return None
                generic_visit_fn = fn
            elif fn.name.startswith("visit_"):
                if decs:
                    return None
                ast_name = fn.name[len("visit_") :]
                if ast_name not in _AST_NODE_TYPES:
                    return None
                visit_fns.append((ast_name, fn))
            elif decs == ["classmethod"]:
                classmethod_fns.append(fn)
            else:
                other_methods.append(fn)
            continue
        ann_assign = as_ast(item, ast.AnnAssign)
        if ann_assign is not None and ann_assign.value is not None:
            cname = name_id(ann_assign.target)
            if cname is not None:
                class_default_attrs.append(
                    (cname, ann_assign.value, ast.unparse(ann_assign.annotation))
                )
                continue
        assign = as_ast(item, ast.Assign)
        if assign is not None and len(assign.targets) == 1:
            cname = name_id(assign.targets[0])
            if cname is not None:
                class_default_attrs.append((cname, assign.value, None))
                continue
        return None

    if not visit_fns:
        return None
    if any(
        n.id == cls_node.name
        for _, vfn in visit_fns
        for n in collect_ast_nodes(vfn, ast.Name)
    ):
        return None
    if is_visitor_base and generic_visit_fn is None:
        if other_methods:
            return None
        simple = (
            _inspect_simple_collector(cls_node, init_fn, visit_fns[0], classmethod_fns)
            if (len(visit_fns) == 1 and init_fn is not None and not class_default_attrs)
            else None
        )
        if simple is not None:
            return simple
        return _inspect_dfs_visitor(
            cls_node,
            init_fn,
            visit_fns,
            class_default_attrs,
            classmethod_fns,
        )

    stored_params: list[tuple[str, str | None, str]] = []
    default_attrs: list[tuple[str, ast.expr, str | None]] = list(class_default_attrs)

    if init_fn is not None:
        if (
            init_fn.args.vararg is not None
            or init_fn.args.kwarg is not None
            or init_fn.args.defaults
            or init_fn.args.kw_defaults
            or init_fn.args.kwonlyargs
        ):
            return None
        raw_init_params = [*init_fn.args.posonlyargs, *init_fn.args.args][1:]
        param_by_name = {p.arg: p for p in raw_init_params}
        for stmt in statements_after_docstring(init_fn.body):
            assign = as_ast(stmt, ast.Assign)
            ann_assign = as_ast(stmt, ast.AnnAssign)
            if assign is not None and len(assign.targets) == 1:
                attr = self_attr_name(assign.targets[0])
                val: ast.expr | None = assign.value
                ann_src: str | None = None
            elif ann_assign is not None and ann_assign.value is not None:
                attr = self_attr_name(ann_assign.target)
                val = ann_assign.value
                ann_src = ast.unparse(ann_assign.annotation)
            else:
                return None
            if attr is None or val is None:
                return None
            rhs_name = name_id(val)
            if rhs_name is not None and rhs_name in param_by_name:
                p = param_by_name[rhs_name]
                p_ann = None if p.annotation is None else ast.unparse(p.annotation)
                stored_params.append((rhs_name, p_ann, attr))
            else:
                # Replace any class-level default of the same attr name
                default_attrs = [d for d in default_attrs if d[0] != attr]
                default_attrs.append((attr, val, ann_src))
        if len(stored_params) != len(raw_init_params):
            return None

    if len(default_attrs) > 6:
        return None

    allowed_attrs = frozenset(
        [*(a for _, _, a in stored_params), *(a for a, _, _ in default_attrs)]
    )
    for _, vfn in visit_fns:
        if len(vfn.args.args) != 2 or vfn.args.kwonlyargs or vfn.args.vararg or vfn.args.kwarg:
            return None
        if _has_self_visit_call(vfn) or _has_super_or_cls_self_escape(vfn, allowed_attrs):
            return None

    if len(default_attrs) > 1:
        if classmethod_fns or other_methods:
            return None
        return _build_multi_attr_probe_plan(cls_node, visit_fns, stored_params, default_attrs)

    if not default_attrs:
        if len(stored_params) != 1 or classmethod_fns or other_methods:
            return None
        p_name, p_ann, p_attr = stored_params[0]
        return _build_mutating_probe_plan(cls_node, visit_fns, p_name, p_ann, p_attr)

    res_attr, default_expr, res_ann = default_attrs[0]
    default_src = ast.unparse(default_expr)

    # Check if every extra method is a simple `return self.<res_attr>` getter
    getter_names: list[str] = []
    for om in other_methods:
        if not _parse_simple_getter(om, res_attr):
            return None
        getter_names.append(om.name)

    parsed_cms: list[_ClassMethodWrapper] = []
    for cm in classmethod_fns:
        parsed_cm = _parse_classmethod_wrapper(cm, res_attr, len(stored_params))
        if parsed_cm is None:
            return None
        parsed_cms.append(parsed_cm)

    # Tier 1 direct inline cases (zero init params, 1 visit method)
    if not stored_params and len(visit_fns) == 1:
        ast_type_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        vbody = _strip_param_del_stmts(statements_after_docstring(vfn.body), vparam)
        if len(vbody) == 1:
            stmt0 = vbody[0]
            assign0 = as_ast(stmt0, ast.Assign)
            if assign0 is not None and len(assign0.targets) == 1 and self_attr_name(assign0.targets[0]) == res_attr:
                if constant_bool(default_expr) is False and constant_bool(assign0.value) is True:
                    return _ProbePlan(
                        class_name=cls_node.name,
                        mode="inline_is_ast",
                        ast_type_name=ast_type_name,
                        result_attr=res_attr,
                        result_attrs=(res_attr,),
                        getter_methods=frozenset(getter_names),
                        default_expr_src=default_src,
                        init_params=(),
                        mutates_param_attr=None,
                        needed_semantic_imports=frozenset({"is_ast"}),
                        needs_singledispatch=False,
                        helper_name="",
                        helper_source="",
                        classmethods=tuple(parsed_cms),
                        list_mode=False,
                    )
                if is_none_constant(default_expr) and name_id(assign0.value) == vparam:
                    return _ProbePlan(
                        class_name=cls_node.name,
                        mode="inline_as_ast",
                        ast_type_name=ast_type_name,
                        result_attr=res_attr,
                        result_attrs=(res_attr,),
                        getter_methods=frozenset(getter_names),
                        default_expr_src=default_src,
                        init_params=(),
                        mutates_param_attr=None,
                        needed_semantic_imports=frozenset({"as_ast"}),
                        needs_singledispatch=False,
                        helper_name="",
                        helper_source="",
                        classmethods=tuple(parsed_cms),
                        list_mode=False,
                    )
                if (
                    ast_type_name == "Name"
                    and (is_none_constant(default_expr) or constant_str(default_expr) == "")
                    and attribute_name(assign0.value, owner_name=vparam) == "id"
                ):
                    return _ProbePlan(
                        class_name=cls_node.name,
                        mode="inline_name_id",
                        ast_type_name=ast_type_name,
                        result_attr=res_attr,
                        result_attrs=(res_attr,),
                        getter_methods=frozenset(getter_names),
                        default_expr_src=default_src,
                        init_params=(),
                        mutates_param_attr=None,
                        needed_semantic_imports=frozenset({"name_id"}),
                        needs_singledispatch=False,
                        helper_name="",
                        helper_source="",
                        classmethods=tuple(parsed_cms),
                        list_mode=False,
                    )
                if (
                    ast_type_name == "Attribute"
                    and (is_none_constant(default_expr) or constant_str(default_expr) == "")
                    and attribute_name(assign0.value, owner_name=vparam) == "attr"
                ):
                    return _ProbePlan(
                        class_name=cls_node.name,
                        mode="inline_attr_name",
                        ast_type_name=ast_type_name,
                        result_attr=res_attr,
                        result_attrs=(res_attr,),
                        getter_methods=frozenset(getter_names),
                        default_expr_src=default_src,
                        init_params=(),
                        mutates_param_attr=None,
                        needed_semantic_imports=frozenset({"attribute_name"}),
                        needs_singledispatch=False,
                        helper_name="",
                        helper_source="",
                        classmethods=tuple(parsed_cms),
                        list_mode=False,
                    )

    # Tier 2 (1-visit custom body -> compact helper using as_ast) or Tier 3 (multi-visit -> @singledispatch)
    helper_name = _camel_to_snake(cls_node.name)
    if helper_name.endswith("_probe"):
        helper_name = helper_name[: -len("_probe")]
    helper_name = f"{helper_name}_probe"
    param_sig_parts = ["node: ast.AST"]
    attr_map: dict[str, str] = {res_attr: "_result"}
    for p_name, p_ann, p_attr in stored_params:
        attr_map[p_attr] = p_name
        param_sig_parts.append(f"{p_name}: {p_ann}" if p_ann else p_name)
    ret_ann_part = f" -> {res_ann}" if res_ann else ""
    sig_str = ", ".join(param_sig_parts)

    if len(visit_fns) == 1:
        ast_type_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        body_lines = _render_handler_body(
            statements_after_docstring(vfn.body),
            vparam,
            res_attr,
            res_ann,
            default_src,
            attr_map,
        )
        if len(body_lines) == 1 and body_lines[0].startswith("return "):
            rhs = body_lines[0][len("return ") :]
            lines = [
                f"def {helper_name}({sig_str}){ret_ann_part}:",
                f"    {vparam} = as_ast(node, ast.{ast_type_name})",
                f"    return {default_src} if {vparam} is None else ({rhs})",
            ]
        else:
            lines = [
                f"def {helper_name}({sig_str}){ret_ann_part}:",
                f"    {vparam} = as_ast(node, ast.{ast_type_name})",
                f"    if {vparam} is None:",
                f"        return {default_src}",
                *(f"    {bl}" for bl in body_lines),
            ]
        return _ProbePlan(
            class_name=cls_node.name,
            mode="single_fn",
            ast_type_name=ast_type_name,
            result_attr=res_attr,
            result_attrs=(res_attr,),
            getter_methods=frozenset(getter_names),
            default_expr_src=default_src,
            init_params=tuple(stored_params),
            mutates_param_attr=None,
            needed_semantic_imports=frozenset({"as_ast"}),
            needs_singledispatch=False,
            helper_name=helper_name,
            helper_source="\n".join(lines),
            classmethods=tuple(parsed_cms),
            list_mode=_is_empty_list_expr(default_expr),
        )

    # Multi-visit -> @singledispatch (group identical param-independent bodies onto stacked decorators!)
    lines = [
        "@singledispatch",
        f"def {helper_name}({sig_str}){ret_ann_part}:",
        f"    del {', '.join(['node', *(p for p, _, _ in stored_params)])}",
        f"    return {default_src}",
    ]
    rendered_handlers: list[tuple[str, str, list[str], bool]] = []
    for ast_type_name, vfn in visit_fns:
        vparam = vfn.args.args[1].arg
        body_lines = _render_handler_body(
            statements_after_docstring(vfn.body),
            vparam,
            res_attr,
            res_ann,
            default_src,
            attr_map,
        )
        # Check if body uses vparam at all
        stripped = _strip_param_del_stmts(statements_after_docstring(vfn.body), vparam)
        uses_vparam = any(
            n.id == vparam
            for s in stripped
            for n in collect_ast_nodes(s, ast.Name)
        )
        rendered_handlers.append((ast_type_name, vparam, body_lines, uses_vparam))

    # Group consecutive or identical param-independent handlers (like `return True`)
    grouped_const: dict[tuple[str, ...], list[str]] = {}
    emitted_const_keys: set[tuple[str, ...]] = set()
    for ast_type_name, _, body_lines, uses_vparam in rendered_handlers:
        if not uses_vparam:
            key = tuple(body_lines)
            grouped_const.setdefault(key, []).append(ast_type_name)

    for ast_type_name, vparam, body_lines, uses_vparam in rendered_handlers:
        if not uses_vparam:
            key = tuple(body_lines)
            if key in emitted_const_keys:
                continue
            emitted_const_keys.add(key)
            ast_names = grouped_const[key]
            lines.append("")
            for an in ast_names:
                lines.append(f"@{helper_name}.register(ast.{an})")
            union_ann = " | ".join(f"ast.{an}" for an in ast_names)
            handler_params = [f"node: {union_ann}"]
            for p_name, p_ann, _ in stored_params:
                handler_params.append(f"{p_name}: {p_ann}" if p_ann else p_name)
            lines.append(
                f"def {helper_name}_{ast_names[0].lower()}({', '.join(handler_params)}){ret_ann_part}:"
            )
            lines.append("    del node")
            for bl in body_lines:
                lines.append(f"    {bl}")
            continue
        handler_params = [f"{vparam}: ast.{ast_type_name}"]
        for p_name, p_ann, _ in stored_params:
            handler_params.append(f"{p_name}: {p_ann}" if p_ann else p_name)
        lines.append("")
        lines.append(f"@{helper_name}.register(ast.{ast_type_name})")
        lines.append(
            f"def {helper_name}_{ast_type_name.lower()}({', '.join(handler_params)}){ret_ann_part}:"
        )
        for bl in body_lines:
            lines.append(f"    {bl}")

    return _ProbePlan(
        class_name=cls_node.name,
        mode="singledispatch_fn",
        ast_type_name="",
        result_attr=res_attr,
        result_attrs=(res_attr,),
        getter_methods=frozenset(getter_names),
        default_expr_src=default_src,
        init_params=tuple(stored_params),
        mutates_param_attr=None,
        needed_semantic_imports=frozenset(),
        needs_singledispatch=True,
        helper_name=helper_name,
        helper_source="\n".join(lines),
        classmethods=tuple(parsed_cms),
        list_mode=_is_empty_list_expr(default_expr),
    )


def _build_multi_attr_probe_plan(
    cls_node: ast.ClassDef,
    visit_fns: list[tuple[str, ast.FunctionDef]],
    stored_params: list[tuple[str, str | None, str]],
    default_attrs: list[tuple[str, ast.expr, str | None]],
) -> _ProbePlan | None:
    """Collapse a multi-attribute `ShallowAstNodeProbe` into a tuple-returning helper."""

    helper_name = _camel_to_snake(cls_node.name)
    if helper_name.endswith("_probe"):
        helper_name = helper_name[: -len("_probe")]
    helper_name = f"{helper_name}_probe"

    res_attrs = tuple(a for a, _, _ in default_attrs)
    attr_map: dict[str, str] = {a: f"_r_{a}" for a in res_attrs}
    param_sig_parts = ["node: ast.AST"]
    for p_name, p_ann, p_attr in stored_params:
        attr_map[p_attr] = p_name
        param_sig_parts.append(f"{p_name}: {p_ann}" if p_ann else p_name)
    sig_str = ", ".join(param_sig_parts)
    default_tuple_expr = f"({', '.join(ast.unparse(val) for _, val, _ in default_attrs)})"
    ret_tuple_expr = f"({', '.join(f'_r_{a}' for a in res_attrs)})"
    init_lines = [
        f"_r_{a}{f': {ann}' if ann else ''} = {ast.unparse(val)}"
        for a, val, ann in default_attrs
    ]

    if len(visit_fns) == 1:
        ast_type_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        stmts = _strip_param_del_stmts(statements_after_docstring(vfn.body), vparam)
        rewritten = _rewrite_self_attrs_in_stmt_src(
            stmts, attr_map, bare_return_replacement=ret_tuple_expr
        )
        lines = [
            f"def {helper_name}({sig_str}):",
            f"    {vparam} = as_ast(node, ast.{ast_type_name})",
            f"    if {vparam} is None:",
            f"        return {default_tuple_expr}",
            *(f"    {il}" for il in init_lines),
            *(f"    {sub}" for rs in rewritten for sub in rs.splitlines()),
            f"    return {ret_tuple_expr}",
        ]
        return _ProbePlan(
            class_name=cls_node.name,
            mode="multi_attr_fn",
            ast_type_name=ast_type_name,
            result_attr="",
            result_attrs=res_attrs,
            getter_methods=frozenset(),
            default_expr_src=default_tuple_expr,
            init_params=tuple(stored_params),
            mutates_param_attr=None,
            needed_semantic_imports=frozenset({"as_ast"}),
            needs_singledispatch=False,
            helper_name=helper_name,
            helper_source="\n".join(lines),
            classmethods=(),
            list_mode=False,
        )

    lines = [
        "@singledispatch",
        f"def {helper_name}({sig_str}):",
        f"    del {', '.join(['node', *(p for p, _, _ in stored_params)])}",
        f"    return {default_tuple_expr}",
    ]
    for ast_type_name, vfn in visit_fns:
        vparam = vfn.args.args[1].arg
        stmts = _strip_param_del_stmts(statements_after_docstring(vfn.body), vparam)
        rewritten = _rewrite_self_attrs_in_stmt_src(
            stmts, attr_map, bare_return_replacement=ret_tuple_expr
        )
        handler_params = [f"{vparam}: ast.{ast_type_name}"]
        for p_name, p_ann, _ in stored_params:
            handler_params.append(f"{p_name}: {p_ann}" if p_ann else p_name)
        lines.append("")
        lines.append(f"@{helper_name}.register(ast.{ast_type_name})")
        lines.append(f"def {helper_name}_{ast_type_name.lower()}({', '.join(handler_params)}):")
        for il in init_lines:
            lines.append(f"    {il}")
        for rs in rewritten:
            for sub in rs.splitlines():
                lines.append(f"    {sub}")
        lines.append(f"    return {ret_tuple_expr}")
    return _ProbePlan(
        class_name=cls_node.name,
        mode="multi_attr_fn",
        ast_type_name="",
        result_attr="",
        result_attrs=res_attrs,
        getter_methods=frozenset(),
        default_expr_src=default_tuple_expr,
        init_params=tuple(stored_params),
        mutates_param_attr=None,
        needed_semantic_imports=frozenset(),
        needs_singledispatch=True,
        helper_name=helper_name,
        helper_source="\n".join(lines),
        classmethods=(),
        list_mode=False,
    )


def _inspect_dfs_visitor(
    cls_node: ast.ClassDef,
    init_fn: ast.FunctionDef | None,
    visit_fns: list[tuple[str, ast.FunctionDef]],
    class_default_attrs: list[tuple[str, ast.expr, str | None]],
    classmethod_fns: list[ast.FunctionDef],
) -> _ProbePlan | None:
    """Collapse a pure DFS 1-visit `ast.NodeVisitor` into an `iter_ast_nodes` loop helper."""

    if len(visit_fns) != 1 or classmethod_fns:
        return None
    ast_type_name, vfn = visit_fns[0]
    if len(vfn.args.args) != 2 or vfn.args.kwonlyargs or vfn.args.vararg or vfn.args.kwarg:
        return None
    vparam = vfn.args.args[1].arg

    stored_params: list[tuple[str, str | None, str]] = []
    default_attrs: list[tuple[str, ast.expr, str | None]] = list(class_default_attrs)
    if init_fn is not None:
        if (
            init_fn.args.vararg is not None
            or init_fn.args.kwarg is not None
            or init_fn.args.defaults
            or init_fn.args.kw_defaults
            or init_fn.args.kwonlyargs
        ):
            return None
        raw_init_params = [*init_fn.args.posonlyargs, *init_fn.args.args][1:]
        param_by_name = {p.arg: p for p in raw_init_params}
        for stmt in statements_after_docstring(init_fn.body):
            assign = as_ast(stmt, ast.Assign)
            ann_assign = as_ast(stmt, ast.AnnAssign)
            if assign is not None and len(assign.targets) == 1:
                attr = self_attr_name(assign.targets[0])
                val: ast.expr | None = assign.value
                ann_src: str | None = None
            elif ann_assign is not None and ann_assign.value is not None:
                attr = self_attr_name(ann_assign.target)
                val = ann_assign.value
                ann_src = ast.unparse(ann_assign.annotation)
            else:
                return None
            if attr is None or val is None:
                return None
            rhs_name = name_id(val)
            if rhs_name is not None and rhs_name in param_by_name:
                p = param_by_name[rhs_name]
                p_ann = None if p.annotation is None else ast.unparse(p.annotation)
                stored_params.append((rhs_name, p_ann, attr))
            else:
                default_attrs = [d for d in default_attrs if d[0] != attr]
                default_attrs.append((attr, val, ann_src))
        if len(stored_params) != len(raw_init_params):
            return None

    if not default_attrs or len(default_attrs) > 4:
        return None
    allowed_attrs = frozenset(
        [*(a for _, _, a in stored_params), *(a for a, _, _ in default_attrs), "generic_visit"]
    )
    if _has_super_or_cls_self_escape(vfn, allowed_attrs):
        return None
    # Verify exact pure-DFS semantics:
    # Either (a) ast_type_name is a leaf node (cannot contain another ast_type_name descendant),
    # OR (b) last statement is `self.generic_visit(vparam)`, no other `self.visit`/`self.generic_visit`,
    # and no early `return` that would skip descending into children.
    vbody = list(statements_after_docstring(vfn.body))
    if not vbody:
        return None
    is_leaf = ast_type_name in _LEAF_AST_TYPES
    if _is_self_generic_visit_call(vbody[-1], vparam):
        core_stmts = vbody[:-1]
    elif is_leaf:
        core_stmts = vbody
    else:
        return None
    for st in core_stmts:
        if _has_self_visit_call(st):
            return None
        if not is_leaf and _has_return_stmt([st]):
            return None
    if not core_stmts:
        return None
    # Disallow nested `for`/`while` containing `return` (we'd rewrite `return` -> `continue` which would target wrong loop!)
    if is_leaf and _has_return_stmt(core_stmts):
        for st in core_stmts:
            for loop in (*collect_ast_nodes(st, ast.For), *collect_ast_nodes(st, ast.While)):
                if collect_ast_nodes(loop, ast.Return):
                    return None

    helper_name = _camel_to_snake(cls_node.name)
    res_attrs = tuple(a for a, _, _ in default_attrs)
    single_attr = len(res_attrs) == 1
    attr_map: dict[str, str] = (
        {res_attrs[0]: "_result"} if single_attr else {a: f"_r_{a}" for a in res_attrs}
    )
    param_sig_parts = ["root: ast.AST"]
    for p_name, p_ann, p_attr in stored_params:
        attr_map[p_attr] = p_name
        param_sig_parts.append(f"{p_name}: {p_ann}" if p_ann else p_name)
    sig_str = ", ".join(param_sig_parts)

    class _DfsBodyRewriter(ast.NodeTransformer):
        def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
            self.generic_visit(node)
            if name_id(node.value) == "self" and node.attr in attr_map:
                return ast.Name(id=attr_map[node.attr], ctx=node.ctx)
            return node

        def visit_Return(self, node: ast.Return) -> ast.AST:
            self.generic_visit(node)
            if node.value is None:
                return ast.Continue()
            return node

    rewritten_core: list[str] = []
    for st in core_stmts:
        cloned = _DfsBodyRewriter().visit(
            ast.fix_missing_locations(ast.parse(ast.unparse(st)).body[0])
        )
        rewritten_core.append(ast.unparse(cloned))

    if single_attr:
        res_a, res_val, res_ann = default_attrs[0]
        ret_ann = f" -> {res_ann}" if res_ann else ""
        lines = [
            f"def {helper_name}({sig_str}){ret_ann}:",
            f"    _result{f': {res_ann}' if res_ann else ''} = {ast.unparse(res_val)}",
            f"    for {vparam} in iter_ast_nodes(root, ast.{ast_type_name}):",
            *(f"        {sub}" for rs in rewritten_core for sub in rs.splitlines()),
            "    return _result",
        ]
        default_src = ast.unparse(res_val)
    else:
        lines = [
            f"def {helper_name}({sig_str}):",
            *(
                f"    _r_{a}{f': {ann}' if ann else ''} = {ast.unparse(val)}"
                for a, val, ann in default_attrs
            ),
            f"    for {vparam} in iter_ast_nodes(root, ast.{ast_type_name}):",
            *(f"        {sub}" for rs in rewritten_core for sub in rs.splitlines()),
            f"    return ({', '.join(f'_r_{a}' for a in res_attrs)})",
        ]
        default_src = f"({', '.join(ast.unparse(val) for _, val, _ in default_attrs)})"

    return _ProbePlan(
        class_name=cls_node.name,
        mode="dfs_fn",
        ast_type_name=ast_type_name,
        result_attr=res_attrs[0] if single_attr else "",
        result_attrs=res_attrs,
        getter_methods=frozenset(),
        default_expr_src=default_src,
        init_params=tuple(stored_params),
        mutates_param_attr=None,
        needed_semantic_imports=frozenset({"iter_ast_nodes"}),
        needs_singledispatch=False,
        helper_name=helper_name,
        helper_source="\n".join(lines),
        classmethods=(),
        list_mode=single_attr and _is_empty_list_expr(default_attrs[0][1]),
    )


def _build_mutating_probe_plan(
    cls_node: ast.ClassDef,
    visit_fns: list[tuple[str, ast.FunctionDef]],
    p_name: str,
    p_ann: str | None,
    p_attr: str,
) -> _ProbePlan | None:
    helper_name = _camel_to_snake(cls_node.name)
    if helper_name.endswith("_probe"):
        helper_name = helper_name[: -len("_probe")]
    helper_name = f"{helper_name}_probe"
    p_decl = f"{p_name}: {p_ann}" if p_ann else p_name
    attr_map = {p_attr: p_name}
    if len(visit_fns) == 1:
        ast_type_name, vfn = visit_fns[0]
        vparam = vfn.args.args[1].arg
        rewritten_stmts = _rewrite_self_attrs_in_stmt_src(
            statements_after_docstring(vfn.body), attr_map
        )
        lines = [
            f"def {helper_name}(node: ast.AST, {p_decl}) -> None:",
            f"    {vparam} = as_ast(node, ast.{ast_type_name})",
            f"    if {vparam} is None:",
            "        return",
        ]
        for rs in rewritten_stmts:
            for subline in rs.splitlines():
                lines.append(f"    {subline}")
        return _ProbePlan(
            class_name=cls_node.name,
            mode="single_fn",
            ast_type_name=ast_type_name,
            result_attr="",
            result_attrs=(),
            getter_methods=frozenset(),
            default_expr_src="None",
            init_params=((p_name, p_ann, p_attr),),
            mutates_param_attr=p_attr,
            needed_semantic_imports=frozenset({"as_ast"}),
            needs_singledispatch=False,
            helper_name=helper_name,
            helper_source="\n".join(lines),
            classmethods=(),
            list_mode=False,
        )
    lines = [
        "@singledispatch",
        f"def {helper_name}(node: ast.AST, {p_decl}) -> None:",
        f"    del node, {p_name}",
    ]
    for ast_type_name, vfn in visit_fns:
        vparam = vfn.args.args[1].arg
        rewritten_stmts = _rewrite_self_attrs_in_stmt_src(
            statements_after_docstring(vfn.body), attr_map
        )
        lines.append("")
        lines.append(f"@{helper_name}.register(ast.{ast_type_name})")
        lines.append(
            f"def {helper_name}_{ast_type_name.lower()}({vparam}: ast.{ast_type_name}, {p_decl}) -> None:"
        )
        for rs in rewritten_stmts:
            for subline in rs.splitlines():
                lines.append(f"    {subline}")
    return _ProbePlan(
        class_name=cls_node.name,
        mode="singledispatch_fn",
        ast_type_name="",
        result_attr="",
        result_attrs=(),
        getter_methods=frozenset(),
        default_expr_src="None",
        init_params=((p_name, p_ann, p_attr),),
        mutates_param_attr=p_attr,
        needed_semantic_imports=frozenset(),
        needs_singledispatch=True,
        helper_name=helper_name,
        helper_source="\n".join(lines),
        classmethods=(),
        list_mode=False,
    )


def _inspect_simple_collector(
    cls_node: ast.ClassDef,
    init_fn: ast.FunctionDef,
    visit_entry: tuple[str, ast.FunctionDef],
    classmethod_fns: list[ast.FunctionDef],
) -> _ProbePlan | None:
    ast_type_name, vfn = visit_entry
    if len(init_fn.args.args) != 1 or init_fn.args.kwonlyargs or init_fn.args.vararg or init_fn.args.kwarg:
        return None
    init_body = statements_after_docstring(init_fn.body)
    if len(init_body) != 1:
        return None
    stmt0 = init_body[0]
    assign0 = as_ast(stmt0, ast.Assign)
    ann0 = as_ast(stmt0, ast.AnnAssign)
    if assign0 is not None and len(assign0.targets) == 1:
        res_attr = self_attr_name(assign0.targets[0])
        init_val: ast.expr | None = assign0.value
    elif ann0 is not None:
        res_attr = self_attr_name(ann0.target)
        init_val = ann0.value
    else:
        return None
    if res_attr is None or init_val is None or not _is_empty_list_expr(init_val):
        return None
    if len(vfn.args.args) != 2:
        return None
    vparam = vfn.args.args[1].arg
    vbody = statements_after_docstring(vfn.body)
    if len(vbody) != 2:
        return None
    if not _is_self_generic_visit_call(vbody[1], vparam):
        return None
    append_stmt = as_ast(vbody[0], ast.Expr)
    append_call = None if append_stmt is None else as_ast(append_stmt.value, ast.Call)
    if append_call is None or append_call.keywords or len(append_call.args) != 1:
        return None
    append_attr = as_ast(append_call.func, ast.Attribute)
    if (
        append_attr is None
        or append_attr.attr != "append"
        or self_attr_name(append_attr.value) != res_attr
        or name_id(append_call.args[0]) != vparam
    ):
        return None
    parsed_cms: list[_ClassMethodWrapper] = []
    for cm in classmethod_fns:
        parsed_cm = _parse_classmethod_wrapper(cm, res_attr, 0)
        if parsed_cm is None:
            return None
        parsed_cms.append(parsed_cm)
    return _ProbePlan(
        class_name=cls_node.name,
        mode="inline_collect",
        ast_type_name=ast_type_name,
        result_attr=res_attr,
        result_attrs=(res_attr,),
        getter_methods=frozenset(),
        default_expr_src="[]",
        init_params=(),
        mutates_param_attr=None,
        needed_semantic_imports=frozenset({"collect_ast_nodes"}),
        needs_singledispatch=False,
        helper_name="",
        helper_source="",
        classmethods=tuple(parsed_cms),
        list_mode=True,
    )


def _render_call_expr(
    plan: _ProbePlan,
    node_expr_src: str,
    extra_args_src: Sequence[str],
    wrap_kind: str = "raw",
) -> str:
    if plan.mode == "inline_is_ast":
        expr = f"is_ast({node_expr_src}, ast.{plan.ast_type_name})"
    elif plan.mode == "inline_as_ast":
        expr = f"as_ast({node_expr_src}, ast.{plan.ast_type_name})"
    elif plan.mode == "inline_name_id":
        expr = (
            f"(name_id({node_expr_src}) or '')"
            if plan.default_expr_src in {"''", '""'}
            else f"name_id({node_expr_src})"
        )
    elif plan.mode == "inline_attr_name":
        expr = (
            f"(attribute_name({node_expr_src}) or '')"
            if plan.default_expr_src in {"''", '""'}
            else f"attribute_name({node_expr_src})"
        )
    elif plan.mode == "inline_collect":
        base = f"collect_ast_nodes({node_expr_src}, ast.{plan.ast_type_name})"
        if wrap_kind == "tuple":
            return base
        if wrap_kind == "bool":
            return f"bool({base})"
        return f"list({base})"
    else:
        args = ", ".join([node_expr_src, *extra_args_src])
        expr = f"{plan.helper_name}({args})"
    if wrap_kind in {"tuple", "bool", "list"}:
        return f"{wrap_kind}({expr})"
    return expr


def _stmt_suites_of(node: ast.AST) -> tuple[list[ast.stmt], ...]:
    """Return every direct statement list owned by `node` without `getattr`."""

    return _stmt_suites_dispatch(node)


@singledispatch
def _stmt_suites_dispatch(node: ast.AST) -> tuple[list[ast.stmt], ...]:
    del node
    return ()


@_stmt_suites_dispatch.register(ast.Module)
@_stmt_suites_dispatch.register(ast.FunctionDef)
@_stmt_suites_dispatch.register(ast.AsyncFunctionDef)
@_stmt_suites_dispatch.register(ast.ClassDef)
@_stmt_suites_dispatch.register(ast.With)
@_stmt_suites_dispatch.register(ast.AsyncWith)
@_stmt_suites_dispatch.register(ast.ExceptHandler)
@_stmt_suites_dispatch.register(ast.match_case)
def _suites_single(
    node: (
        ast.Module
        | ast.FunctionDef
        | ast.AsyncFunctionDef
        | ast.ClassDef
        | ast.With
        | ast.AsyncWith
        | ast.ExceptHandler
        | ast.match_case
    ),
) -> tuple[list[ast.stmt], ...]:
    return (node.body,)


@_stmt_suites_dispatch.register(ast.If)
@_stmt_suites_dispatch.register(ast.For)
@_stmt_suites_dispatch.register(ast.AsyncFor)
@_stmt_suites_dispatch.register(ast.While)
def _suites_body_orelse(
    node: ast.If | ast.For | ast.AsyncFor | ast.While,
) -> tuple[list[ast.stmt], ...]:
    return (node.body, node.orelse)


@_stmt_suites_dispatch.register(ast.Try)
@_stmt_suites_dispatch.register(ast.TryStar)
def _suites_try(node: ast.Try | ast.TryStar) -> tuple[list[ast.stmt], ...]:
    return (node.body, *(h.body for h in node.handlers), node.orelse, node.finalbody)


@_stmt_suites_dispatch.register(ast.Match)
def _suites_match(node: ast.Match) -> tuple[list[ast.stmt], ...]:
    return tuple(c.body for c in node.cases)


@dataclass(frozen=True)
class _SpanReplacement:
    start_offset: int
    end_offset: int
    replacement: str


def _line_col_to_offset(line_starts: Sequence[int], lineno: int, col: int) -> int:
    return line_starts[lineno - 1] + col


def _compute_line_starts(source: str) -> tuple[int, ...]:
    starts = [0]
    for line in source.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    return tuple(starts)


def _node_span(line_starts: Sequence[int], node: ast.AST) -> tuple[int, int] | None:
    expr_or_stmt = as_ast(node, ast.expr) or as_ast(node, ast.stmt)
    if expr_or_stmt is None or expr_or_stmt.end_lineno is None or expr_or_stmt.end_col_offset is None:
        return None
    return (
        _line_col_to_offset(line_starts, expr_or_stmt.lineno, expr_or_stmt.col_offset),
        _line_col_to_offset(line_starts, expr_or_stmt.end_lineno, expr_or_stmt.end_col_offset),
    )


def _collect_caller_rewrites(
    tree: ast.Module,
    source: str,
    cls_node: ast.ClassDef,
    plan: _ProbePlan,
) -> list[_SpanReplacement] | None:
    """Prove every reference to `plan.class_name` outside `cls_node` and return exact span edits."""

    line_starts = _compute_line_starts(source)
    cls_start_line, cls_end_line = _class_line_bounds(cls_node)
    cm_by_name = {cm.name: cm for cm in plan.classmethods}

    all_refs: dict[int, ast.Name] = {}
    for name in collect_ast_nodes(tree, ast.Name):
        if name.id == plan.class_name and not (cls_start_line <= name.lineno <= cls_end_line):
            all_refs[id(name)] = name

    handled_ref_ids: set[int] = set()
    replacements: list[_SpanReplacement] = []

    # 1. Rewrite `Cls.cm(...)` calls
    for call in collect_ast_nodes(tree, ast.Call):
        if cls_start_line <= call.lineno <= cls_end_line:
            continue
        attr = as_ast(call.func, ast.Attribute)
        if attr is None:
            continue
        owner_name = as_ast(attr.value, ast.Name)
        if owner_name is None or owner_name.id != plan.class_name:
            continue
        cm = cm_by_name.get(attr.attr)
        if cm is None or call.keywords or len(call.args) != 1 + len(plan.init_params):
            return None
        node_arg = call.args[cm.node_arg_index]
        extra_args = [
            ast.get_source_segment(source, a) or ast.unparse(a)
            for idx, a in enumerate(call.args)
            if idx != cm.node_arg_index
        ]
        node_src = ast.get_source_segment(source, node_arg) or ast.unparse(node_arg)
        span = _node_span(line_starts, call)
        if span is None:
            return None
        replacements.append(
            _SpanReplacement(
                span[0],
                span[1],
                _render_call_expr(plan, node_src, extra_args, cm.wrap_kind),
            )
        )
        handled_ref_ids.add(id(owner_name))

    # 2. Rewrite `Cls(...).visit(x)` (mutating collector idiom)
    for call in collect_ast_nodes(tree, ast.Call):
        if cls_start_line <= call.lineno <= cls_end_line:
            continue
        visit_attr = as_ast(call.func, ast.Attribute)
        if visit_attr is None or visit_attr.attr != "visit" or call.keywords or len(call.args) != 1:
            continue
        init_call = as_ast(visit_attr.value, ast.Call)
        if init_call is None or init_call.keywords:
            continue
        cls_ref = as_ast(init_call.func, ast.Name)
        if cls_ref is None or cls_ref.id != plan.class_name:
            continue
        if plan.mutates_param_attr is None or len(init_call.args) != len(plan.init_params):
            return None
        node_src = ast.get_source_segment(source, call.args[0]) or ast.unparse(call.args[0])
        extra_args = [ast.get_source_segment(source, a) or ast.unparse(a) for a in init_call.args]
        span = _node_span(line_starts, call)
        if span is None:
            return None
        replacements.append(
            _SpanReplacement(span[0], span[1], _render_call_expr(plan, node_src, extra_args))
        )
        handled_ref_ids.add(id(cls_ref))

    # 3. Walk statement suites for `p = Cls(...); p.visit(x); ... p.<res_attr>` / `p.<getter>()`
    pending: list[ast.AST] = [tree]
    while pending:
        cur = pending.pop()
        for suite in _stmt_suites_of(cur):
            idx = 0
            while idx < len(suite):
                stmt = suite[idx]
                if not (cls_start_line <= stmt.lineno <= cls_end_line):
                    assign = as_ast(stmt, ast.Assign)
                    if (
                        assign is not None
                        and idx + 1 < len(suite)
                        and len(assign.targets) == 1
                        and (probe_var := name_id(assign.targets[0])) is not None
                        and (init_call := as_ast(assign.value, ast.Call)) is not None
                        and not init_call.keywords
                        and (cls_ref := as_ast(init_call.func, ast.Name)) is not None
                        and cls_ref.id == plan.class_name
                        and len(init_call.args) == len(plan.init_params)
                    ):
                        next_expr = as_ast(suite[idx + 1], ast.Expr)
                        visit_call = None if next_expr is None else as_ast(next_expr.value, ast.Call)
                        if (
                            visit_call is not None
                            and not visit_call.keywords
                            and len(visit_call.args) == 1
                            and attribute_name(visit_call.func, owner_name=probe_var) == "visit"
                        ):
                            node_src = ast.get_source_segment(source, visit_call.args[0]) or ast.unparse(visit_call.args[0])
                            extra_args = [ast.get_source_segment(source, a) or ast.unparse(a) for a in init_call.args]
                            call_expr = _render_call_expr(plan, node_src, extra_args)
                            s0_start = _line_col_to_offset(line_starts, stmt.lineno, 0)
                            s1_end_line = suite[idx + 1].end_lineno or suite[idx + 1].lineno
                            s1_end = _line_col_to_offset(
                                line_starts,
                                s1_end_line,
                                suite[idx + 1].end_col_offset or 0,
                            )
                            s1_line_end = (
                                line_starts[s1_end_line]
                                if s1_end_line < len(line_starts)
                                else len(source)
                            )
                            indent = " " * stmt.col_offset
                            if plan.mutates_param_attr is not None:
                                rest_names = [
                                    n
                                    for s in suite[idx + 2 :]
                                    for n in collect_ast_nodes(s, ast.Name)
                                    if n.id == probe_var
                                ]
                                if not rest_names:
                                    replacements.append(
                                        _SpanReplacement(s0_start, s1_end, f"{indent}{call_expr}")
                                    )
                                    handled_ref_ids.add(id(cls_ref))
                                    idx += 2
                                    continue
                            else:
                                allowed_result_attrs = frozenset(plan.result_attrs)
                                probe_read_nodes: list[tuple[ast.expr, str]] = []
                                valid_uses = True
                                read_in_first_tail_only = False
                                for tail_offset, tail_stmt in enumerate(suite[idx + 2 :]):
                                    tail_assign = as_ast(tail_stmt, ast.Assign)
                                    reassigned = (
                                        tail_assign is not None
                                        and len(tail_assign.targets) == 1
                                        and name_id(tail_assign.targets[0]) == probe_var
                                    )
                                    scan_root: ast.AST = (
                                        tail_assign.value
                                        if (reassigned and tail_assign is not None)
                                        else tail_stmt
                                    )
                                    consumed_name_ids: set[int] = set()
                                    consumed_attr_ids: set[int] = set()
                                    # Match zero-arg getter calls `probe.<getter>()`
                                    for call_node in collect_ast_nodes(scan_root, ast.Call):
                                        if call_node.args or call_node.keywords:
                                            continue
                                        func_attr = as_ast(call_node.func, ast.Attribute)
                                        if (
                                            func_attr is not None
                                            and name_id(func_attr.value) == probe_var
                                            and func_attr.attr in plan.getter_methods
                                        ):
                                            consumed_name_ids.add(id(func_attr.value))
                                            consumed_attr_ids.add(id(func_attr))
                                            probe_read_nodes.append((call_node, plan.result_attr))
                                    # Match direct attribute reads `probe.<result_attr>`
                                    for attr in collect_ast_nodes(scan_root, ast.Attribute):
                                        if id(attr) in consumed_attr_ids:
                                            continue
                                        if name_id(attr.value) == probe_var:
                                            if attr.attr not in allowed_result_attrs:
                                                valid_uses = False
                                                break
                                            consumed_name_ids.add(id(attr.value))
                                            probe_read_nodes.append((attr, attr.attr))
                                    if not valid_uses:
                                        break
                                    for n in collect_ast_nodes(scan_root, ast.Name):
                                        if n.id == probe_var and id(n) not in consumed_name_ids:
                                            valid_uses = False
                                            break
                                    if not valid_uses:
                                        break
                                    if tail_offset == 0 and len(probe_read_nodes) == 1:
                                        read_in_first_tail_only = True
                                    if reassigned:
                                        break
                                if valid_uses and probe_read_nodes:
                                    if len(plan.result_attrs) == 1:
                                        # Direct single-use inline when `probe` is read exactly once in the
                                        # immediately following statement (and no trailing comment on the deleted line)
                                        can_inline_direct = (
                                            len(probe_read_nodes) == 1
                                            and read_in_first_tail_only
                                            and "#" not in source[s0_start:s1_line_end]
                                            and not is_ast(suite[idx + 2], ast.For)
                                            and not is_ast(suite[idx + 2], ast.While)
                                        )
                                        if can_inline_direct:
                                            rspan = _node_span(line_starts, probe_read_nodes[0][0])
                                            if rspan is None:
                                                return None
                                            replacements.append(_SpanReplacement(s0_start, s1_line_end, ""))
                                            replacements.append(_SpanReplacement(rspan[0], rspan[1], call_expr))
                                        else:
                                            replacements.append(
                                                _SpanReplacement(s0_start, s1_end, f"{indent}{probe_var} = {call_expr}")
                                            )
                                            for read_node, _ in probe_read_nodes:
                                                rspan = _node_span(line_starts, read_node)
                                                if rspan is None:
                                                    return None
                                                replacements.append(
                                                    _SpanReplacement(rspan[0], rspan[1], probe_var)
                                                )
                                    else:
                                        # Multi-attr tuple unpack: `_p_a, _p_b = _helper(x, ...)`
                                        read_attrs = {a for _, a in probe_read_nodes}
                                        lhs_parts = [
                                            f"_{probe_var}_{a}" if a in read_attrs else "_"
                                            for a in plan.result_attrs
                                        ]
                                        replacements.append(
                                            _SpanReplacement(
                                                s0_start,
                                                s1_end,
                                                f"{indent}{', '.join(lhs_parts)} = {call_expr}",
                                            )
                                        )
                                        for read_node, attr_name in probe_read_nodes:
                                            rspan = _node_span(line_starts, read_node)
                                            if rspan is None:
                                                return None
                                            replacements.append(
                                                _SpanReplacement(
                                                    rspan[0],
                                                    rspan[1],
                                                    f"_{probe_var}_{attr_name}",
                                                )
                                            )
                                    handled_ref_ids.add(id(cls_ref))
                                    idx += 2
                                    continue
                pending.append(stmt)
                idx += 1

    if set(all_refs) != handled_ref_ids:
        return None
    return replacements


def _prune_unused_shallow_probe_import(source: str) -> str:
    """Remove `ShallowAstNodeProbe` from imports if no remaining `Name` references it."""

    tree = ast.parse(source)
    for name in collect_ast_nodes(tree, ast.Name):
        if name.id == "ShallowAstNodeProbe":
            return source
    line_starts = _compute_line_starts(source)
    edits: list[_SpanReplacement] = []
    for stmt in tree.body:
        imp_from = as_ast(stmt, ast.ImportFrom)
        if imp_from is None or imp_from.module != "nominal_refactor_advisor.ast_projection":
            continue
        names = [a for a in imp_from.names if a.name != "ShallowAstNodeProbe"]
        if len(names) == len(imp_from.names):
            continue
        start_off = _line_col_to_offset(line_starts, imp_from.lineno, 0)
        end_line = imp_from.end_lineno or imp_from.lineno
        end_off = line_starts[end_line] if end_line < len(line_starts) else len(source)
        if not names:
            edits.append(_SpanReplacement(start_off, end_off, ""))
        else:
            rendered = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in names
            )
            edits.append(
                _SpanReplacement(
                    start_off,
                    end_off,
                    f"from nominal_refactor_advisor.ast_projection import {rendered}\n",
                )
            )
    if not edits:
        return source
    updated = source
    for edit in sorted(edits, key=lambda e: e.start_offset, reverse=True):
        updated = updated[: edit.start_offset] + edit.replacement + updated[edit.end_offset :]
    ast.parse(updated)
    return updated


def _insert_imports_text(
    tree: ast.Module,
    source: str,
    semantic_names: frozenset[str],
    needs_singledispatch: bool,
) -> str:
    """Add missing `semantic_match` / `functools.singledispatch` imports cleanly at module top."""

    existing_semantic: set[str] = set()
    has_singledispatch = False
    last_import_end = 0
    seen_import = False
    for stmt in statements_after_docstring(tree.body):
        imp_from = as_ast(stmt, ast.ImportFrom)
        imp = as_ast(stmt, ast.Import)
        if imp_from is not None:
            seen_import = True
            last_import_end = max(last_import_end, imp_from.end_lineno or imp_from.lineno)
            if imp_from.module == "nominal_refactor_advisor.semantic_match":
                existing_semantic.update(a.name for a in imp_from.names if a.asname is None)
            elif imp_from.module == "functools":
                if any(a.name == "singledispatch" and a.asname is None for a in imp_from.names):
                    has_singledispatch = True
        elif imp is not None:
            seen_import = True
            last_import_end = max(last_import_end, imp.end_lineno or imp.lineno)
        elif seen_import:
            break

    add_lines: list[str] = []
    if needs_singledispatch and not has_singledispatch:
        add_lines.append("from functools import singledispatch")
    missing_sem = sorted(semantic_names - existing_semantic)
    if missing_sem:
        joined = ", ".join(missing_sem)
        add_lines.append(f"from nominal_refactor_advisor.semantic_match import {joined}")
    if not add_lines:
        return source

    lines = source.splitlines(keepends=True)
    insert_idx = last_import_end
    addition = "".join(f"{line}\n" for line in add_lines)
    return "".join(lines[:insert_idx]) + addition + "".join(lines[insert_idx:])


def collapse_probes_in_source(
    source: str,
    target_names: frozenset[str] | None = None,
    externally_referenced: frozenset[str] = frozenset(),
) -> tuple[str, tuple[str, ...]]:
    """Collapse all qualifying module-local AST probe classes in `source`.

    Returns `(new_source, collapsed_class_names)`. Re-parses after each collapse
    to guarantee zero overlapping spans and exact syntax validity.
    """

    current = source
    collapsed: list[str] = []
    needed_semantic: set[str] = set()
    needs_sd = False

    while True:
        tree = ast.parse(current)
        found_one = False
        for stmt in tree.body:
            cls_node = as_ast(stmt, ast.ClassDef)
            if cls_node is None:
                continue
            if target_names is not None and cls_node.name not in target_names:
                continue
            if cls_node.name in externally_referenced:
                continue
            plan = _inspect_probe_class(cls_node)
            if plan is None:
                continue
            rewrites = _collect_caller_rewrites(tree, current, cls_node, plan)
            if rewrites is None:
                continue
            line_starts = _compute_line_starts(current)
            cls_start_line, cls_end_line = _class_line_bounds(cls_node)
            cls_start_off = _line_col_to_offset(line_starts, cls_start_line, 0)
            cls_end_off = (
                line_starts[cls_end_line]
                if cls_end_line < len(line_starts)
                else len(current)
            )
            cls_repl = f"{plan.helper_source}\n" if plan.helper_source else ""
            all_edits = [*rewrites, _SpanReplacement(cls_start_off, cls_end_off, cls_repl)]
            all_edits.sort(key=lambda e: (e.start_offset, e.end_offset), reverse=True)
            overlaps = any(
                all_edits[i].start_offset < all_edits[i + 1].end_offset
                for i in range(len(all_edits) - 1)
            )
            if overlaps:
                continue
            updated = current
            for edit in all_edits:
                updated = updated[: edit.start_offset] + edit.replacement + updated[edit.end_offset :]
            ast.parse(updated)
            current = updated
            collapsed.append(cls_node.name)
            needed_semantic.update(plan.needed_semantic_imports)
            needs_sd = needs_sd or plan.needs_singledispatch
            found_one = True
            break
        if not found_one:
            break

    if not collapsed:
        return source, ()

    final_tree = ast.parse(current)
    current = _insert_imports_text(
        final_tree,
        current,
        frozenset(needed_semantic),
        needs_sd,
    )
    current = _prune_unused_shallow_probe_import(current)
    ast.parse(current)
    return current, tuple(collapsed)


@dataclass(frozen=True, kw_only=True)
class CollapseShallowAstProbeOperation(RepositorySourceReprovedOperation):
    """Collapse a module-local `ShallowAstNodeProbe` or leaf `ast.NodeVisitor` class."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname
        if not qualname or "." in qualname:
            raise NeedsInput(
                "collapse-ast-probe requires a top-level class name",
                NeededInput.OPERATION,
            )
        cls_obj = OverlapClass.require(snapshot, self.target)
        parsed_source = snapshot.parsed_module_for_source_path(source_path)
        descendants = snapshot.compact_class_index.descendant_symbols(cls_obj.facts.symbol)
        if descendants:
            raise NeedsInput(
                f"`{qualname}` has {len(descendants)} subclass(es); not a leaf probe.",
                NeededInput.PROOF,
            )
        for mod in snapshot.parsed_modules:
            if mod.file_path == source_path:
                continue
            if qualname in mod.source:
                raise NeedsInput(
                    f"`{qualname}` is referenced outside `{source_path}` (in `{mod.file_path}`).",
                    NeededInput.PROOF,
                )
        updated, collapsed = collapse_probes_in_source(
            parsed_source.source,
            target_names=frozenset({qualname}),
        )
        if qualname not in collapsed or updated == parsed_source.source:
            raise NeedsInput(
                f"`{qualname}` does not match a provable collapsible AST probe pattern.",
                NeededInput.PROOF,
            )
        line_count = len(parsed_source.source.splitlines())
        return (
            SourceSpanEdit(
                file_path=source_path,
                start_line=1,
                end_line=line_count,
                replacement=updated,
                rationale=self.rationale_text(
                    f"Collapse `{qualname}` AST probe onto direct `semantic_match` / `@singledispatch`."
                ),
            ),
        )


__all__ = [
    "CollapseShallowAstProbeOperation",
    "collapse_probes_in_source",
]
