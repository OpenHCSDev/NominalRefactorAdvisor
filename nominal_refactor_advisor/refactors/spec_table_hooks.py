from __future__ import annotations

import ast
import copy
from collections.abc import Sequence
from dataclasses import dataclass
from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import PhysicalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _ancestor_init_subclass_is_non_enumerating,
    _bindings_for_parsed_module,
    _class_line_bounds,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _decorator_leaf_name
from nominal_refactor_advisor.semantic_match import is_load_context, name_id

_SKIP_HOOK_ANCESTOR_NAMES: frozenset[str] = frozenset({
    DeclaredFamily.__name__,
    'FamilyMember',
    'ValueFamily',
    'ABC',
    'object',
})
_UNSAFE_HOOK_DUNDERS: frozenset[str] = frozenset({
    '__mro__',
    '__bases__',
    '__subclasses__',
    '__dict__',
})
_UNSAFE_HOOK_CALLS: frozenset[str] = frozenset({
    'isinstance',
    'issubclass',
    'type',
    'super',
    'getattr',
    'setattr',
    'hasattr',
    'vars',
    'dir',
})
_DF_API_SKIP: frozenset[str] = frozenset({
    'members', 'members_with', 'names', 'member_names', 'declared_names',
    'by_name', 'member_named', 'recorded_member', 'decode',
    'register_specs', 'register_instance', 'register_kind', 'register', 'register_all',
})
_DUAL_METHOD_CLASS_LINES: tuple[str, ...] = (
    'class _DualMethod:\n',
    '    def __init__(self, f): self._f = f\n',
    '    def __get__(self, o, c=None): return self._f.__get__(c if o is None else o)\n',
)


@dataclass(frozen=True, slots=True)
class AncestorDualMethodEdit:
    """One `@classmethod` -> `@_DualMethod` decorator replacement on an ancestor class."""

    file_path: str
    class_symbol: str
    method_name: str
    decorator_start_line: int
    decorator_end_line: int
    decorator_indent: str


@dataclass(frozen=True, slots=True)
class InitSubclassSpecHookPlan:
    """Canonical IR for replaying an ancestor's registering `__init_subclass__` on collapsed spec instances."""

    ancestor: OverlapClass
    register_method_name: str
    register_method_lines: tuple[str, ...]
    called_method_names: frozenset[str]
    assigned_attr_names: frozenset[str]
    ancestor_dual_edits: tuple[AncestorDualMethodEdit, ...]
    needs_dual_files: frozenset[str]
    dict_guard_edits: tuple[tuple[int, int, str, str], ...] = ()


def _post_super_init_subclass_body(fn: ast.FunctionDef) -> tuple[str, list[ast.stmt]] | None:
    """Return `(cls_param, body_after_super)` or `None` if `fn` is not a standard `__init_subclass__`."""
    pos_args = [*fn.args.posonlyargs, *fn.args.args]
    if not pos_args:
        return None
    cls_param = pos_args[0].arg
    stmts = list(fn.body)
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
        stmts = stmts[1:]
    if stmts:
        match stmts[0]:
            case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super')), attr='__init_subclass__'))):
                stmts = stmts[1:]
    if not stmts:
        return None
    return (cls_param, stmts)


def _is_attr_in_cls_dict_compare(node: ast.Compare, cls_param: str) -> tuple[str, bool] | None:
    """Match `'<attr>' in cls.__dict__`, `'<attr>' not in cls.__dict__`, or `cls.__dict__.get('<attr>') is [not] None`."""
    if len(node.ops) != 1 or len(node.comparators) != 1:
        return None
    op = node.ops[0]
    if isinstance(op, (ast.In, ast.NotIn)):
        match (node.left, node.comparators[0]):
            case (
                ast.Constant(value=str() as attr_name),
                ast.Attribute(value=ast.Name(id=cname), attr='__dict__'),
            ) if cname == cls_param and attr_name.isidentifier():
                return (attr_name, isinstance(op, ast.In))
    elif isinstance(op, (ast.Is, ast.IsNot)):
        match (node.left, node.comparators[0]):
            case (
                ast.Call(
                    func=ast.Attribute(value=ast.Attribute(value=ast.Name(id=cname), attr='__dict__'), attr='get'),
                    args=[ast.Constant(value=str() as attr_name)],
                    keywords=[],
                ),
                ast.Constant(value=None),
            ) if cname == cls_param and attr_name.isidentifier():
                return (attr_name, isinstance(op, ast.IsNot))
    return None


def _is_cls_attr_assign(stmt: ast.stmt, cls_param: str) -> tuple[str, ast.expr] | None:
    """Match `cls.<attr> = <rhs>` -> `(attr_name, rhs)`."""
    match stmt:
        case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=cname), attr=attr_name)], value=rhs) if cname == cls_param and not attr_name.startswith('__'):
            return (attr_name, rhs)
    return None


def is_default_falsy_kwarg_noop_init_subclass(
    fn: ast.FunctionDef,
    leaf_nodes: Sequence[ast.ClassDef] = (),
) -> bool:
    """Return True iff `__init_subclass__` only branches on default-False/None kwonly args never passed by `leaf_nodes`."""
    if fn.name != '__init_subclass__':
        return False
    parsed = _post_super_init_subclass_body(fn)
    if parsed is None:
        return False
    _cls_param, stmts = parsed
    falsy_kws: set[str] = set()
    for ka, kd in zip(fn.args.kwonlyargs, fn.args.kw_defaults, strict=True):
        if isinstance(kd, ast.Constant) and (kd.value is False or kd.value is None):
            falsy_kws.add(ka.arg)
    if not falsy_kws:
        return False
    used_kws: set[str] = set()
    for st in stmts:
        match st:
            case ast.If(test=ast.Name(id=kn), orelse=[]) if kn in falsy_kws:
                used_kws.add(kn)
            case _:
                return False
    if not used_kws:
        return False
    for ln in leaf_nodes:
        for kw in ln.keywords:
            if kw.arg in used_kws:
                return False
    return True


def is_replayable_init_subclass_ast(fn: ast.FunctionDef) -> bool:
    """Return True iff `fn` (`__init_subclass__`) can be safely replayed on frozen spec instances via `_register_spec(self)`."""
    if fn.name != '__init_subclass__':
        return False
    parsed = _post_super_init_subclass_body(fn)
    if parsed is None:
        return False
    cls_param, stmts = parsed
    kw_names = {a.arg for a in (*fn.args.posonlyargs[1:], *fn.args.args[1:], *fn.args.kwonlyargs)}
    if fn.args.vararg is not None:
        kw_names.add(fn.args.vararg.arg)
    if fn.args.kwarg is not None:
        kw_names.add(fn.args.kwarg.arg)

    parent_by_id: dict[int, ast.AST] = {}
    for st in stmts:
        for par in ast.walk(st):
            for ch in ast.iter_child_nodes(par):
                parent_by_id[id(ch)] = par

    allowed_dict_attr_ids: set[int] = set()
    allowed_assign_attr_ids: set[int] = set()
    for st in stmts:
        if _is_cls_attr_assign(st, cls_param) is not None and isinstance(st, ast.Assign):
            allowed_assign_attr_ids.add(id(st.targets[0]))
        for sub in ast.walk(st):
            if isinstance(sub, ast.Compare) and _is_attr_in_cls_dict_compare(sub, cls_param) is not None:
                if isinstance(sub.comparators[0], ast.Attribute):
                    allowed_dict_attr_ids.add(id(sub.comparators[0]))
                elif isinstance(sub.left, ast.Call) and isinstance(sub.left.func, ast.Attribute) and isinstance(sub.left.func.value, ast.Attribute):
                    allowed_dict_attr_ids.add(id(sub.left.func.value))

    for st in stmts:
        for sub in ast.walk(st):
            if isinstance(sub, (ast.Yield, ast.YieldFrom, ast.Await, ast.Global, ast.Nonlocal)):
                return False
            if isinstance(sub, ast.Call) and name_id(sub.func) == 'super':
                return False
            if isinstance(sub, ast.Name):
                if sub.id == '__class__' or sub.id in kw_names:
                    return False
                if sub.id == cls_param:
                    parent = parent_by_id.get(id(sub))
                    if not is_load_context(sub.ctx):
                        return False
                    if isinstance(parent, ast.Attribute) and parent.value is sub:
                        if id(parent) in allowed_dict_attr_ids or id(parent) in allowed_assign_attr_ids:
                            continue
                        if not is_load_context(parent.ctx):
                            return False
                        if parent.attr in ('__qualname__', '__name__'):
                            continue
                        if parent.attr in _UNSAFE_HOOK_DUNDERS:
                            return False
                    elif isinstance(parent, ast.Call) and parent.func is sub:
                        return False
                    elif isinstance(parent, ast.Call) and (name_id(parent.func) or '') in _UNSAFE_HOOK_CALLS:
                        return False
    return True


def _rewrite_init_subclass_to_register_spec(
    fn: ast.FunctionDef,
    *,
    method_name: str,
    body_indent: str,
    has_declared_name: bool,
) -> tuple[tuple[str, ...], frozenset[str], frozenset[str]] | None:
    """Rewrite `__init_subclass__` post-super body into `def <method_name>(self) -> None:`."""
    parsed = _post_super_init_subclass_body(fn)
    if parsed is None:
        return None
    cls_param, raw_stmts = parsed
    called_methods: set[str] = set()
    assigned_attrs: set[str] = set()

    def _rewrite_expr(expr: ast.expr) -> ast.expr | None:
        def _rw(node: ast.AST) -> ast.AST | None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return node
            if isinstance(node, ast.Compare):
                hit = _is_attr_in_cls_dict_compare(node, cls_param)
                if hit is not None:
                    attr_name, is_in = hit
                    check_src = f'bool(self.{attr_name})' if is_in else f'not bool(self.{attr_name})'
                    return ast.parse(check_src, mode='eval').body
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name) and node.func.value.id == cls_param:
                called_methods.add(node.func.attr)
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == cls_param and is_load_context(node.ctx):
                if node.attr in ('__qualname__', '__name__'):
                    owner_expr = "f'{type(self).__qualname__}.{self.declared_name}'" if has_declared_name else 'type(self).__qualname__'
                    return ast.parse(owner_expr, mode='eval').body
                return ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr=node.attr, ctx=ast.Load())
            if isinstance(node, ast.Name) and node.id == cls_param and is_load_context(node.ctx):
                return ast.Name(id='self', ctx=ast.Load())
            return None

        res = rewrite_ast(copy.deepcopy(expr), _rw, preorder=True)
        return res if isinstance(res, ast.expr) else None

    def _rewrite_stmt(st: ast.stmt) -> ast.stmt | None:
        assign_hit = _is_cls_attr_assign(st, cls_param)
        if assign_hit is not None:
            attr_name, rhs = assign_hit
            assigned_attrs.add(attr_name)
            rw_rhs = _rewrite_expr(rhs)
            if rw_rhs is None:
                return None
            return ast.Expr(
                value=ast.Call(
                    func=ast.Attribute(value=ast.Name(id='object', ctx=ast.Load()), attr='__setattr__', ctx=ast.Load()),
                    args=[ast.Name(id='self', ctx=ast.Load()), ast.Constant(value=attr_name), rw_rhs],
                    keywords=[],
                )
            )
        if isinstance(st, ast.If):
            rw_test = _rewrite_expr(st.test)
            if rw_test is None:
                return None
            rw_body = [_rewrite_stmt(s) for s in st.body]
            rw_else = [_rewrite_stmt(s) for s in st.orelse]
            if any(x is None for x in rw_body) or any(x is None for x in rw_else):
                return None
            return ast.If(test=rw_test, body=[x for x in rw_body if x is not None], orelse=[x for x in rw_else if x is not None])
        if isinstance(st, ast.For):
            rw_iter = _rewrite_expr(st.iter)
            if rw_iter is None:
                return None
            rw_body = [_rewrite_stmt(s) for s in st.body]
            rw_else = [_rewrite_stmt(s) for s in st.orelse]
            if any(x is None for x in rw_body) or any(x is None for x in rw_else):
                return None
            return ast.For(
                target=copy.deepcopy(st.target),
                iter=rw_iter,
                body=[x for x in rw_body if x is not None],
                orelse=[x for x in rw_else if x is not None],
                type_comment=st.type_comment,
            )

        def _rw_general(node: ast.AST) -> ast.AST | None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return node
            if isinstance(node, ast.expr):
                return _rewrite_expr(node)
            return None

        res = rewrite_ast(copy.deepcopy(st), _rw_general, preorder=True)
        return res if isinstance(res, ast.stmt) else None

    new_body: list[ast.stmt] = []
    for st in raw_stmts:
        rw_st = _rewrite_stmt(st)
        if rw_st is None:
            return None
        ast.fix_missing_locations(rw_st)
        new_body.append(rw_st)

    method_def = ast.FunctionDef(
        name=method_name,
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg='self')],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        ),
        body=new_body,
        decorator_list=[],
        returns=ast.Constant(value=None),
    )
    ast.fix_missing_locations(method_def)
    rendered = tuple(f'{body_indent}{ln}\n' for ln in ast.unparse(method_def).splitlines())
    return (rendered, frozenset(called_methods), frozenset(assigned_attrs))


def _zero_arg_super_attr(call: ast.Call, parent_by_id: dict[int, ast.AST]) -> str | None:
    """Return `<method>` if `call` is zero-arg `super()` in `super().<method>`, else `None`."""
    if name_id(call.func) != 'super' or call.args or call.keywords:
        return None
    par = parent_by_id.get(id(call))
    if isinstance(par, ast.Attribute) and par.value is call and not par.attr.startswith('__') and par.attr not in _DF_API_SKIP:
        return par.attr
    return None


def _classmethod_is_dual_safe(fn: ast.FunctionDef, *, safe_super_methods: frozenset[str] = frozenset()) -> bool:
    """Return True iff `@classmethod` `fn` can safely be converted to `@_DualMethod`."""
    cm_decs = [d for d in fn.decorator_list if _decorator_leaf_name(d) == 'classmethod']
    if len(cm_decs) != 1 or any((_decorator_leaf_name(d) or '') not in ('classmethod', 'override') for d in fn.decorator_list):
        return False
    if not fn.args.args:
        return False
    cls_param = fn.args.args[0].arg
    parent_by_id: dict[int, ast.AST] = {}
    for st in fn.body:
        for par in ast.walk(st):
            for ch in ast.iter_child_nodes(par):
                parent_by_id[id(ch)] = par
    for st in fn.body:
        for sub in ast.walk(st):
            if isinstance(sub, ast.Call) and name_id(sub.func) == 'super':
                s_attr = _zero_arg_super_attr(sub, parent_by_id)
                if s_attr is None or s_attr not in safe_super_methods:
                    return False
            if isinstance(sub, ast.Name) and sub.id == cls_param and is_load_context(sub.ctx):
                parent = parent_by_id.get(id(sub))
                if isinstance(parent, ast.Attribute) and parent.value is sub and parent.attr in (_UNSAFE_HOOK_DUNDERS | {'__name__', '__qualname__'}):
                    return False
                if isinstance(parent, ast.Call) and parent.func is sub:
                    return False
    return True


def _ancestor_dual_ready_methods(anc: OverlapClass) -> frozenset[str]:
    """Return method names already safe to receive `self` or `cls` on `anc` (instance methods or `@_DualMethod`)."""
    ready: set[str] = set()
    for st in anc.node.body:
        if not isinstance(st, ast.FunctionDef) or st.name.startswith('__'):
            continue
        decs = {_decorator_leaf_name(d) or '' for d in st.decorator_list}
        if 'staticmethod' in decs or 'classmethod' in decs:
            continue
        if '_DualMethod' in decs or not (decs - {'override', 'property'}):
            ready.add(st.name)
    return frozenset(ready)


def _collect_ancestor_dual_method_edits(
    ancestors: Sequence[OverlapClass],
    method_seeds: frozenset[str],
    *,
    attr_seeds: frozenset[str] = frozenset(),
) -> tuple[tuple[AncestorDualMethodEdit, ...], frozenset[str], frozenset[str]]:
    """Collect transitive `@classmethod -> @_DualMethod` edits across `ancestors` (most-derived first).

    `method_seeds` are required callees (must succeed); `attr_seeds` opportunistically promote
    additional safe ancestor `@classmethod`s that read spec data attributes.
    """
    cms_by_anc: list[tuple[OverlapClass, list[ast.FunctionDef]]] = []
    for anc in ancestors:
        fns = [
            st for st in anc.node.body
            if isinstance(st, ast.FunctionDef)
            and st.name not in _DF_API_SKIP
            and not st.name.startswith('__')
            and any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list)
            and not any(_decorator_leaf_name(d) == 'abstractmethod' for d in st.decorator_list)
            and st.args.args
        ]
        cms_by_anc.append((anc, fns))

    def _called_cls_and_super(fn: ast.FunctionDef) -> tuple[set[str], set[str]]:
        cls_param = fn.args.args[0].arg
        cls_calls: set[str] = set()
        super_calls: set[str] = set()
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and isinstance(n.func.value, ast.Name) and n.func.value.id == cls_param:
                cls_calls.add(n.func.attr)
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Call) and name_id(n.value.func) == 'super' and not n.value.args and not n.value.keywords:
                if not n.attr.startswith('__') and n.attr not in _DF_API_SKIP:
                    super_calls.add(n.attr)
        return (cls_calls, super_calls)

    def _first_owner_idx(method_name: str, *, start_idx: int = 0) -> tuple[int, OverlapClass, ast.FunctionDef] | None:
        for idx in range(start_idx, len(cms_by_anc)):
            anc_i, fns_i = cms_by_anc[idx]
            for fn_i in fns_i:
                if fn_i.name == method_name:
                    return (idx, anc_i, fn_i)
            # If a more-derived ancestor defines a non-classmethod method with this name, it shadows higher @classmethods.
            if any(
                isinstance(st, ast.FunctionDef)
                and st.name == method_name
                and not any(_decorator_leaf_name(d) == 'abstractmethod' for d in st.decorator_list)
                for st in anc_i.node.body
            ):
                return None
        return None

    # 1. Required transitive callees reachable via exact MRO dispatch from `method_seeds`
    needed_methods: set[str] = set(method_seeds)
    required_keys: set[tuple[str, str]] = set()
    worklist: list[tuple[int, str]] = [(0, m) for m in sorted(method_seeds)]
    visited_dispatch: set[tuple[int, str]] = set()
    while worklist:
        start_idx, m_name = worklist.pop()
        if (start_idx, m_name) in visited_dispatch:
            continue
        visited_dispatch.add((start_idx, m_name))
        hit = _first_owner_idx(m_name, start_idx=start_idx)
        if hit is None:
            continue
        owner_idx, anc, fn = hit
        required_keys.add((anc.symbol, fn.name))
        needed_methods.add(fn.name)
        cls_calls, super_calls = _called_cls_and_super(fn)
        for callee in cls_calls:
            needed_methods.add(callee)
            worklist.append((0, callee))
        for super_callee in super_calls:
            needed_methods.add(super_callee)
            worklist.append((owner_idx + 1, super_callee))

    # 2. Optional ancestor @classmethods reading spec data `attr_seeds` (never fail family if unsafe)
    optional_keys: set[tuple[str, str]] = set()
    if attr_seeds:
        opt_work: list[tuple[int, str]] = []
        for idx, (anc, fns) in enumerate(cms_by_anc):
            for fn in fns:
                key = (anc.symbol, fn.name)
                if key in required_keys:
                    continue
                cls_param = fn.args.args[0].arg
                if any(
                    isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_param and n.attr in attr_seeds
                    for n in ast.walk(fn)
                ):
                    opt_work.append((idx, fn.name))
        opt_visited: set[tuple[int, str]] = set()
        while opt_work:
            start_idx, m_name = opt_work.pop()
            if (start_idx, m_name) in opt_visited:
                continue
            opt_visited.add((start_idx, m_name))
            hit = _first_owner_idx(m_name, start_idx=start_idx)
            if hit is None:
                continue
            owner_idx, anc, fn = hit
            key = (anc.symbol, fn.name)
            if key in required_keys or key in optional_keys:
                continue
            optional_keys.add(key)
            cls_calls, super_calls = _called_cls_and_super(fn)
            for callee in cls_calls:
                opt_work.append((0, callee))
            for super_callee in super_calls:
                opt_work.append((owner_idx + 1, super_callee))

    # Validate from highest ancestor down to most-derived so parent `@_DualMethod`s unlock child `super().<m>()`
    edits: list[AncestorDualMethodEdit] = []
    need_dual_files: set[str] = set()
    promoted_below_ready: set[str] = set()
    for anc, fns in reversed(cms_by_anc):
        safe_super = frozenset(promoted_below_ready)
        for fn in fns:
            key = (anc.symbol, fn.name)
            is_req = key in required_keys
            if not is_req and key not in optional_keys:
                continue
            if not _classmethod_is_dual_safe(fn, safe_super_methods=safe_super):
                if is_req:
                    raise NeedsInput(f'`{anc.qualname}.{fn.name}` cannot be promoted to `@_DualMethod` for spec hook replay.', NeededInput.PROOF)
                continue
            cm_dec = next(d for d in fn.decorator_list if _decorator_leaf_name(d) == 'classmethod')
            edits.append(AncestorDualMethodEdit(
                file_path=anc.file_path,
                class_symbol=anc.symbol,
                method_name=fn.name,
                decorator_start_line=cm_dec.lineno,
                decorator_end_line=cm_dec.end_lineno or cm_dec.lineno,
                decorator_indent=' ' * fn.col_offset,
            ))
            need_dual_files.add(anc.file_path)
            promoted_below_ready.add(fn.name)
        promoted_below_ready.update(_ancestor_dual_ready_methods(anc))

    edits.reverse()
    return (tuple(edits), frozenset(need_dual_files), frozenset(needed_methods))


def plan_init_subclass_spec_hooks(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    linearized_mro: Sequence[str],
    spec_attr_names: frozenset[str],
    *,
    has_declared_name: bool,
    leaf_nodes: Sequence[ast.ClassDef] = (),
) -> tuple[InitSubclassSpecHookPlan, ...]:
    """Plan `_register_spec` hooks and ancestor `@_DualMethod` promotions for every replayable registering `__init_subclass__`."""
    index = snapshot.overlap_class_index
    hook_plans: list[InitSubclassSpecHookPlan] = []
    seen_dual_keys: set[tuple[str, str]] = set()
    mro_classes: list[OverlapClass] = [
        OverlapClass.for_symbol(snapshot, sym)
        for sym in linearized_mro
        if sym in index.classes_by_symbol and sym.rsplit('.', 1)[-1] not in _SKIP_HOOK_ANCESTOR_NAMES
    ]
    strict_ancestors = [c for c in mro_classes if c.symbol != base.symbol]

    for anc in mro_classes:
        init_fn = next((st for st in anc.node.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
        if init_fn is None:
            continue
        if _ancestor_init_subclass_is_non_enumerating(snapshot, anc.symbol, allow_cls_key_table=True):
            continue
        if is_default_falsy_kwarg_noop_init_subclass(init_fn, leaf_nodes):
            continue
        if not is_replayable_init_subclass_ast(init_fn):
            raise NeedsInput(f'`{anc.qualname}` defines enumerating `__init_subclass__`.', NeededInput.PROOF)

        method_name = '_register_spec'
        already_defined = any(isinstance(st, ast.FunctionDef) and st.name == method_name for st in anc.node.body)
        body_indent = ' ' * anc.node.col_offset + '    '
        rewritten = _rewrite_init_subclass_to_register_spec(
            init_fn,
            method_name=method_name,
            body_indent=body_indent,
            has_declared_name=has_declared_name,
        )
        if rewritten is None:
            raise NeedsInput(f'`{anc.qualname}.__init_subclass__` could not be rewritten into `_register_spec`.', NeededInput.PROOF)
        method_lines, called_methods, assigned_attrs = rewritten

        anc_idx = next((i for i, c in enumerate(mro_classes) if c.symbol == anc.symbol), len(mro_classes) - 1)
        promo_ancestors = [c for c in mro_classes[: anc_idx + 1] if c.symbol != base.symbol]
        attr_seed = spec_attr_names | assigned_attrs | ({'declared_name'} if has_declared_name else frozenset())
        raw_dual_edits, dual_files, _ = _collect_ancestor_dual_method_edits(promo_ancestors, called_methods, attr_seeds=attr_seed)
        dedup_dual_list: list[AncestorDualMethodEdit] = []
        for ed in raw_dual_edits:
            key = (ed.class_symbol, ed.method_name)
            if key not in seen_dual_keys:
                seen_dual_keys.add(key)
                dedup_dual_list.append(ed)
        dedup_dual_edits = tuple(dedup_dual_list)
        dict_guard_edits: list[tuple[int, int, str, str]] = []
        parsed_init = _post_super_init_subclass_body(init_fn)
        if parsed_init is not None:
            cls_param_g, g_stmts = parsed_init
            anc_src = snapshot.sources_by_file_path[anc.file_path]
            for st in g_stmts:
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Compare) and isinstance(sub.ops[0], (ast.In, ast.NotIn)):
                        ghit = _is_attr_in_cls_dict_compare(sub, cls_param_g)
                        if ghit is not None:
                            g_attr, g_in = ghit
                            old_seg = ast.get_source_segment(anc_src, sub)
                            if old_seg and '\n' not in old_seg:
                                new_seg = f'{cls_param_g}.__dict__.get({g_attr!r}) is not None' if g_in else f'{cls_param_g}.__dict__.get({g_attr!r}) is None'
                                dict_guard_edits.append((sub.lineno, sub.end_lineno or sub.lineno, old_seg, new_seg))
        hook_plans.append(InitSubclassSpecHookPlan(
            ancestor=anc,
            register_method_name=method_name,
            register_method_lines=() if already_defined else method_lines,
            called_method_names=called_methods,
            assigned_attr_names=assigned_attrs,
            ancestor_dual_edits=dedup_dual_edits,
            needs_dual_files=dual_files,
            dict_guard_edits=tuple(dict_guard_edits),
        ))

    if hook_plans and strict_ancestors:
        # Also promote any remaining safe @classmethods on strict ancestors (e.g. LossTerm) that read spec attrs
        all_called = frozenset(m for hp in hook_plans for m in hp.called_method_names)
        all_assigned = frozenset(a for hp in hook_plans for a in hp.assigned_attr_names)
        extra_attr_seed = spec_attr_names | all_assigned | ({'declared_name'} if has_declared_name else frozenset())
        extra_duals, extra_files, _ = _collect_ancestor_dual_method_edits(strict_ancestors, all_called, attr_seeds=extra_attr_seed)
        extra_new_list: list[AncestorDualMethodEdit] = []
        for ed in extra_duals:
            key = (ed.class_symbol, ed.method_name)
            if key not in seen_dual_keys:
                seen_dual_keys.add(key)
                extra_new_list.append(ed)
        extra_new = tuple(extra_new_list)
        if extra_new:
            first = hook_plans[0]
            hook_plans[0] = InitSubclassSpecHookPlan(
                ancestor=first.ancestor,
                register_method_name=first.register_method_name,
                register_method_lines=first.register_method_lines,
                called_method_names=first.called_method_names,
                assigned_attr_names=first.assigned_attr_names,
                ancestor_dual_edits=(*first.ancestor_dual_edits, *extra_new),
                needs_dual_files=first.needs_dual_files | extra_files,
                dict_guard_edits=first.dict_guard_edits,
            )

    return tuple(hook_plans)


def render_init_subclass_hook_edits(
    parsed_by_path: dict[str, ParsedModule],
    hook_plans: Sequence[InitSubclassSpecHookPlan],
    *,
    base: OverlapClass,
    rationale: str,
) -> tuple[list[PhysicalSourceEdit], list[str], bool]:
    """Render ancestor edits and any lines to append onto `base` for `hook_plans`.

    Returns `(edits, base_appended_lines, emitted_dual_in_base_file)`.
    """
    edits: list[PhysicalSourceEdit] = []
    base_appended_lines: list[str] = []
    emitted_dual_files: set[str] = set()

    # Collect per-file earliest target class start line where @_DualMethod is introduced
    base_start_ln, _ = _class_line_bounds(base.node)
    dual_anchor_by_file: dict[str, int] = {}
    for hp in hook_plans:
        for ed in hp.ancestor_dual_edits:
            if ed.file_path in emitted_dual_files:
                continue
            pm = parsed_by_path[ed.file_path]
            bindings = _bindings_for_parsed_module(pm, pm.module_name, ed.file_path)
            bindings.collect_module(pm.syntax_index.module)
            if '_DualMethod' in bindings.all_bound:
                emitted_dual_files.add(ed.file_path)
                continue
            cls_start = ed.decorator_start_line
            for st in pm.syntax_index.module.body:
                if isinstance(st, ast.ClassDef) and st.lineno <= ed.decorator_start_line <= (st.end_lineno or st.lineno):
                    cls_start = st.decorator_list[0].lineno if st.decorator_list else st.lineno
                    break
            # In `base.file_path`, subclasses below `base` share the `_DualMethod` emitted right above `base` (avoiding overlap with `@dataclass`).
            if ed.file_path == base.file_path and cls_start >= base_start_ln:
                continue
            prev = dual_anchor_by_file.get(ed.file_path)
            if prev is None or cls_start < prev:
                dual_anchor_by_file[ed.file_path] = cls_start

    emitted_dual_in_base_file = base.file_path in dual_anchor_by_file or base.file_path in emitted_dual_files
    for fp, anchor_line in sorted(dual_anchor_by_file.items()):
        src_lines = parsed_by_path[fp].source.splitlines()
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=fp,
            start_line=anchor_line,
            end_line=anchor_line,
            replacement_lines=(*_DUAL_METHOD_CLASS_LINES, f'{src_lines[anchor_line - 1]}\n'),
            rationale=rationale,
        ))
        emitted_dual_files.add(fp)

    for hp in hook_plans:
        if hp.dict_guard_edits:
            anc_lines = parsed_by_path[hp.ancestor.file_path].source.splitlines()
            for gl_s, gl_e, old_seg, new_seg in hp.dict_guard_edits:
                if gl_s == gl_e and old_seg in anc_lines[gl_s - 1]:
                    edits.append(SourceSpanEdit.from_replacement_lines(
                        file_path=hp.ancestor.file_path,
                        start_line=gl_s,
                        end_line=gl_e,
                        replacement_lines=(anc_lines[gl_s - 1].replace(old_seg, new_seg, 1) + '\n',),
                        rationale=rationale,
                    ))
        for ed in hp.ancestor_dual_edits:
            edits.append(SourceSpanEdit.from_replacement_lines(
                file_path=ed.file_path,
                start_line=ed.decorator_start_line,
                end_line=ed.decorator_end_line,
                replacement_lines=(f'{ed.decorator_indent}@_DualMethod\n',),
                rationale=rationale,
            ))
        if hp.register_method_lines:
            if hp.ancestor.symbol == base.symbol:
                base_appended_lines.extend(hp.register_method_lines)
            else:
                _, anc_end = _class_line_bounds(hp.ancestor.node)
                src_lines = parsed_by_path[hp.ancestor.file_path].source.splitlines()
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=hp.ancestor.file_path,
                    start_line=anc_end,
                    end_line=anc_end,
                    replacement_lines=(f'{src_lines[anc_end - 1]}\n', *hp.register_method_lines),
                    rationale=rationale,
                ))

    return (edits, base_appended_lines, emitted_dual_in_base_file)


def plan_super_ancestor_dual_edits(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    linearized_mro: Sequence[str],
    existing_hooks: Sequence[InitSubclassSpecHookPlan],
) -> tuple[InitSubclassSpecHookPlan, ...]:
    """Promote strict-ancestor `@classmethod`s called via zero-arg `super().<m>()` from `base`'s `@classmethod`s."""
    super_seeds: set[str] = set()
    for st in base.node.body:
        if not isinstance(st, ast.FunctionDef) or st.name.startswith('__') or st.name in _DF_API_SKIP:
            continue
        if not any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list):
            continue
        for sub in ast.walk(st):
            if (
                isinstance(sub, ast.Attribute)
                and isinstance(sub.value, ast.Call)
                and name_id(sub.value.func) == 'super'
                and not sub.value.args
                and not sub.value.keywords
                and not sub.attr.startswith('__')
                and sub.attr not in _DF_API_SKIP
            ):
                super_seeds.add(sub.attr)
    if not super_seeds:
        return ()
    index = snapshot.overlap_class_index
    strict_ancestors: list[OverlapClass] = [
        OverlapClass.for_symbol(snapshot, sym)
        for sym in linearized_mro[1:]
        if sym != base.symbol and sym in index.classes_by_symbol and sym.rsplit('.', 1)[-1] not in _SKIP_HOOK_ANCESTOR_NAMES
    ]
    if not strict_ancestors:
        return ()
    already_keys = {(ed.class_symbol, ed.method_name) for hp in existing_hooks for ed in hp.ancestor_dual_edits}
    try:
        raw_edits, dual_files, _ = _collect_ancestor_dual_method_edits(strict_ancestors, frozenset(super_seeds))
    except NeedsInput:
        return ()
    new_edits = tuple(ed for ed in raw_edits if (ed.class_symbol, ed.method_name) not in already_keys)
    if not new_edits:
        return ()
    return (
        InitSubclassSpecHookPlan(
            ancestor=strict_ancestors[0],
            register_method_name='',
            register_method_lines=(),
            called_method_names=frozenset(),
            assigned_attr_names=frozenset(),
            ancestor_dual_edits=new_edits,
            needs_dual_files=dual_files,
        ),
    )


def safe_super_methods_for_mro(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    linearized_mro: Sequence[str],
    hook_plans: Sequence[InitSubclassSpecHookPlan],
) -> frozenset[str]:
    """Return method names safe for zero-arg `super().<m>()` inside promoted `@classmethod`s on `base`."""
    index = snapshot.overlap_class_index
    ready: set[str] = {ed.method_name for hp in hook_plans for ed in hp.ancestor_dual_edits}
    for sym in linearized_mro[1:]:
        if sym == base.symbol or sym not in index.classes_by_symbol or sym.rsplit('.', 1)[-1] in _SKIP_HOOK_ANCESTOR_NAMES:
            continue
        anc = OverlapClass.for_symbol(snapshot, sym)
        ready.update(_ancestor_dual_ready_methods(anc))
    return frozenset(ready)


__all__ = (
    'AncestorDualMethodEdit',
    'InitSubclassSpecHookPlan',
    'is_default_falsy_kwarg_noop_init_subclass',
    'is_replayable_init_subclass_ast',
    'plan_init_subclass_spec_hooks',
    'plan_super_ancestor_dual_edits',
    'render_init_subclass_hook_edits',
    'safe_super_methods_for_mro',
)
