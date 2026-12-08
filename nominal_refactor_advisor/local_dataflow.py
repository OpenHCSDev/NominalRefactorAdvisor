"""Shared intra-function lexical binding and local dataflow queries.

Single owner for AST target/pattern bindings, scope-respecting local loads and
stores, definite-assignment live-in analysis, and loop-carried escaping-store
detection across codemod scope validation and refactor proofs.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Sequence

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    exception_types,
    match_guards,
    match_patterns,
    variadic_parameters,
)

FunctionNode = ast.FunctionDef | ast.AsyncFunctionDef


def target_binding_names(node: ast.AST) -> tuple[str, ...]:
    """Bare local names bound or deleted by an assignment, comprehension, `for`, `with`, or `del` target."""

    match node:
        case ast.Name(id=name):
            return (name,)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            out: list[str] = []
            for elt in elts:
                out.extend(target_binding_names(elt))
            return tuple(out)
        case ast.Starred(value=inner):
            return target_binding_names(inner)
    return ()


def target_store_names(node: ast.AST) -> frozenset[str]:
    """Frozenset of bare local names bound or deleted by `node`."""

    return frozenset(target_binding_names(node))


def pattern_bound_names(pattern: ast.pattern) -> tuple[str, ...]:
    """Local names bound by a PEP 634 structural `match` pattern."""

    names: list[str] = []

    def _visit(pat: ast.pattern) -> None:
        match pat:
            case ast.MatchAs(pattern=inner, name=name):
                if inner is not None:
                    _visit(inner)
                if name:
                    names.append(name)
            case ast.MatchStar(name=name):
                if name:
                    names.append(name)
            case ast.MatchMapping(patterns=pats, rest=rest):
                for p in pats:
                    _visit(p)
                if rest:
                    names.append(rest)
            case ast.MatchSequence(patterns=pats) | ast.MatchOr(patterns=pats):
                for p in pats:
                    _visit(p)
            case ast.MatchClass(patterns=pats, kwd_patterns=kw_pats):
                for p in pats:
                    _visit(p)
                for p in kw_pats:
                    _visit(p)

    _visit(pattern)
    return tuple(names)


def names_loaded_in(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """All `ast.Name` identifiers appearing in `Load` context anywhere inside `nodes`."""

    loaded: set[str] = set()
    for root in nodes:
        for node in ast.walk(root):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                loaded.add(node.id)
    return frozenset(loaded)


_CLAUSE_HEADER_PREFIXES: tuple[tuple[str, str], ...] = (
    ("elif ", "if True:\n    pass\n"),
    ("elif(", "if True:\n    pass\n"),
    ("else:", "if True:\n    pass\n"),
    ("else ", "if True:\n    pass\n"),
    ("except:", "try:\n    pass\n"),
    ("except ", "try:\n    pass\n"),
    ("except*", "try:\n    pass\n"),
    ("finally:", "try:\n    pass\n"),
    ("finally ", "try:\n    pass\n"),
)


def _parse_source_fragment(source: str) -> ast.AST | None:
    """Parse a standalone statement, expression, or indented/continuation clause fragment."""

    dedented = textwrap.dedent(source)
    for candidate in (dedented,):
        try:
            return ast.parse(candidate)
        except SyntaxError:
            pass
    stripped = dedented.lstrip()
    for prefix, header in _CLAUSE_HEADER_PREFIXES:
        if stripped.startswith(prefix):
            try:
                return ast.parse(header + dedented)
            except SyntaxError:
                pass
    try:
        return ast.parse(dedented, mode="eval")
    except SyntaxError:
        return None


def names_loaded_in_source(source: str) -> frozenset[str]:
    """All `ast.Name` identifiers loaded by Python statement or expression `source`."""

    parsed = _parse_source_fragment(source)
    if parsed is None:
        return frozenset()
    return names_loaded_in((parsed,))


def walk_comprehension_walrus_stores(node: ast.AST, stored: set[str]) -> None:
    """Collect PEP 572 `NamedExpr` targets inside a comprehension without entering nested defs/lambdas."""

    match node:
        case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
            return
        case ast.NamedExpr(target=ast.Name(id=name), value=value):
            stored.add(name)
            walk_comprehension_walrus_stores(value, stored)
            return
    for child in ast.iter_child_nodes(node):
        walk_comprehension_walrus_stores(child, stored)


def names_stored_in(nodes: Sequence[ast.AST]) -> frozenset[str]:
    """Names bound or deleted in the enclosing function scope by `nodes`."""

    stored: set[str] = set()

    def walk(node: ast.AST) -> None:
        match node:
            case ast.Name(id=name, ctx=ast.Store() | ast.Del()):
                stored.add(name)
                return
            case ast.ExceptHandler(name=name, body=body):
                if isinstance(name, str):
                    stored.add(name)
                for exc_type in exception_types(node):
                    walk(exc_type)
                for stmt in body:
                    walk(stmt)
                return
            case ast.MatchAs(name=name):
                if isinstance(name, str):
                    stored.add(name)
                for pattern in match_patterns(node):
                    walk(pattern)
                return
            case ast.MatchStar(name=name):
                if isinstance(name, str):
                    stored.add(name)
                return
            case ast.MatchMapping(keys=keys, patterns=patterns, rest=rest):
                if isinstance(rest, str):
                    stored.add(rest)
                for item in (*keys, *patterns):
                    walk(item)
                return
            case ast.FunctionDef(
                name=name,
                decorator_list=decorators,
                args=args,
            ) | ast.AsyncFunctionDef(
                name=name,
                decorator_list=decorators,
                args=args,
            ):
                stored.add(name)
                for expr in (
                    *decorators,
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                    *declared_annotations(node),
                ):
                    walk(expr)
                return
            case ast.ClassDef(
                name=name,
                decorator_list=decorators,
                bases=bases,
                keywords=keywords,
            ):
                stored.add(name)
                for item in (*decorators, *bases, *keywords):
                    walk(item)
                return
            case ast.Lambda(args=args):
                for expr in (
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                ):
                    walk(expr)
                return
            case ast.ListComp(elt=elt, generators=generators) | ast.SetComp(
                elt=elt, generators=generators
            ) | ast.GeneratorExp(elt=elt, generators=generators):
                if generators:
                    walk(generators[0].iter)
                    for gen in generators[1:]:
                        walk_comprehension_walrus_stores(gen.iter, stored)
                    for gen in generators:
                        for cond in gen.ifs:
                            walk_comprehension_walrus_stores(cond, stored)
                walk_comprehension_walrus_stores(elt, stored)
                return
            case ast.DictComp(key=key, value=value, generators=generators):
                if generators:
                    walk(generators[0].iter)
                    for gen in generators[1:]:
                        walk_comprehension_walrus_stores(gen.iter, stored)
                    for gen in generators:
                        for cond in gen.ifs:
                            walk_comprehension_walrus_stores(cond, stored)
                walk_comprehension_walrus_stores(key, stored)
                walk_comprehension_walrus_stores(value, stored)
                return
        for child in ast.iter_child_nodes(node):
            walk(child)

    for root in nodes:
        walk(root)
    return frozenset(stored)


def walrus_bound_before_loads(expr: ast.expr) -> set[str]:
    """Names unconditionally assigned by `:=` before any read inside a comprehension `if` clause."""

    bound: set[str] = set()
    read_before: set[str] = set()

    def walk(node: ast.AST) -> None:
        match node:
            case ast.NamedExpr(target=ast.Name(id=name), value=value):
                walk(value)
                if name not in read_before:
                    bound.add(name)
                return
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in bound:
                    read_before.add(name)
                return
            case ast.BoolOp(op=ast.And(), values=values):
                for value in values:
                    walk(value)
                return
            case ast.BoolOp(op=ast.Or(), values=values):
                if values:
                    walk(values[0])
                return
            case ast.Compare(left=left, comparators=comparators):
                walk(left)
                for comp in comparators:
                    walk(comp)
                return
            case ast.UnaryOp(operand=operand):
                walk(operand)
                return
            case ast.IfExp(test=test, body=body, orelse=orelse):
                walk(test)
                for branch in (body, orelse):
                    for inner in ast.walk(branch):
                        if isinstance(inner, ast.Name) and isinstance(inner.ctx, ast.Load):
                            if inner.id not in bound:
                                read_before.add(inner.id)
                return
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                return
        for child in ast.iter_child_nodes(node):
            walk(child)

    walk(expr)
    return bound


def body_bound_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    """Every lexical name bound inside `body` (stores, comprehensions, lambdas, defs, handlers, aliases)."""

    bound: set[str] = set()
    for stmt in body:
        for node in ast.walk(stmt):
            match node:
                case ast.Name(id=name, ctx=ast.Store()):
                    bound.add(name)
                case ast.arg(arg=name):
                    bound.add(name)
                case ast.ExceptHandler(name=str() as name):
                    bound.add(name)
                case ast.MatchAs(name=str() as name) | ast.MatchStar(name=str() as name):
                    bound.add(name)
                case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(
                    name=name
                ):
                    bound.add(name)
                case ast.alias(name=raw_name, asname=asname):
                    bound.add(asname or raw_name.split(".", 1)[0])
    return frozenset(bound)


def live_in_names(body: Sequence[ast.stmt]) -> frozenset[str]:
    """Names that may be read in `body` before being definitely assigned on every path.

    Replaces naive `loads - stores` so variables that are both read and rebound inside
    an extracted arm (`if contracts is None: contracts = {}`, `payload = f(payload)`)
    stay captured as parameters instead of raising `UnboundLocalError`.
    """

    live_in: set[str] = set()

    def _eval_target_loads(target: ast.AST, da: set[str]) -> None:
        match target:
            case ast.Name():
                return
            case ast.Attribute(value=val):
                _eval_expr(val, da)
            case ast.Subscript(value=val, slice=sl):
                _eval_expr(val, da)
                _eval_expr(sl, da)
            case ast.Tuple(elts=elts) | ast.List(elts=elts):
                for elt in elts:
                    _eval_target_loads(elt, da)
            case ast.Starred(value=inner):
                _eval_target_loads(inner, da)

    def _eval_expr(expr: ast.AST, da: set[str]) -> None:
        match expr:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in da:
                    live_in.add(name)
                return
            case ast.Name():
                return
            case ast.NamedExpr(target=ast.Name(id=name), value=val):
                _eval_expr(val, da)
                da.add(name)
                return
            case ast.Lambda(args=args, body=lbody):
                for default in (
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                ):
                    _eval_expr(default, da)
                param_names = {
                    arg.arg for arg in ast.walk(args) if isinstance(arg, ast.arg)
                }
                _eval_expr(lbody, set(da) | param_names)
                return
            case ast.ListComp(elt=elt, generators=gens) | ast.SetComp(
                elt=elt, generators=gens
            ) | ast.GeneratorExp(elt=elt, generators=gens):
                comp_da = set(da)
                for idx, gen in enumerate(gens):
                    _eval_expr(gen.iter, da if idx == 0 else comp_da)
                    comp_da.update(target_store_names(gen.target))
                    for cond in gen.ifs:
                        _eval_expr(cond, comp_da)
                _eval_expr(elt, comp_da)
                return
            case ast.DictComp(key=key, value=val, generators=gens):
                comp_da = set(da)
                for idx, gen in enumerate(gens):
                    _eval_expr(gen.iter, da if idx == 0 else comp_da)
                    comp_da.update(target_store_names(gen.target))
                    for cond in gen.ifs:
                        _eval_expr(cond, comp_da)
                _eval_expr(key, comp_da)
                _eval_expr(val, comp_da)
                return
            case ast.IfExp(test=test, body=b, orelse=o):
                _eval_expr(test, da)
                da_b, da_o = set(da), set(da)
                _eval_expr(b, da_b)
                _eval_expr(o, da_o)
                da.update(da_b & da_o)
                return
            case ast.BoolOp(values=vals):
                if vals:
                    _eval_expr(vals[0], da)
                    sub_da = set(da)
                    for val in vals[1:]:
                        _eval_expr(val, sub_da)
                return
        for child in ast.iter_child_nodes(expr):
            _eval_expr(child, da)

    def _eval_block(stmts: Sequence[ast.stmt], da: set[str]) -> bool:
        for stmt in stmts:
            match stmt:
                case ast.Assign(targets=targets, value=val):
                    _eval_expr(val, da)
                    for target in targets:
                        _eval_target_loads(target, da)
                        da.update(target_store_names(target))
                case ast.AnnAssign(target=target, value=val):
                    if val is not None:
                        _eval_expr(val, da)
                        _eval_target_loads(target, da)
                        da.update(target_store_names(target))
                case ast.AugAssign(target=target, value=val):
                    if isinstance(target, ast.Name):
                        if target.id not in da:
                            live_in.add(target.id)
                    else:
                        _eval_target_loads(target, da)
                    _eval_expr(val, da)
                    da.update(target_store_names(target))
                case ast.Delete(targets=targets):
                    for target in targets:
                        _eval_target_loads(target, da)
                        da.difference_update(target_store_names(target))
                case ast.If(test=test, body=b, orelse=o):
                    _eval_expr(test, da)
                    da_b, da_o = set(da), set(da)
                    term_b = _eval_block(b, da_b)
                    term_o = _eval_block(o, da_o) if o else False
                    if term_b and term_o:
                        return True
                    if term_b:
                        da.clear()
                        da.update(da_o)
                    elif term_o:
                        da.clear()
                        da.update(da_b)
                    else:
                        da.clear()
                        da.update(da_b & da_o)
                case ast.For(target=target, iter=it, body=b, orelse=o) | ast.AsyncFor(
                    target=target, iter=it, body=b, orelse=o
                ):
                    _eval_expr(it, da)
                    da_loop = set(da)
                    _eval_target_loads(target, da_loop)
                    da_loop.update(target_store_names(target))
                    _eval_block(b, da_loop)
                    if o:
                        _eval_block(o, set(da))
                case ast.While(test=test, body=b, orelse=o):
                    _eval_expr(test, da)
                    _eval_block(b, set(da))
                    if o:
                        _eval_block(o, set(da))
                case ast.With(items=items, body=b) | ast.AsyncWith(
                    items=items, body=b
                ):
                    for item in items:
                        _eval_expr(item.context_expr, da)
                        match item:
                            case ast.withitem(optional_vars=ast.expr() as opt_target):
                                _eval_target_loads(opt_target, da)
                                da.update(target_store_names(opt_target))
                    if _eval_block(b, da):
                        return True
                case ast.Try(
                    body=b, handlers=handlers, orelse=o, finalbody=finalbody
                ) | ast.TryStar(
                    body=b, handlers=handlers, orelse=o, finalbody=finalbody
                ):
                    da_before = set(da)
                    da_try = set(da)
                    term_try = _eval_block(b, da_try)
                    da_else = set(da_try)
                    term_else = term_try or (
                        _eval_block(o, da_else) if o else False
                    )
                    surviving: list[set[str]] = []
                    if not term_else:
                        surviving.append(da_else)
                    for handler in handlers:
                        for exc_type in exception_types(handler):
                            _eval_expr(exc_type, da_before)
                        da_h = set(da_before)
                        if handler.name:
                            da_h.add(handler.name)
                        if not _eval_block(handler.body, da_h):
                            surviving.append(da_h)
                    if surviving:
                        merged = set(surviving[0])
                        for other in surviving[1:]:
                            merged &= other
                        da.clear()
                        da.update(merged)
                    if finalbody:
                        if _eval_block(finalbody, da):
                            return True
                    if not surviving:
                        return True
                case ast.Match(subject=subject, cases=cases):
                    _eval_expr(subject, da)
                    for case in cases:
                        da_c = set(da) | set(pattern_bound_names(case.pattern))
                        for guard in match_guards(case):
                            _eval_expr(guard, da_c)
                        _eval_block(case.body, da_c)
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    for dec in stmt.decorator_list:
                        _eval_expr(dec, da)
                    for default in (
                        *stmt.args.defaults,
                        *(d for d in stmt.args.kw_defaults if d is not None),
                    ):
                        _eval_expr(default, da)
                    da.add(stmt.name)
                    inner_params = {
                        arg.arg
                        for arg in ast.walk(stmt.args)
                        if isinstance(arg, ast.arg)
                    }
                    inner_bound = set(body_bound_names(stmt.body)) | inner_params
                    for inner_name in live_in_names(stmt.body):
                        if inner_name not in inner_bound and inner_name not in da:
                            live_in.add(inner_name)
                case ast.ClassDef():
                    for dec in stmt.decorator_list:
                        _eval_expr(dec, da)
                    for base in stmt.bases:
                        _eval_expr(base, da)
                    for kw in stmt.keywords:
                        _eval_expr(kw.value, da)
                    da.add(stmt.name)
                case ast.Import(names=aliases):
                    for alias in aliases:
                        da.add(alias.asname or alias.name.split(".", 1)[0])
                case ast.ImportFrom(names=aliases):
                    for alias in aliases:
                        if alias.name != "*":
                            da.add(alias.asname or alias.name)
                case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
                    for child in ast.iter_child_nodes(stmt):
                        _eval_expr(child, da)
                    return True
                case _:
                    for child in ast.iter_child_nodes(stmt):
                        _eval_expr(child, da)
        return False

    _eval_block(body, set())
    return frozenset(live_in)


def is_enclosed_in_loop(
    function: FunctionNode, target_nodes: Sequence[ast.AST]
) -> bool:
    """True when any node in `target_nodes` executes inside a loop within `function`."""

    target_ids = {id(node) for node in target_nodes}
    if not target_ids:
        return False

    def _walk(node: ast.AST, in_loop: bool) -> bool:
        if id(node) in target_ids:
            return in_loop
        match node:
            case ast.FunctionDef() | ast.AsyncFunctionDef() | ast.ClassDef() | ast.Lambda():
                return False
            case ast.For() | ast.AsyncFor() | ast.While():
                if any(_walk(stmt, True) for stmt in node.body):
                    return True
                if any(_walk(stmt, in_loop) for stmt in node.orelse):
                    return True
                return False
        return any(_walk(child, in_loop) for child in ast.iter_child_nodes(node))

    return any(_walk(stmt, False) for stmt in function.body)


def names_referenced_outside(
    function: FunctionNode, excluded_nodes: Sequence[ast.AST]
) -> frozenset[str]:
    """Enclosing-scope `Load` references outside `excluded_nodes`, respecting inner scopes."""

    excluded_ids = {id(node) for node in excluded_nodes}
    referenced: set[str] = set()

    def walk(node: ast.AST, shadowed: frozenset[str]) -> None:
        if id(node) in excluded_ids:
            return
        match node:
            case ast.Name(id=name, ctx=ast.Load()):
                if name not in shadowed:
                    referenced.add(name)
                return
            case ast.Name():
                return
            case ast.ListComp(elt=elt, generators=generators) | ast.SetComp(
                elt=elt, generators=generators
            ) | ast.GeneratorExp(elt=elt, generators=generators):
                comp_shadow = shadowed
                for idx, gen in enumerate(generators):
                    walk(gen.iter, shadowed if idx == 0 else comp_shadow)
                    comp_shadow = comp_shadow | target_store_names(gen.target)
                    for cond in gen.ifs:
                        # Any name bound by `:=` before its own read in `cond` shadows
                        # outer bindings for `cond`'s trailing uses, later `ifs`, and `elt`.
                        walrus = walrus_bound_before_loads(cond)
                        walk(cond, comp_shadow | walrus)
                        comp_shadow = comp_shadow | walrus
                walk(elt, comp_shadow)
                return
            case ast.DictComp(key=key, value=value, generators=generators):
                comp_shadow = shadowed
                for idx, gen in enumerate(generators):
                    walk(gen.iter, shadowed if idx == 0 else comp_shadow)
                    comp_shadow = comp_shadow | target_store_names(gen.target)
                    for cond in gen.ifs:
                        walrus = walrus_bound_before_loads(cond)
                        walk(cond, comp_shadow | walrus)
                        comp_shadow = comp_shadow | walrus
                walk(key, comp_shadow)
                walk(value, comp_shadow)
                return
            case ast.Lambda(args=args, body=body):
                for expr in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
                    walk(expr, shadowed)
                param_names = frozenset(
                    arg.arg
                    for arg in (
                        *args.posonlyargs,
                        *args.args,
                        *args.kwonlyargs,
                        *variadic_parameters(args),
                    )
                )
                walk(body, shadowed | param_names)
                return
            case ast.FunctionDef(
                decorator_list=decorators, args=args, body=body
            ) | ast.AsyncFunctionDef(
                decorator_list=decorators, args=args, body=body
            ):
                for expr in (
                    *decorators,
                    *args.defaults,
                    *(d for d in args.kw_defaults if d is not None),
                    *declared_annotations(node),
                ):
                    walk(expr, shadowed)
                param_names = frozenset(
                    arg.arg
                    for arg in (
                        *args.posonlyargs,
                        *args.args,
                        *args.kwonlyargs,
                        *variadic_parameters(args),
                    )
                )
                nonlocals = frozenset(
                    name
                    for stmt in body
                    for inner in ast.walk(stmt)
                    if isinstance(inner, ast.Nonlocal)
                    for name in inner.names
                )
                inner_shadow = shadowed | param_names | (names_stored_in(body) - nonlocals)
                for stmt in body:
                    walk(stmt, inner_shadow)
                return
            case ast.ClassDef(
                decorator_list=decorators, bases=bases, keywords=keywords, body=body
            ):
                for item in (*decorators, *bases, *keywords):
                    walk(item, shadowed)
                inner_shadow = shadowed | names_stored_in(body)
                for stmt in body:
                    walk(stmt, inner_shadow)
                return
        for child in ast.iter_child_nodes(node):
            walk(child, shadowed)

    for stmt in function.body:
        walk(stmt, frozenset())
    return frozenset(referenced)


def escaping_local_stores(
    function: FunctionNode,
    replaced_nodes: Sequence[ast.AST],
    bodies: Sequence[tuple[ast.stmt, ...]],
) -> list[str]:
    """Variables assigned inside `bodies` that escape either after `replaced_nodes` or
    across iterations of an enclosing loop (loop-carried state)."""

    if not replaced_nodes:
        return []
    stored = names_stored_in(tuple(stmt for body in bodies for stmt in body))
    if not stored:
        return []
    used_outside = names_referenced_outside(function, replaced_nodes)
    escaping: set[str] = set(stored & used_outside)
    if is_enclosed_in_loop(function, replaced_nodes):
        all_live_in = frozenset().union(*(live_in_names(body) for body in bodies))
        escaping.update(stored & all_live_in)
    return sorted(escaping)


__all__ = (
    "FunctionNode",
    "body_bound_names",
    "escaping_local_stores",
    "is_enclosed_in_loop",
    "live_in_names",
    "names_loaded_in",
    "names_loaded_in_source",
    "names_referenced_outside",
    "names_stored_in",
    "pattern_bound_names",
    "target_binding_names",
    "target_store_names",
    "walk_comprehension_walrus_stores",
    "walrus_bound_before_loads",
)
