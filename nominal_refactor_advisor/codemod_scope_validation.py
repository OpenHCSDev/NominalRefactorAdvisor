"""Post-edit AST lexical-scope proof gate for codemod simulations.

Compares undefined names (`F821`), unbound-before-assignment locals (`F823`),
and read-after-`del` references in a rewritten module against its pre-edit
source so no codemod can write a newly broken scope to disk.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Sequence
from dataclasses import dataclass

_BUILTIN_AND_MODULE_NAMES: frozenset[str] = frozenset(builtins.__dict__) | frozenset(
    {
        "__annotations__",
        "__builtins__",
        "__cached__",
        "__class__",
        "__doc__",
        "__file__",
        "__loader__",
        "__name__",
        "__package__",
        "__spec__",
    }
)


class CodemodLexicalScopeError(ValueError):
    """Raised when a simulated codemod introduces a new lexical-scope error."""


@dataclass(frozen=True)
class LexicalScopeIssue:
    """One static lexical-scope issue in a Python module."""

    scope: str
    kind: str
    name: str
    line: int

    @property
    def identity(self) -> tuple[str, str, str]:
        return (self.scope, self.kind, self.name)


def _target_names(node: ast.AST) -> tuple[str, ...]:
    match node:
        case ast.Name(id=name):
            return (name,)
        case ast.Tuple(elts=elts) | ast.List(elts=elts):
            out: list[str] = []
            for elt in elts:
                out.extend(_target_names(elt))
            return tuple(out)
        case ast.Starred(value=inner):
            return _target_names(inner)
    return ()


def _pattern_names(pattern: ast.pattern) -> tuple[str, ...]:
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


def _param_names(args: ast.arguments) -> frozenset[str]:
    names: set[str] = set()
    for arg in (*args.posonlyargs, *args.args, *args.kwonlyargs):
        names.add(arg.arg)
    if args.vararg is not None:
        names.add(args.vararg.arg)
    if args.kwarg is not None:
        names.add(args.kwarg.arg)
    return frozenset(names)


def _type_param_names(node: ast.AST) -> frozenset[str]:
    type_params = getattr(node, "type_params", ())
    names: set[str] = set()
    for tp in type_params:
        tp_name = getattr(tp, "name", None)
        if isinstance(tp_name, str):
            names.add(tp_name)
    return frozenset(names)


def _is_type_checking_guard(test: ast.expr) -> bool:
    match test:
        case ast.Name(id="TYPE_CHECKING"):
            return True
        case ast.Attribute(attr="TYPE_CHECKING"):
            return True
    return False


def _has_future_annotations(module: ast.Module) -> bool:
    for stmt in module.body:
        match stmt:
            case ast.Expr(value=ast.Constant(value=str())):
                continue
            case ast.ImportFrom(module="__future__", names=aliases):
                if any(alias.name == "annotations" for alias in aliases):
                    return True
            case _:
                break
    return False


def _collect_scope_bindings(
    stmts: Sequence[ast.stmt],
    *,
    include_type_checking_only: bool = True,
) -> tuple[frozenset[str], frozenset[str], frozenset[str], bool]:
    """Return `(bound, globals_, nonlocals_, has_star_import)` for one block's own scope."""

    bound: set[str] = set()
    globals_: set[str] = set()
    nonlocals_: set[str] = set()
    has_star_import = False

    def _walk_expr(expr: ast.AST) -> None:
        match expr:
            case ast.NamedExpr(target=ast.Name(id=name), value=val):
                bound.add(name)
                _walk_expr(val)
                return
            case ast.Lambda() | ast.ListComp() | ast.SetComp() | ast.DictComp() | ast.GeneratorExp():
                # Walrus inside comprehension binds in the enclosing scope (PEP 572),
                # but skip lambda body.
                if isinstance(expr, ast.Lambda):
                    return
                for child in ast.iter_child_nodes(expr):
                    _walk_expr(child)
                return
        for child in ast.iter_child_nodes(expr):
            _walk_expr(child)

    def _walk_stmt(stmt: ast.stmt) -> None:
        nonlocal has_star_import
        match stmt:
            case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name) | ast.ClassDef(name=name):
                bound.add(name)
                return
            case ast.Import(names=aliases):
                for alias in aliases:
                    bound.add(alias.asname or alias.name.split(".", 1)[0])
                return
            case ast.ImportFrom(names=aliases):
                for alias in aliases:
                    if alias.name == "*":
                        has_star_import = True
                    else:
                        bound.add(alias.asname or alias.name)
                return
            case ast.Global(names=names):
                globals_.update(names)
                return
            case ast.Nonlocal(names=names):
                nonlocals_.update(names)
                return
            case ast.Assign(targets=targets, value=val):
                for target in targets:
                    bound.update(_target_names(target))
                _walk_expr(val)
                return
            case ast.AnnAssign(target=target, value=val):
                if val is not None:
                    bound.update(_target_names(target))
                    _walk_expr(val)
                elif isinstance(target, ast.Name):
                    # Bare annotation `x: T` in class/module scope declares the name;
                    # in function scope it does not bind a runtime value.
                    pass
                return
            case ast.AugAssign(target=target, value=val):
                bound.update(_target_names(target))
                _walk_expr(val)
                return
            case ast.Delete(targets=targets):
                for target in targets:
                    bound.update(_target_names(target))
                return
            case ast.TypeAlias(name=ast.Name(id=name)):
                bound.add(name)
                return
            case ast.If(test=test, body=body, orelse=orelse):
                _walk_expr(test)
                if include_type_checking_only or not _is_type_checking_guard(test):
                    for s in body:
                        _walk_stmt(s)
                for s in orelse:
                    _walk_stmt(s)
                return
            case ast.For(target=target, iter=it, body=body, orelse=orelse) | ast.AsyncFor(
                target=target, iter=it, body=body, orelse=orelse
            ):
                bound.update(_target_names(target))
                _walk_expr(it)
                for s in (*body, *orelse):
                    _walk_stmt(s)
                return
            case ast.While(test=test, body=body, orelse=orelse):
                _walk_expr(test)
                for s in (*body, *orelse):
                    _walk_stmt(s)
                return
            case ast.With(items=items, body=body) | ast.AsyncWith(items=items, body=body):
                for item in items:
                    _walk_expr(item.context_expr)
                    if item.optional_vars is not None:
                        bound.update(_target_names(item.optional_vars))
                for s in body:
                    _walk_stmt(s)
                return
            case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(
                body=body, handlers=handlers, orelse=orelse, finalbody=finalbody
            ):
                for s in (*body, *orelse, *finalbody):
                    _walk_stmt(s)
                for handler in handlers:
                    if handler.type is not None:
                        _walk_expr(handler.type)
                    if handler.name:
                        bound.add(handler.name)
                    for s in handler.body:
                        _walk_stmt(s)
                return
            case ast.Match(subject=subject, cases=cases):
                _walk_expr(subject)
                for case in cases:
                    bound.update(_pattern_names(case.pattern))
                    if case.guard is not None:
                        _walk_expr(case.guard)
                    for s in case.body:
                        _walk_stmt(s)
                return
            case _:
                for child in ast.iter_child_nodes(stmt):
                    _walk_expr(child)

    for stmt in stmts:
        _walk_stmt(stmt)
    return frozenset(bound), frozenset(globals_), frozenset(nonlocals_), has_star_import


def _branch_always_exits(stmts: Sequence[ast.stmt]) -> bool:
    if not stmts:
        return False
    match stmts[-1]:
        case ast.Return() | ast.Raise() | ast.Break() | ast.Continue():
            return True
    return False


def collect_lexical_scope_issues(tree: ast.Module) -> tuple[LexicalScopeIssue, ...]:
    """Collect undefined-name, unbound-local, and read-after-del issues in `tree`."""

    future_annotations = _has_future_annotations(tree)
    all_mod_bound, _, _, has_star_import = _collect_scope_bindings(
        tree.body, include_type_checking_only=True
    )
    runtime_mod_bound, _, _, _ = _collect_scope_bindings(
        tree.body, include_type_checking_only=False
    )
    # Include bare top-level annotated declarations (`x: int`) as module names.
    bare_mod_ann = frozenset(
        stmt.target.id
        for stmt in tree.body
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
    )
    module_runtime_globals = runtime_mod_bound | bare_mod_ann | _BUILTIN_AND_MODULE_NAMES
    module_annotation_globals = all_mod_bound | bare_mod_ann | _BUILTIN_AND_MODULE_NAMES
    issues: list[LexicalScopeIssue] = []

    def _check_expr(
        expr: ast.AST,
        *,
        scope_name: str,
        enclosing_runtime: frozenset[str],
        enclosing_ann: frozenset[str],
        local_vars: frozenset[str],
        definitely_assigned: set[str],
        deleted_vars: set[str],
        in_annotation: bool,
        check_undefined: bool,
    ) -> None:
        match expr:
            case ast.Name(id=name, ctx=ast.Load()):
                if name in local_vars:
                    if name in deleted_vars:
                        issues.append(
                            LexicalScopeIssue(
                                scope=scope_name,
                                kind="read_after_delete",
                                name=name,
                                line=expr.lineno,
                            )
                        )
                    elif name not in definitely_assigned:
                        issues.append(
                            LexicalScopeIssue(
                                scope=scope_name,
                                kind="unbound_local",
                                name=name,
                                line=expr.lineno,
                            )
                        )
                    return
                if not check_undefined:
                    return
                allowed = enclosing_ann if in_annotation else enclosing_runtime
                if name not in allowed and name not in definitely_assigned:
                    issues.append(
                        LexicalScopeIssue(
                            scope=scope_name,
                            kind="undefined_name",
                            name=name,
                            line=expr.lineno,
                        )
                    )
                return
            case ast.Name():
                return
            case ast.NamedExpr(target=ast.Name(id=name), value=val):
                _check_expr(
                    val,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime,
                    enclosing_ann=enclosing_ann,
                    local_vars=local_vars,
                    definitely_assigned=definitely_assigned,
                    deleted_vars=deleted_vars,
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                definitely_assigned.add(name)
                deleted_vars.discard(name)
                return
            case ast.Lambda(args=args, body=body):
                for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
                    _check_expr(
                        default,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=in_annotation,
                        check_undefined=check_undefined,
                    )
                pnames = _param_names(args)
                _check_expr(
                    body,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime | local_vars | pnames,
                    enclosing_ann=enclosing_ann | local_vars | pnames,
                    local_vars=frozenset(),
                    definitely_assigned=set(),
                    deleted_vars=set(),
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                return
            case ast.ListComp(elt=elt, generators=gens) | ast.SetComp(
                elt=elt, generators=gens
            ) | ast.GeneratorExp(elt=elt, generators=gens):
                comp_bound: set[str] = set()
                for idx, gen in enumerate(gens):
                    if idx == 0:
                        _check_expr(
                            gen.iter,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=in_annotation,
                            check_undefined=check_undefined,
                        )
                    else:
                        _check_expr(
                            gen.iter,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime | comp_bound,
                            enclosing_ann=enclosing_ann | comp_bound,
                            local_vars=local_vars - comp_bound,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=in_annotation,
                            check_undefined=check_undefined,
                        )
                    comp_bound.update(_target_names(gen.target))
                    for cond in gen.ifs:
                        _check_expr(
                            cond,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime | comp_bound,
                            enclosing_ann=enclosing_ann | comp_bound,
                            local_vars=local_vars - comp_bound,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=in_annotation,
                            check_undefined=check_undefined,
                        )
                _check_expr(
                    elt,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime | comp_bound,
                    enclosing_ann=enclosing_ann | comp_bound,
                    local_vars=local_vars - comp_bound,
                    definitely_assigned=definitely_assigned,
                    deleted_vars=deleted_vars,
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                return
            case ast.DictComp(key=key, value=val, generators=gens):
                comp_bound = set()
                for idx, gen in enumerate(gens):
                    _check_expr(
                        gen.iter,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime if idx == 0 else enclosing_runtime | comp_bound,
                        enclosing_ann=enclosing_ann if idx == 0 else enclosing_ann | comp_bound,
                        local_vars=local_vars if idx == 0 else local_vars - comp_bound,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=in_annotation,
                        check_undefined=check_undefined,
                    )
                    comp_bound.update(_target_names(gen.target))
                    for cond in gen.ifs:
                        _check_expr(
                            cond,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime | comp_bound,
                            enclosing_ann=enclosing_ann | comp_bound,
                            local_vars=local_vars - comp_bound,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=in_annotation,
                            check_undefined=check_undefined,
                        )
                for part in (key, val):
                    _check_expr(
                        part,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime | comp_bound,
                        enclosing_ann=enclosing_ann | comp_bound,
                        local_vars=local_vars - comp_bound,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=in_annotation,
                        check_undefined=check_undefined,
                    )
                return
            case ast.Attribute(value=val):
                _check_expr(
                    val,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime,
                    enclosing_ann=enclosing_ann,
                    local_vars=local_vars,
                    definitely_assigned=definitely_assigned,
                    deleted_vars=deleted_vars,
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                return
            case ast.Subscript(value=val, slice=sl):
                _check_expr(
                    val,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime,
                    enclosing_ann=enclosing_ann,
                    local_vars=local_vars,
                    definitely_assigned=definitely_assigned,
                    deleted_vars=deleted_vars,
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                _check_expr(
                    sl,
                    scope_name=scope_name,
                    enclosing_runtime=enclosing_runtime,
                    enclosing_ann=enclosing_ann,
                    local_vars=local_vars,
                    definitely_assigned=definitely_assigned,
                    deleted_vars=deleted_vars,
                    in_annotation=in_annotation,
                    check_undefined=check_undefined,
                )
                return
        for child in ast.iter_child_nodes(expr):
            _check_expr(
                child,
                scope_name=scope_name,
                enclosing_runtime=enclosing_runtime,
                enclosing_ann=enclosing_ann,
                local_vars=local_vars,
                definitely_assigned=definitely_assigned,
                deleted_vars=deleted_vars,
                in_annotation=in_annotation,
                check_undefined=check_undefined,
            )

    def _check_block(
        stmts: Sequence[ast.stmt],
        *,
        scope_name: str,
        enclosing_runtime: frozenset[str],
        enclosing_ann: frozenset[str],
        local_vars: frozenset[str],
        definitely_assigned: set[str],
        deleted_vars: set[str],
        check_undefined: bool,
    ) -> None:
        for stmt in stmts:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    _check_function(
                        stmt,
                        prefix=scope_name,
                        enclosing_runtime=enclosing_runtime | local_vars,
                        enclosing_ann=enclosing_ann | local_vars,
                        check_undefined=check_undefined,
                    )
                    definitely_assigned.add(stmt.name)
                    deleted_vars.discard(stmt.name)
                case ast.ClassDef():
                    _check_class(
                        stmt,
                        prefix=scope_name,
                        enclosing_runtime=enclosing_runtime | local_vars,
                        enclosing_ann=enclosing_ann | local_vars,
                        check_undefined=check_undefined,
                    )
                    definitely_assigned.add(stmt.name)
                    deleted_vars.discard(stmt.name)
                case ast.Import(names=aliases):
                    for alias in aliases:
                        bound_name = alias.asname or alias.name.split(".", 1)[0]
                        definitely_assigned.add(bound_name)
                        deleted_vars.discard(bound_name)
                case ast.ImportFrom(names=aliases):
                    for alias in aliases:
                        if alias.name != "*":
                            bound_name = alias.asname or alias.name
                            definitely_assigned.add(bound_name)
                            deleted_vars.discard(bound_name)
                case ast.Global() | ast.Nonlocal() | ast.Pass() | ast.Break() | ast.Continue():
                    continue
                case ast.Assign(targets=targets, value=val):
                    _check_expr(
                        val,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    for target in targets:
                        # Check attribute/subscript target bases (e.g., obj.x = 1, arr[i] = 1).
                        if not isinstance(target, ast.Name):
                            _check_expr(
                                target,
                                scope_name=scope_name,
                                enclosing_runtime=enclosing_runtime,
                                enclosing_ann=enclosing_ann,
                                local_vars=local_vars,
                                definitely_assigned=definitely_assigned,
                                deleted_vars=deleted_vars,
                                in_annotation=False,
                                check_undefined=check_undefined,
                            )
                        for name in _target_names(target):
                            definitely_assigned.add(name)
                            deleted_vars.discard(name)
                case ast.AnnAssign(target=target, annotation=ann, value=val):
                    if not future_annotations:
                        _check_expr(
                            ann,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=True,
                            check_undefined=check_undefined,
                        )
                    if val is not None:
                        _check_expr(
                            val,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )
                        if not isinstance(target, ast.Name):
                            _check_expr(
                                target,
                                scope_name=scope_name,
                                enclosing_runtime=enclosing_runtime,
                                enclosing_ann=enclosing_ann,
                                local_vars=local_vars,
                                definitely_assigned=definitely_assigned,
                                deleted_vars=deleted_vars,
                                in_annotation=False,
                                check_undefined=check_undefined,
                            )
                        for name in _target_names(target):
                            definitely_assigned.add(name)
                            deleted_vars.discard(name)
                case ast.AugAssign(target=target, value=val):
                    if isinstance(target, ast.Name):
                        _check_expr(
                            ast.copy_location(ast.Name(id=target.id, ctx=ast.Load()), target),
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )
                    else:
                        _check_expr(
                            target,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )
                    _check_expr(
                        val,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    for name in _target_names(target):
                        definitely_assigned.add(name)
                        deleted_vars.discard(name)
                case ast.Delete(targets=targets):
                    for target in targets:
                        if isinstance(target, ast.Name):
                            if target.id in local_vars:
                                deleted_vars.add(target.id)
                                definitely_assigned.discard(target.id)
                        else:
                            _check_expr(
                                target,
                                scope_name=scope_name,
                                enclosing_runtime=enclosing_runtime,
                                enclosing_ann=enclosing_ann,
                                local_vars=local_vars,
                                definitely_assigned=definitely_assigned,
                                deleted_vars=deleted_vars,
                                in_annotation=False,
                                check_undefined=check_undefined,
                            )
                case ast.If(test=test, body=body, orelse=orelse):
                    _check_expr(
                        test,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    if _is_type_checking_guard(test):
                        continue
                    da_then = set(definitely_assigned)
                    del_then = set(deleted_vars)
                    _check_block(
                        body,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=da_then,
                        deleted_vars=del_then,
                        check_undefined=check_undefined,
                    )
                    da_else = set(definitely_assigned)
                    del_else = set(deleted_vars)
                    _check_block(
                        orelse,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=da_else,
                        deleted_vars=del_else,
                        check_undefined=check_undefined,
                    )
                    then_exits = _branch_always_exits(body)
                    else_exits = _branch_always_exits(orelse)
                    if then_exits and not else_exits:
                        definitely_assigned.clear()
                        definitely_assigned.update(da_else)
                        deleted_vars.clear()
                        deleted_vars.update(del_else)
                    elif else_exits and not then_exits:
                        definitely_assigned.clear()
                        definitely_assigned.update(da_then)
                        deleted_vars.clear()
                        deleted_vars.update(del_then)
                    elif not then_exits and not else_exits:
                        # A variable assigned on EITHER branch may be read conditionally
                        # after the `if` (e.g. guarded by matching boolean flags); avoid
                        # false positives by taking union for `definitely_assigned` and
                        # intersection for `deleted_vars`.
                        definitely_assigned.update(da_then | da_else)
                        deleted_vars.intersection_update(del_then & del_else)
                case ast.For(target=target, iter=it, body=body, orelse=orelse) | ast.AsyncFor(
                    target=target, iter=it, body=body, orelse=orelse
                ):
                    _check_expr(
                        it,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    da_loop = set(definitely_assigned) | set(_target_names(target))
                    del_loop = set(deleted_vars) - set(_target_names(target))
                    _check_block(
                        body,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=da_loop,
                        deleted_vars=del_loop,
                        check_undefined=check_undefined,
                    )
                    definitely_assigned.update(da_loop)
                    deleted_vars.intersection_update(del_loop)
                    if orelse:
                        _check_block(
                            orelse,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            check_undefined=check_undefined,
                        )
                        if _branch_always_exits(orelse):
                            loop_bound, _, _, _ = _collect_scope_bindings(body)
                            definitely_assigned.update(loop_bound)
                            deleted_vars.difference_update(loop_bound)
                case ast.While(test=test, body=body, orelse=orelse):
                    _check_expr(
                        test,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    da_loop = set(definitely_assigned)
                    del_loop = set(deleted_vars)
                    _check_block(
                        body,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=da_loop,
                        deleted_vars=del_loop,
                        check_undefined=check_undefined,
                    )
                    definitely_assigned.update(da_loop)
                    deleted_vars.intersection_update(del_loop)
                    if orelse:
                        _check_block(
                            orelse,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            check_undefined=check_undefined,
                        )
                        if _branch_always_exits(orelse):
                            loop_bound, _, _, _ = _collect_scope_bindings(body)
                            definitely_assigned.update(loop_bound)
                            deleted_vars.difference_update(loop_bound)
                case ast.With(items=items, body=body) | ast.AsyncWith(items=items, body=body):
                    for item in items:
                        _check_expr(
                            item.context_expr,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )
                        if item.optional_vars is not None:
                            for name in _target_names(item.optional_vars):
                                definitely_assigned.add(name)
                                deleted_vars.discard(name)
                    _check_block(
                        body,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        check_undefined=check_undefined,
                    )
                case ast.Try(body=body, handlers=handlers, orelse=orelse, finalbody=finalbody) | ast.TryStar(
                    body=body, handlers=handlers, orelse=orelse, finalbody=finalbody
                ):
                    da_try = set(definitely_assigned)
                    del_try = set(deleted_vars)
                    _check_block(
                        body,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=da_try,
                        deleted_vars=del_try,
                        check_undefined=check_undefined,
                    )
                    da_after = set(da_try)
                    for handler in handlers:
                        if handler.type is not None:
                            _check_expr(
                                handler.type,
                                scope_name=scope_name,
                                enclosing_runtime=enclosing_runtime,
                                enclosing_ann=enclosing_ann,
                                local_vars=local_vars,
                                definitely_assigned=da_try,
                                deleted_vars=del_try,
                                in_annotation=False,
                                check_undefined=check_undefined,
                            )
                        da_h = set(da_try)
                        del_h = set(del_try)
                        if handler.name:
                            da_h.add(handler.name)
                            del_h.discard(handler.name)
                        _check_block(
                            handler.body,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=da_h,
                            deleted_vars=del_h,
                            check_undefined=check_undefined,
                        )
                        da_after.update(da_h)
                    if orelse:
                        _check_block(
                            orelse,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=da_try,
                            deleted_vars=del_try,
                            check_undefined=check_undefined,
                        )
                        da_after.update(da_try)
                    definitely_assigned.update(da_after)
                    if finalbody:
                        _check_block(
                            finalbody,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            check_undefined=check_undefined,
                        )
                case ast.Match(subject=subject, cases=cases):
                    _check_expr(
                        subject,
                        scope_name=scope_name,
                        enclosing_runtime=enclosing_runtime,
                        enclosing_ann=enclosing_ann,
                        local_vars=local_vars,
                        definitely_assigned=definitely_assigned,
                        deleted_vars=deleted_vars,
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                    da_union = set(definitely_assigned)
                    for case in cases:
                        pat_names = set(_pattern_names(case.pattern))
                        da_c = set(definitely_assigned) | pat_names
                        del_c = set(deleted_vars) - pat_names
                        if case.guard is not None:
                            _check_expr(
                                case.guard,
                                scope_name=scope_name,
                                enclosing_runtime=enclosing_runtime,
                                enclosing_ann=enclosing_ann,
                                local_vars=local_vars,
                                definitely_assigned=da_c,
                                deleted_vars=del_c,
                                in_annotation=False,
                                check_undefined=check_undefined,
                            )
                        _check_block(
                            case.body,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=da_c,
                            deleted_vars=del_c,
                            check_undefined=check_undefined,
                        )
                        da_union.update(da_c)
                    definitely_assigned.update(da_union)
                case _:
                    for child in ast.iter_child_nodes(stmt):
                        _check_expr(
                            child,
                            scope_name=scope_name,
                            enclosing_runtime=enclosing_runtime,
                            enclosing_ann=enclosing_ann,
                            local_vars=local_vars,
                            definitely_assigned=definitely_assigned,
                            deleted_vars=deleted_vars,
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )

    def _check_function(
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        *,
        prefix: str,
        enclosing_runtime: frozenset[str],
        enclosing_ann: frozenset[str],
        check_undefined: bool,
        header_runtime: frozenset[str] | None = None,
        header_ann: frozenset[str] | None = None,
    ) -> None:
        fn_scope = f"{prefix}.{fn.name}" if prefix else fn.name
        tparams = _type_param_names(fn)
        h_runtime = (enclosing_runtime if header_runtime is None else header_runtime) | tparams
        h_ann = (enclosing_ann if header_ann is None else header_ann) | tparams
        for dec in fn.decorator_list:
            _check_expr(
                dec,
                scope_name=fn_scope,
                enclosing_runtime=h_runtime,
                enclosing_ann=h_ann,
                local_vars=frozenset(),
                definitely_assigned=set(),
                deleted_vars=set(),
                in_annotation=False,
                check_undefined=check_undefined,
            )
        for default in (
            *fn.args.defaults,
            *(d for d in fn.args.kw_defaults if d is not None),
        ):
            _check_expr(
                default,
                scope_name=fn_scope,
                enclosing_runtime=h_runtime,
                enclosing_ann=h_ann,
                local_vars=frozenset(),
                definitely_assigned=set(),
                deleted_vars=set(),
                in_annotation=False,
                check_undefined=check_undefined,
            )
        for arg in (
            *fn.args.posonlyargs,
            *fn.args.args,
            *fn.args.kwonlyargs,
            *((fn.args.vararg,) if fn.args.vararg is not None else ()),
            *((fn.args.kwarg,) if fn.args.kwarg is not None else ()),
        ):
            if arg.annotation is not None:
                _check_expr(
                    arg.annotation,
                    scope_name=fn_scope,
                    enclosing_runtime=h_runtime,
                    enclosing_ann=h_ann,
                    local_vars=frozenset(),
                    definitely_assigned=set(),
                    deleted_vars=set(),
                    in_annotation=future_annotations,
                    check_undefined=check_undefined,
                )
        if fn.returns is not None:
            _check_expr(
                fn.returns,
                scope_name=fn_scope,
                enclosing_runtime=h_runtime,
                enclosing_ann=h_ann,
                local_vars=frozenset(),
                definitely_assigned=set(),
                deleted_vars=set(),
                in_annotation=future_annotations,
                check_undefined=check_undefined,
            )
        pnames = _param_names(fn.args)
        bound, globals_, nonlocals_, _ = _collect_scope_bindings(
            fn.body, include_type_checking_only=True
        )
        local_vars = (pnames | bound) - globals_ - nonlocals_
        definitely_assigned = set(pnames)
        deleted_vars: set[str] = set()
        _check_block(
            fn.body,
            scope_name=fn_scope,
            enclosing_runtime=enclosing_runtime | tparams,
            enclosing_ann=enclosing_ann | tparams,
            local_vars=local_vars,
            definitely_assigned=definitely_assigned,
            deleted_vars=deleted_vars,
            check_undefined=check_undefined,
        )

    def _check_class(
        cls_node: ast.ClassDef,
        *,
        prefix: str,
        enclosing_runtime: frozenset[str],
        enclosing_ann: frozenset[str],
        check_undefined: bool,
    ) -> None:
        cls_scope = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
        tparams = _type_param_names(cls_node)
        for expr in (*cls_node.decorator_list, *cls_node.bases, *(kw.value for kw in cls_node.keywords)):
            _check_expr(
                expr,
                scope_name=cls_scope,
                enclosing_runtime=enclosing_runtime,
                enclosing_ann=enclosing_ann,
                local_vars=frozenset(),
                definitely_assigned=set(),
                deleted_vars=set(),
                in_annotation=False,
                check_undefined=check_undefined,
            )
        class_bound, _, _, _ = _collect_scope_bindings(
            cls_node.body, include_type_checking_only=True
        )
        bare_class_ann = frozenset(
            stmt.target.id
            for stmt in cls_node.body
            if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name)
        )
        class_locals = class_bound | bare_class_ann
        for stmt in cls_node.body:
            match stmt:
                case ast.FunctionDef() | ast.AsyncFunctionDef():
                    # Class body names are visible to method decorators/defaults/annotations,
                    # NOT to method bodies.
                    _check_function(
                        stmt,
                        prefix=cls_scope,
                        enclosing_runtime=enclosing_runtime | tparams,
                        enclosing_ann=enclosing_ann | tparams,
                        check_undefined=check_undefined,
                        header_runtime=enclosing_runtime | class_locals | tparams,
                        header_ann=(
                            enclosing_ann
                            | class_locals
                            | tparams
                            | frozenset((cls_node.name,))
                        ),
                    )
                case ast.ClassDef():
                    _check_class(
                        stmt,
                        prefix=cls_scope,
                        enclosing_runtime=enclosing_runtime | tparams,
                        enclosing_ann=enclosing_ann | tparams,
                        check_undefined=check_undefined,
                    )
                case ast.Assign(value=val):
                    _check_expr(
                        val,
                        scope_name=cls_scope,
                        enclosing_runtime=enclosing_runtime | class_locals | tparams,
                        enclosing_ann=enclosing_ann | class_locals | tparams,
                        local_vars=frozenset(),
                        definitely_assigned=set(),
                        deleted_vars=set(),
                        in_annotation=False,
                        check_undefined=check_undefined,
                    )
                case ast.AnnAssign(annotation=ann, value=val):
                    _check_expr(
                        ann,
                        scope_name=cls_scope,
                        enclosing_runtime=enclosing_runtime | class_locals | tparams,
                        enclosing_ann=(
                            enclosing_ann
                            | class_locals
                            | tparams
                            | frozenset((cls_node.name,))
                        ),
                        local_vars=frozenset(),
                        definitely_assigned=set(),
                        deleted_vars=set(),
                        in_annotation=future_annotations,
                        check_undefined=check_undefined,
                    )
                    if val is not None:
                        _check_expr(
                            val,
                            scope_name=cls_scope,
                            enclosing_runtime=enclosing_runtime | class_locals | tparams,
                            enclosing_ann=enclosing_ann | class_locals | tparams,
                            local_vars=frozenset(),
                            definitely_assigned=set(),
                            deleted_vars=set(),
                            in_annotation=False,
                            check_undefined=check_undefined,
                        )

    check_undefined = not has_star_import
    for stmt in tree.body:
        match stmt:
            case ast.FunctionDef() | ast.AsyncFunctionDef():
                _check_function(
                    stmt,
                    prefix="",
                    enclosing_runtime=module_runtime_globals,
                    enclosing_ann=module_annotation_globals,
                    check_undefined=check_undefined,
                )
            case ast.ClassDef():
                _check_class(
                    stmt,
                    prefix="",
                    enclosing_runtime=module_runtime_globals,
                    enclosing_ann=module_annotation_globals,
                    check_undefined=check_undefined,
                )
            case ast.If(test=test) if _is_type_checking_guard(test):
                continue
            case _:
                _check_block(
                    (stmt,),
                    scope_name="<module>",
                    enclosing_runtime=module_runtime_globals,
                    enclosing_ann=module_annotation_globals,
                    local_vars=frozenset(),
                    definitely_assigned=set(),
                    deleted_vars=set(),
                    check_undefined=check_undefined,
                )
    return tuple(issues)


def validate_rewritten_lexical_scopes(
    before_source: str,
    after_source: str,
    file_path: str,
) -> None:
    """Refuse any rewrite that introduces new undefined/unbound-local/read-after-del names."""

    after_tree = ast.parse(after_source, filename=file_path)
    after_issues = collect_lexical_scope_issues(after_tree)
    if not after_issues:
        return
    if before_source:
        try:
            before_tree = ast.parse(before_source, filename=file_path)
        except SyntaxError:
            before_identities: frozenset[tuple[str, str, str]] = frozenset()
        else:
            before_identities = frozenset(
                issue.identity for issue in collect_lexical_scope_issues(before_tree)
            )
    else:
        before_identities = frozenset()
    new_issues = tuple(
        issue for issue in after_issues if issue.identity not in before_identities
    )
    if not new_issues:
        return
    details = "; ".join(
        f"{file_path}:{issue.line} in `{issue.scope}`: {issue.kind} `{issue.name}`"
        for issue in new_issues[:6]
    )
    extra = f" (+{len(new_issues) - 6} more)" if len(new_issues) > 6 else ""
    raise CodemodLexicalScopeError(
        f"rewritten module introduces {len(new_issues)} lexical-scope error(s): {details}{extra}"
    )
