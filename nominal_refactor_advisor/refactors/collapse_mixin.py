"""Collapse a single-consumer mixin back into its sole concrete owner class.

Proves from the repository class index that the target mixin has exact count == 1 concrete
subclass, folds every non-overridden member of the mixin directly into the sole concrete
owner's body, removes the mixin from the owner's base list (preserving any non-trivial bases
inherited through the mixin), and deletes the now-dead single-consumer mixin class.
Never replaces a mixin with a 1-caller pass-through facade.
"""

from __future__ import annotations

import ast
import builtins
import re
from pathlib import Path
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.restated_bases import (
    ClassHeaderSpanSourceAuthority,
    obsolete_import_edits,
)

_TRIVIAL_BASES = frozenset({"object", "ABC"})


def _base_simple_name(base: ast.expr) -> str:
    current: ast.expr = base
    if isinstance(current, ast.Subscript):
        current = current.value
    if isinstance(current, ast.Name):
        return current.id
    if isinstance(current, ast.Attribute):
        return current.attr
    return ""


def _declared_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        name = _statement_name(stmt)
        if name:
            names.add(name)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return frozenset(names)


def _is_string_expr_stmt(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr):
        return False
    val = stmt.value
    return isinstance(val, ast.Constant) and isinstance(val.value, str)


def _is_docstring_or_pass(stmt: ast.stmt, index: int) -> bool:
    return isinstance(stmt, ast.Pass) or (index == 0 and _is_string_expr_stmt(stmt))


def _single_assign_target_name(stmt: ast.Assign) -> str:
    if len(stmt.targets) != 1:
        return ""
    target = stmt.targets[0]
    return target.id if isinstance(target, ast.Name) else ""


def _statement_name(stmt: ast.stmt) -> str:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return stmt.name
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return stmt.target.id
    if isinstance(stmt, ast.Assign):
        return _single_assign_target_name(stmt)
    return ""


def _reindent_lines(lines: list[str], target_indent: str) -> list[str]:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return []
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    result: list[str] = []
    for line in lines:
        if line.strip():
            body = line[min_indent:]
            result.append(body if body.endswith("\n") else f"{body}\n")
        else:
            result.append("\n")
    return [f"{target_indent}{line}" if line.strip() else "\n" for line in result]


def _extract_mixin_member_lines(
    mixin_node: ast.ClassDef,
    mixin_source: str,
    owner_member_names: frozenset[str],
    owner_indent: str,
) -> list[str]:
    src_lines = mixin_source.splitlines(keepends=True)
    blocks: list[list[str]] = []
    for idx, stmt in enumerate(mixin_node.body):
        if _is_docstring_or_pass(stmt, idx):
            continue
        name = _statement_name(stmt)
        if name and name in owner_member_names:
            continue
        start_line = stmt.lineno
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and stmt.decorator_list:
            start_line = min(start_line, stmt.decorator_list[0].lineno)
        end_line = stmt.end_lineno or stmt.lineno
        reindented = _reindent_lines(src_lines[start_line - 1 : end_line], owner_indent)
        if reindented:
            blocks.append(reindented)
    result: list[str] = []
    for block_idx, block in enumerate(blocks):
        if block_idx > 0:
            result.append("\n")
        result.extend(block)
    return result


def _class_line_bounds(node: ast.ClassDef) -> tuple[int, int]:
    start_line = node.lineno
    if node.decorator_list:
        start_line = min(start_line, node.decorator_list[0].lineno)
    end_line = node.end_lineno or node.lineno
    return start_line, end_line


def _has_external_mixin_references(
    snapshot: CodemodSourceSnapshot,
    mixin_file_path: str,
    mixin_name: str,
    owner_file_path: str,
    owner_node: ast.ClassDef,
) -> bool:
    """True when `mixin_name` is referenced outside its definition, owner base list, or owner import."""
    for parsed in snapshot.parsed_modules:
        if mixin_name not in parsed.source:
            continue
        file_path = parsed.file_path
        tree = parsed.module
        if not isinstance(tree, ast.Module):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if file_path == mixin_file_path and node.name == mixin_name:
                    continue
            if isinstance(node, ast.ImportFrom):
                if file_path == owner_file_path:
                    continue
                if any(alias.name == mixin_name or alias.asname == mixin_name for alias in node.names):
                    return True
                continue
            if isinstance(node, ast.Name) and node.id == mixin_name:
                if file_path == owner_file_path and any(
                    node is base or any(child is node for child in ast.walk(base))
                    for base in owner_node.bases
                ):
                    continue
                return True
            if isinstance(node, ast.Attribute) and node.attr == mixin_name:
                if file_path == owner_file_path and any(
                    node is base or any(child is node for child in ast.walk(base))
                    for base in owner_node.bases
                ):
                    continue
                return True
            if isinstance(node, ast.Constant) and node.value == mixin_name:
                return True
    return False


def _has_annassign_fields(node: ast.ClassDef) -> bool:
    return any(isinstance(stmt, ast.AnnAssign) for stmt in node.body)



_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset(
    {"self", "cls", "__name__", "__file__", "__doc__", "__all__", "__annotations__"}
)


def _is_dataclass_decorated(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name) and dec.id == "dataclass":
            return True
        if isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
            return True
        if isinstance(dec, ast.Call):
            fn = dec.func
            if isinstance(fn, ast.Name) and fn.id == "dataclass":
                return True
            if isinstance(fn, ast.Attribute) and fn.attr == "dataclass":
                return True
    return False


def _is_classvar_annotation(ann: ast.expr) -> bool:
    if isinstance(ann, ast.Name):
        return ann.id == "ClassVar"
    if isinstance(ann, ast.Attribute):
        return ann.attr == "ClassVar"
    if isinstance(ann, ast.Subscript):
        return _is_classvar_annotation(ann.value)
    return False


def _has_instance_annassign_fields(node: ast.ClassDef) -> bool:
    return any(
        isinstance(stmt, ast.AnnAssign)
        and isinstance(stmt.target, ast.Name)
        and not _is_classvar_annotation(stmt.annotation)
        for stmt in node.body
    )


def _is_type_checking_guard(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.If):
        return False
    test = stmt.test
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    return isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"


def _module_name_for_file(file_path: str, snapshot: CodemodSourceSnapshot) -> str | None:
    fp = Path(file_path).resolve()
    parts: list[str] = []
    if fp.stem != "__init__":
        parts.append(fp.stem)
    cur = fp.parent
    while (cur / "__init__.py").is_file():
        parts.append(cur.name)
        cur = cur.parent
    if not parts:
        return None
    return ".".join(reversed(parts))


def _collect_module_bindings(
    tree: ast.Module,
) -> tuple[dict[str, str], dict[str, str], set[str], set[str]]:
    runtime_imports: dict[str, str] = {}
    tc_imports: dict[str, str] = {}
    local_defs: set[str] = set()
    imported_modules: set[str] = set()

    def _record_import(stmt: ast.Import | ast.ImportFrom, target: dict[str, str]) -> None:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                stmt_src = (
                    f"import {alias.name} as {alias.asname}"
                    if alias.asname
                    else f"import {alias.name}"
                )
                target[bound] = stmt_src
                imported_modules.add(alias.name)
        else:
            mod = "." * stmt.level + (stmt.module or "")
            if stmt.module:
                imported_modules.add(stmt.module)
            for alias in stmt.names:
                if alias.name == "*":
                    continue
                bound = alias.asname or alias.name
                if alias.asname:
                    target[bound] = f"from {mod} import {alias.name} as {alias.asname}"
                else:
                    target[bound] = f"from {mod} import {alias.name}"

    for stmt in tree.body:
        if isinstance(stmt, ast.Import | ast.ImportFrom):
            _record_import(stmt, runtime_imports)
        elif _is_type_checking_guard(stmt) and isinstance(stmt, ast.If):
            for sub in stmt.body:
                if isinstance(sub, ast.Import | ast.ImportFrom):
                    _record_import(sub, tc_imports)
        elif isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            local_defs.add(stmt.name)
        elif isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    local_defs.add(tgt.id)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            local_defs.add(stmt.target.id)
    return runtime_imports, tc_imports, local_defs, imported_modules


def _collect_expr_loads(node: ast.AST, bound: set[str], free: set[str]) -> None:
    comp_bound: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.comprehension):
            for n in ast.walk(sub.target):
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                    comp_bound.add(n.id)
        elif isinstance(sub, ast.Lambda):
            for a in (*sub.args.posonlyargs, *sub.args.args, *sub.args.kwonlyargs):
                comp_bound.add(a.arg)
        elif isinstance(sub, ast.NamedExpr):
            comp_bound.add(sub.target.id)
    effective_bound = bound | comp_bound
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in effective_bound:
                free.add(sub.id)


def _collect_free_names_in_class(node: ast.ClassDef) -> set[str]:
    locally_defined: set[str] = {node.name}
    for stmt in node.body:
        name = _statement_name(stmt)
        if name:
            locally_defined.add(name)
    free: set[str] = set()
    for base in node.bases:
        for sub in ast.walk(base):
            if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                free.add(sub.id)

    def _collect_block_bindings(stmts: list[ast.stmt], out: set[str]) -> None:
        stack: list[ast.AST] = list(stmts)
        while stack:
            cur = stack.pop()
            if isinstance(cur, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                out.add(cur.name)
                continue
            if isinstance(cur, ast.Lambda | ast.ListComp | ast.SetComp | ast.DictComp | ast.GeneratorExp):
                continue
            if isinstance(cur, ast.Import):
                for al in cur.names:
                    out.add(al.asname or al.name.split(".")[0])
                continue
            if isinstance(cur, ast.ImportFrom):
                for al in cur.names:
                    out.add(al.asname or al.name)
                continue
            if isinstance(cur, ast.Name) and isinstance(cur.ctx, ast.Store):
                out.add(cur.id)
                continue
            if isinstance(cur, ast.ExceptHandler) and cur.name:
                out.add(cur.name)
            elif isinstance(cur, ast.MatchAs) and cur.name:
                out.add(cur.name)
            elif isinstance(cur, ast.MatchStar) and cur.name:
                out.add(cur.name)
            elif isinstance(cur, ast.MatchMapping) and cur.rest:
                out.add(cur.rest)
            stack.extend(ast.iter_child_nodes(cur))

    def _walk_scope(stmts: list[ast.stmt], bound: set[str]) -> None:
        local_bound = set(bound)
        _collect_block_bindings(stmts, local_bound)

        def _walk_stmt(st: ast.stmt) -> None:
            if isinstance(st, ast.FunctionDef | ast.AsyncFunctionDef):
                for dec in st.decorator_list:
                    _collect_expr_loads(dec, local_bound, free)
                for expr in (
                    *st.args.defaults,
                    *(d for d in st.args.kw_defaults if d is not None),
                ):
                    _collect_expr_loads(expr, local_bound, free)
                all_args = (*st.args.posonlyargs, *st.args.args, *st.args.kwonlyargs)
                for a in all_args:
                    if a.annotation is not None:
                        _collect_expr_loads(a.annotation, local_bound, free)
                if st.args.vararg and st.args.vararg.annotation is not None:
                    _collect_expr_loads(st.args.vararg.annotation, local_bound, free)
                if st.args.kwarg and st.args.kwarg.annotation is not None:
                    _collect_expr_loads(st.args.kwarg.annotation, local_bound, free)
                if st.returns is not None:
                    _collect_expr_loads(st.returns, local_bound, free)
                fn_bound = set(local_bound)
                for a in all_args:
                    fn_bound.add(a.arg)
                if st.args.vararg:
                    fn_bound.add(st.args.vararg.arg)
                if st.args.kwarg:
                    fn_bound.add(st.args.kwarg.arg)
                _walk_scope(st.body, fn_bound)
            elif isinstance(st, ast.ClassDef):
                for dec in st.decorator_list:
                    _collect_expr_loads(dec, local_bound, free)
                for b in st.bases:
                    _collect_expr_loads(b, local_bound, free)
                for kw in st.keywords:
                    _collect_expr_loads(kw.value, local_bound, free)
                _walk_scope(st.body, local_bound)
            elif isinstance(st, ast.If | ast.While):
                _collect_expr_loads(st.test, local_bound, free)
                for child in st.body:
                    _walk_stmt(child)
                for child in st.orelse:
                    _walk_stmt(child)
            elif isinstance(st, ast.For | ast.AsyncFor):
                _collect_expr_loads(st.iter, local_bound, free)
                for child in st.body:
                    _walk_stmt(child)
                for child in st.orelse:
                    _walk_stmt(child)
            elif isinstance(st, ast.With | ast.AsyncWith):
                for item in st.items:
                    _collect_expr_loads(item.context_expr, local_bound, free)
                for child in st.body:
                    _walk_stmt(child)
            elif isinstance(st, ast.Try | ast.TryStar):
                for child in st.body:
                    _walk_stmt(child)
                for h in st.handlers:
                    if h.type is not None:
                        _collect_expr_loads(h.type, local_bound, free)
                    for child in h.body:
                        _walk_stmt(child)
                for child in st.orelse:
                    _walk_stmt(child)
                for child in st.finalbody:
                    _walk_stmt(child)
            elif isinstance(st, ast.Match):
                _collect_expr_loads(st.subject, local_bound, free)
                for case in st.cases:
                    if case.guard is not None:
                        _collect_expr_loads(case.guard, local_bound, free)
                    for child in case.body:
                        _walk_stmt(child)
            else:
                _collect_expr_loads(st, local_bound, free)

        for st in stmts:
            _walk_stmt(st)

    _walk_scope(node.body, locally_defined)
    return {n for n in free if n not in _BUILTIN_NAMES and n not in locally_defined}


def _import_insertion_line(tree: ast.Module) -> int:
    last_import = 0
    for stmt in tree.body:
        if isinstance(stmt, ast.Import | ast.ImportFrom):
            last_import = stmt.end_lineno or stmt.lineno
        elif _is_string_expr_stmt(stmt) and last_import == 0:
            last_import = stmt.end_lineno or stmt.lineno
        elif _is_type_checking_guard(stmt):
            continue
        else:
            break
    return last_import


def _remove_name_from_import_spans(
    tree: ast.Module,
    name_to_remove: str,
) -> list[tuple[int, int, tuple[str, ...]]]:
    spans: list[tuple[int, int, tuple[str, ...]]] = []
    for stmt in tree.body:
        stmts_to_check: list[tuple[ast.ImportFrom, str]] = []
        if isinstance(stmt, ast.ImportFrom):
            stmts_to_check.append((stmt, ""))
        elif _is_type_checking_guard(stmt) and isinstance(stmt, ast.If):
            for sub in stmt.body:
                if isinstance(sub, ast.ImportFrom):
                    stmts_to_check.append((sub, "    "))
        for imp, indent in stmts_to_check:
            matching = [
                a
                for a in imp.names
                if (a.asname or a.name) == name_to_remove or a.name == name_to_remove
            ]
            if not matching:
                continue
            remaining = [a for a in imp.names if a not in matching]
            start = imp.lineno
            end = imp.end_lineno or imp.lineno
            if not remaining:
                spans.append((start, end, ()))
            else:
                mod = "." * imp.level + (imp.module or "")
                rendered = [
                    f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining
                ]
                one_line = f"{indent}from {mod} import {', '.join(rendered)}\n"
                if len(one_line) <= 88:
                    repl: tuple[str, ...] = (one_line,)
                else:
                    repl = (
                        f"{indent}from {mod} import (\n",
                        *(f"{indent}    {r},\n" for r in rendered),
                        f"{indent})\n",
                    )
                spans.append((start, end, repl))
    return spans


def _remove_name_from_import_edits(
    file_path: str,
    tree: ast.Module,
    name_to_remove: str,
    rationale: str,
) -> list[NominalSourceEdit]:
    return [
        SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=start,
            end_line=end,
            replacement_lines=repl,
            rationale=rationale,
        )
        for start, end, repl in _remove_name_from_import_spans(tree, name_to_remove)
    ]


def _remove_name_from_dunder_all_edit(
    file_path: str,
    tree: ast.Module,
    name_to_remove: str,
    source_lines: list[str],
    rationale: str,
) -> NominalSourceEdit | None:
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign):
            continue
        if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
            continue
        if stmt.targets[0].id != "__all__":
            continue
        if not isinstance(stmt.value, ast.List | ast.Tuple):
            continue
        elts = stmt.value.elts
        kept = [
            e
            for e in elts
            if not (isinstance(e, ast.Constant) and e.value == name_to_remove)
        ]
        if len(kept) == len(elts):
            continue
        start = stmt.lineno
        end = stmt.end_lineno or stmt.lineno
        raw = "".join(source_lines[start - 1 : end])
        updated = re.sub(
            rf"""[ \t]*['"]{re.escape(name_to_remove)}['"][ \t]*,?[ \t]*\n?""",
            "",
            raw,
        )
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=start,
            end_line=end,
            replacement_lines=tuple(updated.splitlines(keepends=True)),
            rationale=rationale,
        )
    return None


def _insert_imports_edit(
    file_path: str,
    tree: ast.Module,
    source_lines: list[str],
    import_lines: list[str],
    rationale: str,
) -> NominalSourceEdit:
    ins_line = _import_insertion_line(tree)
    if ins_line >= 1 and ins_line <= len(source_lines):
        anchor = source_lines[ins_line - 1]
        if not anchor.endswith("\n"):
            anchor = f"{anchor}\n"
        return SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=ins_line,
            end_line=ins_line,
            replacement_lines=(anchor, *import_lines),
            rationale=rationale,
        )
    first = source_lines[0] if source_lines else ""
    if first and not first.endswith("\n"):
        first = f"{first}\n"
    return SourceSpanEdit.from_replacement_lines(
        file_path=file_path,
        start_line=1,
        end_line=1,
        replacement_lines=(*import_lines, first) if first else tuple(import_lines),
        rationale=rationale,
    )


def _reconcile_import_edits(
    file_path: str,
    tree: ast.Module,
    source_lines: list[str],
    name_to_remove: str | None,
    imports_to_add: list[str],
    rationale: str,
) -> list[NominalSourceEdit]:
    """Emit non-overlapping import removal and insertion edits for one file."""
    spans = (
        _remove_name_from_import_spans(tree, name_to_remove)
        if name_to_remove is not None
        else []
    )
    ins_line = _import_insertion_line(tree)
    merged_insert = False
    edits: list[NominalSourceEdit] = []
    for start, end, repl in spans:
        if imports_to_add and not merged_insert and start <= ins_line <= end:
            repl = (*repl, *imports_to_add)
            merged_insert = True
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=start,
                end_line=end,
                replacement_lines=repl,
                rationale=rationale,
            )
        )
    if imports_to_add and not merged_insert:
        edits.append(
            _insert_imports_edit(file_path, tree, source_lines, imports_to_add, rationale)
        )
    return edits


def _cross_file_import_transfer_edits(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    owner: OverlapClass,
    rationale: str,
) -> list[NominalSourceEdit]:
    mixin_tree = snapshot.module_node_for_source_path(mixin.file_path)
    owner_tree = snapshot.module_node_for_source_path(owner.file_path)
    if mixin_tree is None or owner_tree is None:
        raise NeedsInput("unable to parse mixin or owner module for import transfer.", NeededInput.PROOF)
    mixin_rt, mixin_tc, mixin_locals, mixin_imp_mods = _collect_module_bindings(mixin_tree)
    owner_rt, owner_tc, owner_locals, _ = _collect_module_bindings(owner_tree)
    owner_known = set(owner_rt) | set(owner_tc) | owner_locals
    owner_simple = owner.facts.simple_name
    mixin_simple = mixin.facts.simple_name
    free_names = _collect_free_names_in_class(mixin.node)
    missing = sorted(
        n for n in free_names if n not in owner_known and n not in (owner_simple, mixin_simple)
    )
    mixin_module = _module_name_for_file(mixin.file_path, snapshot)
    owner_module = _module_name_for_file(owner.file_path, snapshot)
    imports_to_add: list[str] = []
    seen: set[str] = set()
    for sym in missing:
        if sym in mixin_rt:
            imp_line = mixin_rt[sym]
        elif sym in mixin_tc:
            imp_line = mixin_tc[sym]
        elif sym in mixin_locals:
            if mixin_module is None:
                raise NeedsInput(
                    f"cannot resolve module path for `{mixin.file_path}` to import `{sym}`.",
                    NeededInput.PROOF,
                )
            if owner_module and owner_module in mixin_imp_mods:
                raise NeedsInput(
                    f"importing `{sym}` from `{mixin_module}` into `{owner_module}` would introduce a circular import.",
                    NeededInput.PROOF,
                )
            imp_line = f"from {mixin_module} import {sym}"
        else:
            raise NeedsInput(
                f"free symbol `{sym}` used by `{mixin.qualname}` could not be resolved in `{mixin.file_path}`.",
                NeededInput.PROOF,
            )
        if imp_line not in seen:
            seen.add(imp_line)
            imports_to_add.append(f"{imp_line}\n")
    owner_lines = snapshot.sources_by_file_path[owner.file_path].splitlines(keepends=True)
    return _reconcile_import_edits(
        owner.file_path,
        owner_tree,
        owner_lines,
        mixin_simple,
        imports_to_add,
        rationale,
    )


def _external_reference_edits(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    owner: OverlapClass,
    rationale: str,
) -> list[NominalSourceEdit]:
    edits: list[NominalSourceEdit] = []
    mixin_name = mixin.facts.simple_name
    owner_name = owner.facts.simple_name
    owner_module = _module_name_for_file(owner.file_path, snapshot)

    for fp, tree in snapshot.module_nodes_by_file_path.items():
        if fp != mixin.file_path and fp != owner.file_path and mixin_name not in snapshot.sources_by_file_path.get(fp, ""):
            continue
        if fp == mixin.file_path:
            parents: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parents[child] = parent
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Name) and node.id == mixin_name):
                    continue
                cur: ast.AST | None = node
                inside_ok = False
                while cur is not None:
                    if cur is mixin.node:
                        inside_ok = True
                        break
                    if fp == owner.file_path and cur is owner.node:
                        if any(node in ast.walk(b) for b in owner.node.bases):
                            inside_ok = True
                            break
                    cur = parents.get(cur)
                if not inside_ok:
                    raise NeedsInput(
                        f"`{mixin.qualname}` is referenced at `{fp}:{node.lineno}` outside `{owner.qualname}`'s base list.",
                        NeededInput.PROOF,
                    )
            continue

        if fp == owner.file_path:
            parents_o: dict[ast.AST, ast.AST] = {}
            for parent in ast.walk(tree):
                for child in ast.iter_child_nodes(parent):
                    parents_o[child] = parent
            for node in ast.walk(tree):
                if not (isinstance(node, ast.Name) and node.id == mixin_name):
                    continue
                cur_o: ast.AST | None = node
                in_owner_base = False
                while cur_o is not None:
                    if cur_o is owner.node and any(node in ast.walk(b) for b in owner.node.bases):
                        in_owner_base = True
                        break
                    cur_o = parents_o.get(cur_o)
                if not in_owner_base:
                    raise NeedsInput(
                        f"`{mixin.qualname}` is referenced at `{fp}:{node.lineno}` outside `{owner.qualname}`'s base list.",
                        NeededInput.PROOF,
                    )
            continue

        has_mention = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == mixin_name:
                has_mention = True
                break
            if isinstance(node, ast.ImportFrom) and any(
                a.name == mixin_name or a.asname == mixin_name for a in node.names
            ):
                has_mention = True
                break
            if isinstance(node, ast.Constant) and node.value == mixin_name:
                has_mention = True
                break
        if not has_mention:
            continue

        parents_e: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents_e[child] = parent

        used_in_code = False
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Name) and node.id == mixin_name):
                continue
            parent_e = parents_e.get(node)
            if isinstance(parent_e, ast.Call) and parent_e.func is node:
                raise NeedsInput(
                    f"`{mixin.qualname}` is instantiated at `{fp}:{node.lineno}`; manual migration required.",
                    NeededInput.PROOF,
                )
            if isinstance(parent_e, ast.ClassDef) and node in parent_e.bases:
                raise NeedsInput(
                    f"`{mixin.qualname}` is subclassed by `{parent_e.name}` at `{fp}:{node.lineno}`.",
                    NeededInput.PROOF,
                )
            if isinstance(parent_e, ast.Attribute) and parent_e.value is node:
                raise NeedsInput(
                    f"`{mixin.qualname}.{parent_e.attr}` attribute access at `{fp}:{node.lineno}` prevents automatic fold.",
                    NeededInput.PROOF,
                )
            used_in_code = True

        src_lines = snapshot.sources_by_file_path[fp].splitlines(keepends=True)
        if not used_in_code:
            edits.extend(_remove_name_from_import_edits(fp, tree, mixin_name, rationale))
            all_edit = _remove_name_from_dunder_all_edit(fp, tree, mixin_name, src_lines, rationale)
            if all_edit is not None:
                edits.append(all_edit)
            continue

        if owner_module is None:
            raise NeedsInput(
                f"`{mixin.qualname}` is referenced in `{fp}` and owner module path could not be resolved.",
                NeededInput.PROOF,
            )
        rt_imp, tc_imp, local_defs, _ = _collect_module_bindings(tree)
        add_owner = (
            [f"from {owner_module} import {owner_name}\n"]
            if owner_name not in rt_imp and owner_name not in tc_imp and owner_name not in local_defs
            else []
        )
        edits.extend(
            _reconcile_import_edits(fp, tree, src_lines, mixin_name, add_owner, rationale)
        )
        name_lines = {
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Name) and node.id == mixin_name
        }
        for ln in sorted(name_lines):
            orig = src_lines[ln - 1]
            rewritten = re.sub(rf"\b{re.escape(mixin_name)}\b", owner_name, orig)
            if rewritten != orig:
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=fp,
                        start_line=ln,
                        end_line=ln,
                        replacement_lines=(rewritten,),
                        rationale=rationale,
                    )
                )
        all_edit = _remove_name_from_dunder_all_edit(fp, tree, mixin_name, src_lines, rationale)
        if all_edit is not None:
            edits.append(all_edit)
    return edits


@dataclass(frozen=True, kw_only=True)
class CollapseSingleConsumerMixinOperation(RepositorySourceReprovedOperation):
    """Fold a single-consumer mixin back into its sole concrete owner and delete the mixin."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        mixin = OverlapClass.require(snapshot, self.target)
        index = snapshot.overlap_class_index
        concrete_descendants = [
            desc_cls
            for desc_sym in index.descendant_symbols(mixin.symbol)
            if (desc_cls := index.classes_by_symbol.get(desc_sym)) is not None
            and not desc_cls.is_abstract
        ]
        if len(concrete_descendants) != 1:
            raise NeedsInput(
                f"`{mixin.qualname}` has {len(concrete_descendants)} concrete subclass(es); "
                "collapse-mixin requires exactly 1 concrete owner.",
                NeededInput.SOURCE_CHANGE,
            )
        owner = OverlapClass.for_symbol(snapshot, concrete_descendants[0].symbol)
        if (
            _is_dataclass_decorated(mixin.node)
            and _is_dataclass_decorated(owner.node)
            and _has_instance_annassign_fields(mixin.node)
            and _has_instance_annassign_fields(owner.node)
        ):
            raise NeedsInput(
                f"both `{mixin.qualname}` and `{owner.qualname}` are dataclasses with annotated fields; check dataclass field ordering before collapsing.",
                NeededInput.PROOF,
            )
        owner_source = snapshot.sources_by_file_path[owner.file_path]
        mixin_source = snapshot.sources_by_file_path[mixin.file_path]
        # Guard: if owner explicitly inherits Generic[...] and mixin promotes any
        # subscripted base, Python's _generic_init_subclass rejects unlisted TypeVars.
        owner_has_explicit_generic = any(
            isinstance(b, ast.Subscript) and _base_simple_name(b) == "Generic"
            for b in owner.node.bases
        )
        mixin_has_subscripted_base = any(
            isinstance(b, ast.Subscript) and _base_simple_name(b) not in _TRIVIAL_BASES
            for b in mixin.node.bases
        )
        if owner_has_explicit_generic and mixin_has_subscripted_base:
            raise NeedsInput(
                f"promoting generic base(s) from `{mixin.qualname}` onto `{owner.qualname}` "
                "which explicitly inherits `Generic[...]` requires updating `Generic[...]` TypeVars.",
                NeededInput.PROOF,
            )
        owner_header = ClassHeaderSpanSourceAuthority(owner.node, owner_source)
        if not owner_header.can_rewrite:
            raise NeedsInput(
                f"`{owner.qualname}` has an unrewritable class header.",
                NeededInput.OPERATION,
            )

        mixin_simple = mixin.facts.simple_name
        dropped_bases = tuple(
            base for base in owner.node.bases if _base_simple_name(base) == mixin_simple
        )
        if not dropped_bases:
            raise NeedsInput(
                f"`{owner.qualname}` does not directly list `{mixin_simple}` in its bases; "
                "collapse intermediate single-consumer mixins first.",
                NeededInput.SOURCE_CHANGE,
            )

        existing_base_names = {_base_simple_name(base) for base in owner.node.bases}
        promoted_bases = tuple(
            ast.unparse(base)
            for base in mixin.node.bases
            if (name := _base_simple_name(base))
            and name not in _TRIVIAL_BASES
            and name not in existing_base_names
        )
        kept_base_items = tuple(
            owner_header.item_source_in(owner_header.source, base)
            for base in owner.node.bases
            if _base_simple_name(base) != mixin_simple
        )
        new_base_items = (*kept_base_items, *promoted_bases)

        owner_body_indent = " " * (owner.node.col_offset + 4)
        folded_lines = _extract_mixin_member_lines(
            mixin.node,
            mixin_source,
            _declared_member_names(owner.node),
            owner_body_indent,
        )

        rationale = self.rationale_text(
            f"Folds single-consumer mixin `{mixin.qualname}` back into its sole concrete "
            f"owner `{owner.qualname}` and deletes `{mixin.qualname}` (no pass-through facade)."
        )

        edits: list[NominalSourceEdit] = []
        edits.extend(
            owner_header.source_edits(
                owner_header.with_base_items(new_base_items),
                file_path=owner.file_path,
                rationale=rationale,
            )
        )

        if folded_lines:
            owner_src_lines = owner_source.splitlines(keepends=True)
            last_stmt = owner.node.body[-1]
            if len(owner.node.body) == 1 and isinstance(last_stmt, ast.Pass):
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=last_stmt.lineno,
                        end_line=last_stmt.lineno,
                        replacement_lines=tuple(folded_lines),
                        rationale=rationale,
                    )
                )
            else:
                owner_end_line = owner.node.end_lineno or owner.node.lineno
                tail_line = owner_src_lines[owner_end_line - 1]
                if not tail_line.endswith("\n"):
                    tail_line = f"{tail_line}\n"
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=owner_end_line,
                        end_line=owner_end_line,
                        replacement_lines=(tail_line, "\n", *folded_lines),
                        rationale=rationale,
                    )
                )

        del_start, del_end = _class_line_bounds(mixin.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=mixin.file_path,
                start_line=del_start,
                end_line=del_end,
                replacement_lines=(),
                rationale=rationale,
            )
        )

        if owner.file_path != mixin.file_path:
            edits.extend(
                _cross_file_import_transfer_edits(
                    snapshot,
                    mixin,
                    owner,
                    rationale,
                )
            )
        edits.extend(
            _external_reference_edits(
                snapshot,
                mixin,
                owner,
                rationale,
            )
        )
        mixin_tree = snapshot.module_node_for_source_path(mixin.file_path)
        mixin_lines = mixin_source.splitlines(keepends=True)
        mixin_all_edit = (
            _remove_name_from_dunder_all_edit(
                mixin.file_path,
                mixin_tree,
                mixin_simple,
                mixin_lines,
                rationale,
            )
            if mixin_tree is not None
            else None
        )
        if mixin_all_edit is not None:
            edits.append(mixin_all_edit)
        return tuple(edits)


def evaluate_collapse_mixin_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    """Synthesize an executable collapse-mixin recipe for a P141 finding."""
    if len(finding.evidence) < 2:
        return synthesizer.rejected_evaluation(
            "a single-consumer mixin finding names the mixin and its sole concrete owner",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    mixin_ev, owner_ev = finding.evidence[0], finding.evidence[1]
    mixin_sym = index.symbol_for(file_path=mixin_ev.file_path, qualname=mixin_ev.symbol)
    if mixin_sym is None or mixin_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(
            f"`{mixin_ev.symbol}` is no longer present in the class index",
            (NeededInput.PROOF,),
        )
    mixin_cls = index.classes_by_symbol[mixin_sym]
    operation = CollapseSingleConsumerMixinOperation(
        target=source_rewrite_target(mixin_cls),
    )
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Folds single-consumer mixin `{mixin_ev.symbol}` back into its sole "
                f"concrete owner `{owner_ev.symbol}` and deletes `{mixin_ev.symbol}`."
            ),
        ).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


__all__ = (
    "CollapseSingleConsumerMixinOperation",
    "evaluate_collapse_mixin_finding",
)
