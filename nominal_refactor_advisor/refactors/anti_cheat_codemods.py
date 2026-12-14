"""Proof-bearing codemods for anti-cheat detectors (P143, P148, P149).

- `InlineDelegatingWrapperOperation`: folds a single-owner ceremony wrapper (P143) or
  pass-through facade (P148) back onto its sole owner class, rewrites direct
  `Wrapper(owner[, arg]).method(...)` call sites, and deletes the wrapper class.
- `MoveFreeFunctionsToOwnerOperation`: moves a module's cluster of free functions taking
  `(owner: OwnerType, ...)` into methods on `OwnerType`, rewrites module-local
  `fn(obj, ...)` calls to `obj.fn(...)`, and deletes the top-level free functions.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _cross_file_import_transfer_edits,
    _remove_name_from_dunder_all_edit,
    _remove_name_from_import_edits,
)
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer


def _annotation_simple_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Subscript):
        return _annotation_simple_name(node.value)
    return None


def _self_attr_init_assign(stmt: ast.stmt) -> tuple[str, str] | None:
    if not isinstance(stmt, ast.Assign):
        return None
    if len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, ast.Attribute):
        return None
    if not isinstance(target.value, ast.Name) or target.value.id != "self":
        return None
    if not isinstance(stmt.value, ast.Name):
        return None
    return (target.attr, stmt.value.id)


def _node_line_bounds(node: ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[int, int]:
    start_line = node.lineno
    if node.decorator_list:
        start_line = min(start_line, node.decorator_list[0].lineno)
    end_line = node.end_lineno or node.lineno
    return start_line, end_line


def _declared_member_names(node: ast.ClassDef) -> frozenset[str]:
    names: set[str] = set()
    for stmt in node.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef):
            names.add(stmt.name)
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            names.add(stmt.target.id)
        elif isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    names.add(target.id)
    return frozenset(names)


def _reindent_lines(lines: list[str], target_indent: str) -> list[str]:
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return []
    min_indent = min(len(line) - len(line.lstrip(" ")) for line in non_empty)
    out: list[str] = []
    for line in lines:
        if line.strip():
            body = line[min_indent:]
            if not body.endswith("\n"):
                body = f"{body}\n"
            out.append(f"{target_indent}{body}")
        else:
            out.append("\n")
    return out


def _extract_wrapper_fields(
    wrapper_node: ast.ClassDef,
) -> list[tuple[str, str | None, str | None]]:
    """Return `(field_name, simple_type_name, raw_annotation_src)` for wrapper fields."""
    fields: list[tuple[str, str | None, str | None]] = []
    for stmt in wrapper_node.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            ann = stmt.annotation
            if _annotation_simple_name(ann) == "ClassVar":
                continue
            fields.append((stmt.target.id, _annotation_simple_name(ann), ast.unparse(ann)))
    if fields:
        return fields
    for stmt in wrapper_node.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
            param_types: dict[str, tuple[str | None, str | None]] = {}
            for arg in (*stmt.args.args[1:], *stmt.args.kwonlyargs):
                arg_ann = arg.annotation
                if arg_ann is not None:
                    param_types[arg.arg] = (_annotation_simple_name(arg_ann), ast.unparse(arg_ann))
                else:
                    param_types[arg.arg] = (None, None)
            for body_stmt in stmt.body:
                pair = _self_attr_init_assign(body_stmt)
                if pair is not None:
                    attr_name, param_name = pair
                    t_name, t_src = param_types.get(param_name, (None, None))
                    fields.append((attr_name, t_name, t_src))
    return fields


def _rewrite_method_for_owner(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
    method_source: str,
    owner_field: str,
    extra_args: tuple[tuple[str, str | None], ...],
    owner_indent: str,
) -> list[str]:
    """Rewrite a wrapper method body so it lives directly on the owner class."""
    text = re.sub(rf"\bself\.{re.escape(owner_field)}\b", "self", method_source)
    for arg_name, arg_ann in extra_args:
        text = re.sub(rf"\bself\.{re.escape(arg_name)}\b", arg_name, text)
        param_decl = f"{arg_name}: {arg_ann}" if arg_ann else arg_name
        # Insert extra parameter right after `self` in the method signature.
        text = re.sub(
            r"(def\s+" + re.escape(method.name) + r"\s*\(\s*self)(\s*,|\s*\))",
            lambda m: (
                f"{m.group(1)}, {param_decl}{m.group(2)}"
                if m.group(2).strip() == ","
                else f"{m.group(1)}, {param_decl})"
            ),
            text,
            count=1,
        )
    return _reindent_lines(text.splitlines(keepends=True), owner_indent)


def _append_methods_to_class_edit(
    owner_node: ast.ClassDef,
    owner_file_path: str,
    owner_source: str,
    folded_lines: list[str],
    rationale: str,
) -> SourceSpanEdit:
    src_lines = owner_source.splitlines(keepends=True)
    last_stmt = owner_node.body[-1]
    if len(owner_node.body) == 1 and isinstance(last_stmt, ast.Pass):
        return SourceSpanEdit.from_replacement_lines(
            file_path=owner_file_path,
            start_line=last_stmt.lineno,
            end_line=last_stmt.lineno,
            replacement_lines=tuple(folded_lines),
            rationale=rationale,
        )
    owner_end = owner_node.end_lineno or owner_node.lineno
    tail_line = src_lines[owner_end - 1]
    if not tail_line.endswith("\n"):
        tail_line = f"{tail_line}\n"
    return SourceSpanEdit.from_replacement_lines(
        file_path=owner_file_path,
        start_line=owner_end,
        end_line=owner_end,
        replacement_lines=(tail_line, "\n", *folded_lines),
        rationale=rationale,
    )


def _find_direct_wrapper_calls(
    snapshot: CodemodSourceSnapshot,
    wrapper_file_path: str,
    wrapper_name: str,
    method_names: frozenset[str],
    expected_ctor_args: int,
) -> tuple[list[tuple[str, int, str, str]], list[tuple[str, int, int]]]:
    """Find every reference to `wrapper_name` across the repo and rewrite safe call sites.

    Supports both chained calls (`Wrapper(owner[, extra]).m(args)`) and non-escaping
    local-variable-bound instances (`w = Wrapper(owner[, extra]); w.m1(a); w.m2(b)`).
    """
    replacements_by_line: dict[tuple[str, int], list[tuple[int, int, str]]] = {}
    line_deletions: list[tuple[str, int, int]] = []

    for file_path, tree in snapshot.module_nodes_by_file_path.items():
        raw_src = snapshot.sources_by_file_path.get(file_path, "")
        if wrapper_name not in raw_src:
            continue
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        handled_ctor_nodes: set[int] = set()
        for fn_node in ast.walk(tree):
            if not isinstance(fn_node, ast.FunctionDef | ast.AsyncFunctionDef):
                continue
            var_bindings: dict[str, tuple[ast.Assign | ast.AnnAssign, ast.Call]] = {}
            all_stores: dict[str, int] = {}
            for sub in ast.walk(fn_node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
                    all_stores[sub.id] = all_stores.get(sub.id, 0) + 1
            for sub in ast.walk(fn_node):
                target_id: str | None = None
                val: ast.expr | None = None
                if (
                    isinstance(sub, ast.Assign)
                    and len(sub.targets) == 1
                    and isinstance(sub.targets[0], ast.Name)
                ):
                    target_id = sub.targets[0].id
                    val = sub.value
                elif (
                    isinstance(sub, ast.AnnAssign)
                    and isinstance(sub.target, ast.Name)
                    and sub.value is not None
                ):
                    target_id = sub.target.id
                    val = sub.value
                if (
                    target_id is not None
                    and isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Name)
                    and val.func.id == wrapper_name
                    and not val.keywords
                    and len(val.args) == expected_ctor_args
                    and all_stores.get(target_id, 0) == 1
                ):
                    if isinstance(sub, ast.Assign | ast.AnnAssign):
                        var_bindings[target_id] = (sub, val)

            for var_name, (assign_stmt, ctor_call) in var_bindings.items():
                uses: list[tuple[ast.Call, ast.Attribute]] = []
                safe = True
                for sub in ast.walk(fn_node):
                    if not (
                        isinstance(sub, ast.Name)
                        and sub.id == var_name
                        and isinstance(sub.ctx, ast.Load)
                    ):
                        continue
                    p1 = parents.get(sub)
                    p2 = parents.get(p1) if p1 is not None else None
                    if (
                        isinstance(p1, ast.Attribute)
                        and p1.value is sub
                        and p1.attr in method_names
                        and isinstance(p2, ast.Call)
                        and p2.func is p1
                        and p2.lineno == p2.end_lineno
                        and p2.end_col_offset is not None
                    ):
                        uses.append((p2, p1))
                    else:
                        safe = False
                        break
                if not safe or not uses:
                    continue
                owner_src = ast.unparse(ctor_call.args[0])
                bound_arg_src = ast.unparse(ctor_call.args[1]) if expected_ctor_args == 2 else None
                for outer_call, attr_node in uses:
                    end_col = outer_call.end_col_offset
                    if end_col is None:
                        continue
                    call_args = [ast.unparse(a) for a in outer_call.args]
                    call_kws = [
                        f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
                        for kw in outer_call.keywords
                    ]
                    all_args = (
                        [bound_arg_src, *call_args, *call_kws]
                        if bound_arg_src is not None
                        else [*call_args, *call_kws]
                    )
                    replacement = f"{owner_src}.{attr_node.attr}({', '.join(all_args)})"
                    replacements_by_line.setdefault((file_path, outer_call.lineno), []).append(
                        (outer_call.col_offset, end_col, replacement)
                    )
                line_deletions.append(
                    (file_path, assign_stmt.lineno, assign_stmt.end_lineno or assign_stmt.lineno)
                )
                handled_ctor_nodes.add(id(ctor_call.func))

        for node in ast.walk(tree):
            if not (isinstance(node, ast.Name) and node.id == wrapper_name):
                continue
            if id(node) in handled_ctor_nodes:
                continue
            parent_n = parents.get(node)
            if isinstance(parent_n, ast.ClassDef) and parent_n.name == wrapper_name:
                continue
            if not (isinstance(parent_n, ast.Call) and parent_n.func is node):
                raise NeedsInput(
                    f"`{wrapper_name}` has non-call reference at `{file_path}:{node.lineno}`; manual migration required.",
                    NeededInput.PROOF,
                )
            ctor_call = parent_n
            if ctor_call.keywords or len(ctor_call.args) != expected_ctor_args:
                raise NeedsInput(
                    f"constructor call to `{wrapper_name}` at `{file_path}:{ctor_call.lineno}` "
                    "does not match positional `(owner[, bound_arg])` form.",
                    NeededInput.PROOF,
                )
            attr_n = parents.get(ctor_call)
            outer_n = parents.get(attr_n) if attr_n is not None else None
            if not (
                isinstance(attr_n, ast.Attribute)
                and attr_n.value is ctor_call
                and attr_n.attr in method_names
                and isinstance(outer_n, ast.Call)
                and outer_n.func is attr_n
            ):
                raise NeedsInput(
                    f"`{wrapper_name}` instance at `{file_path}:{ctor_call.lineno}` escapes or calls a non-inlined method.",
                    NeededInput.PROOF,
                )
            if outer_n.lineno != outer_n.end_lineno or outer_n.end_col_offset is None:
                raise NeedsInput(
                    f"multi-line chained call to `{wrapper_name}` at `{file_path}:{outer_n.lineno}` cannot be rewritten safely.",
                    NeededInput.PROOF,
                )
            end_col = outer_n.end_col_offset
            owner_src = ast.unparse(ctor_call.args[0])
            call_args = [ast.unparse(a) for a in outer_n.args]
            call_kws = [
                f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
                for kw in outer_n.keywords
            ]
            if expected_ctor_args == 2:
                bound_arg_src = ast.unparse(ctor_call.args[1])
                all_args = [bound_arg_src, *call_args, *call_kws]
            else:
                all_args = [*call_args, *call_kws]
            replacement = f"{owner_src}.{attr_n.attr}({', '.join(all_args)})"
            replacements_by_line.setdefault((file_path, outer_n.lineno), []).append(
                (outer_n.col_offset, end_col, replacement)
            )

    edits: list[tuple[str, int, str, str]] = []
    for (file_path, lineno), spans in sorted(replacements_by_line.items()):
        line = snapshot.sources_by_file_path[file_path].splitlines(keepends=True)[lineno - 1]
        new_line = line
        for start_col, end_col, repl in sorted(spans, reverse=True):
            new_line = new_line[:start_col] + repl + new_line[end_col:]
        edits.append((file_path, lineno, line, new_line))
    return edits, line_deletions

@dataclass(frozen=True, kw_only=True)
class InlineDelegatingWrapperOperation(RepositorySourceReprovedOperation):
    """Fold a single-owner delegating wrapper/facade back onto its owner class."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        wrapper = OverlapClass.require(snapshot, self.target)
        index = snapshot.overlap_class_index
        if index.descendant_symbols(wrapper.symbol):
            raise NeedsInput(
                f"`{wrapper.qualname}` has subclasses and cannot be mechanically inlined.",
                NeededInput.PROOF,
            )
        fields = _extract_wrapper_fields(wrapper.node)
        if not fields or len(fields) > 2:
            raise NeedsInput(
                f"`{wrapper.qualname}` declares {len(fields)} field(s); expected 1 (facade) or 2 (bound wrapper).",
                NeededInput.PROOF,
            )
        owner_candidates: list[tuple[str, str]] = []
        extra_field: tuple[str, str | None] | None = None
        for fname, ftype, raw_ann in fields:
            if ftype and index.symbols_by_simple_name.get(ftype):
                owner_candidates.append((fname, ftype))
            else:
                extra_field = (fname, raw_ann)
        if len(owner_candidates) != 1:
            raise NeedsInput(
                f"`{wrapper.qualname}` does not have a single unambiguous repo owner field.",
                NeededInput.PROOF,
            )
        owner_field, owner_type_name = owner_candidates[0]
        owner_syms = index.symbols_by_simple_name.get(owner_type_name, ())
        if len(owner_syms) != 1:
            raise NeedsInput(
                f"owner type `{owner_type_name}` resolves to {len(owner_syms)} classes.",
                NeededInput.PROOF,
            )
        owner = OverlapClass.for_symbol(snapshot, owner_syms[0])


        methods = [
            stmt
            for stmt in wrapper.node.body
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef)
            and not (stmt.name.startswith("__") and stmt.name.endswith("__"))
        ]
        if not methods:
            raise NeedsInput(
                f"`{wrapper.qualname}` has no non-dunder methods to fold onto `{owner.qualname}`.",
                NeededInput.PROOF,
            )
        owner_members = _declared_member_names(owner.node)
        collisions = [m.name for m in methods if m.name in owner_members]
        if collisions:
            raise NeedsInput(
                f"`{owner.qualname}` already defines {', '.join(collisions)}.",
                NeededInput.PROOF,
            )

        method_names = frozenset(m.name for m in methods)
        call_edits, line_deletions = _find_direct_wrapper_calls(
            snapshot,
            wrapper.file_path,
            wrapper.facts.simple_name,
            method_names,
            expected_ctor_args=len(fields),
        )

        wrapper_src = snapshot.sources_by_file_path[wrapper.file_path]
        wrapper_lines = wrapper_src.splitlines(keepends=True)
        owner_indent = " " * (owner.node.col_offset + 4)
        folded_blocks: list[list[str]] = []
        for method in methods:
            m_start, m_end = _node_line_bounds(method)
            m_src = "".join(wrapper_lines[m_start - 1 : m_end])
            folded_blocks.append(
                _rewrite_method_for_owner(
                    method,
                    m_src,
                    owner_field,
                    (extra_field,) if extra_field is not None else (),
                    owner_indent,
                )
            )
        folded_lines: list[str] = []
        for idx, block in enumerate(folded_blocks):
            if idx > 0:
                folded_lines.append("\n")
            folded_lines.extend(block)

        rationale = self.rationale_text(
            f"Folds delegating wrapper `{wrapper.qualname}` onto sole owner `{owner.qualname}` "
            f"and deletes `{wrapper.qualname}`."
        )
        edits: list[NominalSourceEdit] = [
            _append_methods_to_class_edit(
                owner.node,
                owner.file_path,
                snapshot.sources_by_file_path[owner.file_path],
                folded_lines,
                rationale,
            )
        ]
        w_start, w_end = _node_line_bounds(wrapper.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=wrapper.file_path,
                start_line=w_start,
                end_line=w_end,
                replacement_lines=(),
                rationale=rationale,
            )
        )
        for c_path, c_line, _old, new_line in call_edits:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=c_path,
                    start_line=c_line,
                    end_line=c_line,
                    replacement_lines=(new_line,),
                    rationale=rationale,
                )
            )
        for d_path, d_start, d_end in line_deletions:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=d_path,
                    start_line=d_start,
                    end_line=d_end,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
        if owner.file_path != wrapper.file_path:
            edits.extend(
                _cross_file_import_transfer_edits(
                    snapshot,
                    wrapper,
                    owner,
                    rationale,
                )
            )
        wrapper_simple = wrapper.facts.simple_name
        for fp, tree in snapshot.module_nodes_by_file_path.items():
            if fp == wrapper.file_path:
                all_ed = _remove_name_from_dunder_all_edit(
                    fp,
                    tree,
                    wrapper_simple,
                    snapshot.sources_by_file_path[fp].splitlines(keepends=True),
                    rationale,
                )
                if all_ed is not None:
                    edits.append(all_ed)
                continue
            if fp == owner.file_path:
                continue
            if wrapper_simple not in snapshot.sources_by_file_path.get(fp, ""):
                continue
            edits.extend(_remove_name_from_import_edits(fp, tree, wrapper_simple, rationale))
            all_ed = _remove_name_from_dunder_all_edit(
                fp,
                tree,
                wrapper_simple,
                snapshot.sources_by_file_path[fp].splitlines(keepends=True),
                rationale,
            )
            if all_ed is not None:
                edits.append(all_ed)
        return tuple(edits)


def _rewrite_free_func_to_method(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    fn_source: str,
    first_param: str,
    owner_indent: str,
) -> list[str]:
    """Rewrite a top-level `def fn(obj: Owner, ...)` into `def fn(self, ...)`."""
    lines = fn_source.splitlines(keepends=True)
    # Replace the first parameter declaration in header and identifier references in body.
    joined = "".join(lines)
    # Replace first param name + optional annotation right after `def name(`
    joined = re.sub(
        r"(def\s+" + re.escape(fn.name) + r"\s*\(\s*)"
        + re.escape(first_param)
        + r"(?:\s*:[^,)]+)?",
        r"\1self",
        joined,
        count=1,
    )
    # Replace standalone identifier occurrences of `first_param` in the body lines.
    split_lines = joined.splitlines(keepends=True)
    body_start_idx = max(1, (fn.body[0].lineno - _node_line_bounds(fn)[0]))
    rewritten_body = [
        re.sub(rf"\b{re.escape(first_param)}\b", "self", ln)
        for ln in split_lines[body_start_idx:]
    ]
    return _reindent_lines(split_lines[:body_start_idx] + rewritten_body, owner_indent)


@dataclass(frozen=True, kw_only=True)
class MoveFreeFunctionsToOwnerOperation(RepositorySourceReprovedOperation):
    """Move a module's private-attr free-function cluster onto its owner class."""

    function_names: tuple[str, ...] = ()

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        owner = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {pm.file_path: pm for pm in snapshot.parsed_modules}
        owner_pm = parsed_by_path.get(owner.file_path)
        if owner_pm is None:
            raise NeedsInput(
                f"source module `{owner.file_path}` is not loaded in snapshot.",
                NeededInput.PROOF,
            )

        owner_tree = owner_pm.module
        if not isinstance(owner_tree, ast.Module):
            raise NeedsInput(
                f"source module `{owner.file_path}` has no parsed AST module.",
                NeededInput.PROOF,
            )
        wanted = frozenset(self.function_names)
        funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = [
            stmt
            for stmt in owner_tree.body
            if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef)
            and stmt.name in wanted
        ]
        if len(funcs) != len(wanted) or not funcs:
            raise NeedsInput(
                f"free-function cluster is not co-located with owner `{owner.qualname}` in `{owner.file_path}`.",
                NeededInput.PROOF,
            )

        owner_members = _declared_member_names(owner.node)
        collisions = [fn.name for fn in funcs if fn.name in owner_members]
        if collisions:
            raise NeedsInput(
                f"`{owner.qualname}` already defines {', '.join(collisions)}.",
                NeededInput.PROOF,
            )

        # Ensure no other module imports or references any moved function.
        for other_pm in snapshot.parsed_modules:
            if other_pm.file_path == owner.file_path:
                continue
            for fn_name in wanted:
                if fn_name in other_pm.source:
                    raise NeedsInput(
                        f"free function `{fn_name}` is referenced in `{other_pm.file_path}`.",
                        NeededInput.PROOF,
                    )

        # Verify every in-module reference is a direct single-line call `fn(obj, ...)`.
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(owner_tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        call_spans_by_line: dict[int, list[tuple[int, int, str]]] = {}
        for node in ast.walk(owner_tree):
            if isinstance(node, ast.Constant) and node.value in wanted:
                raise NeedsInput(
                    f"free function `{node.value}` is exported or referenced as a string literal.",
                    NeededInput.PROOF,
                )
            if not (isinstance(node, ast.Name) and node.id in wanted):
                continue
            call_node = parents.get(node)
            if not (isinstance(call_node, ast.Call) and call_node.func is node):
                raise NeedsInput(
                    f"`{node.id}` is used as a first-class value at `{owner.file_path}:{node.lineno}`.",
                    NeededInput.PROOF,
                )
            if not call_node.args or call_node.lineno != call_node.end_lineno:
                raise NeedsInput(
                    f"`{node.id}(...)` call at `{owner.file_path}:{call_node.lineno}` cannot be rewritten cleanly.",
                    NeededInput.PROOF,
                )
            end_col = call_node.end_col_offset
            if end_col is None:
                raise NeedsInput(
                    f"missing column span for `{node.id}` call at `{owner.file_path}:{call_node.lineno}`.",
                    NeededInput.PROOF,
                )
            receiver_src = ast.unparse(call_node.args[0])
            rest_args = [ast.unparse(a) for a in call_node.args[1:]]
            rest_kws = [
                f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
                for kw in call_node.keywords
            ]
            repl = f"{receiver_src}.{node.id}({', '.join((*rest_args, *rest_kws))})"
            call_spans_by_line.setdefault(call_node.lineno, []).append(
                (call_node.col_offset, end_col, repl)
            )

        src_lines = owner_pm.source.splitlines(keepends=True)
        owner_indent = " " * (owner.node.col_offset + 4)
        folded_blocks: list[list[str]] = []
        for fn in funcs:
            if not fn.args.args:
                raise NeedsInput(
                    f"`{fn.name}` has no positional owner parameter.",
                    NeededInput.PROOF,
                )
            f_start, f_end = _node_line_bounds(fn)
            fn_src = "".join(src_lines[f_start - 1 : f_end])
            folded_blocks.append(
                _rewrite_free_func_to_method(fn, fn_src, fn.args.args[0].arg, owner_indent)
            )
        folded_lines: list[str] = []
        for idx, block in enumerate(folded_blocks):
            if idx > 0:
                folded_lines.append("\n")
            folded_lines.extend(block)

        rationale = self.rationale_text(
            f"Moves {len(funcs)} private-attribute free functions onto owner `{owner.qualname}`."
        )
        edits: list[NominalSourceEdit] = [
            _append_methods_to_class_edit(
                owner.node,
                owner.file_path,
                owner_pm.source,
                folded_lines,
                rationale,
            )
        ]
        deleted_ranges = [_node_line_bounds(fn) for fn in funcs]
        for f_start, f_end in deleted_ranges:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=f_start,
                    end_line=f_end,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
        for lineno, spans in sorted(call_spans_by_line.items()):
            if any(start <= lineno <= end for start, end in deleted_ranges):
                continue
            line = src_lines[lineno - 1]
            new_line = line
            for start_col, end_col, repl in sorted(spans, reverse=True):
                new_line = new_line[:start_col] + repl + new_line[end_col:]
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=lineno,
                    end_line=lineno,
                    replacement_lines=(new_line,),
                    rationale=rationale,
                )
            )
        return tuple(edits)


def evaluate_inline_delegating_wrapper_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    """Synthesize an executable inline-wrapper recipe for P143 or P148."""
    if not finding.evidence:
        return synthesizer.rejected_evaluation(
            "delegating wrapper finding must name the wrapper class",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    wrapper_ev = finding.evidence[0]
    wrapper_sym = index.symbol_for(file_path=wrapper_ev.file_path, qualname=wrapper_ev.symbol)
    if wrapper_sym is None or wrapper_sym not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(
            f"`{wrapper_ev.symbol}` is no longer present in the class index",
            (NeededInput.PROOF,),
        )
    operation = InlineDelegatingWrapperOperation(
        target=source_rewrite_target(index.classes_by_symbol[wrapper_sym]),
    )
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Folds single-owner delegating wrapper `{wrapper_ev.symbol}` onto its sole "
                f"owner class and deletes `{wrapper_ev.symbol}`."
            ),
        ).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


def evaluate_move_free_functions_finding(
    synthesizer: FindingRecipeSynthesizer,
    finding: RefactorFinding,
    context: CodemodSelectorContext,
) -> FindingRecipeEvaluation:
    """Synthesize an executable move-free-functions-to-owner recipe for P149."""
    if not finding.evidence:
        return synthesizer.rejected_evaluation(
            "private-attr free-function finding must name the free functions",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    file_path = finding.evidence[0].file_path
    func_names = tuple(ev.symbol for ev in finding.evidence if ev.file_path == file_path)
    parsed_by_path = {pm.file_path: pm for pm in snapshot.parsed_modules}
    pm = parsed_by_path.get(file_path)
    if pm is None:
        return synthesizer.rejected_evaluation(
            f"`{file_path}` is not loaded in snapshot",
            (NeededInput.PROOF,),
        )
    pm_tree = pm.module
    if not isinstance(pm_tree, ast.Module):
        return synthesizer.rejected_evaluation(
            f"`{file_path}` has no parsed AST module",
            (NeededInput.PROOF,),
        )
    owner_type_name: str | None = None
    for stmt in pm_tree.body:
        if isinstance(stmt, ast.FunctionDef | ast.AsyncFunctionDef) and stmt.name in func_names:
            if stmt.args.args:
                first_ann = stmt.args.args[0].annotation
                owner_type_name = _annotation_simple_name(first_ann) if first_ann is not None else None
                if owner_type_name:
                    break
    if not owner_type_name:
        return synthesizer.rejected_evaluation(
            "could not determine typed owner class from first parameter",
            (NeededInput.PROOF,),
        )
    owner_syms = index.symbols_by_simple_name.get(owner_type_name, ())
    if len(owner_syms) != 1 or owner_syms[0] not in index.classes_by_symbol:
        return synthesizer.rejected_evaluation(
            f"owner type `{owner_type_name}` does not uniquely resolve in the class index",
            (NeededInput.PROOF,),
        )
    operation = MoveFreeFunctionsToOwnerOperation(
        target=source_rewrite_target(index.classes_by_symbol[owner_syms[0]]),
        function_names=func_names,
    )
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=(
                f"Moves {len(func_names)} private-attribute free functions onto `{owner_type_name}`."
            ),
        ).with_proved_operation(operation, context)
    except (NeedsInput, ValueError) as error:
        return synthesizer.stopped_evaluation(error)
    return synthesizer.executable_evaluation(recipe)


__all__ = (
    "InlineDelegatingWrapperOperation",
    "MoveFreeFunctionsToOwnerOperation",
    "evaluate_inline_delegating_wrapper_finding",
    "evaluate_move_free_functions_finding",
)
