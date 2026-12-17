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
from collections.abc import Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import (
    capture_names,
    declared_annotations,
    exception_types,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.codemod_payload import (
    OptionalStringArrayPayloadValueCodec,
    codemod_payload_field,
)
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
from nominal_refactor_advisor.patterns import PatternId
from nominal_refactor_advisor.refactors.class_overlap import (
    OverlapClass,
    source_rewrite_target,
)
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    reindent_source_lines,
)
from nominal_refactor_advisor.refactors.collapse_protocol import (
    _AllExportFinder,
    _AtomicUnwrapExprProbe,
    _StringLiteralProbe,
    _apply_range_replacements_edits,
    _import_from_remaining_line,
    _import_matches_module,
    _line_byte_starts,
    _mro_member_sets_for_class,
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
    return reindent_source_lines(text.splitlines(keepends=True), owner_indent)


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
) -> list[tuple[str, int, str, str]]:
    """Find all references to `wrapper_name` across `snapshot`.

    Returns `(file_path, lineno, old_line, new_line)` edits when every single reference
    is a single-line direct `Wrapper(owner[, arg]).method(...)` call; otherwise raises
    `NeedsInput(PROOF)`.
    """
    replacements_by_line: dict[tuple[str, int], list[tuple[int, int, str]]] = {}
    for parsed in snapshot.parsed_modules:
        if wrapper_name not in parsed.source:
            continue
        file_path = parsed.file_path
        src_lines = parsed.source.splitlines(keepends=True)
        # Collect parent map so we can verify every `Name(wrapper_name)` is part of a
        # direct `Wrapper(...).method(...)` call.
        tree = parsed.module
        if not isinstance(tree, ast.Module):
            continue
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(tree):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                if file_path == wrapper_file_path and node.name == wrapper_name:
                    continue
            if isinstance(node, ast.ImportFrom):
                if any(a.name == wrapper_name or a.asname == wrapper_name for a in node.names):
                    raise NeedsInput(
                        f"`{wrapper_name}` is imported in `{file_path}`; reconcile cross-module callers manually.",
                        NeededInput.PROOF,
                    )
                continue
            if isinstance(node, ast.Constant) and node.value == wrapper_name:
                raise NeedsInput(
                    f"`{wrapper_name}` appears as a string/export literal in `{file_path}`.",
                    NeededInput.PROOF,
                )
            if not (isinstance(node, ast.Name) and node.id == wrapper_name):
                continue
            ctor_call = parents.get(node)
            if not (isinstance(ctor_call, ast.Call) and ctor_call.func is node):
                raise NeedsInput(
                    f"`{wrapper_name}` is referenced outside a direct constructor call at `{file_path}:{node.lineno}`.",
                    NeededInput.PROOF,
                )
            if ctor_call.keywords or len(ctor_call.args) != expected_ctor_args:
                raise NeedsInput(
                    f"`{wrapper_name}(...)` call at `{file_path}:{ctor_call.lineno}` uses keywords or unexpected arity.",
                    NeededInput.PROOF,
                )
            attr_node = parents.get(ctor_call)
            if not (
                isinstance(attr_node, ast.Attribute)
                and attr_node.value is ctor_call
                and attr_node.attr in method_names
            ):
                raise NeedsInput(
                    f"`{wrapper_name}(...)` instance at `{file_path}:{ctor_call.lineno}` is stored or passed rather than immediately invoked.",
                    NeededInput.PROOF,
                )
            outer_call = parents.get(attr_node)
            if not (isinstance(outer_call, ast.Call) and outer_call.func is attr_node):
                raise NeedsInput(
                    f"`{wrapper_name}(...).{attr_node.attr}` at `{file_path}:{attr_node.lineno}` is not immediately called.",
                    NeededInput.PROOF,
                )
            if outer_call.lineno != outer_call.end_lineno:
                raise NeedsInput(
                    f"multi-line `{wrapper_name}(...).{attr_node.attr}(...)` call at `{file_path}:{outer_call.lineno}` requires manual inline.",
                    NeededInput.PROOF,
                )
            end_col = outer_call.end_col_offset
            if end_col is None:
                raise NeedsInput(
                    f"missing column span for `{wrapper_name}` call at `{file_path}:{outer_call.lineno}`.",
                    NeededInput.PROOF,
                )
            owner_src = ast.unparse(ctor_call.args[0])
            call_args = [ast.unparse(a) for a in outer_call.args]
            call_kws = [
                f"{kw.arg}={ast.unparse(kw.value)}" if kw.arg else f"**{ast.unparse(kw.value)}"
                for kw in outer_call.keywords
            ]
            if expected_ctor_args == 2:
                bound_arg_src = ast.unparse(ctor_call.args[1])
                all_args = [bound_arg_src, *call_args, *call_kws]
            else:
                all_args = [*call_args, *call_kws]
            replacement = f"{owner_src}.{attr_node.attr}({', '.join(all_args)})"
            replacements_by_line.setdefault((file_path, outer_call.lineno), []).append(
                (outer_call.col_offset, end_col, replacement)
            )

    edits: list[tuple[str, int, str, str]] = []
    for (file_path, lineno), spans in sorted(replacements_by_line.items()):
        line = snapshot.sources_by_file_path[file_path].splitlines(keepends=True)[lineno - 1]
        new_line = line
        for start_col, end_col, repl in sorted(spans, reverse=True):
            new_line = new_line[:start_col] + repl + new_line[end_col:]
        edits.append((file_path, lineno, line, new_line))
    return edits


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
        if owner.file_path != wrapper.file_path:
            raise NeedsInput(
                f"wrapper `{wrapper.qualname}` and owner `{owner.qualname}` are in different files.",
                NeededInput.PROOF,
            )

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
        call_edits = _find_direct_wrapper_calls(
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
        return tuple(edits)


def _apply_ranges_to_byte_span(
    full_bytes: bytes,
    starts: Sequence[int],
    span_start: int,
    span_end: int,
    ranges: Sequence[tuple[int, int, int, int, str]],
) -> str:
    """Apply UTF-8 AST range replacements inside `[span_start, span_end)`."""
    chunk = full_bytes[span_start:span_end]
    rel_edits: list[tuple[int, int, bytes]] = []
    for ln0, c0, ln1, c1, repl in ranges:
        abs0 = starts[ln0 - 1] + c0
        abs1 = starts[ln1 - 1] + c1
        if abs0 < span_start or abs1 > span_end:
            continue
        rel_edits.append((abs0 - span_start, abs1 - span_start, repl.encode("utf-8")))
    for rel0, rel1, repl_b in sorted(
        rel_edits, key=lambda item: (item[0], item[1]), reverse=True
    ):
        chunk = chunk[:rel0] + repl_b + chunk[rel1:]
    return chunk.decode("utf-8")


def _find_arg_separator_comma(
    full_bytes: bytes,
    start_byte: int,
    limit_byte: int,
) -> int:
    """Locate the comma separating arg0 from remaining arguments, skipping comments."""
    idx = start_byte
    while idx < limit_byte:
        byte = full_bytes[idx]
        if byte == ord("#"):
            nl = full_bytes.find(b"\n", idx, limit_byte)
            if nl == -1:
                return -1
            idx = nl + 1
            continue
        if byte == ord(","):
            return idx
        idx += 1
    return -1


def _skip_inline_spaces_after_comma(full_bytes: bytes, pos: int, limit: int) -> int:
    """Trim spaces/tabs right after `,` when the next token is on the same line."""
    cursor = pos
    while cursor < limit and full_bytes[cursor] in (ord(" "), ord("\t")):
        cursor += 1
    if cursor < limit and full_bytes[cursor] in (ord("\n"), ord("\r"), ord("#")):
        return pos
    return cursor


def _first_positional_arg(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> ast.arg | None:
    if fn.args.posonlyargs:
        return fn.args.posonlyargs[0]
    if fn.args.args:
        return fn.args.args[0]
    return None


def _first_arg_has_default(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    total_pos = len(fn.args.posonlyargs) + len(fn.args.args)
    return len(fn.args.defaults) >= total_pos


def _all_parameter_names(args: ast.arguments) -> set[str]:
    names: set[str] = {arg.arg for arg in args.posonlyargs}
    names.update(arg.arg for arg in args.args)
    names.update(arg.arg for arg in args.kwonlyargs)
    names.update(arg.arg for arg in variadic_parameters(args))
    return names


def _is_dunder_name(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


class _ExprShapeProbe(ast.NodeVisitor):
    """Single-dispatch AST shape probe (starred, pass, func def, receiver annotation)."""

    def __init__(self) -> None:
        self._is_starred = False
        self._is_pass = False
        self._is_func_def = False
        self._ann_name = ""

    def is_starred(self, expr: ast.expr) -> bool:
        self._is_starred = False
        self.visit(expr)
        return self._is_starred

    def is_pass_stmt(self, stmt: ast.stmt) -> bool:
        self._is_pass = False
        self.visit(stmt)
        return self._is_pass

    def is_func_def(self, stmt: ast.stmt) -> bool:
        self._is_func_def = False
        self.visit(stmt)
        return self._is_func_def

    def annotation_receiver_name(self, expr: ast.expr) -> str:
        self._ann_name = ""
        self.visit(expr)
        return self._ann_name

    def visit_Starred(self, node: ast.Starred) -> None:
        del node
        self._is_starred = True

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self._is_pass = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        del node
        self._is_func_def = True

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        del node
        self._is_func_def = True

    def visit_Name(self, node: ast.Name) -> None:
        self._ann_name = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._ann_name = node.attr

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> None:
        if _StringLiteralProbe.is_string(node):
            raw = str(node.value).strip()
            head = raw.split("[", 1)[0].strip()
            leaf = head.rsplit(".", 1)[-1]
            if leaf.isidentifier():
                self._ann_name = leaf

    def generic_visit(self, node: ast.AST) -> None:
        return


class _DottedChainProbe(ast.NodeVisitor):
    """Extract a pure `a.b.c` identifier chain from an AST expression."""

    def __init__(self) -> None:
        self._parts: list[str] = []
        self._valid = True

    def chain_of(self, expr: ast.expr) -> tuple[str, ...]:
        self._parts = []
        self._valid = True
        self.visit(expr)
        if not self._valid:
            return ()
        return tuple(self._parts)

    def visit_Name(self, node: ast.Name) -> None:
        self._parts.append(node.id)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.visit(node.value)
        if self._valid:
            self._parts.append(node.attr)

    def generic_visit(self, node: ast.AST) -> None:
        del node
        self._valid = False


class _TargetNameCollector(ast.NodeVisitor):
    """Collect assigned identifier names from an assignment/loop target expression."""

    def __init__(self) -> None:
        self._names: set[str] = set()

    def names_of(self, target: ast.AST) -> set[str]:
        self._names = set()
        self.visit(target)
        return self._names

    def visit_Name(self, node: ast.Name) -> None:
        self._names.add(node.id)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_List(self, node: ast.List) -> None:
        for elt in node.elts:
            self.visit(elt)

    def visit_Starred(self, node: ast.Starred) -> None:
        self.visit(node.value)

    def generic_visit(self, node: ast.AST) -> None:
        return


class _LocalScopeBindingCollector(ast.NodeVisitor):
    """Collect locally bound names within a single Python lexical block (excluding nested defs/classes)."""

    def __init__(self) -> None:
        self._bound: set[str] = set()
        self._excluded: set[str] = set()
        self._targets = _TargetNameCollector()

    def bindings_of(self, stmts: Sequence[ast.stmt]) -> set[str]:
        self._bound = set()
        self._excluded = set()
        for stmt in stmts:
            self.visit(stmt)
        return self._bound - self._excluded

    def visit_Global(self, node: ast.Global) -> None:
        self._excluded.update(node.names)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._excluded.update(node.names)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._bound.add(node.target.id)
        self.visit(node.value)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            self._bound.update(self._targets.names_of(target))
        self.visit(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._bound.update(self._targets.names_of(node.target))
        for val in optional_values(node):
            self.visit(val)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self._bound.update(self._targets.names_of(node.target))
        self.visit(node.value)

    def visit_Delete(self, node: ast.Delete) -> None:
        for target in node.targets:
            self._bound.update(self._targets.names_of(target))

    def visit_For(self, node: ast.For) -> None:
        self._bound.update(self._targets.names_of(node.target))
        self.generic_visit(node)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        self._bound.update(self._targets.names_of(node.target))
        self.generic_visit(node)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            if item.optional_vars is not None:
                self._bound.update(self._targets.names_of(item.optional_vars))
        self.generic_visit(node)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        for item in node.items:
            if item.optional_vars is not None:
                self._bound.update(self._targets.names_of(item.optional_vars))
        self.generic_visit(node)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        self._bound.update(capture_names(node))
        self.generic_visit(node)

    def visit_MatchAs(self, node: ast.MatchAs) -> None:
        self._bound.update(capture_names(node))
        self.generic_visit(node)

    def visit_MatchStar(self, node: ast.MatchStar) -> None:
        self._bound.update(capture_names(node))

    def visit_MatchMapping(self, node: ast.MatchMapping) -> None:
        self._bound.update(capture_names(node))
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self._bound.add(alias.asname or alias.name.split(".", 1)[0])

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self._bound.add(alias.asname or alias.name)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._bound.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._bound.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._bound.add(node.name)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        del node


class _FreeFunctionModuleInspector(ast.NodeVisitor):
    """Inspect a module's top-level functions, top-level bindings, and imports of `owner_module`."""

    def __init__(
        self,
        module_name: str = "",
        is_package_init: bool = False,
        owner_module: str = "",
        wanted_names: frozenset[str] = frozenset(),
    ) -> None:
        self._module_name = module_name
        self._is_package_init = is_package_init
        self._owner_module = owner_module
        self._wanted_names = wanted_names
        self._depth = 0
        self._targets = _TargetNameCollector()
        self.top_funcs: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self.top_bound_names: set[str] = set()
        self.from_imports_to_prune: list[ast.ImportFrom] = []
        self.direct_aliases: dict[str, str] = {}
        self.module_aliases: dict[str, str] = {}
        self.single_alias_module_imports: dict[str, ast.Import | ast.ImportFrom] = {}
        self.dotted_chains: set[tuple[str, ...]] = set()
        self.refusal = ""

    def inspect_module(self, tree: ast.Module) -> None:
        self._depth = 0
        for stmt in tree.body:
            self.visit(stmt)
            if self.refusal:
                return

    def _resolve_import_from(self, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if node.level == 0:
            return base
        parts = self._module_name.split(".")
        strip = node.level - 1 if self._is_package_init else node.level
        parent_parts = parts[: max(len(parts) - strip, 0)]
        if base:
            return ".".join((*parent_parts, base))
        return ".".join(parent_parts)

    def _visit_nested_block(self, node: ast.AST) -> None:
        self._depth += 1
        self.generic_visit(node)
        self._depth -= 1

    def visit_Assign(self, node: ast.Assign) -> None:
        if self._depth == 0:
            for target in node.targets:
                self.top_bound_names.update(self._targets.names_of(target))
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self._depth == 0:
            self.top_bound_names.update(self._targets.names_of(node.target))
        self.generic_visit(node)

    def _handle_func_def(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if self._depth == 0:
            self.top_funcs.append(node)
            self.top_bound_names.add(node.name)
        self._visit_nested_block(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._handle_func_def(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._handle_func_def(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self._depth == 0:
            self.top_bound_names.add(node.name)
        self._visit_nested_block(node)

    visit_If = _visit_nested_block
    visit_For = _visit_nested_block
    visit_AsyncFor = _visit_nested_block
    visit_While = _visit_nested_block
    visit_With = _visit_nested_block
    visit_AsyncWith = _visit_nested_block
    visit_Try = _visit_nested_block
    visit_TryStar = _visit_nested_block
    visit_ExceptHandler = _visit_nested_block
    visit_Match = _visit_nested_block

    def visit_Import(self, node: ast.Import) -> None:
        if not self._owner_module:
            return
        for alias in node.names:
            if not _import_matches_module(alias.name, self._owner_module):
                continue
            if self._depth > 0:
                self.refusal = (
                    f"non-top-level import of `{alias.name}` at line {node.lineno} "
                    f"cannot be rewritten safely."
                )
                return
            if alias.asname:
                self.module_aliases[alias.asname] = self._owner_module
                if len(node.names) == 1:
                    self.single_alias_module_imports[alias.asname] = node
            else:
                parts = tuple(alias.name.split("."))
                if len(parts) == 1:
                    self.module_aliases[parts[0]] = self._owner_module
                    if len(node.names) == 1:
                        self.single_alias_module_imports[parts[0]] = node
                else:
                    self.dotted_chains.add(parts)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if not self._owner_module:
            return
        resolved = self._resolve_import_from(node)
        if _import_matches_module(resolved, self._owner_module):
            matched_wanted = [
                alias for alias in node.names if alias.name in self._wanted_names
            ]
            if any(alias.name == "*" for alias in node.names):
                self.refusal = (
                    f"wildcard import from `{resolved}` at line {node.lineno} "
                    f"blocks proving callers of moved functions."
                )
                return
            if not matched_wanted:
                return
            if self._depth > 0:
                names_txt = ", ".join(alias.name for alias in matched_wanted)
                self.refusal = (
                    f"non-top-level import of `{names_txt}` at line {node.lineno} "
                    f"cannot be rewritten safely."
                )
                return
            self.from_imports_to_prune.append(node)
            for alias in matched_wanted:
                bound = alias.asname or alias.name
                self.direct_aliases[bound] = alias.name
            return
        if not resolved:
            return
        for alias in node.names:
            if alias.name == "*":
                continue
            sub_mod = f"{resolved}.{alias.name}"
            if not _import_matches_module(sub_mod, self._owner_module):
                continue
            if self._depth > 0:
                self.refusal = (
                    f"non-top-level module import of `{sub_mod}` at line {node.lineno} "
                    f"cannot be rewritten safely."
                )
                return
            bound = alias.asname or alias.name
            self.module_aliases[bound] = self._owner_module
            if len(node.names) == 1:
                self.single_alias_module_imports[bound] = node


class _MovedFunctionScopeRewriter(ast.NodeVisitor):
    """Scope-aware AST rewriter for moved free-function bodies and caller modules."""

    def __init__(
        self,
        *,
        file_path: str,
        source: str,
        direct_aliases: dict[str, str],
        module_aliases: dict[str, str],
        dotted_chains: frozenset[tuple[str, ...]],
        first_params_by_method: dict[str, str],
        excluded_func_ids: frozenset[int] = frozenset(),
        rename_param: str = "",
        check_strings: frozenset[str] = frozenset(),
        owner_qualname: str = "",
        owner_end_lineno: int = 0,
    ) -> None:
        self._file_path = file_path
        src_lines_bytes = tuple(
            line.encode("utf-8") for line in source.splitlines(keepends=True)
        )
        self._starts = _line_byte_starts(src_lines_bytes)
        self._full_bytes = b"".join(src_lines_bytes)
        self._direct_aliases = direct_aliases
        self._module_aliases = module_aliases
        self._dotted_chains = dotted_chains
        self._first_params_by_method = first_params_by_method
        self._excluded_func_ids = excluded_func_ids
        self._rename_param = rename_param
        self._check_strings = check_strings
        self._owner_qualname = owner_qualname
        self._owner_root = owner_qualname.split(".", 1)[0] if owner_qualname else ""
        self._owner_end_lineno = owner_end_lineno
        self._deferred_depth = 0
        self._scope_stack: list[set[str]] = []
        self._active_range_stack: list[list[tuple[int, int, int, int, str]]] = [[]]
        self._shape = _ExprShapeProbe()
        self._chains = _DottedChainProbe()
        self._targets = _TargetNameCollector()
        self._scope_bindings = _LocalScopeBindingCollector()
        self.module_alias_other_refs: set[str] = set()
        self.rewritten_module_aliases: set[str] = set()
        self.refusal = ""

    def replacements(self) -> list[tuple[int, int, int, int, str]]:
        return list(self._active_range_stack[0])

    def _is_shadowed(self, name: str) -> bool:
        return any(name in scope for scope in self._scope_stack)

    def _matching_module_alias(self, expr: ast.expr) -> str:
        chain = self._chains.chain_of(expr)
        if not chain:
            return ""
        root = chain[0]
        if self._is_shadowed(root):
            return ""
        if len(chain) == 1 and root in self._module_aliases:
            return root
        if chain in self._dotted_chains:
            return ".".join(chain)
        return ""

    def _resolve_moved_call_method(self, func_expr: ast.expr) -> tuple[str, str]:
        """Return `(canonical_method_name, module_alias_used)` if `func_expr` calls a moved function."""
        direct_name = _CollapseAstProbe().name_id(func_expr)
        if direct_name is not None:
            if direct_name in self._direct_aliases and not self._is_shadowed(direct_name):
                return self._direct_aliases[direct_name], ""
            return "", ""
        chain = self._chains.chain_of(func_expr)
        if len(chain) < 2:
            return "", ""
        attr_name = chain[-1]
        if attr_name not in self._first_params_by_method:
            return "", ""
        prefix = chain[:-1]
        if self._is_shadowed(prefix[0]):
            return "", ""
        if len(prefix) == 1 and prefix[0] in self._module_aliases:
            return attr_name, prefix[0]
        if prefix in self._dotted_chains:
            return attr_name, ".".join(prefix)
        return "", ""

    def visit_Constant(self, node: ast.Constant) -> None:
        if self.refusal:
            return
        if _StringLiteralProbe.is_string(node) and node.value in self._check_strings:
            self.refusal = (
                f"free function `{node.value}` is exported or referenced as a string literal "
                f"at `{self._file_path}:{node.lineno}`."
            )

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        if self.refusal or not self._rename_param:
            return
        if self._rename_param in node.names:
            self.refusal = (
                f"nested `nonlocal {self._rename_param}` at `{self._file_path}:{node.lineno}` "
                f"blocks renaming parameter `{self._rename_param}` to `self`."
            )
            return
        if self._rename_param != "self" and "self" in node.names:
            self.refusal = (
                f"nested `nonlocal self` at `{self._file_path}:{node.lineno}` "
                f"collides with promoted receiver `self`."
            )

    def visit_Name(self, node: ast.Name) -> None:
        if self.refusal:
            return
        if self._rename_param:
            if node.id == self._rename_param and not self._is_shadowed(self._rename_param):
                if not _CollapseAstProbe().is_load_ctx(node.ctx):
                    self.refusal = (
                        f"owner parameter `{self._rename_param}` is rebound at "
                        f"`{self._file_path}:{node.lineno}`."
                    )
                    return
                if self._rename_param != "self" and self._is_shadowed("self"):
                    self.refusal = (
                        f"owner parameter `{self._rename_param}` is captured inside a nested "
                        f"scope shadowing `self` at `{self._file_path}:{node.lineno}`."
                    )
                    return
                end_ln = node.end_lineno
                end_col = node.end_col_offset
                if end_ln is None or end_col is None:
                    self.refusal = (
                        f"missing source span for `{node.id}` at `{self._file_path}:{node.lineno}`."
                    )
                    return
                self._active_range_stack[-1].append(
                    (node.lineno, node.col_offset, end_ln, end_col, "self")
                )
                return
            if self._rename_param != "self" and node.id == "self":
                if not self._is_shadowed("self"):
                    self.refusal = (
                        f"identifier `self` is already used at `{self._file_path}:{node.lineno}`."
                    )
                    return
        if node.id in self._direct_aliases and not self._is_shadowed(node.id):
            if self._try_rewrite_first_class_name(node):
                return
            self.refusal = (
                f"`{node.id}` is used as a first-class value at `{self._file_path}:{node.lineno}`."
            )
            return
        if node.id in self._module_aliases and not self._is_shadowed(node.id):
            self.module_alias_other_refs.add(node.id)

    def _try_rewrite_first_class_name(self, node: ast.Name) -> bool:
        """Rewrite a same-module first-class `Load` ref `fn` -> `Owner.fn` when `Owner` is bound."""
        if not self._owner_qualname or self._is_shadowed(self._owner_root):
            return False
        if not _CollapseAstProbe().is_load_ctx(node.ctx):
            return False
        if self._deferred_depth <= 0 and node.lineno <= self._owner_end_lineno:
            return False
        end_ln = node.end_lineno
        end_col = node.end_col_offset
        if end_ln is None or end_col is None:
            return False
        method_name = self._direct_aliases[node.id]
        self._active_range_stack[-1].append(
            (node.lineno, node.col_offset, end_ln, end_col, f"{self._owner_qualname}.{method_name}")
        )
        return True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.refusal:
            return
        if node.attr in self._first_params_by_method:
            if self._matching_module_alias(node.value):
                self.refusal = (
                    f"`{node.attr}` is accessed as a first-class attribute at "
                    f"`{self._file_path}:{node.lineno}`."
                )
                return
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        if self.refusal:
            return
        method_name, mod_alias = self._resolve_moved_call_method(node.func)
        if not method_name:
            self.generic_visit(node)
            return
        if not node.args:
            self.refusal = (
                f"`{method_name}(...)` call at `{self._file_path}:{node.lineno}` "
                f"does not pass the owner positionally."
            )
            return
        arg0 = node.args[0]
        if self._shape.is_starred(arg0):
            self.refusal = (
                f"`{method_name}(*...)` call at `{self._file_path}:{node.lineno}` "
                f"uses starred positional arguments."
            )
            return
        expected_first = self._first_params_by_method[method_name]
        for kw in node.keywords:
            if kw.arg == expected_first:
                self.refusal = (
                    f"`{method_name}(...)` call at `{self._file_path}:{node.lineno}` "
                    f"passes `{expected_first}=` by keyword."
                )
                return
        call_end_ln = node.end_lineno
        call_end_col = node.end_col_offset
        arg0_end_ln = arg0.end_lineno
        arg0_end_col = arg0.end_col_offset
        if call_end_ln is None or call_end_col is None:
            self.refusal = (
                f"missing column span for `{method_name}` call at `{self._file_path}:{node.lineno}`."
            )
            return
        if arg0_end_ln is None or arg0_end_col is None:
            self.refusal = (
                f"missing receiver span for `{method_name}` call at `{self._file_path}:{node.lineno}`."
            )
            return

        self._active_range_stack.append([])
        for arg in node.args:
            self.visit(arg)
            if self.refusal:
                self._active_range_stack.pop()
                return
        for kw in node.keywords:
            self.visit(kw.value)
            if self.refusal:
                self._active_range_stack.pop()
                return
        inner_ranges = self._active_range_stack.pop()

        arg0_start_byte = self._starts[arg0.lineno - 1] + arg0.col_offset
        arg0_end_byte = self._starts[arg0_end_ln - 1] + arg0_end_col
        recv_src = _apply_ranges_to_byte_span(
            self._full_bytes,
            self._starts,
            arg0_start_byte,
            arg0_end_byte,
            inner_ranges,
        )
        needs_parens = not _AtomicUnwrapExprProbe.is_atomic(arg0)
        if not needs_parens and recv_src.isdecimal():
            needs_parens = True
        if needs_parens:
            recv_src = f"({recv_src})"

        rest_src = ""
        if len(node.args) > 1 or node.keywords:
            first_rest: ast.expr | ast.keyword = (
                node.args[1] if len(node.args) > 1 else node.keywords[0]
            )
            first_rest_start = self._starts[first_rest.lineno - 1] + first_rest.col_offset
            comma_idx = _find_arg_separator_comma(
                self._full_bytes, arg0_end_byte, first_rest_start
            )
            if comma_idx < 0:
                self.refusal = (
                    f"could not locate argument separator in `{method_name}(...)` call "
                    f"at `{self._file_path}:{node.lineno}`."
                )
                return
            call_end_byte = self._starts[call_end_ln - 1] + call_end_col
            rest_start_byte = _skip_inline_spaces_after_comma(
                self._full_bytes, comma_idx + 1, call_end_byte - 1
            )
            rest_src = _apply_ranges_to_byte_span(
                self._full_bytes,
                self._starts,
                rest_start_byte,
                call_end_byte - 1,
                inner_ranges,
            )

        if mod_alias:
            self.rewritten_module_aliases.add(mod_alias)
        self._active_range_stack[-1].append(
            (
                node.lineno,
                node.col_offset,
                call_end_ln,
                call_end_col,
                f"{recv_src}.{method_name}({rest_src})",
            )
        )

    def _visit_func_signature_in_enclosing_scope(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        all_params = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *variadic_parameters(node.args),
        )
        for arg in all_params:
            for ann in declared_annotations(arg):
                self.visit(ann)
        for ret_ann in declared_annotations(node):
            self.visit(ret_ann)

    def _visit_nested_func(
        self, node: ast.FunctionDef | ast.AsyncFunctionDef
    ) -> None:
        if self.refusal:
            return
        if id(node) in self._excluded_func_ids:
            return
        self._visit_func_signature_in_enclosing_scope(node)
        if self.refusal:
            return
        local_scope = _all_parameter_names(node.args)
        local_scope.update(self._scope_bindings.bindings_of(node.body))
        self._scope_stack.append(local_scope)
        self._deferred_depth += 1
        for stmt in node.body:
            self.visit(stmt)
            if self.refusal:
                break
        self._deferred_depth -= 1
        self._scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_nested_func(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_nested_func(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        if self.refusal:
            return
        for default in node.args.defaults:
            self.visit(default)
        for kw_default in node.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        self._scope_stack.append(_all_parameter_names(node.args))
        self._deferred_depth += 1
        self.visit(node.body)
        self._deferred_depth -= 1
        self._scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.refusal:
            return
        for dec in node.decorator_list:
            self.visit(dec)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw.value)
        if self.refusal:
            return
        class_bindings = self._scope_bindings.bindings_of(node.body)
        for stmt in node.body:
            # Methods inside a class do not see class-body assignments in Python lexical scope.
            if self._shape.is_func_def(stmt):
                self.visit(stmt)
            else:
                self._scope_stack.append(class_bindings)
                self.visit(stmt)
                self._scope_stack.pop()
            if self.refusal:
                return

    def _visit_comprehension(
        self,
        generators: Sequence[ast.comprehension],
        *body_exprs: ast.expr,
    ) -> None:
        if self.refusal:
            return
        if not generators:
            for expr in body_exprs:
                self.visit(expr)
            return
        self.visit(generators[0].iter)
        if self.refusal:
            return
        comp_scope: set[str] = set()
        self._scope_stack.append(comp_scope)
        for idx, gen in enumerate(generators):
            if idx > 0:
                self.visit(gen.iter)
                if self.refusal:
                    self._scope_stack.pop()
                    return
            comp_scope.update(self._targets.names_of(gen.target))
            for cond in gen.ifs:
                self.visit(cond)
                if self.refusal:
                    self._scope_stack.pop()
                    return
        for expr in body_exprs:
            self.visit(expr)
            if self.refusal:
                break
        self._scope_stack.pop()

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._visit_comprehension(node.generators, node.elt)

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension(node.generators, node.key, node.value)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if self.refusal:
            return
        for exc_type in exception_types(node):
            self.visit(exc_type)
        if self.refusal:
            return
        bound = capture_names(node)
        if bound:
            self._scope_stack.append(set(bound))
            for stmt in node.body:
                self.visit(stmt)
                if self.refusal:
                    break
            self._scope_stack.pop()
            return
        for stmt in node.body:
            self.visit(stmt)
            if self.refusal:
                return

    @classmethod
    def scan_module(
        cls,
        tree: ast.Module,
        *,
        file_path: str,
        source: str,
        direct_aliases: dict[str, str],
        module_aliases: dict[str, str],
        dotted_chains: frozenset[tuple[str, ...]],
        first_params_by_method: dict[str, str],
        excluded_func_ids: frozenset[int] = frozenset(),
        check_strings: frozenset[str] = frozenset(),
        owner_qualname: str = "",
        owner_end_lineno: int = 0,
    ) -> _MovedFunctionScopeRewriter:
        rewriter = cls(
            file_path=file_path,
            source=source,
            direct_aliases=direct_aliases,
            module_aliases=module_aliases,
            dotted_chains=dotted_chains,
            first_params_by_method=first_params_by_method,
            excluded_func_ids=excluded_func_ids,
            check_strings=check_strings,
            owner_qualname=owner_qualname,
            owner_end_lineno=owner_end_lineno,
        )
        rewriter.visit(tree)
        return rewriter

    def rewrite_moved_function_lines(
        self,
        fn: ast.FunctionDef | ast.AsyncFunctionDef,
        first_arg: ast.arg,
        owner_indent: str,
    ) -> list[str]:
        """Rewrite `fn` into a method on `owner` using exact UTF-8 AST spans."""
        other_params = _all_parameter_names(fn.args) - {first_arg.arg}
        if first_arg.arg != "self" and "self" in other_params:
            raise NeedsInput(
                f"`{fn.name}` already has a parameter named `self`.",
                NeededInput.PROOF,
            )
        arg_end_ln = first_arg.end_lineno
        arg_end_col = first_arg.end_col_offset
        if arg_end_ln is None or arg_end_col is None:
            raise NeedsInput(
                f"missing source span for first parameter of `{fn.name}`.",
                NeededInput.PROOF,
            )
        self._active_range_stack[0].append(
            (first_arg.lineno, first_arg.col_offset, arg_end_ln, arg_end_col, "self")
        )
        for default in fn.args.defaults:
            self.visit(default)
        for kw_default in fn.args.kw_defaults:
            if kw_default is not None:
                self.visit(kw_default)
        if self.refusal:
            raise NeedsInput(self.refusal, NeededInput.PROOF)
        self._deferred_depth += 1
        for stmt in fn.body:
            self.visit(stmt)
            if self.refusal:
                self._deferred_depth -= 1
                raise NeedsInput(self.refusal, NeededInput.PROOF)
        self._deferred_depth -= 1
        f_start, f_end = _node_line_bounds(fn)
        span_start = self._starts[f_start - 1]
        span_end = self._starts[f_end]
        rewritten = _apply_ranges_to_byte_span(
            self._full_bytes,
            self._starts,
            span_start,
            span_end,
            self._active_range_stack[0],
        )
        return reindent_source_lines(rewritten.splitlines(keepends=True), owner_indent)


def _rewrite_free_func_to_method(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_file_path: str,
    owner_source: str,
    first_arg: ast.arg,
    owner_indent: str,
    direct_aliases: dict[str, str],
    first_params_by_method: dict[str, str],
    check_strings: frozenset[str],
    owner_qualname: str = "",
    owner_end_lineno: int = 0,
) -> list[str]:
    """Rewrite top-level `def fn(obj: Owner, ...)` into `def fn(self, ...)` with AST spans."""
    rewriter = _MovedFunctionScopeRewriter(
        file_path=owner_file_path,
        source=owner_source,
        direct_aliases=direct_aliases,
        module_aliases={},
        dotted_chains=frozenset(),
        first_params_by_method=first_params_by_method,
        rename_param=first_arg.arg,
        check_strings=check_strings,
        owner_qualname=owner_qualname,
        owner_end_lineno=owner_end_lineno,
    )
    return rewriter.rewrite_moved_function_lines(fn, first_arg, owner_indent)


def _owner_lineage_and_subclass_members(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
) -> tuple[frozenset[str], frozenset[str]]:
    """Return `(mro_members, subclass_members)` for `owner` across ancestors and descendants."""
    index = snapshot.overlap_class_index
    mro_members, _ = _mro_member_sets_for_class(index, owner.symbol)
    owner_members = set(mro_members)
    owner_members.update(_declared_member_names(owner.node))
    subclass_members: set[str] = set()
    for desc_sym in index.descendant_symbols(owner.symbol):
        desc = index.classes_by_symbol.get(desc_sym)
        if desc is None:
            continue
        subclass_members.update(desc.method_names)
        for decl in desc.direct_member_declarations:
            subclass_members.add(decl.name)
        for body_decl in desc.body_declarations:
            subclass_members.add(body_decl.name)
        dc_fields = index.standard_dataclass_field_names(desc_sym)
        if dc_fields is not None:
            subclass_members.update(dc_fields)
    return frozenset(owner_members), frozenset(subclass_members)


@dataclass(frozen=True, kw_only=True)
class MoveFreeFunctionsToOwnerOperation(RepositorySourceReprovedOperation):
    """Move a module's receiver-typed free-function cluster onto its owner class."""

    function_names: tuple[str, ...] = codemod_payload_field(
        OptionalStringArrayPayloadValueCodec(),
        default=(),
    )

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

        owner_tree = _CollapseAstProbe().as_module(owner_pm.module)
        if owner_tree is None:
            raise NeedsInput(
                f"source module `{owner.file_path}` has no parsed AST module.",
                NeededInput.PROOF,
            )

        owner_inspector = _FreeFunctionModuleInspector(
            module_name=owner_pm.module_name,
            is_package_init=owner.file_path.endswith("__init__.py"),
        )
        owner_inspector.inspect_module(owner_tree)

        shape_probe = _ExprShapeProbe()
        if self.function_names:
            wanted_set = frozenset(self.function_names)
            funcs = [fn for fn in owner_inspector.top_funcs if fn.name in wanted_set]
            if len(funcs) != len(wanted_set) or not funcs:
                raise NeedsInput(
                    f"free-function cluster is not co-located with owner `{owner.qualname}` in `{owner.file_path}`.",
                    NeededInput.PROOF,
                )
        else:
            funcs = []
            for fn in owner_inspector.top_funcs:
                if fn.decorator_list or _is_dunder_name(fn.name):
                    continue
                first_arg = _first_positional_arg(fn)
                if first_arg is None:
                    continue
                first_anns = declared_annotations(first_arg)
                if not first_anns:
                    continue
                if shape_probe.annotation_receiver_name(first_anns[0]) == owner.facts.simple_name:
                    funcs.append(fn)
            if not funcs:
                raise NeedsInput(
                    f"no undecorated top-level functions taking `{owner.facts.simple_name}` as parameter 1 "
                    f"found in `{owner.file_path}`.",
                    NeededInput.PROOF,
                )

        wanted = frozenset(fn.name for fn in funcs)
        owner_all = _AllExportFinder.in_module(owner_tree)
        exported = sorted(wanted & frozenset(owner_all.all_names))
        if exported:
            raise NeedsInput(
                f"free function `{exported[0]}` is exported in `__all__` of `{owner.file_path}`.",
                NeededInput.PROOF,
            )

        first_args_by_name: dict[str, ast.arg] = {}
        first_params_by_method: dict[str, str] = {}
        for fn in funcs:
            if fn.decorator_list:
                raise NeedsInput(
                    f"decorated free function `{fn.name}` cannot be moved onto `{owner.qualname}`.",
                    NeededInput.PROOF,
                )
            first_arg = _first_positional_arg(fn)
            if first_arg is None:
                raise NeedsInput(
                    f"`{fn.name}` has no positional owner parameter.",
                    NeededInput.PROOF,
                )
            if _first_arg_has_default(fn):
                raise NeedsInput(
                    f"`{fn.name}` has a default value on its first parameter `{first_arg.arg}`.",
                    NeededInput.PROOF,
                )
            first_args_by_name[fn.name] = first_arg
            first_params_by_method[fn.name] = first_arg.arg

        mro_members, subclass_members = _owner_lineage_and_subclass_members(snapshot, owner)
        mro_collisions = [fn.name for fn in funcs if fn.name in mro_members]
        if mro_collisions:
            raise NeedsInput(
                f"`{owner.qualname}` (or an ancestor in its MRO) already defines {', '.join(mro_collisions)}.",
                NeededInput.PROOF,
            )
        sub_collisions = [fn.name for fn in funcs if fn.name in subclass_members]
        if sub_collisions:
            raise NeedsInput(
                f"a subclass of `{owner.qualname}` already defines {', '.join(sub_collisions)}.",
                NeededInput.PROOF,
            )

        # Rewrite each moved function body (including intra-cluster calls to moved functions).
        direct_in_owner = {name: name for name in wanted}
        owner_indent = " " * (owner.node.col_offset + 4)
        owner_end_lineno = owner.node.end_lineno or owner.node.lineno
        folded_blocks: list[list[str]] = []
        for fn in funcs:
            folded_blocks.append(
                _rewrite_free_func_to_method(
                    fn,
                    owner.file_path,
                    owner_pm.source,
                    first_args_by_name[fn.name],
                    owner_indent,
                    direct_in_owner,
                    first_params_by_method,
                    wanted,
                    owner_qualname=owner.qualname,
                    owner_end_lineno=owner_end_lineno,
                )
            )
        folded_lines: list[str] = []
        for idx, block in enumerate(folded_blocks):
            if idx > 0:
                folded_lines.append("\n")
            folded_lines.extend(block)

        # Rewrite outer call sites inside `owner_pm` (skipping the moved function definitions).
        owner_outer = _MovedFunctionScopeRewriter.scan_module(
            owner_tree,
            file_path=owner.file_path,
            source=owner_pm.source,
            direct_aliases=direct_in_owner,
            module_aliases={},
            dotted_chains=frozenset(),
            first_params_by_method=first_params_by_method,
            excluded_func_ids=frozenset(id(fn) for fn in funcs),
            check_strings=wanted,
            owner_qualname=owner.qualname,
            owner_end_lineno=owner_end_lineno,
        )
        if owner_outer.refusal:
            raise NeedsInput(owner_outer.refusal, NeededInput.PROOF)

        rationale = self.rationale_text(
            f"Moves {len(funcs)} receiver-typed free functions onto owner `{owner.qualname}`."
        )

        # Rewrite cross-module callers and prune obsolete imports across all snapshot modules.
        cross_module_edits: list[NominalSourceEdit] = []
        for other_pm in snapshot.parsed_modules:
            if other_pm.file_path == owner.file_path:
                continue
            other_tree = _CollapseAstProbe().as_module(other_pm.module)
            if other_tree is None:
                continue
            other_insp = _FreeFunctionModuleInspector(
                module_name=other_pm.module_name,
                is_package_init=other_pm.file_path.endswith("__init__.py"),
                owner_module=owner_pm.module_name,
                wanted_names=wanted,
            )
            other_insp.inspect_module(other_tree)
            if other_insp.refusal:
                raise NeedsInput(
                    f"`{other_pm.file_path}`: {other_insp.refusal}",
                    NeededInput.PROOF,
                )
            has_imports = bool(
                other_insp.direct_aliases
                or other_insp.module_aliases
                or other_insp.dotted_chains
            )
            if not has_imports:
                continue
            other_all = _AllExportFinder.in_module(other_tree)
            reexported = sorted(
                frozenset(other_insp.direct_aliases) & frozenset(other_all.all_names)
            )
            if reexported:
                raise NeedsInput(
                    f"`{reexported[0]}` is re-exported in `__all__` of `{other_pm.file_path}`.",
                    NeededInput.PROOF,
                )
            shadowed_top = sorted(
                (frozenset(other_insp.direct_aliases) | frozenset(other_insp.module_aliases))
                & other_insp.top_bound_names
            )
            if shadowed_top:
                raise NeedsInput(
                    f"`{shadowed_top[0]}` is redefined at top level in `{other_pm.file_path}`.",
                    NeededInput.PROOF,
                )
            check_names = wanted | frozenset(other_insp.direct_aliases)
            other_rewriter = _MovedFunctionScopeRewriter.scan_module(
                other_tree,
                file_path=other_pm.file_path,
                source=other_pm.source,
                direct_aliases=other_insp.direct_aliases,
                module_aliases=other_insp.module_aliases,
                dotted_chains=frozenset(other_insp.dotted_chains),
                first_params_by_method=first_params_by_method,
                check_strings=check_names,
            )
            if other_rewriter.refusal:
                raise NeedsInput(other_rewriter.refusal, NeededInput.PROOF)
            cross_module_edits.extend(
                _apply_range_replacements_edits(
                    other_pm.file_path,
                    other_pm.source,
                    other_rewriter.replacements(),
                    rationale,
                )
            )
            for imp in other_insp.from_imports_to_prune:
                remaining = _import_from_remaining_line(imp, wanted)
                repl_lines = (remaining,) if remaining else ()
                cross_module_edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=other_pm.file_path,
                        start_line=imp.lineno,
                        end_line=imp.end_lineno or imp.lineno,
                        replacement_lines=repl_lines,
                        rationale=rationale,
                    )
                )
            other_src_lines = other_pm.source.splitlines(keepends=True)
            for alias_name, mod_imp in other_insp.single_alias_module_imports.items():
                if alias_name not in other_rewriter.rewritten_module_aliases:
                    continue
                if alias_name in other_rewriter.module_alias_other_refs:
                    continue
                if alias_name in other_all.all_names:
                    continue
                imp_start = mod_imp.lineno
                imp_end = mod_imp.end_lineno or imp_start
                imp_text = "".join(other_src_lines[imp_start - 1 : imp_end])
                if "noqa" in imp_text:
                    continue
                cross_module_edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=other_pm.file_path,
                        start_line=imp_start,
                        end_line=imp_end,
                        replacement_lines=(),
                        rationale=rationale,
                    )
                )

        # Emit owner_pm edits, coalescing class-method append with any call rewrite on `owner_end`.
        owner_outer_ranges = owner_outer.replacements()
        owner_end = owner.node.end_lineno or owner.node.lineno
        is_single_pass = len(owner.node.body) == 1 and shape_probe.is_pass_stmt(
            owner.node.body[0]
        )
        edits: list[NominalSourceEdit] = []
        if is_single_pass:
            edits.append(
                _append_methods_to_class_edit(
                    owner.node,
                    owner.file_path,
                    owner_pm.source,
                    folded_lines,
                    rationale,
                )
            )
        else:
            owner_lines_bytes = [
                line.encode("utf-8")
                for line in owner_pm.source.splitlines(keepends=True)
            ]
            tail_bytes = owner_lines_bytes[owner_end - 1]
            tail_end_col = len(tail_bytes)
            prefix = "\n" if tail_bytes.endswith(b"\n") else "\n\n"
            owner_outer_ranges.append(
                (
                    owner_end,
                    tail_end_col,
                    owner_end,
                    tail_end_col,
                    f"{prefix}{''.join(folded_lines)}",
                )
            )
        edits.extend(
            _apply_range_replacements_edits(
                owner.file_path,
                owner_pm.source,
                owner_outer_ranges,
                rationale,
            )
        )
        for fn in funcs:
            f_start, f_end = _node_line_bounds(fn)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=f_start,
                    end_line=f_end,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )
        edits.extend(cross_module_edits)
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
    """Synthesize an executable move-free-functions-to-owner recipe for P149 or P170."""
    if not finding.evidence:
        return synthesizer.rejected_evaluation(
            "free-function cluster finding must name the free functions",
            (NeededInput.PROOF,),
        )
    snapshot = context.execution_snapshot()
    index = snapshot.overlap_class_index
    file_path = finding.evidence[0].file_path
    func_names = tuple(
        ev.symbol.rsplit(".", 1)[-1]
        for ev in finding.evidence
        if ev.file_path == file_path
    )
    parsed_by_path = {pm.file_path: pm for pm in snapshot.parsed_modules}
    pm = parsed_by_path.get(file_path)
    if pm is None:
        return synthesizer.rejected_evaluation(
            f"`{file_path}` is not loaded in snapshot",
            (NeededInput.PROOF,),
        )
    pm_tree = _CollapseAstProbe().as_module(pm.module)
    if pm_tree is None:
        return synthesizer.rejected_evaluation(
            f"`{file_path}` has no parsed AST module",
            (NeededInput.PROOF,),
        )
    inspector = _FreeFunctionModuleInspector(
        module_name=pm.module_name,
        is_package_init=file_path.endswith("__init__.py"),
    )
    inspector.inspect_module(pm_tree)
    shape_probe = _ExprShapeProbe()
    func_name_set = frozenset(func_names)
    owner_type_name = ""
    for fn in inspector.top_funcs:
        if fn.name not in func_name_set:
            continue
        first_arg = _first_positional_arg(fn)
        if first_arg is None:
            continue
        first_anns = declared_annotations(first_arg)
        if not first_anns:
            continue
        owner_type_name = shape_probe.annotation_receiver_name(first_anns[0])
        if owner_type_name:
            break
    if not owner_type_name:
        return synthesizer.rejected_evaluation(
            "could not determine typed owner class from first parameter",
            (NeededInput.PROOF,),
        )
    owner_sym = index.symbol_for(file_path=file_path, qualname=owner_type_name)
    if owner_sym is None or owner_sym not in index.classes_by_symbol:
        owner_syms = index.symbols_by_simple_name.get(owner_type_name, ())
        if len(owner_syms) != 1 or owner_syms[0] not in index.classes_by_symbol:
            return synthesizer.rejected_evaluation(
                f"owner type `{owner_type_name}` does not uniquely resolve in the class index",
                (NeededInput.PROOF,),
            )
        owner_sym = owner_syms[0]
    promote_all_cluster = finding.pattern_id is PatternId.FREE_FUNCTION_RECEIVER_CLUSTER
    target_funcs = () if promote_all_cluster else func_names
    operation = MoveFreeFunctionsToOwnerOperation(
        target=source_rewrite_target(index.classes_by_symbol[owner_sym]),
        function_names=target_funcs,
    )
    label = (
        f"Moves receiver-typed free-function cluster onto `{owner_type_name}`."
        if promote_all_cluster
        else f"Moves {len(func_names)} private-attribute free functions onto `{owner_type_name}`."
    )
    try:
        recipe = RefactorRecipe(
            recipe_id=f"{finding.stable_id}-{operation.operation_key()}",
            reason=label,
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
