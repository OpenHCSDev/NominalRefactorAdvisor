"""Collapse a single-consumer mixin back into its sole concrete owner class.

Proves from the repository class index that the target mixin has exact count == 1 concrete
subclass, folds every non-overridden member of the mixin directly into the sole concrete
owner's body, removes the mixin from the owner's base list (preserving any non-trivial bases
inherited through the mixin), and deletes the now-dead single-consumer mixin class.
Never replaces a mixin with a 1-caller pass-through facade.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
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
        owner_source = snapshot.sources_by_file_path[owner.file_path]
        mixin_source = snapshot.sources_by_file_path[mixin.file_path]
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
                obsolete_import_edits(
                    snapshot,
                    owner.file_path,
                    dropped_bases,
                    rationale,
                )
            )
        return tuple(edits)


__all__ = ("CollapseSingleConsumerMixinOperation",)
