"""Collapse a single-consumer mixin back into its sole concrete owner class.

Proves from the repository class index that the target mixin has exact count == 1 concrete
subclass, folds every non-overridden member of the mixin directly into the sole concrete
owner's body, removes the mixin from the owner's base list (preserving any non-trivial bases
inherited through the mixin), and deletes the now-dead single-consumer mixin class.
Never replaces a mixin with a 1-caller pass-through facade.
"""

from __future__ import annotations

import ast
import io
from pathlib import Path
import re
import tokenize
from types import MappingProxyType
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from nominal_refactor_advisor.ast_field_decoders import (
    end_column_offsets,
    end_line_numbers,
    statement_start_line,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import CallKeywords, ShallowAstNodeProbe
from nominal_refactor_advisor.ast_tools import NonNestedScopeVisitor
from nominal_refactor_advisor.class_index import CompactIndexedClass
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import (
    CodemodSourceSnapshot,
    FindingRecipeEvaluation,
    RefactorRecipe,
)
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.declared_c3 import InconsistentDeclaredC3
from nominal_refactor_advisor.foreign_family import FunctionDefinition
from nominal_refactor_advisor.models import RefactorFinding
from nominal_refactor_advisor.refactors.class_overlap import source_rewrite_target
from nominal_refactor_advisor.refactors.finding_recipes import FindingRecipeSynthesizer
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.module_move_redirects import (
    _SourceModuleObjectReads,
)
from nominal_refactor_advisor.refactors.restated_bases import (
    ClassHeaderSpanSourceAuthority,
    obsolete_import_edits,
)
from nominal_refactor_advisor.refactors.sibling_overrides import (
    _autoregister_skips_unkeyed_intermediate,
)

_TProbe = TypeVar("_TProbe")

_TRIVIAL_BASES = frozenset({"object"})
_DATACLASS_GENERATED_DUNDERS = frozenset(
    {
        "__init__",
        "__repr__",
        "__eq__",
        "__hash__",
        "__setattr__",
        "__delattr__",
        "__match_args__",
    }
)


def _is_dataclass_decorator(decorator: ast.expr) -> bool:
    match decorator:
        case (
            ast.Name(id="dataclass")
            | ast.Attribute(attr="dataclass")
            | ast.Call(func=ast.Name(id="dataclass") | ast.Attribute(attr="dataclass"))
        ):
            return True
    return False


def _dataclass_restricts_instance_writes(decorator: ast.expr) -> bool:
    match decorator:
        case ast.Call(keywords=keywords):
            return any(
                kw.arg in ("frozen", "slots")
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
                for kw in keywords
            )
    return False


class _SelfAttrWriteFinder(ast.NodeVisitor):
    """Detect writes or deletes on `self.<attr>` inside a class body."""

    def __init__(self) -> None:
        self.writes_self_attr = False

    def visit_Attribute(self, node: ast.Attribute) -> None:
        match node:
            case ast.Attribute(value=ast.Name(id="self"), ctx=ast.Store() | ast.Del()):
                self.writes_self_attr = True
                return
        self.generic_visit(node)


def _has_self_attribute_mutation(node: ast.ClassDef) -> bool:
    finder = _SelfAttrWriteFinder()
    for stmt in node.body:
        finder.visit(stmt)
        if finder.writes_self_attr:
            return True
    return False


def _sole_unsubscripted_mixin_base(mixin_node: ast.ClassDef) -> str:
    nontrivial = [
        base
        for base in mixin_node.bases
        if (name := _base_simple_name(base)) and name not in _TRIVIAL_BASES
    ]
    if len(nontrivial) != 1:
        return ""
    match nontrivial[0]:
        case ast.Subscript(value=inner):
            candidate: ast.expr = inner
        case other:
            candidate = other
    match candidate:
        case ast.Name() | ast.Attribute():
            return ast.unparse(candidate)
    return ""


def _decorator_source_lines(
    decorators: list[ast.expr],
    source: str,
    target_indent: str,
) -> tuple[str, ...]:
    src_lines = source.splitlines(keepends=True)
    rendered: list[str] = []
    for decorator in decorators:
        start_line = decorator.lineno
        end_line = decorator.end_lineno or decorator.lineno
        rendered.extend(reindent_source_lines(src_lines[start_line - 1 : end_line], target_indent))
    return tuple(rendered)


_DATACLASS_DEFAULTS: Mapping[str, bool] = {
    "init": True,
    "repr": True,
    "eq": True,
    "order": False,
    "unsafe_hash": False,
    "frozen": False,
    "match_args": True,
    "kw_only": False,
    "slots": False,
    "weakref_slot": False,
}
_TRANSFERABLE_CLASS_DECORATORS: frozenset[str] = frozenset({"total_ordering"})


def _parse_dataclass_options(decorator: ast.expr) -> dict[str, bool] | None:
    """Parse `@dataclass` / `@dataclass(...)` keyword flags structurally; None if non-constant/unknown."""
    probe = _CollapseAstProbe()
    if probe.name_id(decorator) == "dataclass":
        return dict(_DATACLASS_DEFAULTS)
    call_node = probe.as_call(decorator)
    if call_node is None:
        if _decorator_leaf_name(decorator) == "dataclass":
            return dict(_DATACLASS_DEFAULTS)
        return None
    if _decorator_leaf_name(decorator) != "dataclass" or call_node.args:
        return None
    kw_split = CallKeywords.of(call_node.keywords)
    if kw_split.splats:
        return None
    opts = dict(_DATACLASS_DEFAULTS)
    for kw in kw_split.named:
        if kw.name not in opts:
            return None
        flag = probe.constant_bool(kw.value)
        if flag is None:
            return None
        opts[kw.name] = flag
    return opts


def _is_classvar_or_kw_only_annotation(annotation: ast.expr) -> bool:
    probe = _CollapseAstProbe()
    if probe.leaf_name(annotation) == "KW_ONLY":
        return True
    sub_val = probe.subscript_value(annotation)
    return sub_val is not None and probe.leaf_name(sub_val) == "ClassVar"


def _has_dataclass_fields(node: ast.ClassDef) -> bool:
    probe = _CollapseAstProbe()
    for stmt in node.body:
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is not None and not _is_classvar_or_kw_only_annotation(ann_stmt.annotation):
            return True
    return False


def _reconcile_mixin_decorators(
    mixin: OverlapClass,
    mixin_source: str,
    owner: OverlapClass,
    owner_member_names: frozenset[str],
) -> tuple[tuple[str, ...], bool]:
    """Verify class decorators on `mixin` and return `(decorator_lines_to_transfer, transfers_dataclass)`."""
    if not mixin.node.decorator_list:
        return (), False
    owner_decorator_texts = {ast.unparse(dec) for dec in owner.node.decorator_list}
    owner_decorator_leaves = {_decorator_leaf_name(dec) for dec in owner.node.decorator_list}
    mixin_dc_decorators: list[ast.expr] = []
    extra_transfer_decorators: list[ast.expr] = []
    for dec in mixin.node.decorator_list:
        if _is_dataclass_decorator(dec):
            mixin_dc_decorators.append(dec)
        elif ast.unparse(dec) in owner_decorator_texts:
            continue
        elif _decorator_leaf_name(dec) in _TRANSFERABLE_CLASS_DECORATORS:
            if _decorator_leaf_name(dec) not in owner_decorator_leaves:
                extra_transfer_decorators.append(dec)
        else:
            raise NeedsInput(
                f"`{mixin.qualname}` carries class decorator `@{ast.unparse(dec)}` "
                f"that is not present on `{owner.qualname}`.",
                NeededInput.PROOF,
            )

    owner_class_indent = " " * owner.node.col_offset
    extra_lines = _decorator_source_lines(extra_transfer_decorators, mixin_source, owner_class_indent)
    if not mixin_dc_decorators:
        return extra_lines, False

    owner_dc_decorators = [dec for dec in owner.node.decorator_list if _is_dataclass_decorator(dec)]
    if owner_dc_decorators:
        owner_dc_texts = {ast.unparse(dec) for dec in owner_dc_decorators}
        owner_opts = _parse_dataclass_options(owner_dc_decorators[-1])
        mixin_has_fields = _has_dataclass_fields(mixin.node)
        for dec in mixin_dc_decorators:
            if ast.unparse(dec) in owner_dc_texts:
                continue
            mixin_opts = _parse_dataclass_options(dec)
            if owner_opts is None or mixin_opts is None:
                raise NeedsInput(
                    f"`{mixin.qualname}` uses `@{ast.unparse(dec)}` while `{owner.qualname}` "
                    f"uses incompatible dataclass decorator(s); align dataclass options before collapsing.",
                    NeededInput.PROOF,
                )
            strict_keys = (
                "frozen",
                "eq",
                "order",
                "repr",
                "init",
                "match_args",
                "unsafe_hash",
                "weakref_slot",
            )
            mismatched = [k for k in strict_keys if mixin_opts[k] != owner_opts[k]]
            if mixin_opts["slots"] and not owner_opts["slots"]:
                mismatched.append("slots")
            elif owner_opts["slots"] and not mixin_opts["slots"]:
                if _has_self_attribute_mutation(mixin.node):
                    mismatched.append("slots")
            if mixin_opts["kw_only"] != owner_opts["kw_only"] and mixin_has_fields:
                mismatched.append("kw_only")
            if mismatched:
                raise NeedsInput(
                    f"`{mixin.qualname}` uses `@{ast.unparse(dec)}` while `{owner.qualname}` "
                    f"uses incompatible dataclass option(s) ({', '.join(mismatched)}); "
                    "align dataclass options before collapsing.",
                    NeededInput.PROOF,
                )
        return extra_lines, False

    if _has_annassign_fields(owner.node):
        raise NeedsInput(
            f"`{mixin.qualname}` is a dataclass while `{owner.qualname}` declares undecorated "
            "annotated attributes; transferring `@dataclass` would turn them into dataclass fields.",
            NeededInput.PROOF,
        )
    conflicting = sorted(owner_member_names & _DATACLASS_GENERATED_DUNDERS)
    if conflicting:
        raise NeedsInput(
            f"`{mixin.qualname}` is a dataclass while `{owner.qualname}` defines "
            f"{', '.join(conflicting)}; verify dataclass interaction before collapsing.",
            NeededInput.PROOF,
        )
    if any(_dataclass_restricts_instance_writes(dec) for dec in mixin_dc_decorators) and (
        _has_self_attribute_mutation(owner.node)
    ):
        raise NeedsInput(
            f"`{mixin.qualname}` uses frozen/slots dataclass semantics while `{owner.qualname}` "
            "mutates attributes on `self`.",
            NeededInput.PROOF,
        )
    dc_lines = _decorator_source_lines(mixin_dc_decorators, mixin_source, owner_class_indent)
    return (*extra_lines, *dc_lines), True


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
    match stmt:
        case ast.FunctionDef(name=name) | ast.AsyncFunctionDef(name=name):
            return name
        case ast.AnnAssign(target=ast.Name(id=name)):
            return name
        case ast.Assign():
            return _single_assign_target_name(stmt)
    return _CollapseAstProbe().class_def_name(stmt)


def _multiline_string_continuation_lines(lines: Sequence[str]) -> frozenset[int]:
    """Return 0-based indices of lines inside multiline string/f-string literals (after opening line)."""
    text = "".join(line if line.endswith("\n") else f"{line}\n" for line in lines)
    protected: set[int] = set()
    fstring_open_lines: list[int] = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.STRING:
                if tok.end[0] > tok.start[0]:
                    protected.update(range(tok.start[0], tok.end[0]))
            elif tok.type == tokenize.FSTRING_START:
                fstring_open_lines.append(tok.start[0])
            elif tok.type == tokenize.FSTRING_END and fstring_open_lines:
                open_line = fstring_open_lines.pop()
                if tok.end[0] > open_line:
                    protected.update(range(open_line, tok.end[0]))
    except (tokenize.TokenError, IndentationError):
        pass
    return frozenset(protected)


def reindent_source_lines(lines: list[str], target_indent: str) -> list[str]:
    """Reindent a statement's source lines to `target_indent` without shifting multiline string interiors."""
    non_empty = [line for line in lines if line.strip()]
    if not non_empty:
        return []
    base_indent = len(non_empty[0]) - len(non_empty[0].lstrip(" "))
    if base_indent == len(target_indent):
        return [line if line.endswith("\n") else f"{line}\n" for line in lines]
    protected = _multiline_string_continuation_lines(lines)
    result: list[str] = []
    for idx, line in enumerate(lines):
        normalized = line if line.endswith("\n") else f"{line}\n"
        if idx in protected:
            result.append(normalized)
            continue
        if not normalized.strip():
            result.append("\n")
            continue
        leading = len(normalized) - len(normalized.lstrip(" "))
        strip_count = min(base_indent, leading)
        result.append(f"{target_indent}{normalized[strip_count:]}")
    return result


def _is_empty_slots_stmt(stmt: ast.stmt) -> bool:
    """True when `stmt` is `__slots__ = ()` or `__slots__ = []` (or annotated variant)."""
    match stmt:
        case ast.Assign(targets=[ast.Name(id="__slots__")], value=ast.Tuple(elts=[]) | ast.List(elts=[])):
            return True
        case ast.AnnAssign(target=ast.Name(id="__slots__"), value=ast.Tuple(elts=[]) | ast.List(elts=[])):
            return True
    return False


def _declares_nonempty_slots(node: ast.ClassDef) -> bool:
    for stmt in node.body:
        if _statement_name(stmt) == "__slots__" and not _is_empty_slots_stmt(stmt):
            return True
    return False


def _dataclass_declares_slots(node: ast.ClassDef) -> bool:
    for dec in node.decorator_list:
        if _is_dataclass_decorator(dec):
            match dec:
                case ast.Call(keywords=keywords):
                    if any(
                        kw.arg == "slots"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is True
                        for kw in keywords
                    ):
                        return True
    return False


def _is_field_declaration_stmt(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.AnnAssign() | ast.Assign():
            return True
    return False


def _following_attribute_docstring(
    body: Sequence[ast.stmt],
    index: int,
) -> ast.stmt | None:
    """Return the PEP 258 attribute docstring immediately after a field declaration, if any."""
    if not _is_field_declaration_stmt(body[index]):
        return None
    next_index = index + 1
    if next_index >= len(body):
        return None
    candidate = body[next_index]
    return candidate if _is_string_expr_stmt(candidate) else None


def _is_abstractmethod_stmt(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.FunctionDef(decorator_list=decs) | ast.AsyncFunctionDef(decorator_list=decs):
            decorators = decs
        case _:
            return False
    for dec in decorators:
        match dec:
            case (
                ast.Name(id="abstractmethod")
                | ast.Attribute(attr="abstractmethod")
                | ast.Call(func=ast.Name(id="abstractmethod") | ast.Attribute(attr="abstractmethod"))
            ):
                return True
    return False


def _attached_comment_start_line(
    src_lines: list[str],
    stmt: ast.stmt,
    *,
    min_line: int,
) -> int:
    """Walk backwards from `stmt` over contiguous `#` comment lines at the same indent."""
    start_line = statement_start_line(stmt)
    if start_line <= min_line or start_line > len(src_lines):
        return start_line
    stmt_line = src_lines[start_line - 1]
    stmt_indent = len(stmt_line) - len(stmt_line.lstrip(" "))
    cursor = start_line - 1
    while cursor >= min_line:
        candidate = src_lines[cursor - 1]
        stripped = candidate.lstrip(" ")
        if not stripped.startswith("#"):
            break
        if len(candidate) - len(stripped) != stmt_indent:
            break
        start_line = cursor
        cursor -= 1
    return start_line


def _extract_mixin_member_lines(
    mixin_node: ast.ClassDef,
    mixin_source: str,
    owner_member_names: frozenset[str],
    owner_indent: str,
    *,
    inherited_concrete_methods: frozenset[str] = frozenset(),
    self_ref_replacements: Sequence[tuple[int, int, int, str]] = (),
    mixin_name: str = "",
    hoisted_owner_fields: Mapping[str, list[str]] = MappingProxyType({}),
    type_param_subs: dict[str, str] | None = None,
) -> tuple[list[str], list[str]]:
    """Return `(field_lines, other_lines)` to fold from `mixin_node`, skipping `__slots__ = ()`."""
    src_lines = mixin_source.splitlines(keepends=True)
    if self_ref_replacements and mixin_name:
        rewritten = _apply_span_replacements_to_lines(src_lines, self_ref_replacements, mixin_name)
        for lineno, updated in rewritten.items():
            src_lines[lineno - 1] = updated
    field_blocks: list[list[str]] = []
    other_blocks: list[list[str]] = []
    prev_end_line = mixin_node.lineno
    skip_indices: set[int] = set()
    body = mixin_node.body
    for idx, stmt in enumerate(body):
        stmt_end_line = stmt.end_lineno or stmt.lineno
        if idx in skip_indices:
            prev_end_line = max(prev_end_line, stmt_end_line)
            continue
        min_comment_line = prev_end_line + 1
        prev_end_line = max(prev_end_line, stmt_end_line)
        if _is_docstring_or_pass(stmt, idx) or _is_empty_slots_stmt(stmt):
            continue
        attr_doc = _following_attribute_docstring(body, idx)
        name = _statement_name(stmt)
        if name:
            if name in hoisted_owner_fields and _is_field_declaration_stmt(stmt):
                field_blocks.append(list(hoisted_owner_fields[name]))
                if attr_doc is not None:
                    skip_indices.add(idx + 1)
                continue
            if name in owner_member_names:
                if attr_doc is not None:
                    skip_indices.add(idx + 1)
                continue
            if name in inherited_concrete_methods and _is_abstractmethod_stmt(stmt):
                continue
        start_line = _attached_comment_start_line(src_lines, stmt, min_line=min_comment_line)
        end_line = stmt_end_line
        if attr_doc is not None:
            end_line = attr_doc.end_lineno or attr_doc.lineno
            prev_end_line = max(prev_end_line, end_line)
            skip_indices.add(idx + 1)
        reindented = reindent_source_lines(src_lines[start_line - 1 : end_line], owner_indent)
        if not reindented:
            continue
        if type_param_subs:
            reindented = _apply_type_param_substitutions(reindented, type_param_subs)
        if _is_field_declaration_stmt(stmt):
            field_blocks.append(reindented)
        else:
            other_blocks.append(reindented)

    def _join_blocks(blocks: list[list[str]], *, blank_between: bool) -> list[str]:
        out: list[str] = []
        for block_idx, block in enumerate(blocks):
            if block_idx > 0 and blank_between:
                out.append("\n")
            out.extend(block)
        return out

    return (
        _join_blocks(field_blocks, blank_between=False),
        _join_blocks(other_blocks, blank_between=True),
    )


def _kept_mixin_body_statements(
    mixin_node: ast.ClassDef,
    owner_member_names: frozenset[str],
    inherited_concrete_methods: frozenset[str],
) -> tuple[ast.stmt, ...]:
    kept: list[ast.stmt] = []
    skip_indices: set[int] = set()
    body = mixin_node.body
    for idx, stmt in enumerate(body):
        if idx in skip_indices:
            continue
        if _is_docstring_or_pass(stmt, idx) or _is_empty_slots_stmt(stmt):
            continue
        name = _statement_name(stmt)
        if name:
            if name in owner_member_names:
                if _following_attribute_docstring(body, idx) is not None:
                    skip_indices.add(idx + 1)
                continue
            if name in inherited_concrete_methods and _is_abstractmethod_stmt(stmt):
                continue
        kept.append(stmt)
    return tuple(kept)


class _SuperCallFinder(ast.NodeVisitor):
    """Detect `super()` calls and explicit `super().<attr>` accesses inside a method body."""

    def __init__(self) -> None:
        self.has_super = False
        self.super_attrs: set[str] = set()

    def visit_Call(self, node: ast.Call) -> None:
        if _CollapseAstProbe().name_id(node.func) == "super":
            self.has_super = True
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        match node.value:
            case ast.Call(func=ast.Name(id="super")):
                self.has_super = True
                self.super_attrs.add(node.attr)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        return


_STANDARD_OVERRIDABLE_MEMBER_DECORATORS: frozenset[str] = frozenset(
    {
        "abstractmethod",
        "cached_property",
        "classmethod",
        "deleter",
        "final",
        "overload",
        "override",
        "property",
        "setter",
        "staticmethod",
    }
)


def _decorator_leaf_name(decorator: ast.expr) -> str:
    match decorator:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
        case ast.Call(func=ast.Name(id=name)):
            return name
        case ast.Call(func=ast.Attribute(attr=attr)):
            return attr
    return ""


_SEMANTIC_BOUNDARY_MEMBER_DECORATORS: frozenset[str] = frozenset(
    {
        "ClassFact",
        "class_fact",
    }
)


def _overlapping_nonstandard_decorator_refusal(
    mixin: OverlapClass,
    owner: OverlapClass,
) -> str:
    """Refuse when `mixin` carries a semantic-boundary decorator (`@ClassFact`) or overlaps with a custom descriptor."""
    owner_names = _declared_member_names(owner.node)
    for stmt in FunctionDefinition.within(mixin.node.body):
        for dec in stmt.decorator_list:
            leaf = _decorator_leaf_name(dec)
            if not leaf:
                continue
            if leaf in _SEMANTIC_BOUNDARY_MEMBER_DECORATORS:
                return (
                    f"`{mixin.qualname}.{stmt.name}` declares `@{leaf}`; `{mixin.qualname}` is a "
                    f"distinct `{leaf}` owner/producer boundary and cannot be collapsed into "
                    f"`{owner.qualname}`."
                )
            if stmt.name in owner_names and leaf not in _STANDARD_OVERRIDABLE_MEMBER_DECORATORS:
                return (
                    f"`{mixin.qualname}.{stmt.name}` carries non-standard decorator `@{leaf}` "
                    f"while `{owner.qualname}` also defines `{stmt.name}`; collapsing "
                    f"`{mixin.qualname}` would silently drop cumulative/descriptor behavior."
                )
    return ""


def _node_exact_source(lines: Sequence[str], node: ast.expr) -> str:
    start_ln = node.lineno
    start_col = node.col_offset
    end_lns = end_line_numbers(node)
    end_cols = end_column_offsets(node)
    if not end_lns or not end_cols:
        return ast.unparse(node)
    end_ln = end_lns[0]
    end_col = end_cols[0]
    if start_ln == end_ln:
        return lines[start_ln - 1].encode("utf-8")[start_col:end_col].decode("utf-8")
    parts = [lines[start_ln - 1].encode("utf-8")[start_col:].decode("utf-8")]
    parts.extend(lines[start_ln : end_ln - 1])
    parts.append(lines[end_ln - 1].encode("utf-8")[:end_col].decode("utf-8"))
    return "".join(parts)


def _is_async_fn_node(node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    return _CollapseAstProbe().is_async_fn(node)


def _match_standalone_super_stmt(
    stmt: ast.stmt,
    *,
    method_name: str,
    expect_async: bool,
) -> ast.Call | None:
    """Match a bare `super().<method_name>(...)` (or `await super().<method_name>(...)`) stmt."""
    probe = _CollapseAstProbe()
    target = probe.expr_value(stmt)
    if target is None:
        return None
    if expect_async:
        target = probe.await_value(target)
        if target is None:
            return None
    call = probe.as_call(target)
    if call is None:
        return None
    attr = probe.as_attribute(call.func)
    if attr is None or attr.attr != method_name:
        return None
    inner = probe.as_call(attr.value)
    if inner is None:
        return None
    if inner.args or inner.keywords:
        return None
    if probe.name_id(inner.func) != "super":
        return None
    return call


def _count_super_calls_in_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> int:
    probe = _CollapseAstProbe()
    count = 0
    stack: list[ast.AST] = list(fn.body)
    while stack:
        cur = stack.pop()
        if probe.nested_scope_name(cur) is not None:
            continue
        call = probe.as_call(cur)
        if call is not None and probe.name_id(call.func) == "super":
            count += 1
        stack.extend(ast.iter_child_nodes(cur))
    return count


def _fn_bound_and_all_names(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[set[str], set[str]]:
    probe = _CollapseAstProbe()
    all_names: set[str] = {
        arg.arg
        for arg in (
            *fn.args.posonlyargs,
            *fn.args.args,
            *fn.args.kwonlyargs,
            *variadic_parameters(fn.args),
        )
    }
    written_names: set[str] = set()
    stack: list[ast.AST] = list(fn.body)
    while stack:
        cur = stack.pop()
        nested = probe.nested_scope_name(cur)
        if nested is not None:
            all_names.add(nested)
            written_names.add(nested)
            continue
        name_node = probe.as_name(cur)
        if name_node is not None:
            all_names.add(name_node.id)
            if probe.is_store_or_del_ctx(name_node.ctx):
                written_names.add(name_node.id)
        stack.extend(ast.iter_child_nodes(cur))
    return all_names, written_names


def _mixin_body_is_void_inlinable(
    mixin_fn: ast.FunctionDef | ast.AsyncFunctionDef,
) -> tuple[bool, set[str]]:
    """Verify `mixin_fn` has no return/yield/nonlocal/global and return its written local names."""
    probe = _CollapseAstProbe()
    written: set[str] = set()
    stack: list[ast.AST] = list(mixin_fn.body)
    while stack:
        cur = stack.pop()
        nested = probe.nested_scope_name(cur)
        if nested is not None:
            written.add(nested)
            continue
        if probe.is_non_void_inline_stmt(cur):
            return False, written
        name_node = probe.as_name(cur)
        if name_node is not None and probe.is_store_or_del_ctx(name_node.ctx):
            written.add(name_node.id)
        stack.extend(ast.iter_child_nodes(cur))
    return True, written


def _is_simple_inline_arg_expr(expr: ast.expr) -> bool:
    probe = _CollapseAstProbe()
    if probe.as_name(expr) is not None or probe.is_constant(expr):
        return True
    attr = probe.as_attribute(expr)
    return attr is not None and probe.as_name(attr.value) is not None


def _bind_super_call_to_mixin_fn(
    super_call: ast.Call,
    mixin_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    owner_lines: Sequence[str],
    mixin_lines: Sequence[str],
) -> tuple[str, dict[str, tuple[ast.expr, str]]] | None:
    """Bind `super().method(...)` args to `mixin_fn`'s params; None if variadic or mismatched."""
    probe = _CollapseAstProbe()
    args = mixin_fn.args
    if variadic_parameters(args):
        return None
    all_pos = [*args.posonlyargs, *args.args]
    if not all_pos:
        return None
    mixin_self = all_pos[0].arg
    params_pos = all_pos[1:]
    posonly_names = {a.arg for a in args.posonlyargs[1:]}
    if any(probe.is_starred(arg) for arg in super_call.args):
        return None
    kw_split = CallKeywords.of(super_call.keywords)
    if kw_split.splats:
        return None
    if len(super_call.args) > len(params_pos):
        return None
    pos_defaults: dict[str, ast.expr] = {}
    if args.defaults:
        for param, default_expr in zip(params_pos[-len(args.defaults) :], args.defaults):
            pos_defaults[param.arg] = default_expr
    kw_defaults: dict[str, ast.expr] = {}
    for param, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        if kw_def is not None:
            kw_defaults[param.arg] = kw_def
    all_params = [*params_pos, *args.kwonlyargs]
    kw_allowed = {p.arg for p in all_params if p.arg not in posonly_names}
    bound: dict[str, tuple[ast.expr, str]] = {}
    for param, call_arg in zip(params_pos, super_call.args):
        bound[param.arg] = (call_arg, _node_exact_source(owner_lines, call_arg))
    for kw in kw_split.named:
        if kw.name not in kw_allowed or kw.name in bound:
            return None
        bound[kw.name] = (kw.value, _node_exact_source(owner_lines, kw.value))
    for param in all_params:
        if param.arg in bound:
            continue
        default_node = pos_defaults.get(param.arg) or kw_defaults.get(param.arg)
        if default_node is None:
            return None
        bound[param.arg] = (default_node, _node_exact_source(mixin_lines, default_node))
    return mixin_self, bound


def _replace_names_in_stmt_lines(
    stmts: Sequence[ast.stmt],
    src_lines: Sequence[str],
    name_subst: Mapping[str, str],
) -> list[str]:
    """Apply AST-span identifier replacements to `stmts` (preserving comments and formatting)."""
    if not stmts:
        return []
    start_ln = statement_start_line(stmts[0])
    end_ln = stmts[-1].end_lineno or stmts[-1].lineno
    block = list(src_lines[start_ln - 1 : end_ln])
    if not name_subst:
        return block
    probe = _CollapseAstProbe()
    spans_by_line: dict[int, list[tuple[int, int, str]]] = {}
    stack: list[ast.AST] = list(stmts)
    while stack:
        cur = stack.pop()
        if probe.nested_scope_name(cur) is not None:
            continue
        name_node = probe.as_name(cur)
        if name_node is not None and name_node.id in name_subst:
            if probe.is_load_ctx(name_node.ctx):
                ecols = end_column_offsets(name_node)
                if ecols:
                    spans_by_line.setdefault(name_node.lineno, []).append(
                        (name_node.col_offset, ecols[0], name_subst[name_node.id])
                    )
            continue
        stack.extend(ast.iter_child_nodes(cur))
    for lineno, reps in spans_by_line.items():
        idx = lineno - start_ln
        raw_bytes = block[idx].encode("utf-8")
        for s_col, e_col, text in sorted(reps, key=lambda item: item[0], reverse=True):
            raw_bytes = raw_bytes[:s_col] + text.encode("utf-8") + raw_bytes[e_col:]
        block[idx] = raw_bytes.decode("utf-8")
    return block


def _plan_cooperative_super_inlines(
    mixin: OverlapClass,
    mixin_source: str,
    owner: OverlapClass,
    owner_source: str,
    *,
    type_param_subs: dict[str, str],
    self_ref_replacements: Sequence[tuple[int, int, int, str]],
    mixin_name: str,
) -> tuple[tuple[tuple[int, int, tuple[str, ...]], ...], tuple[ast.stmt, ...]]:
    """Inline safe cooperative `super().<method>(...)` calls from `owner` into `mixin` (e.g. `__init__`/`__post_init__`).

    Raises `NeedsInput` when `owner` cooperatively calls `super()` into `mixin` in a shape
    that cannot be spliced losslessly.
    """
    fn_probe = _CollapseAstProbe()
    mixin_methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in mixin.node.body:
        fn_node = fn_probe.as_function_def(stmt)
        if fn_node is not None:
            mixin_methods[fn_node.name] = fn_node
    if not mixin_methods:
        return (), ()

    owner_lines = owner_source.splitlines(keepends=True)
    mixin_lines = mixin_source.splitlines(keepends=True)
    if self_ref_replacements and mixin_name:
        rewritten = _apply_span_replacements_to_lines(mixin_lines, self_ref_replacements, mixin_name)
        for lineno, updated in rewritten.items():
            mixin_lines[lineno - 1] = updated

    inline_spans: list[tuple[int, int, tuple[str, ...]]] = []
    inlined_stmts: list[ast.stmt] = []

    for body_node in owner.node.body:
        owner_fn = fn_probe.as_function_def(body_node)
        if owner_fn is None:
            continue
        finder = _SuperCallFinder()
        for body_stmt in owner_fn.body:
            finder.visit(body_stmt)
        if not finder.has_super:
            continue
        other_chained = sorted((finder.super_attrs - {owner_fn.name}) & set(mixin_methods))
        if other_chained:
            raise NeedsInput(
                f"`{owner.qualname}.{owner_fn.name}` calls `super().{other_chained[0]}` provided by "
                f"`{mixin.qualname}`; collapsing `{mixin.qualname}` would drop that method.",
                NeededInput.PROOF,
            )
        if owner_fn.name not in mixin_methods:
            continue

        mixin_fn = mixin_methods[owner_fn.name]
        refusal = (
            f"`{owner.qualname}.{owner_fn.name}` cooperatively calls `super()` into "
            f"`{mixin.qualname}.{owner_fn.name}`; collapsing `{mixin.qualname}` would drop "
            f"`{mixin.qualname}.{owner_fn.name}` from the `super()` chain."
        )
        owner_is_async = _is_async_fn_node(owner_fn)
        if owner_is_async != _is_async_fn_node(mixin_fn) or mixin_fn.decorator_list:
            raise NeedsInput(refusal, NeededInput.PROOF)
        if _count_super_calls_in_fn(owner_fn) != 1:
            raise NeedsInput(refusal, NeededInput.PROOF)

        matched_stmt: ast.stmt | None = None
        matched_call: ast.Call | None = None
        for b_stmt in owner_fn.body:
            call = _match_standalone_super_stmt(
                b_stmt, method_name=owner_fn.name, expect_async=owner_is_async
            )
            if call is not None:
                matched_stmt = b_stmt
                matched_call = call
                break
        if matched_stmt is None or matched_call is None:
            raise NeedsInput(refusal, NeededInput.PROOF)

        inlinable, mixin_written = _mixin_body_is_void_inlinable(mixin_fn)
        if not inlinable:
            raise NeedsInput(refusal, NeededInput.PROOF)

        bound_info = _bind_super_call_to_mixin_fn(matched_call, mixin_fn, owner_lines, mixin_lines)
        if bound_info is None:
            raise NeedsInput(refusal, NeededInput.PROOF)
        mixin_self, bound_params = bound_info

        owner_pos = [*owner_fn.args.posonlyargs, *owner_fn.args.args]
        owner_self = owner_pos[0].arg if owner_pos else "self"
        owner_all_names, _owner_written = _fn_bound_and_all_names(owner_fn)
        if mixin_written & owner_all_names:
            raise NeedsInput(refusal, NeededInput.PROOF)

        body_stmts = [
            st for idx_s, st in enumerate(mixin_fn.body) if not _is_docstring_or_pass(st, idx_s)
        ]
        probe = _CollapseAstProbe()
        param_read_counts: dict[str, int] = {}
        stack: list[ast.AST] = list(body_stmts)
        while stack:
            cur = stack.pop()
            if probe.nested_scope_name(cur) is not None:
                continue
            name_node = probe.as_name(cur)
            if name_node is not None and name_node.id in bound_params:
                if probe.is_load_ctx(name_node.ctx):
                    param_read_counts[name_node.id] = param_read_counts.get(name_node.id, 0) + 1
            stack.extend(ast.iter_child_nodes(cur))

        stmt_indent = " " * matched_stmt.col_offset
        temp_lines: list[str] = []
        name_subst: dict[str, str] = {}
        if mixin_self != owner_self:
            name_subst[mixin_self] = owner_self
        taken_locals = set(owner_all_names) | mixin_written
        for pname, (pexpr, ptext) in bound_params.items():
            if ptext == pname:
                continue
            if _is_simple_inline_arg_expr(pexpr) or param_read_counts.get(pname, 0) <= 1:
                name_subst[pname] = ptext
            else:
                tmp_name = f"_{mixin.facts.simple_name.lower()}_{pname}"
                if tmp_name in taken_locals:
                    raise NeedsInput(refusal, NeededInput.PROOF)
                taken_locals.add(tmp_name)
                temp_lines.append(f"{stmt_indent}{tmp_name} = {ptext}\n")
                name_subst[pname] = tmp_name

        spliced_lines: list[str] = list(temp_lines)
        if body_stmts:
            raw_body = _replace_names_in_stmt_lines(body_stmts, mixin_lines, name_subst)
            reindented = reindent_source_lines(raw_body, stmt_indent)
            spliced_lines.extend(_apply_type_param_substitutions(reindented, type_param_subs))
        elif len(owner_fn.body) == 1:
            spliced_lines.append(f"{stmt_indent}pass\n")

        inline_spans.append(
            (
                statement_start_line(matched_stmt),
                matched_stmt.end_lineno or matched_stmt.lineno,
                tuple(spliced_lines),
            )
        )
        inlined_stmts.extend(body_stmts)

    return tuple(inline_spans), tuple(inlined_stmts)


def _class_line_bounds(node: ast.ClassDef) -> tuple[int, int]:
    start_line = node.lineno
    if node.decorator_list:
        start_line = min(start_line, node.decorator_list[0].lineno)
    end_line = node.end_lineno or node.lineno
    return start_line, end_line


class _CollapseAstProbe(ShallowAstNodeProbe):
    """Single-dispatch AST probe avoiding type()/isinstance() checks."""

    def __init__(self) -> None:
        self._is_load = False
        self._is_store_or_del = False
        self._is_async_fn = False
        self._is_constant = False
        self._is_starred = False
        self._is_non_void_inline = False
        self._name_id: str | None = None
        self._leaf_name: str | None = None
        self._name_node: ast.Name | None = None
        self._attribute_node: ast.Attribute | None = None
        self._ann_assign: ast.AnnAssign | None = None
        self._expr_value: ast.expr | None = None
        self._await_value: ast.expr | None = None
        self._subscript_name_id: str | None = None
        self._subscript_value: ast.expr | None = None
        self._module: ast.Module | None = None
        self._import_from: ast.ImportFrom | None = None
        self._call: ast.Call | None = None
        self._const_bool: bool | None = None
        self._class_def_name: str = ""
        self._nested_scope_name: str | None = None
        self._fn_def: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    def as_function_def(self, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        self._fn_def = None
        self.visit(node)
        return self._fn_def

    def as_call(self, node: ast.AST) -> ast.Call | None:
        self._call = None
        self.visit(node)
        return self._call

    def as_name(self, node: ast.AST) -> ast.Name | None:
        self._name_node = None
        self.visit(node)
        return self._name_node

    def as_attribute(self, node: ast.AST) -> ast.Attribute | None:
        self._attribute_node = None
        self.visit(node)
        return self._attribute_node

    def as_ann_assign(self, node: ast.AST) -> ast.AnnAssign | None:
        self._ann_assign = None
        self.visit(node)
        return self._ann_assign

    def expr_value(self, node: ast.AST) -> ast.expr | None:
        self._expr_value = None
        self.visit(node)
        return self._expr_value

    def await_value(self, node: ast.AST) -> ast.expr | None:
        self._await_value = None
        self.visit(node)
        return self._await_value

    def subscript_value(self, node: ast.AST) -> ast.expr | None:
        self._subscript_value = None
        self.visit(node)
        return self._subscript_value

    def leaf_name(self, node: ast.AST) -> str | None:
        self._leaf_name = None
        self.visit(node)
        return self._leaf_name

    def nested_scope_name(self, node: ast.AST) -> str | None:
        self._nested_scope_name = None
        self.visit(node)
        return self._nested_scope_name

    def is_async_fn(self, node: ast.AST) -> bool:
        self._is_async_fn = False
        self.visit(node)
        return self._is_async_fn

    def is_constant(self, node: ast.AST) -> bool:
        self._is_constant = False
        self.visit(node)
        return self._is_constant

    def is_starred(self, node: ast.AST) -> bool:
        self._is_starred = False
        self.visit(node)
        return self._is_starred

    def is_non_void_inline_stmt(self, node: ast.AST) -> bool:
        self._is_non_void_inline = False
        self.visit(node)
        return self._is_non_void_inline

    def is_store_or_del_ctx(self, node: ast.AST) -> bool:
        self._is_store_or_del = False
        self.visit(node)
        return self._is_store_or_del

    def constant_bool(self, node: ast.AST) -> bool | None:
        self._const_bool = None
        self.visit(node)
        return self._const_bool

    def is_load_ctx(self, node: ast.AST) -> bool:
        self._is_load = False
        self.visit(node)
        return self._is_load

    def name_id(self, node: ast.AST) -> str | None:
        self._name_id = None
        self.visit(node)
        return self._name_id

    def direct_call_target_name(self, node: ast.AST) -> str | None:
        """Name of `Foo(...)` or `Foo[T](...)`; None for attribute/other callables."""
        self._name_id = None
        self._subscript_name_id = None
        self.visit(node)
        return self._name_id or self._subscript_name_id

    def as_module(self, node: ast.AST) -> ast.Module | None:
        self._module = None
        self.visit(node)
        return self._module

    def as_import_from(self, node: ast.AST) -> ast.ImportFrom | None:
        self._import_from = None
        self.visit(node)
        return self._import_from

    def class_def_name(self, node: ast.AST) -> str:
        self._class_def_name = ""
        self.visit(node)
        return self._class_def_name

    def visit_Load(self, node: ast.Load) -> None:
        self._is_load = True

    def visit_Store(self, node: ast.Store) -> None:
        self._is_store_or_del = True

    def visit_Del(self, node: ast.Del) -> None:
        self._is_store_or_del = True

    def visit_Name(self, node: ast.Name) -> None:
        self._name_id = node.id
        self._leaf_name = node.id
        self._name_node = node

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._leaf_name = node.attr
        self._attribute_node = node

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._ann_assign = node

    def visit_Expr(self, node: ast.Expr) -> None:
        self._expr_value = node.value

    def visit_Await(self, node: ast.Await) -> None:
        self._await_value = node.value

    def visit_Starred(self, node: ast.Starred) -> None:
        self._is_starred = True

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self._subscript_value = node.value
        self._subscript_name_id = _CollapseAstProbe().name_id(node.value)

    def visit_Module(self, node: ast.Module) -> None:
        self._module = node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._import_from = node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_def_name = node.name
        self._nested_scope_name = node.name

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._nested_scope_name = node.name
        self._fn_def = node

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._is_async_fn = True
        self._nested_scope_name = node.name
        self._fn_def = node

    def visit_Return(self, node: ast.Return) -> None:
        self._is_non_void_inline = True

    def visit_Yield(self, node: ast.Yield) -> None:
        self._is_non_void_inline = True

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self._is_non_void_inline = True

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self._is_non_void_inline = True

    def visit_Global(self, node: ast.Global) -> None:
        self._is_non_void_inline = True

    def visit_Call(self, node: ast.Call) -> None:
        self._call = node

    def visit_Constant(self, node: ast.Constant) -> None:
        self._is_constant = True
        if node.value is True or node.value is False:
            self._const_bool = node.value


class _MixinFreeNameCollector(ast.NodeVisitor):
    """Collect loaded identifier names referenced by a mixin class (body + bases)."""

    def __init__(self) -> None:
        self.loaded: set[str] = set()
        self.bound_local: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if _CollapseAstProbe().is_load_ctx(node.ctx):
            self.loaded.add(node.id)
        else:
            self.bound_local.add(node.id)

    def visit_arg(self, node: ast.arg) -> None:
        self.bound_local.add(node.arg)
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.bound_local.add(node.name)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.bound_local.add(node.name)
        self.generic_visit(node)


class _TopLevelBindingsCollector(ast.NodeVisitor):
    """Collect top-level imports and definitions in a module."""

    def __init__(self, module_name: str) -> None:
        self._module_name = module_name
        self.import_stmt_by_name: dict[str, str] = {}
        self.imported_modules: set[str] = set()
        self.local_defs: set[str] = set()
        self.all_bound: set[str] = set()
        self.import_nodes: list[ast.Import | ast.ImportFrom] = []

    def _resolve_import_from_module(self, node: ast.ImportFrom) -> str:
        base = node.module or ""
        if node.level == 0:
            return base
        parts = self._module_name.split(".")
        parent_parts = parts[: max(len(parts) - node.level, 0)]
        if base:
            return ".".join((*parent_parts, base))
        return ".".join(parent_parts)

    def collect_module(self, tree: ast.Module) -> None:
        for stmt in tree.body:
            self.visit(stmt)

    def visit_Import(self, node: ast.Import) -> None:
        self.import_nodes.append(node)
        for alias in node.names:
            bound = alias.asname or alias.name.split(".")[0]
            self.all_bound.add(bound)
            self.imported_modules.add(alias.name)
            line = f"import {alias.name} as {alias.asname}" if alias.asname else f"import {alias.name}"
            self.import_stmt_by_name[bound] = line

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self.import_nodes.append(node)
        resolved = self._resolve_import_from_module(node)
        if resolved:
            self.imported_modules.add(resolved)
        for alias in node.names:
            if alias.name == "*":
                continue
            bound = alias.asname or alias.name
            self.all_bound.add(bound)
            if resolved:
                line = (
                    f"from {resolved} import {alias.name} as {alias.asname}"
                    if alias.asname
                    else f"from {resolved} import {alias.name}"
                )
                self.import_stmt_by_name[bound] = line

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.local_defs.add(node.name)
        self.all_bound.add(node.name)

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            target_name = _CollapseAstProbe().name_id(target)
            if target_name is not None:
                self.local_defs.add(target_name)
                self.all_bound.add(target_name)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        target_name = _CollapseAstProbe().name_id(node.target)
        if target_name is not None:
            self.local_defs.add(target_name)
            self.all_bound.add(target_name)

    def generic_visit(self, node: ast.AST) -> None:
        return


class _SingleValueAstProbe(ast.NodeVisitor, Generic[_TProbe]):
    """Shared base for shallow AST probes extracting one typed value from a node."""

    value: _TProbe

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def of(cls, node: ast.AST) -> _TProbe:
        probe = cls()
        probe.visit(node)
        return probe.value


class _SubscriptArgsProbe(_SingleValueAstProbe[tuple[ast.expr, ...]]):
    """Extract subscript argument expressions from `Base[A, B]` (or empty tuple)."""

    def __init__(self) -> None:
        self.value = ()

    def visit_Subscript(self, node: ast.Subscript) -> None:
        tuple_probe = _TupleEltsProbe()
        tuple_probe.visit(node.slice)
        self.value = tuple_probe.elts if tuple_probe.is_tuple else (node.slice,)


class _TupleEltsProbe(ast.NodeVisitor):
    """Extract elements from an `ast.Tuple` without an `isinstance` check."""

    def __init__(self) -> None:
        self.is_tuple = False
        self.elts: tuple[ast.expr, ...] = ()

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_tuple = True
        self.elts = tuple(node.elts)

    def generic_visit(self, node: ast.AST) -> None:
        return


def _module_has_future_annotations(tree: ast.Module) -> bool:
    for stmt in tree.body:
        imp_from = _CollapseAstProbe().as_import_from(stmt)
        if imp_from is not None and imp_from.module == "__future__":
            if any(alias.name == "annotations" for alias in imp_from.names):
                return True
    return False


class _ScopedRefCollectorBase(ast.NodeVisitor):
    """Shared annotation/type-check/deferred-scope AST visitor for class-collapse rewrites."""

    def __init__(
        self,
        target_name: str,
        owner_name: str,
        excluded_ids: frozenset[int],
        *,
        in_owner_file: bool,
        owner_lineno: int,
        has_future_annotations: bool,
        owner_end_lineno: int = 0,
        owner_node_id: int = 0,
    ) -> None:
        self._target = target_name
        self._owner_name = owner_name
        self._excluded = excluded_ids
        self._in_owner_file = in_owner_file
        self._owner_lineno = owner_lineno
        self._owner_end_lineno = owner_end_lineno or owner_lineno
        self._owner_node_id = owner_node_id
        self._has_future_annotations = has_future_annotations
        self._annotation_depth = 0
        self._isinstance_type_depth = 0
        self._deferred_scope_depth = 0
        self._in_owner_class_body = False
        self._nested_class_depth = 0
        self._comprehension_scope_depth = 0
        self._in_annotated_metadata = False
        self.span_replacements: list[tuple[int, int, int, str]] = []
        self.unsafe_ref = False
        self.unsafe_reason = ""

    def _allow_isinstance_rewrite(self) -> bool:
        return True

    def _precedes_owner_at_import_time(self, lineno: int) -> bool:
        if not self._in_owner_file or self._deferred_scope_depth > 0:
            return False
        return lineno <= self._owner_end_lineno

    def _in_owner_class_body_eval(self) -> bool:
        return self._in_owner_class_body and self._deferred_scope_depth == 0

    def _is_deferred_annotation(self) -> bool:
        return self._annotation_depth > 0 and self._has_future_annotations

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self._visit_annotation(tp)
        for base in node.bases:
            self.visit(base)
        for kw in node.keywords:
            self.visit(kw)
        if self._in_owner_file and id(node) == self._owner_node_id:
            prev = self._in_owner_class_body
            self._in_owner_class_body = True
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._in_owner_class_body = prev
            return
        if self._in_owner_class_body:
            self._nested_class_depth += 1
            try:
                for stmt in node.body:
                    self.visit(stmt)
            finally:
                self._nested_class_depth -= 1
            return
        for stmt in node.body:
            self.visit(stmt)

    def _visit_comprehension_scope(
        self,
        generators: Sequence[ast.comprehension],
        inner_nodes: Sequence[ast.AST],
    ) -> None:
        if generators:
            self.visit(generators[0].iter)
        self._comprehension_scope_depth += 1
        try:
            for idx, gen in enumerate(generators):
                if idx > 0:
                    self.visit(gen.iter)
                self.visit(gen.target)
                for cond in gen.ifs:
                    self.visit(cond)
            for item in inner_nodes:
                self.visit(item)
        finally:
            self._comprehension_scope_depth -= 1

    def _visit_elt_comprehension(
        self,
        node: ast.ListComp | ast.SetComp | ast.GeneratorExp,
    ) -> None:
        self._visit_comprehension_scope(node.generators, (node.elt,))

    visit_ListComp = _visit_elt_comprehension
    visit_SetComp = _visit_elt_comprehension
    visit_GeneratorExp = _visit_elt_comprehension

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._visit_comprehension_scope(node.generators, (node.key, node.value))

    def _visit_annotation(self, node: ast.AST) -> None:
        self._annotation_depth += 1
        try:
            self.visit(node)
        finally:
            self._annotation_depth -= 1

    def _visit_optional_annotations(self, nodes: Iterable[ast.AST | None]) -> None:
        for node in nodes:
            if node is not None:
                self._visit_annotation(node)

    def _visit_deferred_body(self, stmts: Sequence[ast.AST]) -> None:
        self._deferred_scope_depth += 1
        try:
            for stmt in stmts:
                self.visit(stmt)
        finally:
            self._deferred_scope_depth -= 1

    def _visit_function(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        for tp in node.type_params:
            self._visit_annotation(tp)
        args = node.args
        all_args = [
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *(a for a in (args.vararg, args.kwarg) if a is not None),
        ]
        self._visit_optional_annotations((*(a.annotation for a in all_args), node.returns))
        for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
            self.visit(default)
        self._visit_deferred_body(node.body)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        args = node.args
        for default in (*args.defaults, *(d for d in args.kw_defaults if d is not None)):
            self.visit(default)
        self._visit_deferred_body((node.body,))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._visit_annotation(node.annotation)
        if node.value is not None:
            self.visit(node.value)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self.visit(node.name)
        for tp in node.type_params:
            self._visit_annotation(tp)
        self._visit_annotation(node.value)

    def visit(self, node: ast.AST) -> None:
        if self.unsafe_ref or id(node) in self._excluded:
            return
        super().visit(node)

    def _visit_type_check_call(self, node: ast.Call) -> None:
        self.visit(node.func)
        self.visit(node.args[0])
        self._isinstance_type_depth += 1
        try:
            self.visit(node.args[1])
        finally:
            self._isinstance_type_depth -= 1
        for extra in node.args[2:]:
            self.visit(extra)
        for kw in node.keywords:
            self.visit(kw)

    def _visit_cast_call(self, node: ast.Call) -> None:
        self.visit(node.func)
        self._visit_annotation(node.args[0])
        for extra in node.args[1:]:
            self.visit(extra)
        for kw in node.keywords:
            self.visit(kw)

    def _is_explicit_super_on_target(self, node: ast.Call) -> bool:
        if not node.args:
            return False
        return _CollapseAstProbe().name_id(node.args[0]) == self._target

    def visit_Call(self, node: ast.Call) -> None:
        target_func = _CollapseAstProbe().direct_call_target_name(node.func)
        if target_func == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}` is directly instantiated at line {node.lineno}; "
                "a concrete instantiated class cannot be collapsed into its subclass."
            )
            return
        if target_func is not None:
            special_handlers = {
                "isinstance": self._visit_type_check_call,
                "issubclass": self._visit_type_check_call,
                "cast": self._visit_cast_call,
            }
            if target_func in special_handlers and len(node.args) >= 2:
                special_handlers[target_func](node)
                return
            if target_func == "super" and self._is_explicit_super_on_target(node):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"explicit `super({self._target}, ...)` call changes MRO search start."
                )
                return
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if _base_simple_name(node.value) == "Annotated":
            self.visit(node.value)
            sub_args = _SubscriptArgsProbe.of(node)
            if sub_args:
                self.visit(sub_args[0])
                saved_ann_depth = self._annotation_depth
                saved_meta = self._in_annotated_metadata
                self._annotation_depth = 0
                self._in_annotated_metadata = True
                try:
                    for meta_arg in sub_args[1:]:
                        self.visit(meta_arg)
                finally:
                    self._annotation_depth = saved_ann_depth
                    self._in_annotated_metadata = saved_meta
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self._target:
            return
        if not _CollapseAstProbe().is_load_ctx(node.ctx):
            self.unsafe_ref = True
            return
        if self._in_annotated_metadata:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}` is used as runtime `Annotated[...]` metadata at line "
                f"{node.lineno} and cannot be collapsed."
            )
            return
        if self._annotation_depth > 0:
            if not self._has_future_annotations and self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"import-time annotation referencing `{self._target}` at line {node.lineno} "
                    f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                )
                return
            self.span_replacements.append(
                (node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name)
            )
            return
        if self._isinstance_type_depth > 0:
            if not self._allow_isinstance_rewrite():
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"runtime `isinstance`/`issubclass` check against `{self._target}` at line "
                    f"{node.lineno} cannot be safely rewritten to `{self._owner_name}`."
                )
                return
            if self._precedes_owner_at_import_time(node.lineno):
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"import-time type check referencing `{self._target}` at line {node.lineno} "
                    f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                )
                return
            self.span_replacements.append(
                (node.lineno, node.col_offset, node.col_offset + len(node.id), self._owner_name)
            )
            return
        self.unsafe_ref = True
        self.unsafe_reason = (
            f"`{self._target}` is referenced as a runtime value at line {node.lineno}; "
            f"collapsing it into `{self._owner_name}` would change runtime class identity "
            "or break import-time evaluation."
        )


class _MixinNameRefCollector(_ScopedRefCollectorBase):
    """Find all references to `target_name` outside excluded AST subtrees.

    Permits safe rewrites in type annotations, `isinstance`/`issubclass` type
    arguments, and non-overridden `Mixin.attr` accesses (provided no import-time
    forward reference precedes `owner_lineno` in `owner_file_path`). Refuses
    direct calls, `super(Mixin, ...)`, and runtime value bindings/arguments.
    """

    def __init__(
        self,
        target_name: str,
        owner_name: str,
        excluded_ids: frozenset[int],
        *,
        owner_members: frozenset[str],
        mixin_members: frozenset[str],
        promoted_base: str,
        can_use_promoted_base: bool,
        in_owner_file: bool,
        owner_lineno: int,
        has_future_annotations: bool,
        owner_end_lineno: int = 0,
        owner_node_id: int = 0,
        hoisted_mixin_members: frozenset[str] = frozenset(),
        owner_is_generic: bool = True,
        owner_fixed_type_args: tuple[str, ...] = (),
        owner_type_params: tuple[str, ...] = (),
        owner_defaulted_type_params: frozenset[str] = frozenset(),
        mixin_type_params: tuple[str, ...] = (),
        body_type_param_subs: Mapping[str, str] = MappingProxyType({}),
    ) -> None:
        super().__init__(
            target_name,
            owner_name,
            excluded_ids,
            in_owner_file=in_owner_file,
            owner_lineno=owner_lineno,
            has_future_annotations=has_future_annotations,
            owner_end_lineno=owner_end_lineno,
            owner_node_id=owner_node_id,
        )
        self._owner_members = owner_members
        self._mixin_members = mixin_members
        self._hoisted_mixin_members = hoisted_mixin_members
        self._promoted_base = promoted_base
        self._can_use_promoted_base = can_use_promoted_base
        self._owner_is_generic = owner_is_generic
        self._owner_fixed_type_args = owner_fixed_type_args
        self._owner_type_params = owner_type_params
        self._owner_defaulted_type_params = owner_defaulted_type_params
        self._mixin_type_params = mixin_type_params
        self._body_type_param_subs = body_type_param_subs

    def _targets_annotated_subscript(self, node: ast.Subscript) -> bool:
        if self._annotation_depth <= 0:
            return False
        return _CollapseAstProbe().name_id(node.value) == self._target

    def _slice_contains_target_name(self, expr: ast.expr) -> bool:
        probe = _CollapseAstProbe()
        return any(probe.name_id(child) == self._target for child in ast.walk(expr))

    def _projected_generic_subscript(
        self,
        caller_args: tuple[str, ...],
        lineno: int,
    ) -> str | None:
        """Compute replacement text for `target[caller_args]` or set `unsafe_ref` and return `None`."""
        effective_args = (
            tuple(
                _apply_type_param_substitutions([arg], dict(self._body_type_param_subs))[0]
                for arg in caller_args
            )
            if self._body_type_param_subs
            else caller_args
        )
        if not self._owner_fixed_type_args:
            if not self._owner_is_generic:
                return self._owner_name
            if self._mixin_type_params and self._owner_type_params == self._mixin_type_params:
                return f"{self._owner_name}[{', '.join(caller_args)}]"
            if not self._mixin_type_params and not self._owner_type_params:
                return f"{self._owner_name}[{', '.join(caller_args)}]"
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} cannot be mapped "
                f"to `{self._owner_name}` type parameter(s) ({', '.join(self._owner_type_params)})."
            )
            return None

        if len(caller_args) != len(self._owner_fixed_type_args):
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} has {len(caller_args)} "
                f"type argument(s), while `{self._owner_name}` specializes `{self._target}` with "
                f"{len(self._owner_fixed_type_args)} (`[{', '.join(self._owner_fixed_type_args)}]`)."
            )
            return None

        if not self._owner_is_generic:
            if effective_args != self._owner_fixed_type_args:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} differs "
                    f"from `{self._owner_name}`'s specialization "
                    f"`[{', '.join(self._owner_fixed_type_args)}]`; collapsing into non-generic "
                    f"`{self._owner_name}` would break generic type arguments."
                )
                return None
            return self._owner_name

        if not self._owner_type_params:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} cannot be projected "
                f"onto generic `{self._owner_name}` without explicit owner type parameters."
            )
            return None

        owner_param_set = frozenset(self._owner_type_params)
        bound_effective: dict[str, str] = {}
        bound_raw: dict[str, str] = {}
        for base_arg, raw_arg, eff_arg in zip(
            self._owner_fixed_type_args, caller_args, effective_args, strict=True
        ):
            if base_arg not in owner_param_set:
                continue
            prev = bound_effective.get(base_arg)
            if prev is not None and prev != eff_arg:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} binds "
                    f"`{self._owner_name}` type parameter `{base_arg}` to conflicting arguments "
                    f"`{prev}` and `{eff_arg}`."
                )
                return None
            bound_effective[base_arg] = eff_arg
            bound_raw[base_arg] = raw_arg

        for base_arg, eff_arg in zip(self._owner_fixed_type_args, effective_args, strict=True):
            if base_arg in owner_param_set:
                continue
            expected_arg = (
                _apply_type_param_substitutions([base_arg], bound_effective)[0]
                if bound_effective
                else base_arg
            )
            if eff_arg != expected_arg:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} differs "
                    f"from `{self._owner_name}`'s specialization "
                    f"`[{', '.join(self._owner_fixed_type_args)}]`; collapsing into "
                    f"`{self._owner_name}` would break generic type arguments."
                )
                return None

        projected_args: list[str] = []
        skipped_default = False
        for param in self._owner_type_params:
            raw_bound = bound_raw.get(param)
            if raw_bound is not None:
                if skipped_default:
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} leaves "
                        f"an earlier defaulted `{self._owner_name}` type parameter unbound before `{param}`."
                    )
                    return None
                projected_args.append(raw_bound)
            elif param in self._owner_defaulted_type_params:
                skipped_default = True
            else:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}[{', '.join(caller_args)}]` at line {lineno} does not bind "
                    f"required `{self._owner_name}` type parameter `{param}`."
                )
                return None

        return (
            f"{self._owner_name}[{', '.join(projected_args)}]"
            if projected_args
            else self._owner_name
        )

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._targets_annotated_subscript(node):
            needs_projection = (
                not self._owner_is_generic
                or bool(self._owner_fixed_type_args)
                or (
                    bool(self._mixin_type_params)
                    and self._owner_type_params != self._mixin_type_params
                )
            )
            if needs_projection:
                if self._slice_contains_target_name(node.slice):
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"nested generic subscript referencing `{self._target}` at line "
                        f"{node.lineno} cannot be safely rewritten into `{self._owner_name}`."
                    )
                    return
                caller_args = tuple(ast.unparse(arg) for arg in _SubscriptArgsProbe.of(node))
                replacement = self._projected_generic_subscript(caller_args, node.lineno)
                if replacement is None:
                    return
                if node.end_lineno != node.lineno or node.end_col_offset is None:
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"multiline generic subscript `{self._target}[...]` at line {node.lineno} "
                        f"cannot be safely rewritten into `{self._owner_name}`."
                    )
                    return
                if not self._has_future_annotations and self._precedes_owner_at_import_time(
                    node.lineno
                ):
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"import-time annotation referencing `{self._target}` at line {node.lineno} "
                        f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                    )
                    return
                self.span_replacements.append(
                    (node.lineno, node.col_offset, node.end_col_offset, replacement)
                )
                return
        super().visit_Subscript(node)

    def _can_rewrite_to_promoted_base(self, attr_name: str) -> bool:
        if not (self._promoted_base and self._can_use_promoted_base):
            return False
        return attr_name not in self._mixin_members

    def _bare_class_attr_end_col(self, node: ast.Attribute) -> int:
        if node.attr not in self._hoisted_mixin_members:
            return 0
        if not _CollapseAstProbe().is_load_ctx(node.ctx):
            return 0
        if self._nested_class_depth > 0 or self._comprehension_scope_depth > 0:
            return 0
        if node.lineno != node.end_lineno:
            return 0
        return node.end_col_offset or 0

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self._target:
            self.unsafe_ref = True
            self.unsafe_reason = (
                f"attribute reference `.{self._target}` at line {node.lineno} "
                "cannot be safely rewritten."
            )
            return
        if _CollapseAstProbe().name_id(node.value) == self._target:
            if not self._in_owner_file and self._annotation_depth == 0:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}.{node.attr}` is accessed as a runtime class attribute from "
                    f"an external module at line {node.lineno}; collapsing `{self._target}` into "
                    f"`{self._owner_name}` would change runtime class identity or callers."
                )
                return
            if self._mixin_members and node.attr not in self._mixin_members:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}.{node.attr}` accesses an inherited member on "
                    f"`{self._target}` (which declares own members); rewriting to "
                    f"`{self._promoted_base or self._owner_name}` would change `cls` and drop or alter fields."
                )
                return
            if self._can_rewrite_to_promoted_base(node.attr):
                self.span_replacements.append(
                    (
                        node.value.lineno,
                        node.value.col_offset,
                        node.value.col_offset + len(self._target),
                        self._promoted_base,
                    )
                )
                return
            if node.attr in self._owner_members:
                self.unsafe_ref = True
                self.unsafe_reason = (
                    f"`{self._target}.{node.attr}` targets a member overridden by "
                    f"`{self._owner_name}` and cannot be rewritten to "
                    f"`{self._owner_name}.{node.attr}`."
                )
                return
            if not self._is_deferred_annotation():
                if self._in_owner_class_body_eval():
                    end_col = self._bare_class_attr_end_col(node)
                    if end_col > 0:
                        self.span_replacements.append(
                            (
                                node.lineno,
                                node.col_offset,
                                end_col,
                                node.attr,
                            )
                        )
                        return
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"class-body attribute access `{self._target}.{node.attr}` at line "
                        f"{node.lineno} inside `{self._owner_name}` cannot be safely rewritten "
                        f"before `{self._owner_name}` is bound."
                    )
                    return
                if self._precedes_owner_at_import_time(node.lineno):
                    self.unsafe_ref = True
                    self.unsafe_reason = (
                        f"import-time attribute access `{self._target}.{node.attr}` at line {node.lineno} "
                        f"precedes `{self._owner_name}` (line {self._owner_lineno})."
                    )
                    return
            self.span_replacements.append(
                (
                    node.value.lineno,
                    node.value.col_offset,
                    node.value.col_offset + len(self._target),
                    self._owner_name,
                )
            )
            return
        self.generic_visit(node)


def _import_insertion_line(
    tree: ast.Module,
    import_nodes: list[ast.Import | ast.ImportFrom],
    skip_lines: frozenset[int],
) -> int:
    """Return 1-indexed line after which new top-level imports can be safely inserted."""
    candidates = [
        node.end_lineno or node.lineno
        for node in import_nodes
        if not any(ln in skip_lines for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1))
    ]
    if candidates:
        return max(candidates)
    if tree.body and _is_string_expr_stmt(tree.body[0]):
        return tree.body[0].end_lineno or tree.body[0].lineno
    return 0


def _append_import_lines_edit(
    file_path: str,
    source: str,
    tree: ast.Module,
    import_nodes: list[ast.Import | ast.ImportFrom],
    new_lines: tuple[str, ...],
    skip_lines: frozenset[int],
    rationale: str,
) -> SourceInsertion:
    src_lines = source.splitlines(keepends=True)
    insert_after = _import_insertion_line(tree, import_nodes, skip_lines)
    formatted = tuple(f"{line}\n" for line in new_lines)
    prefix = (
        ("\n",)
        if insert_after > 0 and not src_lines[insert_after - 1].endswith("\n")
        else ()
    )
    return SourceInsertion(
        file_path=file_path,
        insertion_line=insert_after + 1,
        inserted_lines=(*prefix, *formatted),
        rationale=rationale,
    )


def _matches_rewritable_span(span_text: str, old_name: str, replacement: str) -> bool:
    if span_text == old_name:
        return True
    if span_text.replace(" ", "") == f"{old_name}.{replacement}":
        return True
    return span_text.startswith(f"{old_name}[") and span_text.endswith("]")


def _apply_span_replacements_to_lines(
    src_lines: Sequence[str],
    replacements: Sequence[tuple[int, int, int, str]],
    old_name: str,
) -> dict[int, str]:
    """Return `{lineno: updated_line}` for exact `(lineno, col_offset, end_col_offset, repl)` spans."""
    if not replacements:
        return {}
    by_line: dict[int, list[tuple[int, int, str]]] = {}
    for lineno, col, end_col, replacement in replacements:
        by_line.setdefault(lineno, []).append((col, end_col, replacement))
    updated_by_line: dict[int, str] = {}
    for lineno in sorted(by_line):
        line_text = src_lines[lineno - 1]
        updated = line_text
        for col, end_col, replacement in sorted(by_line[lineno], reverse=True):
            span_text = updated[col:end_col]
            if _matches_rewritable_span(span_text, old_name, replacement):
                updated = f"{updated[:col]}{replacement}{updated[end_col:]}"
        if updated != line_text:
            updated_by_line[lineno] = updated
    return updated_by_line


def _rewrite_name_spans_edits(
    file_path: str,
    source: str,
    replacements: list[tuple[int, int, int, str]],
    old_name: str,
    rationale: str,
) -> tuple[SourceSpanEdit, ...]:
    """Rewrite exact `(lineno, col_offset, end_col_offset, replacement)` spans."""
    if not replacements:
        return ()
    src_lines = source.splitlines(keepends=True)
    updated_by_line = _apply_span_replacements_to_lines(src_lines, replacements, old_name)
    return tuple(
        SourceSpanEdit.from_replacement_lines(
            file_path=file_path,
            start_line=lineno,
            end_line=lineno,
            replacement_lines=(updated,),
            rationale=rationale,
        )
        for lineno, updated in updated_by_line.items()
    )


@dataclass(frozen=True, slots=True)
class _MixinRefRewriteSpec:
    """Shared mixin-to-owner rewrite facts for `_MixinNameRefCollector`."""

    target_name: str
    owner_name: str
    owner_members: frozenset[str]
    mixin_members: frozenset[str]
    promoted_base: str
    hoisted_mixin_members: frozenset[str] = frozenset()
    owner_is_generic: bool = True
    owner_fixed_type_args: tuple[str, ...] = ()
    owner_type_params: tuple[str, ...] = ()
    owner_defaulted_type_params: frozenset[str] = frozenset()
    mixin_type_params: tuple[str, ...] = ()

    def collector(
        self,
        *,
        excluded_ids: frozenset[int],
        can_use_promoted_base: bool,
        in_owner_file: bool,
        owner_lineno: int,
        has_future_annotations: bool,
        owner_end_lineno: int = 0,
        owner_node_id: int = 0,
        body_type_param_subs: Mapping[str, str] = MappingProxyType({}),
    ) -> _MixinNameRefCollector:
        return _MixinNameRefCollector(
            self.target_name,
            self.owner_name,
            excluded_ids,
            owner_members=self.owner_members,
            mixin_members=self.mixin_members,
            promoted_base=self.promoted_base,
            can_use_promoted_base=can_use_promoted_base,
            in_owner_file=in_owner_file,
            owner_lineno=owner_lineno,
            has_future_annotations=has_future_annotations,
            owner_end_lineno=owner_end_lineno,
            owner_node_id=owner_node_id,
            hoisted_mixin_members=self.hoisted_mixin_members,
            owner_is_generic=self.owner_is_generic,
            owner_fixed_type_args=self.owner_fixed_type_args,
            owner_type_params=self.owner_type_params,
            owner_defaulted_type_params=self.owner_defaulted_type_params,
            mixin_type_params=self.mixin_type_params,
            body_type_param_subs=body_type_param_subs,
        )


def _collect_folded_mixin_self_ref_replacements(
    *,
    mixin_node: ast.ClassDef,
    mixin_source: str,
    owner_member_names: frozenset[str],
    inherited_concrete_methods: frozenset[str],
    owner_has_future_annotations: bool,
    rewrite_spec: _MixinRefRewriteSpec,
    body_type_param_subs: Mapping[str, str] = MappingProxyType({}),
) -> tuple[tuple[int, int, int, str], ...]:
    """Rewrite safe self-references to `mixin_name` inside folded body statements."""
    if rewrite_spec.target_name not in mixin_source:
        return ()
    kept_stmts = _kept_mixin_body_statements(
        mixin_node, owner_member_names, inherited_concrete_methods
    )
    if not kept_stmts:
        return ()
    collector = rewrite_spec.collector(
        excluded_ids=frozenset(),
        can_use_promoted_base=bool(rewrite_spec.promoted_base),
        in_owner_file=True,
        owner_lineno=(mixin_node.end_lineno or mixin_node.lineno) + 1,
        has_future_annotations=owner_has_future_annotations,
        body_type_param_subs=body_type_param_subs,
    )
    for stmt in kept_stmts:
        collector.visit(stmt)
    if collector.unsafe_ref:
        detail = (
            collector.unsafe_reason
            or f"`{rewrite_spec.target_name}` has non-rewritable self-reference inside its folded body."
        )
        raise NeedsInput(detail, NeededInput.SOURCE_CHANGE)
    return tuple(collector.span_replacements)


def _resolve_mixin_import_module(
    mixin_module_name: str,
    owner_bindings: _TopLevelBindingsCollector,
    mixin_name: str,
) -> str:
    """Preserve any package prefix `owner` used to import `mixin_name` (e.g. under `--root src/pkg`)."""
    for imp in owner_bindings.import_nodes:
        imp_from = _CollapseAstProbe().as_import_from(imp)
        if imp_from is None:
            continue
        if any(alias.name == mixin_name for alias in imp_from.names):
            resolved = owner_bindings._resolve_import_from_module(imp_from)
            if resolved == mixin_module_name or resolved.endswith(f".{mixin_module_name}"):
                return resolved
    return mixin_module_name


def _collect_cross_file_imports(
    mixin_node: ast.ClassDef,
    mixin_module_name: str,
    mixin_bindings: _TopLevelBindingsCollector,
    owner_module_name: str,
    owner_bindings: _TopLevelBindingsCollector,
    mixin_name: str,
    owner_name: str,
    *,
    include_decorators: bool = False,
    carried_keywords: tuple[ast.keyword, ...] | None = None,
    carried_bases: tuple[ast.expr, ...] | None = None,
    carried_body: tuple[ast.stmt, ...] | None = None,
) -> tuple[str, ...]:
    """Return import lines needed by `mixin_node` that are not yet bound in `owner`."""
    collector = _MixinFreeNameCollector()
    if include_decorators:
        for decorator in mixin_node.decorator_list:
            collector.visit(decorator)
    bases_to_scan = mixin_node.bases if carried_bases is None else carried_bases
    for base in bases_to_scan:
        collector.visit(base)
    keywords_to_scan = (
        tuple(kw for kw in mixin_node.keywords if kw.arg == "metaclass")
        if carried_keywords is None
        else carried_keywords
    )
    for kw in keywords_to_scan:
        collector.visit(kw.value)
    body_to_scan = mixin_node.body if carried_body is None else carried_body
    for stmt in body_to_scan:
        collector.visit(stmt)
    needed_names = sorted(
        collector.loaded - collector.bound_local - owner_bindings.all_bound - {mixin_name, owner_name}
    )
    resolved_mixin_mod = _resolve_mixin_import_module(
        mixin_module_name, owner_bindings, mixin_name
    )
    imports_to_add: list[str] = []
    for name in needed_names:
        if name in mixin_bindings.import_stmt_by_name:
            stmt_line = mixin_bindings.import_stmt_by_name[name]
            if stmt_line not in imports_to_add:
                imports_to_add.append(stmt_line)
        elif name in mixin_bindings.local_defs:
            if owner_module_name in mixin_bindings.imported_modules:
                raise NeedsInput(
                    f"cross-file mixin `{mixin_name}` uses local symbol `{name}` from "
                    f"`{mixin_module_name}` which already imports `{owner_module_name}`.",
                    NeededInput.PROOF,
                )
            stmt_line = f"from {resolved_mixin_mod} import {name}"
            if stmt_line not in imports_to_add:
                imports_to_add.append(stmt_line)
    return tuple(imports_to_add)


def _apply_cross_file_import_edits(
    edits: list[NominalSourceEdit],
    mixin_module_name: str,
    owner_file_path: str,
    owner_source: str,
    owner_mod: ast.Module,
    owner_bindings: _TopLevelBindingsCollector,
    mixin_name: str,
    imports_to_add: tuple[str, ...],
    rationale: str,
) -> None:
    """Drop all imports of deleted `mixin_name` in `owner_file_path` and add `imports_to_add`."""
    matching_imports = [
        imp_from
        for imp in owner_bindings.import_nodes
        if (imp_from := _CollapseAstProbe().as_import_from(imp)) is not None
        and (
            (resolved := owner_bindings._resolve_import_from_module(imp_from)) == mixin_module_name
            or resolved.endswith(f".{mixin_module_name}")
        )
        and any(alias.name == mixin_name for alias in imp_from.names)
    ]
    dropped_import_lines = frozenset(
        ln
        for imp_from in matching_imports
        for ln in range(imp_from.lineno, (imp_from.end_lineno or imp_from.lineno) + 1)
    )
    replace_in_place = bool(imports_to_add and matching_imports) and (
        _import_insertion_line(owner_mod, owner_bindings.import_nodes, dropped_import_lines) <= 0
    )
    inserted_in_place = False
    for imp_from in matching_imports:
        if any(alias.name == mixin_name and alias.asname for alias in imp_from.names):
            raise NeedsInput(
                f"`{mixin_name}` is imported with an alias in `{owner_file_path}`.",
                NeededInput.PROOF,
            )
        start_ln = imp_from.lineno
        end_ln = imp_from.end_lineno or imp_from.lineno
        remaining = [alias for alias in imp_from.names if alias.name != mixin_name]
        indent = " " * imp_from.col_offset
        replacement_lines: list[str] = []
        if remaining:
            mod_str = f"{'.' * imp_from.level}{imp_from.module or ''}"
            names_str = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining
            )
            replacement_lines.append(f"{indent}from {mod_str} import {names_str}\n")
        if replace_in_place and not inserted_in_place:
            replacement_lines.extend(f"{line}\n" for line in imports_to_add)
            inserted_in_place = True
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=owner_file_path,
                start_line=start_ln,
                end_line=end_ln,
                replacement_lines=tuple(replacement_lines),
                rationale=rationale,
            )
        )
    if imports_to_add and not inserted_in_place:
        edits.append(
            _append_import_lines_edit(
                owner_file_path,
                owner_source,
                owner_mod,
                owner_bindings.import_nodes,
                imports_to_add,
                dropped_import_lines,
                rationale,
            )
        )


def _rewrite_external_mixin_references(
    snapshot: CodemodSourceSnapshot,
    mixin_file_path: str,
    mixin_module_name: str,
    mixin_node: ast.ClassDef,
    owner_file_path: str,
    owner_module_name: str,
    owner_node: ast.ClassDef,
    rationale: str,
    *,
    rewrite_spec: _MixinRefRewriteSpec,
) -> tuple[tuple[NominalSourceEdit, ...], dict[int, str]]:
    """Rewrite safe external references from `mixin_name` to `owner_name` across the repo.

    Returns `(non_owner_edits, owner_updated_lines)` so edits touching `owner_file_path`
    compose cleanly with `_append_folded_member_edits` without overlapping line spans.
    """
    mixin_name = rewrite_spec.target_name
    owner_name = rewrite_spec.owner_name
    promoted_base = rewrite_spec.promoted_base
    promoted_base_root = promoted_base.split(".", 1)[0]
    owner_end_lineno = owner_node.end_lineno or owner_node.lineno
    edits: list[NominalSourceEdit] = []
    owner_updated_lines: dict[int, str] = {}
    for parsed in snapshot.parsed_modules:
        if mixin_name not in parsed.source:
            continue
        file_path = parsed.file_path
        syntax = parsed.syntax_index
        tree = syntax.module
        excluded: set[int] = set()
        owner_node_id = 0
        in_defining_files = file_path in (mixin_file_path, owner_file_path)
        if in_defining_files:
            # Held targets can outlive ParsedModule's AST cache. Bind exclusions
            # and owner-body identity to the same tree the collector will visit.
            if file_path == mixin_file_path:
                excluded.add(id(syntax.classes_by_line[mixin_node.lineno]))
            if file_path == owner_file_path:
                current_owner = syntax.classes_by_line[owner_node.lineno]
                excluded.update(id(base) for base in current_owner.bases)
                owner_node_id = id(current_owner)
        is_package = parsed.file_path.endswith("/__init__.py") or parsed.file_path.endswith(
            "\\__init__.py"
        )
        bindings = _TopLevelBindingsCollector(
            f"{parsed.module_name}.__init__" if is_package else parsed.module_name
        )
        bindings.collect_module(tree)
        can_use_promoted_base = bool(promoted_base) and (
            in_defining_files or promoted_base_root in bindings.all_bound
        )
        is_owner_file = file_path == owner_file_path
        collector = rewrite_spec.collector(
            excluded_ids=frozenset(excluded),
            can_use_promoted_base=can_use_promoted_base,
            in_owner_file=is_owner_file,
            owner_lineno=owner_node.lineno,
            has_future_annotations=_module_has_future_annotations(tree),
            owner_end_lineno=owner_end_lineno if is_owner_file else 0,
            owner_node_id=owner_node_id,
        )
        collector.visit(tree)
        if collector.unsafe_ref:
            detail = (
                collector.unsafe_reason
                or f"`{mixin_name}` has non-rewritable external reference in `{file_path}`."
            )
            raise NeedsInput(detail, NeededInput.SOURCE_CHANGE)
        uses_owner_name = any(repl == owner_name for *_span, repl in collector.span_replacements)
        if in_defining_files:
            if collector.span_replacements:
                if is_owner_file:
                    owner_updated_lines = _apply_span_replacements_to_lines(
                        parsed.source.splitlines(keepends=True),
                        collector.span_replacements,
                        mixin_name,
                    )
                else:
                    edits.extend(
                        _rewrite_name_spans_edits(
                            file_path,
                            parsed.source,
                            collector.span_replacements,
                            mixin_name,
                            rationale,
                        )
                    )
                if uses_owner_name and file_path == mixin_file_path:
                    if mixin_file_path != owner_file_path and owner_name not in bindings.all_bound:
                        edits.append(
                            _append_import_lines_edit(
                                file_path,
                                parsed.source,
                                tree,
                                bindings.import_nodes,
                                (f"from {owner_module_name} import {owner_name}",),
                                frozenset(),
                                rationale,
                            )
                        )
            continue

        # Third-party module: check ImportFrom statements importing mixin_name
        matching_imports = [
            imp_from
            for imp in bindings.import_nodes
            if (imp_from := _CollapseAstProbe().as_import_from(imp)) is not None
            and (
                (resolved := bindings._resolve_import_from_module(imp_from)) == mixin_module_name
                or resolved.endswith(f".{mixin_module_name}")
            )
            and any(alias.name == mixin_name for alias in imp_from.names)
        ]
        if not matching_imports:
            continue
        # Preserve package prefix (e.g. under `--root src/pkg`) when emitting owner import
        resolved_owner_mod = owner_module_name
        first_resolved = bindings._resolve_import_from_module(matching_imports[0])
        if first_resolved.endswith(f".{mixin_module_name}"):
            prefix = first_resolved[: -(len(mixin_module_name) + 1)]
            if prefix and not owner_module_name.startswith(f"{prefix}."):
                resolved_owner_mod = f"{prefix}.{owner_module_name}"
        owner_import_line = (
            f"from {resolved_owner_mod} import {owner_name}"
            if uses_owner_name and owner_name not in bindings.all_bound
            else ""
        )
        # Rewrite matching ImportFrom(s) and Name references
        skip_lines: set[int] = set()
        inserted_in_place = False
        for imp in matching_imports:
            if any(alias.name == mixin_name and alias.asname for alias in imp.names):
                raise NeedsInput(
                    f"`{mixin_name}` is imported with an alias in `{file_path}`.",
                    NeededInput.PROOF,
                )
            start_ln = imp.lineno
            end_ln = imp.end_lineno or imp.lineno
            skip_lines.update(range(start_ln, end_ln + 1))
            remaining = [alias for alias in imp.names if alias.name != mixin_name]
            repl_lines: list[str] = []
            if remaining:
                mod_str = f"{'.' * imp.level}{imp.module or ''}"
                names_str = ", ".join(
                    f"{a.name} as {a.asname}" if a.asname else a.name for a in remaining
                )
                repl_lines.append(f"from {mod_str} import {names_str}\n")
            if owner_import_line and not inserted_in_place:
                repl_lines.append(f"{owner_import_line}\n")
                inserted_in_place = True
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=file_path,
                    start_line=start_ln,
                    end_line=end_ln,
                    replacement_lines=tuple(repl_lines),
                    rationale=rationale,
                )
            )
        if owner_import_line and not inserted_in_place:
            edits.append(
                _append_import_lines_edit(
                    file_path,
                    parsed.source,
                    tree,
                    bindings.import_nodes,
                    (owner_import_line,),
                    frozenset(skip_lines),
                    rationale,
                )
            )
        if collector.span_replacements:
            edits.extend(
                _rewrite_name_spans_edits(
                    file_path,
                    parsed.source,
                    collector.span_replacements,
                    mixin_name,
                    rationale,
                )
            )
    return tuple(edits), owner_updated_lines


_REGISTERING_FAMILY_BASE_NAMES: frozenset[str] = frozenset(
    {
        "DeclaredFamily",
        "DeclaredChoice",
        "TitledChoice",
        "AutoRegisterMeta",
        "KeyedAutoRegistry",
        "AutoRegistry",
    }
)


class _NoneConstantProbe(ast.NodeVisitor):
    """True when visited node is the literal `None` constant."""

    def __init__(self) -> None:
        self.is_none = False

    def visit_Constant(self, node: ast.Constant) -> None:
        self.is_none = node.value is None

    def generic_visit(self, node: ast.AST) -> None:
        return

    @classmethod
    def matches(cls, node: ast.AST) -> bool:
        probe = cls()
        probe.visit(node)
        return probe.is_none


class _ClassBodyDeclaredNameNoneProbe(ast.NodeVisitor):
    """Collect top-level attribute assignments in a class body."""

    def __init__(self) -> None:
        self.assigned_values: dict[str, ast.AST] = {}
        self.assigned_names: set[str] = set()

    def visit_Assign(self, node: ast.Assign) -> None:
        for target in node.targets:
            name = _CollapseAstProbe().name_id(target)
            if name is not None:
                self.assigned_names.add(name)
                self.assigned_values[name] = node.value

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        name = _CollapseAstProbe().name_id(node.target)
        if name is not None:
            self.assigned_names.add(name)
            if node.value is not None:
                self.assigned_values[name] = node.value

    def generic_visit(self, node: ast.AST) -> None:
        return

    def declares_family_root(self, mixin: OverlapClass) -> bool:
        if mixin.facts.declares_autoregister_meta or "__registry__" in self.assigned_names:
            return True
        if any(kw.arg == "affix" for kw in mixin.node.keywords):
            return True
        return any(
            base.rsplit(".", 1)[-1] in _REGISTERING_FAMILY_BASE_NAMES
            for base in mixin.facts.declared_base_names
        )

    def is_unregistered_member(self, mixin: OverlapClass) -> bool:
        if mixin.facts.is_abstract:
            return True
        if "declared_name" in self.assigned_values and _NoneConstantProbe.matches(
            self.assigned_values["declared_name"]
        ):
            return True
        return any(
            kw.arg == "declared_name" and _NoneConstantProbe.matches(kw.value)
            for kw in mixin.node.keywords
        )


_STDLIB_INERT_INIT_SUBCLASS_BASES: frozenset[str] = frozenset(
    {
        "builtins.object",
        "abc.ABC",
        "typing.Generic",
        "typing.Protocol",
        "enum.Enum",
        "enum.IntEnum",
        "enum.StrEnum",
        "enum.Flag",
        "enum.IntFlag",
        "enum.ReprEnum",
    }
)


def _registered_family_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
) -> str:
    """Return a refusal reason if collapsing `mixin` would delete a registered family member/root."""
    body_probe = _ClassBodyDeclaredNameNoneProbe()
    for stmt in mixin.node.body:
        body_probe.visit(stmt)
    if body_probe.declares_family_root(mixin):
        return (
            f"`{mixin.qualname}` declares a family / registry root and cannot be collapsed."
        )
    is_unregistered = body_probe.is_unregistered_member(mixin)

    verdicts = snapshot.class_overlap_verdicts
    ancestor_symbols: list[str] = []
    try:
        ancestor_symbols.extend(
            sym for sym in verdicts.linearized(mixin.symbol) if sym != mixin.symbol
        )
    except (ValueError, NeedsInput):
        seen: set[str] = {mixin.symbol}
        queue: list[str] = list(mixin.facts.resolved_base_symbols)
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            ancestor_symbols.append(cur)
            anc_cls = verdicts.ancestor(cur)
            if anc_cls is not None:
                queue.extend(anc_cls.resolved_base_symbols)

    order = (mixin.symbol, *ancestor_symbols)
    candidate_names: list[str] = list(ancestor_symbols)
    candidate_names.extend(mixin.facts.declared_base_names)
    autoregister_label = ""
    for anc_sym in ancestor_symbols:
        anc_cls = verdicts.ancestor(anc_sym)
        if anc_cls is None:
            continue
        if (
            "__init_subclass__" in anc_cls.method_names
            and anc_sym not in _STDLIB_INERT_INIT_SUBCLASS_BASES
        ):
            if anc_cls.simple_name in _REGISTERING_FAMILY_BASE_NAMES and is_unregistered:
                pass
            elif (
                anc_cls.is_registration_authority or anc_cls.declares_autoregister_meta
            ) and _autoregister_skips_unkeyed_intermediate(snapshot, mixin, order):
                pass
            else:
                return (
                    f"`{mixin.qualname}` inherits custom `__init_subclass__` from "
                    f"`{anc_sym}`; collapsing it would alter subclass registration hooks."
                )
        if not autoregister_label and (
            anc_cls.is_registration_authority or anc_cls.declares_autoregister_meta
        ):
            autoregister_label = anc_cls.simple_name
        candidate_names.extend(anc_cls.declared_base_names)
    if is_unregistered:
        return ""
    for name in candidate_names:
        leaf = name.rsplit(".", 1)[-1]
        if leaf == "AutoRegisterMeta":
            if not autoregister_label:
                autoregister_label = leaf
            continue
        if leaf in _REGISTERING_FAMILY_BASE_NAMES:
            return (
                f"`{mixin.qualname}` is a concrete registered `{leaf}` member "
                "(no `declared_name=None` opt-out); collapsing it would delete "
                "a registered family member."
            )
    if autoregister_label or mixin.facts.is_registration_authority:
        if _autoregister_skips_unkeyed_intermediate(snapshot, mixin, order):
            return ""
        family_desc = f"`{autoregister_label}` " if autoregister_label else ""
        return (
            f"`{mixin.qualname}` is a concrete registered {family_desc}member "
            "(no `declared_name=None` opt-out); collapsing it would delete "
            "a registered family member."
        )
    return ""


_OPEN_EXTENSION_CLASS_KEYWORDS: frozenset[str] = frozenset({"open_extension", "extensible"})
_ENTRY_POINT_GROUP_ATTR = "entry_point_group"


def _declares_open_extension_attr(cls_facts: CompactIndexedClass) -> bool:
    for decl in cls_facts.direct_member_declarations:
        if decl.name == _ENTRY_POINT_GROUP_ATTR:
            return True
    return any(kw in _OPEN_EXTENSION_CLASS_KEYWORDS for kw in cls_facts.class_keyword_names)


def _open_extension_ancestor_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    target: OverlapClass,
) -> str:
    """Return a refusal reason when `target` or an ancestor is an entry-point/open-extension base."""
    verdicts = snapshot.class_overlap_verdicts
    lineage: list[str] = [target.symbol]
    try:
        lineage.extend(
            sym for sym in verdicts.linearized(target.symbol) if sym != target.symbol
        )
    except (ValueError, NeedsInput):
        seen: set[str] = {target.symbol}
        queue: list[str] = list(target.facts.resolved_base_symbols)
        while queue:
            cur = queue.pop(0)
            if cur in seen:
                continue
            seen.add(cur)
            lineage.append(cur)
            anc_cls = verdicts.ancestor(cur)
            if anc_cls is not None:
                queue.extend(anc_cls.resolved_base_symbols)

    for sym in lineage:
        cls_facts = snapshot.overlap_class_index.classes_by_symbol.get(sym) or verdicts.ancestor(sym)
        if cls_facts is None:
            continue
        if _declares_open_extension_attr(cls_facts):
            return (
                f"`{target.qualname}` participates in open-extension / entry-point hierarchy "
                f"`{cls_facts.simple_name}` (declares `{_ENTRY_POINT_GROUP_ATTR}` or open-extension "
                "keyword) and cannot be collapsed on single-repository subclass counts alone."
            )
    return ""


class _StringImportRefFinder(ast.NodeVisitor):
    """Find string literals executing dynamic imports of `target_name` from `target_module`."""

    def __init__(self, target_module: str, target_name: str) -> None:
        mod_pat = rf"(?:[A-Za-z_][A-Za-z0-9_]*\.)*{re.escape(target_module)}"
        self._import_re = re.compile(
            rf"\bfrom\s+{mod_pat}\s+import\b[^\n;]*\b{re.escape(target_name)}\b"
        )
        self._entry_re = re.compile(rf"\b{mod_pat}:{re.escape(target_name)}\b")
        self.hit_lineno = 0

    def visit_Constant(self, node: ast.Constant) -> None:
        if self.hit_lineno:
            return
        match node.value:
            case str(text):
                if self._import_re.search(text) or self._entry_re.search(text):
                    self.hit_lineno = node.lineno


def _string_import_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    target_module: str,
    target_name: str,
) -> str:
    """Refuse when any module embeds a dynamic import string naming `target_name`."""
    for parsed in snapshot.parsed_modules:
        if target_name not in parsed.source or target_module not in parsed.source:
            continue
        finder = _StringImportRefFinder(target_module, target_name)
        finder.visit(parsed.module)
        if finder.hit_lineno:
            return (
                f"`{target_name}` is dynamically imported via string literal in "
                f"`{parsed.file_path}:{finder.hit_lineno}` and cannot be safely deleted."
            )
    return ""


def _module_matches_name(resolved: str, target_module: str) -> bool:
    return (
        resolved == target_module
        or resolved.endswith(f".{target_module}")
        or target_module.endswith(f".{resolved}")
    )


def _bindings_for_parsed_module(parsed: object, module_name: str, file_path: str) -> _TopLevelBindingsCollector:
    is_package = file_path.endswith("/__init__.py") or file_path.endswith("\\__init__.py")
    return _TopLevelBindingsCollector(f"{module_name}.__init__" if is_package else module_name)


def _non_direct_import_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    dropped_by_module: dict[str, frozenset[str]],
    defining_files_by_name: dict[str, str],
) -> str:
    """Refuse deleting symbols imported via re-exports, local imports, or cross-repo alias paths."""
    all_dropped_names: frozenset[str] = frozenset().union(*dropped_by_module.values())
    if not all_dropped_names:
        return ""
    src_mod_by_name: dict[str, str] = {}
    for mod_name, names in dropped_by_module.items():
        for name in names:
            src_mod_by_name[name] = mod_name

    # Map scanned modules and track which scanned modules define their own distinct symbol of the same name.
    parsed_by_mod = {parsed.module_name: parsed for parsed in snapshot.parsed_modules}
    distinct_def_mods: dict[str, set[str]] = {name: set() for name in all_dropped_names}
    for cls_facts in snapshot.overlap_class_index.classes_by_symbol.values():
        if (
            cls_facts.simple_name in all_dropped_names
            and cls_facts.file_path != defining_files_by_name.get(cls_facts.simple_name, "")
        ):
            distinct_def_mods[cls_facts.simple_name].add(cls_facts.module_name)

    # Pre-filter to only modules mentioning at least one dropped symbol name.
    candidate_modules = [
        parsed
        for parsed in snapshot.parsed_modules
        if any(name in parsed.source for name in all_dropped_names)
    ]

    # Collect top-level bindings and all (top-level + local) ImportFrom nodes per candidate module.
    module_top_imports: dict[str, set[int]] = {}
    module_all_imports: dict[str, list[tuple[ast.ImportFrom, str]]] = {}
    module_local_defs: dict[str, frozenset[str]] = {}
    for parsed in candidate_modules:
        tree_mod = _CollapseAstProbe().as_module(parsed.module)
        if tree_mod is None:
            continue
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        bindings.collect_module(tree_mod)
        module_top_imports[parsed.file_path] = {id(n) for n in bindings.import_nodes}
        module_local_defs[parsed.module_name] = frozenset(bindings.local_defs)
        all_imps: list[tuple[ast.ImportFrom, str]] = []
        for node in ast.walk(tree_mod):
            imp_from = _CollapseAstProbe().as_import_from(node)
            if imp_from is not None:
                all_imps.append((imp_from, bindings._resolve_import_from_module(imp_from)))
        module_all_imports[parsed.file_path] = all_imps

    # Transitive re-export closure: any module importing `name` from a source of `name` becomes a re-export source.
    reexport_mods_by_name: dict[str, set[str]] = {
        name: {src_mod} for name, src_mod in src_mod_by_name.items()
    }
    changed = True
    while changed:
        changed = False
        for parsed in candidate_modules:
            for imp_from, resolved in module_all_imports.get(parsed.file_path, ()):
                if not resolved:
                    continue
                for alias in imp_from.names:
                    name = alias.name
                    if name not in all_dropped_names:
                        continue
                    sources = reexport_mods_by_name[name]
                    if parsed.module_name in sources:
                        continue
                    if any(_module_matches_name(resolved, src) for src in sources):
                        sources.add(parsed.module_name)
                        changed = True

    for parsed in candidate_modules:
        top_ids = module_top_imports.get(parsed.file_path, set())
        for imp_from, resolved in module_all_imports.get(parsed.file_path, ()):
            if not resolved:
                continue
            is_top_level = id(imp_from) in top_ids
            for alias in imp_from.names:
                name = alias.name
                if name not in all_dropped_names:
                    continue
                src_mod = src_mod_by_name[name]
                # Direct top-level import from defining module is rewritten by the codemod itself.
                if is_top_level and (
                    resolved == src_mod or resolved.endswith(f".{src_mod}")
                ):
                    continue
                # Skip if `resolved` is a DIFFERENT scanned module declaring its own distinct symbol `name`.
                if any(_module_matches_name(resolved, dmod) for dmod in distinct_def_mods[name]):
                    continue
                resolved_parsed = parsed_by_mod.get(resolved)
                if (
                    resolved_parsed is not None
                    and resolved_parsed.file_path != defining_files_by_name.get(name, "")
                    and name in module_local_defs.get(resolved, frozenset())
                ):
                    continue

                if not is_top_level and any(
                    _module_matches_name(resolved, src) for src in reexport_mods_by_name[name]
                ):
                    return (
                        f"`{parsed.file_path}:{imp_from.lineno}` locally imports `{name}` from "
                        f"`{resolved}`; promote or migrate local imports before deleting `{name}`."
                    )
                if any(
                    _module_matches_name(resolved, src) for src in reexport_mods_by_name[name]
                ):
                    return (
                        f"`{parsed.file_path}:{imp_from.lineno}` imports `{name}` via re-export / "
                        f"prefixed module `{resolved}` (owner: `{src_mod}`); deleting `{name}` "
                        f"would leave `{parsed.file_path}` broken."
                    )
                if resolved_parsed is None:
                    src_pkg = src_mod.split(".", 1)[0] if "." in src_mod else ""
                    res_pkg = resolved.split(".", 1)[0] if "." in resolved else ""
                    src_leaf = src_mod.rsplit(".", 1)[-1]
                    res_leaf = resolved.rsplit(".", 1)[-1]
                    same_pkg = bool(src_pkg and res_pkg and src_pkg == res_pkg)
                    same_leaf = bool(src_leaf and src_leaf != "__init__" and src_leaf == res_leaf)
                    if same_pkg or same_leaf:
                        return (
                            f"`{parsed.file_path}:{imp_from.lineno}` imports `{name}` from "
                            f"cross-repo / aliased module `{resolved}` (owner: `{src_mod}`); "
                            f"deleting `{name}` would break `{parsed.file_path}`."
                        )
    return ""


def _direct_base_symbols_best_effort(
    snapshot: CodemodSourceSnapshot,
    symbol: str,
) -> tuple[str, ...]:
    """Direct base symbols for `symbol`, preserving external bases from `base_references`."""
    verdicts = snapshot.class_overlap_verdicts
    try:
        listed = verdicts.bases(symbol)
    except (ValueError, NeedsInput):
        listed = ()
    if listed:
        return tuple(sym for sym in listed if sym and sym != "builtins.object")
    index = snapshot.overlap_class_index
    cls_facts = index.classes_by_symbol.get(symbol) or verdicts.ancestor(symbol)
    if cls_facts is None:
        return ()
    raw_candidates = [
        *(".".join(ref.resolved_parts) for ref in cls_facts.base_references),
        *cls_facts.resolved_base_symbols,
    ]
    covered_simple = {cand.rsplit(".", 1)[-1] for cand in raw_candidates if cand}
    excluded_base_leaves = _KNOWN_EMPTY_BASE_NAMES | covered_simple
    for declared_base in cls_facts.declared_base_names:
        base_leaf = declared_base.rsplit(".", 1)[-1]
        if base_leaf and base_leaf not in excluded_base_leaves:
            raw_candidates.append(declared_base)
    out: list[str] = []
    seen: set[str] = set()
    for candidate in raw_candidates:
        if not candidate or candidate == "builtins.object":
            continue
        resolved = _resolve_symbol_following_aliases(snapshot, candidate)
        if not resolved or resolved == "builtins.object":
            continue
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)
    return tuple(out)


def _ancestor_closure_for_symbols(
    snapshot: CodemodSourceSnapshot,
    symbols: Iterable[str],
) -> frozenset[str]:
    """All symbols in `symbols` plus every resolved scanned/external ancestor."""
    verdicts = snapshot.class_overlap_verdicts
    closure: set[str] = set()
    for sym in symbols:
        if sym in closure:
            continue
        closure.add(sym)
        try:
            closure.update(verdicts.linearized(sym))
        except (ValueError, NeedsInput):
            queue: list[str] = [sym]
            while queue:
                cur = queue.pop(0)
                for base_sym in _direct_base_symbols_best_effort(snapshot, cur):
                    if base_sym not in closure:
                        closure.add(base_sym)
                        queue.append(base_sym)
    return frozenset(closure)


def _c3_merge(sequences: list[list[str]]) -> tuple[str, ...] | None:
    """Python's C3 linearization merge; returns None if bases have no consistent MRO."""
    result: list[str] = []
    active = [list(seq) for seq in sequences if seq]
    while active:
        candidate: str | None = None
        for seq in active:
            head = seq[0]
            if not any(head in other[1:] for other in active):
                candidate = head
                break
        if candidate is None:
            return None
        result.append(candidate)
        next_active: list[list[str]] = []
        for seq in active:
            if seq[0] == candidate:
                rest = seq[1:]
                if rest:
                    next_active.append(rest)
            else:
                next_active.append(seq)
        active = next_active
    return tuple(result)


def _partial_c3_mro(
    snapshot: CodemodSourceSnapshot,
    symbol: str,
    overrides: Mapping[str, tuple[str, ...]],
    memo: dict[str, tuple[str, ...] | None],
    visiting: set[str],
) -> tuple[str, ...] | None:
    """Best-effort C3 linearization over scanned + external-ref bases (uninstalled leaves are opaque)."""
    if symbol in memo:
        return memo[symbol]
    if symbol in visiting:
        return None
    visiting.add(symbol)
    try:
        raw_bases = (
            overrides[symbol]
            if symbol in overrides
            else _direct_base_symbols_best_effort(snapshot, symbol)
        )
        bases = tuple(b for b in raw_bases if b and b != "builtins.object")
        if not bases:
            memo[symbol] = (symbol,)
            return memo[symbol]
        if len(set(bases)) != len(bases):
            memo[symbol] = None
            return None
        parent_seqs: list[list[str]] = []
        for base in bases:
            base_mro = _partial_c3_mro(snapshot, base, overrides, memo, visiting)
            if base_mro is None:
                memo[symbol] = None
                return None
            parent_seqs.append(list(base_mro))
        parent_seqs.append(list(bases))
        merged = _c3_merge(parent_seqs)
        result = (symbol, *merged) if merged is not None else None
        memo[symbol] = result
        return result
    finally:
        visiting.discard(symbol)


def _c3_bases_are_consistent(
    snapshot: CodemodSourceSnapshot,
    base_symbols: Sequence[str],
) -> bool:
    """True when `base_symbols` admit a valid C3 linearization under known parent MROs."""
    bases = tuple(sym for sym in base_symbols if sym and sym != "builtins.object")
    if len(bases) <= 1:
        return True
    if len(set(bases)) != len(bases):
        return False
    memo: dict[str, tuple[str, ...] | None] = {}
    parent_seqs: list[list[str]] = []
    for sym in bases:
        mro = _partial_c3_mro(snapshot, sym, {}, memo, set())
        if mro is None:
            return False
        parent_seqs.append(list(mro))
    parent_seqs.append(list(bases))
    return _c3_merge(parent_seqs) is not None


_KNOWN_EMPTY_BASE_NAMES: frozenset[str] = frozenset({"object", "ABC", "Generic", "Protocol"})
_KNOWN_EMPTY_EXTERNAL_SYMBOLS: frozenset[str] = frozenset(
    {
        "builtins.object",
        "abc.ABC",
        "typing.Generic",
        "typing.Protocol",
        "typing_extensions.Protocol",
    }
)


def _statement_declared_names(stmt: ast.stmt) -> tuple[str, ...]:
    """Return every member name declared by a single class-body statement."""
    name = _statement_name(stmt)
    if name:
        return (name,)
    if isinstance(stmt, ast.Assign):
        return tuple(target.id for target in stmt.targets if isinstance(target, ast.Name))
    return ()


def _resolve_symbol_following_aliases(
    snapshot: CodemodSourceSnapshot,
    qualified_name: str,
) -> str:
    """Resolve `qualified_name` through module re-exports and simple `Alias = RealClass` assignments."""
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    parsed_by_mod = {parsed.module_name: parsed for parsed in snapshot.parsed_modules}
    current = qualified_name
    seen: set[str] = set()
    for _ in range(8):
        if not current or current in seen:
            break
        seen.add(current)
        if current in index.classes_by_symbol:
            return current
        direct = index.class_for(current) or verdicts.ancestor(current)
        if direct is not None:
            return direct.symbol
        if "." not in current:
            break
        mod_name, attr_name = current.rsplit(".", 1)
        parsed = parsed_by_mod.get(mod_name)
        if parsed is None:
            suffix = f".{mod_name}"
            parsed = next(
                (
                    candidate
                    for candidate_mod, candidate in parsed_by_mod.items()
                    if candidate_mod.endswith(suffix) or mod_name.endswith(f".{candidate_mod}")
                ),
                None,
            )
        if parsed is None:
            break
        tree_mod = _CollapseAstProbe().as_module(parsed.module)
        if tree_mod is None:
            break
        is_package = parsed.file_path.endswith("/__init__.py") or parsed.file_path.endswith(
            "\\__init__.py"
        )
        bindings = _TopLevelBindingsCollector(
            f"{parsed.module_name}.__init__" if is_package else parsed.module_name
        )
        next_target = ""
        for stmt in tree_mod.body:
            match stmt:
                case ast.Assign(targets=targets, value=ast.Name(id=rhs_name)):
                    if any(
                        _CollapseAstProbe().name_id(target) == attr_name for target in targets
                    ):
                        next_target = f"{parsed.module_name}.{rhs_name}"
                        break
                case ast.AnnAssign(target=target, value=ast.Name(id=rhs_name)):
                    if _CollapseAstProbe().name_id(target) == attr_name:
                        next_target = f"{parsed.module_name}.{rhs_name}"
                        break
                case ast.ImportFrom() as imp_from:
                    for alias in imp_from.names:
                        bound = alias.asname or alias.name
                        if bound == attr_name and alias.name != "*":
                            resolved_mod = bindings._resolve_import_from_module(imp_from)
                            if resolved_mod:
                                next_target = f"{resolved_mod}.{alias.name}"
                            break
                    if next_target:
                        break
        if not next_target:
            break
        current = next_target
    return current


def _resolve_base_symbol_map_for_class(
    snapshot: CodemodSourceSnapshot,
    cls_obj: OverlapClass,
) -> dict[int, str]:
    """Map each positional index of `cls_obj.node.bases` to its resolved symbol (following aliases)."""
    base_refs = cls_obj.facts.base_references
    if cls_obj.facts.base_references_are_complete and len(base_refs) == len(cls_obj.node.bases):
        mapping: dict[int, str] = {}
        for idx, ref in enumerate(base_refs):
            qn = ".".join(ref.resolved_parts)
            if not qn:
                continue
            mapping[idx] = _resolve_symbol_following_aliases(snapshot, qn)
        return mapping
    fallback = _base_symbol_map(_resolved_direct_bases(snapshot, cls_obj), cls_obj.node.bases)
    return {
        idx: _resolve_symbol_following_aliases(snapshot, sym)
        for idx, sym in fallback.items()
    }


def _class_declared_member_names_from_facts(facts: CompactIndexedClass) -> frozenset[str]:
    names: set[str] = {decl.name for decl in facts.direct_member_declarations}
    names.update(facts.method_names)
    if facts.dataclass_declaration.generates_construction:
        names.update(_DATACLASS_GENERATED_DUNDERS)
    return frozenset(names)


def _intervening_mro_refusal(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    owner: OverlapClass,
    *,
    mixin_pos: int,
    owner_base_syms: dict[int, str],
    kept_stmts: Sequence[ast.stmt],
    extra_super_stmts: Sequence[ast.stmt] = (),
) -> str:
    """Refuse when folding `mixin` onto `owner` inverts MRO precedence or breaks `super()` chains."""
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts

    folded_member_names: frozenset[str] = frozenset(
        name for stmt in kept_stmts for name in _statement_declared_names(stmt)
    )
    folded_abstract_names: frozenset[str] = frozenset(
        name
        for stmt in kept_stmts
        if _is_abstractmethod_stmt(stmt)
        for name in _statement_declared_names(stmt)
    )
    mixin_declared_names = _declared_member_names(mixin.node)

    mixin_super_finder = _SuperCallFinder()
    for stmt in (*kept_stmts, *extra_super_stmts):
        mixin_super_finder.visit(stmt)
    mixin_folded_has_super = mixin_super_finder.has_super
    mixin_folded_super_attrs = frozenset(mixin_super_finder.super_attrs)

    # Never paste @abstractmethod stubs when ANY remaining base is unresolved (it may supply a concrete impl).
    if folded_abstract_names:
        for idx, base in enumerate(owner.node.bases):
            if idx == mixin_pos:
                continue
            base_simple = _base_simple_name(base)
            if base_simple in _KNOWN_EMPTY_BASE_NAMES:
                continue
            sym = owner_base_syms.get(idx)
            if sym is None or (
                sym not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS
                and index.classes_by_symbol.get(sym) is None
                and verdicts.ancestor(sym) is None
            ):
                label = sym or base_simple or ast.unparse(base)
                return (
                    f"`{owner.qualname}` inherits unresolved base `{label}`; folding "
                    f"`@abstractmethod` stub(s) {', '.join(sorted(folded_abstract_names))} from "
                    f"`{mixin.qualname}` into `{owner.qualname}` could shadow concrete "
                    f"implementations supplied by `{label}`."
                )

    # Check direct left-hand bases of `owner` that could not be resolved to member facts.
    if mixin_pos > 0 and (folded_member_names or mixin_folded_has_super):
        for idx in range(mixin_pos):
            base_simple = _base_simple_name(owner.node.bases[idx])
            if base_simple in _KNOWN_EMPTY_BASE_NAMES:
                continue
            sym = owner_base_syms.get(idx)
            if sym is None or (
                sym not in _KNOWN_EMPTY_EXTERNAL_SYMBOLS
                and index.classes_by_symbol.get(sym) is None
                and verdicts.ancestor(sym) is None
            ):
                label = sym or base_simple or ast.unparse(owner.node.bases[idx])
                return (
                    f"`{owner.qualname}` lists unresolved base `{label}` to the left of "
                    f"`{mixin.qualname}`; folding `{mixin.qualname}`'s members into "
                    f"`{owner.qualname}` moves them ahead of `{label}` in MRO."
                )

    # Collect every class strictly between `owner` and `mixin` across `owner` and all descendants.
    intervening_syms: list[str] = []
    seen_intervening: set[str] = set()
    owner_linearized_ok = False
    unlinearized_descendants: list[str] = []
    family = (owner.symbol, *sorted(index.descendant_symbols(owner.symbol)))
    for sym in family:
        try:
            before_mro = verdicts.linearized(sym)
        except (ValueError, NeedsInput):
            if sym != owner.symbol:
                unlinearized_descendants.append(sym)
            continue
        if sym == owner.symbol:
            owner_linearized_ok = True
        if owner.symbol not in before_mro or mixin.symbol not in before_mro:
            continue
        owner_idx = before_mro.index(owner.symbol)
        mixin_idx = before_mro.index(mixin.symbol)
        if mixin_idx <= owner_idx + 1:
            continue
        for anc_sym in before_mro[owner_idx + 1 : mixin_idx]:
            if anc_sym not in seen_intervening:
                seen_intervening.add(anc_sym)
                intervening_syms.append(anc_sym)

    # Fallback when an external base (e.g. `QWidget`) prevented full C3 linearization of `owner`
    # or a descendant: collect ancestors of direct left-hand bases excluding shared ancestors of `mixin`.
    mixin_ancestors: frozenset[str] | None = None
    if not owner_linearized_ok and mixin_pos > 0:
        mixin_ancestors = _ancestor_closure_for_symbols(snapshot, (mixin.symbol,))
        earlier_direct_syms = tuple(
            sym
            for idx in range(mixin_pos)
            if (sym := owner_base_syms.get(idx)) is not None
        )
        for anc_sym in _ancestor_closure_for_symbols(snapshot, earlier_direct_syms):
            if (
                anc_sym != owner.symbol
                and anc_sym not in mixin_ancestors
                and anc_sym not in seen_intervening
            ):
                seen_intervening.add(anc_sym)
                intervening_syms.append(anc_sym)

    if unlinearized_descendants:
        if mixin_ancestors is None:
            mixin_ancestors = _ancestor_closure_for_symbols(snapshot, (mixin.symbol,))
        owner_family_set = {owner.symbol, *index.descendant_symbols(owner.symbol)}
        for desc_sym in unlinearized_descendants:
            desc_bases = _direct_base_symbols_best_effort(snapshot, desc_sym)
            owner_branch_idx = next(
                (
                    idx
                    for idx, bsym in enumerate(desc_bases)
                    if bsym in owner_family_set
                    or owner.symbol in _ancestor_closure_for_symbols(snapshot, (bsym,))
                ),
                -1,
            )
            if owner_branch_idx <= 0:
                continue
            skip_ancs = {owner.symbol, *mixin_ancestors, *seen_intervening}
            for anc_sym in _ancestor_closure_for_symbols(snapshot, desc_bases[:owner_branch_idx]):
                if anc_sym not in skip_ancs:
                    seen_intervening.add(anc_sym)
                    skip_ancs.add(anc_sym)
                    intervening_syms.append(anc_sym)

    if not intervening_syms:
        return ""

    for anc_sym in intervening_syms:
        if anc_sym in _KNOWN_EMPTY_EXTERNAL_SYMBOLS:
            continue
        anc_facts = index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym)
        if anc_facts is None:
            if folded_member_names or mixin_folded_has_super:
                return (
                    f"unresolved ancestor `{anc_sym}` sits between `{owner.qualname}` and "
                    f"`{mixin.qualname}` in MRO; folding `{mixin.qualname}` could shadow "
                    f"`{anc_sym}`'s members or invert cooperative `super()` dispatch."
                )
            continue
        anc_members = _class_declared_member_names_from_facts(anc_facts)
        shadowed = sorted(folded_member_names & anc_members)
        if shadowed:
            return (
                f"folding `{mixin.qualname}`'s {', '.join(shadowed)} into `{owner.qualname}` "
                f"moves them ahead of left-hand MRO ancestor `{anc_facts.qualname}`, "
                f"inverting precedence and shadowing `{anc_facts.qualname}`."
            )
        if anc_sym in index.classes_by_symbol and mixin_declared_names:
            anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
            for fn_stmt in FunctionDefinition.within(anc_cls.node.body):
                finder = _SuperCallFinder()
                for body_stmt in fn_stmt.body:
                    finder.visit(body_stmt)
                if not finder.has_super:
                    continue
                if fn_stmt.name in mixin_declared_names:
                    return (
                        f"left-hand MRO ancestor `{anc_facts.qualname}.{fn_stmt.name}` "
                        f"cooperatively calls `super()` into `{mixin.qualname}`; collapsing "
                        f"`{mixin.qualname}` into `{owner.qualname}` breaks that `super()` chain."
                    )
                chained = sorted(finder.super_attrs & mixin_declared_names)
                if chained:
                    return (
                        f"left-hand MRO ancestor `{anc_facts.qualname}.{fn_stmt.name}` calls "
                        f"`super().{chained[0]}` provided by `{mixin.qualname}`; collapsing "
                        f"`{mixin.qualname}` into `{owner.qualname}` breaks that `super()` chain."
                    )
        intercepted = sorted(mixin_folded_super_attrs & anc_members)
        if intercepted:
            return (
                f"folded `super().{intercepted[0]}` in `{mixin.qualname}` would dispatch to "
                f"left-hand MRO ancestor `{anc_facts.qualname}` after collapsing into "
                f"`{owner.qualname}`."
            )
    return ""



_COMPATIBLE_KWARGS_PARAM_ANNOTATIONS: frozenset[str] = frozenset(
    {"Any", "typing.Any", "object", "builtins.object"}
)
_UNTYPED_KWARGS_ANNOTATIONS: frozenset[str] = frozenset({"Any", "typing.Any"})


class _SuperKwargsCallCollector(NonNestedScopeVisitor):
    """Collect `super().<method>(..., **kwargs)` calls inside one method body."""

    def __init__(self) -> None:
        self._probe = _CollapseAstProbe()
        self.calls: list[tuple[str, int, frozenset[str], tuple[str, ...]]] = []

    def visit_Call(self, node: ast.Call) -> None:
        attr = self._probe.as_attribute(node.func)
        if attr is not None:
            recv = self._probe.as_call(attr.value)
            if recv is not None and self._probe.name_id(recv.func) == "super":
                kw_info = CallKeywords.of(node.keywords)
                unpacked_names = tuple(
                    unpacked
                    for splat in kw_info.splats
                    if (unpacked := self._probe.name_id(splat.value)) is not None
                )
                if unpacked_names:
                    pos_count = 0
                    for arg in node.args:
                        if self._probe.is_starred(arg):
                            break
                        pos_count += 1
                    self.calls.append(
                        (attr.attr, pos_count, frozenset(kw_info.names), unpacked_names)
                    )
        self.generic_visit(node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        return


def _arg_annotation_text(arg: ast.arg) -> str:
    """Return unparsed annotation text for an AST parameter, or empty string when unannotated."""
    rendered = ast.unparse(arg)
    if ":" not in rendered:
        return ""
    return rendered.split(":", 1)[1].strip()


def _class_method_def(
    cls_node: ast.ClassDef,
    method_name: str,
) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    """Return the concrete implementation AST node for `method_name` on `cls_node`, if any."""
    probe = _CollapseAstProbe()
    matched: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for stmt in cls_node.body:
        fn = probe.as_function_def(stmt)
        if fn is not None and fn.name == method_name:
            matched = fn
    return matched


def _first_mro_method_owner(
    snapshot: CodemodSourceSnapshot,
    mro_tail: Sequence[str],
    method_name: str,
) -> tuple[str, OverlapClass, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    """Return `(symbol, OverlapClass, fn_node)` for the first ancestor defining `method_name`."""
    for anc_sym in mro_tail:
        if anc_sym == "builtins.object":
            break
        anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
        if anc_cls is None:
            continue
        fn = _class_method_def(anc_cls.node, method_name)
        if fn is not None:
            return (anc_sym, anc_cls, fn)
    return None


def _post_collapse_owner_mro(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    rebuilt_base_symbols: Sequence[str],
) -> tuple[str, ...]:
    """Compute `owner`'s post-collapse MRO using C3 linearization with partial fallback."""
    verdicts = snapshot.class_overlap_verdicts
    try:
        listed_owner = verdicts.bases(owner.symbol)
        implicit_owner = listed_owner[len(owner.node.bases) :]
    except (ValueError, NeedsInput):
        implicit_owner = ()
    owner_override = tuple(
        sym
        for sym in (*rebuilt_base_symbols, *implicit_owner)
        if sym and sym != "builtins.object"
    )
    overrides = {owner.symbol: owner_override}
    try:
        return verdicts.linearized_with(owner.symbol, overrides)
    except (InconsistentDeclaredC3, ValueError, NeedsInput):
        partial = _partial_c3_mro(snapshot, owner.symbol, overrides, {}, set())
        return partial if partial is not None else (owner.symbol, *owner_override)


def _pre_collapse_mro(
    snapshot: CodemodSourceSnapshot,
    cls_symbol: str,
) -> tuple[str, ...]:
    """Compute pre-collapse MRO for `cls_symbol` with partial fallback."""
    verdicts = snapshot.class_overlap_verdicts
    try:
        return verdicts.linearized(cls_symbol)
    except (InconsistentDeclaredC3, ValueError, NeedsInput):
        partial = _partial_c3_mro(snapshot, cls_symbol, {}, {}, set())
        return partial if partial is not None else (cls_symbol,)


def _incompatible_kwargs_target_param(
    target_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    pos_count: int,
    explicit_kw: frozenset[str],
    kwarg_ann: str,
) -> tuple[str, str]:
    """Return `(param_name, param_ann)` if `**kwargs: kwarg_ann` fails mypy against `target_fn`."""
    probe = _CollapseAstProbe()
    is_static = any(probe.leaf_name(dec) == "staticmethod" for dec in target_fn.decorator_list)
    posonly = list(target_fn.args.posonlyargs)
    regular = list(target_fn.args.args)
    if not is_static:
        if posonly:
            posonly = posonly[1:]
        elif regular:
            regular = regular[1:]
    pos_consumed_from_regular = max(0, pos_count - len(posonly))
    candidate_params = (*regular[pos_consumed_from_regular:], *target_fn.args.kwonlyargs)
    for param in candidate_params:
        if param.arg in explicit_kw:
            continue
        param_ann = _arg_annotation_text(param)
        if not param_ann:
            continue
        if param_ann in _COMPATIBLE_KWARGS_PARAM_ANNOTATIONS or param_ann == kwarg_ann:
            continue
        return (param.arg, param_ann)
    return ("", "")


def _super_kwargs_typing_refusal(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    owner: OverlapClass,
    *,
    rebuilt_base_symbols: Sequence[str],
    kept_stmts: Sequence[ast.stmt],
    inlined_super_stmts: Sequence[ast.stmt],
) -> str:
    """Refuse when collapsing `mixin` redirects typed `super().<m>(**kwargs)` to a narrower base."""
    probe = _CollapseAstProbe()
    post_mro = _post_collapse_owner_mro(snapshot, owner, rebuilt_base_symbols)
    post_tail = post_mro[1:]
    if not post_tail:
        return ""
    pre_mro_cache: dict[str, tuple[str, ...]] = {}

    def _check_body(
        enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef,
        body_stmts: Sequence[ast.stmt],
        pre_origin_sym: str,
    ) -> str:
        kwarg_param = enclosing_fn.args.kwarg
        if kwarg_param is None:
            return ""
        kwarg_ann = _arg_annotation_text(kwarg_param)
        if not kwarg_ann or kwarg_ann in _UNTYPED_KWARGS_ANNOTATIONS:
            return ""
        collector = _SuperKwargsCallCollector()
        for stmt in body_stmts:
            collector.visit(stmt)
        if not collector.calls:
            return ""
        pre_mro = pre_mro_cache.get(pre_origin_sym)
        if pre_mro is None:
            pre_mro = _pre_collapse_mro(snapshot, pre_origin_sym)
            pre_mro_cache[pre_origin_sym] = pre_mro
        pre_tail = pre_mro[1:]
        for method_name, pos_count, explicit_kw, unpacked_names in collector.calls:
            if kwarg_param.arg not in unpacked_names:
                continue
            post_owner = _first_mro_method_owner(snapshot, post_tail, method_name)
            if post_owner is None:
                continue
            post_sym, post_cls, post_fn = post_owner
            pre_owner = _first_mro_method_owner(snapshot, pre_tail, method_name)
            if pre_owner is not None and pre_owner[0] == post_sym:
                continue
            bad_param, bad_ann = _incompatible_kwargs_target_param(
                post_fn,
                pos_count=pos_count,
                explicit_kw=explicit_kw,
                kwarg_ann=kwarg_ann,
            )
            if bad_param:
                return (
                    f"collapsing `{mixin.qualname}` into `{owner.qualname}` redirects "
                    f"`super().{method_name}(**{kwarg_param.arg})` (`dict[str, {kwarg_ann}]`) "
                    f"directly to `{post_cls.qualname}.{method_name}({bad_param}: {bad_ann})`, "
                    f"which is incompatible with `**{kwarg_param.arg}: {kwarg_ann}`."
                )
        return ""

    for stmt in kept_stmts:
        folded_fn = probe.as_function_def(stmt)
        if folded_fn is not None:
            reason = _check_body(folded_fn, folded_fn.body, mixin.symbol)
            if reason:
                return reason

    for stmt in owner.node.body:
        owner_fn = probe.as_function_def(stmt)
        if owner_fn is None:
            continue
        reason = _check_body(owner_fn, owner_fn.body, owner.symbol)
        if reason:
            return reason
        if inlined_super_stmts:
            reason = _check_body(owner_fn, inlined_super_stmts, owner.symbol)
            if reason:
                return reason

    return ""

def _base_symbol_map(
    resolved_base_symbols: Sequence[str],
    bases: Sequence[ast.expr],
) -> dict[int, str]:
    """Map each index of `node.bases` to its resolved symbol when available."""
    mapping: dict[int, str] = {}
    used: set[int] = set()
    for idx, base in enumerate(bases):
        simple = _base_simple_name(base)
        if not simple:
            continue
        for r_idx, sym in enumerate(resolved_base_symbols):
            if r_idx in used:
                continue
            if sym.rsplit(".", 1)[-1] == simple:
                mapping[idx] = sym
                used.add(r_idx)
                break
    return mapping


def _inherited_concrete_method_names(
    snapshot: CodemodSourceSnapshot,
    remaining_ancestors: frozenset[str],
) -> frozenset[str]:
    """Concrete methods already supplied by `owner`'s remaining bases and their ancestors."""
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    concrete: set[str] = set()
    for anc_sym in remaining_ancestors:
        anc_facts = index.classes_by_symbol.get(anc_sym) or verdicts.ancestor(anc_sym)
        if anc_facts is None:
            continue
        abstract = frozenset(anc_facts.abstract_method_names)
        for method_name in anc_facts.method_names:
            if method_name not in abstract:
                concrete.add(method_name)
    return frozenset(concrete)


def _class_is_generic_after_collapse(
    owner_node: ast.ClassDef,
    remaining_ancestors: frozenset[str],
    promoted_entries: Sequence[tuple[str, str | None]],
) -> bool:
    if owner_node.type_params:
        return True
    if "typing.Generic" in remaining_ancestors:
        return True
    return any(
        _base_simple_name(base) == "Generic"
        for base in owner_node.bases
    ) or any(
        sym == "typing.Generic" or text == "Generic" or text.startswith("Generic[")
        for text, sym in promoted_entries
    )


def _resolved_direct_bases(
    snapshot: CodemodSourceSnapshot,
    cls_obj: OverlapClass,
) -> tuple[str, ...]:
    """Return resolved direct base symbols including external bases (e.g. `textual`, `abc`)."""
    try:
        listed = snapshot.class_overlap_verdicts.bases(cls_obj.symbol)
    except (ValueError, NeedsInput):
        return cls_obj.facts.resolved_base_symbols
    return listed[: len(cls_obj.node.bases)]


def _is_unresolved_external_symbol(
    snapshot: CodemodSourceSnapshot,
    symbol: str,
) -> bool:
    if symbol in _KNOWN_EMPTY_EXTERNAL_SYMBOLS:
        return False
    index = snapshot.overlap_class_index
    if symbol in index.classes_by_symbol:
        return False
    return snapshot.class_overlap_verdicts.ancestor(symbol) is None


def _promoted_external_mro_risk(
    snapshot: CodemodSourceSnapshot,
    promoted_entries: Sequence[tuple[str, str | None]],
    right_owner_syms: Sequence[str],
) -> str:
    """Refuse promoting an unresolved external base ahead of a right-hand base sharing that external package."""
    if not promoted_entries or not right_owner_syms:
        return ""
    right_ancestors = _ancestor_closure_for_symbols(snapshot, right_owner_syms)
    right_unresolved_pkgs = frozenset(
        anc.split(".", 1)[0]
        for anc in right_ancestors
        if "." in anc and _is_unresolved_external_symbol(snapshot, anc)
    )
    if not right_unresolved_pkgs:
        return ""
    for src_text, sym in promoted_entries:
        if sym is None:
            return src_text
        if "." in sym and _is_unresolved_external_symbol(snapshot, sym):
            if sym.split(".", 1)[0] in right_unresolved_pkgs:
                return sym
    return ""


def _c3_lineage_is_consistent(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    rebuilt_base_symbols: Sequence[str],
) -> tuple[bool, str]:
    """Verify C3 MRO consistency for `owner` and every descendant after collapsing `mixin`."""
    if not _c3_bases_are_consistent(snapshot, rebuilt_base_symbols):
        return (False, owner.qualname)
    verdicts = snapshot.class_overlap_verdicts
    try:
        listed_owner = verdicts.bases(owner.symbol)
        implicit_owner = listed_owner[len(owner.node.bases) :]
    except (ValueError, NeedsInput):
        implicit_owner = ()
    owner_override = tuple(
        sym
        for sym in (*rebuilt_base_symbols, *implicit_owner)
        if sym and sym != "builtins.object"
    )
    overrides = {owner.symbol: owner_override}
    partial_memo: dict[str, tuple[str, ...] | None] = {}
    index = snapshot.overlap_class_index
    family = (owner.symbol, *sorted(index.descendant_symbols(owner.symbol)))
    for sym in family:
        cls_facts = index.classes_by_symbol.get(sym)
        label = cls_facts.qualname if cls_facts is not None else sym
        try:
            verdicts.linearized_with(sym, overrides)
            continue
        except InconsistentDeclaredC3:
            return (False, label)
        except NeedsInput:
            pass
        except ValueError:
            return (False, label)
        try:
            verdicts.linearized(sym)
        except InconsistentDeclaredC3:
            return (False, label)
        except (ValueError, NeedsInput):
            if _partial_c3_mro(snapshot, sym, overrides, partial_memo, set()) is None:
                return (False, label)
        else:
            return (False, label)
    return (True, "")


def _is_or_has_dataclass_descendant(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    *,
    owner_becomes_dataclass: bool,
) -> bool:
    if owner_becomes_dataclass or owner.facts.dataclass_declaration.generates_construction:
        return True
    index = snapshot.overlap_class_index
    return any(
        (desc := index.classes_by_symbol.get(sym)) is not None
        and desc.dataclass_declaration.generates_construction
        for sym in index.descendant_symbols(owner.symbol)
    )


def _earlier_base_declares_dataclass_fields(
    snapshot: CodemodSourceSnapshot,
    earlier_base_symbols: Sequence[str],
) -> str:
    """Return the first earlier base/ancestor that declares dataclass fields, or empty string."""
    index = snapshot.overlap_class_index
    for anc_sym in _ancestor_closure_for_symbols(snapshot, earlier_base_symbols):
        anc_facts = index.classes_by_symbol.get(anc_sym)
        if anc_facts is None or not anc_facts.dataclass_declaration.generates_construction:
            continue
        anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
        if _has_annassign_fields(anc_cls.node):
            return anc_facts.qualname
    return ""


def _append_folded_member_edits(
    edits: list[NominalSourceEdit],
    owner: OverlapClass,
    owner_source: str,
    field_lines: list[str],
    other_lines: list[str],
    rationale: str,
    owner_updated_lines: dict[int, str] | None = None,
    *,
    hoisted_owner_stmts: Sequence[ast.stmt] = (),
) -> None:
    """Insert `field_lines` before `owner`'s own fields (preserving dataclass MRO order) and append `other_lines`."""
    if not field_lines and not other_lines:
        return
    owner_src_lines = owner_source.splitlines(keepends=True)
    hoisted_ids = {id(stmt) for stmt in hoisted_owner_stmts}
    pending_other = list(other_lines)

    def _line_text(lineno: int) -> str:
        if owner_updated_lines is not None and lineno in owner_updated_lines:
            return owner_updated_lines.pop(lineno)
        return owner_src_lines[lineno - 1]

    def _drop_updated_span(start: int, end: int) -> None:
        if owner_updated_lines is None:
            return
        for ln in range(start, end + 1):
            owner_updated_lines.pop(ln, None)

    body = owner.node.body
    last_stmt = body[-1]
    if len(body) == 1 and isinstance(last_stmt, ast.Pass):
        combined: list[str] = list(field_lines)
        if field_lines and pending_other:
            combined.append("\n")
        combined.extend(pending_other)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=owner.file_path,
                start_line=last_stmt.lineno,
                end_line=last_stmt.lineno,
                replacement_lines=tuple(combined),
                rationale=rationale,
            )
        )
        return

    owner_end_line = owner.node.end_lineno or owner.node.lineno
    has_docstring = _is_string_expr_stmt(body[0])
    first_non_doc: ast.stmt | None = None
    if field_lines:
        if has_docstring and len(body) == 1:
            doc_end = body[0].end_lineno or body[0].lineno
            doc_tail = _line_text(doc_end)
            if not doc_tail.endswith("\n"):
                doc_tail = f"{doc_tail}\n"
            combined = [doc_tail, "\n", *field_lines]
            if pending_other:
                combined.extend(["\n", *pending_other])
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=doc_end,
                    end_line=doc_end,
                    replacement_lines=tuple(combined),
                    rationale=rationale,
                )
            )
            return

        first_non_doc = body[1] if has_docstring else body[0]
        insert_line = statement_start_line(first_non_doc)
        if id(first_non_doc) in hoisted_ids:
            first_end = first_non_doc.end_lineno or first_non_doc.lineno
            _drop_updated_span(insert_line, first_end)
            if pending_other and first_end == owner_end_line:
                repl: tuple[str, ...] = (*field_lines, "\n", *pending_other)
                pending_other = []
            else:
                repl = tuple(field_lines)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=insert_line,
                    end_line=first_end,
                    replacement_lines=repl,
                    rationale=rationale,
                )
            )
        elif pending_other and insert_line == owner_end_line:
            anchor = _line_text(insert_line)
            if not anchor.endswith("\n"):
                anchor = f"{anchor}\n"
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=insert_line,
                    end_line=insert_line,
                    replacement_lines=(*field_lines, anchor, "\n", *pending_other),
                    rationale=rationale,
                )
            )
            pending_other = []
        else:
            anchor = _line_text(insert_line)
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=insert_line,
                    end_line=insert_line,
                    replacement_lines=(*field_lines, anchor),
                    rationale=rationale,
                )
            )

    for hoisted_stmt in hoisted_owner_stmts:
        if hoisted_stmt is first_non_doc:
            continue
        h_start = statement_start_line(hoisted_stmt)
        h_end = hoisted_stmt.end_lineno or hoisted_stmt.lineno
        _drop_updated_span(h_start, h_end)
        if pending_other and h_end == owner_end_line:
            repl_lines: tuple[str, ...] = ("\n", *pending_other)
            pending_other = []
        else:
            repl_lines = ()
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=owner.file_path,
                start_line=h_start,
                end_line=h_end,
                replacement_lines=repl_lines,
                rationale=rationale,
            )
        )

    if pending_other:
        tail_line = _line_text(owner_end_line)
        if not tail_line.endswith("\n"):
            tail_line = f"{tail_line}\n"
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=owner.file_path,
                start_line=owner_end_line,
                end_line=owner_end_line,
                replacement_lines=(tail_line, "\n", *pending_other),
                rationale=rationale,
            )
        )


def _skip_promoted_base_name(name: str, existing_base_names: frozenset[str]) -> bool:
    if not name:
        return True
    return name in _TRIVIAL_BASES or name in existing_base_names


class _TypeParamNameProbe(_SingleValueAstProbe[str]):
    """Extract declared name from an `ast.TypeVar`, `ast.ParamSpec`, or `ast.TypeVarTuple`."""

    def __init__(self) -> None:
        self.value = ""

    def visit_TypeVar(self, node: ast.TypeVar) -> None:
        self.value = node.name

    def visit_ParamSpec(self, node: ast.ParamSpec) -> None:
        self.value = node.name

    def visit_TypeVarTuple(self, node: ast.TypeVarTuple) -> None:
        self.value = node.name


def _generic_base_param_names(node: ast.ClassDef) -> tuple[str, ...]:
    """Extract parameter names from a direct `Generic[T, ...]` base if present."""
    for base in node.bases:
        if _base_simple_name(base) == "Generic":
            return tuple(
                name
                for arg in _SubscriptArgsProbe.of(base)
                if (name := _CollapseAstProbe().name_id(arg)) is not None
            )
    return ()


def _declared_type_param_names(node: ast.ClassDef) -> tuple[str, ...]:
    """Return ordered PEP 695 or direct `Generic[...]` type parameter names declared on `node`."""
    pep695 = tuple(name for tp in node.type_params if (name := _TypeParamNameProbe.of(tp)))
    return pep695 if pep695 else _generic_base_param_names(node)


def _pep695_defaulted_type_param_names(node: ast.ClassDef) -> frozenset[str]:
    """Return PEP 695 type parameter names on `node` that declare a default value."""
    defaulted: list[str] = []
    for tp in node.type_params:
        name = _TypeParamNameProbe.of(tp)
        if not name:
            continue
        if any(
            field_name == "default_value" and field_val is not None
            for field_name, field_val in ast.iter_fields(tp)
        ):
            defaulted.append(name)
    return frozenset(defaulted)


def _owner_effective_type_params_after_collapse(
    owner_node: ast.ClassDef,
    mixin_node: ast.ClassDef,
    *,
    owner_specialized_generic: bool,
) -> tuple[tuple[str, ...], frozenset[str]]:
    """Return `(ordered_param_names, defaulted_param_names)` for `owner_node` after folding `mixin_node`."""
    declared = _declared_type_param_names(owner_node)
    if declared:
        return declared, _pep695_defaulted_type_param_names(owner_node)
    if not owner_specialized_generic:
        promoted = _generic_base_param_names(mixin_node)
        if promoted:
            return promoted, frozenset()
    return (), frozenset()


def _type_param_substitutions(
    mixin_node: ast.ClassDef,
    owner_node: ast.ClassDef,
    dropped_base: ast.expr,
) -> dict[str, str]:
    """Map PEP 695 or `Generic[...]` type parameters on `mixin_node` to `owner_node`'s subscripted arguments."""
    mixin_params = tuple(name for tp in mixin_node.type_params if (name := _TypeParamNameProbe.of(tp)))
    if not mixin_params:
        mixin_params = _generic_base_param_names(mixin_node)
    if not mixin_params:
        return {}
    owner_params = frozenset(
        name for tp in owner_node.type_params if (name := _TypeParamNameProbe.of(tp))
    ) | frozenset(_generic_base_param_names(owner_node))
    sub_args = _SubscriptArgsProbe.of(dropped_base)
    if len(sub_args) == len(mixin_params):
        return {
            param: ast.unparse(arg)
            for param, arg in zip(mixin_params, sub_args, strict=True)
            if ast.unparse(arg) != param
        }
    unbound = [p for p in mixin_params if p not in owner_params]
    if unbound:
        raise NeedsInput(
            f"`{mixin_node.name}` declares type parameter(s) {', '.join(unbound)} not bound "
            f"on `{owner_node.name}`.",
            NeededInput.PROOF,
        )
    return {}


def _apply_type_param_substitutions(
    lines: list[str],
    substitutions: dict[str, str],
) -> list[str]:
    if not substitutions or not lines:
        return lines
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in sorted(substitutions, key=len, reverse=True)) + r")\b"
    )
    return [pattern.sub(lambda m: substitutions[m.group(1)], line) for line in lines]


def _carried_mixin_keywords(
    mixin_node: ast.ClassDef,
    owner_node: ast.ClassDef,
) -> tuple[ast.keyword, ...]:
    """Return class-header keywords from `mixin_node` that must transfer onto `owner_node`.

    Drops `declared_name=None` (the intermediate `DeclaredFamily` opt-out applies only
    to the deleted mixin, never to its concrete owner) and any keyword that `owner_node`
    already declares explicitly.
    """
    owner_kw_args = frozenset(CallKeywords.of(owner_node.keywords).names)
    return tuple(
        kw.node
        for kw in CallKeywords.of(mixin_node.keywords).named
        if not (kw.name == "declared_name" and _NoneConstantProbe.matches(kw.value))
        and kw.name not in owner_kw_args
    )


def _reconcile_class_keywords(
    mixin: OverlapClass,
    mixin_source: str,
    owner: OverlapClass,
    owner_header: ClassHeaderSpanSourceAuthority,
) -> tuple[tuple[str, ...], tuple[ast.keyword, ...]]:
    """Merge class-header keywords from `mixin` onto `owner` while preserving `owner` overrides."""
    mixin_keywords = CallKeywords.of(mixin.node.keywords)
    if mixin_keywords.splats:
        raise NeedsInput(
            f"`{mixin.qualname}` unpacks `**` class-header keywords; "
            "expand them explicitly before collapsing.",
            NeededInput.PROOF,
        )
    owner_keywords = tuple(
        owner_header.item_source_in(owner_header.source, kw) for kw in owner.node.keywords
    )
    mixin_by_name = mixin_keywords.by_name
    owner_by_name = CallKeywords.of(owner.node.keywords).by_name
    if "metaclass" in mixin_by_name and "metaclass" in owner_by_name:
        mixin_meta_src = ast.unparse(mixin_by_name["metaclass"])
        owner_meta_src = ast.unparse(owner_by_name["metaclass"])
        if owner_meta_src != mixin_meta_src:
            raise NeedsInput(
                f"`{mixin.qualname}` declares `metaclass={mixin_meta_src}` while "
                f"`{owner.qualname}` declares `metaclass={owner_meta_src}`; "
                "reconcile metaclasses before collapsing.",
                NeededInput.PROOF,
            )
    carried = _carried_mixin_keywords(mixin.node, owner.node)
    carried_items = tuple(
        ClassHeaderSpanSourceAuthority.item_source_in(mixin_source, kw) for kw in carried
    )
    return (*owner_keywords, *carried_items), carried


def _dataclass_field_name(stmt: ast.stmt) -> str:
    """Return the field name when `stmt` is a non-`ClassVar` annotated attribute declaration, else `""`."""
    probe = _CollapseAstProbe()
    ann_assign = probe.as_ann_assign(stmt)
    if ann_assign is None:
        return ""
    ann_expr = probe.subscript_value(ann_assign.annotation) or ann_assign.annotation
    if probe.leaf_name(ann_expr) == "ClassVar":
        return ""
    target = probe.as_name(ann_assign.target)
    return target.id if target is not None else ""


def _has_annassign_fields(
    node: ast.ClassDef,
    *,
    excluded_names: frozenset[str] = frozenset(),
) -> bool:
    """True when `node` declares non-`ClassVar` annotated attributes not in `excluded_names`."""
    return any(
        (field_name := _dataclass_field_name(stmt)) and field_name not in excluded_names
        for stmt in node.body
    )


def _dataclass_overridden_owner_fields(
    mixin: OverlapClass,
    owner: OverlapClass,
    owner_source: str,
    *,
    is_dataclass_hierarchy: bool,
) -> tuple[dict[str, list[str]], tuple[ast.stmt, ...]]:
    """Collect owner dataclass field overrides that must remain at `mixin`'s inherited slot positions."""
    if not is_dataclass_hierarchy:
        return {}, ()
    mixin_field_names = frozenset(
        name for stmt in mixin.node.body if (name := _dataclass_field_name(stmt))
    )
    if not mixin_field_names:
        return {}, ()
    owner_src_lines = owner_source.splitlines(keepends=True)
    probe = _CollapseAstProbe()
    seen_kw_only = False
    hoisted_lines: dict[str, list[str]] = {}
    hoisted_stmts: list[ast.stmt] = []
    owner_body = owner.node.body
    for idx, stmt in enumerate(owner_body):
        ann_assign = probe.as_ann_assign(stmt)
        if ann_assign is not None and probe.leaf_name(ann_assign.annotation) == "KW_ONLY":
            seen_kw_only = True
            continue
        name = _dataclass_field_name(stmt)
        if not name or name not in mixin_field_names:
            continue
        if seen_kw_only:
            raise NeedsInput(
                f"`{owner.qualname}` overrides `{mixin.qualname}` dataclass field `{name}` after "
                "`KW_ONLY`; reconcile field order before collapsing.",
                NeededInput.PROOF,
            )
        start_line = statement_start_line(stmt)
        end_line = stmt.end_lineno or stmt.lineno
        hoisted_stmts.append(stmt)
        attr_doc = _following_attribute_docstring(owner_body, idx)
        if attr_doc is not None:
            end_line = attr_doc.end_lineno or attr_doc.lineno
            hoisted_stmts.append(attr_doc)
        hoisted_lines[name] = list(owner_src_lines[start_line - 1 : end_line])
    return hoisted_lines, tuple(hoisted_stmts)


def _expanded_class_deletion_bounds(
    src_lines: Sequence[str], start_line: int, end_line: int
) -> tuple[int, int]:
    """Expand `(start_line, end_line)` to avoid trailing blank lines at EOF or >2 blanks between defs."""
    total = len(src_lines)
    prev_nonblank: int | None = None
    for idx in range(start_line - 1, 0, -1):
        if src_lines[idx - 1].strip():
            prev_nonblank = idx
            break
    next_nonblank: int | None = None
    for idx in range(end_line + 1, total + 1):
        if src_lines[idx - 1].strip():
            next_nonblank = idx
            break
    if next_nonblank is None:
        return (prev_nonblank + 1 if prev_nonblank is not None else 1), total
    if prev_nonblank is None:
        return 1, next_nonblank - 1
    before_blanks = start_line - 1 - prev_nonblank
    after_blanks = next_nonblank - 1 - end_line
    excess = before_blanks + after_blanks - 2
    if excess <= 0:
        return start_line, end_line
    eat_after = min(after_blanks, excess)
    eat_before = min(before_blanks, excess - eat_after)
    return start_line - eat_before, end_line + eat_after


def _module_object_escape_refusal_reason(
    snapshot: CodemodSourceSnapshot,
    mixin_module_name: str,
    mixin_name: str,
) -> str:
    """Refuse collapsing a class out of a module whose module object escapes to runtime readers."""
    short_mod = mixin_module_name.rsplit(".", 1)[-1]
    moved_names = frozenset({mixin_name})
    for parsed in snapshot.parsed_modules:
        if parsed.module_name == mixin_module_name or short_mod not in parsed.source:
            continue
        identity = PythonModulePathIdentity.from_retained_name(
            Path(parsed.file_path), parsed.module_name
        )
        try:
            _SourceModuleObjectReads.of(
                parsed,
                identity,
                source_module_name=mixin_module_name,
                moved_names=moved_names,
                file_path=parsed.file_path,
                selector_context=snapshot,
            )
        except ValueError as exc:
            return (
                f"module `{mixin_module_name}` escapes as a module object ({exc}); "
                f"collapsing `{mixin_name}` could break runtime MRO or member enumeration."
            )
    return ""


@dataclass(frozen=True, kw_only=True)
class CollapseSingleConsumerMixinOperation(RepositorySourceReprovedOperation):
    """Fold a single-consumer mixin back into its sole direct owner and delete the mixin."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        mixin = OverlapClass.require(snapshot, self.target)
        registration_reason = _registered_family_refusal_reason(snapshot, mixin)
        if registration_reason:
            raise NeedsInput(registration_reason, NeededInput.SOURCE_CHANGE)
        open_ext_reason = _open_extension_ancestor_refusal_reason(snapshot, mixin)
        if open_ext_reason:
            raise NeedsInput(open_ext_reason, NeededInput.PROOF)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        mixin_parsed = parsed_by_path[mixin.file_path]
        string_ref_reason = _string_import_refusal_reason(
            snapshot, mixin_parsed.module_name, mixin.facts.simple_name
        )
        if string_ref_reason:
            raise NeedsInput(string_ref_reason, NeededInput.PROOF)
        non_direct_import_reason = _non_direct_import_refusal_reason(
            snapshot,
            {mixin_parsed.module_name: frozenset({mixin.facts.simple_name})},
            {mixin.facts.simple_name: mixin.file_path},
        )
        if non_direct_import_reason:
            raise NeedsInput(non_direct_import_reason, NeededInput.PROOF)
        module_escape_reason = _module_object_escape_refusal_reason(
            snapshot, mixin_parsed.module_name, mixin.facts.simple_name
        )
        if module_escape_reason:
            raise NeedsInput(module_escape_reason, NeededInput.PROOF)
        index = snapshot.overlap_class_index
        direct_subclasses = [
            desc_cls
            for desc_sym in index.descendant_symbols(mixin.symbol)
            if (desc_cls := index.classes_by_symbol.get(desc_sym)) is not None
            and mixin.symbol in desc_cls.resolved_base_symbols
        ]
        if len(direct_subclasses) != 1:
            raise NeedsInput(
                f"`{mixin.qualname}` has {len(direct_subclasses)} direct subclass(es); "
                "collapse-mixin requires exactly 1 direct owner.",
                NeededInput.SOURCE_CHANGE,
            )
        owner = OverlapClass.for_symbol(snapshot, direct_subclasses[0].symbol)

        if "__init_subclass__" in _declared_member_names(mixin.node):
            raise NeedsInput(
                f"`{mixin.qualname}` defines `__init_subclass__`; collapsing it into "
                f"`{owner.qualname}` would drop `__init_subclass__` execution and class-header "
                f"keyword handling for `{owner.qualname}` itself.",
                NeededInput.PROOF,
            )
        decorator_overlap_reason = _overlapping_nonstandard_decorator_refusal(mixin, owner)
        if decorator_overlap_reason:
            raise NeedsInput(decorator_overlap_reason, NeededInput.PROOF)
        owner_member_names = _declared_member_names(owner.node)
        if _declares_nonempty_slots(mixin.node) and (
            _dataclass_declares_slots(owner.node) or "__slots__" in owner_member_names
        ):
            raise NeedsInput(
                f"`{mixin.qualname}` declares non-empty `__slots__` while `{owner.qualname}` "
                "already declares slots; reconcile `__slots__` before collapsing.",
                NeededInput.PROOF,
            )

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
        type_param_subs = _type_param_substitutions(mixin.node, owner.node, dropped_bases[0])

        owner_base_syms = _resolve_base_symbol_map_for_class(snapshot, owner)
        mixin_base_syms = _resolve_base_symbol_map_for_class(snapshot, mixin)
        mixin_pos = next(
            idx
            for idx, base in enumerate(owner.node.bases)
            if _base_simple_name(base) == mixin_simple
        )
        remaining_owner_syms = tuple(
            sym
            for idx, base in enumerate(owner.node.bases)
            if _base_simple_name(base) != mixin_simple
            and (sym := owner_base_syms.get(idx)) is not None
        )
        remaining_ancestors = _ancestor_closure_for_symbols(snapshot, remaining_owner_syms)

        existing_base_names = frozenset(_base_simple_name(base) for base in owner.node.bases)
        owner_specialized_generic = bool(_SubscriptArgsProbe.of(dropped_bases[0]))
        promoted_entries: list[tuple[str, str | None]] = []
        promoted_base_nodes: list[ast.expr] = []
        for idx, base in enumerate(mixin.node.bases):
            name = _base_simple_name(base)
            if _skip_promoted_base_name(name, existing_base_names):
                continue
            if name == "Generic" and owner_specialized_generic:
                continue
            resolved_sym = mixin_base_syms.get(idx)
            if resolved_sym is not None and resolved_sym in remaining_ancestors:
                continue
            promoted_entries.append((ast.unparse(base), resolved_sym))
            promoted_base_nodes.append(base)

        rebuilt_bases: list[str] = []
        rebuilt_base_symbols: list[str] = []
        inserted_promoted = False
        for idx, base in enumerate(owner.node.bases):
            if _base_simple_name(base) == mixin_simple:
                if not inserted_promoted:
                    for src_text, sym in promoted_entries:
                        rebuilt_bases.append(src_text)
                        if sym is not None and sym != "builtins.object":
                            rebuilt_base_symbols.append(sym)
                    inserted_promoted = True
            else:
                rebuilt_bases.append(owner_header.item_source_in(owner_header.source, base))
                if (sym := owner_base_syms.get(idx)) is not None and sym != "builtins.object":
                    rebuilt_base_symbols.append(sym)
        new_base_items = tuple(rebuilt_bases)

        right_owner_syms = tuple(
            sym
            for idx in range(mixin_pos + 1, len(owner.node.bases))
            if (sym := owner_base_syms.get(idx)) is not None
        )
        unresolved_promo = _promoted_external_mro_risk(
            snapshot, promoted_entries, right_owner_syms
        )
        if unresolved_promo:
            raise NeedsInput(
                f"promoting unresolved external base `{unresolved_promo}` from `{mixin.qualname}` "
                f"ahead of `{owner.qualname}`'s remaining bases cannot be proved C3-consistent.",
                NeededInput.PROOF,
            )

        c3_ok, c3_broken = _c3_lineage_is_consistent(snapshot, owner, rebuilt_base_symbols)
        if not c3_ok:
            raise NeedsInput(
                f"collapsing `{mixin.qualname}` into `{owner.qualname}` produces an inconsistent "
                f"C3 MRO for `{c3_broken}` (bases: {', '.join(new_base_items)}).",
                NeededInput.PROOF,
            )

        transferred_decorator_lines, transferred_dataclass = _reconcile_mixin_decorators(
            mixin,
            mixin_source,
            owner,
            owner_member_names,
        )

        owner_parsed = parsed_by_path[owner.file_path]
        owner_mod = _CollapseAstProbe().as_module(owner_parsed.module)
        owner_has_future_annotations = (
            owner_mod is not None and _module_has_future_annotations(owner_mod)
        )
        owner_is_generic = _class_is_generic_after_collapse(
            owner.node, remaining_ancestors, promoted_entries
        )
        owner_fixed_type_args = tuple(
            ast.unparse(arg) for arg in _SubscriptArgsProbe.of(dropped_bases[0])
        )
        owner_type_params, owner_defaulted_type_params = (
            _owner_effective_type_params_after_collapse(
                owner.node,
                mixin.node,
                owner_specialized_generic=owner_specialized_generic,
            )
        )
        mixin_type_params = _declared_type_param_names(mixin.node)

        owner_body_indent = " " * (owner.node.col_offset + 4)
        inherited_concrete_methods = _inherited_concrete_method_names(snapshot, remaining_ancestors)
        kept_stmts = _kept_mixin_body_statements(
            mixin.node, owner_member_names, inherited_concrete_methods
        )
        hoisted_probe = _ClassBodyDeclaredNameNoneProbe()
        for stmt in kept_stmts:
            hoisted_probe.visit(stmt)
        rewrite_spec = _MixinRefRewriteSpec(
            target_name=mixin_simple,
            owner_name=owner.facts.simple_name,
            owner_members=_declared_member_names(owner.node),
            mixin_members=_declared_member_names(mixin.node),
            promoted_base=_sole_unsubscripted_mixin_base(mixin.node),
            hoisted_mixin_members=frozenset(hoisted_probe.assigned_values),
            owner_is_generic=owner_is_generic,
            owner_fixed_type_args=owner_fixed_type_args,
            owner_type_params=owner_type_params,
            owner_defaulted_type_params=owner_defaulted_type_params,
            mixin_type_params=mixin_type_params,
        )
        self_ref_replacements = _collect_folded_mixin_self_ref_replacements(
            mixin_node=mixin.node,
            mixin_source=mixin_source,
            owner_member_names=owner_member_names,
            inherited_concrete_methods=inherited_concrete_methods,
            owner_has_future_annotations=owner_has_future_annotations,
            rewrite_spec=rewrite_spec,
            body_type_param_subs=type_param_subs,
        )
        rationale = self.rationale_text(
            f"Folds single-consumer mixin `{mixin.qualname}` back into its sole concrete "
            f"owner `{owner.qualname}` and deletes `{mixin.qualname}` (no pass-through facade)."
        )
        cooperative_super_spans, inlined_super_stmts = _plan_cooperative_super_inlines(
            mixin,
            mixin_source,
            owner,
            owner_source,
            type_param_subs=type_param_subs,
            self_ref_replacements=self_ref_replacements,
            mixin_name=mixin_simple,
        )
        mro_inversion_reason = _intervening_mro_refusal(
            snapshot,
            mixin,
            owner,
            mixin_pos=mixin_pos,
            owner_base_syms=owner_base_syms,
            kept_stmts=kept_stmts,
            extra_super_stmts=inlined_super_stmts,
        )
        if mro_inversion_reason:
            raise NeedsInput(mro_inversion_reason, NeededInput.PROOF)
        super_kwargs_reason = _super_kwargs_typing_refusal(
            snapshot,
            mixin,
            owner,
            rebuilt_base_symbols=rebuilt_base_symbols,
            kept_stmts=kept_stmts,
            inlined_super_stmts=inlined_super_stmts,
        )
        if super_kwargs_reason:
            raise NeedsInput(super_kwargs_reason, NeededInput.PROOF)
        is_dc_hierarchy = _is_or_has_dataclass_descendant(
            snapshot, owner, owner_becomes_dataclass=transferred_dataclass
        )
        hoisted_owner_fields, hoisted_owner_stmts = _dataclass_overridden_owner_fields(
            mixin,
            owner,
            owner_source,
            is_dataclass_hierarchy=is_dc_hierarchy,
        )
        field_lines, other_lines = _extract_mixin_member_lines(
            mixin.node,
            mixin_source,
            owner_member_names,
            owner_body_indent,
            inherited_concrete_methods=inherited_concrete_methods,
            self_ref_replacements=self_ref_replacements,
            mixin_name=mixin_simple,
            hoisted_owner_fields=hoisted_owner_fields,
            type_param_subs=type_param_subs,
        )

        owner_is_dc = (
            owner.facts.dataclass_declaration.generates_construction
            or transferred_dataclass
        )
        if owner_is_dc and not mixin.facts.dataclass_declaration.generates_construction:
            if _has_annassign_fields(mixin.node, excluded_names=owner_member_names):
                raise NeedsInput(
                    f"`{mixin.qualname}` is not a dataclass while `{owner.qualname}` is a dataclass; "
                    "inlining annotated attributes would turn them into dataclass fields.",
                    NeededInput.PROOF,
                )
        if field_lines and is_dc_hierarchy:
            earlier_syms = tuple(
                sym
                for idx in range(mixin_pos)
                if (sym := owner_base_syms.get(idx)) is not None
            )
            earlier_dc = _earlier_base_declares_dataclass_fields(snapshot, earlier_syms)
            if earlier_dc:
                raise NeedsInput(
                    f"`{owner.qualname}` inherits dataclass base `{earlier_dc}` before "
                    f"`{mixin.qualname}`; inlining `{mixin.qualname}`'s fields would reorder "
                    f"`dataclasses.fields()` relative to `{earlier_dc}`.",
                    NeededInput.PROOF,
                )

        merged_keyword_items, carried_keywords = _reconcile_class_keywords(
            mixin, mixin_source, owner, owner_header
        )
        edits: list[NominalSourceEdit] = []
        owner_header_lines = (
            owner_header.with_items(new_base_items, merged_keyword_items)
            if merged_keyword_items
            else owner_header.with_base_items(new_base_items)
        )
        if transferred_decorator_lines:
            if owner.node.decorator_list:
                first_dec_line = owner.node.decorator_list[0].lineno
                owner_src_lines = owner_source.splitlines(keepends=True)
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=owner.file_path,
                        start_line=first_dec_line,
                        end_line=first_dec_line,
                        replacement_lines=(
                            *transferred_decorator_lines,
                            owner_src_lines[first_dec_line - 1],
                        ),
                        rationale=rationale,
                    )
                )
            else:
                owner_header_lines = (*transferred_decorator_lines, *owner_header_lines)
        edits.extend(
            owner_header.source_edits(
                owner_header_lines,
                file_path=owner.file_path,
                rationale=rationale,
            )
        )

        external_ref_edits, owner_updated_lines = _rewrite_external_mixin_references(
            snapshot=snapshot,
            mixin_file_path=mixin.file_path,
            mixin_module_name=mixin_parsed.module_name,
            mixin_node=mixin.node,
            owner_file_path=owner.file_path,
            owner_module_name=owner_parsed.module_name,
            owner_node=owner.node,
            rationale=rationale,
            rewrite_spec=rewrite_spec,
        )

        owner_end_line = owner.node.end_lineno or owner.node.lineno
        remaining_other_lines = other_lines
        for s_start, s_end, s_lines in cooperative_super_spans:
            if any(ln in owner_updated_lines for ln in range(s_start, s_end + 1)):
                raise NeedsInput(
                    f"`{owner.qualname}` references `{mixin.qualname}` on the same line as a "
                    "cooperative `super()` call; rewrite that reference before collapsing.",
                    NeededInput.PROOF,
                )
            repl_lines = s_lines
            if remaining_other_lines and s_end == owner_end_line:
                repl_lines = (*s_lines, "\n", *remaining_other_lines)
                remaining_other_lines = []
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=s_start,
                    end_line=s_end,
                    replacement_lines=repl_lines,
                    rationale=rationale,
                )
            )

        _append_folded_member_edits(
            edits,
            owner,
            owner_source,
            field_lines,
            remaining_other_lines,
            rationale,
            owner_updated_lines=owner_updated_lines,
            hoisted_owner_stmts=hoisted_owner_stmts,
        )
        for lineno, updated in sorted(owner_updated_lines.items()):
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=owner.file_path,
                    start_line=lineno,
                    end_line=lineno,
                    replacement_lines=(updated,),
                    rationale=rationale,
                )
            )

        raw_del_start, raw_del_end = _class_line_bounds(mixin.node)
        del_start, del_end = _expanded_class_deletion_bounds(
            mixin_source.splitlines(keepends=True), raw_del_start, raw_del_end
        )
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
            mixin_mod = _CollapseAstProbe().as_module(mixin_parsed.module)
            if mixin_mod is not None and owner_mod is not None:
                mixin_bindings = _TopLevelBindingsCollector(mixin_parsed.module_name)
                mixin_bindings.collect_module(mixin_parsed.module)
                owner_bindings = _TopLevelBindingsCollector(owner_parsed.module_name)
                owner_bindings.collect_module(owner_parsed.module)
                imports_to_add = _collect_cross_file_imports(
                    mixin_node=mixin.node,
                    mixin_module_name=mixin_parsed.module_name,
                    mixin_bindings=mixin_bindings,
                    owner_module_name=owner_parsed.module_name,
                    owner_bindings=owner_bindings,
                    mixin_name=mixin_simple,
                    owner_name=owner.facts.simple_name,
                    include_decorators=bool(transferred_decorator_lines),
                    carried_keywords=carried_keywords,
                    carried_bases=tuple(promoted_base_nodes),
                    carried_body=(*kept_stmts, *inlined_super_stmts),
                )
                _apply_cross_file_import_edits(
                    edits=edits,
                    mixin_module_name=mixin_parsed.module_name,
                    owner_file_path=owner.file_path,
                    owner_source=owner_source,
                    owner_mod=owner_mod,
                    owner_bindings=owner_bindings,
                    mixin_name=mixin_simple,
                    imports_to_add=imports_to_add,
                    rationale=rationale,
                )
            else:
                edits.extend(
                    obsolete_import_edits(snapshot, owner.file_path, dropped_bases, rationale)
                )

        edits.extend(external_ref_edits)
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
