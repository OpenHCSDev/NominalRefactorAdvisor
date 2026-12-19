"""Collapse a single-caller stage/helper/request wrapper class onto its sole owner or module functions.

Handles two exact Paper 1 Theorem 4.6 wrapper shapes:
1. Owner-bound delegate attribute (`self._helper = Wrapper(...)` inside one owning class):
   folds `Wrapper`'s methods, properties, and constants directly onto the sole owning class,
   inlines non-passthrough state initialization at the construction site, rewrites `self._helper.<x>`
   to `self.<x>` (and `self.<backref>` / `self.<passthrough>` to `self` / `self.<owner_attr>`),
   carries cross-file imports, and deletes `Wrapper`.
2. Ephemeral single-caller wrapper (`w = Wrapper(...)` or `Wrapper(...).run(...)` inside one
   function/method with read-only state): lifts `Wrapper`'s methods, `@property`, `@staticmethod`,
   and non-constructing `@classmethod` helpers into module-level functions parameterized by only
   the fields each method transitively reads, rewrites the construction site(s) and all uses,
   updates imports, and deletes `Wrapper`.
"""

from __future__ import annotations

from nominal_refactor_advisor.compound_classitis import find_wrapper_tower_candidates

from abc import ABC, abstractmethod
import ast
from pathlib import Path
import builtins
import dataclasses
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field as dataclass_field
import re
from typing import TypeGuard, ClassVar

from nominal_refactor_advisor.ast_field_decoders import (
    PositionedAstNode,
    alias_names,
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    kwarg_parameters,
    optional_values,
    statement_start_line,
    vararg_parameters,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.class_index import PROPERTY_DECORATOR
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_module_declarations import is_script_guard
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _KNOWN_EMPTY_BASE_NAMES,
    _KNOWN_EMPTY_EXTERNAL_SYMBOLS,
    _CollapseAstProbe,
    _TopLevelBindingsCollector,
    _ancestor_closure_for_symbols,
    _append_folded_member_edits,
    _apply_cross_file_import_edits,
    _base_simple_name,
    _class_declared_member_names_from_facts,
    _class_line_bounds,
    _collect_cross_file_imports,
    _dataclass_restricts_instance_writes,
    _declared_member_names,
    _is_dataclass_decorator,
    _is_docstring_or_pass,
    _is_empty_slots_stmt,
    _non_direct_import_refusal_reason,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
    _statement_name,
    _string_import_refusal_reason,
    reindent_source_lines,
)
from nominal_refactor_advisor.refactors.collapse_namespace_class import (
    _NamespaceAstProbe,
)
from nominal_refactor_advisor.refactors.own_state_branch_answer import (
    _DefaultFactoryFieldKeyword,
    _DefaultFieldKeyword,
    _InitFieldKeyword,
    _KwOnlyFieldKeyword,
)
from nominal_refactor_advisor.refactors.sibling_override_block import (
    NON_INSTANCE_METHOD_DECORATORS,
    _ClassMethodBinding,
    _StaticMethodBinding,
)
from nominal_refactor_advisor.registration_facets import _string_constant

_TRIVIAL_WRAPPER_BASES: frozenset[str] = frozenset({"object", "Generic"})
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins))
_MAX_EPHEMERAL_METHOD_FIELDS = 5
_INIT_METHOD_NAME = "__init__"
_POST_INIT_METHOD_NAME = "__post_init__"
_INIT_LIFECYCLE_METHODS: frozenset[str] = frozenset({_INIT_METHOD_NAME, _POST_INIT_METHOD_NAME})
_SLOTS_ATTR_NAME = "__slots__"
_PROPERTY_DECORATOR_NAME = PROPERTY_DECORATOR.rsplit(".", 1)[-1]
_EPHEMERAL_METHOD_DECORATORS: frozenset[str] = NON_INSTANCE_METHOD_DECORATORS | frozenset(
    {_PROPERTY_DECORATOR_NAME}
)
_STATIC_DECORATOR_NAME = _StaticMethodBinding.decorator_name
_CLASSMETHOD_DECORATOR_NAME = _ClassMethodBinding.decorator_name
_FORBIDDEN_WRAPPER_DUNDERS: frozenset[str] = frozenset(
    {
        "__init_subclass__",
        "__new__",
        "__del__",
        "__enter__",
        "__exit__",
        "__aenter__",
        "__aexit__",
        "__call__",
        "__getitem__",
        "__setitem__",
        "__delitem__",
        "__iter__",
        "__aiter__",
        "__next__",
        "__anext__",
        "__len__",
        "__bool__",
        "__contains__",
        "__eq__",
        "__ne__",
        "__lt__",
        "__le__",
        "__gt__",
        "__ge__",
        "__hash__",
        "__repr__",
        "__str__",
        "__format__",
        "__getattr__",
        "__setattr__",
        "__delattr__",
        "__getattribute__",
        "__copy__",
        "__deepcopy__",
        "__reduce__",
        "__reduce_ex__",
        "__getstate__",
        "__setstate__",
        "__add__",
        "__sub__",
        "__mul__",
        "__truediv__",
        "__floordiv__",
        "__mod__",
        "__or__",
        "__and__",
        "__xor__",
        "__invert__",
        "__class_getitem__",
    }
)
_SUPPORTED_FIELD_CALL_KEYWORDS: frozenset[str] = frozenset(
    {
        _DefaultFieldKeyword.family_name,
        _DefaultFactoryFieldKeyword.family_name,
        _InitFieldKeyword.family_name,
        _KwOnlyFieldKeyword.family_name,
        "repr",
        "compare",
        "hash",
        "metadata",
    }
)
_CAMEL_BOUNDARY_1 = re.compile(r"([A-Z]+)([A-Z][a-z])")
_CAMEL_BOUNDARY_2 = re.compile(r"([a-z0-9])([A-Z])")


def _to_snake_case(name: str) -> str:
    leading = len(name) - len(name.lstrip("_"))
    core = name[leading:]
    if not core:
        return name
    step1 = _CAMEL_BOUNDARY_1.sub(r"\1_\2", core)
    step2 = _CAMEL_BOUNDARY_2.sub(r"\1_\2", step1)
    return f"{'_' * leading}{step2.lower()}"


class WrapperCollapseMode(ABC):
    """Nominal collapse strategy returned by `screen_single_caller_wrapper_candidate`."""

    mode_name: ClassVar[str]

    @abstractmethod
    def confidence_bonus(self, *, same_file: bool) -> int:
        """Priority bonus for `--emit-chain` ordering."""

    @abstractmethod
    def external_attr_needle(self) -> str:
        """Attribute name requiring cross-repo absence check, or empty when none needed."""

    @abstractmethod
    def summary_label(self, caller_scope: str) -> str:
        """Human-readable summary label for `nra query leverage`."""


@dataclass(frozen=True)
class OwnerDelegateCollapseMode(WrapperCollapseMode):
    """Mode 1: `self.<attr_name> = Wrapper(...)` inside one owning class."""

    mode_name: ClassVar[str] = "owner_delegate"
    attr_name: str

    def confidence_bonus(self, *, same_file: bool) -> int:
        return (10 if same_file else 4) + 4

    def external_attr_needle(self) -> str:
        return self.attr_name

    def summary_label(self, caller_scope: str) -> str:
        return f"owner delegate `self.{self.attr_name}` in `{caller_scope}`"


@dataclass(frozen=True)
class EphemeralHelperCollapseMode(WrapperCollapseMode):
    """Mode 2: ephemeral `w = Wrapper(...)` / `Wrapper(...).m(...)` inside one function."""

    mode_name: ClassVar[str] = "ephemeral_helper"
    binding_label: str

    def confidence_bonus(self, *, same_file: bool) -> int:
        return 10 if same_file else 4

    def external_attr_needle(self) -> str:
        return ""

    def summary_label(self, caller_scope: str) -> str:
        return f"ephemeral helper `{self.binding_label}` in `{caller_scope}`"


class _WrapperAstProbe(_CollapseAstProbe):
    """Single reusable AST shape probe for wrapper collapse (zero type checks, zero getattr)."""

    def __init__(self) -> None:
        super().__init__()
        self._is_func = False
        self._sync_func: ast.FunctionDef | None = None
        self._assign: ast.Assign | None = None
        self._subscript_slice: ast.expr | None = None
        self._simple_attr: tuple[str, str] | None = None
        self._dec_name = ""
        self._follow_call = False
        self._ann_tag = ""
        self._seq_elts: tuple[ast.expr, ...] = ()
        self._blocks: tuple[list[ast.stmt], ...] = ()
        self._collect_blocks = False
        self._is_exec_stmt = True

    def name_id(self, node: ast.AST) -> str:
        return super().name_id(node) or ""

    def is_name(self, node: ast.AST) -> bool:
        return bool(self.name_id(node))

    def is_function(self, node: ast.AST) -> bool:
        self._is_func = False
        self.visit(node)
        return self._is_func

    def as_function(self, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        return self.as_function_def(node)

    def as_sync_function(self, node: ast.AST) -> ast.FunctionDef | None:
        self._sync_func = None
        self.visit(node)
        return self._sync_func

    def is_async_function(self, node: ast.AST) -> bool:
        return self.is_async_fn(node)

    def is_write_ctx(self, ctx: ast.expr_context) -> bool:
        return self.is_store_or_del_ctx(ctx)

    def as_call(self, node: ast.AST) -> ast.Call | None:
        self._follow_call = False
        return super().as_call(node)

    def as_assign(self, node: ast.AST) -> ast.Assign | None:
        self._assign = None
        self.visit(node)
        return self._assign

    def simple_attr(self, node: ast.AST) -> tuple[str, str] | None:
        self._simple_attr = None
        self.visit(node)
        return self._simple_attr

    def decorator_simple_name(self, dec: ast.expr) -> str:
        self._dec_name = ""
        self._follow_call = True
        self.visit(dec)
        self._follow_call = False
        return self._dec_name

    def annotation_tag(self, annotation: ast.expr) -> str:
        self._ann_tag = ""
        self.visit(annotation)
        return self._ann_tag

    def subscript_slice(self, node: ast.expr) -> ast.expr | None:
        self._subscript_slice = None
        self.visit(node)
        return self._subscript_slice


    def sequence_elts(self, node: ast.AST) -> tuple[ast.expr, ...]:
        self._seq_elts = ()
        self.visit(node)
        return self._seq_elts

    def stmt_blocks(self, node: ast.AST) -> tuple[list[ast.stmt], ...]:
        self._blocks = ()
        self._collect_blocks = True
        self.visit(node)
        self._collect_blocks = False
        return self._blocks

    def is_runtime_executable_stmt(self, stmt: ast.stmt) -> bool:
        self._is_exec_stmt = True
        self.visit(stmt)
        return self._is_exec_stmt

    def visit_Name(self, node: ast.Name) -> None:
        super().visit_Name(node)
        self._dec_name = node.id
        self._ann_tag = node.id

    def visit_Attribute(self, node: ast.Attribute) -> None:
        super().visit_Attribute(node)
        self._dec_name = node.attr
        self._ann_tag = node.attr
        base_id = _WrapperAstProbe().name_id(node.value)
        if base_id:
            self._simple_attr = (base_id, node.attr)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        super().visit_Subscript(node)
        self._ann_tag = _WrapperAstProbe().annotation_tag(node.value)
        self._subscript_slice = node.slice

    def visit_Constant(self, node: ast.Constant) -> None:
        super().visit_Constant(node)
        raw = _string_constant(node)
        if raw is not None:
            self._ann_tag = raw.split("[", 1)[0].strip()

    def visit_Call(self, node: ast.Call) -> None:
        super().visit_Call(node)
        if self._follow_call:
            self.visit(node.func)

    def visit_Import(self, node: ast.Import) -> None:
        del node
        self._is_exec_stmt = False

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        super().visit_ImportFrom(node)
        self._is_exec_stmt = False

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        del node
        self._is_exec_stmt = False

    def visit_Pass(self, node: ast.Pass) -> None:
        del node
        self._is_exec_stmt = False

    def visit_Expr(self, node: ast.Expr) -> None:
        super().visit_Expr(node)
        self._is_exec_stmt = not _WrapperAstProbe().is_constant(node.value)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        super().visit_FunctionDef(node)
        self._is_func = True
        self._sync_func = node
        self._is_exec_stmt = False
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        super().visit_AsyncFunctionDef(node)
        self._is_func = True
        self._is_exec_stmt = False
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        super().visit_ClassDef(node)
        self._is_exec_stmt = False
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_If(self, node: ast.If) -> None:
        self._is_exec_stmt = _WrapperAstProbe().decorator_simple_name(node.test) != "TYPE_CHECKING"
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse)

    def visit_For(self, node: ast.For) -> None:
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse)

    def visit_AsyncFor(self, node: ast.AsyncFor) -> None:
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse)

    def visit_While(self, node: ast.While) -> None:
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse)

    def visit_With(self, node: ast.With) -> None:
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_AsyncWith(self, node: ast.AsyncWith) -> None:
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_Try(self, node: ast.Try) -> None:
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse, node.finalbody)

    def visit_TryStar(self, node: ast.TryStar) -> None:
        if self._collect_blocks:
            self._blocks = (node.body, node.orelse, node.finalbody)

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_match_case(self, node: ast.match_case) -> None:
        if self._collect_blocks:
            self._blocks = (node.body,)

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assign = node
        self._is_exec_stmt = _expr_contains_call(node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        super().visit_AnnAssign(node)
        self._is_exec_stmt = bool(node.value and _expr_contains_call(node.value))

    def visit_List(self, node: ast.List) -> None:
        self._seq_elts = tuple(node.elts)

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._seq_elts = tuple(node.elts)


def _node_end_line(node: PositionedAstNode) -> int:
    ends = end_line_numbers(node)
    return ends[0] if ends else node.lineno


def _node_end_col(node: PositionedAstNode) -> int:
    ends = end_column_offsets(node)
    return ends[0] if ends else node.col_offset


@dataclass(frozen=True)
class _SpanReplacement:
    """One UTF-8 byte-offset source span replacement (1-based lines, 0-based byte columns)."""

    start_line: int
    start_col: int
    end_line: int
    end_col: int
    text: str

    @classmethod
    def for_node(cls, node: PositionedAstNode, text: str) -> _SpanReplacement:
        return cls(
            start_line=node.lineno,
            start_col=node.col_offset,
            end_line=_node_end_line(node),
            end_col=_node_end_col(node),
            text=text,
        )


def _byte_col_to_char_col(line: str, byte_col: int) -> int:
    raw = line.encode("utf-8")
    clamped = max(0, min(byte_col, len(raw)))
    return len(raw[:clamped].decode("utf-8"))


def _apply_span_replacements_to_block(
    lines: Sequence[str],
    base_lineno: int,
    replacements: Sequence[_SpanReplacement],
) -> list[str]:
    """Apply non-overlapping AST byte-offset replacements to `lines` starting at `base_lineno`."""
    if not replacements:
        return [line if line.endswith("\n") else f"{line}\n" for line in lines]
    normalized = [line if line.endswith("\n") else f"{line}\n" for line in lines]
    line_offsets: list[int] = []
    pos = 0
    for line in normalized:
        line_offsets.append(pos)
        pos += len(line)
    full_text = "".join(normalized)
    char_edits: list[tuple[int, int, str]] = []
    for rep in replacements:
        start_idx = rep.start_line - base_lineno
        end_idx = rep.end_line - base_lineno
        if start_idx < 0 or end_idx >= len(normalized):
            continue
        c_start = line_offsets[start_idx] + _byte_col_to_char_col(normalized[start_idx], rep.start_col)
        c_end = line_offsets[end_idx] + _byte_col_to_char_col(normalized[end_idx], rep.end_col)
        char_edits.append((c_start, c_end, rep.text))
    char_edits.sort(key=lambda item: (item[0], item[1]))
    for prev, nxt in zip(char_edits, char_edits[1:]):
        if prev[1] > nxt[0]:
            raise NeedsInput(
                "overlapping source rewrite spans while collapsing single-caller wrapper.",
                NeededInput.OPERATION,
            )
    for c_start, c_end, text in reversed(char_edits):
        full_text = f"{full_text[:c_start]}{text}{full_text[c_end:]}"
    return full_text.splitlines(keepends=True)


def _node_source_text(source_lines: Sequence[str], node: PositionedAstNode) -> str:
    start_line = node.lineno
    start_col = node.col_offset
    end_line = _node_end_line(node)
    end_col = _node_end_col(node)
    if start_line == end_line:
        line = source_lines[start_line - 1]
        return line[_byte_col_to_char_col(line, start_col) : _byte_col_to_char_col(line, end_col)]
    parts: list[str] = []
    first = source_lines[start_line - 1]
    parts.append(first[_byte_col_to_char_col(first, start_col) :])
    for ln in range(start_line + 1, end_line):
        parts.append(source_lines[ln - 1])
    last = source_lines[end_line - 1]
    parts.append(last[: _byte_col_to_char_col(last, end_col)])
    return "".join(parts)


def _owner_passthrough_target(expr: ast.expr) -> str | None:
    """Return `'self'` or `'self.<attr>'` if `expr` passes the owner or an owner attribute."""
    probe = _WrapperAstProbe()
    if probe.name_id(expr) == "self":
        return "self"
    pair = probe.simple_attr(expr)
    if pair is not None and pair[0] == "self":
        return f"self.{pair[1]}"
    return None


def _decorator_simple_name(dec: ast.expr) -> str:
    return _WrapperAstProbe().decorator_simple_name(dec)


def _is_classvar_annotation(annotation: ast.expr) -> bool:
    return _WrapperAstProbe().annotation_tag(annotation) == "ClassVar"


def _is_initvar_annotation(annotation: ast.expr) -> bool:
    return _WrapperAstProbe().annotation_tag(annotation) == "InitVar"


def _is_kw_only_sentinel(annotation: ast.expr) -> bool:
    return _WrapperAstProbe().annotation_tag(annotation) == "KW_ONLY"


def _single_var_assign(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    """Return `(var_name, rhs)` for `x = rhs` or `x: T = rhs`."""
    probe = _WrapperAstProbe()
    assign = probe.as_assign(stmt)
    if assign is not None and len(assign.targets) == 1:
        var_name = probe.name_id(assign.targets[0])
        if var_name:
            return var_name, assign.value
    ann = probe.as_ann_assign(stmt)
    if ann is not None:
        vals = optional_values(ann)
        var_name = probe.name_id(ann.target)
        if var_name and vals:
            return var_name, vals[0]
    return None


def _single_self_attr_assign(
    stmt: ast.stmt,
    recv_name: str,
) -> tuple[str, ast.expr, ast.expr | None] | None:
    """Return `(attr_name, rhs, annotation)` for `self.a = rhs` or `self.a: T = rhs`."""
    probe = _WrapperAstProbe()
    assign = probe.as_assign(stmt)
    if assign is not None and len(assign.targets) == 1:
        pair = probe.simple_attr(assign.targets[0])
        if pair is not None and pair[0] == recv_name:
            return pair[1], assign.value, None
    ann = probe.as_ann_assign(stmt)
    if ann is not None:
        pair = probe.simple_attr(ann.target)
        if pair is None or pair[0] != recv_name:
            return None
        vals = optional_values(ann)
        if vals:
            return pair[1], vals[0], ann.annotation
    return None


def _call_for_func(parent: ast.AST, target: ast.AST) -> ast.Call | None:
    call = _WrapperAstProbe().as_call(parent)
    if call is not None and call.func is target:
        return call
    return None


def _attr_for_value(parent: ast.AST, target: ast.AST) -> ast.Attribute | None:
    attr = _WrapperAstProbe().as_attribute(parent)
    if attr is not None and attr.value is target:
        return attr
    return None


def _lookup_parent_call(
    parents: Mapping[ast.AST, ast.AST],
    target: ast.AST,
) -> ast.Call | None:
    parent = parents.get(target)
    return _call_for_func(parent, target) if parent is not None else None


def _lookup_parent_attr(
    parents: Mapping[ast.AST, ast.AST],
    target: ast.AST,
) -> ast.Attribute | None:
    parent = parents.get(target)
    return _attr_for_value(parent, target) if parent is not None else None


def _dataclass_kw_only_default(cls_node: ast.ClassDef) -> bool:
    probe = _WrapperAstProbe()
    for dec in cls_node.decorator_list:
        if not _is_dataclass_decorator(dec):
            continue
        call = probe.as_call(dec)
        if call is None:
            continue
        for kw in CallKeywords.of(call.keywords).named:
            if kw.name == _KwOnlyFieldKeyword.family_name and probe.constant_bool(kw.value) is True:
                return True
    return False


def _class_is_dataclass(cls_node: ast.ClassDef) -> bool:
    return any(_is_dataclass_decorator(dec) for dec in cls_node.decorator_list)


def _class_has_frozen_or_slots(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        if _is_dataclass_decorator(dec) and _dataclass_restricts_instance_writes(dec):
            return True
    return _SLOTS_ATTR_NAME in _declared_member_names(cls_node)


def _class_has_post_init(cls_node: ast.ClassDef) -> bool:
    probe = _WrapperAstProbe()
    for stmt in cls_node.body:
        fn = probe.as_function(stmt)
        if fn is not None and fn.name == _POST_INIT_METHOD_NAME:
            return True
    return False


def _is_name_mangled(name: str) -> bool:
    return name.startswith("__") and not name.endswith("__")


@dataclass(frozen=True)
class _WrapperFieldSpec:
    """One field or constructor parameter declared by a wrapper class."""

    name: str
    annotation_text: str
    default_expr: ast.expr | None = None
    default_factory_expr: ast.expr | None = None
    kw_only: bool = False
    init_param: bool = True

    def bind_default(
        self,
        wrapper_source_lines: Sequence[str],
        wrapper_name: str,
    ) -> _BoundFieldValue:
        if self.default_factory_expr is not None:
            factory_src = _node_source_text(wrapper_source_lines, self.default_factory_expr)
            return _BoundFieldValue(
                spec=self,
                expr=None,
                expr_text=f"{factory_src}()",
                from_factory=True,
            )
        if self.default_expr is not None:
            default_src = _node_source_text(wrapper_source_lines, self.default_expr)
            return _BoundFieldValue(spec=self, expr=self.default_expr, expr_text=default_src)
        raise NeedsInput(
            f"`{wrapper_name}(...)` is missing required field `{self.name}`.",
            NeededInput.PROOF,
        )


@dataclass(frozen=True)
class _BoundFieldValue:
    """One wrapper field paired with the argument expression supplied at one call site."""

    spec: _WrapperFieldSpec
    expr: ast.expr | None
    expr_text: str
    from_factory: bool = False

    def owner_passthrough_target(self) -> str | None:
        return _owner_passthrough_target(self.expr) if self.expr is not None else None

    def can_inline_direct(self, local_info: _LocalBindingCollector) -> bool:
        if self.from_factory or self.expr is None:
            return False
        probe = _WrapperAstProbe()
        if probe.is_constant(self.expr):
            return True
        name_id = probe.name_id(self.expr)
        if not name_id:
            return False
        return (
            local_info.written_names.get(name_id, 0) <= 1
            and name_id not in local_info.nonlocal_or_global
        )


@dataclass
class _FieldCallAccumulator:
    """Mutable accumulator for `dataclasses.field(...)` keyword options."""

    name: str
    default_expr: ast.expr | None = None
    default_factory_expr: ast.expr | None = None
    kw_only: bool = False
    init_param: bool = True


def _apply_field_default(acc: _FieldCallAccumulator, value: ast.expr) -> None:
    acc.default_expr = value


def _apply_field_default_factory(acc: _FieldCallAccumulator, value: ast.expr) -> None:
    acc.default_factory_expr = value


def _apply_field_kw_only(acc: _FieldCallAccumulator, value: ast.expr) -> None:
    flag = _WrapperAstProbe().constant_bool(value)
    if flag is None:
        raise NeedsInput(
            f"dataclass field `{acc.name}` has non-constant `{_KwOnlyFieldKeyword.family_name}`.",
            NeededInput.PROOF,
        )
    acc.kw_only = flag


def _apply_field_init(acc: _FieldCallAccumulator, value: ast.expr) -> None:
    flag = _WrapperAstProbe().constant_bool(value)
    if flag is None:
        raise NeedsInput(
            f"dataclass field `{acc.name}` has non-constant `{_InitFieldKeyword.family_name}`.",
            NeededInput.PROOF,
        )
    acc.init_param = flag


_FIELD_CALL_KEYWORD_HANDLERS: Mapping[str, Callable[[_FieldCallAccumulator, ast.expr], None]] = {
    _DefaultFieldKeyword.family_name: _apply_field_default,
    _DefaultFactoryFieldKeyword.family_name: _apply_field_default_factory,
    _KwOnlyFieldKeyword.family_name: _apply_field_kw_only,
    _InitFieldKeyword.family_name: _apply_field_init,
}


def _parse_field_call(
    call: ast.Call,
    *,
    name: str,
    annotation_text: str,
    default_kw_only: bool,
) -> _WrapperFieldSpec:
    if call.args:
        raise NeedsInput(
            f"dataclass field `{name}` uses positional arguments to `field(...)`.",
            NeededInput.PROOF,
        )
    kw_split = CallKeywords.of(call.keywords)
    if kw_split.splats:
        raise NeedsInput(
            f"dataclass field `{name}` uses `**kwargs` in `field(...)`.",
            NeededInput.PROOF,
        )
    acc = _FieldCallAccumulator(name=name, kw_only=default_kw_only)
    for kw in kw_split.named:
        if kw.name not in _SUPPORTED_FIELD_CALL_KEYWORDS:
            raise NeedsInput(
                f"dataclass field `{name}` uses unsupported `field(...)` keyword `{kw.name}`.",
                NeededInput.PROOF,
            )
        handler = _FIELD_CALL_KEYWORD_HANDLERS.get(kw.name)
        if handler is not None:
            handler(acc, kw.value)
    return _WrapperFieldSpec(
        name=name,
        annotation_text=annotation_text,
        default_expr=acc.default_expr,
        default_factory_expr=acc.default_factory_expr,
        kw_only=acc.kw_only,
        init_param=acc.init_param,
    )


def _extract_dataclass_fields(
    cls_node: ast.ClassDef,
    source_lines: Sequence[str],
) -> tuple[_WrapperFieldSpec, ...]:
    kw_only_mode = _dataclass_kw_only_default(cls_node)
    probe = _WrapperAstProbe()
    fields: list[_WrapperFieldSpec] = []
    for stmt in cls_node.body:
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is None:
            continue
        fname = probe.name_id(ann_stmt.target)
        if not fname:
            continue
        ann = ann_stmt.annotation
        if _is_kw_only_sentinel(ann):
            kw_only_mode = True
            continue
        if _is_classvar_annotation(ann):
            continue
        if _is_initvar_annotation(ann):
            raise NeedsInput(
                f"`{cls_node.name}` declares `InitVar` field `{fname}`.",
                NeededInput.PROOF,
            )
        ann_text = _node_source_text(source_lines, ann)
        vals = optional_values(ann_stmt)
        val = vals[0] if vals else None
        fcall = probe.as_call(val) if val is not None else None
        if fcall is not None and _decorator_simple_name(fcall.func) == dataclass_field.__name__:
            fields.append(
                _parse_field_call(
                    fcall,
                    name=fname,
                    annotation_text=ann_text,
                    default_kw_only=kw_only_mode,
                )
            )
        else:
            fields.append(
                _WrapperFieldSpec(
                    name=fname,
                    annotation_text=ann_text,
                    default_expr=val,
                    kw_only=kw_only_mode,
                )
            )
    return tuple(fields)


def _bind_dataclass_call(
    fields: Sequence[_WrapperFieldSpec],
    call: ast.Call,
    caller_source_lines: Sequence[str],
    wrapper_source_lines: Sequence[str],
    wrapper_name: str,
) -> tuple[_BoundFieldValue, ...]:
    probe = _WrapperAstProbe()
    for arg in call.args:
        if probe.is_starred(arg):
            raise NeedsInput(
                f"`{wrapper_name}(...)` uses `*args` unpacking at line {call.lineno}.",
                NeededInput.PROOF,
            )
    kw_split = CallKeywords.of(call.keywords)
    if kw_split.splats:
        raise NeedsInput(
            f"`{wrapper_name}(...)` uses `**kwargs` unpacking at line {call.lineno}.",
            NeededInput.PROOF,
        )
    init_fields = [f for f in fields if f.init_param]
    pos_fields = [f for f in init_fields if not f.kw_only]
    if len(call.args) > len(pos_fields):
        raise NeedsInput(
            f"`{wrapper_name}(...)` passes more positional arguments than dataclass fields.",
            NeededInput.PROOF,
        )
    bound_exprs: dict[str, tuple[ast.expr, str]] = {}
    for field_spec, arg in zip(pos_fields, call.args):
        bound_exprs[field_spec.name] = (arg, _node_source_text(caller_source_lines, arg))
    init_by_name = {f.name: f for f in init_fields}
    for kw in kw_split.named:
        if kw.name not in init_by_name or kw.name in bound_exprs:
            raise NeedsInput(
                f"`{wrapper_name}(...)` keyword `{kw.name}` does not match dataclass fields.",
                NeededInput.PROOF,
            )
        bound_exprs[kw.name] = (kw.value, _node_source_text(caller_source_lines, kw.value))
    result: list[_BoundFieldValue] = []
    for fspec in fields:
        if fspec.name in bound_exprs:
            expr, expr_text = bound_exprs[fspec.name]
            result.append(_BoundFieldValue(spec=fspec, expr=expr, expr_text=expr_text))
        else:
            result.append(fspec.bind_default(wrapper_source_lines, wrapper_name))
    return tuple(result)


def _bind_init_call(
    init_fn: ast.FunctionDef,
    call: ast.Call,
    caller_source_lines: Sequence[str],
    wrapper_source_lines: Sequence[str],
    wrapper_name: str,
) -> tuple[str, dict[str, tuple[ast.expr, str, str]]]:
    """Return `(self_name, {param_name: (expr, expr_text, annotation_text)})` for `__init__`."""
    args = init_fn.args
    if variadic_parameters(args):
        raise NeedsInput(
            f"`{wrapper_name}.__init__` uses `*args`/`**kwargs`.",
            NeededInput.PROOF,
        )
    all_pos = [*args.posonlyargs, *args.args]
    if not all_pos:
        raise NeedsInput(f"`{wrapper_name}.__init__` lacks a `self` parameter.", NeededInput.PROOF)
    self_name = all_pos[0].arg
    params_pos = all_pos[1:]
    posonly_names = {a.arg for a in args.posonlyargs[1:]}
    probe = _WrapperAstProbe()
    for arg in call.args:
        if probe.is_starred(arg):
            raise NeedsInput(
                f"`{wrapper_name}(...)` uses `*args` unpacking at line {call.lineno}.",
                NeededInput.PROOF,
            )
    kw_split = CallKeywords.of(call.keywords)
    if kw_split.splats:
        raise NeedsInput(
            f"`{wrapper_name}(...)` uses `**kwargs` unpacking at line {call.lineno}.",
            NeededInput.PROOF,
        )
    if len(call.args) > len(params_pos):
        raise NeedsInput(
            f"`{wrapper_name}(...)` passes more positional args than `__init__` accepts.",
            NeededInput.PROOF,
        )
    pos_defaults: dict[str, ast.expr] = {}
    if args.defaults:
        for param, default_expr in zip(params_pos[-len(args.defaults) :], args.defaults):
            pos_defaults[param.arg] = default_expr
    kw_defaults: dict[str, ast.expr] = {}
    for param, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        if kw_def is not None:
            kw_defaults[param.arg] = kw_def
    all_params = [*params_pos, *args.kwonlyargs]
    ann_by_param: dict[str, str] = {}
    for p in all_params:
        p_anns = declared_annotations(p)
        ann_by_param[p.arg] = _node_source_text(wrapper_source_lines, p_anns[0]) if p_anns else ""
    bound: dict[str, tuple[ast.expr, str, str]] = {}
    for param, call_arg in zip(params_pos, call.args):
        bound[param.arg] = (
            call_arg,
            _node_source_text(caller_source_lines, call_arg),
            ann_by_param[param.arg],
        )
    kw_allowed = {p.arg for p in all_params if p.arg not in posonly_names}
    for kw in kw_split.named:
        if kw.name not in kw_allowed or kw.name in bound:
            raise NeedsInput(
                f"`{wrapper_name}(...)` keyword `{kw.name}` does not match `__init__` parameters.",
                NeededInput.PROOF,
            )
        bound[kw.name] = (
            kw.value,
            _node_source_text(caller_source_lines, kw.value),
            ann_by_param[kw.name],
        )
    for param in all_params:
        if param.arg in bound:
            continue
        default_node = pos_defaults.get(param.arg) or kw_defaults.get(param.arg)
        if default_node is None:
            raise NeedsInput(
                f"`{wrapper_name}(...)` is missing required `__init__` argument `{param.arg}`.",
                NeededInput.PROOF,
            )
        bound[param.arg] = (
            default_node,
            _node_source_text(wrapper_source_lines, default_node),
            ann_by_param[param.arg],
        )
    return self_name, bound


_MUTATING_CONTAINER_METHODS: frozenset[str] = frozenset(
    {
        "add",
        "append",
        "appendleft",
        "clear",
        "difference_update",
        "discard",
        "extend",
        "extendleft",
        "insert",
        "intersection_update",
        "pop",
        "popitem",
        "popleft",
        "remove",
        "reverse",
        "rotate",
        "setdefault",
        "sort",
        "symmetric_difference_update",
        "update",
    }
)


def _root_self_attr_name(expr: ast.expr, self_name: str) -> str | None:
    """Return `<attr>` if `expr` is a chained attribute/subscript rooted at `<self_name>.<attr>`."""

    probe = _WrapperAstProbe()
    cur: ast.expr = expr
    while True:
        attr = probe.as_attribute(cur)
        if attr is not None:
            if probe.name_id(attr.value) == self_name:
                return attr.attr
            cur = attr.value
            continue
        sub_val = probe.subscript_value(cur)
        if sub_val is not None:
            cur = sub_val
            continue
        return None


def _expr_contains_call(expr: ast.expr) -> bool:
    probe = _WrapperAstProbe()
    return any(probe.as_call(node) is not None for node in ast.walk(expr))


def _lifted_insertion_line_before_top_level_exec(
    caller_mod: ast.Module,
    caller_edit_end_line: int,
) -> int | None:
    """Return the 1-based start line of the first top-level runtime-executable statement
    or script guard that must follow lifted definitions, or `None` if appending at EOF is safe.
    """

    probe = _WrapperAstProbe()
    caller_top_end_line = caller_edit_end_line
    caller_top_start_line: int | None = None
    caller_top_is_exec = False
    for stmt in caller_mod.body:
        s_ln = statement_start_line(stmt)
        e_ln = _node_end_line(stmt)
        if s_ln <= caller_edit_end_line <= e_ln:
            caller_top_start_line = s_ln
            caller_top_end_line = e_ln
            caller_top_is_exec = is_script_guard(stmt) or probe.is_runtime_executable_stmt(stmt)
            break
    for stmt in caller_mod.body:
        s_ln = statement_start_line(stmt)
        if is_script_guard(stmt):
            return s_ln
        if caller_top_is_exec and caller_top_start_line is not None and s_ln == caller_top_start_line:
            return s_ln
        if s_ln <= caller_top_end_line:
            continue
        if probe.is_runtime_executable_stmt(stmt):
            return s_ln
    return None


def _is_dataclass_default_factory_field(value: ast.expr) -> bool:
    probe = _WrapperAstProbe()
    call = probe.as_call(value)
    if call is None:
        return False
    if probe.decorator_simple_name(call.func) != dataclasses.field.__name__:
        return False
    return "default_factory" in CallKeywords.of(call.keywords).by_name


class _WrapperBodyInspector(ast.NodeVisitor):
    """Inspect a wrapper class body for self-attr writes, super() calls, mangled names, and self-construction."""

    def __init__(self, wrapper_name: str) -> None:
        self.wrapper_name = wrapper_name
        self.has_super = False
        self.has_mangled = False
        self.has_class_introspection = False
        self.self_constructs = False
        self.init_self_writes: set[str] = set()
        self.method_self_writes: set[str] = set()
        self.mutable_default_factory_fields: set[str] = set()
        self.all_self_attrs: set[str] = set()
        self._in_init = False
        self._self_name = "self"
        self._cls_name = ""

    def has_blocking_body_constructs(self) -> bool:
        return (
            self.has_super
            or self.has_mangled
            or self.has_class_introspection
            or self.self_constructs
        )

    def inspect_class(self, cls_node: ast.ClassDef) -> None:
        probe = _WrapperAstProbe()
        for stmt in cls_node.body:
            fn = probe.as_function(stmt)
            if fn is not None:
                if _is_name_mangled(fn.name):
                    self.has_mangled = True
                self._inspect_method(fn)
                continue
            ann = probe.as_ann_assign(stmt)
            if ann is not None:
                tname = probe.name_id(ann.target)
                if tname and _is_name_mangled(tname):
                    self.has_mangled = True
                if tname and ann.value:
                    if _is_dataclass_default_factory_field(ann.value):
                        self.mutable_default_factory_fields.add(tname)
                self.visit(stmt)
                continue
            assign = probe.as_assign(stmt)
            if assign is not None:
                for target in assign.targets:
                    tname = probe.name_id(target)
                    if tname and _is_name_mangled(tname):
                        self.has_mangled = True
                self.visit(stmt)
                continue
            self.visit(stmt)

    def _inspect_method(self, fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        decs = {_decorator_simple_name(d) for d in fn.decorator_list}
        prev_init = self._in_init
        prev_self = self._self_name
        prev_cls = self._cls_name
        self._in_init = fn.name in _INIT_LIFECYCLE_METHODS
        all_pos = [*fn.args.posonlyargs, *fn.args.args]
        if _STATIC_DECORATOR_NAME in decs:
            self._self_name = ""
            self._cls_name = ""
        elif _CLASSMETHOD_DECORATOR_NAME in decs:
            self._self_name = ""
            self._cls_name = all_pos[0].arg if all_pos else ""
        else:
            self._self_name = all_pos[0].arg if all_pos else ""
            self._cls_name = ""
        for stmt in fn.body:
            self.visit(stmt)
        self._in_init = prev_init
        self._self_name = prev_self
        self._cls_name = prev_cls

    def visit_Call(self, node: ast.Call) -> None:
        probe = _WrapperAstProbe()
        callee = probe.name_id(node.func)
        if callee == builtins.super.__name__:
            self.has_super = True
        elif callee == builtins.type.__name__:
            if self._self_name and len(node.args) == 1:
                if probe.name_id(node.args[0]) == self._self_name:
                    self.has_class_introspection = True
        elif callee == self.wrapper_name or (self._cls_name and callee == self._cls_name):
            self.self_constructs = True
        if self._in_non_init_method():
            func_attr = probe.as_attribute(node.func)
            if func_attr is not None and func_attr.attr in _MUTATING_CONTAINER_METHODS:
                self._record_chained_self_write(func_attr.value)
        self.generic_visit(node)

    def _in_non_init_method(self) -> bool:
        return bool(self._self_name) and not self._in_init

    def _record_chained_self_write(self, expr: ast.expr) -> None:
        root_attr = _root_self_attr_name(expr, self._self_name)
        if root_attr is not None:
            self.method_self_writes.add(root_attr)

    def has_ephemeral_blocking_state(self) -> bool:
        return bool(self.method_self_writes or self.mutable_default_factory_fields)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._in_non_init_method() and _WrapperAstProbe().is_write_ctx(node.ctx):
            self._record_chained_self_write(node.value)
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if _is_name_mangled(node.attr):
            self.has_mangled = True
        probe = _WrapperAstProbe()
        if self._self_name and probe.name_id(node.value) == self._self_name:
            if node.attr in ("__class__", "__dict__"):
                self.has_class_introspection = True
            self.all_self_attrs.add(node.attr)
            if probe.is_write_ctx(node.ctx):
                if self._in_init:
                    self.init_self_writes.add(node.attr)
                else:
                    self.method_self_writes.add(node.attr)
        elif self._in_non_init_method() and probe.is_write_ctx(node.ctx):
            self._record_chained_self_write(node.value)
        self.generic_visit(node)


class _ScopedNameRefCollector(ast.NodeVisitor):
    """Collect non-import references to `target_name` with enclosing class/function/parent."""

    def __init__(
        self,
        target_name: str,
        imported_aliases: frozenset[str],
        wrapper_node: ast.ClassDef | None,
    ) -> None:
        self.target_name = target_name
        self.imported_aliases = imported_aliases
        self.wrapper_node = wrapper_node
        self.occurrences: list[
            tuple[
                PositionedAstNode,
                ast.ClassDef | None,
                ast.FunctionDef | ast.AsyncFunctionDef | None,
                ast.AST | None,
            ]
        ] = []
        self._class_stack: list[ast.ClassDef] = []
        self._fn_stack: list[ast.FunctionDef | ast.AsyncFunctionDef] = []
        self._parent_stack: list[ast.AST] = []

    def _visit_with_parent(self, node: ast.AST) -> None:
        self._parent_stack.append(node)
        self.generic_visit(node)
        self._parent_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        del node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        del node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if self.wrapper_node is not None and node is self.wrapper_node:
            return
        self._class_stack.append(node)
        self._visit_with_parent(node)
        self._class_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._fn_stack.append(node)
        self._visit_with_parent(node)
        self._fn_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._fn_stack.append(node)
        self._visit_with_parent(node)
        self._fn_stack.pop()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.target_name:
            parent = self._parent_stack[-1] if self._parent_stack else None
            self.occurrences.append(
                (
                    node,
                    self._class_stack[-1] if self._class_stack else None,
                    self._fn_stack[-1] if self._fn_stack else None,
                    parent,
                )
            )

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.attr == self.target_name:
            alias = _WrapperAstProbe().name_id(node.value)
            if alias and alias in self.imported_aliases:
                parent = self._parent_stack[-1] if self._parent_stack else None
                self.occurrences.append(
                    (
                        node,
                        self._class_stack[-1] if self._class_stack else None,
                        self._fn_stack[-1] if self._fn_stack else None,
                        parent,
                    )
                )
                return
        self._visit_with_parent(node)

    def generic_visit(self, node: ast.AST) -> None:
        self._parent_stack.append(node)
        super().generic_visit(node)
        self._parent_stack.pop()


def _module_declares_all_export(tree: ast.Module, symbol_name: str) -> bool:
    probe = _WrapperAstProbe()
    for stmt in tree.body:
        pair = _single_var_assign(stmt)
        if pair is None or pair[0] != "__all__":
            continue
        for elt in probe.sequence_elts(pair[1]):
            if _string_constant(elt) == symbol_name:
                return True
    return False


def _module_aliases_for_target(
    tree: ast.Module,
    module_name: str,
    target_module_name: str,
    target_simple_name: str,
) -> tuple[bool, frozenset[str], bool]:
    """Return `(imports_by_unaliased_name, imported_module_aliases, imports_any_form)`."""
    bindings = _TopLevelBindingsCollector(module_name)
    bindings.collect_module(tree)
    probe = _WrapperAstProbe()
    imports_by_name = False
    imports_any = False
    aliases: set[str] = set()
    for imp in bindings.import_nodes:
        imp_from = probe.as_import_from(imp)
        if imp_from is not None:
            resolved = bindings._resolve_import_from_module(imp_from)
            if resolved == target_module_name or resolved.endswith(f".{target_module_name}"):
                for alias in imp_from.names:
                    if alias.name == target_simple_name:
                        imports_any = True
                        if not alias_names(alias):
                            imports_by_name = True
            elif target_module_name.startswith(f"{resolved}."):
                tail = target_module_name[len(resolved) + 1 :]
                for alias in imp_from.names:
                    if alias.name == tail:
                        explicit = alias_names(alias)
                        aliases.add(explicit[0] if explicit else alias.name)
            continue
        imp_node = _NamespaceAstProbe().as_import(imp)
        if imp_node is not None:
            for alias in imp_node.names:
                if alias.name == target_module_name or alias.name.endswith(f".{target_module_name}"):
                    explicit = alias_names(alias)
                    aliases.add(explicit[0] if explicit else alias.name.split(".")[0])
    return imports_by_name, frozenset(aliases), imports_any


def _node_is_inside(child: ast.AST, ancestor: ast.AST) -> bool:
    return any(n is child for n in ast.walk(ancestor))


def _statement_enclosing_node(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    target_node: ast.AST,
) -> ast.stmt | None:
    """Return the innermost non-function statement inside `fn_node` containing `target_node`."""
    probe = _WrapperAstProbe()
    best: ast.stmt | None = None

    def _scan_stmts(stmts: Sequence[ast.stmt]) -> None:
        nonlocal best
        for st in stmts:
            if not _node_is_inside(target_node, st):
                continue
            if not probe.is_function(st):
                if best is None or st.lineno >= best.lineno:
                    best = st
            for sub_block in probe.stmt_blocks(st):
                _scan_stmts(sub_block)

    _scan_stmts(fn_node.body)
    return best


def _find_parent_map(root: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(root):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


class _LocalBindingCollector(ast.NodeVisitor):
    """Collect parameter names, local writes, and nonlocal/global declarations inside a function."""

    def __init__(self, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.param_names: set[str] = {
            a.arg
            for a in (
                *fn_node.args.posonlyargs,
                *fn_node.args.args,
                *fn_node.args.kwonlyargs,
                *variadic_parameters(fn_node.args),
            )
        }
        self.written_names: dict[str, int] = {}
        self.nonlocal_or_global: set[str] = set()
        self.all_names: set[str] = set(self.param_names)
        for stmt in fn_node.body:
            self.visit(stmt)

    def is_unsafe_single_binding(self, var_name: str) -> bool:
        return (
            var_name in self.param_names
            or var_name in self.nonlocal_or_global
            or self.written_names.get(var_name, 0) != 1
        )

    def _record_write(self, name: str) -> None:
        self.written_names[name] = self.written_names.get(name, 0) + 1
        self.all_names.add(name)

    def visit_Name(self, node: ast.Name) -> None:
        self.all_names.add(node.id)
        if _WrapperAstProbe().is_write_ctx(node.ctx):
            self._record_write(node.id)

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        self.nonlocal_or_global.update(node.names)

    def visit_Global(self, node: ast.Global) -> None:
        self.nonlocal_or_global.update(node.names)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._record_write(node.name)
        for stmt in node.body:
            self.visit(stmt)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._record_write(node.name)
        for stmt in node.body:
            self.visit(stmt)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._record_write(node.name)


class _ReceiverUsageCollector(ast.NodeVisitor):
    """Verify every occurrence of `receiver_name` (`self`/`cls`) in a Mode 2 method is `recv.<member>`."""

    def __init__(self, receiver_name: str) -> None:
        self.receiver_name = receiver_name
        self.parents: dict[ast.AST, ast.AST] = {}
        self.attr_nodes: list[ast.Attribute] = []
        self.bare_escape = False

    def analyze(self, fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.parents = _find_parent_map(fn_node)
        for stmt in fn_node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        nested_params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if self.receiver_name in nested_params:
            return
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        nested_params = {a.arg for a in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs)}
        if self.receiver_name in nested_params:
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self.receiver_name:
            return
        attr_node = _lookup_parent_attr(self.parents, node)
        if attr_node is not None:
            self.attr_nodes.append(attr_node)
        else:
            self.bare_escape = True


class _InitBodyValidator(ast.NodeVisitor):
    """Validate an `__init__` or `__post_init__` body for safe inlining into an owner method."""

    def __init__(self) -> None:
        self.has_return = False
        self.has_nonlocal_or_global = False
        self.local_writes: set[str] = set()

    def visit_Return(self, node: ast.Return) -> None:
        del node
        self.has_return = True

    def visit_Nonlocal(self, node: ast.Nonlocal) -> None:
        del node
        self.has_nonlocal_or_global = True

    def visit_Global(self, node: ast.Global) -> None:
        del node
        self.has_nonlocal_or_global = True

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.local_writes.add(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.local_writes.add(node.name)

    def visit_Name(self, node: ast.Name) -> None:
        if _WrapperAstProbe().is_write_ctx(node.ctx):
            self.local_writes.add(node.id)


_OBJECT_MEMBER_NAMES: frozenset[str] = frozenset(dir(object))


def _owner_family_attrs_and_members(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
) -> tuple[frozenset[str], frozenset[str], tuple[str, ...]]:
    """Return `(taken_member_names, taken_instance_attr_names, unresolved_external_bases)` across `owner`'s full MRO and subclasses."""
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    taken_members: set[str] = set(_OBJECT_MEMBER_NAMES)
    taken_attrs: set[str] = set()
    unresolved_bases: list[str] = []
    seen_unresolved: set[str] = set()

    def _record_unresolved(label: str) -> None:
        if not label or label in seen_unresolved:
            return
        if label in _KNOWN_EMPTY_EXTERNAL_SYMBOLS:
            return
        if label.rsplit(".", 1)[-1] in _KNOWN_EMPTY_BASE_NAMES:
            return
        seen_unresolved.add(label)
        unresolved_bases.append(label)

    family_symbols = (owner.symbol, *index.descendant_symbols(owner.symbol))
    related_symbols = set(family_symbols)
    related_symbols.update(index.ancestor_symbols(owner.symbol))
    related_symbols.update(_ancestor_closure_for_symbols(snapshot, family_symbols))

    for sym in sorted(related_symbols):
        cls_info = index.classes_by_symbol.get(sym)
        if cls_info is not None:
            taken_members.update(cls_info.direct_declared_member_names)
            taken_attrs.update(cls_info.direct_declared_member_names)
            try:
                rel_cls = OverlapClass.for_symbol(snapshot, sym)
            except NeedsInput:
                continue
            taken_members.update(_declared_member_names(rel_cls.node))
            inspector = _WrapperBodyInspector(rel_cls.facts.simple_name)
            inspector.inspect_class(rel_cls.node)
            taken_attrs.update(inspector.all_self_attrs)
            resolved_leaves = {
                b.rsplit(".", 1)[-1]
                for b in cls_info.resolved_base_symbols
                if b and (b in index.classes_by_symbol or verdicts.ancestor(b) is not None or b in _KNOWN_EMPTY_EXTERNAL_SYMBOLS)
            }
            ignored_leaves = _KNOWN_EMPTY_BASE_NAMES | resolved_leaves
            for base_expr in rel_cls.node.bases:
                leaf = _base_simple_name(base_expr)
                if leaf and leaf not in ignored_leaves:
                    _record_unresolved(leaf)
            continue

        if sym in _KNOWN_EMPTY_EXTERNAL_SYMBOLS:
            continue
        ext_facts = verdicts.ancestor(sym)
        if ext_facts is not None:
            ext_members = _class_declared_member_names_from_facts(ext_facts)
            taken_members.update(ext_members)
            taken_attrs.update(ext_members)
        else:
            _record_unresolved(sym)

    return frozenset(taken_members), frozenset(taken_attrs), tuple(unresolved_bases)


class _ExternalAttrScanner(ast.NodeVisitor):
    """Find first non-`self` access to `.<attr_name>` outside the owner class line ranges."""

    def __init__(self, attr_name: str, ranges: tuple[tuple[int, int], ...]) -> None:
        self.attr_name = attr_name
        self.ranges = ranges
        self.hit_line = 0

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if self.hit_line:
            return
        if node.attr == self.attr_name:
            in_owner_family = any(lo <= node.lineno <= hi for lo, hi in self.ranges)
            if not in_owner_family:
                is_private_self = (
                    self.attr_name.startswith("_")
                    and _WrapperAstProbe().name_id(node.value) == "self"
                )
                if not is_private_self:
                    self.hit_line = node.lineno
                    return
        self.generic_visit(node)


def _external_attribute_access_exists(
    snapshot: CodemodSourceSnapshot,
    attr_name: str,
    owner_family_file_class_ranges: Mapping[str, tuple[tuple[int, int], ...]],
) -> str:
    """Return `file:line` if any non-`self` access to `.<attr_name>` exists outside `owner`'s family."""
    for parsed in snapshot.parsed_modules:
        src = snapshot.sources_by_file_path.get(parsed.file_path, "")
        if f".{attr_name}" not in src:
            continue
        ranges = owner_family_file_class_ranges.get(parsed.file_path, ())
        scanner = _ExternalAttrScanner(attr_name, ranges)
        scanner.visit(parsed.module)
        if scanner.hit_line:
            return f"{parsed.file_path}:{scanner.hit_line}"
    return ""


class _OwnerSelfAttrUseCollector(ast.NodeVisitor):
    """Collect and validate every `self.<attr_name>` occurrence inside one owner/subclass."""

    def __init__(
        self,
        *,
        file_path: str,
        attr_name: str,
        is_owner: bool,
        ctor_stmt: ast.stmt,
        valid_wrapper_attrs: frozenset[str],
        parents: Mapping[ast.AST, ast.AST],
    ) -> None:
        self.file_path = file_path
        self.attr_name = attr_name
        self.is_owner = is_owner
        self.ctor_stmt = ctor_stmt
        self.valid_wrapper_attrs = valid_wrapper_attrs
        self.parents = parents
        self.rewrites: list[tuple[ast.Attribute, str]] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        probe = _WrapperAstProbe()
        if node.attr == self.attr_name and probe.name_id(node.value) == "self":
            if self.is_owner and _NamespaceAstProbe().is_store_ctx(node.ctx):
                if _node_is_inside(node, self.ctor_stmt):
                    self.generic_visit(node)
                    return
            if probe.is_write_ctx(node.ctx):
                raise NeedsInput(
                    f"`self.{self.attr_name}` is reassigned or deleted at {self.file_path}:{node.lineno}.",
                    NeededInput.PROOF,
                )
            outer = _lookup_parent_attr(self.parents, node)
            if outer is None:
                raise NeedsInput(
                    f"`self.{self.attr_name}` escapes as a bare object reference at "
                    f"{self.file_path}:{node.lineno}.",
                    NeededInput.PROOF,
                )
            if outer.attr not in self.valid_wrapper_attrs:
                raise NeedsInput(
                    f"`self.{self.attr_name}.{outer.attr}` at {self.file_path}:{outer.lineno} "
                    "accesses an unknown wrapper attribute.",
                    NeededInput.PROOF,
                )
            self.rewrites.append((outer, outer.attr))
        self.generic_visit(node)


def _collect_owner_self_attr_uses(
    snapshot: CodemodSourceSnapshot,
    owner: OverlapClass,
    attr_name: str,
    ctor_stmt: ast.stmt,
    valid_wrapper_attrs: frozenset[str],
) -> dict[str, list[tuple[ast.Attribute, str]]]:
    """Verify every `self.<attr_name>` across `owner` + subclasses only reads/calls wrapper members."""
    index = snapshot.overlap_class_index
    family_syms = (owner.symbol, *index.descendant_symbols(owner.symbol))
    rewrites_by_file: dict[str, list[tuple[ast.Attribute, str]]] = {}
    for sym in family_syms:
        try:
            cls_obj = OverlapClass.for_symbol(snapshot, sym)
        except NeedsInput:
            continue
        parents = _find_parent_map(cls_obj.node)
        collector = _OwnerSelfAttrUseCollector(
            file_path=cls_obj.file_path,
            attr_name=attr_name,
            is_owner=(sym == owner.symbol),
            ctor_stmt=ctor_stmt,
            valid_wrapper_attrs=valid_wrapper_attrs,
            parents=parents,
        )
        collector.visit(cls_obj.node)
        if collector.rewrites:
            rewrites_by_file.setdefault(cls_obj.file_path, []).extend(collector.rewrites)
    return rewrites_by_file


@dataclass(frozen=True)
class _WrapperMemberCatalog:
    """Categorized members declared directly on a wrapper class."""

    methods: Mapping[str, ast.FunctionDef | ast.AsyncFunctionDef]
    property_names: frozenset[str]
    static_names: frozenset[str]
    classmethod_names: frozenset[str]
    classvar_names: frozenset[str]

    def is_callable_method(self, member_name: str) -> bool:
        return member_name in self.methods and member_name not in self.property_names


def _wrapper_member_catalog(cls_node: ast.ClassDef) -> _WrapperMemberCatalog:
    methods: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    props: set[str] = set()
    statics: set[str] = set()
    classmethods: set[str] = set()
    classvars: set[str] = set()
    is_dc = _class_is_dataclass(cls_node)
    probe = _WrapperAstProbe()
    for idx, stmt in enumerate(cls_node.body):
        if _is_docstring_or_pass(stmt, idx) or _is_empty_slots_stmt(stmt):
            continue
        fn = probe.as_function(stmt)
        if fn is not None:
            fn_name = fn.name
            if fn_name in _FORBIDDEN_WRAPPER_DUNDERS:
                raise NeedsInput(
                    f"`{cls_node.name}` defines special method `{fn_name}`; refusing automatic wrapper collapse.",
                    NeededInput.PROOF,
                )
            if fn_name in _INIT_LIFECYCLE_METHODS:
                continue
            dec_set = {_decorator_simple_name(d) for d in fn.decorator_list}
            methods[fn_name] = fn
            if _PROPERTY_DECORATOR_NAME in dec_set:
                props.add(fn_name)
            if _STATIC_DECORATOR_NAME in dec_set:
                statics.add(fn_name)
            if _CLASSMETHOD_DECORATOR_NAME in dec_set:
                classmethods.add(fn_name)
            continue
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is not None:
            target_name = probe.name_id(ann_stmt.target)
            if not target_name or _is_kw_only_sentinel(ann_stmt.annotation):
                continue
            if _is_classvar_annotation(ann_stmt.annotation) or (not is_dc and bool(optional_values(ann_stmt))):
                classvars.add(target_name)
            continue
        assign_stmt = probe.as_assign(stmt)
        if assign_stmt is not None and len(assign_stmt.targets) == 1:
            target_name = probe.name_id(assign_stmt.targets[0])
            if target_name and target_name != _SLOTS_ATTR_NAME:
                classvars.add(target_name)
    return _WrapperMemberCatalog(
        methods=methods,
        property_names=frozenset(props),
        static_names=frozenset(statics),
        classmethod_names=frozenset(classmethods),
        classvar_names=frozenset(classvars),
    )


class _WrapperCollapsePlan(ABC):
    """Proved collapse strategy for one single-caller wrapper class."""

    wrapper: OverlapClass

    def build_edits(
        self,
        snapshot: CodemodSourceSnapshot,
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """Compile all source span edits for this proved single-caller wrapper collapse."""
        wrapper_lines = snapshot.sources_by_file_path[self.wrapper.file_path].splitlines(keepends=True)
        return self._build_edits_with_wrapper_lines(snapshot, wrapper_lines, rationale)

    @abstractmethod
    def _build_edits_with_wrapper_lines(
        self,
        snapshot: CodemodSourceSnapshot,
        wrapper_lines: list[str],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        """Compile strategy-specific source edits using the loaded wrapper source lines."""


@dataclass(frozen=True)
class _OwnerDelegateCollapsePlan(_WrapperCollapsePlan):
    """Mode 1: fold `self.<attr> = Wrapper(...)` directly onto its sole owning class."""

    wrapper: OverlapClass
    owner: OverlapClass
    attr_name: str
    ctor_stmt: ast.stmt
    ctor_call: ast.Call
    caller_fn: ast.FunctionDef | ast.AsyncFunctionDef
    owner_passthrough_map: Mapping[str, str]
    init_replacement_lines: tuple[str, ...]
    member_rename_map: Mapping[str, str]
    owner_attr_rewrites: Mapping[str, tuple[tuple[ast.Attribute, str], ...]]
    folded_stmts: tuple[ast.stmt, ...]

    def _build_edits_with_wrapper_lines(
        self,
        snapshot: CodemodSourceSnapshot,
        wrapper_lines: list[str],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        owner_source = snapshot.sources_by_file_path[self.owner.file_path]
        owner_body_indent = " " * (self.owner.node.col_offset + 4)

        folded_rendered: list[str] = []
        wrapper_simple = self.wrapper.facts.simple_name
        owner_simple = self.owner.facts.simple_name
        for stmt in self.folded_stmts:
            start_ln = statement_start_line(stmt)
            end_ln = _node_end_line(stmt)
            stmt_lines = wrapper_lines[start_ln - 1 : end_ln]
            reps = _collect_owner_folded_stmt_replacements(
                stmt,
                wrapper_simple=wrapper_simple,
                owner_simple=owner_simple,
                owner_passthrough_map=self.owner_passthrough_map,
                member_rename_map=self.member_rename_map,
            )
            rewritten_stmt = _apply_span_replacements_to_block(stmt_lines, start_ln, reps)
            reindented = reindent_source_lines(rewritten_stmt, owner_body_indent)
            if folded_rendered:
                folded_rendered.append("\n")
            folded_rendered.extend(reindented)

        edits: list[NominalSourceEdit] = []
        ctor_start = statement_start_line(self.ctor_stmt)
        ctor_end = _node_end_line(self.ctor_stmt)
        owner_updated_lines: dict[int, str] = {}

        for file_path, attr_nodes in self.owner_attr_rewrites.items():
            file_lines = snapshot.sources_by_file_path[file_path].splitlines(keepends=True)
            by_line: dict[int, list[_SpanReplacement]] = {}
            for outer_node, member_name in attr_nodes:
                if member_name in self.owner_passthrough_map:
                    replacement_expr = self.owner_passthrough_map[member_name]
                else:
                    mapped = self.member_rename_map.get(member_name, member_name)
                    replacement_expr = f"self.{mapped}"
                rep = _SpanReplacement.for_node(outer_node, replacement_expr)
                if outer_node.lineno != _node_end_line(outer_node):
                    raise NeedsInput(
                        f"multiline attribute chain `self.{self.attr_name}.{member_name}` at "
                        f"{file_path}:{outer_node.lineno}.",
                        NeededInput.OPERATION,
                    )
                by_line.setdefault(outer_node.lineno, []).append(rep)
            for lineno, line_reps in sorted(by_line.items()):
                if file_path == self.owner.file_path and ctor_start <= lineno <= ctor_end:
                    raise NeedsInput(
                        f"`self.{self.attr_name}` is both initialized and accessed on line {lineno}.",
                        NeededInput.PROOF,
                    )
                updated = _apply_span_replacements_to_block([file_lines[lineno - 1]], lineno, line_reps)[0]
                if file_path == self.owner.file_path:
                    owner_updated_lines[lineno] = updated
                else:
                    edits.append(
                        SourceSpanEdit.from_replacement_lines(
                            file_path=file_path,
                            start_line=lineno,
                            end_line=lineno,
                            replacement_lines=(updated,),
                            rationale=rationale,
                        )
                    )

        replacement_for_ctor = self.init_replacement_lines
        if not replacement_for_ctor and _removing_stmt_empties_block(self.caller_fn, self.ctor_stmt):
            stmt_indent = " " * self.ctor_stmt.col_offset
            replacement_for_ctor = (f"{stmt_indent}pass\n",)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=self.owner.file_path,
                start_line=ctor_start,
                end_line=ctor_end,
                replacement_lines=replacement_for_ctor,
                rationale=rationale,
            )
        )

        if ctor_end == _node_end_line(self.owner.node):
            edits.pop()
            merged_tail = (*replacement_for_ctor, "\n", *folded_rendered) if folded_rendered else replacement_for_ctor
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.owner.file_path,
                    start_line=ctor_start,
                    end_line=ctor_end,
                    replacement_lines=merged_tail,
                    rationale=rationale,
                )
            )
        else:
            _append_folded_member_edits(
                edits,
                self.owner,
                owner_source,
                [],
                folded_rendered,
                rationale,
                owner_updated_lines=owner_updated_lines,
            )

        for lineno, updated in sorted(owner_updated_lines.items()):
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.owner.file_path,
                    start_line=lineno,
                    end_line=lineno,
                    replacement_lines=(updated,),
                    rationale=rationale,
                )
            )

        del_start, del_end = _class_line_bounds(self.wrapper.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=self.wrapper.file_path,
                start_line=del_start,
                end_line=del_end,
                replacement_lines=(),
                rationale=rationale,
            )
        )

        if self.owner.file_path != self.wrapper.file_path:
            parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
            wrapper_parsed = parsed_by_path[self.wrapper.file_path]
            owner_parsed = parsed_by_path[self.owner.file_path]
            owner_mod = _CollapseAstProbe().as_module(owner_parsed.module)
            if owner_mod is not None:
                wrapper_bindings = _TopLevelBindingsCollector(wrapper_parsed.module_name)
                wrapper_bindings.collect_module(wrapper_parsed.module)
                owner_bindings = _TopLevelBindingsCollector(owner_parsed.module_name)
                owner_bindings.collect_module(owner_parsed.module)
                imports_to_add = _collect_cross_file_imports(
                    mixin_node=self.wrapper.node,
                    mixin_module_name=wrapper_parsed.module_name,
                    mixin_bindings=wrapper_bindings,
                    owner_module_name=owner_parsed.module_name,
                    owner_bindings=owner_bindings,
                    mixin_name=wrapper_simple,
                    owner_name=owner_simple,
                    include_decorators=False,
                )
                _apply_cross_file_import_edits(
                    edits=edits,
                    mixin_module_name=wrapper_parsed.module_name,
                    owner_file_path=self.owner.file_path,
                    owner_source=owner_source,
                    owner_mod=owner_mod,
                    owner_bindings=owner_bindings,
                    mixin_name=wrapper_simple,
                    imports_to_add=imports_to_add,
                    rationale=rationale,
                )
        return tuple(edits)


def _removing_stmt_empties_block(
    parent_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    target_stmt: ast.stmt,
) -> bool:
    probe = _WrapperAstProbe()
    for node in ast.walk(parent_fn):
        for stmts in probe.stmt_blocks(node):
            if target_stmt in stmts:
                return len(stmts) == 1
    return False


class _OwnerFoldedStmtRewriter(ast.NodeVisitor):
    """Collect `self.<attr>` and `Wrapper.<attr>` span replacements inside one folded statement."""

    def __init__(
        self,
        *,
        wrapper_simple: str,
        owner_simple: str,
        owner_passthrough_map: Mapping[str, str],
        member_rename_map: Mapping[str, str],
    ) -> None:
        self.wrapper_simple = wrapper_simple
        self.owner_simple = owner_simple
        self.owner_passthrough_map = owner_passthrough_map
        self.member_rename_map = member_rename_map
        self.reps: list[_SpanReplacement] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base_id = _WrapperAstProbe().name_id(node.value)
        if base_id == "self":
            if node.attr in self.owner_passthrough_map:
                self.reps.append(_SpanReplacement.for_node(node, self.owner_passthrough_map[node.attr]))
                return
            if node.attr in self.member_rename_map and self.member_rename_map[node.attr] != node.attr:
                self.reps.append(_SpanReplacement.for_node(node, f"self.{self.member_rename_map[node.attr]}"))
                return
        elif base_id == self.wrapper_simple:
            mapped = self.member_rename_map.get(node.attr, node.attr)
            self.reps.append(_SpanReplacement.for_node(node, f"{self.owner_simple}.{mapped}"))
            return
        self.generic_visit(node)


def _renamed_member_name(name: str, member_rename_map: Mapping[str, str]) -> str:
    if not name:
        return ""
    mapped = member_rename_map.get(name, name)
    return mapped if mapped != name else ""


def _collect_owner_folded_stmt_replacements(
    stmt: ast.stmt,
    *,
    wrapper_simple: str,
    owner_simple: str,
    owner_passthrough_map: Mapping[str, str],
    member_rename_map: Mapping[str, str],
) -> list[_SpanReplacement]:
    reps: list[_SpanReplacement] = []
    probe = _WrapperAstProbe()
    fn = probe.as_function(stmt)
    if fn is not None:
        new_name = _renamed_member_name(fn.name, member_rename_map)
        if new_name:
            prefix_len = len("async def ") if probe.is_async_function(fn) else len("def ")
            name_start = fn.col_offset + prefix_len
            reps.append(
                _SpanReplacement(
                    start_line=fn.lineno,
                    start_col=name_start,
                    end_line=fn.lineno,
                    end_col=name_start + len(fn.name.encode("utf-8")),
                    text=new_name,
                )
            )
        for dec in fn.decorator_list:
            dec_attr = probe.as_attribute(dec)
            if dec_attr is not None:
                renamed_dec = _renamed_member_name(probe.name_id(dec_attr.value), member_rename_map)
                if renamed_dec:
                    reps.append(_SpanReplacement.for_node(dec_attr.value, renamed_dec))
    else:
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is not None:
            renamed_ann = _renamed_member_name(probe.name_id(ann_stmt.target), member_rename_map)
            if renamed_ann:
                reps.append(_SpanReplacement.for_node(ann_stmt.target, renamed_ann))
        else:
            assign_stmt = probe.as_assign(stmt)
            if assign_stmt is not None and len(assign_stmt.targets) == 1:
                renamed_assign = _renamed_member_name(
                    probe.name_id(assign_stmt.targets[0]), member_rename_map
                )
                if renamed_assign:
                    reps.append(_SpanReplacement.for_node(assign_stmt.targets[0], renamed_assign))
    rewriter = _OwnerFoldedStmtRewriter(
        wrapper_simple=wrapper_simple,
        owner_simple=owner_simple,
        owner_passthrough_map=owner_passthrough_map,
        member_rename_map=member_rename_map,
    )
    rewriter.visit(stmt)
    reps.extend(rewriter.reps)
    return reps


class _EphemeralUse(ABC):
    """One attribute/call use of an ephemeral wrapper instance or class."""

    attr_node: ast.Attribute
    member_name: str

    def build_replacement(
        self,
        *,
        caller_lines: Sequence[str],
        fn_name_map: Mapping[str, str],
        const_name_map: Mapping[str, str],
        needed_fields_by_method: Mapping[str, tuple[str, ...]],
        property_names: frozenset[str],
        caller_field_expr: Mapping[str, str],
    ) -> tuple[_SpanReplacement, str]:
        """Return `(span_replacement, referenced_top_level_symbol_or_empty)`."""
        if self.member_name in fn_name_map:
            fn_name = fn_name_map[self.member_name]
            lead = [caller_field_expr[f] for f in needed_fields_by_method[self.member_name]]
            if self.member_name in property_names:
                return _SpanReplacement.for_node(self.attr_node, f"{fn_name}({', '.join(lead)})"), fn_name
            return self._replace_callable_method(fn_name, lead, caller_lines), fn_name
        if self.member_name in const_name_map:
            cname = const_name_map[self.member_name]
            return _SpanReplacement.for_node(self.attr_node, cname), cname
        if self.member_name in caller_field_expr:
            return _SpanReplacement.for_node(self.attr_node, caller_field_expr[self.member_name]), ""
        raise NeedsInput(
            f"unrecognized wrapper member `{self.member_name}` at line {self.attr_node.lineno}.",
            NeededInput.PROOF,
        )

    @abstractmethod
    def _replace_callable_method(
        self,
        fn_name: str,
        lead: Sequence[str],
        caller_lines: Sequence[str],
    ) -> _SpanReplacement:
        """Build the call-site span replacement for a non-property method use."""


@dataclass(frozen=True)
class _EphemeralCallUse(_EphemeralUse):
    """Call use `recv.method(...)` or `Wrapper(...).method(...)`."""

    attr_node: ast.Attribute
    call_node: ast.Call
    member_name: str

    def _replace_callable_method(
        self,
        fn_name: str,
        lead: Sequence[str],
        caller_lines: Sequence[str],
    ) -> _SpanReplacement:
        return _build_call_prefix_replacement(fn_name, lead, self.attr_node, self.call_node, caller_lines)


@dataclass(frozen=True)
class _EphemeralAttrUse(_EphemeralUse):
    """Non-call attribute read `recv.prop`, `recv.field`, or `Wrapper.CONST`."""

    attr_node: ast.Attribute
    member_name: str

    def _replace_callable_method(
        self,
        fn_name: str,
        lead: Sequence[str],
        caller_lines: Sequence[str],
    ) -> _SpanReplacement:
        del fn_name, lead, caller_lines
        raise NeedsInput(
            f"bound method reference to `{self.member_name}` without call at line {self.attr_node.lineno}.",
            NeededInput.PROOF,
        )


def _make_ephemeral_use(
    attr_node: ast.Attribute,
    parents: Mapping[ast.AST, ast.AST],
    member_name: str,
) -> _EphemeralUse:
    call_node = _lookup_parent_call(parents, attr_node)
    if call_node is not None:
        return _EphemeralCallUse(attr_node=attr_node, call_node=call_node, member_name=member_name)
    return _EphemeralAttrUse(attr_node=attr_node, member_name=member_name)


@dataclass(frozen=True)
class _LocalVarEphemeralSite:
    """Local-variable form `w = Wrapper(...)` followed by `w.<member>` uses."""

    local_var_name: str
    ctor_stmt: ast.stmt
    var_attr_uses: tuple[_EphemeralUse, ...]
    temp_local_bindings: tuple[tuple[str, str, str], ...]
    caller_field_expr: Mapping[str, str]


@dataclass(frozen=True)
class _ChainedEphemeralSite:
    """Chained one-shot form `Wrapper(...).method(...)` or `Wrapper(...).prop`."""

    chained_use: _EphemeralUse
    caller_field_expr: Mapping[str, str]


def _render_lifted_classvar_stmt(
    const_stmt: ast.stmt,
    *,
    orig_const: str,
    new_const: str,
    wrapper_lines: Sequence[str],
) -> list[str]:
    """Lift a class-level constant to module scope, unwrapping any `ClassVar[...]` wrapper."""
    s_ln = statement_start_line(const_stmt)
    e_ln = _node_end_line(const_stmt)
    raw_slice = list(wrapper_lines[s_ln - 1 : e_ln])
    ann_stmt = _WrapperAstProbe().as_ann_assign(const_stmt)
    if ann_stmt is not None and _is_classvar_annotation(ann_stmt.annotation):
        inner_slice = _WrapperAstProbe().subscript_slice(ann_stmt.annotation)
        if inner_slice is not None:
            inner_text = _node_source_text(wrapper_lines, inner_slice)
            raw_slice = _apply_span_replacements_to_block(
                raw_slice,
                s_ln,
                (_SpanReplacement.for_node(ann_stmt.annotation, inner_text),),
            )
        else:
            drop_span = _SpanReplacement(
                start_line=_node_end_line(ann_stmt.target),
                start_col=_node_end_col(ann_stmt.target),
                end_line=_node_end_line(ann_stmt.annotation),
                end_col=_node_end_col(ann_stmt.annotation),
                text="",
            )
            raw_slice = _apply_span_replacements_to_block(raw_slice, s_ln, (drop_span,))
    reindented = reindent_source_lines(raw_slice, "")
    if new_const != orig_const:
        reindented[0] = reindented[0].replace(orig_const, new_const, 1)
    return reindented


def _extract_class_body_attr_annotations(
    cls_node: ast.ClassDef,
    source_lines: Sequence[str],
) -> dict[str, str]:
    """Map non-ClassVar annotated class attributes to their annotation text."""
    probe = _WrapperAstProbe()
    anns: dict[str, str] = {}
    for stmt in cls_node.body:
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is None or _is_classvar_annotation(ann_stmt.annotation):
            continue
        if _is_initvar_annotation(ann_stmt.annotation) or _is_kw_only_sentinel(ann_stmt.annotation):
            continue
        fname = probe.name_id(ann_stmt.target)
        if fname:
            anns[fname] = _node_source_text(source_lines, ann_stmt.annotation)
    return anns


@dataclass(frozen=True)
class _EphemeralHelperCollapsePlan(_WrapperCollapsePlan):
    """Mode 2: lift ephemeral single-caller wrapper methods into top-level functions."""

    wrapper: OverlapClass
    caller_file_path: str
    caller_module_name: str
    caller_fn: ast.FunctionDef | ast.AsyncFunctionDef
    dest_file_path: str
    dest_module_name: str
    field_specs: Mapping[str, _WrapperFieldSpec]
    catalog: _WrapperMemberCatalog
    classvar_stmts: tuple[tuple[str, ast.stmt], ...]
    fn_name_map: Mapping[str, str]
    const_name_map: Mapping[str, str]
    needed_fields_by_method: Mapping[str, tuple[str, ...]]
    local_sites: tuple[_LocalVarEphemeralSite, ...]
    chained_sites: tuple[_ChainedEphemeralSite, ...]
    class_attr_uses: tuple[_EphemeralUse, ...]

    def _build_edits_with_wrapper_lines(
        self,
        snapshot: CodemodSourceSnapshot,
        wrapper_lines: list[str],
        rationale: str,
    ) -> tuple[NominalSourceEdit, ...]:
        caller_source = snapshot.sources_by_file_path[self.caller_file_path]
        caller_lines = caller_source.splitlines(keepends=True)
        wrapper_simple = self.wrapper.facts.simple_name

        rendered_blocks: list[list[str]] = []
        for orig_const, const_stmt in self.classvar_stmts:
            rendered_blocks.append(
                _render_lifted_classvar_stmt(
                    const_stmt,
                    orig_const=orig_const,
                    new_const=self.const_name_map[orig_const],
                    wrapper_lines=wrapper_lines,
                )
            )

        for method in self.catalog.methods.values():
            fn_lines = _render_lifted_ephemeral_function(
                method,
                wrapper_lines=wrapper_lines,
                wrapper_simple=wrapper_simple,
                field_specs=self.field_specs,
                needed_fields=self.needed_fields_by_method[method.name],
                fn_name_map=self.fn_name_map,
                const_name_map=self.const_name_map,
                needed_fields_by_method=self.needed_fields_by_method,
                catalog=self.catalog,
            )
            rendered_blocks.append(fn_lines)

        combined_lifted: list[str] = []
        for idx, block in enumerate(rendered_blocks):
            if idx > 0:
                combined_lifted.extend(["\n", "\n"])
            combined_lifted.extend(block)

        edits: list[NominalSourceEdit] = []
        del_start, del_end = _class_line_bounds(self.wrapper.node)
        if self.dest_file_path == self.wrapper.file_path:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.wrapper.file_path,
                    start_line=del_start,
                    end_line=del_end,
                    replacement_lines=tuple(combined_lifted),
                    rationale=rationale,
                )
            )
        else:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.wrapper.file_path,
                    start_line=del_start,
                    end_line=del_end,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )

        caller_span_reps: list[_SpanReplacement] = []
        called_top_names: set[str] = set()
        for lsite in self.local_sites:
            ctor_start = statement_start_line(lsite.ctor_stmt)
            ctor_end = _node_end_line(lsite.ctor_stmt)
            stmt_indent = " " * lsite.ctor_stmt.col_offset
            same_file_caller = self.caller_file_path == self.wrapper.file_path
            ctor_replacements: list[str] = []
            for fname, local_var, expr_text in lsite.temp_local_bindings:
                ann_text = self.field_specs[fname].annotation_text if same_file_caller else ""
                ann_suffix = f": {ann_text}" if ann_text else ""
                ctor_replacements.append(f"{stmt_indent}{local_var}{ann_suffix} = {expr_text}\n")
            if not ctor_replacements and _removing_stmt_empties_block(self.caller_fn, lsite.ctor_stmt):
                ctor_replacements = [f"{stmt_indent}pass\n"]
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.caller_file_path,
                    start_line=ctor_start,
                    end_line=ctor_end,
                    replacement_lines=tuple(ctor_replacements),
                    rationale=rationale,
                )
            )
            for use in lsite.var_attr_uses:
                rep, top_name = use.build_replacement(
                    caller_lines=caller_lines,
                    fn_name_map=self.fn_name_map,
                    const_name_map=self.const_name_map,
                    needed_fields_by_method=self.needed_fields_by_method,
                    property_names=self.catalog.property_names,
                    caller_field_expr=lsite.caller_field_expr,
                )
                if top_name:
                    called_top_names.add(top_name)
                caller_span_reps.append(rep)

        for csite in self.chained_sites:
            rep, top_name = csite.chained_use.build_replacement(
                caller_lines=caller_lines,
                fn_name_map=self.fn_name_map,
                const_name_map=self.const_name_map,
                needed_fields_by_method=self.needed_fields_by_method,
                property_names=self.catalog.property_names,
                caller_field_expr=csite.caller_field_expr,
            )
            if top_name:
                called_top_names.add(top_name)
            caller_span_reps.append(rep)

        for use in self.class_attr_uses:
            rep, top_name = use.build_replacement(
                caller_lines=caller_lines,
                fn_name_map=self.fn_name_map,
                const_name_map=self.const_name_map,
                needed_fields_by_method=self.needed_fields_by_method,
                property_names=self.catalog.property_names,
                caller_field_expr={},
            )
            if top_name:
                called_top_names.add(top_name)
            caller_span_reps.append(rep)

        caller_line_ranges = sorted(
            ((rep.start_line, rep.end_line, [rep]) for rep in caller_span_reps),
            key=lambda item: (item[0], item[1]),
        )
        merged_ranges: list[tuple[int, int, list[_SpanReplacement]]] = []
        for s_ln, e_ln, reps in caller_line_ranges:
            if merged_ranges and s_ln <= merged_ranges[-1][1]:
                prev_s, prev_e, prev_reps = merged_ranges[-1]
                merged_ranges[-1] = (prev_s, max(prev_e, e_ln), [*prev_reps, *reps])
            else:
                merged_ranges.append((s_ln, e_ln, reps))

        insert_lifted_into_caller = (
            self.dest_file_path != self.wrapper.file_path
            and self.dest_file_path == self.caller_file_path
        )
        insert_before_line: int | None = None
        if insert_lifted_into_caller:
            caller_parsed_for_pos = {m.file_path: m for m in snapshot.parsed_modules}[
                self.caller_file_path
            ]
            max_caller_edit_end = max((e_ln for _, e_ln, _ in merged_ranges), default=0)
            insert_before_line = _lifted_insertion_line_before_top_level_exec(
                caller_parsed_for_pos.module,
                max_caller_edit_end,
            )
        append_lifted_at_eof = insert_lifted_into_caller and insert_before_line is None
        eof_line = len(caller_lines)
        eof_handled = False
        insert_handled = False
        lifted_prefix: tuple[str, ...] = ()
        if insert_before_line is not None:
            leading_sep: tuple[str, ...] = ()
            if insert_before_line > 1 and caller_lines[insert_before_line - 2].strip():
                leading_sep = ("\n", "\n")
            lifted_block = list(combined_lifted)
            if lifted_block and not lifted_block[-1].endswith("\n"):
                lifted_block[-1] = f"{lifted_block[-1]}\n"
            lifted_prefix = (*leading_sep, *lifted_block, "\n", "\n")
        for s_ln, e_ln, reps in merged_ranges:
            updated = _apply_span_replacements_to_block(caller_lines[s_ln - 1 : e_ln], s_ln, reps)
            if insert_before_line is not None and not insert_handled and s_ln <= insert_before_line <= e_ln:
                offset = insert_before_line - s_ln
                updated = [*updated[:offset], *lifted_prefix, *updated[offset:]]
                insert_handled = True
            elif append_lifted_at_eof and e_ln == eof_line:
                updated = [*updated, "\n", "\n", *combined_lifted]
                eof_handled = True
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.caller_file_path,
                    start_line=s_ln,
                    end_line=e_ln,
                    replacement_lines=tuple(updated),
                    rationale=rationale,
                )
            )
        if insert_before_line is not None and not insert_handled:
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.caller_file_path,
                    start_line=insert_before_line,
                    end_line=insert_before_line,
                    replacement_lines=(
                        *lifted_prefix,
                        caller_lines[insert_before_line - 1],
                    ),
                    rationale=rationale,
                )
            )
        elif append_lifted_at_eof and not eof_handled:
            tail = caller_lines[-1] if caller_lines else ""
            if tail and not tail.endswith("\n"):
                tail = f"{tail}\n"
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=self.caller_file_path,
                    start_line=eof_line,
                    end_line=eof_line,
                    replacement_lines=(tail, "\n", "\n", *combined_lifted),
                    rationale=rationale,
                )
            )

        if self.caller_file_path != self.wrapper.file_path:
            parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
            wrapper_parsed = parsed_by_path[self.wrapper.file_path]
            caller_parsed = parsed_by_path[self.caller_file_path]
            caller_mod = _CollapseAstProbe().as_module(caller_parsed.module)
            if caller_mod is not None:
                caller_bindings = _TopLevelBindingsCollector(caller_parsed.module_name)
                caller_bindings.collect_module(caller_parsed.module)
                if self.dest_file_path == self.caller_file_path:
                    wrapper_bindings = _TopLevelBindingsCollector(wrapper_parsed.module_name)
                    wrapper_bindings.collect_module(wrapper_parsed.module)
                    imports_to_add = _collect_cross_file_imports(
                        mixin_node=self.wrapper.node,
                        mixin_module_name=wrapper_parsed.module_name,
                        mixin_bindings=wrapper_bindings,
                        owner_module_name=caller_parsed.module_name,
                        owner_bindings=caller_bindings,
                        mixin_name=wrapper_simple,
                        owner_name="",
                        include_decorators=False,
                    )
                    _apply_cross_file_import_edits(
                        edits=edits,
                        mixin_module_name=wrapper_parsed.module_name,
                        owner_file_path=self.caller_file_path,
                        owner_source=caller_source,
                        owner_mod=caller_mod,
                        owner_bindings=caller_bindings,
                        mixin_name=wrapper_simple,
                        imports_to_add=imports_to_add,
                        rationale=rationale,
                    )
                else:
                    sorted_needed = tuple(sorted(called_top_names))
                    import_lines = (
                        (f"from {wrapper_parsed.module_name} import {', '.join(sorted_needed)}",)
                        if sorted_needed
                        else ()
                    )
                    _apply_cross_file_import_edits(
                        edits=edits,
                        mixin_module_name=wrapper_parsed.module_name,
                        owner_file_path=self.caller_file_path,
                        owner_source=caller_source,
                        owner_mod=caller_mod,
                        owner_bindings=caller_bindings,
                        mixin_name=wrapper_simple,
                        imports_to_add=import_lines,
                        rationale=rationale,
                    )
        return tuple(edits)


def _build_call_prefix_replacement(
    fn_name: str,
    leading_args: Sequence[str],
    attr_node: ast.Attribute,
    call_node: ast.Call,
    source_lines: Sequence[str],
) -> _SpanReplacement:
    """Replace only `recv.method` (or `recv.method(`) so nested argument rewrites never overlap."""
    if not leading_args:
        return _SpanReplacement.for_node(attr_node, fn_name)
    start_line = attr_node.lineno
    start_col = attr_node.col_offset
    cur_line = _node_end_line(attr_node)
    cur_col = _node_end_col(attr_node)
    end_bound = _node_end_line(call_node)
    open_line = cur_line
    open_col_after = cur_col
    found_paren = False
    for ln in range(cur_line, end_bound + 1):
        line_str = source_lines[ln - 1]
        raw_bytes = line_str.encode("utf-8")
        search_from = cur_col if ln == cur_line else 0
        idx = raw_bytes.find(b"(", search_from)
        if idx != -1:
            open_line = ln
            open_col_after = idx + 1
            found_paren = True
            break
    if not found_paren:
        raise NeedsInput(
            f"cannot locate opening parenthesis for call at line {call_node.lineno}.",
            NeededInput.OPERATION,
        )
    has_existing = bool(call_node.args or call_node.keywords)
    prefix = f"{fn_name}({', '.join(leading_args)}, " if has_existing else f"{fn_name}({', '.join(leading_args)}"
    return _SpanReplacement(
        start_line=start_line,
        start_col=start_col,
        end_line=open_line,
        end_col=open_col_after,
        text=prefix,
    )


class _LiftedMethodBodyRewriter(ast.NodeVisitor):
    """Collect non-overlapping span replacements for `self.<x>` and `Wrapper.<x>` inside a lifted method."""

    def __init__(
        self,
        *,
        body_start_line: int,
        recv_name: str,
        wrapper_simple: str,
        method_name: str,
        is_classmethod: bool,
        wrapper_lines: Sequence[str],
        parents: Mapping[ast.AST, ast.AST],
        field_param_name: Mapping[str, str],
        fn_name_map: Mapping[str, str],
        const_name_map: Mapping[str, str],
        needed_fields_by_method: Mapping[str, tuple[str, ...]],
        catalog: _WrapperMemberCatalog,
    ) -> None:
        self.body_start_line = body_start_line
        self.recv_name = recv_name
        self.wrapper_simple = wrapper_simple
        self.method_name = method_name
        self.is_classmethod = is_classmethod
        self.wrapper_lines = wrapper_lines
        self.parents = parents
        self.field_param_name = field_param_name
        self.fn_name_map = fn_name_map
        self.const_name_map = const_name_map
        self.needed_fields_by_method = needed_fields_by_method
        self.catalog = catalog
        self.reps: list[_SpanReplacement] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if node.lineno < self.body_start_line:
            self.generic_visit(node)
            return
        base_id = _WrapperAstProbe().name_id(node.value)
        attr_name = node.attr
        if self.recv_name and base_id == self.recv_name:
            if not self.is_classmethod and attr_name in self.field_param_name:
                self.reps.append(_SpanReplacement.for_node(node, self.field_param_name[attr_name]))
                return
            if attr_name in self.const_name_map:
                self.reps.append(_SpanReplacement.for_node(node, self.const_name_map[attr_name]))
                return
            if not self.is_classmethod and attr_name in self.catalog.property_names:
                lead = [self.field_param_name[f] for f in self.needed_fields_by_method[attr_name]]
                self.reps.append(
                    _SpanReplacement.for_node(node, f"{self.fn_name_map[attr_name]}({', '.join(lead)})")
                )
                return
            if attr_name in self.fn_name_map:
                call_node = _lookup_parent_call(self.parents, node)
                if call_node is None:
                    raise NeedsInput(
                        f"bound method reference `{self.recv_name}.{attr_name}` in `{self.wrapper_simple}.{self.method_name}`.",
                        NeededInput.PROOF,
                    )
                lead = [self.field_param_name[f] for f in self.needed_fields_by_method[attr_name]]
                self.reps.append(
                    _build_call_prefix_replacement(
                        self.fn_name_map[attr_name], lead, node, call_node, self.wrapper_lines
                    )
                )
                return
        elif base_id == self.wrapper_simple:
            if attr_name in self.const_name_map:
                self.reps.append(_SpanReplacement.for_node(node, self.const_name_map[attr_name]))
                return
            if attr_name in self.catalog.static_names or attr_name in self.catalog.classmethod_names:
                self.reps.append(_SpanReplacement.for_node(node, self.fn_name_map[attr_name]))
                return
        self.generic_visit(node)


def _render_lifted_ephemeral_function(
    method: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    wrapper_lines: Sequence[str],
    wrapper_simple: str,
    field_specs: Mapping[str, _WrapperFieldSpec],
    needed_fields: tuple[str, ...],
    fn_name_map: Mapping[str, str],
    const_name_map: Mapping[str, str],
    needed_fields_by_method: Mapping[str, tuple[str, ...]],
    catalog: _WrapperMemberCatalog,
) -> list[str]:
    """Rewrite one wrapper method into a top-level function preserving body comments and formatting."""
    new_fn_name = fn_name_map[method.name]
    is_static = method.name in catalog.static_names
    is_classmethod = method.name in catalog.classmethod_names
    all_pos = [*method.args.posonlyargs, *method.args.args]
    recv_name = "" if is_static else (all_pos[0].arg if all_pos else "self")
    local_info = _LocalBindingCollector(method)
    taken_in_fn = local_info.all_names - ({recv_name} if recv_name else set())

    field_param_name: dict[str, str] = {}
    for fname in needed_fields:
        candidate = fname
        if candidate in taken_in_fn:
            candidate = f"_wrapper_{fname}"
            if candidate in taken_in_fn:
                raise NeedsInput(
                    f"field parameter `{fname}` collides with local names in `{wrapper_simple}.{method.name}`.",
                    NeededInput.PROOF,
                )
        field_param_name[fname] = candidate
        taken_in_fn.add(candidate)

    field_param_strs = [
        (
            f"{field_param_name[fname]}: {field_specs[fname].annotation_text}"
            if field_specs[fname].annotation_text
            else field_param_name[fname]
        )
        for fname in needed_fields
    ]

    body_start_line = statement_start_line(method.body[0])
    method_end_line = _node_end_line(method)
    parents = _find_parent_map(method)
    rewriter = _LiftedMethodBodyRewriter(
        body_start_line=body_start_line,
        recv_name=recv_name,
        wrapper_simple=wrapper_simple,
        method_name=method.name,
        is_classmethod=is_classmethod,
        wrapper_lines=wrapper_lines,
        parents=parents,
        field_param_name=field_param_name,
        fn_name_map=fn_name_map,
        const_name_map=const_name_map,
        needed_fields_by_method=needed_fields_by_method,
        catalog=catalog,
    )
    rewriter.visit(method)

    header_prefix = "async def" if _WrapperAstProbe().is_async_function(method) else "def"
    existing_param_parts = _render_remaining_method_params(method.args, wrapper_lines, drop_first=not is_static)
    all_params = [*field_param_strs, *existing_param_parts]
    ret_anns = declared_annotations(method)
    ret_suffix = f" -> {_node_source_text(wrapper_lines, ret_anns[0])}" if ret_anns else ""
    header_line = f"{header_prefix} {new_fn_name}({', '.join(all_params)}){ret_suffix}:\n"

    body_slice = wrapper_lines[body_start_line - 1 : method_end_line]
    rewritten_body = _apply_span_replacements_to_block(body_slice, body_start_line, rewriter.reps)
    reindented_body = reindent_source_lines(rewritten_body, "    ")
    return [header_line, *reindented_body]


def _render_remaining_method_params(
    args: ast.arguments,
    source_lines: Sequence[str],
    *,
    drop_first: bool,
) -> list[str]:
    posonly = list(args.posonlyargs)
    regular = list(args.args)
    if drop_first:
        if posonly:
            posonly = posonly[1:]
        elif regular:
            regular = regular[1:]
    all_pos = [*posonly, *regular]
    defaults_map: dict[int, ast.expr] = {}
    if args.defaults:
        offset = len(all_pos) - len(args.defaults)
        for idx, d_expr in enumerate(args.defaults):
            defaults_map[offset + idx] = d_expr

    def _fmt_arg(arg: ast.arg, default_suffix: str) -> str:
        anns = declared_annotations(arg)
        text = f"{arg.arg}: {_node_source_text(source_lines, anns[0])}" if anns else arg.arg
        return f"{text}{default_suffix}"

    parts: list[str] = []
    for idx, arg in enumerate(all_pos):
        pos_default = defaults_map.get(idx)
        d_suffix = f" = {_node_source_text(source_lines, pos_default)}" if pos_default is not None else ""
        parts.append(_fmt_arg(arg, d_suffix))
        if posonly and idx == len(posonly) - 1:
            parts.append("/")
    varargs = vararg_parameters(args)
    if varargs:
        v = varargs[0]
        v_anns = declared_annotations(v)
        v_text = f"*{v.arg}: {_node_source_text(source_lines, v_anns[0])}" if v_anns else f"*{v.arg}"
        parts.append(v_text)
    elif args.kwonlyargs:
        parts.append("*")
    for kw_arg, kw_def in zip(args.kwonlyargs, args.kw_defaults):
        d_suffix = f" = {_node_source_text(source_lines, kw_def)}" if kw_def is not None else ""
        parts.append(_fmt_arg(kw_arg, d_suffix))
    kwargs = kwarg_parameters(args)
    if kwargs:
        k = kwargs[0]
        k_anns = declared_annotations(k)
        k_text = f"**{k.arg}: {_node_source_text(source_lines, k_anns[0])}" if k_anns else f"**{k.arg}"
        parts.append(k_text)
    return parts


class _InitLoadNameCounter(ast.NodeVisitor):
    """Count `Load` occurrences of parameter names inside an `__init__` statement."""

    def __init__(self, param_names: frozenset[str]) -> None:
        self.param_names = param_names
        self.counts: dict[str, int] = {}

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.param_names and _WrapperAstProbe().is_load_ctx(node.ctx):
            self.counts[node.id] = self.counts.get(node.id, 0) + 1


class _InitStmtInlineRewriter(ast.NodeVisitor):
    """Collect parameter/passthrough/`self` span replacements for an inlined `__init__` statement."""

    def __init__(
        self,
        *,
        init_self_name: str,
        owner_passthrough_map: Mapping[str, str],
        param_subst: Mapping[str, str],
        member_rename_map: Mapping[str, str] | None = None,
        wrapper_simple: str = "",
        owner_simple: str = "",
    ) -> None:
        self.init_self_name = init_self_name
        self.owner_passthrough_map = owner_passthrough_map
        self.param_subst = param_subst
        self.member_rename_map = dict(member_rename_map or {})
        self.wrapper_simple = wrapper_simple
        self.owner_simple = owner_simple
        self.reps: list[_SpanReplacement] = []

    def visit_Attribute(self, node: ast.Attribute) -> None:
        base_id = _WrapperAstProbe().name_id(node.value)
        if base_id == self.init_self_name:
            if node.attr in self.owner_passthrough_map:
                self.reps.append(_SpanReplacement.for_node(node, self.owner_passthrough_map[node.attr]))
                return
            if node.attr in self.member_rename_map and self.member_rename_map[node.attr] != node.attr:
                self.reps.append(_SpanReplacement.for_node(node, f"self.{self.member_rename_map[node.attr]}"))
                return
        elif self.wrapper_simple and base_id == self.wrapper_simple:
            mapped = self.member_rename_map.get(node.attr, node.attr)
            self.reps.append(_SpanReplacement.for_node(node, f"{self.owner_simple}.{mapped}"))
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.param_subst and _WrapperAstProbe().is_load_ctx(node.ctx):
            self.reps.append(_SpanReplacement.for_node(node, self.param_subst[node.id]))
        elif node.id == self.init_self_name and self.init_self_name != "self":
            self.reps.append(_SpanReplacement.for_node(node, "self"))


def _is_safe_inline_init_param(pexpr: ast.expr, use_count: int) -> bool:
    if use_count <= 1:
        return True
    probe = _WrapperAstProbe()
    if probe.is_name(pexpr) or probe.is_constant(pexpr):
        return True
    return _owner_passthrough_target(pexpr) is not None


def _find_init_lifecycle_methods(
    cls_node: ast.ClassDef,
    wrapper_qualname: str,
) -> tuple[ast.FunctionDef | None, ast.FunctionDef | None]:
    """Return `(init_fn, post_init_fn)` for `cls_node`, refusing async lifecycle methods."""
    probe = _WrapperAstProbe()
    init_fn: ast.FunctionDef | None = None
    post_init_fn: ast.FunctionDef | None = None
    for stmt in cls_node.body:
        fn = probe.as_function(stmt)
        if fn is None or fn.name not in _INIT_LIFECYCLE_METHODS:
            continue
        sync_fn = probe.as_sync_function(fn)
        if sync_fn is None:
            raise NeedsInput(f"`{wrapper_qualname}` defines async `{fn.name}`.", NeededInput.PROOF)
        if sync_fn.name == _INIT_METHOD_NAME:
            init_fn = sync_fn
        else:
            post_init_fn = sync_fn
    return init_fn, post_init_fn


def _build_owner_delegate_plan(
    snapshot: CodemodSourceSnapshot,
    wrapper: OverlapClass,
    owner: OverlapClass,
    attr_name: str,
    ctor_stmt: ast.stmt,
    ctor_call: ast.Call,
    caller_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    inspector: _WrapperBodyInspector,
) -> _OwnerDelegateCollapsePlan:
    wrapper_source = snapshot.sources_by_file_path[wrapper.file_path]
    wrapper_lines = wrapper_source.splitlines(keepends=True)
    owner_source = snapshot.sources_by_file_path[owner.file_path]
    owner_lines = owner_source.splitlines(keepends=True)
    wrapper_simple = wrapper.facts.simple_name

    index = snapshot.overlap_class_index
    family_ranges: dict[str, list[tuple[int, int]]] = {}
    for sym in (owner.symbol, *index.descendant_symbols(owner.symbol)):
        try:
            cls_obj = OverlapClass.for_symbol(snapshot, sym)
        except NeedsInput:
            continue
        family_ranges.setdefault(cls_obj.file_path, []).append(
            (cls_obj.node.lineno, _node_end_line(cls_obj.node))
        )
    ext_hit = _external_attribute_access_exists(
        snapshot, attr_name, {k: tuple(v) for k, v in family_ranges.items()}
    )
    if ext_hit:
        raise NeedsInput(
            f"attribute `.{attr_name}` of `{owner.qualname}` is accessed outside its class family at {ext_hit}.",
            NeededInput.PROOF,
        )

    catalog = _wrapper_member_catalog(wrapper.node)
    if not catalog.methods:
        raise NeedsInput(
            f"`{wrapper.qualname}` declares no non-init methods to fold onto `{owner.qualname}`.",
            NeededInput.SOURCE_CHANGE,
        )

    taken_members, taken_attrs, unresolved_external_bases = _owner_family_attrs_and_members(
        snapshot, owner
    )
    member_rename_map: dict[str, str] = {}
    all_wrapper_member_names = set(catalog.methods) | set(catalog.classvar_names)
    reserved_member_names = set(taken_members) | all_wrapper_member_names
    attr_prefix = f"_{attr_name.lstrip('_')}_"
    for mname in sorted(all_wrapper_member_names):
        needs_disambiguation = mname in taken_members or (
            bool(unresolved_external_bases) and not mname.startswith(attr_prefix)
        )
        if not needs_disambiguation:
            member_rename_map[mname] = mname
        elif attr_name.startswith("_") and not mname.startswith("__"):
            prefixed = f"{attr_prefix}{mname.lstrip('_')}"
            if prefixed in reserved_member_names:
                raise NeedsInput(
                    f"folded member `{mname}` from `{wrapper.qualname}` collides on `{owner.qualname}` "
                    f"(even after prefixing to `{prefixed}`).",
                    NeededInput.PROOF,
                )
            reserved_member_names.add(prefixed)
            member_rename_map[mname] = prefixed
        elif unresolved_external_bases and mname not in taken_members:
            raise NeedsInput(
                f"folding `{wrapper.qualname}`'s `{mname}` onto `{owner.qualname}` could shadow an "
                f"inherited member of unresolved external base(s) {', '.join(unresolved_external_bases)}.",
                NeededInput.PROOF,
            )
        else:
            raise NeedsInput(
                f"folding `{wrapper.qualname}` into `{owner.qualname}` collides on member `{mname}`.",
                NeededInput.PROOF,
            )

    is_dc = _class_is_dataclass(wrapper.node)
    init_fn, post_init_fn = _find_init_lifecycle_methods(wrapper.node, wrapper.qualname)
    uses_dc_init = is_dc and init_fn is None

    stmt_indent = " " * ctor_stmt.col_offset
    owner_passthrough_map: dict[str, str] = {}
    new_instance_attrs: set[str] = set()
    init_replacement_lines: list[str] = []
    caller_locals = _LocalBindingCollector(caller_fn).all_names

    if uses_dc_init:
        dc_fields = _extract_dataclass_fields(wrapper.node, wrapper_lines)
        bound = _bind_dataclass_call(dc_fields, ctor_call, owner_lines, wrapper_lines, wrapper_simple)
        for bf in bound:
            passthrough = bf.owner_passthrough_target()
            if passthrough is not None and bf.spec.name not in inspector.method_self_writes:
                owner_passthrough_map[bf.spec.name] = passthrough
                continue
            new_instance_attrs.add(bf.spec.name)
            ann_text = bf.spec.annotation_text if owner.file_path == wrapper.file_path else ""
            ann_suffix = f": {ann_text}" if ann_text else ""
            init_replacement_lines.append(
                f"{stmt_indent}self.{bf.spec.name}{ann_suffix} = {bf.expr_text}\n"
            )
        if post_init_fn is not None:
            if len([*post_init_fn.args.posonlyargs, *post_init_fn.args.args]) != 1:
                raise NeedsInput(
                    f"`{wrapper.qualname}.__post_init__` takes extra arguments.",
                    NeededInput.PROOF,
                )
            p_val = _InitBodyValidator()
            for p_stmt in post_init_fn.body:
                p_val.visit(p_stmt)
            if p_val.has_return or p_val.has_nonlocal_or_global:
                raise NeedsInput(
                    f"`{wrapper.qualname}.__post_init__` uses return/nonlocal/global.",
                    NeededInput.PROOF,
                )
            if p_val.local_writes & caller_locals:
                raise NeedsInput(
                    f"`{wrapper.qualname}.__post_init__` local variables collide with `{caller_fn.name}`.",
                    NeededInput.PROOF,
                )
            for p_stmt in post_init_fn.body:
                if _is_docstring_or_pass(p_stmt, 0):
                    continue
                s_ln = statement_start_line(p_stmt)
                e_ln = _node_end_line(p_stmt)
                post_reps = _collect_owner_folded_stmt_replacements(
                    p_stmt,
                    wrapper_simple=wrapper_simple,
                    owner_simple=owner.facts.simple_name,
                    owner_passthrough_map=owner_passthrough_map,
                    member_rename_map=member_rename_map,
                )
                rewritten = _apply_span_replacements_to_block(wrapper_lines[s_ln - 1 : e_ln], s_ln, post_reps)
                init_replacement_lines.extend(reindent_source_lines(rewritten, stmt_indent))
            new_instance_attrs.update(inspector.init_self_writes - set(owner_passthrough_map))
    elif init_fn is not None:
        init_self_name, bound_params = _bind_init_call(
            init_fn, ctor_call, owner_lines, wrapper_lines, wrapper_simple
        )
        i_val = _InitBodyValidator()
        for i_stmt in init_fn.body:
            i_val.visit(i_stmt)
        if i_val.has_return or i_val.has_nonlocal_or_global:
            raise NeedsInput(
                f"`{wrapper.qualname}.__init__` uses return/nonlocal/global.",
                NeededInput.PROOF,
            )
        if i_val.local_writes & caller_locals:
            raise NeedsInput(
                f"`{wrapper.qualname}.__init__` local variables collide with `{caller_fn.name}`.",
                NeededInput.PROOF,
            )
        passthrough_params: dict[str, str] = {}
        for pname, (pexpr, _ptext, _pann) in bound_params.items():
            pt = _owner_passthrough_target(pexpr)
            if pt is not None:
                passthrough_params[pname] = pt
        skipped_init_stmts: set[int] = set()
        probe = _WrapperAstProbe()
        for idx_s, i_stmt in enumerate(init_fn.body):
            assigned = _single_self_attr_assign(i_stmt, init_self_name)
            if assigned is None:
                continue
            aname, rhs, _ann = assigned
            rhs_name = probe.name_id(rhs)
            if rhs_name in passthrough_params:
                if aname not in inspector.method_self_writes:
                    owner_passthrough_map[aname] = passthrough_params[rhs_name]
                    skipped_init_stmts.add(idx_s)
        counter = _InitLoadNameCounter(frozenset(bound_params))
        for idx_s, i_stmt in enumerate(init_fn.body):
            if idx_s not in skipped_init_stmts:
                counter.visit(i_stmt)
        param_subst: dict[str, str] = {}
        for pname, (pexpr, ptext, _pann) in bound_params.items():
            if _is_safe_inline_init_param(pexpr, counter.counts.get(pname, 0)):
                param_subst[pname] = ptext
            else:
                tmp_var = f"_{attr_name.lstrip('_')}_{pname}"
                if tmp_var in caller_locals:
                    raise NeedsInput(
                        f"temp binding `{tmp_var}` collides with local in `{caller_fn.name}`.",
                        NeededInput.PROOF,
                    )
                init_replacement_lines.append(f"{stmt_indent}{tmp_var} = {ptext}\n")
                param_subst[pname] = tmp_var
        for idx_s, i_stmt in enumerate(init_fn.body):
            if idx_s in skipped_init_stmts or _is_docstring_or_pass(i_stmt, idx_s):
                continue
            s_ln = statement_start_line(i_stmt)
            e_ln = _node_end_line(i_stmt)
            rewriter = _InitStmtInlineRewriter(
                init_self_name=init_self_name,
                owner_passthrough_map=owner_passthrough_map,
                param_subst=param_subst,
                member_rename_map=member_rename_map,
                wrapper_simple=wrapper_simple,
                owner_simple=owner.facts.simple_name,
            )
            rewriter.visit(i_stmt)
            rewritten = _apply_span_replacements_to_block(wrapper_lines[s_ln - 1 : e_ln], s_ln, rewriter.reps)
            init_replacement_lines.extend(reindent_source_lines(rewritten, stmt_indent))
        new_instance_attrs.update(inspector.init_self_writes - set(owner_passthrough_map))
    else:
        if ctor_call.args or ctor_call.keywords:
            raise NeedsInput(
                f"`{wrapper.qualname}` has no `__init__` or `@dataclass` fields yet receives constructor args.",
                NeededInput.PROOF,
            )

    new_instance_attrs.update(inspector.method_self_writes - set(owner_passthrough_map))
    if new_instance_attrs and _class_has_frozen_or_slots(owner.node):
        raise NeedsInput(
            f"`{owner.qualname}` uses frozen/slots semantics; cannot add delegate instance attributes "
            f"{sorted(new_instance_attrs)}.",
            NeededInput.PROOF,
        )

    attr_collisions = sorted(new_instance_attrs & taken_attrs)
    if attr_collisions:
        raise NeedsInput(
            f"folding `{wrapper.qualname}` into `{owner.qualname}` collides on instance attribute(s) "
            f"{', '.join(attr_collisions)}.",
            NeededInput.PROOF,
        )
    if unresolved_external_bases:
        public_new_attrs = sorted(a for a in new_instance_attrs if not a.startswith("_"))
        if public_new_attrs:
            raise NeedsInput(
                f"folding `{wrapper.qualname}` into `{owner.qualname}` adds public instance attribute(s) "
                f"{', '.join(public_new_attrs)} which could collide with unresolved external base(s) "
                f"{', '.join(unresolved_external_bases)}.",
                NeededInput.PROOF,
            )

    probe = _WrapperAstProbe()
    folded_stmts: list[ast.stmt] = []
    for idx_b, stmt in enumerate(wrapper.node.body):
        if _is_docstring_or_pass(stmt, idx_b) or _is_empty_slots_stmt(stmt):
            continue
        fn = probe.as_function(stmt)
        if fn is not None and fn.name in _INIT_LIFECYCLE_METHODS:
            continue
        ann_stmt = probe.as_ann_assign(stmt)
        if ann_stmt is not None:
            if _is_kw_only_sentinel(ann_stmt.annotation):
                continue
            if is_dc and not _is_classvar_annotation(ann_stmt.annotation):
                continue
        folded_stmts.append(stmt)

    if _class_is_dataclass(owner.node):
        for fstmt in folded_stmts:
            ann_stmt = probe.as_ann_assign(fstmt)
            if ann_stmt is not None and not _is_classvar_annotation(ann_stmt.annotation):
                raise NeedsInput(
                    f"`{wrapper.qualname}` declares non-ClassVar annotated attribute that would become "
                    f"a dataclass field on `{owner.qualname}`.",
                    NeededInput.PROOF,
                )

    valid_wrapper_attrs = frozenset(all_wrapper_member_names | new_instance_attrs | set(owner_passthrough_map))
    owner_attr_rewrites = _collect_owner_self_attr_uses(
        snapshot, owner, attr_name, ctor_stmt, valid_wrapper_attrs
    )

    return _OwnerDelegateCollapsePlan(
        wrapper=wrapper,
        owner=owner,
        attr_name=attr_name,
        ctor_stmt=ctor_stmt,
        ctor_call=ctor_call,
        caller_fn=caller_fn,
        owner_passthrough_map=owner_passthrough_map,
        init_replacement_lines=tuple(init_replacement_lines),
        member_rename_map=member_rename_map,
        owner_attr_rewrites={k: tuple(v) for k, v in owner_attr_rewrites.items()},
        folded_stmts=tuple(folded_stmts),
    )


class _ReadonlyInitRhsScanner(ast.NodeVisitor):
    """Verify RHS does not reference `self` and collect bound `__init__` parameter replacements."""

    def __init__(
        self,
        init_self_name: str,
        bound_params: Mapping[str, tuple[ast.expr, str, str]],
    ) -> None:
        self.init_self_name = init_self_name
        self.bound_params = bound_params
        self.uses_self = False
        self.reps: list[_SpanReplacement] = []

    def visit_Name(self, node: ast.Name) -> None:
        if not _WrapperAstProbe().is_load_ctx(node.ctx):
            return
        if node.id == self.init_self_name:
            self.uses_self = True
            return
        if node.id in self.bound_params:
            _pexpr, ptext, _pann = self.bound_params[node.id]
            self.reps.append(_SpanReplacement.for_node(node, ptext))


def _extract_readonly_init_fields(
    init_fn: ast.FunctionDef,
    ctor_call: ast.Call,
    caller_lines: Sequence[str],
    wrapper_lines: Sequence[str],
    wrapper_name: str,
    class_body_anns: Mapping[str, str] | None = None,
) -> tuple[_BoundFieldValue, ...]:
    """Extract read-only `self.<f> = <expr>` fields from a simple custom `__init__`."""
    class_anns = class_body_anns or {}
    init_self_name, bound_params = _bind_init_call(
        init_fn, ctor_call, caller_lines, wrapper_lines, wrapper_name
    )
    fields: list[_BoundFieldValue] = []
    seen_fields: set[str] = set()
    probe = _WrapperAstProbe()
    for idx_s, stmt in enumerate(init_fn.body):
        if _is_docstring_or_pass(stmt, idx_s):
            continue
        assigned = _single_self_attr_assign(stmt, init_self_name)
        if assigned is None:
            raise NeedsInput(
                f"`{wrapper_name}.__init__` contains non-assignment statement at line {stmt.lineno}.",
                NeededInput.PROOF,
            )
        fname, rhs, st_ann = assigned
        if fname in seen_fields:
            raise NeedsInput(
                f"`{wrapper_name}.__init__` assigns `self.{fname}` more than once.",
                NeededInput.PROOF,
            )
        seen_fields.add(fname)
        scanner = _ReadonlyInitRhsScanner(init_self_name, bound_params)
        scanner.visit(rhs)
        if scanner.uses_self:
            raise NeedsInput(
                f"`{wrapper_name}.__init__` reads `self` while computing `self.{fname}`.",
                NeededInput.PROOF,
            )
        ann_text = (
            _node_source_text(wrapper_lines, st_ann)
            if st_ann is not None
            else class_anns.get(fname, "")
        )
        rhs_name = probe.name_id(rhs)
        if rhs_name and rhs_name in bound_params:
            pexpr, ptext, pann = bound_params[rhs_name]
            spec = _WrapperFieldSpec(name=fname, annotation_text=ann_text or pann)
            fields.append(_BoundFieldValue(spec=spec, expr=pexpr, expr_text=ptext))
        else:
            rhs_s_ln = statement_start_line(stmt)
            rhs_e_ln = _node_end_line(stmt)
            rewritten_stmt_lines = _apply_span_replacements_to_block(
                wrapper_lines[rhs_s_ln - 1 : rhs_e_ln], rhs_s_ln, scanner.reps
            )
            rewritten_text = "".join(rewritten_stmt_lines).strip()
            eq_idx = rewritten_text.find("=")
            if eq_idx == -1:
                raise NeedsInput(
                    f"cannot extract RHS expression for `self.{fname}` in `{wrapper_name}.__init__`.",
                    NeededInput.OPERATION,
                )
            expr_text = rewritten_text[eq_idx + 1 :].strip()
            spec = _WrapperFieldSpec(name=fname, annotation_text=ann_text)
            fields.append(_BoundFieldValue(spec=spec, expr=None, expr_text=expr_text))
    return tuple(fields)


def _compute_needed_fields_by_method(
    wrapper_simple: str,
    catalog: _WrapperMemberCatalog,
    field_order: tuple[str, ...],
) -> dict[str, tuple[str, ...]]:
    """Compute exact transitive field dependencies for every wrapper method via fixed point."""
    field_set = frozenset(field_order)
    direct_fields: dict[str, set[str]] = {m: set() for m in catalog.methods}
    direct_calls: dict[str, set[str]] = {m: set() for m in catalog.methods}
    valid_instance_attrs = field_set | set(catalog.methods) | set(catalog.classvar_names)
    valid_class_attrs = set(catalog.static_names) | set(catalog.classmethod_names) | set(catalog.classvar_names)

    for mname, fn_node in catalog.methods.items():
        if mname in catalog.static_names:
            continue
        is_cls = mname in catalog.classmethod_names
        all_pos = [*fn_node.args.posonlyargs, *fn_node.args.args]
        if not all_pos:
            raise NeedsInput(f"`{wrapper_simple}.{mname}` has no receiver parameter.", NeededInput.PROOF)
        recv_name = all_pos[0].arg
        collector = _ReceiverUsageCollector(recv_name)
        collector.analyze(fn_node)
        if collector.bare_escape:
            raise NeedsInput(
                f"`{wrapper_simple}.{mname}` passes or returns bare `{recv_name}`.",
                NeededInput.PROOF,
            )
        allowed = valid_class_attrs if is_cls else valid_instance_attrs
        for attr_node in collector.attr_nodes:
            aname = attr_node.attr
            if aname not in allowed:
                raise NeedsInput(
                    f"`{wrapper_simple}.{mname}` accesses unsupported `{recv_name}.{aname}` at line {attr_node.lineno}.",
                    NeededInput.PROOF,
                )
            if not is_cls and aname in field_set:
                direct_fields[mname].add(aname)
            elif aname in catalog.methods:
                direct_calls[mname].add(aname)
                if aname not in catalog.property_names:
                    if _lookup_parent_call(collector.parents, attr_node) is None:
                        raise NeedsInput(
                            f"`{wrapper_simple}.{mname}` references bound method `{recv_name}.{aname}` without calling it.",
                            NeededInput.PROOF,
                        )

    needed: dict[str, set[str]] = {m: set(direct_fields[m]) for m in catalog.methods}
    changed = True
    while changed:
        changed = False
        for mname, deps in direct_calls.items():
            for dep in deps:
                before = len(needed[mname])
                needed[mname].update(needed[dep])
                if len(needed[mname]) > before:
                    changed = True

    result: dict[str, tuple[str, ...]] = {}
    for mname, fset in needed.items():
        ordered = tuple(f for f in field_order if f in fset)
        if len(ordered) > _MAX_EPHEMERAL_METHOD_FIELDS:
            raise NeedsInput(
                f"`{wrapper_simple}.{mname}` depends on {len(ordered)} fields "
                f"(cap {_MAX_EPHEMERAL_METHOD_FIELDS}); keep structured state record instead of wide parameter lists.",
                NeededInput.PROOF,
            )
        result[mname] = ordered
    return result


class _LocalVarUseCollector(ast.NodeVisitor):
    """Collect and validate every read of an ephemeral local variable `var_name` inside `caller_fn`."""

    def __init__(
        self,
        *,
        var_name: str,
        ctor_stmt: ast.stmt,
        fn_parents: Mapping[ast.AST, ast.AST],
        valid_wrapper_attrs: frozenset[str],
        catalog: _WrapperMemberCatalog,
        needed_fields_by_method: Mapping[str, tuple[str, ...]],
        field_names: frozenset[str],
    ) -> None:
        self.var_name = var_name
        self.ctor_stmt = ctor_stmt
        self.fn_parents = fn_parents
        self.valid_wrapper_attrs = valid_wrapper_attrs
        self.catalog = catalog
        self.needed_fields_by_method = needed_fields_by_method
        self.field_names = field_names
        self.uses: list[_EphemeralUse] = []
        self.used_fields: set[str] = set()

    def visit_Name(self, node: ast.Name) -> None:
        if node.id != self.var_name:
            return
        probe = _WrapperAstProbe()
        if _node_is_inside(node, self.ctor_stmt) and _NamespaceAstProbe().is_store_ctx(node.ctx):
            return
        if probe.is_write_ctx(node.ctx):
            raise NeedsInput(
                f"wrapper local `{self.var_name}` is mutated at line {node.lineno}.",
                NeededInput.PROOF,
            )
        attr_node = _lookup_parent_attr(self.fn_parents, node)
        if attr_node is None:
            raise NeedsInput(
                f"wrapper local `{self.var_name}` escapes as a bare value at line {node.lineno}.",
                NeededInput.PROOF,
            )
        if probe.is_write_ctx(attr_node.ctx):
            raise NeedsInput(
                f"`{self.var_name}.{attr_node.attr}` is mutated at line {attr_node.lineno}.",
                NeededInput.PROOF,
            )
        member_name = attr_node.attr
        if member_name not in self.valid_wrapper_attrs:
            raise NeedsInput(
                f"`{self.var_name}.{member_name}` at line {attr_node.lineno} "
                "is not a declared wrapper member.",
                NeededInput.PROOF,
            )
        call_ref = _lookup_parent_call(self.fn_parents, attr_node)
        if self.catalog.is_callable_method(member_name) and call_ref is None:
            raise NeedsInput(
                f"bound method `{self.var_name}.{member_name}` escapes without call at line {attr_node.lineno}.",
                NeededInput.PROOF,
            )
        self.uses.append(_make_ephemeral_use(attr_node, self.fn_parents, member_name))
        if member_name in self.needed_fields_by_method:
            self.used_fields.update(self.needed_fields_by_method[member_name])
        elif member_name in self.field_names:
            self.used_fields.add(member_name)


def _build_ephemeral_helper_plan(
    snapshot: CodemodSourceSnapshot,
    wrapper: OverlapClass,
    caller_file_path: str,
    caller_module_name: str,
    caller_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    raw_sites: Sequence[tuple[ast.stmt, ast.Call]],
    class_attr_uses: Sequence[_EphemeralUse],
    inspector: _WrapperBodyInspector,
) -> _EphemeralHelperCollapsePlan:
    wrapper_simple = wrapper.facts.simple_name
    wrapper_source = snapshot.sources_by_file_path[wrapper.file_path]
    wrapper_lines = wrapper_source.splitlines(keepends=True)
    caller_source = snapshot.sources_by_file_path[caller_file_path]
    caller_lines = caller_source.splitlines(keepends=True)

    if inspector.method_self_writes:
        raise NeedsInput(
            f"`{wrapper.qualname}` mutates `self` attributes {sorted(inspector.method_self_writes)} "
            "outside `__init__`; ephemeral wrapper lift requires read-only state.",
            NeededInput.PROOF,
        )
    if inspector.mutable_default_factory_fields:
        raise NeedsInput(
            f"`{wrapper.qualname}` owns per-instance default_factory fields "
            f"{sorted(inspector.mutable_default_factory_fields)}; stateful owners are not ephemeral wrappers.",
            NeededInput.PROOF,
        )

    catalog = _wrapper_member_catalog(wrapper.node)
    if not catalog.methods:
        raise NeedsInput(
            f"`{wrapper.qualname}` declares no non-init methods to lift.",
            NeededInput.SOURCE_CHANGE,
        )

    for mname, fn_node in catalog.methods.items():
        for dec in fn_node.decorator_list:
            dname = _decorator_simple_name(dec)
            if dname not in _EPHEMERAL_METHOD_DECORATORS:
                raise NeedsInput(
                    f"`{wrapper.qualname}.{mname}` carries decorator `@{dname}`; "
                    "ephemeral wrapper lift supports plain methods, `@property`, `@staticmethod`, and `@classmethod`.",
                    NeededInput.PROOF,
                )

    if _class_has_post_init(wrapper.node):
        raise NeedsInput(
            f"`{wrapper.qualname}` defines `__post_init__`; refusing ephemeral lift.",
            NeededInput.PROOF,
        )

    is_dc = _class_is_dataclass(wrapper.node)
    init_fn, _post_init = _find_init_lifecycle_methods(wrapper.node, wrapper.qualname)
    uses_dc_init = is_dc and init_fn is None

    dc_fields: tuple[_WrapperFieldSpec, ...] = (
        _extract_dataclass_fields(wrapper.node, wrapper_lines) if uses_dc_init else ()
    )
    class_body_anns = (
        {} if uses_dc_init else _extract_class_body_attr_annotations(wrapper.node, wrapper_lines)
    )

    def _bind_site_call(ctor_call: ast.Call) -> tuple[_BoundFieldValue, ...]:
        if uses_dc_init:
            return _bind_dataclass_call(dc_fields, ctor_call, caller_lines, wrapper_lines, wrapper_simple)
        if init_fn is not None:
            return _extract_readonly_init_fields(
                init_fn,
                ctor_call,
                caller_lines,
                wrapper_lines,
                wrapper_simple,
                class_body_anns=class_body_anns,
            )
        if ctor_call.args or ctor_call.keywords:
            raise NeedsInput(
                f"`{wrapper.qualname}` has no `__init__` yet receives constructor arguments.",
                NeededInput.PROOF,
            )
        return ()

    first_bound = _bind_site_call(raw_sites[0][1])
    field_specs = {bf.spec.name: bf.spec for bf in first_bound}
    field_order = tuple(bf.spec.name for bf in first_bound)
    needed_fields_by_method = _compute_needed_fields_by_method(
        wrapper_simple=wrapper_simple,
        catalog=catalog,
        field_order=field_order,
    )

    valid_wrapper_attrs = frozenset(field_order) | frozenset(catalog.methods) | catalog.classvar_names
    valid_class_attrs = catalog.static_names | catalog.classmethod_names | catalog.classvar_names
    for use in class_attr_uses:
        if use.member_name not in valid_class_attrs:
            raise NeedsInput(
                f"`{wrapper_simple}.{use.member_name}` at {caller_file_path}:{use.attr_node.lineno} is not a "
                "staticmethod, classmethod, or class constant.",
                NeededInput.PROOF,
            )

    caller_local_info = _LocalBindingCollector(caller_fn)
    fn_parents = _find_parent_map(caller_fn)
    used_local_names = set(caller_local_info.all_names)
    local_sites: list[_LocalVarEphemeralSite] = []
    chained_sites: list[_ChainedEphemeralSite] = []

    for ctor_stmt, ctor_call in raw_sites:
        bound_fields = _bind_site_call(ctor_call)
        var_assign = _single_var_assign(ctor_stmt)
        if var_assign is not None and var_assign[1] is ctor_call:
            var_name = var_assign[0]
            if caller_local_info.is_unsafe_single_binding(var_name):
                raise NeedsInput(
                    f"wrapper local `{var_name}` is a parameter, nonlocal/global, or reassigned in `{caller_fn.name}`.",
                    NeededInput.PROOF,
                )
            var_collector = _LocalVarUseCollector(
                var_name=var_name,
                ctor_stmt=ctor_stmt,
                fn_parents=fn_parents,
                valid_wrapper_attrs=valid_wrapper_attrs,
                catalog=catalog,
                needed_fields_by_method=needed_fields_by_method,
                field_names=frozenset(field_specs),
            )
            var_collector.visit(caller_fn)
            if not var_collector.uses:
                raise NeedsInput(
                    f"wrapper local `{var_name}` has no attribute/method uses in `{caller_fn.name}`.",
                    NeededInput.PROOF,
                )
            temp_local_bindings: list[tuple[str, str, str]] = []
            caller_field_expr: dict[str, str] = {}
            for bf in bound_fields:
                if bf.spec.name not in var_collector.used_fields:
                    continue
                if bf.can_inline_direct(caller_local_info):
                    caller_field_expr[bf.spec.name] = bf.expr_text
                else:
                    tmp_name = f"_{var_name.lstrip('_')}_{bf.spec.name}"
                    if tmp_name in used_local_names:
                        raise NeedsInput(
                            f"temp binding `{tmp_name}` collides with local in `{caller_fn.name}`.",
                            NeededInput.PROOF,
                        )
                    used_local_names.add(tmp_name)
                    temp_local_bindings.append((bf.spec.name, tmp_name, bf.expr_text))
                    caller_field_expr[bf.spec.name] = tmp_name
            local_sites.append(
                _LocalVarEphemeralSite(
                    local_var_name=var_name,
                    ctor_stmt=ctor_stmt,
                    var_attr_uses=tuple(var_collector.uses),
                    temp_local_bindings=tuple(temp_local_bindings),
                    caller_field_expr=caller_field_expr,
                )
            )
            continue

        outer_attr = _lookup_parent_attr(fn_parents, ctor_call)
        if outer_attr is None:
            raise NeedsInput(
                f"`{wrapper.qualname}(...)` at {caller_file_path}:{ctor_call.lineno} escapes as a bare object.",
                NeededInput.PROOF,
            )
        member_name = outer_attr.attr
        if member_name not in valid_wrapper_attrs:
            raise NeedsInput(
                f"chained wrapper access `.{member_name}` is not a declared member of `{wrapper.qualname}`.",
                NeededInput.PROOF,
            )
        outer_call = _lookup_parent_call(fn_parents, outer_attr)
        if catalog.is_callable_method(member_name) and outer_call is None:
            raise NeedsInput(
                f"chained bound method `{wrapper_simple}(...).{member_name}` escapes without call.",
                NeededInput.PROOF,
            )
        chained_sites.append(
            _ChainedEphemeralSite(
                chained_use=_make_ephemeral_use(outer_attr, fn_parents, member_name),
                caller_field_expr={bf.spec.name: bf.expr_text for bf in bound_fields},
            )
        )

    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    wrapper_parsed = parsed_by_path[wrapper.file_path]
    caller_parsed = parsed_by_path[caller_file_path]
    dest_file_path = caller_file_path
    dest_module_name = caller_module_name
    if caller_file_path != wrapper.file_path:
        wrapper_bindings = _TopLevelBindingsCollector(wrapper_parsed.module_name)
        wrapper_bindings.collect_module(wrapper_parsed.module)
        caller_bindings = _TopLevelBindingsCollector(caller_parsed.module_name)
        caller_bindings.collect_module(caller_parsed.module)
        try:
            _collect_cross_file_imports(
                mixin_node=wrapper.node,
                mixin_module_name=wrapper_parsed.module_name,
                mixin_bindings=wrapper_bindings,
                owner_module_name=caller_parsed.module_name,
                owner_bindings=caller_bindings,
                mixin_name=wrapper_simple,
                owner_name="",
                include_decorators=False,
            )
        except NeedsInput:
            dest_file_path = wrapper.file_path
            dest_module_name = wrapper_parsed.module_name

    dest_parsed = parsed_by_path[dest_file_path]
    dest_bindings = _TopLevelBindingsCollector(dest_parsed.module_name)
    dest_bindings.collect_module(dest_parsed.module)
    dest_taken = set(dest_bindings.all_bound) | _BUILTIN_NAMES
    if dest_file_path == wrapper.file_path:
        dest_taken.discard(wrapper_simple)

    prefix = _to_snake_case(wrapper_simple)
    fn_name_map: dict[str, str] = {}
    used_dest_names = set(dest_taken)
    for mname in catalog.methods:
        is_priv = mname.startswith("_") or prefix.startswith("_")
        base_prefix = prefix.lstrip("_")
        base_mname = mname.lstrip("_")
        cand = f"_{base_prefix}_{base_mname}" if is_priv else f"{base_prefix}_{base_mname}"
        if cand in used_dest_names:
            raise NeedsInput(
                f"lifted function name `{cand}` collides with existing symbol in `{dest_module_name}`.",
                NeededInput.PROOF,
            )
        used_dest_names.add(cand)
        fn_name_map[mname] = cand

    const_name_map: dict[str, str] = {}
    classvar_stmts: list[tuple[str, ast.stmt]] = []
    for idx_b, stmt in enumerate(wrapper.node.body):
        if _is_docstring_or_pass(stmt, idx_b) or _is_empty_slots_stmt(stmt):
            continue
        cname = _statement_name(stmt)
        if cname and cname in catalog.classvar_names:
            cand = f"_{prefix.lstrip('_').upper()}_{cname.lstrip('_')}" if cname in dest_taken else cname
            if cand in used_dest_names:
                raise NeedsInput(
                    f"lifted constant `{cand}` collides with existing symbol in `{dest_module_name}`.",
                    NeededInput.PROOF,
                )
            used_dest_names.add(cand)
            const_name_map[cname] = cand
            classvar_stmts.append((cname, stmt))

    return _EphemeralHelperCollapsePlan(
        wrapper=wrapper,
        caller_file_path=caller_file_path,
        caller_module_name=caller_module_name,
        caller_fn=caller_fn,
        dest_file_path=dest_file_path,
        dest_module_name=dest_module_name,
        field_specs=field_specs,
        catalog=catalog,
        classvar_stmts=tuple(classvar_stmts),
        fn_name_map=fn_name_map,
        const_name_map=const_name_map,
        needed_fields_by_method=needed_fields_by_method,
        local_sites=tuple(local_sites),
        chained_sites=tuple(chained_sites),
        class_attr_uses=tuple(class_attr_uses),
    )


def _discover_single_caller_plan(
    snapshot: CodemodSourceSnapshot,
    wrapper: OverlapClass,
) -> _WrapperCollapsePlan:
    """Prove `wrapper` is a single-caller wrapper and classify it into Mode 1 or Mode 2."""
    registration_reason = _registered_family_refusal_reason(snapshot, wrapper)
    if registration_reason:
        raise NeedsInput(registration_reason, NeededInput.PROOF)
    open_ext_reason = _open_extension_ancestor_refusal_reason(snapshot, wrapper)
    if open_ext_reason:
        raise NeedsInput(open_ext_reason, NeededInput.PROOF)

    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    wrapper_parsed = parsed_by_path[wrapper.file_path]
    wrapper_simple = wrapper.facts.simple_name

    string_ref_reason = _string_import_refusal_reason(
        snapshot, wrapper_parsed.module_name, wrapper_simple
    )
    if string_ref_reason:
        raise NeedsInput(string_ref_reason, NeededInput.PROOF)
    non_direct_reason = _non_direct_import_refusal_reason(
        snapshot,
        {wrapper_parsed.module_name: frozenset({wrapper_simple})},
        {wrapper_simple: wrapper.file_path},
    )
    if non_direct_reason:
        raise NeedsInput(non_direct_reason, NeededInput.PROOF)

    if _module_declares_all_export(wrapper_parsed.module, wrapper_simple):
        raise NeedsInput(
            f"`{wrapper.qualname}` is publicly exported via `__all__` in `{wrapper_parsed.module_name}`.",
            NeededInput.PROOF,
        )

    index = snapshot.overlap_class_index
    if index.descendant_symbols(wrapper.symbol):
        raise NeedsInput(
            f"`{wrapper.qualname}` has subclass(es); use `collapse-mixin` instead.",
            NeededInput.SOURCE_CHANGE,
        )
    if wrapper.node.keywords:
        raise NeedsInput(
            f"`{wrapper.qualname}` declares class header keywords (`metaclass=...` / family kwargs).",
            NeededInput.PROOF,
        )
    for base in wrapper.node.bases:
        if _base_simple_name(base) not in _TRIVIAL_WRAPPER_BASES:
            raise NeedsInput(
                f"`{wrapper.qualname}` inherits non-trivial base `{ast.unparse(base)}`; "
                "collapse-single-caller-wrapper requires a plain leaf wrapper.",
                NeededInput.PROOF,
            )
    for dec in wrapper.node.decorator_list:
        if not _is_dataclass_decorator(dec):
            raise NeedsInput(
                f"`{wrapper.qualname}` carries non-dataclass decorator `@{ast.unparse(dec)}`.",
                NeededInput.PROOF,
            )

    inspector = _WrapperBodyInspector(wrapper_simple)
    inspector.inspect_class(wrapper.node)
    if inspector.has_blocking_body_constructs():
        raise NeedsInput(
            f"`{wrapper.qualname}` uses `super()`, name-mangled attributes, class introspection, or self-construction.",
            NeededInput.PROOF,
        )

    ctor_sites: list[
        tuple[
            str,
            str,
            ast.ClassDef | None,
            ast.FunctionDef | ast.AsyncFunctionDef,
            ast.stmt,
            ast.Call,
        ]
    ] = []
    other_refs: list[tuple[str, PositionedAstNode, ast.AST | None]] = []
    importing_files: list[str] = []
    probe = _WrapperAstProbe()

    for parsed in snapshot.parsed_modules:
        if parsed.file_path == wrapper.file_path:
            imports_by_name = True
            mod_aliases: frozenset[str] = frozenset()
            imports_any = False
        else:
            imports_by_name, mod_aliases, imports_any = _module_aliases_for_target(
                parsed.module,
                parsed.module_name,
                wrapper_parsed.module_name,
                wrapper_simple,
            )
            if imports_any:
                importing_files.append(parsed.file_path)
            if not imports_by_name and not mod_aliases:
                continue
        collector = _ScopedNameRefCollector(
            target_name=wrapper_simple,
            imported_aliases=mod_aliases,
            wrapper_node=wrapper.node if parsed.file_path == wrapper.file_path else None,
        )
        collector.visit(parsed.module)
        for ref_node, enc_cls, enc_fn, parent in collector.occurrences:
            if not imports_by_name and probe.is_name(ref_node):
                continue
            call_node = _call_for_func(parent, ref_node) if parent is not None else None
            if call_node is not None:
                if enc_fn is None:
                    raise NeedsInput(
                        f"`{wrapper.qualname}` is constructed at module/class scope at "
                        f"{parsed.file_path}:{call_node.lineno}.",
                        NeededInput.PROOF,
                    )
                stmt_node = _statement_enclosing_node(enc_fn, call_node)
                if stmt_node is None:
                    raise NeedsInput(
                        f"cannot resolve enclosing statement for `{wrapper.qualname}(...)` at "
                        f"{parsed.file_path}:{call_node.lineno}.",
                        NeededInput.PROOF,
                    )
                ctor_sites.append(
                    (
                        parsed.file_path,
                        parsed.module_name,
                        enc_cls,
                        enc_fn,
                        stmt_node,
                        call_node,
                    )
                )
            else:
                other_refs.append((parsed.file_path, ref_node, parent))

    if not ctor_sites:
        raise NeedsInput(
            f"`{wrapper.qualname}` has 0 construction sites.",
            NeededInput.SOURCE_CHANGE,
        )

    caller_identities = {(cf, fn) for cf, _cm, _ec, fn, _st, _call in ctor_sites}
    if len(caller_identities) != 1:
        raise NeedsInput(
            f"`{wrapper.qualname}` is constructed from {len(caller_identities)} distinct functions/methods; "
            "collapse-single-caller-wrapper requires exactly 1 calling function/method.",
            NeededInput.SOURCE_CHANGE,
        )

    caller_file, caller_mod, enc_cls, caller_fn, first_stmt, first_call = ctor_sites[0]

    extra_importers = [fp for fp in importing_files if fp != caller_file]
    if extra_importers:
        raise NeedsInput(
            f"`{wrapper.qualname}` is imported by non-caller module `{extra_importers[0]}` "
            "(barrel re-export or secondary importer).",
            NeededInput.PROOF,
        )

    is_mode1_shape = False
    mode1_attr = ""
    if len(ctor_sites) == 1 and enc_cls is not None:
        assigned = _single_self_attr_assign(first_stmt, "self")
        if assigned is not None and assigned[1] is first_call:
            is_mode1_shape = True
            mode1_attr = assigned[0]

    ctor_stmt_set = [st for _cf, _cm, _ec, _fn, st, _c in ctor_sites]
    caller_parsed_mod = parsed_by_path[caller_file].module
    caller_mod_parents = _find_parent_map(caller_parsed_mod)
    class_attr_uses: list[_EphemeralUse] = []

    for ref_file, ref_node, parent in other_refs:
        if ref_file == caller_file:
            is_ctor_ann = False
            for st in ctor_stmt_set:
                ann_st = probe.as_ann_assign(st)
                if ann_st is not None and _node_is_inside(ref_node, ann_st.annotation):
                    is_ctor_ann = True
                    break
            if is_ctor_ann:
                continue
            if not is_mode1_shape and parent is not None:
                attr_node = _attr_for_value(parent, ref_node)
                if attr_node is not None:
                    class_attr_uses.append(_make_ephemeral_use(attr_node, caller_mod_parents, attr_node.attr))
                    continue
        raise NeedsInput(
            f"`{wrapper.qualname}` is referenced outside its sole construction at "
            f"{ref_file}:{ref_node.lineno}.",
            NeededInput.SOURCE_CHANGE,
        )

    if is_mode1_shape and enc_cls is not None:
        owner_symbol = f"{caller_mod}.{enc_cls.name}"
        owner = OverlapClass.for_symbol(snapshot, owner_symbol)
        return _build_owner_delegate_plan(
            snapshot=snapshot,
            wrapper=wrapper,
            owner=owner,
            attr_name=mode1_attr,
            ctor_stmt=first_stmt,
            ctor_call=first_call,
            caller_fn=caller_fn,
            inspector=inspector,
        )

    return _build_ephemeral_helper_plan(
        snapshot=snapshot,
        wrapper=wrapper,
        caller_file_path=caller_file,
        caller_module_name=caller_mod,
        caller_fn=caller_fn,
        raw_sites=tuple((st, c) for _cf, _cm, _ec, _fn, st, c in ctor_sites),
        class_attr_uses=tuple(class_attr_uses),
        inspector=inspector,
    )


class _EnclosingScopeLocator(ast.NodeVisitor):
    """Locate the innermost enclosing class and function containing `target_line`."""

    def __init__(self, target_line: int) -> None:
        self.target_line = target_line
        self.enclosing_cls: ast.ClassDef | None = None
        self.enclosing_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if node.lineno <= self.target_line <= _node_end_line(node):
            if self.enclosing_cls is None or node.lineno > self.enclosing_cls.lineno:
                self.enclosing_cls = node
            self.generic_visit(node)

    def _visit_fn(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        if node.lineno <= self.target_line <= _node_end_line(node):
            if self.enclosing_fn is None or node.lineno > self.enclosing_fn.lineno:
                self.enclosing_fn = node
            self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_fn(node)


class _WrapperCallFinder(ast.NodeVisitor):
    """Find all calls targeting `wrapper_simple(...)` or `<mod>.wrapper_simple(...)`."""

    def __init__(self, wrapper_simple: str) -> None:
        self.wrapper_simple = wrapper_simple
        self.calls: list[ast.Call] = []

    def visit_Call(self, node: ast.Call) -> None:
        probe = _WrapperAstProbe()
        if probe.name_id(node.func) == self.wrapper_simple:
            self.calls.append(node)
        else:
            attr = probe.as_attribute(node.func)
            if attr is not None and attr.attr == self.wrapper_simple:
                self.calls.append(node)
        self.generic_visit(node)


class _OwnerAttrPrescreenChecker(ast.NodeVisitor):
    """Fast check that every `self.<attr_name>` in `enclosing_cls` is chained and never reassigned."""

    def __init__(
        self,
        attr_name: str,
        ctor_stmt: ast.stmt,
        parents: Mapping[ast.AST, ast.AST],
    ) -> None:
        self.attr_name = attr_name
        self.ctor_stmt = ctor_stmt
        self.parents = parents
        self.ok = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        if not self.ok:
            return
        probe = _WrapperAstProbe()
        if node.attr == self.attr_name and probe.name_id(node.value) == "self":
            if _node_is_inside(node, self.ctor_stmt) and _NamespaceAstProbe().is_store_ctx(node.ctx):
                self.generic_visit(node)
                return
            if probe.is_write_ctx(node.ctx) or _lookup_parent_attr(self.parents, node) is None:
                self.ok = False
                return
        self.generic_visit(node)


class _LocalVarPrescreenChecker(ast.NodeVisitor):
    """Fast check that every read of `var_name` inside `enclosing_fn` is a valid chained member access."""

    def __init__(
        self,
        var_name: str,
        ctor_stmt: ast.stmt,
        fn_parents: Mapping[ast.AST, ast.AST],
        catalog: _WrapperMemberCatalog,
    ) -> None:
        self.var_name = var_name
        self.ctor_stmt = ctor_stmt
        self.fn_parents = fn_parents
        self.catalog = catalog
        self.ok = True
        self.uses = 0

    def visit_Name(self, node: ast.Name) -> None:
        if not self.ok or node.id != self.var_name:
            return
        probe = _WrapperAstProbe()
        if _node_is_inside(node, self.ctor_stmt) and _NamespaceAstProbe().is_store_ctx(node.ctx):
            return
        if probe.is_write_ctx(node.ctx):
            self.ok = False
            return
        attr_node = _lookup_parent_attr(self.fn_parents, node)
        if attr_node is None or probe.is_write_ctx(attr_node.ctx):
            self.ok = False
            return
        if self.catalog.is_callable_method(attr_node.attr):
            if _lookup_parent_call(self.fn_parents, attr_node) is None:
                self.ok = False
                return
        self.uses += 1


class _NameLoadPresenceProbe(ast.NodeVisitor):
    """Check whether `target_name` appears anywhere inside an expression."""

    def __init__(self, target_name: str) -> None:
        self.target_name = target_name
        self.found = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id == self.target_name:
            self.found = True


def _prescreen_mode2_field_order(
    wrapper_node: ast.ClassDef,
    inspector: _WrapperBodyInspector,
) -> tuple[str, ...] | None:
    """Validate Mode 2 state shape and return field order, or `None` when not collapsible."""
    probe = _WrapperAstProbe()
    if _class_is_dataclass(wrapper_node):
        field_names: list[str] = []
        for stmt in wrapper_node.body:
            ann_stmt = probe.as_ann_assign(stmt)
            if ann_stmt is None:
                continue
            fname = probe.name_id(ann_stmt.target)
            if not fname:
                continue
            if _is_classvar_annotation(ann_stmt.annotation) or _is_kw_only_sentinel(ann_stmt.annotation):
                continue
            field_names.append(fname)
        return tuple(field_names)
    for stmt in wrapper_node.body:
        init_node = probe.as_sync_function(stmt)
        if init_node is None or init_node.name != _INIT_METHOD_NAME:
            continue
        if variadic_parameters(init_node.args):
            return None
        all_pos_init = [*init_node.args.posonlyargs, *init_node.args.args]
        init_self = all_pos_init[0].arg if all_pos_init else "self"
        for idx_is, i_st in enumerate(init_node.body):
            if _is_docstring_or_pass(i_st, idx_is):
                continue
            assigned = _single_self_attr_assign(i_st, init_self)
            if assigned is None:
                return None
            self_probe = _NameLoadPresenceProbe(init_self)
            self_probe.visit(assigned[1])
            if self_probe.found:
                return None
    return tuple(sorted(inspector.init_self_writes))


def screen_single_caller_wrapper_candidate(
    wrapper_node: ast.ClassDef,
    wrapper_module_tree: ast.Module,
    caller_tree: ast.Module,
    caller_lines_of_calls: Sequence[int],
    wrapper_simple: str,
) -> WrapperCollapseMode | None:
    """Fast AST prescreen for `nra query leverage` returning a nominal `WrapperCollapseMode` or `None`."""
    if not caller_lines_of_calls or wrapper_node.keywords:
        return None
    if any(_base_simple_name(b) not in _TRIVIAL_WRAPPER_BASES for b in wrapper_node.bases):
        return None
    if any(not _is_dataclass_decorator(d) for d in wrapper_node.decorator_list):
        return None
    if _module_declares_all_export(wrapper_module_tree, wrapper_simple):
        return None
    inspector = _WrapperBodyInspector(wrapper_simple)
    inspector.inspect_class(wrapper_node)
    if inspector.has_blocking_body_constructs():
        return None
    try:
        catalog = _wrapper_member_catalog(wrapper_node)
    except NeedsInput:
        return None
    if not catalog.methods:
        return None

    locator = _EnclosingScopeLocator(caller_lines_of_calls[0])
    locator.visit(caller_tree)
    enclosing_fn = locator.enclosing_fn
    enclosing_cls = locator.enclosing_cls
    if enclosing_fn is None:
        return None
    fn_end = _node_end_line(enclosing_fn)
    if any(not (enclosing_fn.lineno <= ln <= fn_end) for ln in caller_lines_of_calls):
        return None

    finder = _WrapperCallFinder(wrapper_simple)
    finder.visit(enclosing_fn)
    ctor_calls = finder.calls
    if not ctor_calls:
        return None
    probe = _WrapperAstProbe()
    for c_call in ctor_calls:
        if any(probe.is_starred(a) for a in c_call.args) or CallKeywords.of(c_call.keywords).splats:
            return None

    if len(ctor_calls) == 1 and enclosing_cls is not None:
        first_call = ctor_calls[0]
        stmt = _statement_enclosing_node(enclosing_fn, first_call)
        if stmt is not None:
            assigned = _single_self_attr_assign(stmt, "self")
            if assigned is not None and assigned[1] is first_call:
                attr_name = assigned[0]
                checker = _OwnerAttrPrescreenChecker(attr_name, stmt, _find_parent_map(enclosing_cls))
                checker.visit(enclosing_cls)
                if checker.ok:
                    return OwnerDelegateCollapseMode(attr_name=attr_name)

    if inspector.has_ephemeral_blocking_state() or _class_has_post_init(wrapper_node):
        return None
    for fn_node in catalog.methods.values():
        if any(_decorator_simple_name(d) not in _EPHEMERAL_METHOD_DECORATORS for d in fn_node.decorator_list):
            return None

    field_order = _prescreen_mode2_field_order(wrapper_node, inspector)
    if field_order is None:
        return None
    try:
        _compute_needed_fields_by_method(
            wrapper_simple=wrapper_simple,
            catalog=catalog,
            field_order=field_order,
        )
    except NeedsInput:
        return None

    fn_parents = _find_parent_map(enclosing_fn)
    local_info = _LocalBindingCollector(enclosing_fn)
    allowed_chained = set(catalog.methods) | set(field_order) | set(catalog.classvar_names)
    label = ""
    for c_call in ctor_calls:
        stmt = _statement_enclosing_node(enclosing_fn, c_call)
        if stmt is None:
            return None
        var_assign = _single_var_assign(stmt)
        if var_assign is not None and var_assign[1] is c_call:
            var_name = var_assign[0]
            if local_info.is_unsafe_single_binding(var_name):
                return None
            v_check = _LocalVarPrescreenChecker(var_name, stmt, fn_parents, catalog)
            v_check.visit(enclosing_fn)
            if not v_check.ok or v_check.uses == 0:
                return None
            label = label or var_name
            continue
        oattr = _lookup_parent_attr(fn_parents, c_call)
        if oattr is None or oattr.attr not in allowed_chained:
            return None
        if catalog.is_callable_method(oattr.attr):
            if _lookup_parent_call(fn_parents, oattr) is None:
                return None
        label = label or oattr.attr

    return EphemeralHelperCollapseMode(binding_label=label or wrapper_simple)


@dataclass(frozen=True, kw_only=True)
class CollapseSingleCallerWrapperOperation(RepositorySourceReprovedOperation):
    """Collapse a single-caller wrapper/stage/helper class onto its sole owner or module functions."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        wrapper = OverlapClass.require(snapshot, self.target)
        plan = _discover_single_caller_plan(snapshot, wrapper)
        rationale = self.rationale_text(
            f"Collapses single-caller wrapper `{wrapper.qualname}` onto its sole owner / module functions "
            f"and deletes `{wrapper.qualname}` (Paper 1 Thm 4.6)."
        )
        return plan.build_edits(snapshot, rationale)


def _strip_leading_docstring(
    owner: ast.FunctionDef | ast.AsyncFunctionDef,
) -> list[ast.stmt]:
    body = list(owner.body)
    if ast.get_docstring(owner, clean=False) is not None:
        return body[1:]
    return body


class _TowerStmtProbe(ast.NodeVisitor):
    """AST visitor classifying statements and expressions for wrapper-tower collapse."""

    def __init__(self) -> None:
        self._import_node: ast.Import | ast.ImportFrom | None = None
        self._import_from_node: ast.ImportFrom | None = None
        self._value_expr: ast.expr | None = None
        self._expr_stmt_value: ast.expr | None = None
        self._attribute_node: ast.Attribute | None = None
        self._class_def_node: ast.ClassDef | None = None

    def as_import(self, stmt: ast.stmt) -> ast.Import | ast.ImportFrom | None:
        self._import_node = None
        self.visit(stmt)
        return self._import_node

    def as_import_from(self, stmt: ast.stmt) -> ast.ImportFrom | None:
        self._import_from_node = None
        self.visit(stmt)
        return self._import_from_node

    def forwarder_value(self, stmt: ast.stmt) -> ast.expr | None:
        self._value_expr = None
        self.visit(stmt)
        return self._value_expr

    def expr_stmt_value(self, stmt: ast.stmt) -> ast.expr | None:
        self._expr_stmt_value = None
        self.visit(stmt)
        return self._expr_stmt_value

    def as_attribute(self, node: ast.AST) -> ast.Attribute | None:
        self._attribute_node = None
        self.visit(node)
        return self._attribute_node

    def as_class_def(self, node: ast.AST) -> ast.ClassDef | None:
        self._class_def_node = None
        self.visit(node)
        return self._class_def_node

    def visit_Import(self, node: ast.Import) -> None:
        self._import_node = node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        self._import_node = node
        self._import_from_node = node

    def visit_Return(self, node: ast.Return) -> None:
        self._value_expr = node.value

    def visit_Expr(self, node: ast.Expr) -> None:
        self._value_expr = node.value
        self._expr_stmt_value = node.value

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._attribute_node = node

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._class_def_node = node


def _self_attr_name(expr: ast.expr) -> str | None:
    pair = _WrapperAstProbe().simple_attr(expr)
    if pair is None or pair[0] != "self":
        return None
    return pair[1]


def _forwarded_attr_if_pure_forwarder(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    provider_methods: frozenset[str],
) -> str | None:
    """Return `self.<attr>` name if `node` is a single-statement forwarder to a provider method."""
    if node.name not in provider_methods or node.decorator_list:
        return None
    body = _strip_leading_docstring(node)
    if len(body) != 1:
        return None
    stmt_probe = _TowerStmtProbe()
    value = stmt_probe.forwarder_value(body[0])
    if value is None:
        return None
    call = _WrapperAstProbe().as_call(value)
    if call is None:
        return None
    func_attr = stmt_probe.as_attribute(call.func)
    if func_attr is None or func_attr.attr != node.name:
        return None
    return _self_attr_name(func_attr.value)


def _is_zero_arg_signature(args: ast.arguments) -> bool:
    if len(args.posonlyargs) + len(args.args) != 1:
        return False
    return not any((args.vararg, args.kwonlyargs, args.kwarg))


def _is_super_init_stmt(stmt: ast.stmt) -> bool:
    stmt_probe = _TowerStmtProbe()
    ast_probe = _WrapperAstProbe()
    expr = stmt_probe.expr_stmt_value(stmt)
    if expr is None:
        return False
    call = ast_probe.as_call(expr)
    if call is None:
        return False
    if call.args or call.keywords:
        return False
    func_attr = stmt_probe.as_attribute(call.func)
    if func_attr is None or func_attr.attr != "__init__":
        return False
    recv = ast_probe.as_call(func_attr.value)
    if recv is None or ast_probe.name_id(recv.func) != "super":
        return False
    return not recv.args and not recv.keywords


def _is_provider_assign_stmt(
    stmt: ast.stmt,
    provider_names: frozenset[str],
    forwarded_attrs: frozenset[str],
) -> bool:
    ast_probe = _WrapperAstProbe()
    assign = ast_probe.as_assign(stmt)
    if assign is None or len(assign.targets) != 1:
        return False
    attr = _self_attr_name(assign.targets[0])
    if attr not in forwarded_attrs:
        return False
    call = ast_probe.as_call(assign.value)
    if call is None or ast_probe.name_id(call.func) not in provider_names:
        return False
    return not call.args and not call.keywords


def _is_zero_arg_provider_init(
    node: ast.FunctionDef | ast.AsyncFunctionDef,
    provider_names: frozenset[str],
    forwarded_attrs: frozenset[str],
) -> bool:
    """Return True if `__init__(self)` only calls `super().__init__()` and instantiates providers."""
    if node.name != "__init__" or node.decorator_list:
        return False
    if not _is_zero_arg_signature(node.args):
        return False
    body = _strip_leading_docstring(node)
    if not body:
        return False
    saw_provider_assign = False
    for stmt in body:
        if _is_super_init_stmt(stmt):
            continue
        if _is_provider_assign_stmt(stmt, provider_names, forwarded_attrs):
            saw_provider_assign = True
            continue
        return False
    return saw_provider_assign


def _import_insertion_line(tree: ast.Module) -> int:
    """Return 1-indexed line after module docstring, __future__ imports, and top-level imports."""
    has_doc = ast.get_docstring(tree, clean=False) is not None
    insert_after = 0
    probe = _TowerStmtProbe()
    for idx, stmt in enumerate(tree.body):
        is_header = (idx == 0 and has_doc) or probe.as_import(stmt) is not None
        if not is_header:
            break
        end_line = stmt.end_lineno or 0
        if end_line > insert_after:
            insert_after = end_line
    return insert_after


def _prune_deleted_class_imports(
    tree: ast.Module,
    deleted_names: frozenset[str],
) -> list[tuple[int, int, str]]:
    """Return line replacements pruning top-level imports of deleted intermediate wrapper classes."""
    edits: list[tuple[int, int, str]] = []
    if not deleted_names:
        return edits
    probe = _TowerStmtProbe()
    for stmt in tree.body:
        imp = probe.as_import_from(stmt)
        if imp is None:
            continue
        end_line = imp.end_lineno or 0
        if not end_line:
            continue
        kept = [
            alias
            for alias in imp.names
            if (alias.asname or alias.name) not in deleted_names
        ]
        if len(kept) == len(imp.names):
            continue
        if not kept:
            edits.append((imp.lineno - 1, end_line, ""))
        else:
            dots = "." * imp.level
            mod = imp.module or ""
            names_str = ", ".join(
                f"{a.name} as {a.asname}" if a.asname else a.name for a in kept
            )
            edits.append((imp.lineno - 1, end_line, f"from {dots}{mod} import {names_str}\n"))
    return edits


def _collect_imported_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    probe = _TowerStmtProbe()
    for stmt in tree.body:
        imp = probe.as_import(stmt)
        if imp is not None:
            for alias in imp.names:
                names.add(alias.asname or alias.name)
    return names


def _find_class_def_at_line(tree: ast.Module, line: int, name: str) -> ast.ClassDef | None:
    probe = _TowerStmtProbe()
    for node in ast.walk(tree):
        cls_node = probe.as_class_def(node)
        if cls_node is None:
            continue
        if cls_node.name == name and cls_node.lineno == line:
            return cls_node
    return None


def _rewrite_class_header_bases(
    lines: list[str],
    cls_node: ast.ClassDef,
    new_base_names: tuple[str, ...],
) -> tuple[int, int, str]:
    """Return `(start_idx, end_idx, replacement)` rewriting a class header's base list."""
    start_idx = cls_node.lineno - 1
    end_idx = start_idx + 1
    header_chunk = lines[start_idx]
    while not header_chunk.rstrip().endswith(":") and end_idx < len(lines):
        header_chunk += lines[end_idx]
        end_idx += 1
    indent = header_chunk[: len(header_chunk) - len(header_chunk.lstrip())]
    bases_str = ", ".join(new_base_names)
    return start_idx, end_idx, f"{indent}class {cls_node.name}({bases_str}):\n"


class CollapseWrapperTowerOperation(RepositorySourceReprovedOperation):
    """Collapse a Figure 10(a) compound-named wrapper tower into one flat MI class."""

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        leaf_cls = OverlapClass.require(snapshot, self.target)
        verdicts = snapshot.class_overlap_verdicts
        candidates = find_wrapper_tower_candidates(
            verdicts.class_index,
            class_uses=verdicts.uses,
            declared_c3=verdicts,
        )
        matched = next((c for c in candidates if c.leaf.symbol == leaf_cls.symbol), None)
        if matched is None:
            raise NeedsInput(
                f"Class `{leaf_cls.qualname}` is not the leaf of a proven compound wrapper tower."
            )

        flat_records = (matched.base, *matched.matched_providers)
        flat_base_names = tuple(rec.simple_name for rec in flat_records)
        provider_names = frozenset(rec.simple_name for rec in matched.matched_providers)
        provider_methods = frozenset(
            m
            for prov in matched.matched_providers
            for m in prov.method_names
            if not (m.startswith("__") and m.endswith("__"))
        )
        deleted_inter_names = frozenset(inter.simple_name for inter in matched.intermediate_wrappers)
        inter_names = ", ".join(inter.simple_name for inter in matched.intermediate_wrappers)
        rationale = self.rationale_text(
            f"Collapses wrapper tower `{matched.base.simple_name} -> {inter_names} -> "
            f"{matched.leaf.simple_name}` into flat MI `class {matched.leaf.simple_name}"
            f"({', '.join(flat_base_names)})` and deletes {len(matched.intermediate_wrappers)} "
            f"intermediate wrapper(s) (Paper 1 Fig. 10, Thm 4.6)."
        )

        leaf_path = Path(matched.leaf.file_path)
        by_file_removals: dict[Path, list[tuple[int, int]]] = {}
        for inter in matched.intermediate_wrappers:
            inter_path = Path(inter.file_path)
            inter_tree = ast.parse(snapshot.sources_by_file_path[str(inter_path)])
            inter_node = _find_class_def_at_line(inter_tree, inter.line, inter.simple_name)
            inter_end = (inter_node.end_lineno or 0) if inter_node is not None else 0
            if inter_node is None or not inter_end:
                raise NeedsInput(
                    f"Could not locate AST span for intermediate wrapper `{inter.qualname}`."
                )
            start_0 = (
                min((d.lineno for d in inter_node.decorator_list), default=inter_node.lineno) - 1
            )
            by_file_removals.setdefault(inter_path, []).append((start_0, inter_end))

        leaf_tree = ast.parse(snapshot.sources_by_file_path[str(leaf_path)])
        leaf_node = _find_class_def_at_line(leaf_tree, matched.leaf.line, matched.leaf.simple_name)
        leaf_end = (leaf_node.end_lineno or 0) if leaf_node is not None else 0
        if leaf_node is None or not leaf_end:
            raise NeedsInput(
                f"Could not locate AST span for leaf class `{matched.leaf.qualname}`."
            )

        probe = _WrapperAstProbe()
        forwarded_attrs: set[str] = set()
        kept_body_nodes: list[ast.stmt] = []
        leaf_removals = by_file_removals.setdefault(leaf_path, [])
        for stmt in leaf_node.body:
            fn = probe.as_function(stmt)
            if fn is not None:
                attr = _forwarded_attr_if_pure_forwarder(fn, provider_methods)
                if attr is not None:
                    forwarded_attrs.add(attr)
                    stmt_end = stmt.end_lineno or 0
                    if stmt_end:
                        leaf_removals.append((stmt.lineno - 1, stmt_end))
                    continue
            kept_body_nodes.append(stmt)

        final_kept_nodes: list[ast.stmt] = []
        forwarded_attr_set = frozenset(forwarded_attrs)
        for stmt in kept_body_nodes:
            fn = probe.as_function(stmt) if forwarded_attr_set else None
            if fn is not None and _is_zero_arg_provider_init(
                fn, provider_names, forwarded_attr_set
            ):
                stmt_end = stmt.end_lineno or 0
                if stmt_end:
                    leaf_removals.append((stmt.lineno - 1, stmt_end))
                continue
            final_kept_nodes.append(stmt)

        missing_imports: list[str] = []
        existing_imported_names = _collect_imported_names(leaf_tree)
        for rec in flat_records:
            if rec.file_path != matched.leaf.file_path and rec.simple_name not in existing_imported_names:
                missing_imports.append(f"from {rec.module_name} import {rec.simple_name}\n")
                existing_imported_names.add(rec.simple_name)

        edits: list[NominalSourceEdit] = []
        touched_paths = sorted(set(by_file_removals.keys()) | {leaf_path})
        for fpath in touched_paths:
            orig_src = snapshot.sources_by_file_path[str(fpath)]
            lines = orig_src.splitlines(keepends=True)
            replacements: list[tuple[int, int, str]] = [
                (s, e, "") for s, e in by_file_removals.get(fpath, [])
            ]
            if fpath == leaf_path:
                replacements.extend(_prune_deleted_class_imports(leaf_tree, deleted_inter_names))
                h_start, h_end, h_text = _rewrite_class_header_bases(lines, leaf_node, flat_base_names)
                if not final_kept_nodes:
                    indent = lines[h_start][: len(lines[h_start]) - len(lines[h_start].lstrip())]
                    h_text = f"{h_text}{indent}    pass\n"
                replacements.append((h_start, h_end, h_text))
                if missing_imports:
                    ins = _import_insertion_line(leaf_tree)
                    replacements.append((ins, ins, "".join(missing_imports)))

            replacements.sort(key=lambda r: (r[0], r[1]), reverse=True)
            new_lines = list(lines)
            for s, e, text in replacements:
                new_lines[s:e] = [text] if text else []
            new_src = re.sub(r"\n{3,}", "\n\n", "".join(new_lines)).lstrip("\n")
            if new_src and not new_src.endswith("\n"):
                new_src += "\n"
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=str(fpath),
                    start_line=1,
                    end_line=max(len(lines), 1),
                    replacement_lines=tuple(new_src.splitlines(keepends=True)),
                    rationale=rationale,
                )
            )
        return tuple(edits)
