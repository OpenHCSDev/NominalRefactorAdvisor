"""Collapse stateless shadow-enum strategy hierarchies directly onto their mirrored Enum.

Paper1 Theorem 4.8 / IMPL-2: an `AutoRegisterMeta` / `KeyedAutoRegistry` / `ABC` strategy
hierarchy whose concrete leaves map 1:1 onto an existing `Enum` via a class attribute
restates the Enum's nominal cases across `N + 1` extra classes and a lookup registry.

`CollapseShadowEnumStrategyOperation` (`collapse-shadow-enum-strategy`):
1. Proves the target class is the root of a same-file stateless shadow-enum strategy
   hierarchy mirroring an `Enum` in the same module (zero `__init__`/`__new__`/`__post_init__`,
   zero stored dataclass fields, zero `self.<attr> = ...` mutations, zero `super()` or
   `type(self)` introspection, and bijective leaf -> Enum member key bindings).
2. Proves every reference to the strategy hierarchy (and any backing module-level
   dispatch map) across the scanned repository (and `--with` sibling repos) is a
   lookup call (`Base.for_*(expr)`, `Base.for_enum_member(expr)`,
   `Base.__registry__[expr]()`, `_MAP[expr]`, `_MAP[expr]()`) or a type annotation
   referencing `Base`.
3. Folds all shared base/intermediate methods, read-only per-leaf `ClassVar` data
   attributes (as `@property`), and leaf-dispatched methods directly onto the `Enum`
   using `EnumClass.MEMBER` dispatch tables, rewrites lookup expressions directly to `expr`,
   rewrites `Base` annotations to the `Enum`, cleans up imports of deleted strategy
   classes, and deletes the shadow hierarchy and dead registry map with zero `TIME-3` shims.
"""

from __future__ import annotations

import ast
import textwrap
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import (
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    kwarg_parameters,
    optional_values,
    statement_start_line,
    vararg_parameters,
)
from nominal_refactor_advisor.ast_projection import CallKeywords, ShallowAstNodeProbe
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _CollapseAstProbe,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _non_direct_import_refusal_reason,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.collapse_namespace_class import _NamespaceAstProbe
from nominal_refactor_advisor.refactors.collapse_protocol import (
    _AllExportFinder,
    _import_from_remaining_line,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _import_from_matches_module,
)
from nominal_refactor_advisor.refactors.sibling_override_block import (
    MethodBindingKind,
    _DECORATOR_BINDINGS,
)
from nominal_refactor_advisor.registration_facets import _string_constant

_ENUM_BASE_NAMES: frozenset[str] = frozenset({"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag"})
_ALLOWED_ROOT_BASES: frozenset[str] = frozenset(
    {"ABC", "Generic", "EnumKeyedStrategyMixin", "KeyedAutoRegistry", "object"}
)
_ALLOWED_ROOT_METACLASSES: frozenset[str] = frozenset({"AutoRegisterMeta", "ABCMeta"})
_FORBIDDEN_STATE_DUNDERS: frozenset[str] = frozenset(
    {"__init__", "__new__", "__post_init__", "__setattr__", "__delattr__", "__getattr__"}
)
_REGISTRY_METADATA_ATTRS: frozenset[str] = frozenset(
    {
        "__slots__",
        "__registry__",
        "__registry_key__",
        "__enum_member_attr__",
        "__skip_if_no_key__",
        "__allow_duplicate_keys__",
        "_registry",
    }
)
_ENUM_RESERVED_NAMES: frozenset[str] = frozenset({"name", "value"})
_ENUM_VALUE_ATTR_NAMES: frozenset[str] = frozenset({"value"})
_ABSTRACTMETHOD_NAMES: frozenset[str] = frozenset({"abstractmethod", "abc.abstractmethod"})
_ABSTRACT_DECORATOR_LINES: frozenset[str] = frozenset({"@abstractmethod", "@abc.abstractmethod"})
_CLASSMETHOD_BINDING = _DECORATOR_BINDINGS["classmethod"]
_STATICMETHOD_BINDING = _DECORATOR_BINDINGS["staticmethod"]
_REGISTRY_ITER_METHODS: frozenset[str] = frozenset({"items", "values"})
_SELF_INTROSPECTION_ATTRS: frozenset[str] = frozenset({"__class__", "__dict__"})
_EXHAUSTIVE_CMP_NAMES: frozenset[str] = frozenset({"set"})
_SUPER_FUNC_NAMES: frozenset[str] = frozenset({"super"})
_TYPE_FUNC_NAMES: frozenset[str] = frozenset({"type"})
_ENUM_LOOKUP_ATTR_NAMES: frozenset[str] = frozenset({"for_enum_member"})
_COLLAPSE_PROBE = _CollapseAstProbe()
_NAMESPACE_PROBE = _NamespaceAstProbe()


class _ShadowEnumAstProbe(ShallowAstNodeProbe):
    """Single-level AST dispatch probe for shadow-enum strategy inspection (zero isinstance/match)."""

    def __init__(self) -> None:
        self._assign: ast.Assign | None = None
        self._ann_assign: ast.AnnAssign | None = None
        self._attr: ast.Attribute | None = None
        self._call: ast.Call | None = None
        self._cls: ast.ClassDef | None = None
        self._compare: ast.Compare | None = None
        self._constant: ast.Constant | None = None
        self._dict: ast.Dict | None = None
        self._dict_comp: ast.DictComp | None = None
        self._expr: ast.Expr | None = None
        self._fn: ast.FunctionDef | ast.AsyncFunctionDef | None = None
        self._if: ast.If | None = None
        self._name: ast.Name | None = None
        self._return: ast.Return | None = None
        self._subscript: ast.Subscript | None = None
        self._async_fn: bool = False
        self._pass_stmt: bool = False
        self._raise_stmt: bool = False
        self._not_eq_op: bool = False
        self._is_op: bool = False
        self._precedence_safe: bool = False
        self._needs_parens: bool = False
        self._impure_expr: bool = False
        self._yield_node: bool = False
        self._nested_scope: bool = False
        self._lineno: int | None = None

    def visit_Assign(self, node: ast.Assign) -> None:
        self._assign = node
        self._lineno = node.lineno

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._ann_assign = node
        self._lineno = node.lineno

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self._attr = node
        self._precedence_safe = True
        self._needs_parens = True
        self._lineno = node.lineno

    def visit_BinOp(self, node: ast.BinOp) -> None:
        self._needs_parens = True
        self._lineno = node.lineno

    def visit_Call(self, node: ast.Call) -> None:
        self._call = node
        self._precedence_safe = True
        self._needs_parens = True
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self._cls = node
        self._nested_scope = True
        self._lineno = node.lineno

    def visit_Compare(self, node: ast.Compare) -> None:
        self._compare = node
        self._lineno = node.lineno

    def visit_Constant(self, node: ast.Constant) -> None:
        self._constant = node
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_Dict(self, node: ast.Dict) -> None:
        self._dict = node
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_DictComp(self, node: ast.DictComp) -> None:
        self._dict_comp = node
        self._precedence_safe = True
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_Await(self, node: ast.Await) -> None:
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> None:
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._impure_expr = True
        self._nested_scope = True
        self._lineno = node.lineno

    def visit_ListComp(self, node: ast.ListComp) -> None:
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_NamedExpr(self, node: ast.NamedExpr) -> None:
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_SetComp(self, node: ast.SetComp) -> None:
        self._impure_expr = True
        self._lineno = node.lineno

    def visit_Yield(self, node: ast.Yield) -> None:
        self._impure_expr = True
        self._yield_node = True
        self._lineno = node.lineno

    def visit_YieldFrom(self, node: ast.YieldFrom) -> None:
        self._impure_expr = True
        self._yield_node = True
        self._lineno = node.lineno

    def visit_Expr(self, node: ast.Expr) -> None:
        self._expr = node
        self._lineno = node.lineno

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._fn = node
        self._nested_scope = True
        self._lineno = node.lineno

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._fn = node
        self._async_fn = True
        self._nested_scope = True
        self._lineno = node.lineno

    def visit_If(self, node: ast.If) -> None:
        self._if = node
        self._lineno = node.lineno

    def visit_Is(self, node: ast.Is) -> None:
        del node
        self._is_op = True

    def visit_List(self, node: ast.List) -> None:
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_Name(self, node: ast.Name) -> None:
        self._name = node
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_NotEq(self, node: ast.NotEq) -> None:
        del node
        self._not_eq_op = True

    def visit_Pass(self, node: ast.Pass) -> None:
        self._pass_stmt = True
        self._lineno = node.lineno

    def visit_Raise(self, node: ast.Raise) -> None:
        self._raise_stmt = True
        self._lineno = node.lineno

    def visit_Return(self, node: ast.Return) -> None:
        self._return = node
        self._lineno = node.lineno

    def visit_Set(self, node: ast.Set) -> None:
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_Subscript(self, node: ast.Subscript) -> None:
        self._subscript = node
        self._precedence_safe = True
        self._needs_parens = True
        self._lineno = node.lineno

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self._precedence_safe = True
        self._lineno = node.lineno

    def visit_UnaryOp(self, node: ast.UnaryOp) -> None:
        self._needs_parens = True
        self._lineno = node.lineno

    @classmethod
    def _scan(cls, node: ast.AST) -> _ShadowEnumAstProbe:
        p = cls()
        p.visit(node)
        return p

    @classmethod
    def as_assign(cls, node: ast.AST) -> ast.Assign | None:
        return cls._scan(node)._assign

    @classmethod
    def as_ann_assign(cls, node: ast.AST) -> ast.AnnAssign | None:
        return cls._scan(node)._ann_assign

    @classmethod
    def as_attr(cls, node: ast.AST) -> ast.Attribute | None:
        return cls._scan(node)._attr

    @classmethod
    def as_call(cls, node: ast.AST) -> ast.Call | None:
        return cls._scan(node)._call

    @classmethod
    def as_class(cls, node: ast.AST) -> ast.ClassDef | None:
        return cls._scan(node)._cls

    @classmethod
    def as_compare(cls, node: ast.AST) -> ast.Compare | None:
        return cls._scan(node)._compare

    @classmethod
    def as_constant(cls, node: ast.AST) -> ast.Constant | None:
        return cls._scan(node)._constant

    @classmethod
    def as_dict(cls, node: ast.AST) -> ast.Dict | None:
        return cls._scan(node)._dict

    @classmethod
    def as_dict_comp(cls, node: ast.AST) -> ast.DictComp | None:
        return cls._scan(node)._dict_comp

    @classmethod
    def as_expr(cls, node: ast.AST) -> ast.Expr | None:
        return cls._scan(node)._expr

    @classmethod
    def as_function(cls, node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        return cls._scan(node)._fn

    @classmethod
    def is_impure_expr_node(cls, node: ast.AST) -> bool:
        return cls._scan(node)._impure_expr

    @classmethod
    def is_yield_node(cls, node: ast.AST) -> bool:
        return cls._scan(node)._yield_node

    @classmethod
    def is_nested_scope(cls, node: ast.AST) -> bool:
        return cls._scan(node)._nested_scope

    @classmethod
    def as_if(cls, node: ast.AST) -> ast.If | None:
        return cls._scan(node)._if

    @classmethod
    def as_name(cls, node: ast.AST) -> ast.Name | None:
        return cls._scan(node)._name

    @classmethod
    def as_return(cls, node: ast.AST) -> ast.Return | None:
        return cls._scan(node)._return

    @classmethod
    def as_subscript(cls, node: ast.AST) -> ast.Subscript | None:
        return cls._scan(node)._subscript

    @classmethod
    def is_async_fn(cls, node: ast.AST) -> bool:
        return cls._scan(node)._async_fn

    @classmethod
    def is_pass(cls, node: ast.AST) -> bool:
        return cls._scan(node)._pass_stmt

    @classmethod
    def is_raise(cls, node: ast.AST) -> bool:
        return cls._scan(node)._raise_stmt

    @classmethod
    def is_not_eq(cls, node: ast.AST) -> bool:
        return cls._scan(node)._not_eq_op

    @classmethod
    def is_is_op(cls, node: ast.AST) -> bool:
        return cls._scan(node)._is_op

    @classmethod
    def is_precedence_safe(cls, node: ast.AST) -> bool:
        return cls._scan(node)._precedence_safe

    @classmethod
    def needs_parent_parens(cls, node: ast.AST) -> bool:
        return cls._scan(node)._needs_parens

    @classmethod
    def lineno_of(cls, node: ast.AST) -> int | None:
        return cls._scan(node)._lineno


def _has_exact_pos_args(call: ast.Call, count: int) -> bool:
    return len(call.args) == count and not call.keywords


def _is_single_op_compare(cmp_node: ast.Compare) -> bool:
    return len(cmp_node.ops) == 1 and len(cmp_node.comparators) == 1


class _SubtreeNameCollector(ast.NodeVisitor):
    """Collect every `ast.Name` node inside an AST subtree."""

    def __init__(self) -> None:
        self.names: list[ast.Name] = []

    def visit_Name(self, node: ast.Name) -> None:
        self.names.append(node)

    @classmethod
    def collect(cls, node: ast.AST) -> tuple[ast.Name, ...]:
        collector = cls()
        collector.visit(node)
        return tuple(collector.names)


class _ClassDefCollector(ast.NodeVisitor):
    """Collect every `ast.ClassDef` inside a module."""

    def __init__(self) -> None:
        self.classes: list[ast.ClassDef] = []

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node)
        self.generic_visit(node)

    @classmethod
    def collect(cls, tree: ast.Module) -> tuple[ast.ClassDef, ...]:
        collector = cls()
        collector.visit(tree)
        return tuple(collector.classes)


@dataclass(frozen=True)
class _CharSpanEdit:
    start: int
    end: int
    replacement: str


@dataclass(frozen=True)
class _ClassRecord:
    """One class definition inside the target module (derives name/end_line from `cls_node`)."""

    cls_node: ast.ClassDef
    owner_qualname: str
    enclosing_qualname: str
    first_line: int
    indent_prefix: str

    @property
    def simple_name(self) -> str:
        return self.cls_node.name

    @property
    def last_line(self) -> int:
        ends = end_line_numbers(self.cls_node)
        return ends[0] if ends else self.cls_node.lineno


@dataclass(frozen=True)
class _LookupMethodSpec:
    param_name: str
    attr_suffix: str = ""

    def matches_keyword(self, keyword_name: str) -> bool:
        if not self.param_name:
            return True
        return keyword_name == self.param_name


@dataclass(frozen=True)
class _FoldedShadowEnumPlan:
    source_path: str
    source_module: str
    base_record: _ClassRecord
    enum_record: _ClassRecord
    key_attribute: str
    intermediate_records: tuple[_ClassRecord, ...]
    leaf_records: tuple[tuple[_ClassRecord, str], ...]
    deleted_line_spans: tuple[tuple[int, int], ...]
    folded_methods_source: str
    source_char_edits: tuple[_CharSpanEdit, ...]
    other_file_replacements: Mapping[str, str]


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _ast_span_offsets(
    node: ast.expr | ast.stmt,
    line_offsets: Sequence[int],
    source: str,
) -> tuple[int, int] | None:
    end_lines = end_line_numbers(node)
    end_cols = end_column_offsets(node)
    if not end_lines or not end_cols:
        return None
    end_lineno = end_lines[0]
    end_col = end_cols[0]
    start_line_idx = node.lineno - 1
    end_line_idx = end_lineno - 1
    if start_line_idx < 0 or end_line_idx >= len(line_offsets) - 1:
        return None
    start_line_text = source[line_offsets[start_line_idx] : line_offsets[start_line_idx + 1]]
    end_line_text = source[line_offsets[end_line_idx] : line_offsets[end_line_idx + 1]]
    start_char = len(start_line_text.encode("utf-8")[: node.col_offset].decode("utf-8"))
    end_char = len(end_line_text.encode("utf-8")[:end_col].decode("utf-8"))
    return (
        line_offsets[start_line_idx] + start_char,
        line_offsets[end_line_idx] + end_char,
    )


def _apply_char_edits(source: str, edits: Sequence[_CharSpanEdit]) -> str:
    if not edits:
        return source
    ordered = sorted(edits, key=lambda item: (item.start, item.end))
    for prev, curr in zip(ordered, ordered[1:]):
        if prev.end > curr.start:
            raise ValueError("overlapping shadow-enum source rewrite spans")
    out: list[str] = []
    cursor = 0
    for edit in ordered:
        out.append(source[cursor : edit.start])
        out.append(edit.replacement)
        cursor = edit.end
    out.append(source[cursor:])
    return "".join(out)


def _node_dotted_tail(node: ast.expr) -> str | None:
    name_node = _ShadowEnumAstProbe.as_name(node)
    if name_node is not None:
        return name_node.id
    attr_node = _ShadowEnumAstProbe.as_attr(node)
    if attr_node is not None:
        return attr_node.attr
    sub_node = _ShadowEnumAstProbe.as_subscript(node)
    if sub_node is not None:
        return _node_dotted_tail(sub_node.value)
    return None


def _node_qual_chain(node: ast.expr) -> tuple[str, ...] | None:
    parts: list[str] = []
    cur: ast.expr | None = node
    while cur is not None:
        name_node = _ShadowEnumAstProbe.as_name(cur)
        if name_node is not None:
            parts.append(name_node.id)
            cur = None
            continue
        attr_node = _ShadowEnumAstProbe.as_attr(cur)
        if attr_node is not None:
            parts.append(attr_node.attr)
            cur = attr_node.value
            continue
        return None
    parts.reverse()
    return tuple(parts)


def _is_enum_class_def(cls_node: ast.ClassDef) -> bool:
    return any(_node_dotted_tail(base) in _ENUM_BASE_NAMES for base in cls_node.bases)


def _is_docstring_stmt(stmt: ast.stmt) -> str | None:
    expr_stmt = _ShadowEnumAstProbe.as_expr(stmt)
    if expr_stmt is None:
        return None
    return _string_constant(expr_stmt.value)


def _is_ellipsis_stmt(stmt: ast.stmt) -> bool:
    expr_stmt = _ShadowEnumAstProbe.as_expr(stmt)
    if expr_stmt is None:
        return False
    const_node = _ShadowEnumAstProbe.as_constant(expr_stmt.value)
    if const_node is None:
        return False
    return const_node.value is Ellipsis


def _extract_docstring(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str | None:
    if not node.body:
        return None
    return _is_docstring_stmt(node.body[0])


def _statements_without_docstring(body: Sequence[ast.stmt]) -> tuple[ast.stmt, ...]:
    if not body:
        return ()
    if _is_docstring_stmt(body[0]) is not None:
        return tuple(body[1:])
    return tuple(body)


def _is_placeholder_body(body: Sequence[ast.stmt]) -> bool:
    stmts = _statements_without_docstring(body)
    if not stmts:
        return True
    if len(stmts) != 1:
        return False
    first = stmts[0]
    if _ShadowEnumAstProbe.is_pass(first):
        return True
    if _is_ellipsis_stmt(first):
        return True
    return _ShadowEnumAstProbe.is_raise(first)


def _method_binding_kind(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> MethodBindingKind | None:
    for dec in fn.decorator_list:
        tail = _node_dotted_tail(dec)
        if tail is not None and tail in _DECORATOR_BINDINGS:
            return _DECORATOR_BINDINGS[tail]
    return None


def _is_abstract_method_def(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        chain = _node_qual_chain(dec)
        if chain is not None and ".".join(chain) in _ABSTRACTMETHOD_NAMES:
            return True
    return False


def _enum_member_names_ordered(cls_node: ast.ClassDef) -> tuple[str, ...]:
    members: list[str] = []
    for stmt in cls_node.body:
        name = _single_target_assign_name(stmt)
        if name is None or name.startswith("_"):
            continue
        if name not in members:
            members.append(name)
    return tuple(members)


def _single_target_assign_name(stmt: ast.stmt) -> str | None:
    assign_node = _ShadowEnumAstProbe.as_assign(stmt)
    if assign_node is not None:
        targets = assign_node.targets
        if len(targets) != 1:
            return None
        return _COLLAPSE_PROBE.name_id(targets[0])
    ann_node = _ShadowEnumAstProbe.as_ann_assign(stmt)
    if ann_node is not None:
        if not optional_values(ann_node):
            return None
        return _COLLAPSE_PROBE.name_id(ann_node.target)
    return None


def _single_target_assign_pair(stmt: ast.stmt) -> tuple[str, ast.expr] | None:
    assign_node = _ShadowEnumAstProbe.as_assign(stmt)
    if assign_node is not None:
        targets = assign_node.targets
        if len(targets) != 1:
            return None
        name = _COLLAPSE_PROBE.name_id(targets[0])
        if name is None:
            return None
        return name, assign_node.value
    ann_node = _ShadowEnumAstProbe.as_ann_assign(stmt)
    if ann_node is not None:
        vals = optional_values(ann_node)
        if not vals:
            return None
        name = _COLLAPSE_PROBE.name_id(ann_node.target)
        if name is None:
            return None
        return name, vals[0]
    return None


def _enum_ref_from_expr(
    expr: ast.expr,
    enum_lookup_by_ref: Mapping[str, str],
) -> tuple[str, str] | None:
    """Resolve `Enum.MEMBER` or `Enum.MEMBER.value` to `(enum_qualname, member_name)`."""
    chain = _node_qual_chain(expr)
    if chain is None or len(chain) < 2:
        return None
    if len(chain) >= 3 and chain[-1] in _ENUM_VALUE_ATTR_NAMES:
        chain = chain[:-1]
    enum_ref = ".".join(chain[:-1])
    member_name = chain[-1]
    enum_qualname = enum_lookup_by_ref.get(enum_ref)
    if enum_qualname is None:
        return None
    return enum_qualname, member_name


def extract_enum_key_bindings_from_class_node(
    cls_node: ast.ClassDef,
    enum_lookup_by_ref: Mapping[str, str],
) -> tuple[tuple[str, str, str], ...]:
    """Return `(attr_name, enum_qualname, member_name)` bindings declared in `cls_node`."""
    results: list[tuple[str, str, str]] = []
    for stmt in cls_node.body:
        pair = _single_target_assign_pair(stmt)
        if pair is None:
            continue
        attr_name, val_expr = pair
        resolved = _enum_ref_from_expr(val_expr, enum_lookup_by_ref)
        if resolved is None:
            continue
        results.append((attr_name, resolved[0], resolved[1]))
    return tuple(results)


def _collect_module_classes(
    tree: ast.Module,
    source_lines: Sequence[str],
) -> dict[str, _ClassRecord]:
    records: dict[str, _ClassRecord] = {}

    def _walk(body: Sequence[ast.stmt], prefix: str) -> None:
        for stmt in body:
            cls_node = _ShadowEnumAstProbe.as_class(stmt)
            if cls_node is None:
                continue
            qual = f"{prefix}.{cls_node.name}" if prefix else cls_node.name
            start_line, _end_line = _class_line_bounds(cls_node)
            raw = source_lines[start_line - 1]
            indent = raw[: len(raw) - len(raw.lstrip(" "))]
            records[qual] = _ClassRecord(
                cls_node=cls_node,
                owner_qualname=qual,
                enclosing_qualname=prefix,
                first_line=start_line,
                indent_prefix=indent,
            )
            _walk(cls_node.body, qual)

    _walk(tree.body, "")
    return records


def _is_param_or_param_value(expr: ast.expr, param_name: str) -> bool:
    chain = _node_qual_chain(expr)
    if chain is None:
        return False
    if chain == (param_name,):
        return True
    return len(chain) == 2 and chain[0] == param_name and chain[1] in _ENUM_VALUE_ATTR_NAMES


def _module_all_exported_names(tree: ast.Module) -> frozenset[str]:
    """Return every symbol name exported in `__all__`, including `public_names_from_objects(...)`."""
    names: set[str] = set(_AllExportFinder.in_module(tree).all_names)
    for stmt in tree.body:
        pair = _single_target_assign_pair(stmt)
        if pair is None or pair[0] != "__all__":
            continue
        call = _ShadowEnumAstProbe.as_call(pair[1])
        if call is None:
            continue
        for arg in call.args:
            ident = _COLLAPSE_PROBE.name_id(arg)
            if ident is not None:
                names.add(ident)
                continue
            lit = _string_constant(arg)
            if lit is not None:
                names.add(lit)
    return frozenset(names)


def _registry_key_attr_name(cls_node: ast.ClassDef) -> str | None:
    """Return the string value of `__registry_key__ = '...'` if declared on `cls_node`."""
    for stmt in cls_node.body:
        pair = _single_target_assign_pair(stmt)
        if pair is None or pair[0] != "__registry_key__":
            continue
        lit = _string_constant(pair[1])
        if lit is not None:
            return lit
    return None


def _is_single_positional_lookup_param(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    binding: MethodBindingKind,
) -> ast.arg | None:
    args = fn.args
    if args.kwonlyargs:
        return None
    if vararg_parameters(args) or kwarg_parameters(args):
        return None
    pos_args = args.posonlyargs + args.args
    expected_count = 2 if binding is _CLASSMETHOD_BINDING else 1
    if len(pos_args) != expected_count:
        return None
    return pos_args[-1]


def _extract_attr_of_name(expr: ast.expr) -> tuple[str, str] | None:
    attr = _ShadowEnumAstProbe.as_attr(expr)
    if attr is None:
        return None
    recv = _COLLAPSE_PROBE.name_id(attr.value)
    if recv is None:
        return None
    return recv, attr.attr


def _is_registry_lookup_expr(
    expr: ast.expr,
    *,
    param_name: str,
    base_name: str,
    aux_map_names: frozenset[str],
    aux_class_map_names: frozenset[str] = frozenset(),
) -> bool:
    """True when `expr` resolves a strategy instance directly from `param_name`."""
    call = _ShadowEnumAstProbe.as_call(expr)
    if call is not None:
        if call.keywords:
            return False
        fn_attr = _extract_attr_of_name(call.func)
        if fn_attr is not None and len(call.args) == 1:
            recv, attr_name = fn_attr
            if recv in ("cls", base_name) and attr_name in _ENUM_LOOKUP_ATTR_NAMES:
                return _COLLAPSE_PROBE.name_id(call.args[0]) == param_name
        sub = _ShadowEnumAstProbe.as_subscript(call.func)
        if sub is not None and not call.args:
            reg_attr = _extract_attr_of_name(sub.value)
            if reg_attr is not None:
                recv, attr_name = reg_attr
                if recv in ("cls", base_name) and attr_name == "__registry__":
                    return _is_param_or_param_value(sub.slice, param_name)
            map_name = _COLLAPSE_PROBE.name_id(sub.value)
            if map_name is not None and map_name in aux_class_map_names:
                return _is_param_or_param_value(sub.slice, param_name)
        return False
    sub = _ShadowEnumAstProbe.as_subscript(expr)
    if sub is not None:
        map_name = _COLLAPSE_PROBE.name_id(sub.value)
        if map_name is not None and map_name in aux_map_names:
            return _is_param_or_param_value(sub.slice, param_name)
    return False


def _matches_three_stmt_registry_get(
    stmts: Sequence[ast.stmt],
    *,
    param_name: str,
    base_name: str,
) -> bool:
    if len(stmts) != 3:
        return False
    assign_pair = _single_target_assign_pair(stmts[0])
    if assign_pair is None:
        return False
    var_name, call_expr = assign_pair
    call = _ShadowEnumAstProbe.as_call(call_expr)
    if call is None or not _has_exact_pos_args(call, 1):
        return False
    fn_attr = _ShadowEnumAstProbe.as_attr(call.func)
    if fn_attr is None or fn_attr.attr != "get":
        return False
    reg_attr = _extract_attr_of_name(fn_attr.value)
    if reg_attr is None:
        return False
    recv, reg_name = reg_attr
    if recv not in ("cls", base_name) or reg_name != "__registry__":
        return False
    if not _is_param_or_param_value(call.args[0], param_name):
        return False

    if_node = _ShadowEnumAstProbe.as_if(stmts[1])
    if if_node is None or if_node.orelse:
        return False
    if len(if_node.body) != 1 or not _ShadowEnumAstProbe.is_raise(if_node.body[0]):
        return False
    cmp_node = _ShadowEnumAstProbe.as_compare(if_node.test)
    if cmp_node is None or not _is_single_op_compare(cmp_node):
        return False
    if _COLLAPSE_PROBE.name_id(cmp_node.left) != var_name:
        return False
    if not _ShadowEnumAstProbe.is_is_op(cmp_node.ops[0]):
        return False
    right_const = _ShadowEnumAstProbe.as_constant(cmp_node.comparators[0])
    if right_const is None or right_const.value is not None:
        return False

    ret_node = _ShadowEnumAstProbe.as_return(stmts[2])
    if ret_node is None:
        return False
    ret_vals = optional_values(ret_node)
    if not ret_vals:
        return False
    ret_call = _ShadowEnumAstProbe.as_call(ret_vals[0])
    if ret_call is None or not _has_exact_pos_args(ret_call, 0):
        return False
    return _COLLAPSE_PROBE.name_id(ret_call.func) == var_name


def _detect_lookup_method(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    base_name: str,
    enum_names: frozenset[str],
    aux_map_names: frozenset[str],
    aux_class_map_names: frozenset[str] = frozenset(),
) -> tuple[str, _LookupMethodSpec] | None:
    """Return `(method_name, spec)` if `fn` is a pure enum->strategy lookup factory."""
    if _ShadowEnumAstProbe.is_async_fn(fn):
        return None
    binding = _method_binding_kind(fn)
    if binding is None:
        return None
    param = _is_single_positional_lookup_param(fn, binding)
    if param is None:
        return None
    for ann in declared_annotations(param):
        ann_chain = _node_qual_chain(ann)
        ann_str = ".".join(ann_chain) if ann_chain is not None else None
        if ann_str not in enum_names:
            return None
    real_body = _statements_without_docstring(fn.body)
    if len(real_body) == 1:
        ret_node = _ShadowEnumAstProbe.as_return(real_body[0])
        if ret_node is None:
            return None
        for ret_expr in optional_values(ret_node):
            if _is_registry_lookup_expr(
                ret_expr,
                param_name=param.arg,
                base_name=base_name,
                aux_map_names=aux_map_names,
                aux_class_map_names=aux_class_map_names,
            ):
                return fn.name, _LookupMethodSpec(param_name=param.arg)
        return None
    if _matches_three_stmt_registry_get(real_body, param_name=param.arg, base_name=base_name):
        return fn.name, _LookupMethodSpec(param_name=param.arg)
    return None


def _detect_projected_lookup_method(
    fn: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    base_name: str,
    known_lookup_names: frozenset[str],
) -> tuple[str, _LookupMethodSpec] | None:
    """Return `(method_name, spec)` if `fn` is `return cls.<lookup>(param.<attr_chain>)`."""
    if _ShadowEnumAstProbe.is_async_fn(fn):
        return None
    binding = _method_binding_kind(fn)
    if binding is None:
        return None
    param = _is_single_positional_lookup_param(fn, binding)
    if param is None:
        return None
    real_body = _statements_without_docstring(fn.body)
    if len(real_body) != 1:
        return None
    ret_node = _ShadowEnumAstProbe.as_return(real_body[0])
    if ret_node is None:
        return None
    ret_vals = optional_values(ret_node)
    if not ret_vals:
        return None
    call = _ShadowEnumAstProbe.as_call(ret_vals[0])
    if call is None or not _has_exact_pos_args(call, 1):
        return None
    fn_attr = _extract_attr_of_name(call.func)
    if fn_attr is None:
        return None
    recv, target_method = fn_attr
    if recv not in ("cls", base_name) or target_method not in known_lookup_names:
        return None
    chain = _node_qual_chain(call.args[0])
    if chain is None or len(chain) < 2:
        return None
    if chain[0] != param.arg:
        return None
    suffix = "." + ".".join(chain[1:])
    return fn.name, _LookupMethodSpec(param_name=param.arg, attr_suffix=suffix)


def _unwrap_mapping_proxy(expr: ast.expr) -> ast.expr:
    call = _ShadowEnumAstProbe.as_call(expr)
    if call is None or not _has_exact_pos_args(call, 1):
        return expr
    if _COLLAPSE_PROBE.name_id(call.func) == "MappingProxyType":
        return call.args[0]
    return expr


def _classify_dict_literal_map(
    dict_node: ast.Dict,
    *,
    hierarchy_names: frozenset[str],
    enum_lookup_by_ref: Mapping[str, str],
    enum_qualname: str,
    member_set: frozenset[str],
) -> bool | None:
    """Return `is_class_map` (`True`/`False`) for an explicit Enum->Leaf dict literal, else `None`."""
    if not dict_node.keys:
        return None
    seen_call = False
    seen_bare = False
    for k_expr, v_expr in zip(dict_node.keys, dict_node.values, strict=True):
        if k_expr is None:
            return None
        resolved = _enum_ref_from_expr(k_expr, enum_lookup_by_ref)
        if resolved is None:
            return None
        if resolved[0] != enum_qualname or resolved[1] not in member_set:
            return None
        v_call = _ShadowEnumAstProbe.as_call(v_expr)
        if v_call is not None:
            if not _has_exact_pos_args(v_call, 0):
                return None
            if _COLLAPSE_PROBE.name_id(v_call.func) not in hierarchy_names:
                return None
            seen_call = True
            continue
        v_name = _ShadowEnumAstProbe.as_name(v_expr)
        if v_name is not None:
            if v_name.id not in hierarchy_names:
                return None
            seen_bare = True
            continue
        return None
    if seen_call and not seen_bare:
        return False
    if seen_bare and not seen_call:
        return True
    return None


def _is_aux_registry_map_stmt(
    stmt: ast.stmt,
    *,
    base_name: str,
    hierarchy_names: frozenset[str],
    enum_lookup_by_ref: Mapping[str, str],
    enum_qualname: str,
    enum_members: tuple[str, ...],
) -> tuple[str, bool] | None:
    """Return `(var_name, is_class_map)` if `stmt` builds a module-level enum->strategy map."""
    pair = _single_target_assign_pair(stmt)
    if pair is None:
        return None
    var_name, inner = pair
    dict_expr = _unwrap_mapping_proxy(inner)
    comp = _ShadowEnumAstProbe.as_dict_comp(dict_expr)
    if comp is not None:
        if len(comp.generators) != 1:
            return None
        iter_call = _ShadowEnumAstProbe.as_call(comp.generators[0].iter)
        if iter_call is None or not _has_exact_pos_args(iter_call, 0):
            return None
        iter_attr = _ShadowEnumAstProbe.as_attr(iter_call.func)
        if iter_attr is None or iter_attr.attr not in _REGISTRY_ITER_METHODS:
            return None
        reg_pair = _extract_attr_of_name(iter_attr.value)
        if reg_pair is None or reg_pair != (base_name, "__registry__"):
            return None
        val_call = _ShadowEnumAstProbe.as_call(comp.value)
        return var_name, val_call is None
    dict_lit = _ShadowEnumAstProbe.as_dict(dict_expr)
    if dict_lit is not None:
        is_class = _classify_dict_literal_map(
            dict_lit,
            hierarchy_names=hierarchy_names,
            enum_lookup_by_ref=enum_lookup_by_ref,
            enum_qualname=enum_qualname,
            member_set=frozenset(enum_members),
        )
        if is_class is not None:
            return var_name, is_class
    return None


def _extract_set_call_arg(expr: ast.expr) -> ast.expr | None:
    call = _ShadowEnumAstProbe.as_call(expr)
    if call is None or not _has_exact_pos_args(call, 1):
        return None
    if _COLLAPSE_PROBE.name_id(call.func) not in _EXHAUSTIVE_CMP_NAMES:
        return None
    return call.args[0]


def _is_aux_map_exhaustiveness_guard(
    stmt: ast.stmt,
    *,
    aux_map_names: frozenset[str],
    enum_names: frozenset[str],
) -> bool:
    """True when `stmt` is `if set(_MAP) != set(Enum): ... raise ...`."""
    if_node = _ShadowEnumAstProbe.as_if(stmt)
    if if_node is None or if_node.orelse:
        return False
    if not if_node.body or not _ShadowEnumAstProbe.is_raise(if_node.body[-1]):
        return False
    cmp_node = _ShadowEnumAstProbe.as_compare(if_node.test)
    if cmp_node is None or not _is_single_op_compare(cmp_node):
        return False
    if not _ShadowEnumAstProbe.is_not_eq(cmp_node.ops[0]):
        return False
    left_arg = _extract_set_call_arg(cmp_node.left)
    right_arg = _extract_set_call_arg(cmp_node.comparators[0])
    if left_arg is None or right_arg is None:
        return False
    left_chain = _node_qual_chain(left_arg)
    right_chain = _node_qual_chain(right_arg)
    if left_chain is None or right_chain is None:
        return False
    left_s, right_s = ".".join(left_chain), ".".join(right_chain)
    if left_s in aux_map_names and right_s in enum_names:
        return True
    return right_s in aux_map_names and left_s in enum_names


class _MethodSafetyProbe(ast.NodeVisitor):
    """Audit one strategy method body for state mutations, `super()`, `type(self)`, or deleted refs."""

    def __init__(
        self,
        *,
        self_name: str,
        key_attr: str,
        forbidden_names: frozenset[str],
    ) -> None:
        self.self_name = self_name
        self.key_attr = key_attr
        self.forbidden_names = forbidden_names
        self._reason: str | None = None
        self.self_attr_reads: set[str] = set()
        self.key_attr_nodes: list[ast.Attribute] = []

    def _fail(self, detail: str) -> None:
        if self._reason is None:
            self._reason = detail

    def require_safe(self, owner_label: str) -> None:
        if self._reason is not None:
            raise ValueError(f"`{owner_label}` {self._reason}")

    def visit_Call(self, node: ast.Call) -> None:
        func_id = _COLLAPSE_PROBE.name_id(node.func)
        if func_id in _SUPER_FUNC_NAMES:
            self._fail("calls `super()`")
            return
        if func_id in _TYPE_FUNC_NAMES and _has_exact_pos_args(node, 1):
            if _COLLAPSE_PROBE.name_id(node.args[0]) == self.self_name:
                self._fail(f"introspects `type({self.self_name})`")
                return
        self.generic_visit(node)

    def visit_Attribute(self, node: ast.Attribute) -> None:
        recv = _COLLAPSE_PROBE.name_id(node.value)
        if recv == self.self_name:
            if node.attr in _SELF_INTROSPECTION_ATTRS:
                self._fail(f"introspects `{self.self_name}.{node.attr}`")
                return
            if not _COLLAPSE_PROBE.is_load_ctx(node.ctx):
                self._fail(f"mutates `{self.self_name}.{node.attr}`")
                return
            if node.attr == self.key_attr:
                self.key_attr_nodes.append(node)
            else:
                self.self_attr_reads.add(node.attr)
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self.forbidden_names:
            self._fail(f"references deleted strategy symbol `{node.id}`")
            return
        self.generic_visit(node)


def _rewrite_self_key_attr_in_text(
    method_source: str,
    *,
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    key_attr: str,
    full_source: str,
    line_offsets: Sequence[int],
) -> str:
    """Replace `self.<key_attr>` reads inside `fn_node` with `self`."""
    if _method_binding_kind(fn_node) is _STATICMETHOD_BINDING:
        return method_source
    pos_args = fn_node.args.posonlyargs + fn_node.args.args
    if not pos_args:
        return method_source
    self_name = pos_args[0].arg
    start_l = statement_start_line(fn_node)
    end_lines = end_line_numbers(fn_node)
    if not end_lines:
        return method_source
    end_l = end_lines[0]
    raw_block = "".join(full_source.splitlines(keepends=True)[start_l - 1 : end_l])
    block_start = line_offsets[start_l - 1]
    probe = _MethodSafetyProbe(
        self_name=self_name,
        key_attr=key_attr,
        forbidden_names=frozenset(),
    )
    for stmt in fn_node.body:
        probe.visit(stmt)
    if not probe.key_attr_nodes:
        return method_source
    replacements: list[_CharSpanEdit] = []
    for attr_node in probe.key_attr_nodes:
        span = _ast_span_offsets(attr_node, line_offsets, full_source)
        if span is None:
            continue
        rel_start = span[0] - block_start
        rel_end = span[1] - block_start
        if 0 <= rel_start < rel_end <= len(raw_block):
            replacements.append(_CharSpanEdit(rel_start, rel_end, self_name))
    if not replacements:
        return method_source
    return textwrap.dedent(_apply_char_edits(raw_block, replacements)).rstrip("\n")


def _extract_method_body_source(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    key_attr: str,
    full_source: str,
    source_lines: Sequence[str],
    line_offsets: Sequence[int],
) -> str:
    """Extract dedented body statements (without leading docstring) with `self.<key_attr>` -> `self`."""
    stmts = _statements_without_docstring(fn_node.body)
    if not stmts:
        return "return"
    start_line = statement_start_line(stmts[0])
    end_lines = end_line_numbers(stmts[-1])
    if not end_lines:
        return "return"
    end_line = end_lines[0]
    block_start = line_offsets[start_line - 1]
    raw_block = "".join(source_lines[start_line - 1 : end_line])

    pos_args = fn_node.args.posonlyargs + fn_node.args.args
    is_static = _method_binding_kind(fn_node) is _STATICMETHOD_BINDING
    self_name = "" if is_static else (pos_args[0].arg if pos_args else "self")
    probe = _MethodSafetyProbe(
        self_name=self_name,
        key_attr=key_attr,
        forbidden_names=frozenset(),
    )
    if not is_static:
        for stmt in stmts:
            probe.visit(stmt)
    if probe.key_attr_nodes:
        replacements: list[_CharSpanEdit] = []
        for attr_node in probe.key_attr_nodes:
            span = _ast_span_offsets(attr_node, line_offsets, full_source)
            if span is None:
                continue
            rel_start = span[0] - block_start
            rel_end = span[1] - block_start
            if 0 <= rel_start < rel_end <= len(raw_block):
                replacements.append(_CharSpanEdit(rel_start, rel_end, self_name))
        if replacements:
            raw_block = _apply_char_edits(raw_block, replacements)
    if start_line == fn_node.lineno:
        raw_block = raw_block[_signature_colon_index(raw_block) + 1 :].lstrip()
    return textwrap.dedent(raw_block).rstrip("\n")


def _signature_colon_index(def_line: str) -> int:
    depth = 0
    for idx, ch in enumerate(def_line):
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == ":" and depth == 0:
            return idx
    return len(def_line) - 1


def _extract_method_header_source(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    source_lines: Sequence[str],
) -> str:
    """Extract dedented decorators + `def ...:` signature lines up to the body."""
    dec_start = statement_start_line(fn_node)
    first_body_line = statement_start_line(fn_node.body[0])
    if first_body_line == fn_node.lineno:
        raw_lines = list(source_lines[dec_start - 1 : fn_node.lineno])
        def_line = raw_lines[-1]
        colon_idx = _signature_colon_index(def_line)
        raw_lines[-1] = def_line[: colon_idx + 1] + "\n"
    else:
        raw_lines = list(source_lines[dec_start - 1 : first_body_line - 1])
    filtered = [line for line in raw_lines if line.strip() not in _ABSTRACT_DECORATOR_LINES]
    return textwrap.dedent("".join(filtered)).rstrip("\n")


def _extract_helper_header_source(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    helper_name: str,
    source_lines: Sequence[str],
) -> str:
    """Extract decorator-free `def <helper_name>(...):` header matching `fn_node`'s signature."""
    first_body_line = statement_start_line(fn_node.body[0])
    if first_body_line == fn_node.lineno:
        raw_lines = [source_lines[fn_node.lineno - 1]]
        colon_idx = _signature_colon_index(raw_lines[0])
        raw_lines[0] = raw_lines[0][: colon_idx + 1] + "\n"
    else:
        raw_lines = list(source_lines[fn_node.lineno - 1 : first_body_line - 1])
    header = textwrap.dedent("".join(raw_lines)).rstrip("\n")
    prefix = "async def " if _ShadowEnumAstProbe.is_async_fn(fn_node) else "def "
    if header.startswith(f"{prefix}{fn_node.name}"):
        return f"{prefix}{helper_name}{header[len(prefix) + len(fn_node.name) :]}"
    return header.replace(f"def {fn_node.name}", f"def {helper_name}", 1)


def _forward_call_args(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Build exact forwarding argument list (`self, x, *args, k=k, **kwargs`) for `fn_node`."""
    args = fn_node.args
    all_pos = [*args.posonlyargs, *args.args]
    self_name = all_pos[0].arg if all_pos else "self"
    rest_pos = [arg.arg for arg in all_pos[1:]]
    varargs = [f"*{arg.arg}" for arg in vararg_parameters(args)]
    kwonly = [f"{arg.arg}={arg.arg}" for arg in args.kwonlyargs]
    kwargs = [f"**{arg.arg}" for arg in kwarg_parameters(args)]
    return ", ".join((self_name, *rest_pos, *varargs, *kwonly, *kwargs))


def _param_names_of(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> frozenset[str]:
    args = fn_node.args
    return frozenset(
        arg.arg
        for arg in (
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *vararg_parameters(args),
            *kwarg_parameters(args),
        )
    )


def _returns_none_annotation(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    rets = declared_annotations(fn_node)
    if not rets:
        return False
    const = _ShadowEnumAstProbe.as_constant(rets[0])
    return const is not None and const.value is None


def _expr_is_pure(expr: ast.expr) -> bool:
    return not any(_ShadowEnumAstProbe.is_impure_expr_node(node) for node in ast.walk(expr))


def _fn_has_direct_yield(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    stack: list[ast.AST] = list(fn_node.body)
    while stack:
        cur = stack.pop()
        if _ShadowEnumAstProbe.is_yield_node(cur):
            return True
        if _ShadowEnumAstProbe.is_nested_scope(cur):
            continue
        stack.extend(ast.iter_child_nodes(cur))
    return False


def _allocate_unique_name(base_name: str, taken: set[str]) -> str:
    candidate = base_name
    suffix = 2
    while candidate in taken:
        candidate = f"{base_name}_{suffix}"
        suffix += 1
    taken.add(candidate)
    return candidate


def _signature_shape(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[object, ...]:
    args = fn.args
    varargs = vararg_parameters(args)
    kwargs = kwarg_parameters(args)
    return (
        _ShadowEnumAstProbe.is_async_fn(fn),
        _method_binding_kind(fn),
        tuple(arg.arg for arg in args.posonlyargs[1:]),
        tuple(arg.arg for arg in args.args[1:])
        if not args.posonlyargs
        else tuple(arg.arg for arg in args.args),
        varargs[0].arg if varargs else None,
        tuple(arg.arg for arg in args.kwonlyargs),
        kwargs[0].arg if kwargs else None,
    )


def _normalized_body_key(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    stmts = _statements_without_docstring(fn.body)
    return ast.dump(ast.Module(body=list(stmts), type_ignores=[]), include_attributes=False)


def _wrap_for_attr_precedence(arg_node: ast.expr, arg_text: str, *, needs_parens: bool) -> str:
    if not needs_parens or _ShadowEnumAstProbe.is_precedence_safe(arg_node):
        return arg_text
    return f"({arg_text})"


class _CallerReferenceChecker(ast.NodeVisitor):
    """Verify every reference to deleted strategy symbols in one module is a supported rewrite."""

    def __init__(
        self,
        *,
        file_path: str,
        source: str,
        line_offsets: Sequence[int],
        base_local_names: frozenset[str],
        deleted_local_names: frozenset[str],
        aux_map_names: frozenset[str],
        aux_class_map_names: frozenset[str],
        lookup_methods: Mapping[str, _LookupMethodSpec],
        enum_replacement_name: str,
        ignored_line_ranges: tuple[tuple[int, int], ...],
    ) -> None:
        self.file_path = file_path
        self.source = source
        self.line_offsets = line_offsets
        self.base_local_names = base_local_names
        self.deleted_local_names = deleted_local_names
        self.aux_map_names = aux_map_names
        self.aux_class_map_names = aux_class_map_names
        self.lookup_methods = lookup_methods
        self.enum_replacement_name = enum_replacement_name
        self.ignored_line_ranges = ignored_line_ranges
        self.edits: list[_CharSpanEdit] = []
        self.needs_enum_import = False
        self._failure: str | None = None
        self._handled_ids: set[int] = set()
        self._parent_stack: list[ast.AST] = []

    def require_valid(self) -> None:
        if self._failure is not None:
            raise ValueError(self._failure)

    def _in_ignored_range(self, node: ast.AST) -> bool:
        lineno = _ShadowEnumAstProbe.lineno_of(node)
        if lineno is None:
            return False
        return any(start <= lineno <= end for start, end in self.ignored_line_ranges)

    def _fail(self, node: ast.AST, detail: str) -> None:
        if self._failure is None:
            lineno = _ShadowEnumAstProbe.lineno_of(node) or 0
            self._failure = f"{self.file_path}:{lineno}: {detail}"

    def _parent_needs_parens(self) -> bool:
        if not self._parent_stack:
            return False
        return _ShadowEnumAstProbe.needs_parent_parens(self._parent_stack[-1])

    def _record_expr_rewrite(
        self,
        outer: ast.expr,
        inner_arg: ast.expr,
        *,
        attr_suffix: str = "",
    ) -> bool:
        outer_span = _ast_span_offsets(outer, self.line_offsets, self.source)
        arg_span = _ast_span_offsets(inner_arg, self.line_offsets, self.source)
        if outer_span is None or arg_span is None:
            self._fail(outer, "could not compute source span for strategy lookup rewrite")
            return False
        arg_text = self.source[arg_span[0] : arg_span[1]]
        if attr_suffix:
            base_expr = _wrap_for_attr_precedence(inner_arg, arg_text, needs_parens=True)
            replacement = f"{base_expr}{attr_suffix}"
        else:
            replacement = _wrap_for_attr_precedence(
                inner_arg, arg_text, needs_parens=self._parent_needs_parens()
            )
        self.edits.append(_CharSpanEdit(outer_span[0], outer_span[1], replacement))
        return True

    def _extract_lookup_arg(
        self,
        call: ast.Call,
        spec: _LookupMethodSpec,
    ) -> ast.expr | None:
        if len(call.args) == 1 and not call.keywords:
            return call.args[0]
        if call.args:
            return None
        kws = CallKeywords.of(call.keywords)
        if kws.splats or len(kws.named) != 1:
            return None
        only_kw = kws.named[0]
        if not spec.matches_keyword(only_kw.name):
            return None
        return only_kw.value

    def visit(self, node: ast.AST) -> None:
        if self._failure is not None or id(node) in self._handled_ids:
            return
        if self._in_ignored_range(node):
            return
        self._parent_stack.append(node)
        try:
            super().visit(node)
        finally:
            self._parent_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        del node

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        del node

    def _try_rewrite_method_lookup_call(self, node: ast.Call) -> bool:
        fn_attr = _ShadowEnumAstProbe.as_attr(node.func)
        if fn_attr is None:
            return False
        recv_node = _ShadowEnumAstProbe.as_name(fn_attr.value)
        if recv_node is None or recv_node.id not in self.base_local_names:
            return False
        spec = self.lookup_methods.get(fn_attr.attr)
        if spec is None:
            return False
        arg = self._extract_lookup_arg(node, spec)
        if arg is None:
            self._fail(node, f"unsupported arguments to `{recv_node.id}.{fn_attr.attr}(...)`")
            return True
        if self._record_expr_rewrite(node, arg, attr_suffix=spec.attr_suffix):
            self._handled_ids.add(id(fn_attr))
            self._handled_ids.add(id(recv_node))
            self.visit(arg)
        return True

    def _try_rewrite_subscript_lookup_call(self, node: ast.Call) -> bool:
        if node.args or node.keywords:
            return False
        sub_node = _ShadowEnumAstProbe.as_subscript(node.func)
        if sub_node is None:
            return False
        reg_attr = _ShadowEnumAstProbe.as_attr(sub_node.value)
        if reg_attr is not None and reg_attr.attr == "__registry__":
            recv_node = _ShadowEnumAstProbe.as_name(reg_attr.value)
            if recv_node is not None and recv_node.id in self.base_local_names:
                if self._record_expr_rewrite(node, sub_node.slice):
                    self._handled_ids.add(id(sub_node))
                    self._handled_ids.add(id(reg_attr))
                    self._handled_ids.add(id(recv_node))
                    self.visit(sub_node.slice)
                return True
        map_node = _ShadowEnumAstProbe.as_name(sub_node.value)
        if map_node is not None and map_node.id in self.aux_class_map_names:
            if self._record_expr_rewrite(node, sub_node.slice):
                self._handled_ids.add(id(sub_node))
                self._handled_ids.add(id(map_node))
                self.visit(sub_node.slice)
            return True
        return False

    def visit_Call(self, node: ast.Call) -> None:
        if self._try_rewrite_method_lookup_call(node):
            return
        if self._try_rewrite_subscript_lookup_call(node):
            return
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        map_node = _ShadowEnumAstProbe.as_name(node.value)
        if map_node is not None and map_node.id in self.aux_map_names:
            if self._record_expr_rewrite(node, node.slice):
                self._handled_ids.add(id(map_node))
                self.visit(node.slice)
            return
        self.generic_visit(node)

    def _visit_annotation(self, ann: ast.expr) -> None:
        if self._failure is not None:
            return
        for name_node in _SubtreeNameCollector.collect(ann):
            ident = name_node.id
            if ident in self.base_local_names:
                span = _ast_span_offsets(name_node, self.line_offsets, self.source)
                if span is None:
                    self._fail(name_node, f"could not rewrite annotation `{ident}`")
                    return
                self.edits.append(
                    _CharSpanEdit(span[0], span[1], self.enum_replacement_name)
                )
                self.needs_enum_import = True
                self._handled_ids.add(id(name_node))
            elif ident in self.deleted_local_names:
                self._fail(name_node, f"type annotation references deleted leaf `{ident}`")
                return

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self._visit_annotation(node.annotation)
        self.visit(node.target)
        for value_expr in optional_values(node):
            self.visit(value_expr)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function_annotations(node)
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function_annotations(node)
        self.generic_visit(node)

    def _visit_function_annotations(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        all_params = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *vararg_parameters(node.args),
            *kwarg_parameters(node.args),
        )
        for arg in all_params:
            for ann in declared_annotations(arg):
                self._visit_annotation(ann)
        for ret_ann in declared_annotations(node):
            self._visit_annotation(ret_ann)

    def visit_Name(self, node: ast.Name) -> None:
        all_deleted = self.deleted_local_names | self.aux_map_names | self.aux_class_map_names
        if node.id in all_deleted:
            self._fail(node, f"unsupported reference to deleted strategy symbol `{node.id}`")
            return


def _class_body_existing_names(cls_node: ast.ClassDef) -> set[str]:
    names: set[str] = set()
    for stmt in cls_node.body:
        fn_node = _ShadowEnumAstProbe.as_function(stmt)
        if fn_node is not None:
            names.add(fn_node.name)
            continue
        inner_cls = _ShadowEnumAstProbe.as_class(stmt)
        if inner_cls is not None:
            names.add(inner_cls.name)
            continue
        assign_node = _ShadowEnumAstProbe.as_assign(stmt)
        if assign_node is not None:
            for tgt in assign_node.targets:
                ident = _COLLAPSE_PROBE.name_id(tgt)
                if ident is not None:
                    names.add(ident)
            continue
        ann_node = _ShadowEnumAstProbe.as_ann_assign(stmt)
        if ann_node is not None:
            ident = _COLLAPSE_PROBE.name_id(ann_node.target)
            if ident is not None:
                names.add(ident)
    return names


def _is_key_attr_value_alias(expr: ast.expr, key_attribute: str) -> bool:
    pair = _extract_attr_of_name(expr)
    if pair is None:
        return False
    return pair[0] == key_attribute and pair[1] in _ENUM_VALUE_ATTR_NAMES


def _extract_classvar_inner_annotation(ann_expr: ast.expr) -> str | None:
    sub = _ShadowEnumAstProbe.as_subscript(ann_expr)
    if sub is None:
        return None
    if _COLLAPSE_PROBE.name_id(sub.value) != "ClassVar":
        return None
    return ast.unparse(sub.slice)


def _methods_of(cls_node: ast.ClassDef) -> dict[str, ast.FunctionDef | ast.AsyncFunctionDef]:
    found: dict[str, ast.FunctionDef | ast.AsyncFunctionDef] = {}
    for stmt in cls_node.body:
        fn = _ShadowEnumAstProbe.as_function(stmt)
        if fn is not None:
            found[fn.name] = fn
    return found


def _collect_extra_class_attrs(
    all_records: Sequence[_ClassRecord],
    *,
    allowed_attrs: frozenset[str],
    key_attribute: str,
) -> tuple[list[str], dict[str, dict[str, ast.expr]], dict[str, str]]:
    extra_attr_order: list[str] = []
    extra_attr_values: dict[str, dict[str, ast.expr]] = defaultdict(dict)
    extra_attr_ann: dict[str, str] = {}
    for cls_rec in all_records:
        for stmt in cls_rec.cls_node.body:
            if _ShadowEnumAstProbe.as_function(stmt) is not None or _ShadowEnumAstProbe.is_pass(stmt):
                continue
            if _is_docstring_stmt(stmt) is not None:
                continue
            assign_node = _ShadowEnumAstProbe.as_assign(stmt)
            if assign_node is not None:
                pair = _single_target_assign_pair(stmt)
                if pair is None:
                    raise ValueError(
                        f"`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}"
                    )
                attr_name, val_expr = pair
                if attr_name in allowed_attrs or _is_key_attr_value_alias(val_expr, key_attribute):
                    continue
                if attr_name not in extra_attr_values:
                    extra_attr_order.append(attr_name)
                extra_attr_values[attr_name][cls_rec.simple_name] = val_expr
                continue
            ann_node = _ShadowEnumAstProbe.as_ann_assign(stmt)
            if ann_node is not None:
                attr_name_opt = _COLLAPSE_PROBE.name_id(ann_node.target)
                if attr_name_opt is None:
                    raise ValueError(
                        f"`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}"
                    )
                if attr_name_opt in allowed_attrs:
                    continue
                inner_ann = _extract_classvar_inner_annotation(ann_node.annotation)
                if inner_ann is not None and attr_name_opt not in extra_attr_ann:
                    extra_attr_ann[attr_name_opt] = inner_ann
                vals = optional_values(ann_node)
                if not vals:
                    continue
                if _is_key_attr_value_alias(vals[0], key_attribute):
                    continue
                if attr_name_opt not in extra_attr_values:
                    extra_attr_order.append(attr_name_opt)
                extra_attr_values[attr_name_opt][cls_rec.simple_name] = vals[0]
                continue
            raise ValueError(
                f"`{cls_rec.owner_qualname}` has unsupported class-body statement at line {stmt.lineno}"
            )
    return extra_attr_order, extra_attr_values, extra_attr_ann


def _build_folded_methods(
    *,
    base_record: _ClassRecord,
    enum_record: _ClassRecord,
    key_attribute: str,
    intermediate_records: tuple[_ClassRecord, ...],
    leaf_records: tuple[tuple[_ClassRecord, str], ...],
    enum_members: tuple[str, ...],
    lookup_method_names: frozenset[str],
    forbidden_names: frozenset[str],
    source: str,
    source_lines: Sequence[str],
    line_offsets: Sequence[int],
) -> str:
    """Synthesize clean indented method and property blocks to append onto `enum_record`."""
    enum_existing = _class_body_existing_names(enum_record.cls_node) | _ENUM_RESERVED_NAMES
    method_indent = f"{enum_record.indent_prefix}    "
    all_records = (base_record, *intermediate_records, *(rec for rec, _ in leaf_records))

    base_methods = _methods_of(base_record.cls_node)
    inter_methods_list = [_methods_of(rec.cls_node) for rec in intermediate_records]
    leaf_methods_by_member: dict[str, dict[str, ast.FunctionDef | ast.AsyncFunctionDef]] = {
        member: _methods_of(rec.cls_node) for rec, member in leaf_records
    }
    leaf_order_by_member = {member: rec for rec, member in leaf_records}

    ordered_names: list[str] = []
    for method_map in (base_methods, *inter_methods_list, *leaf_methods_by_member.values()):
        for name in method_map:
            if name in lookup_method_names:
                continue
            if name.startswith("__") and name.endswith("__"):
                raise ValueError(
                    f"cannot fold dunder method `{name}` onto Enum `{enum_record.owner_qualname}`"
                )
            if name not in ordered_names:
                ordered_names.append(name)

    if not ordered_names:
        raise ValueError(
            f"shadow-enum strategy `{base_record.owner_qualname}` defines no behavior methods to fold"
        )

    for name in ordered_names:
        if name in enum_existing:
            raise ValueError(
                f"method `{name}` collides with existing member on Enum `{enum_record.owner_qualname}`"
            )

    allowed_attrs = _REGISTRY_METADATA_ATTRS | {key_attribute}
    reg_key_attr = _registry_key_attr_name(base_record.cls_node)
    if reg_key_attr is not None:
        allowed_attrs = allowed_attrs | {reg_key_attr}

    extra_attr_order, extra_attr_values, extra_attr_ann = _collect_extra_class_attrs(
        all_records,
        allowed_attrs=allowed_attrs,
        key_attribute=key_attribute,
    )

    for attr_name in extra_attr_order:
        if attr_name in enum_existing or attr_name in ordered_names:
            raise ValueError(
                f"class attribute `{attr_name}` collides with existing member on Enum `{enum_record.owner_qualname}`"
            )
        for cls_name_key, val_expr in extra_attr_values[attr_name].items():
            for ref_node in _SubtreeNameCollector.collect(val_expr):
                if ref_node.id in forbidden_names:
                    raise ValueError(
                        f"`{cls_name_key}.{attr_name}` references deleted strategy symbol `{ref_node.id}`"
                    )

    ordered_name_set = frozenset(ordered_names) | frozenset(extra_attr_order)
    if reg_key_attr is not None and reg_key_attr not in ordered_name_set:
        ordered_name_set = ordered_name_set | {reg_key_attr}
    reg_key_read = False
    for cls_rec in all_records:
        for name, fn in _methods_of(cls_rec.cls_node).items():
            if name in lookup_method_names:
                continue
            if _is_abstract_method_def(fn) and _is_placeholder_body(fn.body):
                continue
            pos_args = fn.args.posonlyargs + fn.args.args
            is_static = _method_binding_kind(fn) is _STATICMETHOD_BINDING
            self_name = "" if is_static else (pos_args[0].arg if pos_args else "self")
            probe = _MethodSafetyProbe(
                self_name=self_name,
                key_attr=key_attribute,
                forbidden_names=forbidden_names,
            )
            for stmt in fn.body:
                probe.visit(stmt)
            probe.require_safe(f"{cls_rec.owner_qualname}.{name}")
            if reg_key_attr is not None and reg_key_attr in probe.self_attr_reads:
                reg_key_read = True
            unknown_attrs = sorted(probe.self_attr_reads - ordered_name_set)
            if unknown_attrs:
                raise ValueError(
                    f"`{cls_rec.owner_qualname}.{name}` reads unowned attribute(s): {', '.join(unknown_attrs)}"
                )

    records_by_name = {rec.simple_name: rec for rec in all_records}

    def _effective_attr_expr_for(cls_rec: _ClassRecord, attr_name: str) -> ast.expr | None:
        visited: set[str] = set()
        queue = [cls_rec]
        by_cls = extra_attr_values[attr_name]
        while queue:
            cur = queue.pop(0)
            if cur.owner_qualname in visited:
                continue
            visited.add(cur.owner_qualname)
            if cur.simple_name in by_cls:
                return by_cls[cur.simple_name]
            for base_expr in cur.cls_node.bases:
                tail = _node_dotted_tail(base_expr)
                if tail is not None and tail in records_by_name:
                    queue.append(records_by_name[tail])
        return None

    def _effective_method_for(
        cls_rec: _ClassRecord,
        method_name: str,
    ) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        visited: set[str] = set()
        queue = [cls_rec]
        while queue:
            cur = queue.pop(0)
            if cur.owner_qualname in visited:
                continue
            visited.add(cur.owner_qualname)
            fn = _methods_of(cur.cls_node).get(method_name)
            if fn is not None and not (_is_abstract_method_def(fn) and _is_placeholder_body(fn.body)):
                return fn
            for base_expr in cur.cls_node.bases:
                tail = _node_dotted_tail(base_expr)
                if tail is not None and tail in records_by_name:
                    queue.append(records_by_name[tail])
        return None

    blocks: list[str] = []
    ordered_members_all = [m for m in enum_members if m in leaf_order_by_member]
    enum_ref = enum_record.owner_qualname
    used_member_names = set(enum_existing) | set(ordered_names) | set(extra_attr_order)
    if reg_key_attr is not None:
        used_member_names.add(reg_key_attr)

    if reg_key_read and reg_key_attr is not None:
        if reg_key_attr not in enum_existing:
            prop_text = f"@property\ndef {reg_key_attr}(self):\n    return self.value"
            blocks.append(textwrap.indent(prop_text, method_indent))

    def _expr_source(expr_node: ast.expr) -> str:
        span = _ast_span_offsets(expr_node, line_offsets, source)
        if span is not None:
            return source[span[0] : span[1]]
        return ast.unparse(expr_node)

    for attr_name in extra_attr_order:
        expr_by_member: dict[str, ast.expr | None] = {
            member: _effective_attr_expr_for(leaf_order_by_member[member], attr_name)
            for member in ordered_members_all
        }
        concrete_exprs = [e for e in expr_by_member.values() if e is not None]
        if not concrete_exprs:
            continue
        ret_ann = f" -> {extra_attr_ann[attr_name]}" if attr_name in extra_attr_ann else ""
        grouped_exprs: list[tuple[list[str], ast.expr]] = []
        expr_key_to_idx: dict[str, int] = {}
        for member in ordered_members_all:
            expr = expr_by_member[member]
            if expr is None:
                continue
            key_s = ast.dump(expr, include_attributes=False)
            idx = expr_key_to_idx.get(key_s)
            if idx is not None:
                grouped_exprs[idx][0].append(member)
            else:
                expr_key_to_idx[key_s] = len(grouped_exprs)
                grouped_exprs.append(([member], expr))

        if len(grouped_exprs) == 1 and len(concrete_exprs) == len(ordered_members_all):
            prop_text = (
                f"@property\n"
                f"def {attr_name}(self){ret_ann}:\n"
                f"    return {_expr_source(grouped_exprs[0][1])}"
            )
            blocks.append(textwrap.indent(prop_text, method_indent))
            continue

        base_default_expr = _effective_attr_expr_for(base_record, attr_name)
        has_default = base_default_expr is not None and len(ordered_members_all) < len(enum_members)
        all_covered = len(concrete_exprs) == len(enum_members)
        exprs_to_check = [expr for _, expr in grouped_exprs]
        if has_default and base_default_expr is not None:
            exprs_to_check.append(base_default_expr)
        pure_values = all(_expr_is_pure(expr) for expr in exprs_to_check)

        prop_lines: list[str] = ["@property", f"def {attr_name}(self){ret_ann}:"]
        if pure_values:
            if all_covered:
                prop_lines.append("    return {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(f"        {enum_ref}.{member}: {_expr_source(member_expr)},")
                prop_lines.append("    }[self]")
            elif has_default and base_default_expr is not None:
                prop_lines.append("    return {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(f"        {enum_ref}.{member}: {_expr_source(member_expr)},")
                prop_lines.append(f"    }}.get(self, {_expr_source(base_default_expr)})")
            else:
                prop_lines.append("    values = {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(f"        {enum_ref}.{member}: {_expr_source(member_expr)},")
                prop_lines.append("    }")
                prop_lines.append("    if self not in values:")
                prop_lines.append(
                    '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")'
                )
                prop_lines.append("    return values[self]")
        else:
            if all_covered:
                prop_lines.append("    return {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(
                            f"        {enum_ref}.{member}: lambda: {_expr_source(member_expr)},"
                        )
                prop_lines.append("    }[self]()")
            elif has_default and base_default_expr is not None:
                prop_lines.append("    return {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(
                            f"        {enum_ref}.{member}: lambda: {_expr_source(member_expr)},"
                        )
                prop_lines.append(f"    }}.get(self, lambda: {_expr_source(base_default_expr)})()")
            else:
                prop_lines.append("    factory = {")
                for member in ordered_members_all:
                    member_expr = expr_by_member[member]
                    if member_expr is not None:
                        prop_lines.append(
                            f"        {enum_ref}.{member}: lambda: {_expr_source(member_expr)},"
                        )
                prop_lines.append("    }.get(self)")
                prop_lines.append("    if factory is None:")
                prop_lines.append(
                    '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")'
                )
                prop_lines.append("    return factory()")
        blocks.append(textwrap.indent("\n".join(prop_lines), method_indent))

    for method_name in ordered_names:
        impl_by_member: dict[str, ast.FunctionDef | ast.AsyncFunctionDef | None] = {
            member: _effective_method_for(leaf_order_by_member[member], method_name)
            for member in ordered_members_all
        }
        concrete_impls = [fn for fn in impl_by_member.values() if fn is not None]
        if not concrete_impls:
            continue

        unique_fn_ids = {id(fn) for fn in concrete_impls}
        is_single_static = (
            len(unique_fn_ids) == 1
            and _method_binding_kind(concrete_impls[0]) is _STATICMETHOD_BINDING
        )
        if len(unique_fn_ids) == 1 and (
            len(concrete_impls) == len(ordered_members_all) or is_single_static
        ):
            sole_fn = concrete_impls[0]
            start_l = statement_start_line(sole_fn)
            end_lines = end_line_numbers(sole_fn)
            if not end_lines:
                raise ValueError(f"missing end line for `{method_name}`")
            raw_method = textwrap.dedent("".join(source_lines[start_l - 1 : end_lines[0]])).rstrip("\n")
            raw_method = _rewrite_self_key_attr_in_text(
                raw_method,
                fn_node=sole_fn,
                key_attr=key_attribute,
                full_source=source,
                line_offsets=line_offsets,
            )
            blocks.append(textwrap.indent(raw_method, method_indent))
            continue

        sig_fn: ast.FunctionDef | ast.AsyncFunctionDef | None = base_methods.get(method_name)
        if sig_fn is None:
            for inter_map in inter_methods_list:
                if method_name in inter_map:
                    sig_fn = inter_map[method_name]
                    break
        if sig_fn is None:
            sig_fn = concrete_impls[0]
        if _method_binding_kind(sig_fn) is not None:
            raise ValueError(
                f"dispatched method `{method_name}` must be an instance method or property"
            )
        expected_shape = _signature_shape(sig_fn)
        for fn in concrete_impls:
            if _signature_shape(fn) != expected_shape:
                raise ValueError(
                    f"leaf implementations of `{method_name}` have incompatible signatures"
                )

        header = _extract_method_header_source(sig_fn, source_lines)
        doc = _extract_docstring(sig_fn)
        is_async = _ShadowEnumAstProbe.is_async_fn(sig_fn)
        returns_none = _returns_none_annotation(sig_fn)
        forward_args = _forward_call_args(sig_fn)
        param_names = _param_names_of(sig_fn)

        grouped_arms: list[tuple[list[str], ast.FunctionDef | ast.AsyncFunctionDef]] = []
        key_to_group_idx: dict[str, int] = {}
        for member in ordered_members_all:
            member_fn = impl_by_member[member]
            if member_fn is None:
                continue
            body_key = _normalized_body_key(member_fn)
            existing_idx = key_to_group_idx.get(body_key)
            if existing_idx is not None:
                grouped_arms[existing_idx][0].append(member)
            else:
                key_to_group_idx[body_key] = len(grouped_arms)
                grouped_arms.append(([member], member_fn))

        base_default_fn = _effective_method_for(base_record, method_name)
        has_default = base_default_fn is not None and len(ordered_members_all) < len(enum_members)
        all_fns_for_yield = [arm_fn for _, arm_fn in grouped_arms]
        if has_default and base_default_fn is not None:
            all_fns_for_yield.append(base_default_fn)
        has_yield = any(_fn_has_direct_yield(fn) for fn in all_fns_for_yield)

        helper_by_member: dict[str, str] = {}
        for arm_members, arm_fn in grouped_arms:
            helper_name = _allocate_unique_name(
                f"_{method_name.lstrip('_')}_{arm_members[0].lower()}",
                used_member_names,
            )
            helper_header = _extract_helper_header_source(sig_fn, helper_name, source_lines)
            arm_body = _extract_method_body_source(
                arm_fn,
                key_attr=key_attribute,
                full_source=source,
                source_lines=source_lines,
                line_offsets=line_offsets,
            )
            helper_text = f"{helper_header}\n{textwrap.indent(arm_body, '    ')}"
            blocks.append(textwrap.indent(helper_text, method_indent))
            for m in arm_members:
                helper_by_member[m] = helper_name

        default_helper_name = ""
        if has_default and base_default_fn is not None:
            default_helper_name = _allocate_unique_name(
                f"_{method_name.lstrip('_')}_default",
                used_member_names,
            )
            default_header = _extract_helper_header_source(sig_fn, default_helper_name, source_lines)
            default_body = _extract_method_body_source(
                base_default_fn,
                key_attr=key_attribute,
                full_source=source,
                source_lines=source_lines,
                line_offsets=line_offsets,
            )
            default_text = f"{default_header}\n{textwrap.indent(default_body, '    ')}"
            blocks.append(textwrap.indent(default_text, method_indent))

        def _invoke_lines(call_expr: str) -> list[str]:
            if is_async and has_yield:
                item_var = _allocate_unique_name("_item", set(param_names))
                return [f"    async for {item_var} in {call_expr}:", f"        yield {item_var}"]
            if has_yield:
                return [f"    yield from {call_expr}"]
            if is_async and returns_none:
                return [f"    await {call_expr}"]
            if is_async:
                return [f"    return await {call_expr}"]
            if returns_none:
                return [f"    {call_expr}"]
            return [f"    return {call_expr}"]

        body_lines: list[str] = []
        if doc is not None:
            body_lines.append(f'    """{doc}"""')
        all_covered = len(helper_by_member) == len(enum_members)
        dict_entries = [
            f"        {enum_ref}.{member}: {enum_ref}.{helper_by_member[member]},"
            for member in ordered_members_all
            if member in helper_by_member
        ]
        if all_covered:
            dispatch_expr = "{\n" + "\n".join(dict_entries) + f"\n    }}[self]({forward_args})"
            body_lines.extend(_invoke_lines(dispatch_expr))
        elif default_helper_name:
            dispatch_expr = (
                "{\n"
                + "\n".join(dict_entries)
                + f"\n    }}.get(self, {enum_ref}.{default_helper_name})({forward_args})"
            )
            body_lines.extend(_invoke_lines(dispatch_expr))
        else:
            handler_var = _allocate_unique_name("_handler", set(param_names))
            body_lines.append(f"    {handler_var} = {{")
            body_lines.extend(dict_entries)
            body_lines.append("    }.get(self)")
            body_lines.append(f"    if {handler_var} is None:")
            body_lines.append(
                '        raise NotImplementedError(f"Unsupported {type(self).__name__}: {self!r}")'
            )
            body_lines.extend(_invoke_lines(f"{handler_var}({forward_args})"))

        method_text = f"{header}\n" + "\n".join(body_lines)
        blocks.append(textwrap.indent(method_text, method_indent))

    return "\n\n".join(blocks)


def _check_stateless_class_record(rec: _ClassRecord) -> None:
    for stmt in rec.cls_node.body:
        fn_node = _ShadowEnumAstProbe.as_function(stmt)
        if fn_node is not None:
            fn_name = fn_node.name
            if fn_name in _FORBIDDEN_STATE_DUNDERS:
                raise ValueError(f"`{rec.owner_qualname}` defines stateful method `{fn_name}`")
            continue
        pair = _single_target_assign_pair(stmt)
        if pair is not None and pair[0] == "__slots__":
            if not _NAMESPACE_PROBE.is_empty_sequence(pair[1]):
                raise ValueError(f"`{rec.owner_qualname}` declares non-empty `__slots__`")


def _analyze_shadow_enum_plan(
    snapshot: CodemodSourceSnapshot,
    *,
    source_path: str,
    class_name: str,
) -> _FoldedShadowEnumPlan:
    source_parsed = snapshot.parsed_module_for_source_path(source_path)
    source = snapshot.sources_by_file_path[source_path]
    source_lines = source.splitlines(keepends=True)
    line_offsets = _line_offsets(source)
    classes = _collect_module_classes(source_parsed.module, source_lines)

    base_record = classes.get(class_name)
    if base_record is None:
        raise ValueError(f"class `{class_name}` not found in {source_path!r}")
    if base_record.enclosing_qualname:
        raise ValueError(f"shadow-enum strategy `{class_name}` must be a top-level class")
    if base_record.cls_node.decorator_list:
        raise ValueError(
            f"shadow-enum strategy `{class_name}` has class decorators; refusing auto-collapse"
        )
    for base_expr in base_record.cls_node.bases:
        tail = _node_dotted_tail(base_expr)
        if tail not in _ALLOWED_ROOT_BASES:
            raise ValueError(
                f"shadow-enum strategy `{class_name}` inherits unsupported base `{ast.unparse(base_expr)}`"
            )
    for kw in base_record.cls_node.keywords:
        if kw.arg == "metaclass" and _node_dotted_tail(kw.value) in _ALLOWED_ROOT_METACLASSES:
            continue
        raise ValueError(
            f"shadow-enum strategy `{class_name}` has unsupported class keyword `{kw.arg}`"
        )

    hierarchy_names: set[str] = {base_record.simple_name}
    hierarchy_records: list[_ClassRecord] = [base_record]
    changed = True
    while changed:
        changed = False
        for rec in classes.values():
            if rec.enclosing_qualname or rec.simple_name in hierarchy_names:
                continue
            if any(_node_dotted_tail(b) in hierarchy_names for b in rec.cls_node.bases):
                for b in rec.cls_node.bases:
                    tail = _node_dotted_tail(b)
                    if tail not in hierarchy_names and tail not in _ALLOWED_ROOT_BASES:
                        raise ValueError(
                            f"subclass `{rec.owner_qualname}` inherits external base `{ast.unparse(b)}`"
                        )
                if rec.cls_node.decorator_list:
                    raise ValueError(
                        f"subclass `{rec.owner_qualname}` has class decorators; refusing auto-collapse"
                    )
                hierarchy_names.add(rec.simple_name)
                hierarchy_records.append(rec)
                changed = True

    if len(hierarchy_records) < 3:
        raise ValueError(
            f"`{class_name}` has fewer than 2 same-file subclasses ({len(hierarchy_records) - 1})"
        )

    for other_path in snapshot.source_file_paths:
        if other_path == source_path:
            continue
        other_src = snapshot.sources_by_file_path[other_path]
        if not any(name in other_src for name in hierarchy_names):
            continue
        other_parsed = snapshot.parsed_module_for_source_path(other_path)
        for other_cls in _ClassDefCollector.collect(other_parsed.module):
            if any(_node_dotted_tail(b) in hierarchy_names for b in other_cls.bases):
                raise ValueError(
                    f"subclass `{other_cls.name}` lives in another module {other_path!r}"
                )

    has_subclass: set[str] = set()
    for rec in hierarchy_records:
        for b in rec.cls_node.bases:
            tail = _node_dotted_tail(b)
            if tail is not None and tail in hierarchy_names:
                has_subclass.add(tail)

    intermediates = tuple(
        rec
        for rec in hierarchy_records
        if rec.simple_name != base_record.simple_name and rec.simple_name in has_subclass
    )
    leaves = tuple(
        rec
        for rec in hierarchy_records
        if rec.simple_name != base_record.simple_name and rec.simple_name not in has_subclass
    )
    if len(leaves) < 2:
        raise ValueError(f"`{class_name}` has fewer than 2 concrete leaves ({len(leaves)})")

    for rec in hierarchy_records:
        _check_stateless_class_record(rec)

    enum_records: dict[str, tuple[_ClassRecord, tuple[str, ...]]] = {}
    enum_lookup_by_ref: dict[str, str] = {}
    for rec in classes.values():
        if not _is_enum_class_def(rec.cls_node):
            continue
        members = _enum_member_names_ordered(rec.cls_node)
        if len(members) < 2:
            continue
        enum_records[rec.owner_qualname] = (rec, members)
        enum_lookup_by_ref[rec.owner_qualname] = rec.owner_qualname
        if not rec.enclosing_qualname:
            enum_lookup_by_ref[rec.simple_name] = rec.owner_qualname

    bindings_by_key: dict[tuple[str, str], list[tuple[_ClassRecord, str]]] = defaultdict(list)
    for leaf in leaves:
        for attr_name, enum_q, member_name in extract_enum_key_bindings_from_class_node(
            leaf.cls_node, enum_lookup_by_ref
        ):
            _enum_rec, enum_members = enum_records[enum_q]
            if member_name in enum_members:
                bindings_by_key[(attr_name, enum_q)].append((leaf, member_name))

    matched_key: tuple[str, str] | None = None
    matched_leaves: list[tuple[_ClassRecord, str]] = []
    for (attr_name, enum_q), pairs in bindings_by_key.items():
        if len(pairs) != len(leaves):
            continue
        distinct_members = {m for _, m in pairs}
        if len(distinct_members) != len(leaves):
            continue
        _enum_rec, enum_members = enum_records[enum_q]
        if len(leaves) == len(enum_members) or (
            len(enum_members) >= 3 and len(leaves) == len(enum_members) - 1
        ):
            matched_key = (attr_name, enum_q)
            matched_leaves = pairs
            break

    if matched_key is None:
        raise ValueError(f"`{class_name}` leaves do not map 1:1 onto a same-file Enum")
    key_attribute, enum_qualname = matched_key
    enum_record, enum_members = enum_records[enum_qualname]
    enum_ref_names = frozenset({enum_record.owner_qualname, enum_record.simple_name})

    exported_all = _module_all_exported_names(source_parsed.module)
    exported_deleted = sorted(exported_all & hierarchy_names)
    if exported_deleted:
        raise ValueError(
            f"cannot collapse `{class_name}`: {', '.join(exported_deleted)} exported in `__all__`"
        )

    source_module = source_parsed.module_name
    for deleted_name in sorted(hierarchy_names):
        string_refusal = _string_import_refusal_reason(snapshot, source_module, deleted_name)
        if string_refusal:
            raise ValueError(string_refusal)
    non_direct = _non_direct_import_refusal_reason(
        snapshot,
        {source_module: frozenset(hierarchy_names)},
        {name: source_path for name in hierarchy_names},
    )
    if non_direct:
        raise ValueError(non_direct)

    aux_map_names: set[str] = set()
    aux_class_map_names: set[str] = set()
    aux_deleted_spans: list[tuple[int, int]] = []
    for stmt in source_parsed.module.body:
        detected_map = _is_aux_registry_map_stmt(
            stmt,
            base_name=base_record.simple_name,
            hierarchy_names=frozenset(hierarchy_names),
            enum_lookup_by_ref=enum_lookup_by_ref,
            enum_qualname=enum_qualname,
            enum_members=enum_members,
        )
        if detected_map is None:
            continue
        end_lines = end_line_numbers(stmt)
        if not end_lines:
            continue
        map_name, is_class_map = detected_map
        if is_class_map:
            aux_class_map_names.add(map_name)
        else:
            aux_map_names.add(map_name)
        aux_deleted_spans.append((statement_start_line(stmt), end_lines[0]))
    all_aux_map_names = frozenset(aux_map_names | aux_class_map_names)
    if all_aux_map_names:
        for stmt in source_parsed.module.body:
            if not _is_aux_map_exhaustiveness_guard(
                stmt,
                aux_map_names=all_aux_map_names,
                enum_names=enum_ref_names,
            ):
                continue
            end_lines = end_line_numbers(stmt)
            if end_lines:
                aux_deleted_spans.append((statement_start_line(stmt), end_lines[0]))

    lookup_methods: dict[str, _LookupMethodSpec] = {}
    if any(_node_dotted_tail(b) == "EnumKeyedStrategyMixin" for b in base_record.cls_node.bases):
        lookup_methods["for_enum_member"] = _LookupMethodSpec(param_name="")
    base_fns = tuple(
        fn
        for stmt in base_record.cls_node.body
        if (fn := _ShadowEnumAstProbe.as_function(stmt)) is not None
    )
    for fn in base_fns:
        detected = _detect_lookup_method(
            fn,
            base_name=base_record.simple_name,
            enum_names=enum_ref_names,
            aux_map_names=frozenset(aux_map_names),
            aux_class_map_names=frozenset(aux_class_map_names),
        )
        if detected is not None:
            lookup_methods[detected[0]] = detected[1]
    for fn in base_fns:
        if fn.name in lookup_methods:
            continue
        projected = _detect_projected_lookup_method(
            fn,
            base_name=base_record.simple_name,
            known_lookup_names=frozenset(lookup_methods),
        )
        if projected is not None:
            lookup_methods[projected[0]] = projected[1]

    folded_methods_source = _build_folded_methods(
        base_record=base_record,
        enum_record=enum_record,
        key_attribute=key_attribute,
        intermediate_records=intermediates,
        leaf_records=tuple(matched_leaves),
        enum_members=enum_members,
        lookup_method_names=frozenset(lookup_methods),
        forbidden_names=frozenset(hierarchy_names) | all_aux_map_names,
        source=source,
        source_lines=source_lines,
        line_offsets=line_offsets,
    )

    deleted_spans = tuple(
        sorted(
            [
                *((rec.first_line, rec.last_line) for rec in hierarchy_records),
                *aux_deleted_spans,
            ]
        )
    )

    source_checker = _CallerReferenceChecker(
        file_path=source_path,
        source=source,
        line_offsets=line_offsets,
        base_local_names=frozenset({base_record.simple_name}),
        deleted_local_names=frozenset(hierarchy_names) | all_aux_map_names,
        aux_map_names=frozenset(aux_map_names),
        aux_class_map_names=frozenset(aux_class_map_names),
        lookup_methods=lookup_methods,
        enum_replacement_name=enum_record.owner_qualname,
        ignored_line_ranges=deleted_spans,
    )
    source_checker.visit(source_parsed.module)
    source_checker.require_valid()

    other_file_replacements: dict[str, str] = {}
    needles = tuple(hierarchy_names | all_aux_map_names)
    for other_path in snapshot.source_file_paths:
        if other_path == source_path:
            continue
        other_source = snapshot.sources_by_file_path[other_path]
        if not any(needle in other_source for needle in needles):
            continue
        other_parsed = snapshot.parsed_module_for_source_path(other_path)
        other_bindings = _bindings_for_parsed_module(
            other_parsed.module, other_parsed.module_name, other_parsed.file_path
        )
        other_offsets = _line_offsets(other_source)
        other_exported = _module_all_exported_names(other_parsed.module)
        base_local: set[str] = set()
        deleted_local: set[str] = set()
        other_aux_local: set[str] = set()
        other_aux_class_local: set[str] = set()
        import_char_edits: list[_CharSpanEdit] = []
        enum_already_imported_as: str | None = None

        for stmt in other_parsed.module.body:
            imp_node = _COLLAPSE_PROBE.as_import_from(stmt)
            if imp_node is None or not _import_from_matches_module(
                other_bindings, imp_node, source_module
            ):
                continue
            removed_aliases: set[str] = set()
            for alias in imp_node.names:
                bound = alias.asname or alias.name
                if alias.name == enum_record.simple_name and not enum_record.enclosing_qualname:
                    enum_already_imported_as = bound
                if alias.name == base_record.simple_name:
                    if bound in other_exported:
                        raise ValueError(
                            f"{other_path}:{imp_node.lineno}: re-exports `{bound}` in `__all__`"
                        )
                    base_local.add(bound)
                    deleted_local.add(bound)
                    removed_aliases.add(alias.name)
                elif alias.name in aux_map_names:
                    if bound in other_exported:
                        raise ValueError(
                            f"{other_path}:{imp_node.lineno}: re-exports `{bound}` in `__all__`"
                        )
                    other_aux_local.add(bound)
                    deleted_local.add(bound)
                    removed_aliases.add(alias.name)
                elif alias.name in aux_class_map_names:
                    if bound in other_exported:
                        raise ValueError(
                            f"{other_path}:{imp_node.lineno}: re-exports `{bound}` in `__all__`"
                        )
                    other_aux_class_local.add(bound)
                    deleted_local.add(bound)
                    removed_aliases.add(alias.name)
                elif alias.name in hierarchy_names:
                    raise ValueError(
                        f"{other_path}:{imp_node.lineno}: imports deleted strategy symbol `{alias.name}`"
                    )
            if removed_aliases:
                imp_ends = end_line_numbers(imp_node)
                if imp_ends:
                    imp_start = other_offsets[statement_start_line(imp_node) - 1]
                    imp_end = other_offsets[imp_ends[0]]
                    remaining = _import_from_remaining_line(
                        imp_node,
                        frozenset(removed_aliases),
                    )
                    import_char_edits.append(
                        _CharSpanEdit(imp_start, imp_end, remaining)
                    )

        if not deleted_local:
            continue

        if enum_record.enclosing_qualname:
            raise ValueError(
                f"{other_path}: cross-module caller of nested-Enum strategy `{base_record.simple_name}` "
                f"(nested Enum `{enum_record.owner_qualname}`)"
            )

        checker = _CallerReferenceChecker(
            file_path=other_path,
            source=other_source,
            line_offsets=other_offsets,
            base_local_names=frozenset(base_local),
            deleted_local_names=frozenset(deleted_local),
            aux_map_names=frozenset(other_aux_local),
            aux_class_map_names=frozenset(other_aux_class_local),
            lookup_methods=lookup_methods,
            enum_replacement_name=enum_already_imported_as or enum_record.simple_name,
            ignored_line_ranges=(),
        )
        checker.visit(other_parsed.module)
        checker.require_valid()
        if checker.needs_enum_import and enum_already_imported_as is None:
            raise ValueError(
                f"{other_path}: annotation rewrite needs `{enum_record.simple_name}` imported from `{source_module}`"
            )
        all_other_edits = (*import_char_edits, *checker.edits)
        if all_other_edits:
            other_file_replacements[other_path] = _apply_char_edits(other_source, all_other_edits)

    return _FoldedShadowEnumPlan(
        source_path=source_path,
        source_module=source_module,
        base_record=base_record,
        enum_record=enum_record,
        key_attribute=key_attribute,
        intermediate_records=intermediates,
        leaf_records=tuple(matched_leaves),
        deleted_line_spans=deleted_spans,
        folded_methods_source=folded_methods_source,
        source_char_edits=tuple(source_checker.edits),
        other_file_replacements=other_file_replacements,
    )


def _trim_following_blank_lines(
    raw_lines: Sequence[str],
    start_idx: int,
    max_blanks: int = 2,
) -> int:
    idx = start_idx
    blanks = 0
    while idx < len(raw_lines) and blanks < max_blanks:
        if raw_lines[idx].strip():
            break
        idx += 1
        blanks += 1
    return idx


def _render_updated_source_file(
    source: str,
    plan: _FoldedShadowEnumPlan,
) -> str:
    """Apply all char-span caller edits, Enum method insertion, and class deletions atomically."""
    offsets = _line_offsets(source)
    raw_lines = source.splitlines(keepends=True)
    char_edits: list[_CharSpanEdit] = list(plan.source_char_edits)

    enum_end_line = plan.enum_record.last_line
    insert_offset = offsets[enum_end_line]
    inserted_block = f"\n{plan.folded_methods_source}\n"
    char_edits.append(_CharSpanEdit(insert_offset, insert_offset, inserted_block))

    for start_line, end_line in plan.deleted_line_spans:
        del_start = offsets[start_line - 1]
        trim_end = _trim_following_blank_lines(raw_lines, end_line)
        del_end = offsets[trim_end]
        char_edits.append(_CharSpanEdit(del_start, del_end, ""))

    return _apply_char_edits(source, char_edits)


@dataclass(frozen=True, kw_only=True)
class CollapseShadowEnumStrategyOperation(RepositorySourceReprovedOperation):
    """Fold a same-file stateless shadow-enum strategy hierarchy onto its mirrored Enum."""

    def source_edits_from_snapshot(
        self,
        snapshot: CodemodSourceSnapshot,
    ) -> tuple[NominalSourceEdit, ...]:
        source_path = self.required_source_path(snapshot, self.operation_key())
        qualname = self.target.qualname
        if not qualname or "." in qualname:
            raise NeedsInput(
                f"collapse-shadow-enum-strategy requires a top-level strategy base class name in {source_path!r}",
                NeededInput.OPERATION,
            )
        plan = _analyze_shadow_enum_plan(
            snapshot,
            source_path=source_path,
            class_name=qualname,
        )
        source = snapshot.sources_by_file_path[source_path]
        total_lines = len(source.splitlines(keepends=True))
        updated_source = _render_updated_source_file(source, plan)
        rationale = self.rationale_text(
            f"Fold shadow-enum strategy `{plan.base_record.owner_qualname}` "
            f"({1 + len(plan.intermediate_records) + len(plan.leaf_records)} classes) "
            f"onto Enum `{plan.enum_record.owner_qualname}`."
        )
        edits: list[NominalSourceEdit] = [
            SourceSpanEdit.from_replacement_lines(
                file_path=source_path,
                start_line=1,
                end_line=total_lines,
                replacement_lines=tuple(updated_source.splitlines(keepends=True)),
                rationale=rationale,
            )
        ]
        for other_path, updated_other in sorted(plan.other_file_replacements.items()):
            other_total = len(snapshot.sources_by_file_path[other_path].splitlines(keepends=True))
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=other_path,
                    start_line=1,
                    end_line=other_total,
                    replacement_lines=tuple(updated_other.splitlines(keepends=True)),
                    rationale=f"Rewrite callers of collapsed shadow-enum strategy `{plan.base_record.owner_qualname}`.",
                )
            )
        return tuple(edits)


def collapse_shadow_enum_strategy_operation(
    file_path: str,
    class_name: str,
    *,
    rationale: str = "",
) -> CollapseShadowEnumStrategyOperation:
    return CollapseShadowEnumStrategyOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=class_name),
        rationale=rationale,
    )


__all__ = (
    "CollapseShadowEnumStrategyOperation",
    "collapse_shadow_enum_strategy_operation",
    "extract_enum_key_bindings_from_class_node",
)
