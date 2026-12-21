"""Classitis codemods: stateful thin-leaf enum-tagged owner collapse and schema-superset DTO merging.

1. `CollapseStatefulLeavesToEnumOperation` (`collapse-stateful-leaves-to-enum`):
   Lifts the stateless-only / no-dataclass / no-type-annotation-ref wall in
   `_find_hollow_subclass_collapses` and `_find_hollow_enum_collapses`.
   Collapses `N >= 2` thin `@dataclass` / `DeclaredFamily` / `Union[...]` leaves
   differing only by a variant tag + 0..2 payload fields into one parameterized
   `@dataclass` owner + `Enum` tag, atomically rewriting `Union[...]` / `|`
   annotations, constructors, and `isinstance` / `match` dispatch sites with zero
   `Any` / `cast`.

2. Schema-superset DTO merging helpers (`select_schema_superset_dto_pairs`,
   `extract_absorbable_optional_dto_fields`, `synthesize_absorb_dto_fields_edits`):
   Unlocks `dto_overlap` clusters beyond `jaccard >= 0.75` where one DTO is a
   clean field superset or differs by 1..2 optional/defaulted dataclass fields.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import (
    PositionedAstNode,
    declared_annotations,
    end_column_offsets,
    end_line_numbers,
    optional_values,
    variadic_parameters,
)
from nominal_refactor_advisor.ast_tools import ParsedModule, ParsedModuleSet
from nominal_refactor_advisor.codemod_payload import (
    PayloadRecordArrayValueCodec,
    codemod_payload_field,
)
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.declared_receivers import (
    DeclaredInstance,
    DeclaredReceiverTyping,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.query_index import RepositoryQueryIndex
from nominal_refactor_advisor.query_records import QueryClassRecord
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _append_import_lines_edit,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _CollapseAstProbe,
    _module_has_future_annotations,
    _non_direct_import_refusal_reason,
    _open_extension_ancestor_refusal_reason,
    _registered_family_refusal_reason,
    _string_import_refusal_reason,
    _TopLevelBindingsCollector,
)
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    _class_keyword_refusal_reason,
    _ClassBodyAttrExtractor,
    _derive_member_names,
    _extract_affix_keyword,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _active_targets_in_module,
    _all_mro_non_init_method_names,
    _annotation_is_classvar_or_initvar,
    _coalesce_line_span_edits,
    _CollapsedClassTarget,
    _dataclass_field_is_kw_only,
    _dataclass_params_for_class,
    _dataclass_rhs_flags,
    _extra_imports_for_expr_sources,
    _find_declared_family_usage_hit,
    _has_dataclass_decorator,
    _node_accesses_subclasses_dunder,
    _normalize_type_expr,
    _ParamSpec,
    _prune_all_exports_edits,
    _prune_dropped_imports_and_add_canonical,
    _source_segment_single_line,
    _TextSpanEdit,
)
from nominal_refactor_advisor.refactors.record_contracts import RecordContractIndex
from functools import singledispatch
from nominal_refactor_advisor.ast_projection import FunctionDefVisitorMixin
from nominal_refactor_advisor.semantic_match import iter_ast_nodes

_MAX_STATEFUL_LEAF_EXTRA_FIELDS = 2
_MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS = 2
_DECLARED_FAMILY_STRIPPED_KEYWORDS: frozenset[str] = frozenset(
    {"affix", "declared_name", "discovery_package"}
)
_ENUM_BASES: frozenset[str] = frozenset(
    {"Enum", "IntEnum", "StrEnum", "Flag", "IntFlag", "ReprEnum"}
)


def _single_line_end_col(node: PositionedAstNode) -> int | None:
    """Return `end_col_offset` when `node` sits on a single line, else `None`."""
    end_lines = end_line_numbers(node)
    end_cols = end_column_offsets(node)
    if not end_lines or not end_cols:
        return None
    if end_lines[0] != node.lineno:
        return None
    return end_cols[0]


@dataclass(frozen=True, slots=True)
class _DataclassFieldDecl:
    """One dataclass instance field (extracted from a leaf or unified onto the owner)."""

    name: str
    annotation_src: str
    normalized_type: str = ""
    default_src: str = ""
    has_default: bool = False
    kw_only: bool = False
    lineno: int = 0
    end_lineno: int = 0
    source_line: str = ""
    source_module_path: str = ""
    source_expr_nodes: tuple[ast.AST, ...] = ()

    def constructor_contract(self) -> tuple[bool, str, bool]:
        return self.has_default, self.default_src, self.kw_only

    def require_initializer_identity(self) -> None:
        if not self.default_src:
            return
        try:
            value = ast.literal_eval(self.default_src)
            hash(value)
        except (ValueError, TypeError) as error:
            raise NeedsInput(
                f"Field `{self.name}` needs the identity and descriptor/default "
                "protocol of its initializer; equal source spelling is not a proof.",
                NeededInput.PROOF,
            ) from error


@dataclass(frozen=True, slots=True)
class _TrivialTagMethodDecl:
    """One 1-line constant-returning method or `@property` lifted from a thin leaf."""

    name: str
    is_property: bool
    return_type_src: str
    normalized_return_type: str
    return_expr_src: str


@dataclass(frozen=True)
class _StatefulLeafFamilyPlan:
    """Validated collapse plan for either a full-family or subset-only stateful-leaf collapse."""

    specs: tuple[_StatefulLeafSpec, ...]
    unified_fields: tuple[_DataclassFieldDecl, ...]
    class_attr_order: tuple[str, ...]
    class_attr_types: Mapping[str, str]
    trivial_method_order: tuple[str, ...]
    trivial_method_meta: Mapping[str, tuple[bool, str, bool]]
    uses_df: bool
    is_subset: bool


@dataclass(frozen=True, slots=True)
class _StatefulLeafSpec(_CollapsedClassTarget):
    """Validated thin-leaf subclass specification for enum-tagged owner collapse."""

    enum_member: str
    tag_value: str
    extra_fields: tuple[_DataclassFieldDecl, ...]
    constructor_params: tuple[_ParamSpec, ...]
    class_attrs: Mapping[str, str]
    class_attr_types: Mapping[str, str]
    is_frozen: bool
    trivial_methods: Mapping[str, _TrivialTagMethodDecl] = field(default_factory=dict)


def _constant_kind_probe(root: ast.AST):
    _r_is_str: bool = False
    _r_is_ellipsis: bool = False
    _r_has_bool: bool = False
    _r_bool_value: bool = False
    for node in iter_ast_nodes(root, ast.Constant):
        val = node.value
        if val is Ellipsis:
            _r_is_ellipsis = True
        elif val is True:
            _r_has_bool = True
            _r_bool_value = True
        elif val is False:
            _r_has_bool = True
            _r_bool_value = False
        elif str(val) == val:
            _r_is_str = True
    return (_r_is_str, _r_is_ellipsis, _r_has_bool, _r_bool_value)


def _is_docstring_or_ellipsis_expr(node: ast.Expr) -> bool:
    _probe_is_str, _probe_is_ellipsis, _, _ = _constant_kind_probe(node.value)
    return _probe_is_str or _probe_is_ellipsis


class _FrozenDecoratorProbe(ast.NodeVisitor):
    """Read `frozen=True/False` from a `@dataclass(...)` call decorator."""

    def __init__(self) -> None:
        self.found: bool = False
        self.frozen: bool = False

    def visit_Call(self, node: ast.Call) -> None:
        for kw in node.keywords:
            if kw.arg == "frozen":
                _, _, _probe_has_bool, _probe_bool_value = _constant_kind_probe(kw.value)
                if _probe_has_bool:
                    self.found = True
                    self.frozen = _probe_bool_value
                    return


class _SimpleSubjectVisitor(ast.NodeVisitor):
    """Verify an expression is a side-effect-free Name or Attribute chain."""

    def __init__(self) -> None:
        self.is_simple: bool = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_simple = True

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.visit(node.value)


class _BitOrOpProbe(ast.NodeVisitor):
    """Detect `ast.BitOr` without an AST type switch."""

    def __init__(self) -> None:
        self.is_bitor: bool = False

    def visit_BitOr(self, node: ast.BitOr) -> None:
        self.is_bitor = True


class _UnionNameProbe(ast.NodeVisitor):
    """Detect `Union` or `typing.Union` subscript targets."""

    def __init__(self) -> None:
        self.is_union: bool = False

    def visit_Name(self, node: ast.Name) -> None:
        self.is_union = node.id == "Union"

    def visit_Attribute(self, node: ast.Attribute) -> None:
        self.is_union = node.attr == "Union"


class _TupleEltsVisitor(ast.NodeVisitor):
    """Extract elements from an `ast.Tuple` or fall back to the single node."""

    def __init__(self) -> None:
        self.is_tuple: bool = False
        self.elts: list[ast.expr] = []

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.is_tuple = True
        self.elts = list(node.elts)


class _UnionExprVisitor(ast.NodeVisitor):
    """Flatten a `|` or `Union[...]` type expression into `(is_pipe_union, arms)`."""

    def __init__(self) -> None:
        self.result: tuple[bool, list[ast.expr]] | None = None

    def visit_BinOp(self, node: ast.BinOp) -> None:
        op_probe = _BitOrOpProbe()
        op_probe.visit(node.op)
        if not op_probe.is_bitor:
            return
        arms: list[ast.expr] = []
        for side in (node.left, node.right):
            nested = _flatten_union_expr_nodes(side)
            if nested is not None and nested[0]:
                arms.extend(nested[1])
            else:
                arms.append(side)
        self.result = (True, arms)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        name_probe = _UnionNameProbe()
        name_probe.visit(node.value)
        if not name_probe.is_union:
            return
        tuple_probe = _TupleEltsVisitor()
        tuple_probe.visit(node.slice)
        if tuple_probe.is_tuple:
            self.result = (False, tuple_probe.elts)
        else:
            self.result = (False, [node.slice])


class _InitSubclassFinder(ast.NodeVisitor):
    """Detect whether a class body defines `__init_subclass__`."""

    def __init__(self) -> None:
        self.found: bool = False

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        if node.name == "__init_subclass__":
            self.found = True


class _FieldAnnAssignFinder(ast.NodeVisitor):
    """Collect annotation and default AST nodes for one named class field."""

    def __init__(self, field_name: str) -> None:
        self._field_name = field_name
        self.expr_nodes: list[ast.AST] = []

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if self.expr_nodes:
            return
        if _CollapseAstProbe().name_id(node.target) == self._field_name:
            self.expr_nodes.append(node.annotation)
            self.expr_nodes.extend(optional_values(node))


class _BaseBodyPartitioner(ast.NodeVisitor):
    """Partition a base class body into docstring, required fields, optional fields, and other statements."""

    def __init__(self, src_lines: Sequence[str], cls_kw_only: bool) -> None:
        self._src_lines = src_lines
        self._cls_kw_only = cls_kw_only
        self.docstring_lines: list[str] = []
        self.req_field_lines: list[str] = []
        self.opt_field_lines: list[str] = []
        self.other_body_lines: list[str] = []
        self._current_index: int = 0
        self._current_stmt_lines: list[str] = []

    def partition(self, body: Sequence[ast.stmt]) -> None:
        for idx, stmt in enumerate(body):
            self._current_index = idx
            end_ln = stmt.end_lineno or stmt.lineno
            self._current_stmt_lines = list(self._src_lines[stmt.lineno - 1 : end_ln])
            self.visit(stmt)

    def visit_Pass(self, node: ast.Pass) -> None:
        return

    def visit_Expr(self, node: ast.Expr) -> None:
        _probe_is_str, _probe_is_ellipsis, _, _ = _constant_kind_probe(node.value)
        if self._current_index == 0 and _probe_is_str:
            self.docstring_lines.extend(self._current_stmt_lines)
            return
        if _probe_is_ellipsis:
            return
        self.other_body_lines.extend(self._current_stmt_lines)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if _CollapseAstProbe().name_id(node.target) is not None and not _annotation_is_classvar_or_initvar(
            node.annotation
        ):
            opt_vals = optional_values(node)
            has_def, _kw, _is_init = (
                _dataclass_rhs_flags(opt_vals[0], self._cls_kw_only)
                if opt_vals
                else (False, self._cls_kw_only, True)
            )
            if has_def:
                self.opt_field_lines.extend(self._current_stmt_lines)
            else:
                self.req_field_lines.extend(self._current_stmt_lines)
            return
        self.other_body_lines.extend(self._current_stmt_lines)

    def generic_visit(self, node: ast.AST) -> None:
        self.other_body_lines.extend(self._current_stmt_lines)


class _ClassInfoUnpacker(ast.NodeVisitor):
    """Extract leaf class names and non-leaf expressions from `isinstance`'s second argument."""

    def __init__(self, leaf_names: frozenset[str]) -> None:
        self._leaf_names = leaf_names
        self.target_names: list[str] = []
        self.other_exprs: list[ast.expr] = []
        self.matched: bool = False

    def visit_Name(self, node: ast.Name) -> None:
        if node.id in self._leaf_names:
            self.target_names.append(node.id)
            self.matched = True

    def visit_Tuple(self, node: ast.Tuple) -> None:
        self.matched = True
        for elt in node.elts:
            elt_name = _CollapseAstProbe().name_id(elt)
            if elt_name is not None and elt_name in self._leaf_names:
                self.target_names.append(elt_name)
            else:
                self.other_exprs.append(elt)


class _StarredArgProbe(ast.NodeVisitor):
    """Detect `ast.Starred` call arguments without a type switch."""

    def __init__(self) -> None:
        self.is_starred: bool = False

    def visit_Starred(self, node: ast.Starred) -> None:
        self.is_starred = True


class _DataclassBodyFieldVisitor(ast.NodeVisitor):
    """Collect dataclass instance fields and method names from a class body without type switches."""

    def __init__(self, source: str, cls_kw_only: bool) -> None:
        self._source = source
        self._src_lines = source.splitlines()
        self._cls_kw_only = cls_kw_only
        self.fields: list[_DataclassFieldDecl] = []
        self.methods: list[str] = []
        self.trivial_tag_methods: list[str] = []
        self.trivial_tag_decls: list[_TrivialTagMethodDecl] = []
        self.unsupported: str = ""

    def visit_Pass(self, node: ast.Pass) -> None:
        return

    def visit_Expr(self, node: ast.Expr) -> None:
        if _is_docstring_or_ellipsis_expr(node):
            return
        self.unsupported = f"unsupported expression statement at line {node.lineno}"

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        field_name = _CollapseAstProbe().name_id(node.target)
        if field_name is None:
            self.unsupported = f"non-name annotated assignment at line {node.lineno}"
            return
        if _annotation_is_classvar_or_initvar(node.annotation):
            return
        if field_name.startswith("__") and field_name.endswith("__"):
            return
        ann_src = _source_segment_single_line(self._source, node.annotation)
        if _is_classvar_annotation_text(ann_src):
            return
        if not ann_src:
            self.unsupported = f"multiline annotation on field `{field_name}`"
            return
        opt_vals = optional_values(node)
        default_src = ""
        has_default = False
        field_kw_only = self._cls_kw_only
        if opt_vals:
            val = opt_vals[0]
            default_src = _source_segment_single_line(self._source, val)
            if not default_src:
                self.unsupported = f"multiline default on field `{field_name}`"
                return
            has_default, field_kw_only, _is_init = _dataclass_rhs_flags(val, self._cls_kw_only)
        end_lines = end_line_numbers(node)
        end_line = end_lines[0] if end_lines else node.lineno
        self.fields.append(
            _DataclassFieldDecl(
                name=field_name,
                annotation_src=ann_src,
                normalized_type=_normalize_type_expr(node.annotation),
                default_src=default_src,
                has_default=has_default,
                kw_only=field_kw_only,
                lineno=node.lineno,
                end_lineno=end_line,
                source_line=self._src_lines[node.lineno - 1].strip(),
            )
        )

    def visit_Assign(self, node: ast.Assign) -> None:
        return

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        decl = _extract_trivial_tag_method_decl(node, self._source)
        if decl is not None:
            self.trivial_tag_methods.append(node.name)
            self.trivial_tag_decls.append(decl)
            return
        self.methods.append(node.name)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.methods.append(node.name)

    def generic_visit(self, node: ast.AST) -> None:
        self.unsupported = f"unsupported statement `{type(node).__name__}` in class body"


def _is_classvar_annotation_text(ann_src: str) -> bool:
    """Return True when `ann_src` denotes a `ClassVar` tag annotation."""
    if not ann_src:
        return False
    return ann_src == "ClassVar" or ann_src.startswith("ClassVar[") or ".ClassVar[" in ann_src


@singledispatch
def _constant_return_value_probe(node: ast.AST):
    del node
    return False

@_constant_return_value_probe.register(ast.Constant)
def _constant_return_value_probe_constant(node: ast.Constant):
    del node
    return True

@_constant_return_value_probe.register(ast.Name)
def _constant_return_value_probe_name(node: ast.Name):
    return node.id not in ('self', 'cls')

@_constant_return_value_probe.register(ast.Attribute)
def _constant_return_value_probe_attribute(node: ast.Attribute):
    return _constant_return_value_probe(node.value) and _simple_subject_expr(node)


@singledispatch
def _trivial_return_stmt_probe(node: ast.AST):
    del node
    return (False, False, [])

@_trivial_return_stmt_probe.register(ast.Expr)
def _trivial_return_stmt_probe_expr(node: ast.Expr):
    _r_is_docstring = False
    _r_is_constant_return = False
    _r_return_values: list[ast.expr] = []
    if _constant_return_value_probe(node.value):
        _r_is_docstring = True
    return (_r_is_docstring, _r_is_constant_return, _r_return_values)

@_trivial_return_stmt_probe.register(ast.Return)
def _trivial_return_stmt_probe_return(node: ast.Return):
    _r_is_docstring = False
    _r_is_constant_return = False
    _r_return_values: list[ast.expr] = []
    opt_vals = optional_values(node)
    if len(opt_vals) != 1:
        return (_r_is_docstring, _r_is_constant_return, _r_return_values)
    ret_val = opt_vals[0]
    if _constant_return_value_probe(ret_val):
        _r_is_constant_return = True
        _r_return_values.append(ret_val)
    return (_r_is_docstring, _r_is_constant_return, _r_return_values)


def _extract_trivial_tag_method_decl(
    node: ast.FunctionDef,
    source: str,
) -> _TrivialTagMethodDecl | None:
    """Extract a 1-line constant-returning method or `@property`, or `None` if non-trivial."""
    args = node.args
    if len(args.args) != 1:
        return None
    if any((args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg)):
        return None
    is_property = False
    if node.decorator_list:
        if len(node.decorator_list) != 1:
            return None
        probe = _CollapseAstProbe()
        decorator_leaf = (probe.name_id(node.decorator_list[0]) or "").rsplit(".", 1)[-1]
        if decorator_leaf != "property":
            return None
        is_property = True
    body = list(node.body)
    if len(body) == 2:
        _doc_probe_is_docstring, _, _ = _trivial_return_stmt_probe(body[0])
        if _doc_probe_is_docstring:
            body = [body[1]]
    if len(body) != 1:
        return None
    _, _ret_probe_is_constant_return, _ret_probe_return_values = _trivial_return_stmt_probe(body[0])
    if not _ret_probe_is_constant_return or len(_ret_probe_return_values) != 1:
        return None
    ret_expr_src = _source_segment_single_line(source, _ret_probe_return_values[0])
    if not ret_expr_src:
        return None
    ret_ann_src = ""
    norm_ret = ""
    ret_anns = declared_annotations(node)
    if ret_anns:
        ret_ann_src = _source_segment_single_line(source, ret_anns[0])
        if ret_ann_src:
            norm_ret = _normalize_type_expr(ret_anns[0])
    return _TrivialTagMethodDecl(
        name=node.name,
        is_property=is_property,
        return_type_src=ret_ann_src,
        normalized_return_type=norm_ret,
        return_expr_src=ret_expr_src,
    )


def _extract_dataclass_body_parts(
    cls_node: ast.ClassDef,
    source: str,
) -> tuple[tuple[_DataclassFieldDecl, ...], tuple[str, ...], tuple[str, ...], str]:
    """Extract dataclass fields, behavioral methods, trivial tag methods, and any unsupported reason."""
    visitor = _DataclassBodyFieldVisitor(source, _dataclass_field_is_kw_only(cls_node))
    for stmt in cls_node.body:
        visitor.visit(stmt)
        if visitor.unsupported:
            return (), (), (), visitor.unsupported
    return (
        tuple(visitor.fields),
        tuple(visitor.methods),
        tuple(visitor.trivial_tag_methods),
        "",
    )


def _extract_dataclass_body_parts_with_decls(
    cls_node: ast.ClassDef,
    source: str,
) -> tuple[
    tuple[_DataclassFieldDecl, ...],
    tuple[str, ...],
    tuple[_TrivialTagMethodDecl, ...],
    str,
]:
    """Extract dataclass fields, behavioral methods, trivial tag decls, and unsupported reason."""
    visitor = _DataclassBodyFieldVisitor(source, _dataclass_field_is_kw_only(cls_node))
    for stmt in cls_node.body:
        visitor.visit(stmt)
        if visitor.unsupported:
            return (), (), (), visitor.unsupported
    return (
        tuple(visitor.fields),
        tuple(visitor.methods),
        tuple(visitor.trivial_tag_decls),
        "",
    )


def _class_is_frozen_dataclass(cls_node: ast.ClassDef) -> bool:
    for dec in cls_node.decorator_list:
        probe = _FrozenDecoratorProbe()
        probe.visit(dec)
        if probe.found:
            return probe.frozen
    return False


def _simple_subject_expr(expr: ast.expr) -> bool:
    """Return True when `expr` is a side-effect-free Name or Attribute chain."""
    visitor = _SimpleSubjectVisitor()
    visitor.visit(expr)
    return visitor.is_simple


def _flatten_union_expr_nodes(expr: ast.expr) -> tuple[bool, list[ast.expr]] | None:
    """Return `(is_pipe_union, arms)` for a `|` or `Union[...]` type expression, else `None`."""
    visitor = _UnionExprVisitor()
    visitor.visit(expr)
    return visitor.result


def _expr_is_pure_type_union_with_leaf(expr: ast.expr, leaf_names: frozenset[str]) -> bool:
    """True if `expr` is a `|` or `Union[...]` containing at least one collapsed leaf name."""
    flattened = _flatten_union_expr_nodes(expr)
    if flattened is None:
        return False
    _style, arms = flattened
    return any(
        match_name in leaf_names
        for arm in arms
        if (match_name := _CollapseAstProbe().name_id(arm)) is not None
    )


def _find_open_paren_after_name(source_lines: Sequence[str], lineno: int, end_col: int) -> int | None:
    """Return the 0-based column immediately after `(` following `end_col` on `lineno`."""
    if lineno < 1 or lineno > len(source_lines):
        return None
    tail = source_lines[lineno - 1][end_col:]
    stripped = tail.lstrip(" \t")
    if stripped.startswith("("):
        return end_col + (len(tail) - len(stripped)) + 1
    return None


def _deduce_kind_names(
    base_name: str,
    used_names: frozenset[str],
    used_fields: frozenset[str],
) -> tuple[str, str]:
    """Choose collision-free `(KindEnumName, kind_field_name)` for `base_name`."""
    enum_name = f"{base_name}Kind"
    if enum_name in used_names:
        enum_name = f"{base_name}Variant"
        if enum_name in used_names:
            raise NeedsInput(
                f"Both `{base_name}Kind` and `{base_name}Variant` already exist in module.",
                NeededInput.PROOF,
            )
    field_name = "kind" if "kind" not in used_fields else "variant"
    if field_name in used_fields:
        raise NeedsInput(
            f"Both `kind` and `variant` fields already exist on `{base_name}` hierarchy.",
            NeededInput.PROOF,
        )
    return enum_name, field_name


def _deduce_variant_class_name(base_name: str, bound_names: frozenset[str]) -> str:
    """Pick an unused parameterized subclass name for subset-only stateful leaf collapse."""
    for candidate in (f"{base_name}Variant", f"{base_name}Leaf", f"{base_name}Entry"):
        if candidate not in bound_names:
            return candidate
    idx = 2
    while f"{base_name}Variant{idx}" in bound_names:
        idx += 1
    return f"{base_name}Variant{idx}"


def _validate_stateful_leaf_family(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    parsed_by_path: Mapping[str, ParsedModule],
    explicit_targets: Sequence[SourceRewriteTarget],
) -> _StatefulLeafFamilyPlan:
    """Validate and extract a stateful thin-leaf hierarchy collapsible to enum-tagged owner."""
    index = snapshot.overlap_class_index
    base_parsed = parsed_by_path[base.file_path]

    uses_df = any(
        (_CollapseAstProbe().name_id(b) or "").rsplit(".", 1)[-1] == DeclaredFamily.__name__
        for b in base.node.bases
    )
    kw_refusal = _class_keyword_refusal_reason(
        base.node,
        allow_standard_metaclass=True,
        allow_declared_name=uses_df,
    )
    if kw_refusal:
        raise NeedsInput(f"`{base.qualname}` {kw_refusal}", NeededInput.PROOF)

    for reason in (
        _registered_family_refusal_reason(snapshot, base),
        _open_extension_ancestor_refusal_reason(snapshot, base),
    ):
        if reason:
            raise NeedsInput(reason, NeededInput.SOURCE_CHANGE)

    # A failed MRO proof is not evidence that inherited protocols are absent.
    base_mro = snapshot.class_overlap_verdicts.linearized(base.symbol)
    for anc_sym in base_mro:
        anc_facts = index.classes_by_symbol.get(anc_sym)
        if anc_facts is None:
            if anc_sym == "builtins.object":
                continue
            raise NeedsInput(
                f"Inherited provider `{anc_sym}` needs its complete constructor and "
                "record protocol before adding a tag.", NeededInput.PROOF,
            )
        for constructor_hook in ("__init__", "__new__", "__post_init__"):
            if constructor_hook in anc_facts.method_names:
                raise NeedsInput(
                    f"`{anc_facts.qualname}.{constructor_hook}` needs its complete "
                    "constructor binding proof before adding a tag.", NeededInput.PROOF,
                )
        anc_leaf = anc_facts.simple_name
        if anc_leaf == DeclaredFamily.__name__:
            uses_df = True
            continue
        if anc_leaf in _ENUM_BASES:
            raise NeedsInput(
                f"`{base.qualname}` already inherits from `{anc_leaf}`.",
                NeededInput.PROOF,
            )
        anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
        if _node_accesses_subclasses_dunder(anc_cls.node):
            raise NeedsInput(
                f"`{anc_cls.qualname}` calls `.__subclasses__()`; collapsing leaves would break discovery.",
                NeededInput.PROOF,
            )
        init_sub_finder = _InitSubclassFinder()
        for stmt in anc_cls.node.body:
            init_sub_finder.visit(stmt)
        if init_sub_finder.found:
            raise NeedsInput(
                f"`{anc_cls.qualname}` defines `__init_subclass__`; collapsing leaves would break registration.",
                NeededInput.PROOF,
            )

    if uses_df:
        df_hit = _find_declared_family_usage_hit(
            snapshot,
            frozenset({base.facts.simple_name}),
        )
        if df_hit is not None:
            hit_path, hit_line, hit_expr = df_hit
            raise NeedsInput(
                f"`{hit_path}:{hit_line}` calls/reads `DeclaredFamily` API `{hit_expr}`; "
                f"collapsing leaves of `{base.qualname}` would break `DeclaredFamily` registration.",
                NeededInput.PROOF,
            )

    all_direct_syms = sorted(
        (
            sym
            for sym in index.children_by_symbol.get(base.symbol, ())
            if sym != base.symbol and sym in index.classes_by_symbol
        ),
        key=lambda s: (
            index.classes_by_symbol[s].file_path,
            index.classes_by_symbol[s].line,
        ),
    )
    if explicit_targets:
        leaf_objs = tuple(OverlapClass.require(snapshot, tgt) for tgt in explicit_targets)
    else:
        leaf_objs = tuple(OverlapClass.for_symbol(snapshot, sym) for sym in all_direct_syms)
    is_subset = bool(explicit_targets) and (
        frozenset(leaf.symbol for leaf in leaf_objs) < frozenset(all_direct_syms)
    )

    if len(leaf_objs) < 2:
        raise NeedsInput(
            f"`{base.qualname}` needs at least 2 thin leaf subclasses (found {len(leaf_objs)}).",
            NeededInput.PROOF,
        )

    base_params = (
        _dataclass_params_for_class(snapshot, base)
        if _has_dataclass_decorator(base.node)
        else ()
    )
    base_param_names = frozenset(p.name for p in base_params)

    raw_leaf_info: list[
        tuple[
            OverlapClass,
            ParsedModule,
            tuple[_DataclassFieldDecl, ...],
            tuple[_ParamSpec, ...],
            Mapping[str, str],
            Mapping[str, str],
            bool,
            Mapping[str, _TrivialTagMethodDecl],
        ]
    ] = []
    class_attr_order: list[str] = []
    class_attr_types: dict[str, str] = {}

    for leaf in leaf_objs:
        if index.descendant_symbols(leaf.symbol):
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` has subclasses; collapse or flatten them first.",
                NeededInput.PROOF,
            )
        if len(leaf.node.bases) != 1:
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` has multiple bases; cannot collapse into single owner.",
                NeededInput.PROOF,
            )
        leaf_kw_refusal = _class_keyword_refusal_reason(
            leaf.node,
            allow_standard_metaclass=False,
            allow_declared_name=uses_df,
        )
        if leaf_kw_refusal:
            raise NeedsInput(f"Leaf `{leaf.qualname}` {leaf_kw_refusal}", NeededInput.PROOF)
        reg_reason = _registered_family_refusal_reason(snapshot, leaf)
        if reg_reason:
            raise NeedsInput(reg_reason, NeededInput.SOURCE_CHANGE)
        open_reason = _open_extension_ancestor_refusal_reason(snapshot, leaf)
        if open_reason:
            raise NeedsInput(open_reason, NeededInput.SOURCE_CHANGE)
        leaf_parsed = parsed_by_path[leaf.file_path]
        str_reason = _string_import_refusal_reason(
            snapshot, leaf_parsed.module_name, leaf.facts.simple_name
        )
        if str_reason:
            raise NeedsInput(str_reason, NeededInput.PROOF)

        fields, methods, trivial_decls, unsupported = _extract_dataclass_body_parts_with_decls(
            leaf.node, leaf_parsed.source
        )
        if unsupported:
            raise NeedsInput(f"Leaf `{leaf.qualname}` has {unsupported}.", NeededInput.PROOF)
        if methods:
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` defines method(s) {', '.join(methods)}; "
                "lift shared behavior to base before collapsing.",
                NeededInput.PROOF,
            )
        trivial_by_name = {d.name: d for d in trivial_decls}
        overridden = tuple(f.name for f in fields if f.name in base_param_names)
        if overridden:
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` overrides inherited fields {overridden}; "
                "the renderer retains the base declarations, so their variant-specific "
                "descriptor/default contracts need a preservation proof.", NeededInput.PROOF,
            )
        extra_fields = tuple(f for f in fields if f.name not in base_param_names)
        if len(extra_fields) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS:
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` declares {len(extra_fields)} extra fields "
                f"(max {_MAX_STATEFUL_LEAF_EXTRA_FIELDS}).",
                NeededInput.PROOF,
            )

        # Extract any constant ClassVar / literal class attributes on the leaf.
        attr_extractor = _ClassBodyAttrExtractor(leaf_parsed.source)
        attr_extractor.inspect_class(leaf.node)
        leaf_class_attrs: dict[str, str] = {}
        leaf_class_attr_types: dict[str, str] = {}
        dc_field_names = {f.name for f in fields}
        for attr_name in attr_extractor.attr_order:
            if attr_name in dc_field_names:
                continue
            if attr_name not in attr_extractor.attr_values or not attr_extractor.attr_is_pure.get(
                attr_name, False
            ):
                raise NeedsInput(
                    f"Leaf `{leaf.qualname}` has non-constant class attribute `{attr_name}`.",
                    NeededInput.SOURCE_CHANGE,
                )
            leaf_class_attrs[attr_name] = attr_extractor.attr_values[attr_name]
            ann_t = attr_extractor.attr_annotations.get(attr_name, "")
            if ann_t:
                leaf_class_attr_types[attr_name] = ann_t
                if attr_name not in class_attr_types:
                    class_attr_types[attr_name] = ann_t
            if attr_name not in class_attr_order:
                class_attr_order.append(attr_name)

        if not _has_dataclass_decorator(leaf.node):
            raise NeedsInput(
                f"Leaf `{leaf.qualname}` needs its actual dataclass constructor, "
                "equality and mutability metadata before tagging; annotations alone "
                "do not declare instance fields or generated methods.", NeededInput.PROOF,
            )
        ctor_params = (
            _dataclass_params_for_class(snapshot, leaf)
            if _has_dataclass_decorator(leaf.node)
            else base_params
        )
        raw_leaf_info.append(
            (
                leaf,
                leaf_parsed,
                extra_fields,
                ctor_params,
                leaf_class_attrs,
                leaf_class_attr_types,
                _class_is_frozen_dataclass(leaf.node),
                trivial_by_name,
            )
        )

    # Every constant class attribute carried on leaves must be present on all leaves.
    for attr_name in class_attr_order:
        if not all(attr_name in info[4] for info in raw_leaf_info):
            raise NeedsInput(
                f"Class attribute `{attr_name}` is not defined on all collapsed leaves of `{base.qualname}`.",
                NeededInput.PROOF,
            )

    # Derive enum member names cleanly using the existing naming rule.
    affix = _extract_affix_keyword(base.node) if uses_df else ""
    leaf_simple_names = tuple(info[0].facts.simple_name for info in raw_leaf_info)
    member_name_map = _derive_member_names(
        leaf_simple_names,
        base.facts.simple_name,
        affix,
    )
    if len(member_name_map) != len(raw_leaf_info):
        raise NeedsInput(
            f"Could not derive unique Enum member names for leaves of `{base.qualname}`.",
            NeededInput.PROOF,
        )

    specs: list[_StatefulLeafSpec] = []
    for info in raw_leaf_info:
        member_name = member_name_map[info[0].facts.simple_name]
        leaf, leaf_parsed, extra_fields, ctor_params, c_attrs, c_types, is_frozen, triv_map = info
        specs.append(
            _StatefulLeafSpec(
                cls_obj=leaf,
                module_name=leaf_parsed.module_name,
                enum_member=member_name,
                tag_value=member_name.lower(),
                extra_fields=extra_fields,
                constructor_params=ctor_params,
                class_attrs=c_attrs,
                class_attr_types=c_types,
                is_frozen=is_frozen,
                trivial_methods=triv_map,
            )
        )

    # A tag cannot replace per-variant field presence, order or mutability.
    first_leaf = specs[0]
    first_schema = tuple(decl.name for decl in first_leaf.extra_fields)
    for spec in specs[1:]:
        schema = tuple(decl.name for decl in spec.extra_fields)
        if schema != first_schema:
            raise NeedsInput(
                f"`{first_leaf.simple_name}` declares payload fields {first_schema}, "
                f"but `{spec.simple_name}` declares {schema}; one tagged owner would "
                "erase per-variant field presence or order. Keep the nominal variants.",
                NeededInput.SOURCE_CHANGE,
            )
        if spec.is_frozen != first_leaf.is_frozen:
            raise NeedsInput(
                f"`{first_leaf.simple_name}` and `{spec.simple_name}` have different "
                "dataclass mutability contracts; one owner cannot preserve both.",
                NeededInput.SOURCE_CHANGE,
            )

    # Only identical payload contracts can share one declaration; never widen them.
    field_order: list[str] = []
    decls_by_field: dict[str, list[tuple[_StatefulLeafSpec, _DataclassFieldDecl]]] = defaultdict(list)
    for spec in specs:
        for fdecl in spec.extra_fields:
            if fdecl.name not in decls_by_field:
                field_order.append(fdecl.name)
            decls_by_field[fdecl.name].append((spec, fdecl))

    unified_fields: list[_DataclassFieldDecl] = []
    receiver_types = DeclaredReceiverTyping.from_modules(
        ParsedModuleSet.of(snapshot.parsed_modules)
    ).scanned_instance_typing(allowed_stub_roots=frozenset({"builtins"}))
    for fname in field_order:
        entries = decls_by_field[fname]
        first_spec, first_decl = entries[0]
        for _spec, declaration in entries:
            declaration.require_initializer_identity()
        for other_spec, other_decl in entries[1:]:
            if first_decl.normalized_type != other_decl.normalized_type:
                raise NeedsInput(
                    f"Field `{fname}` has incompatible types across leaves: "
                    f"`{first_spec.simple_name}` ({first_decl.annotation_src}) vs "
                    f"`{other_spec.simple_name}` ({other_decl.annotation_src}).",
                    NeededInput.PROOF,
                )
        first_type = receiver_types.member_read(
            first_spec.cls_obj.symbol, fname, DeclaredInstance((first_spec.cls_obj.symbol,))
        )
        if not first_type.declared_items():
            raise NeedsInput(
                f"Field `{first_spec.simple_name}.{fname}` needs its declared type "
                "identity before sharing an annotation.", NeededInput.PROOF,
            )
        for other_spec, other_decl in entries[1:]:
            other_type = receiver_types.member_read(
                other_spec.cls_obj.symbol, fname, DeclaredInstance((other_spec.cls_obj.symbol,))
            )
            if first_type != other_type:
                raise NeedsInput(
                    f"Field `{fname}` has different or unprojected declared type identities "
                    f"on `{first_spec.simple_name}` and `{other_spec.simple_name}`; "
                    "equal annotation spelling does not prove one field contract.", NeededInput.PROOF,
                )
            if other_decl.constructor_contract() != first_decl.constructor_contract():
                raise NeedsInput(
                    f"Field `{fname}` has different default or keyword-only contracts "
                    f"on `{first_spec.simple_name}` and `{other_spec.simple_name}`; "
                    "one owner cannot replace those constructor obligations.",
                    NeededInput.SOURCE_CHANGE,
                )
        if first_decl.kw_only:
            raise NeedsInput(
                f"Field `{first_spec.simple_name}.{fname}` is keyword-only; this "
                "owner renderer does not preserve that constructor protocol.",
                NeededInput.SOURCE_CHANGE,
            )
        # Find AST nodes for annotation/default so we can copy any needed imports to base's module.
        ann_finder = _FieldAnnAssignFinder(fname)
        for stmt in first_spec.cls_obj.node.body:
            ann_finder.visit(stmt)
            if ann_finder.expr_nodes:
                break
        expr_nodes = ann_finder.expr_nodes

        unified_fields.append(
            replace(
                first_decl,
                source_module_path=first_spec.cls_obj.file_path,
                source_expr_nodes=tuple(expr_nodes),
            )
        )

    base_member_names = _all_mro_non_init_method_names(snapshot, base)
    trivial_method_order: list[str] = []
    for spec in specs:
        for mname in spec.trivial_methods:
            if mname not in trivial_method_order:
                trivial_method_order.append(mname)
    trivial_method_meta: dict[str, tuple[bool, str, bool]] = {}
    for mname in trivial_method_order:
        defining = [spec.trivial_methods[mname] for spec in specs if mname in spec.trivial_methods]
        prop_flags = {d.is_property for d in defining}
        if len(prop_flags) > 1:
            raise NeedsInput(
                f"Trivial method `{mname}` mixes `@property` and plain method across leaves of `{base.qualname}`.",
                NeededInput.PROOF,
            )
        is_prop = next(iter(prop_flags))
        all_define = len(defining) == len(specs)
        if not all_define and not (is_subset and mname in base_member_names):
            missing_leaves = [s.simple_name for s in specs if mname not in s.trivial_methods]
            raise NeedsInput(
                f"Trivial method `{mname}` is missing on leaf(ves) {', '.join(missing_leaves)} "
                f"and not defined on `{base.qualname}`.",
                NeededInput.PROOF,
            )
        norm_rets = {d.normalized_return_type for d in defining if d.normalized_return_type}
        ret_ann = ""
        if len(norm_rets) == 1:
            ret_ann = next((d.return_type_src for d in defining if d.return_type_src), "")
        trivial_method_meta[mname] = (is_prop, ret_ann, all_define)

    return _StatefulLeafFamilyPlan(
        specs=tuple(specs),
        unified_fields=tuple(unified_fields),
        class_attr_order=tuple(class_attr_order),
        class_attr_types=class_attr_types,
        trivial_method_order=tuple(trivial_method_order),
        trivial_method_meta=trivial_method_meta,
        uses_df=uses_df,
        is_subset=is_subset,
    )


def _render_kind_enum_and_owner_lines(
    *,
    base: OverlapClass,
    base_source: str,
    kind_enum_name: str,
    kind_field_name: str,
    specs: Sequence[_StatefulLeafSpec],
    unified_fields: Sequence[_DataclassFieldDecl],
    class_attr_order: Sequence[str],
    class_attr_types: Mapping[str, str],
    trivial_method_order: Sequence[str],
    trivial_method_meta: Mapping[str, tuple[bool, str, bool]],
    uses_df: bool,
) -> tuple[tuple[str, ...], bool]:
    """Render `<Base>Kind(Enum)` + updated `@dataclass` owner class lines.

    Returns `(lines_with_newlines, added_dataclass_decorator)`.
    """
    src_lines = base_source.splitlines()
    base_indent = " " * base.node.col_offset
    body_indent = base_indent + "    "

    out: list[str] = []
    # 1. Render `<Base>Kind(Enum)` immediately above `class <Base>`.
    out.append(f"{base_indent}class {kind_enum_name}(Enum):")
    out.append(f'{body_indent}"""Variant tag for `{base.facts.simple_name}`."""')
    out.append("")
    for spec in specs:
        out.append(f"{body_indent}{spec.enum_member} = {spec.tag_value!r}")
    for attr_name in class_attr_order:
        ret_type = class_attr_types.get(attr_name, "")
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {attr_name}(self){ret_ann}:")
        out.append(f"{body_indent}    match self:")
        for spec in specs:
            out.append(f"{body_indent}        case {kind_enum_name}.{spec.enum_member}:")
            out.append(f"{body_indent}            return {spec.class_attrs[attr_name]}")
    for mname in trivial_method_order:
        is_prop, ret_type, all_define = trivial_method_meta[mname]
        if not all_define:
            continue
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        if is_prop:
            out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {mname}(self){ret_ann}:")
        out.append(f"{body_indent}    match self:")
        for spec in specs:
            out.append(f"{body_indent}        case {kind_enum_name}.{spec.enum_member}:")
            out.append(
                f"{body_indent}            return {spec.trivial_methods[mname].return_expr_src}"
            )
    out.append("")
    out.append("")

    # 2. Render decorators for `class <Base>`.
    already_dc = _has_dataclass_decorator(base.node)
    added_dataclass = not already_dc
    for dec in base.node.decorator_list:
        dec_start = dec.lineno - 1
        dec_end = dec.end_lineno or dec.lineno
        for line in src_lines[dec_start:dec_end]:
            out.append(line)
    if added_dataclass:
        all_frozen = all(spec.is_frozen for spec in specs)
        dc_dec = "@dataclass(frozen=True)" if all_frozen else "@dataclass"
        out.append(f"{base_indent}{dc_dec}")

    # 3. Render `class <Base>(...):` header, stripping `DeclaredFamily` if present.
    kept_bases: list[str] = []
    for b_node in base.node.bases:
        b_name = (_CollapseAstProbe().name_id(b_node) or "").rsplit(".", 1)[-1]
        if uses_df and b_name == DeclaredFamily.__name__:
            continue
        b_seg = _source_segment_single_line(base_source, b_node)
        if b_seg:
            kept_bases.append(b_seg)
    kept_kws: list[str] = []
    for kw in base.node.keywords:
        if uses_df and kw.arg in _DECLARED_FAMILY_STRIPPED_KEYWORDS:
            continue
        val_seg = _source_segment_single_line(base_source, kw.value)
        if kw.arg:
            kept_kws.append(f"{kw.arg}={val_seg}")
        elif val_seg:
            kept_kws.append(f"**{val_seg}")
    header_parts = [*kept_bases, *kept_kws]
    if header_parts:
        out.append(f"{base_indent}class {base.facts.simple_name}({', '.join(header_parts)}):")
    else:
        out.append(f"{base_indent}class {base.facts.simple_name}:")

    # 4. Partition existing base body into docstring, non-default fields, default fields, and rest.
    docstring_lines: list[str] = []
    cls_kw_only = _dataclass_field_is_kw_only(base.node)
    partitioner = _BaseBodyPartitioner(src_lines, cls_kw_only)
    partitioner.partition(base.node.body)
    docstring_lines.extend(partitioner.docstring_lines)
    base_req_field_lines = partitioner.req_field_lines
    base_opt_field_lines = partitioner.opt_field_lines
    other_body_lines = partitioner.other_body_lines

    # Emit docstring, required fields (including `kind: BaseKind`), optional fields, then methods.
    if docstring_lines:
        out.extend(docstring_lines)
        out.append("")
    out.extend(base_req_field_lines)
    out.append(f"{body_indent}{kind_field_name}: {kind_enum_name}")
    for ufield in unified_fields:
        if not ufield.has_default:
            out.append(f"{body_indent}{ufield.name}: {ufield.annotation_src}")
    out.extend(base_opt_field_lines)
    for ufield in unified_fields:
        if ufield.has_default:
            out.append(
                f"{body_indent}{ufield.name}: {ufield.annotation_src} = {ufield.default_src}"
            )
    for attr_name in class_attr_order:
        ret_type = class_attr_types.get(attr_name, "")
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {attr_name}(self){ret_ann}:")
        out.append(f"{body_indent}    return self.{kind_field_name}.{attr_name}")
    for mname in trivial_method_order:
        is_prop, ret_type, all_define = trivial_method_meta[mname]
        if not all_define:
            continue
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        if is_prop:
            out.append(f"{body_indent}@property")
            out.append(f"{body_indent}def {mname}(self){ret_ann}:")
            out.append(f"{body_indent}    return self.{kind_field_name}.{mname}")
        else:
            out.append(f"{body_indent}def {mname}(self){ret_ann}:")
            out.append(f"{body_indent}    return self.{kind_field_name}.{mname}()")
    if other_body_lines:
        out.append("")
        out.extend(other_body_lines)

    return tuple(f"{line}\n" for line in out), added_dataclass


def _render_kind_enum_and_variant_lines(
    *,
    base: OverlapClass,
    base_source: str,
    base_start: int,
    base_end: int,
    base_has_defaults: bool,
    kind_enum_name: str,
    kind_field_name: str,
    variant_class_name: str,
    specs: Sequence[_StatefulLeafSpec],
    unified_fields: Sequence[_DataclassFieldDecl],
    class_attr_order: Sequence[str],
    class_attr_types: Mapping[str, str],
    trivial_method_order: Sequence[str],
    trivial_method_meta: Mapping[str, tuple[bool, str, bool]],
) -> tuple[str, ...]:
    """Keep `class <Base>` untouched and append `<Base>Kind(Enum)` + `<Base>Variant(<Base>)`."""
    src_lines = base_source.splitlines()
    base_indent = " " * base.node.col_offset
    body_indent = base_indent + "    "

    out: list[str] = list(src_lines[base_start - 1 : base_end])
    out.append("")
    out.append("")

    out.append(f"{base_indent}class {kind_enum_name}(Enum):")
    out.append(f'{body_indent}"""Variant tag for collapsed thin leaves of `{base.facts.simple_name}`."""')
    out.append("")
    for spec in specs:
        out.append(f"{body_indent}{spec.enum_member} = {spec.tag_value!r}")
    for attr_name in class_attr_order:
        ret_type = class_attr_types.get(attr_name, "")
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {attr_name}(self){ret_ann}:")
        out.append(f"{body_indent}    match self:")
        for spec in specs:
            out.append(f"{body_indent}        case {kind_enum_name}.{spec.enum_member}:")
            out.append(f"{body_indent}            return {spec.class_attrs[attr_name]}")
    for mname in trivial_method_order:
        is_prop, ret_type, all_define = trivial_method_meta[mname]
        if not all_define:
            continue
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        if is_prop:
            out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {mname}(self){ret_ann}:")
        out.append(f"{body_indent}    match self:")
        for spec in specs:
            out.append(f"{body_indent}        case {kind_enum_name}.{spec.enum_member}:")
            out.append(
                f"{body_indent}            return {spec.trivial_methods[mname].return_expr_src}"
            )
    out.append("")
    out.append("")

    all_frozen = all(spec.is_frozen for spec in specs)
    dc_args: list[str] = []
    if all_frozen:
        dc_args.append("frozen=True")
    if base_has_defaults:
        dc_args.append("kw_only=True")
    dc_dec = f"@dataclass({', '.join(dc_args)})" if dc_args else "@dataclass"
    out.append(f"{base_indent}{dc_dec}")
    out.append(f"{base_indent}class {variant_class_name}({base.facts.simple_name}):")
    out.append(f'{body_indent}"""Parameterized thin-leaf subclass of `{base.facts.simple_name}`."""')
    out.append("")
    out.append(f"{body_indent}{kind_field_name}: {kind_enum_name}")
    for ufield in unified_fields:
        if not ufield.has_default:
            out.append(f"{body_indent}{ufield.name}: {ufield.annotation_src}")
    for ufield in unified_fields:
        if ufield.has_default:
            out.append(
                f"{body_indent}{ufield.name}: {ufield.annotation_src} = {ufield.default_src}"
            )
    for attr_name in class_attr_order:
        ret_type = class_attr_types.get(attr_name, "")
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        out.append(f"{body_indent}@property")
        out.append(f"{body_indent}def {attr_name}(self){ret_ann}:")
        out.append(f"{body_indent}    return self.{kind_field_name}.{attr_name}")
    for mname in trivial_method_order:
        is_prop, ret_type, all_define = trivial_method_meta[mname]
        ret_ann = f" -> {ret_type}" if ret_type else ""
        out.append("")
        if all_define:
            if is_prop:
                out.append(f"{body_indent}@property")
                out.append(f"{body_indent}def {mname}(self){ret_ann}:")
                out.append(f"{body_indent}    return self.{kind_field_name}.{mname}")
            else:
                out.append(f"{body_indent}def {mname}(self){ret_ann}:")
                out.append(f"{body_indent}    return self.{kind_field_name}.{mname}()")
        else:
            if is_prop:
                out.append(f"{body_indent}@property")
            out.append(f"{body_indent}def {mname}(self){ret_ann}:")
            out.append(f"{body_indent}    match self.{kind_field_name}:")
            for spec in specs:
                if mname in spec.trivial_methods:
                    out.append(f"{body_indent}        case {kind_enum_name}.{spec.enum_member}:")
                    out.append(
                        f"{body_indent}            return {spec.trivial_methods[mname].return_expr_src}"
                    )
            out.append(f"{body_indent}        case _:")
            fallback = f"super().{mname}" if is_prop else f"super().{mname}()"
            out.append(f"{body_indent}            return {fallback}")

    return tuple(f"{line}\n" for line in out)


class _StatefulLeafRefRewriter(FunctionDefVisitorMixin, ast.NodeVisitor):
    """Rewrite annotations, constructors, `isinstance`, and `match` sites for collapsed leaves."""

    def __init__(
        self,
        *,
        specs_by_leaf: Mapping[str, _StatefulLeafSpec],
        all_collapsed_leaves: frozenset[str],
        excluded_class_ids: frozenset[int],
        source: str,
        base_name: str,
        kind_enum_name: str,
        kind_field_name: str,
    ) -> None:
        self._specs_by_leaf = specs_by_leaf
        self._all_collapsed_leaves = all_collapsed_leaves
        self._excluded_class_ids = excluded_class_ids
        self._source = source
        self._source_lines = source.splitlines()
        self._base_name = base_name
        self._kind_enum_name = kind_enum_name
        self._kind_field_name = kind_field_name
        self._annotation_depth = 0
        self.span_edits: list[_TextSpanEdit] = []
        self.needs_base_import = False
        self.needs_kind_import = False
        self.rewritten_leaves: set[str] = set()
        self.unsafe_reason = ""

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        if id(node) in self._excluded_class_ids:
            return
        for dec in node.decorator_list:
            self.visit(dec)
        for base_expr in node.bases:
            self.visit(base_expr)
        for kw in node.keywords:
            self.visit(kw.value)
        for stmt in node.body:
            self.visit(stmt)

    def _rewrite_type_expr(self, expr: ast.expr) -> None:
        self._annotation_depth += 1
        try:
            self.visit(expr)
        finally:
            self._annotation_depth -= 1

    def _visit_fn_signature_and_body(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for dec in node.decorator_list:
            self.visit(dec)
        all_args = (
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            *variadic_parameters(node.args),
        )
        for arg in all_args:
            for ann in declared_annotations(arg):
                self._rewrite_type_expr(ann)
        for ret_ann in declared_annotations(node):
            self._rewrite_type_expr(ret_ann)
        for default in (*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)):
            self.visit(default)
        for stmt in node.body:
            self.visit(stmt)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_fn_signature_and_body(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.visit(node.target)
        self._rewrite_type_expr(node.annotation)
        for val in optional_values(node):
            if _expr_is_pure_type_union_with_leaf(val, frozenset(self._specs_by_leaf)):
                self._rewrite_type_expr(val)
            else:
                self.visit(val)

    def visit_TypeAlias(self, node: ast.TypeAlias) -> None:
        self._rewrite_type_expr(node.value)

    def visit_Assign(self, node: ast.Assign) -> None:
        for tgt in node.targets:
            self.visit(tgt)
        if _expr_is_pure_type_union_with_leaf(node.value, frozenset(self._specs_by_leaf)):
            self._rewrite_type_expr(node.value)
        else:
            self.visit(node.value)

    def _try_rewrite_union_annotation(self, node: ast.expr) -> bool:
        if self._annotation_depth <= 0:
            return False
        flattened = _flatten_union_expr_nodes(node)
        if flattened is None:
            return False
        is_pipe_union, arms = flattened
        leaf_keys = frozenset(self._specs_by_leaf)
        has_leaf = False
        rewritten_arms: list[str] = []
        seen_base = False
        for arm in arms:
            arm_name = _CollapseAstProbe().name_id(arm)
            if arm_name is not None and arm_name in leaf_keys:
                has_leaf = True
                self.rewritten_leaves.add(arm_name)
                if not seen_base:
                    rewritten_arms.append(self._base_name)
                    seen_base = True
            else:
                arm_src = _source_segment_single_line(self._source, arm)
                if not arm_src:
                    self.unsafe_reason = f"multiline union annotation at line {node.lineno} cannot be safely rewritten."
                    return True
                if arm_src == self._base_name:
                    if not seen_base:
                        rewritten_arms.append(arm_src)
                        seen_base = True
                else:
                    rewritten_arms.append(arm_src)
        if not has_leaf:
            return False
        if _single_line_end_col(node) is None:
            self.unsafe_reason = f"multiline union annotation at line {node.lineno} cannot be safely rewritten."
            return True
        if len(rewritten_arms) == 1:
            replacement = rewritten_arms[0]
        elif is_pipe_union:
            replacement = " | ".join(rewritten_arms)
        else:
            replacement = f"Union[{', '.join(rewritten_arms)}]"
        self.span_edits.append(_TextSpanEdit.for_node(node, replacement))
        self.needs_base_import = True
        return True

    def visit_BinOp(self, node: ast.BinOp) -> None:
        if self._try_rewrite_union_annotation(node):
            return
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if self._try_rewrite_union_annotation(node):
            return
        self.generic_visit(node)

    def _rewrite_isinstance_call(self, node: ast.Call) -> bool:
        if len(node.args) != 2 or node.keywords:
            return False
        subject_expr, classinfo = node.args
        unpacker = _ClassInfoUnpacker(frozenset(self._specs_by_leaf))
        unpacker.visit(classinfo)
        if not unpacker.matched:
            return False
        target_names = unpacker.target_names
        other_exprs = unpacker.other_exprs
        if not target_names:
            return False
        if _single_line_end_col(node) is None:
            self.unsafe_reason = f"multiline `isinstance(...)` at line {node.lineno} cannot be safely rewritten."
            return True
        if not _simple_subject_expr(subject_expr):
            self.unsafe_reason = (
                f"`isinstance(...)` at line {node.lineno} tests a non-trivial expression; "
                "bind it to a local variable first."
            )
            return True
        subj_src = _source_segment_single_line(self._source, subject_expr)
        self.visit(subject_expr)
        for other in other_exprs:
            self.visit(other)
        if self.unsafe_reason:
            return True
        for name in target_names:
            self.rewritten_leaves.add(name)
        self.needs_base_import = True

        covers_all = frozenset(target_names) >= self._all_collapsed_leaves
        if covers_all and not other_exprs:
            replacement = f"isinstance({subj_src}, {self._base_name})"
        else:
            self.needs_kind_import = True
            if len(target_names) == 1:
                member = self._specs_by_leaf[target_names[0]].enum_member
                kind_check = (
                    f"(isinstance({subj_src}, {self._base_name}) and "
                    f"{subj_src}.{self._kind_field_name} is {self._kind_enum_name}.{member})"
                )
            else:
                members_csv = ", ".join(
                    f"{self._kind_enum_name}.{self._specs_by_leaf[n].enum_member}"
                    for n in target_names
                )
                kind_check = (
                    f"(isinstance({subj_src}, {self._base_name}) and "
                    f"{subj_src}.{self._kind_field_name} in ({members_csv}))"
                )
            if other_exprs:
                other_segs = [_source_segment_single_line(self._source, e) for e in other_exprs]
                if len(other_segs) == 1:
                    other_check = f"isinstance({subj_src}, {other_segs[0]})"
                else:
                    other_check = f"isinstance({subj_src}, ({', '.join(other_segs)}))"
                replacement = f"({kind_check} or {other_check})"
            else:
                replacement = kind_check

        self.span_edits.append(_TextSpanEdit.for_node(node, replacement))
        return True

    def visit_Call(self, node: ast.Call) -> None:
        func_name = _CollapseAstProbe().name_id(node.func)
        if func_name == "isinstance":
            if self._rewrite_isinstance_call(node):
                return
        elif func_name is not None and func_name in self._specs_by_leaf:
            ident = func_name
            spec = self._specs_by_leaf[ident]
            for arg in node.args:
                starred_probe = _StarredArgProbe()
                starred_probe.visit(arg)
                if starred_probe.is_starred:
                    self.unsafe_reason = (
                        f"starred positional call `{ident}(*...)` at line {node.lineno} "
                        "cannot be rewritten safely."
                    )
                    return
            pos_params = tuple(p.name for p in spec.constructor_params if not p.kw_only)
            if len(node.args) > len(pos_params):
                self.unsafe_reason = (
                    f"positional call `{ident}(...)` at line {node.lineno} passes "
                    f"{len(node.args)} arg(s) but only {len(pos_params)} positional param(s) known."
                )
                return
            # Visit argument subtrees first so nested leaf calls are also rewritten cleanly.
            for arg in node.args:
                self.visit(arg)
            for kw in node.keywords:
                self.visit(kw.value)
            if self.unsafe_reason:
                return
            self.rewritten_leaves.add(ident)
            self.needs_base_import = True
            self.needs_kind_import = True
            kind_arg = f"{self._kind_field_name}={self._kind_enum_name}.{spec.enum_member}"
            if not node.args and not node.keywords:
                if _single_line_end_col(node) is None:
                    self.unsafe_reason = (
                        f"multiline 0-arg call `{ident}()` at line {node.lineno} cannot be rewritten."
                    )
                    return
                self.span_edits.append(
                    _TextSpanEdit.for_node(node, f"{self._base_name}({kind_arg})")
                )
                return
            open_end = _find_open_paren_after_name(
                self._source_lines,
                node.func.lineno,
                node.func.col_offset + len(ident),
            )
            if open_end is None:
                self.unsafe_reason = f"call `{ident}(...)` at line {node.lineno} has unexpected call syntax."
                return
            self.span_edits.append(
                _TextSpanEdit(
                    node.func.lineno,
                    node.func.col_offset,
                    open_end,
                    f"{self._base_name}({kind_arg}, ",
                )
            )
            for pname, arg in zip(pos_params, node.args, strict=False):
                self.span_edits.append(
                    _TextSpanEdit(arg.lineno, arg.col_offset, arg.col_offset, f"{pname}=")
                )
            return
        self.generic_visit(node)

    def visit_MatchClass(self, node: ast.MatchClass) -> None:
        cls_name = _CollapseAstProbe().name_id(node.cls)
        if cls_name is not None and cls_name in self._specs_by_leaf:
            spec = self._specs_by_leaf[cls_name]
            pos_params = tuple(p.name for p in spec.constructor_params if not p.kw_only)
            if len(node.patterns) > len(pos_params):
                self.unsafe_reason = (
                    f"positional match pattern `{cls_name}(...)` at line {node.lineno} "
                    f"has {len(node.patterns)} pattern(s) but only {len(pos_params)} positional field(s)."
                )
                return
            for pat in node.patterns:
                self.visit(pat)
            for kwd_pat in node.kwd_patterns:
                self.visit(kwd_pat)
            if self.unsafe_reason:
                return
            self.rewritten_leaves.add(cls_name)
            self.needs_base_import = True
            self.needs_kind_import = True
            kind_pat = f"{self._kind_field_name}={self._kind_enum_name}.{spec.enum_member}"
            if not node.patterns and not node.kwd_patterns:
                end_col = _single_line_end_col(node)
                if end_col is None:
                    self.unsafe_reason = (
                        f"multiline empty match pattern `{cls_name}()` at line {node.lineno}."
                    )
                    return
                self.span_edits.append(
                    _TextSpanEdit(
                        node.lineno,
                        node.col_offset,
                        end_col,
                        f"{self._base_name}({kind_pat})",
                    )
                )
                return
            open_end = _find_open_paren_after_name(
                self._source_lines,
                node.cls.lineno,
                node.cls.col_offset + len(cls_name),
            )
            if open_end is None:
                self.unsafe_reason = (
                    f"match pattern `{cls_name}(...)` at line {node.lineno} has unexpected syntax."
                )
                return
            self.span_edits.append(
                _TextSpanEdit(
                    node.cls.lineno,
                    node.cls.col_offset,
                    open_end,
                    f"{self._base_name}({kind_pat}, ",
                )
            )
            for pname, pat in zip(pos_params, node.patterns, strict=False):
                self.span_edits.append(
                    _TextSpanEdit(pat.lineno, pat.col_offset, pat.col_offset, f"{pname}=")
                )
            return
        self.generic_visit(node)

    def visit_Name(self, node: ast.Name) -> None:
        if node.id not in self._specs_by_leaf:
            return
        if not _CollapseAstProbe().is_load_ctx(node.ctx):
            self.unsafe_reason = (
                f"`{node.id}` is rebound at line {node.lineno} and cannot be safely collapsed."
            )
            return
        if self._annotation_depth > 0:
            self.rewritten_leaves.add(node.id)
            self.needs_base_import = True
            self.span_edits.append(
                _TextSpanEdit(
                    node.lineno,
                    node.col_offset,
                    node.col_offset + len(node.id),
                    self._base_name,
                )
            )
            return
        self.unsafe_reason = (
            f"bare runtime class reference `{node.id}` at line {node.lineno} "
            "(outside annotation, constructor, `isinstance`, or `match`)."
        )


@dataclass(frozen=True, kw_only=True)
class CollapseStatefulLeavesToEnumOperation(RepositorySourceReprovedOperation):
    """Collapse stateful thin-leaf dataclasses into one parameterized owner + `Enum` tag."""

    subclasses: tuple[SourceRewriteTarget, ...] = codemod_payload_field(
        PayloadRecordArrayValueCodec(SourceRewriteTarget),
        default=(),
    )

    def source_edits_from_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[NominalSourceEdit, ...]:
        base = OverlapClass.require(snapshot, self.target)
        parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
        base_parsed = parsed_by_path[base.file_path]

        plan = _validate_stateful_leaf_family(snapshot, base, parsed_by_path, self.subclasses)
        specs = plan.specs
        contracts = RecordContractIndex.from_modules(ParsedModuleSet.of(snapshot.parsed_modules))
        if not plan.is_subset:
            contracts.require_base_constructor_preserved(base.symbol)
        contracts.require_consumers_preserved(
            frozenset({base.symbol, *(spec.cls_obj.symbol for spec in specs)})
        )
        unified_fields = plan.unified_fields
        class_attr_order = plan.class_attr_order
        class_attr_types = plan.class_attr_types
        trivial_method_order = plan.trivial_method_order
        trivial_method_meta = plan.trivial_method_meta
        uses_df = plan.uses_df
        is_subset = plan.is_subset

        base_tree = _CollapseAstProbe().as_module(base_parsed.module)
        if base_tree is None:
            raise NeedsInput(f"Could not parse `{base.file_path}`.", NeededInput.PROOF)
        base_bindings = _bindings_for_parsed_module(
            base_parsed, base_parsed.module_name, base.file_path
        )
        base_bindings.collect_module(base_tree)
        base_params = (
            _dataclass_params_for_class(snapshot, base)
            if _has_dataclass_decorator(base.node)
            else ()
        )
        used_fields = (
            frozenset(p.name for p in base_params)
            | frozenset(u.name for u in unified_fields)
            | frozenset(class_attr_order)
        )
        kind_enum_name, kind_field_name = _deduce_kind_names(
            base.facts.simple_name,
            frozenset(base_bindings.all_bound),
            used_fields,
        )
        owner_name = (
            _deduce_variant_class_name(
                base.facts.simple_name,
                frozenset(base_bindings.all_bound) | {kind_enum_name},
            )
            if is_subset
            else base.facts.simple_name
        )

        rationale = self.rationale_text(
            f"Collapses {len(specs)} stateful thin-leaf subclass(es) of `{base.qualname}` "
            f"into parameterized `{base.facts.simple_name}` + `{kind_enum_name}` Enum tag "
            "and rewrites annotations, constructors, `isinstance`, and `match` sites."
        )

        dropped_by_module: dict[str, set[str]] = defaultdict(set)
        specs_by_leaf: dict[str, _StatefulLeafSpec] = {}
        deleted_lines_by_file: dict[str, set[int]] = defaultdict(set)
        edits: list[NominalSourceEdit] = []

        for spec in specs:
            if spec.simple_name in specs_by_leaf:
                raise NeedsInput(
                    f"duplicate leaf simple name `{spec.simple_name}` in collapse batch.",
                    NeededInput.OPERATION,
                )
            specs_by_leaf[spec.simple_name] = spec
            dropped_by_module[spec.module_name].add(spec.simple_name)
            del_start, del_end = _class_line_bounds(spec.cls_obj.node)
            deleted_lines_by_file[spec.cls_obj.file_path].update(range(del_start, del_end + 1))
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=spec.cls_obj.file_path,
                    start_line=del_start,
                    end_line=del_end,
                    replacement_lines=(),
                    rationale=rationale,
                )
            )

        frozen_dropped_by_mod = {mod: frozenset(names) for mod, names in dropped_by_module.items()}
        non_direct_reason = _non_direct_import_refusal_reason(
            snapshot,
            frozen_dropped_by_mod,
            {spec.simple_name: spec.cls_obj.file_path for spec in specs},
        )
        if non_direct_reason:
            raise NeedsInput(non_direct_reason, NeededInput.PROOF)

        base_start, base_end = _class_line_bounds(base.node)
        deleted_lines_by_file[base.file_path].update(range(base_start, base_end + 1))
        if is_subset:
            owner_lines = _render_kind_enum_and_variant_lines(
                base=base,
                base_source=base_parsed.source,
                base_start=base_start,
                base_end=base_end,
                base_has_defaults=any(p.has_default for p in base_params),
                kind_enum_name=kind_enum_name,
                kind_field_name=kind_field_name,
                variant_class_name=owner_name,
                specs=specs,
                unified_fields=unified_fields,
                class_attr_order=class_attr_order,
                class_attr_types=class_attr_types,
                trivial_method_order=trivial_method_order,
                trivial_method_meta=trivial_method_meta,
            )
            added_dataclass = True
        else:
            owner_lines, added_dataclass = _render_kind_enum_and_owner_lines(
                base=base,
                base_source=base_parsed.source,
                kind_enum_name=kind_enum_name,
                kind_field_name=kind_field_name,
                specs=specs,
                unified_fields=unified_fields,
                class_attr_order=class_attr_order,
                class_attr_types=class_attr_types,
                trivial_method_order=trivial_method_order,
                trivial_method_meta=trivial_method_meta,
                uses_df=uses_df,
            )
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=base.file_path,
                start_line=base_start,
                end_line=base_end,
                replacement_lines=owner_lines,
                rationale=rationale,
            )
        )

        # Ensure required imports (`Enum`, `dataclass`, and any absorbed field type imports) in base file.
        base_extra_imports: list[str] = []
        if "Enum" not in base_bindings.all_bound:
            base_extra_imports.append("from enum import Enum")
        if added_dataclass and "dataclass" not in base_bindings.all_bound:
            base_extra_imports.append("from dataclasses import dataclass")
        for ufield in unified_fields:
            if ufield.source_module_path != base.file_path and ufield.source_expr_nodes:
                src_parsed = parsed_by_path[ufield.source_module_path]
                src_tree = _CollapseAstProbe().as_module(src_parsed.module)
                if src_tree is not None:
                    src_bindings = _bindings_for_parsed_module(
                        src_parsed, src_parsed.module_name, src_parsed.file_path
                    )
                    src_bindings.collect_module(src_tree)
                    copied = _extra_imports_for_expr_sources(
                        exprs=ufield.source_expr_nodes,
                        src_bindings=src_bindings,
                        src_module=src_parsed.module_name,
                        dst_bindings=base_bindings,
                    )
                    for imp in copied:
                        if imp not in base_extra_imports:
                            base_extra_imports.append(imp)

        all_leaf_names = frozenset(specs_by_leaf)
        handled_base_imports = False

        for parsed in snapshot.parsed_modules:
            if parsed.file_path != base.file_path and not any(
                name in parsed.source for name in all_leaf_names
            ):
                continue
            syntax_index = parsed.syntax_index
            tree_mod = syntax_index.module
            bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
            bindings.collect_module(tree_mod)
            active_specs = _active_targets_in_module(
                parsed=parsed,
                bindings=bindings,
                specs_by_name=specs_by_leaf,
                dropped_by_module=frozen_dropped_by_mod,
            )
            if not active_specs and parsed.file_path != base.file_path:
                continue

            excluded_positions = {
                (spec.cls_obj.node.lineno, spec.cls_obj.node.col_offset)
                for spec in specs
                if spec.cls_obj.file_path == parsed.file_path
            }
            if parsed.file_path == base.file_path:
                excluded_positions.add((base.node.lineno, base.node.col_offset))
            # Compact class handles can outlive the AST LRU entry. Bind exclusions
            # to this visit's tree, never to object ids from an earlier parse.
            excluded_ids = frozenset(
                id(syntax_index.classes_by_line[line]) for line, _column in excluded_positions
            )
            rewriter = _StatefulLeafRefRewriter(
                specs_by_leaf=active_specs,
                all_collapsed_leaves=all_leaf_names,
                excluded_class_ids=excluded_ids,
                source=parsed.source,
                base_name=owner_name,
                kind_enum_name=kind_enum_name,
                kind_field_name=kind_field_name,
            )
            rewriter.visit(tree_mod)
            if rewriter.unsafe_reason:
                raise NeedsInput(
                    f"`{parsed.file_path}`: {rewriter.unsafe_reason}",
                    NeededInput.SOURCE_CHANGE,
                )

            skip_lines = frozenset(deleted_lines_by_file.get(parsed.file_path, ()))
            edits.extend(
                _coalesce_line_span_edits(
                    parsed.file_path,
                    parsed.source,
                    rewriter.span_edits,
                    skip_lines,
                    rationale,
                )
            )

            extra_imps: list[str] = []
            if parsed.file_path == base.file_path:
                extra_imps.extend(base_extra_imports)
                handled_base_imports = True
            elif rewriter.needs_kind_import and kind_enum_name not in bindings.all_bound:
                extra_imps.append(f"from {base_parsed.module_name} import {kind_enum_name}")

            edits.extend(
                _prune_dropped_imports_and_add_canonical(
                    file_path=parsed.file_path,
                    source=parsed.source,
                    tree_mod=tree_mod,
                    bindings=bindings,
                    dropped_by_module=frozen_dropped_by_mod,
                    canonical_file_path=base.file_path,
                    canonical_module=base_parsed.module_name,
                    canonical_name=owner_name,
                    needs_canonical_import=rewriter.needs_base_import,
                    extra_import_lines=tuple(extra_imps),
                    rationale=rationale,
                )
            )

            if parsed.file_path in deleted_lines_by_file and active_specs:
                edits.extend(
                    _prune_all_exports_edits(
                        parsed.file_path,
                        tree_mod,
                        frozenset(active_specs),
                        rationale,
                    )
                )

        if base_extra_imports and not handled_base_imports:
            edits.append(
                _append_import_lines_edit(
                    base.file_path,
                    base_parsed.source,
                    base_tree,
                    base_bindings.import_nodes,
                    tuple(base_extra_imports),
                    frozenset(deleted_lines_by_file.get(base.file_path, ())),
                    rationale,
                )
            )

        return tuple(edits)


def partition_stateful_thin_leaf_candidates_ast(
    base_node: ast.ClassDef,
    base_source: str,
    leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]],
) -> tuple[tuple[int, ...], bool]:
    """Partition `leaf_nodes_and_sources` into collapsible thin stateful leaves.

    Returns `(qualifying_indices, has_trivial_tag_methods)` so families mixing thin
    stateful leaves with rich behavioral subclasses collapse the qualifying subset
    rather than rejecting the entire family.
    """
    if len(leaf_nodes_and_sources) < 2:
        return (), False
    uses_df = any(
        (_CollapseAstProbe().name_id(b) or "").rsplit(".", 1)[-1] == DeclaredFamily.__name__
        for b in base_node.bases
    )
    if _class_keyword_refusal_reason(
        base_node,
        allow_standard_metaclass=True,
        allow_declared_name=uses_df,
    ):
        return (), False
    base_fields, _base_methods, _base_trivial, _base_unsupported = _extract_dataclass_body_parts(
        base_node, base_source
    )
    base_field_names = {f.name for f in base_fields}

    field_types: dict[str, str] = {}
    qualifying: list[int] = []
    any_dataclass_or_stateful = _has_dataclass_decorator(base_node)
    has_trivial_tag_methods = False
    for idx, (leaf_node, leaf_source) in enumerate(leaf_nodes_and_sources):
        if len(leaf_node.bases) != 1:
            continue
        if _class_keyword_refusal_reason(
            leaf_node,
            allow_standard_metaclass=False,
            allow_declared_name=uses_df,
        ):
            continue
        fields, methods, trivial_methods, unsupported = _extract_dataclass_body_parts(
            leaf_node, leaf_source
        )
        if unsupported or methods:
            continue
        extra = [f for f in fields if f.name not in base_field_names]
        if len(extra) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS:
            continue
        type_conflict = any(
            field_types.get(fdecl.name) not in (None, fdecl.normalized_type)
            for fdecl in extra
        )
        if type_conflict:
            continue
        if len(field_types | {fdecl.name: fdecl.normalized_type for fdecl in extra}) > _MAX_STATEFUL_LEAF_EXTRA_FIELDS:
            continue
        if _has_dataclass_decorator(leaf_node) or extra:
            any_dataclass_or_stateful = True
        if trivial_methods:
            has_trivial_tag_methods = True
        for fdecl in extra:
            field_types[fdecl.name] = fdecl.normalized_type
        qualifying.append(idx)
    if len(qualifying) < 2 or not any_dataclass_or_stateful:
        return (), False
    # Paper1 Thm 4.8: unrelated leaves carrying disjoint extra fields under an empty-field
    # serialization/marker base (e.g. DataclassJsonReport / SemanticRecord) are distinct
    # domain schemas, not thin variants of one enum-tagged record.
    if not base_field_names and field_types:
        leaf_field_sets = [
            frozenset(
                f.name
                for f in _extract_dataclass_body_parts(
                    leaf_nodes_and_sources[i][0], leaf_nodes_and_sources[i][1]
                )[0]
            )
            for i in qualifying
        ]
        if all(leaf_field_sets) and not frozenset.intersection(*leaf_field_sets):
            return (), False
    return tuple(qualifying), has_trivial_tag_methods


def is_stateful_thin_leaf_enum_candidate_ast(
    base_node: ast.ClassDef,
    base_source: str,
    leaf_nodes_and_sources: Sequence[tuple[ast.ClassDef, str]],
) -> bool:
    """Fast AST check whether every leaf in `leaf_nodes_and_sources` is a pure thin stateful leaf."""
    qualifying, has_trivial_methods = partition_stateful_thin_leaf_candidates_ast(
        base_node, base_source, leaf_nodes_and_sources
    )
    return not has_trivial_methods and len(qualifying) == len(leaf_nodes_and_sources)


# ---------------------------------------------------------------------------
# Stage 1, Item 3: Schema-superset DTO merging beyond `jaccard >= 0.75`
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SchemaSupersetDtoPair:
    """One validated `(keep_rec, drop_recs, jaccard)` merge grouping from a DTO cluster."""

    keep_rec: QueryClassRecord
    drop_recs: tuple[QueryClassRecord, ...]
    jaccard: float


def is_schema_superset_dto_merge_compatible(
    *,
    keep_fields: Mapping[str, tuple[bool, str]],
    dup_fields: Mapping[str, tuple[bool, str]],
    keep_members: frozenset[str],
    dup_methods: frozenset[str],
    min_shared: int = 3,
    max_extra_optional_on_dup: int = _MAX_ABSORBABLE_DTO_OPTIONAL_FIELDS,
) -> bool:
    """Return True when `dup` can merge into `keep` as a clean superset or <=2 optional-field diff."""
    if not keep_fields or not dup_fields:
        return False
    shared_names = set(keep_fields) & set(dup_fields)
    if len(shared_names) < min_shared:
        return False
    # Every required (non-defaulted) field on `keep` must also be required on `dup`,
    # so callers of `dup(...)` omitting defaulted fields never fail on `keep(...)`.
    if any(
        not has_def and (fname not in dup_fields or dup_fields[fname][0])
        for fname, (has_def, _keep_type) in keep_fields.items()
    ):
        return False
    # Any extra fields on `dup` (beyond `keep`) must be <= 2 and all have defaults so `keep` can absorb them.
    extra_on_dup = set(dup_fields) - set(keep_fields)
    if len(extra_on_dup) > max_extra_optional_on_dup:
        return False
    if any(not dup_fields[fname][0] for fname in extra_on_dup):
        return False
    # Shared fields must have compatible type annotations.
    for fname in shared_names:
        _dup_def, dup_type = dup_fields[fname]
        _keep_def, keep_type = keep_fields[fname]
        if dup_type and keep_type:
            if dup_type != keep_type:
                return False
    return dup_methods.issubset(keep_members)


def select_schema_superset_dto_pairs(
    *,
    index: RepositoryQueryIndex,
    recs: Sequence[QueryClassRecord],
    jaccard: float,
    claimed_drops: set[str],
    sibling_used_fqns: frozenset[str],
    sibling_used_names: frozenset[str],
    field_map_fn: Mapping[str, Mapping[str, tuple[bool, str]]],
    member_names_fn: Mapping[str, frozenset[str]],
    method_names_fn: Mapping[str, frozenset[str]],
    non_collapsible_fqns: frozenset[str],
) -> tuple[SchemaSupersetDtoPair, ...]:
    """Select all valid `(keep, drops)` merge groups within one `dto_overlap` cluster.

    Unlike the strict `jaccard >= 0.75` + `recs[0]`-only check, this checks every
    ranked owner candidate in `recs` and promotes both clean field supersets (at any
    `jaccard >= 0.50`) and 1..2 optional/defaulted field diffs.
    """
    pairs: list[SchemaSupersetDtoPair] = []
    used_as_keep: set[str] = set()
    for idx_keep, keep_rec in enumerate(recs):
        if keep_rec.fqn in claimed_drops:
            continue
        keep_fields = field_map_fn.get(keep_rec.fqn, {})
        if not keep_fields:
            continue
        keep_members = member_names_fn.get(keep_rec.fqn, frozenset())
        drops: list[QueryClassRecord] = []
        for idx_dup, dup_rec in enumerate(recs):
            if idx_dup == idx_keep:
                continue
            if dup_rec.fqn in claimed_drops or dup_rec.fqn in used_as_keep:
                continue
            if dup_rec.fqn in sibling_used_fqns or dup_rec.short_name in sibling_used_names:
                continue
            if dup_rec.fqn in non_collapsible_fqns or index.all_subclasses(dup_rec.fqn):
                continue
            if keep_rec.is_dataclass_class != dup_rec.is_dataclass_class:
                continue
            dup_fields = field_map_fn.get(dup_rec.fqn, {})
            dup_methods = method_names_fn.get(dup_rec.fqn, frozenset())
            if is_schema_superset_dto_merge_compatible(
                keep_fields=keep_fields,
                dup_fields=dup_fields,
                keep_members=keep_members,
                dup_methods=dup_methods,
            ):
                drops.append(dup_rec)
        if drops:
            used_as_keep.add(keep_rec.fqn)
            for d in drops:
                claimed_drops.add(d.fqn)
            pairs.append(
                SchemaSupersetDtoPair(
                    keep_rec=keep_rec,
                    drop_recs=tuple(drops),
                    jaccard=jaccard,
                )
            )
    return tuple(pairs)


def collapse_stateful_leaves_to_enum_operation(
    file_path: str,
    base_class: str,
    *,
    subclasses: Sequence[tuple[str, str]] = (),
    rationale: str = "",
) -> CollapseStatefulLeavesToEnumOperation:
    """Construct a `CollapseStatefulLeavesToEnumOperation` from path and qualname."""
    return CollapseStatefulLeavesToEnumOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=base_class),
        subclasses=tuple(
            SourceRewriteTarget(file_path=p, qualname=q) for p, q in subclasses
        ),
        rationale=rationale,
    )


__all__ = [
    "CollapseStatefulLeavesToEnumOperation",
    "SchemaSupersetDtoPair",
    "collapse_stateful_leaves_to_enum_operation",
    "is_schema_superset_dto_merge_compatible",
    "is_stateful_thin_leaf_enum_candidate_ast",
    "partition_stateful_thin_leaf_candidates_ast",
    "select_schema_superset_dto_pairs",
]
