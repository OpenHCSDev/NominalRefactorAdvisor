from __future__ import annotations

import ast
import copy
import re
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar, cast
from nominal_refactor_advisor.ast_projection import visit_children
from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import SubclassTargetedDynamicLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, PhysicalSourceEdit, SourceInsertion, SourceSpanEdit
from nominal_refactor_advisor.class_overlap import _DualMethod
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.local_dataflow import names_stored_in
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.classitis_codemods import _class_has_dataclass_flag, _fn_is_abstract
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _ancestor_init_subclass_is_non_enumerating,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _merge_or_append_import_lines_edits,
    _open_extension_ancestor_refusal_reason,
    _snapshot_modules_by_token,
    _string_import_refusal_reason,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _decorator_leaf_name, _has_dataclass_decorator
from nominal_refactor_advisor.refactors.hollow_enum_collapse import (
    _fast_source_segment,
    _class_deletion_end_line,
    _class_keyword_refusal_reason,
    _extract_affix_keyword,
    _extract_class_body_attrs,
    _extract_declared_name,
    _is_pure_constant_expr,
    _upper_snake,
)
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _CollapsedClassTarget,
    _ParamSpec,
    _TextSpanEdit,
    _active_targets_in_module,
    _annotation_is_classvar_or_initvar,
    _base_attr_annotation_and_default,
    _coalesce_line_span_edits,
    _dataclass_params_for_class,
    _node_accesses_subclasses_dunder,
    _prune_all_exports_edits,
)
from nominal_refactor_advisor.refactors.spec_table_hooks import (
    InitSubclassSpecHookPlan,
    is_replayable_init_subclass_ast,
    plan_init_subclass_spec_hooks,
    plan_super_ancestor_dual_edits,
    render_init_subclass_hook_edits,
    safe_super_methods_for_mro,
)
from nominal_refactor_advisor.semantic_match import base_simple_name, is_load_context, name_id

_BLOCKED_BASE_NAMES: frozenset[str] = frozenset({
    'Enum', 'IntEnum', 'StrEnum', 'Flag', 'IntFlag', 'ReprEnum',
    'Exception', 'BaseException', 'Protocol', 'NamedTuple', 'TypedDict',
})
_DECLARED_FAMILY_NAMES: frozenset[str] = frozenset({DeclaredFamily.__name__, 'FamilyMember'})
_DF_API_NAMES: frozenset[str] = frozenset({
    'members', 'members_with', 'names', 'member_names', 'declared_names',
    'by_name', 'member_named', 'recorded_member', 'decode',
    'display_label', 'compact_name', 'selection_key', 'register_specs',
    'register_instance', 'register_kind', 'register', 'register_all',
    'has_capability', 'member_selected', 'external_names',
})
_PASCAL_DEF_SHIM_RE = re.compile(r'^\s*def\s+[A-Z][A-Za-z0-9_]*\s*\(')
_FORBIDDEN_LAUNDERING_TOKENS: tuple[str, ...] = (
    '_fn_',
    'lambda ',
    'lambda:',
    'partial(',
    'declare_record(',
    'declare_member(',
    'register_member(',
)
_TYPE_CALL_RE = re.compile(r'\btype\s*\([^)]*,')
_IMPLICIT_BUILTINS: frozenset[str] = frozenset({
    'object', 'str', 'int', 'float', 'bool', 'bytes', 'None', 'True', 'False',
    'tuple', 'list', 'dict', 'set', 'frozenset', 'type', 'any', 'all', 'len',
})


@dataclass(frozen=True, slots=True)
class SpecTableCandidate:
    """Strictly typed leverage candidate handed from discovery to CLI chain emission."""

    location: str
    estimated_net_loc: int
    net_classes: int
    base_file_path: str
    base_fqn: str
    base_local_qualname: str
    target_specs: tuple[str, ...]
    subclass_count: int
    total_subclass_count: int
    is_full: bool
    command: str
    step: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _ConstantMethodDecl:
    name: str
    kind: str  # 'method' | 'property' | 'classmethod' | 'staticmethod'
    return_expr_src: str
    return_type_src: str
    value_node: ast.expr
    args_src: str = 'self'
    has_extra_params: bool = False


@dataclass(frozen=True, slots=True)
class _SpecTemplateSlot:
    """One pure spec-value slot discovered by anti-unifying sibling method bodies (zero lambdas/hooks)."""

    placeholder_name: str
    field_name: str
    inferred_type: str
    exprs: tuple[ast.expr, ...]
    expr_srcs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class SpecTableTemplateMethodPlan:
    """Single canonical parameterized method lifted onto Base reading spec-table slot fields."""

    name: str
    kind: str
    slot_field_lines: tuple[str, ...]
    method_lines: tuple[str, ...]
    replace_base_span: tuple[int, int] | None


@dataclass(frozen=True)
class _SpecLeafRecord(_CollapsedClassTarget):
    declared_name: str
    class_attrs: Mapping[str, str]
    class_attr_types: Mapping[str, str]
    class_attr_nodes: Mapping[str, ast.expr]
    const_methods: Mapping[str, _ConstantMethodDecl]
    dc_default_overrides: Mapping[str, str]
    raw_methods: Mapping[str, ast.FunctionDef] = field(default_factory=dict)
    extra_base_names: tuple[str, ...] = ()
    extra_base_symbols: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _FamilyContract:
    uses_value_family: bool
    uses_declared_family: bool
    uses_autoregister: bool
    autoregister_key: str
    autoregister_root: OverlapClass | None
    declared_family_root: OverlapClass | None
    affix: str
    root_name: str
    linearized_mro: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class _LeafRefScan:
    unsafe_by_leaf: Mapping[str, str]
    has_runtime_arg_calls: bool
    has_zero_arg_calls: bool
    has_non_call_value_refs: bool
    has_any_refs: bool
    referenced_leaves: frozenset[str]
    edits_by_file: Mapping[str, tuple[_TextSpanEdit, ...]]
    needs_table_import_files: frozenset[str]
    needs_base_import_files: frozenset[str]


def _pack_table_items(indent: str, items: Sequence[str], *, max_width: int = 118, force_trailing_comma: bool = False) -> tuple[str, ...]:
    """Pack short comma-separated spec entries onto <= `max_width`-char lines cleanly."""
    if not items:
        return ()
    body_indent = f'{indent}    '
    lines: list[str] = []
    cur = body_indent
    for i, item in enumerate(items):
        is_last = i == len(items) - 1
        sep = ', ' if not is_last else (',' if (force_trailing_comma and len(items) == 1) else '')
        if cur == body_indent:
            cur = f'{body_indent}{item}{sep}'
        elif len(cur) + len(item) + len(sep) <= max_width:
            cur = f'{cur}{item}{sep}'
        else:
            lines.append(cur.rstrip() + '\n')
            cur = f'{body_indent}{item}{sep}'
    if cur != body_indent:
        lines.append(cur.rstrip() + '\n')
    return tuple(lines)


class _SpecTableMode(ABC):
    uses_dict_specs: ClassVar[bool] = False
    @abstractmethod
    def lookup_expr(self, key: str) -> str: ...

    @abstractmethod
    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]: ...

    def render_batched_table_lines(self, indent: str, batches: Sequence[Sequence[tuple[str, str]]]) -> tuple[str, ...]:
        if not batches:
            return ()
        out: list[str] = []
        for batch in batches:
            out.extend(self.render_table_lines(indent, batch))
        return tuple(out)

    @abstractmethod
    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]: ...


@dataclass(frozen=True, slots=True)
class _ValueFamilySpecMode(_SpecTableMode):
    base_name: str

    def lookup_expr(self, key: str) -> str:
        return f'{self.base_name}.member_named({key!r})'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        ctors = [ctor for _, ctor in entries]
        single = f"{indent}{self.base_name}.register_all(({', '.join(ctors)}{',' if len(ctors) == 1 else ''}))\n"
        if len(single) <= 119:
            return (single,)
        return (
            f'{indent}{self.base_name}.register_all((\n',
            *_pack_table_items(indent, ctors, force_trailing_comma=True),
            f'{indent}))\n',
        )

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        return [f'from {base_module} import {self.base_name}'] if (need_table or need_base) else []


@dataclass(frozen=True, slots=True)
class _AutoRegisterSpecMode(_SpecTableMode):
    base_name: str
    root_name: str
    registry_key_attr: str
    table_name: str

    def lookup_expr(self, key: str) -> str:
        return f'{self.root_name}.__registry__[{key!r}]'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        ctors = [ctor for _, ctor in entries]
        return (
            f'{indent}{self.table_name}: tuple[{self.base_name}, ...] = (\n',
            *_pack_table_items(indent, ctors, force_trailing_comma=True),
            f'{indent})\n',
            f'{indent}for _spec in {self.table_name}: {self.root_name}.__registry__[_spec.{self.registry_key_attr}] = _spec\n',
        )

    def render_batched_table_lines(self, indent: str, batches: Sequence[Sequence[tuple[str, str]]]) -> tuple[str, ...]:
        if len(batches) <= 1:
            return self.render_table_lines(indent, batches[0]) if batches else ()
        out = list(self.render_table_lines(indent, batches[0]))
        for batch in batches[1:]:
            ctors = [ctor for _, ctor in batch]
            out.append(f'{indent}for _spec in (\n')
            out.extend(_pack_table_items(indent, ctors, force_trailing_comma=True))
            out.append(f'{indent}): {self.root_name}.__registry__[_spec.{self.registry_key_attr}] = _spec\n')
        return tuple(out)

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        out: list[str] = []
        if need_table:
            out.append(f'from {base_module} import {self.root_name}')
        if need_base and self.base_name != self.root_name:
            out.append(f'from {base_module} import {self.base_name}')
        return out


@dataclass(frozen=True, slots=True)
class _DeclaredFamilySpecMode(_SpecTableMode):
    base_name: str
    root_name: str

    @classmethod
    def for_base(cls, base: OverlapClass, root_name: str, *, compact: bool = False) -> _DeclaredFamilySpecMode:
        target_cls = _CompactDeclaredFamilySpecMode if compact else cls
        return target_cls(base_name=base.facts.simple_name, root_name=root_name)

    def lookup_expr(self, key: str) -> str:
        return f'{self.base_name}.member_named({key!r})'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        empty_ctor = f'{self.base_name}()'
        if len(entries) >= 3 and all(ctor == empty_ctor for _, ctor in entries):
            keys = [repr(key) for key, _ in entries]
            single = f"{indent}{self.base_name}.register_specs(*((k, {empty_ctor}) for k in ({', '.join(keys)})))\n"
            if len(single) <= 119:
                return (single,)
            return (
                f'{indent}{self.base_name}.register_specs(*((k, {empty_ctor}) for k in (\n',
                *_pack_table_items(indent, keys, force_trailing_comma=True),
                f'{indent})))\n',
            )
        items = [f'({key!r}, {ctor})' for key, ctor in entries]
        single = f"{indent}{self.base_name}.register_specs({', '.join(items)})\n"
        if len(single) <= 119:
            return (single,)
        return (
            f'{indent}{self.base_name}.register_specs(\n',
            *_pack_table_items(indent, items),
            f'{indent})\n',
        )

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        return [f'from {base_module} import {self.base_name}'] if (need_table or need_base) else []

    @classmethod
    def select_for_base(
        cls,
        base: OverlapClass,
        root_name: str,
        df_root: OverlapClass | None,
        *,
        has_unique_keys: bool,
    ) -> _DeclaredFamilySpecMode:
        use_compact = has_unique_keys and bool(df_root and df_root.symbol == base.symbol and not _class_body_has_binding(df_root.node, 'register_specs'))
        mode_cls = _CompactDeclaredFamilySpecMode if use_compact else _DeclaredFamilySpecMode
        return mode_cls(base_name=base.facts.simple_name, root_name=root_name)


@dataclass(frozen=True, slots=True)
class _CompactDeclaredFamilySpecMode(_DeclaredFamilySpecMode):
    uses_dict_specs: ClassVar[bool] = True
    """DeclaredFamily spec mode storing `_specs: ClassVar[dict[str, Base]] = {}` for O(1) compact `Base._specs[k]` lookup."""

    def lookup_expr(self, key: str) -> str:
        return f'{self.base_name}._specs[{key!r}]'


@dataclass(frozen=True, slots=True)
class _DetachedDeclaredFamilySpecMode(_SpecTableMode):
    base_name: str

    def lookup_expr(self, key: str) -> str:
        return f'{self.base_name}.member_named({key!r})'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        if len(entries) >= 3 and all(ctor == f'{self.base_name}({key!r})' for key, ctor in entries):
            keys = [repr(key) for key, _ in entries]
            single = f"{indent}{self.base_name}._specs = tuple({self.base_name}(k) for k in ({', '.join(keys)}))\n"
            if len(single) <= 119:
                return (single,)
            return (
                f'{indent}{self.base_name}._specs = tuple({self.base_name}(k) for k in (\n',
                *_pack_table_items(indent, keys, force_trailing_comma=True),
                f'{indent}))\n',
            )
        ctors = [ctor for _, ctor in entries]
        single = f"{indent}{self.base_name}._specs = ({', '.join(ctors)}{',' if len(ctors) == 1 else ''})\n"
        if len(single) <= 119:
            return (single,)
        return (
            f'{indent}{self.base_name}._specs = (\n',
            *_pack_table_items(indent, ctors, force_trailing_comma=True),
            f'{indent})\n',
        )

    def render_batched_table_lines(self, indent: str, batches: Sequence[Sequence[tuple[str, str]]]) -> tuple[str, ...]:
        if len(batches) <= 1:
            return self.render_table_lines(indent, batches[0]) if batches else ()
        out = list(self.render_table_lines(indent, batches[0]))
        for batch in batches[1:]:
            ctors = [ctor for _, ctor in batch]
            out.append(f'{indent}{self.base_name}._specs += (\n')
            out.extend(_pack_table_items(indent, ctors, force_trailing_comma=True))
            out.append(f'{indent})\n')
        return tuple(out)

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        return [f'from {base_module} import {self.base_name}'] if (need_table or need_base) else []


@dataclass(frozen=True, slots=True)
class _DictTableSpecMode(_SpecTableMode):
    base_name: str
    table_name: str

    def lookup_expr(self, key: str) -> str:
        return f'{self.table_name}[{key!r}]'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        items = [f'{key!r}: {ctor}' for key, ctor in entries]
        single = f"{indent}{self.table_name}: dict[str, {self.base_name}] = {{{', '.join(items)}}}\n"
        if len(single) <= 119:
            return (single,)
        return (
            f'{indent}{self.table_name}: dict[str, {self.base_name}] = {{\n',
            *_pack_table_items(indent, items),
            f'{indent}}}\n',
        )

    def render_batched_table_lines(self, indent: str, batches: Sequence[Sequence[tuple[str, str]]]) -> tuple[str, ...]:
        if len(batches) <= 1:
            return self.render_table_lines(indent, batches[0]) if batches else ()
        out = list(self.render_table_lines(indent, batches[0]))
        for batch in batches[1:]:
            items = [f'{key!r}: {ctor}' for key, ctor in batch]
            out.append(f'{indent}{self.table_name}.update({{\n')
            out.extend(_pack_table_items(indent, items))
            out.append(f'{indent}}})\n')
        return tuple(out)

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        out: list[str] = []
        if need_table:
            out.append(f'from {table_module} import {self.table_name}')
        if need_base:
            out.append(f'from {base_module} import {self.base_name}')
        return out


@dataclass(frozen=True, slots=True)
class _DirectConstructSpecMode(_SpecTableMode):
    base_name: str

    def lookup_expr(self, key: str) -> str:
        return self.base_name

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        return ()

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        return [f'from {base_module} import {self.base_name}'] if need_base else []


@dataclass(frozen=True, slots=True)
class SpecTableFieldPlan:
    """Single canonical field plan shared by validation and Base AST emission."""

    name: str
    annotation: str
    default_rhs: str
    is_registry_key: bool
    replace_line_span: tuple[int, int] | None
    delete_assign_spans: tuple[tuple[int, int], ...]


@dataclass(frozen=True, slots=True)
class SpecTableConstMethodPlan:
    """Single canonical pure-constant method plan lowered to a typed spec field + getter."""

    name: str
    kind: str
    field_name: str
    field_line: str
    method_lines: tuple[str, ...]
    replace_base_span: tuple[int, int] | None


@dataclass(frozen=True, slots=True)
class SpecTablePromotedClassmethodPlan:
    """Single canonical base @classmethod promoted to an instance method (full collapse) or @_DualMethod (partial collapse)."""

    name: str
    decorator_delete_span: tuple[int, int]
    text_edits: tuple[_TextSpanEdit, ...]
    decorator_replacement: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class SpecTableLeafPlan:
    """Single canonical leaf entry shared by caller rewrites and spec-table emission."""

    leaf: _SpecLeafRecord
    spec_key: str
    ctor_kwargs: tuple[tuple[str, str], ...]
    const_attrs: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class SpecTablePlan:
    """Canonical IR shared by proof/validation and source-edit emission for collapse-family-to-spec-table."""

    base: OverlapClass
    base_parsed: ParsedModule
    table_file_path: str
    table_parsed: ParsedModule
    contract: _FamilyContract
    mode: _SpecTableMode
    leaves: tuple[SpecTableLeafPlan, ...]
    fields: tuple[SpecTableFieldPlan, ...]
    const_methods: tuple[SpecTableConstMethodPlan, ...]
    template_methods: tuple[SpecTableTemplateMethodPlan, ...]
    promoted_classmethods: tuple[SpecTablePromotedClassmethodPlan, ...]
    base_type_ann_edits: tuple[_TextSpanEdit, ...]
    ref_scan: _LeafRefScan
    is_full_collapse: bool
    needs_capabilities_field: bool
    needs_dataclass_decorator: bool
    dc_decorator_line: str
    needs_kw_only_sentinel: bool
    needs_field_import: bool
    needs_classvar_import: bool
    needs_sequence_import: bool
    slots_delete_spans: tuple[tuple[int, int], ...]
    registry_ann_edit: tuple[str, int, int, str] | None
    detach_header_edit: tuple[int, int, str] | None
    prune_declared_family_import: bool
    emit_df_root_helpers: bool
    detached_df_apis: frozenset[str]
    positional_field_order: tuple[str, ...] = ()
    df_root_apis: frozenset[str] = frozenset()
    table_extra_imports: tuple[str, ...] = ()
    module_type_ann_edits: Mapping[str, tuple[_TextSpanEdit, ...]] = field(default_factory=dict)
    deleted_intermediates: tuple[OverlapClass, ...] = ()
    needs_dual_method_class: bool = False
    init_subclass_hooks: tuple[InitSubclassSpecHookPlan, ...] = ()
    table_batch_breaks: frozenset[int] = frozenset()


def _is_pure_spec_value_expr(node: ast.expr) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Lambda, ast.Yield, ast.YieldFrom, ast.Await, ast.NamedExpr)):
            return False
        if isinstance(sub, ast.Call):
            fn_name = name_id(sub.func) or ''
            if fn_name in (
                'property', 'classmethod', 'staticmethod', 'abstractmethod',
                'partial', 'type', 'declare_record', 'declare_member', 'register_member',
            ):
                return False
    return True


def _all_param_names(args: ast.arguments) -> frozenset[str]:
    names = [a.arg for a in (*args.posonlyargs, *args.args, *args.kwonlyargs)]
    if args.vararg is not None:
        names.append(args.vararg.arg)
    if args.kwarg is not None:
        names.append(args.kwarg.arg)
    return frozenset(names)


def _method_uses_super_or_class_cell(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        match node:
            case ast.Call(func=ast.Name(id='super')):
                return True
            case ast.Name(id='__class__'):
                return True
    return False


def _normalized_instance_args_src(fn: ast.FunctionDef, kind: str) -> str:
    new_args = copy.deepcopy(fn.args)
    if kind == 'staticmethod':
        new_args.args.insert(0, ast.arg(arg='self'))
    elif new_args.posonlyargs:
        new_args.posonlyargs[0].arg = 'self'
    elif new_args.args:
        new_args.args[0].arg = 'self'
    return ast.unparse(new_args)


def _extract_constant_method_decl(fn: ast.FunctionDef | ast.AsyncFunctionDef, source: str) -> _ConstantMethodDecl | None:
    if isinstance(fn, ast.AsyncFunctionDef) or fn.name.startswith('__'):
        return None
    kind = 'method'
    for dec in fn.decorator_list:
        dleaf = _decorator_leaf_name(dec)
        if dleaf in ('property', 'classmethod', 'staticmethod') and kind == 'method':
            kind = dleaf
        elif dleaf == 'override':
            continue
        else:
            return None
    pos_args = [*fn.args.posonlyargs, *fn.args.args]
    if kind != 'staticmethod' and not pos_args:
        return None
    param_names = _all_param_names(fn.args)
    stmts: list[ast.stmt] = []
    for idx, st in enumerate(fn.body):
        if idx == 0 and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.Delete) and st.targets and all(isinstance(t, ast.Name) and t.id in param_names for t in st.targets):
            continue
        stmts.append(st)
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return) or stmts[0].value is None:
        return None
    val = stmts[0].value
    if not _is_pure_spec_value_expr(val):
        return None
    if any(isinstance(sub, ast.Name) and sub.id in param_names for sub in ast.walk(val)):
        return None
    if not _is_pure_constant_expr(val):
        return None
    seg = _fast_source_segment(source, val)
    expr_src = seg.strip() if seg is not None and '\n' not in seg else ast.unparse(val)
    if '\n' in expr_src:
        return None
    ret_src = (_fast_source_segment(source, fn.returns) or ast.unparse(fn.returns)).strip() if fn.returns is not None else ''
    has_extra = (len(pos_args) > (0 if kind == 'staticmethod' else 1)) or bool(fn.args.kwonlyargs or fn.args.vararg or fn.args.kwarg)
    return _ConstantMethodDecl(
        name=fn.name,
        kind=kind,
        return_expr_src=expr_src,
        return_type_src=ret_src,
        value_node=val,
        args_src=_normalized_instance_args_src(fn, kind),
        has_extra_params=has_extra,
    )


def _is_pure_spec_slot_expr(node: ast.expr, *, local_names: frozenset[str], receiver_name: str) -> bool:
    if not _is_pure_spec_value_expr(node):
        return False
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id in local_names or sub.id == receiver_name or sub.id.startswith('__'):
                return False
    return _is_pure_constant_expr(node) or isinstance(node, (ast.Name, ast.Attribute, ast.Tuple, ast.List, ast.Set, ast.Dict, ast.Call))


def _infer_spec_slot_type(exprs: Sequence[ast.expr]) -> str:
    primitives = (str, int, float, bool, bytes, type(None))
    if all(isinstance(e, ast.Constant) and isinstance(e.value, primitives) for e in exprs):
        names: list[str] = []
        seen: set[str] = set()
        has_none = False
        for e in exprs:
            assert isinstance(e, ast.Constant)
            if e.value is None:
                has_none = True
                continue
            tname = type(e.value).__name__
            if tname not in seen:
                seen.add(tname)
                names.append(tname)
        names.sort()
        if has_none:
            names.append('None')
        return ' | '.join(names) if names else 'object'
    if all(isinstance(e, ast.Tuple) for e in exprs):
        return 'tuple[object, ...]'
    return 'object'


def _method_sig_key(fn: ast.FunctionDef) -> str:
    decs = tuple(dleaf for d in fn.decorator_list if (dleaf := _decorator_leaf_name(d)) and dleaf != 'override')
    return f"{ast.dump(fn.args)}:{ast.dump(fn.returns) if fn.returns is not None else 'None'}:{decs}"


def _is_template_candidate_method(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    if isinstance(fn, ast.AsyncFunctionDef) or fn.name.startswith('__'):
        return False
    decs = tuple(_decorator_leaf_name(d) for d in fn.decorator_list)
    if any(d is None or d not in ('classmethod', 'property', 'staticmethod', 'override') for d in decs):
        return False
    if 'staticmethod' in decs:
        return False
    if not (*fn.args.posonlyargs, *fn.args.args):
        return False
    if _method_uses_super_or_class_cell(fn):
        return False
    return True


def _anti_unify_spec_method_bodies(
    bodies: Sequence[tuple[ast.stmt, ...]],
    *,
    method_name: str,
    receiver_name: str,
    local_names: frozenset[str],
    used_field_names: set[str],
    max_slots: int = 4,
) -> tuple[tuple[ast.stmt, ...], tuple[_SpecTemplateSlot, ...]] | None:
    """Anti-unify sibling method bodies into one parameterized template with ONLY pure spec-value slots (0 lambdas/hooks)."""
    if not bodies or any(not b or len(b) != len(bodies[0]) for b in bodies):
        return None
    slots: list[_SpecTemplateSlot] = []
    slot_by_key: dict[tuple[str, ...], str] = {}

    def _make_slot(nodes: Sequence[ast.expr], *, inside_joined_str: bool) -> ast.expr | None:
        keys = tuple(ast.dump(n, include_attributes=False) for n in nodes)
        if len(set(keys)) == 1:
            return copy.deepcopy(nodes[0])
        if (existing := slot_by_key.get(keys)) is not None:
            ref: ast.expr = ast.Name(id=existing, ctx=ast.Load())
            return ast.FormattedValue(value=ref, conversion=-1, format_spec=None) if inside_joined_str else ref
        if len(slots) >= max_slots:
            return None
        for n in nodes:
            if not _is_pure_spec_slot_expr(n, local_names=local_names, receiver_name=receiver_name):
                return None
        expr_srcs = tuple(ast.unparse(n) for n in nodes)
        if any('\n' in s for s in expr_srcs):
            return None
        placeholder = f'__nra_spec_slot_{len(slots)}__'
        stem = method_name.lstrip('_') or 'method'
        idx = len(slots)
        cand = f'_{stem}_arg{idx}' if idx > 0 else f'_{stem}_value'
        while cand in used_field_names:
            idx += 1
            cand = f'_{stem}_arg{idx}'
        used_field_names.add(cand)
        slot = _SpecTemplateSlot(
            placeholder_name=placeholder,
            field_name=cand,
            inferred_type=_infer_spec_slot_type(nodes),
            exprs=tuple(copy.deepcopy(n) for n in nodes),
            expr_srcs=expr_srcs,
        )
        slots.append(slot)
        slot_by_key[keys] = placeholder
        ref = ast.Name(id=placeholder, ctx=ast.Load())
        return ast.FormattedValue(value=ref, conversion=-1, format_spec=None) if inside_joined_str else ref

    def _unify(nodes: Sequence[ast.AST], *, allow_slot: bool, inside_joined_str: bool = False) -> ast.AST | None:
        first = nodes[0]
        if all(ast.dump(n, include_attributes=False) == ast.dump(first, include_attributes=False) for n in nodes[1:]):
            return copy.deepcopy(first)
        if allow_slot and all(isinstance(n, ast.expr) for n in nodes):
            expr_nodes = tuple(n for n in nodes if isinstance(n, ast.expr))
            if any(type(n) is not type(first) for n in expr_nodes) or isinstance(first, (ast.Constant, ast.Name)):
                return _make_slot(expr_nodes, inside_joined_str=inside_joined_str)
            if isinstance(first, (ast.Tuple, ast.List, ast.Set)) and all(_is_pure_spec_slot_expr(n, local_names=local_names, receiver_name=receiver_name) for n in expr_nodes):
                return _make_slot(expr_nodes, inside_joined_str=inside_joined_str)
        node_type = type(first)
        if any(type(n) is not node_type for n in nodes):
            return None
        field_maps = tuple(dict(ast.iter_fields(n)) for n in nodes)
        rebuilt: dict[str, object] = {}
        child_allows_slot = not isinstance(first, (ast.MatchValue, ast.Store, ast.Del))
        child_in_joined = isinstance(first, ast.JoinedStr)
        for fname in node_type._fields:
            fvals = tuple(fm[fname] for fm in field_maps)
            sample = fvals[0]
            fslot_ok = child_allows_slot and not (
                isinstance(first, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.For, ast.AsyncFor, ast.Delete))
                and fname in ('target', 'targets')
            )
            if isinstance(sample, list):
                if any(not isinstance(v, list) or len(v) != len(sample) for v in fvals):
                    if allow_slot and all(isinstance(n, ast.expr) for n in nodes):
                        return _make_slot(tuple(n for n in nodes if isinstance(n, ast.expr)), inside_joined_str=inside_joined_str)
                    return None
                rlist: list[object] = []
                for idx in range(len(sample)):
                    eg = tuple(v[idx] for v in fvals)
                    if all(isinstance(e, ast.AST) for e in eg):
                        sub = _unify(eg, allow_slot=fslot_ok and isinstance(eg[0], ast.expr), inside_joined_str=child_in_joined and fname == 'values')
                        if sub is None:
                            return None
                        rlist.append(sub)
                    elif all(e is None for e in eg):
                        rlist.append(None)
                    elif len(set(eg)) == 1:
                        rlist.append(eg[0])
                    else:
                        if allow_slot and all(isinstance(n, ast.expr) for n in nodes):
                            return _make_slot(tuple(n for n in nodes if isinstance(n, ast.expr)), inside_joined_str=inside_joined_str)
                        return None
                rebuilt[fname] = rlist
            elif isinstance(sample, ast.AST):
                if any(not isinstance(v, ast.AST) for v in fvals):
                    if allow_slot and all(isinstance(n, ast.expr) for n in nodes):
                        return _make_slot(tuple(n for n in nodes if isinstance(n, ast.expr)), inside_joined_str=inside_joined_str)
                    return None
                sub = _unify(fvals, allow_slot=fslot_ok and isinstance(sample, ast.expr))
                if sub is None:
                    return None
                rebuilt[fname] = sub
            elif all(v is None for v in fvals):
                rebuilt[fname] = None
            elif len({(type(v), v) for v in fvals}) == 1:
                rebuilt[fname] = sample
            else:
                if allow_slot and all(isinstance(n, ast.expr) for n in nodes):
                    return _make_slot(tuple(n for n in nodes if isinstance(n, ast.expr)), inside_joined_str=inside_joined_str)
                return None
        return node_type(**rebuilt)

    tmpl_stmts: list[ast.stmt] = []
    for sidx in range(len(bodies[0])):
        u = _unify(tuple(b[sidx] for b in bodies), allow_slot=False)
        if not isinstance(u, ast.stmt):
            return None
        tmpl_stmts.append(u)
    return (tuple(tmpl_stmts), tuple(slots))


def _method_skeleton_key(fn: ast.FunctionDef) -> str:
    body = [
        st for idx, st in enumerate(fn.body)
        if not (idx == 0 and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
    ]

    def _sk(node: ast.AST) -> str:
        if isinstance(node, ast.Constant):
            return 'C'
        if isinstance(node, ast.Name):
            return f'N({node.id})' if node.id in ('self', 'cls') else 'V'
        if isinstance(node, ast.Attribute):
            return f'A({_sk(node.value)}.{node.attr})'
        if isinstance(node, ast.Call):
            return f"Call({_sk(node.func)},{len(node.args)},{tuple(kw.arg for kw in node.keywords)})"
        parts: list[str] = []
        for k, v in ast.iter_fields(node):
            if isinstance(v, list):
                parts.append(f"{k}=[{','.join(_sk(x) if isinstance(x, ast.AST) else repr(x) for x in v)}]")
            elif isinstance(v, ast.AST):
                parts.append(f'{k}={_sk(v)}')
            else:
                parts.append(f'{k}={v!r}')
        return f"{type(node).__name__}({','.join(parts)})"

    return f"{fn.name}({len(fn.args.args)}):{';'.join(_sk(st) for st in body)}"


def anti_unify_leaf_method_group(
    methods: Sequence[ast.FunctionDef],
    *,
    used_field_names: set[str],
    max_slots: int = 4,
) -> tuple[tuple[ast.stmt, ...], tuple[_SpecTemplateSlot, ...], str, str] | None:
    """Anti-unify a group of sibling leaf methods with identical signatures; returns (template_stmts, slots, receiver, kind) or None."""
    if not methods or not all(_is_template_candidate_method(m) for m in methods):
        return None
    sig0 = _method_sig_key(methods[0])
    if any(_method_sig_key(m) != sig0 for m in methods[1:]):
        return None
    fn0 = methods[0]
    kind = 'method'
    for dec in fn0.decorator_list:
        dl = _decorator_leaf_name(dec)
        if dl in ('property', 'classmethod'):
            kind = dl
    pos0 = (*fn0.args.posonlyargs, *fn0.args.args)
    recv_name = pos0[0].arg
    bodies = tuple(
        tuple(
            st for idx, st in enumerate(m.body)
            if not (idx == 0 and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
        )
        for m in methods
    )
    local_names = _all_param_names(fn0.args) | set().union(*(names_stored_in(b) for b in bodies))
    res = _anti_unify_spec_method_bodies(
        bodies,
        method_name=fn0.name,
        receiver_name=recv_name,
        local_names=local_names,
        used_field_names=used_field_names,
        max_slots=max_slots,
    )
    if res is None:
        return None
    return (res[0], res[1], recv_name, kind)


def _substitute_intra_class_refs(
    val_node: ast.expr,
    prior_nodes: Mapping[str, ast.expr],
) -> tuple[ast.expr, str] | None:
    if not prior_nodes:
        return (val_node, ast.unparse(val_node))
    referenced_prior = {
        sub.id for sub in ast.walk(val_node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load) and sub.id in prior_nodes
    }
    if not referenced_prior:
        return (val_node, ast.unparse(val_node))
    for rname in referenced_prior:
        if not _is_pure_spec_value_expr(prior_nodes[rname]):
            return None

    def _replace(node: ast.AST) -> ast.AST | None:
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) and node.id in prior_nodes:
            return copy.deepcopy(prior_nodes[node.id])
        return None

    rewritten = rewrite_ast(copy.deepcopy(val_node), _replace, preorder=True)
    if not isinstance(rewritten, ast.expr):
        return None
    return (rewritten, ast.unparse(rewritten))


def _extract_spec_leaf_parts(
    cls_node: ast.ClassDef,
    source: str,
    base_simple: str,
    *,
    allow_declared_name: bool,
    base_dc_field_names: frozenset[str] = frozenset(),
    allow_extra_bases: bool = False,
    allow_template_methods: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, ast.expr], dict[str, _ConstantMethodDecl], dict[str, str], dict[str, ast.FunctionDef], tuple[str, ...], object] | None:
    if _class_keyword_refusal_reason(cls_node, allow_standard_metaclass=False, allow_declared_name=allow_declared_name):
        return None
    if cls_node.decorator_list:
        if not all((_decorator_leaf_name(d) or '') in ('dataclass', 'final') for d in cls_node.decorator_list):
            return None
    found_base = False
    extra_bases: list[str] = []
    for b in cls_node.bases:
        bs = base_simple_name(b)
        if bs == base_simple and not found_base:
            found_base = True
        elif bs in ('ABC', 'object'):
            continue
        elif allow_extra_bases and bs:
            extra_bases.append(bs)
        else:
            return None
    if not found_base:
        return None
    body = _extract_class_body_attrs(cls_node, source, lower_descriptor_properties=False, unwrap_staticmethod=True)
    if body.unsupported_reason:
        return None
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    attr_nodes: dict[str, ast.expr] = {}
    dc_overrides: dict[str, str] = {}
    for aname in body.attr_order:
        if aname not in body.attr_values or (raw_node := body.attr_nodes.get(aname)) is None:
            return None
        unwrapped_sm = False
        if isinstance(raw_node, ast.Call) and name_id(raw_node.func) == 'staticmethod' and len(raw_node.args) == 1 and not raw_node.keywords:
            raw_node = raw_node.args[0]
            unwrapped_sm = True
        if not _is_pure_spec_value_expr(raw_node):
            return None
        sub_res = _substitute_intra_class_refs(raw_node, attr_nodes)
        if sub_res is None:
            return None
        resolved_node, resolved_src = sub_res
        seg = body.attr_values[aname]
        use_src = ast.unparse(resolved_node) if unwrapped_sm else (resolved_src if resolved_node is not raw_node or '\n' in seg else seg)
        if '\n' in use_src:
            use_src = ast.unparse(resolved_node)
        if '\n' in use_src:
            return None
        if aname in base_dc_field_names:
            dc_overrides[aname] = use_src
        else:
            attrs[aname] = use_src
            if (at := body.attr_annotations.get(aname, '')):
                attr_types[aname] = at
        attr_nodes[aname] = resolved_node
    const_methods: dict[str, _ConstantMethodDecl] = {}
    raw_methods: dict[str, ast.FunctionDef] = {}
    for mfn in body.methods:
        if (cm := _extract_constant_method_decl(mfn, source)) is not None:
            const_methods[cm.name] = cm
        elif allow_template_methods and isinstance(mfn, ast.FunctionDef) and _is_template_candidate_method(mfn):
            raw_methods[mfn.name] = mfn
        else:
            return None
    if not attrs and not const_methods and not dc_overrides and not raw_methods and not extra_bases and not allow_declared_name:
        return None
    return (attrs, attr_types, attr_nodes, const_methods, dc_overrides, raw_methods, tuple(extra_bases), body)


def is_pure_data_mixin_ast(cls_node: ast.ClassDef, source: str) -> bool:
    """Fast AST check: class contains only pure-spec-value class attrs, constant methods, or empty marker body."""
    if _has_dataclass_decorator(cls_node):
        return False
    body = _extract_class_body_attrs(cls_node, source, lower_descriptor_properties=False, unwrap_staticmethod=True)
    if body.unsupported_reason:
        return False
    for aname in body.attr_order:
        if aname not in body.attr_values or (rn := body.attr_nodes.get(aname)) is None or not _is_pure_spec_value_expr(rn):
            return False
    for mfn in body.methods:
        if _extract_constant_method_decl(mfn, source) is None:
            return False
    return True


def is_spec_table_leaf_ast_compatible(
    cls_node: ast.ClassDef,
    source: str,
    base_simple: str,
    *,
    allow_declared_name: bool = False,
    base_dc_field_names: frozenset[str] = frozenset(),
    allow_extra_bases: bool = False,
    allow_template_methods: bool = False,
) -> bool:
    return _extract_spec_leaf_parts(
        cls_node,
        source,
        base_simple,
        allow_declared_name=allow_declared_name,
        base_dc_field_names=base_dc_field_names,
        allow_extra_bases=allow_extra_bases,
        allow_template_methods=allow_template_methods,
    ) is not None


def _spec_key_for_leaf(spec: _SpecLeafRecord, base_name: str, registry_key_attr: str) -> str:
    if registry_key_attr and (raw := spec.class_attrs.get(registry_key_attr)):
        try:
            lit = ast.literal_eval(raw)
            if isinstance(lit, str) and lit:
                return lit
        except (ValueError, SyntaxError):
            pass
    if spec.declared_name:
        return spec.declared_name
    trimmed = spec.simple_name
    if len(trimmed) > len(base_name) and trimmed.endswith(base_name):
        trimmed = trimmed[:-len(base_name)]
    return re.sub(r'(?<!^)(?=[A-Z])', '_', trimmed.lstrip('_')).lower() or spec.simple_name.lower()


def _const_field_name(method_name: str) -> str:
    return f'_{method_name}_spec'


def _class_body_has_binding(cls_node: ast.ClassDef, name: str) -> bool:
    for st in cls_node.body:
        match st:
            case ast.FunctionDef(name=nm) | ast.AsyncFunctionDef(name=nm) if nm == name:
                return True
            case ast.AnnAssign(target=ast.Name(id=nm)) if nm == name:
                return True
            case ast.Assign(targets=tgts) if any(isinstance(t, ast.Name) and t.id == name for t in tgts):
                return True
    return False


_DETACHED_DF_SUPPORTED_APIS: frozenset[str] = frozenset({
    'members_with', 'member_named', 'names', 'declared_name',
})
_UNSAFE_CLASS_DUNDERS: frozenset[str] = frozenset({
    '__name__', '__qualname__', '__mro__', '__bases__', '__subclasses__', '__dict__',
})


def _base_classmethods_reading_attrs(
    base_node: ast.ClassDef,
    attr_names: frozenset[str],
    skip_names: frozenset[str] = frozenset(),
) -> list[tuple[str, ast.FunctionDef]]:
    cms: list[tuple[str, ast.FunctionDef]] = []
    for st in base_node.body:
        if not isinstance(st, ast.FunctionDef) or st.name in _DF_API_NAMES or st.name in skip_names or st.name.startswith('__'):
            continue
        if not any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list) or not st.args.args:
            continue
        cms.append((st.name, st))
    needed: set[str] = set(attr_names) | set(skip_names)
    selected: set[str] = set()
    bare_cls_seeded: set[str] = set()
    for nm, st in cms:
        cls_param = st.args.args[0].arg
        par_map: dict[int, ast.AST] = {}
        for par in ast.walk(st):
            for ch in ast.iter_child_nodes(par):
                par_map[id(ch)] = par
        for n in ast.walk(st):
            if isinstance(n, ast.Name) and n.id == cls_param and is_load_context(n.ctx):
                p = par_map.get(id(n))
                if not (isinstance(p, ast.Attribute) and p.value is n) and not (isinstance(p, ast.Call) and p.func is n):
                    bare_cls_seeded.add(nm)
                    break
    selected.update(bare_cls_seeded)
    needed.update(bare_cls_seeded)
    changed = True
    while changed:
        changed = False
        for nm, st in cms:
            if nm in selected:
                continue
            cls_param = st.args.args[0].arg
            if any(
                isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_param and n.attr in needed
                for n in ast.walk(st)
            ):
                selected.add(nm)
                needed.add(nm)
                changed = True
    return [(nm, st) for nm, st in cms if nm in selected]


def _plan_promoted_classmethods(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    attr_names: frozenset[str],
    *,
    const_method_names: frozenset[str],
    is_full_collapse: bool,
    has_declared_name: bool = False,
    safe_super_methods: frozenset[str] = frozenset(),
) -> tuple[SpecTablePromotedClassmethodPlan, ...]:
    candidates = _base_classmethods_reading_attrs(base.node, attr_names, skip_names=const_method_names)
    if not candidates:
        return ()
    use_dual = not is_full_collapse
    cand_name_set = frozenset(nm for nm, _ in candidates)
    base_simple = base.facts.simple_name
    base_node_id = id(base.node)

    if not use_dual:
        # If any direct `Base.<method>` call/read or non-promoted @classmethod caller exists, switch to `@_DualMethod` cleanly.
        has_direct_class_call = False
        for parsed in _snapshot_modules_by_token(snapshot).get(base_simple, ()):
            def _check_direct(node: ast.AST) -> None:
                nonlocal has_direct_class_call
                if has_direct_class_call or id(node) == base_node_id:
                    return
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == base_simple and node.attr in cand_name_set:
                    has_direct_class_call = True
                    return
                visit_children(node, _check_direct)
            _check_direct(parsed.syntax_index.module)
            if has_direct_class_call:
                break
        if not has_direct_class_call:
            for st in base.node.body:
                if not isinstance(st, ast.FunctionDef) or st.name in cand_name_set or not st.args.args:
                    continue
                if not any(_decorator_leaf_name(d) == 'classmethod' for d in st.decorator_list):
                    continue
                other_cls = st.args.args[0].arg
                if any(isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == other_cls and sub.attr in cand_name_set for sub in ast.walk(st)):
                    has_direct_class_call = True
                    break
        if has_direct_class_call:
            use_dual = True

    plans: list[SpecTablePromotedClassmethodPlan] = []
    for mname, fn in candidates:
        cm_decs = [d for d in fn.decorator_list if _decorator_leaf_name(d) == 'classmethod']
        if len(cm_decs) != 1 or any((_decorator_leaf_name(d) or '') not in ('classmethod', 'override') for d in fn.decorator_list):
            raise NeedsInput(f'`{base.qualname}.{mname}` has unsupported decorators for `@classmethod` promotion.', NeededInput.PROOF)
        cm_dec = cm_decs[0]
        arg0 = fn.args.args[0]
        cls_param = arg0.arg
        if use_dual:
            parent_by_id_d: dict[int, ast.AST] = {}
            for st in fn.body:
                for par in ast.walk(st):
                    for ch in ast.iter_child_nodes(par):
                        parent_by_id_d[id(ch)] = par
            dual_text_edits: list[_TextSpanEdit] = []
            for st in fn.body:
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Call) and name_id(sub.func) == 'super':
                        par_s = parent_by_id_d.get(id(sub))
                        if sub.args or sub.keywords or not (isinstance(par_s, ast.Attribute) and par_s.value is sub and par_s.attr in safe_super_methods):
                            raise NeedsInput(f'`{base.qualname}.{mname}` calls `super()`; cannot convert `@classmethod` to `@_DualMethod`.', NeededInput.PROOF)
                    if isinstance(sub, ast.Name) and sub.id == cls_param and is_load_context(sub.ctx):
                        par_d = parent_by_id_d.get(id(sub))
                        if isinstance(par_d, ast.Attribute) and par_d.value is sub and par_d.attr in _UNSAFE_CLASS_DUNDERS:
                            if has_declared_name and par_d.attr == '__name__' and par_d.end_lineno == par_d.lineno and par_d.end_col_offset is not None:
                                dual_text_edits.append(_TextSpanEdit(par_d.lineno, par_d.col_offset, par_d.end_col_offset, f'{cls_param}.declared_name'))
                            else:
                                raise NeedsInput(f'`{base.qualname}.{mname}` reads class dunder `{cls_param}.{par_d.attr}`.', NeededInput.PROOF)
                        if isinstance(par_d, ast.Call) and par_d.func is sub:
                            raise NeedsInput(f'`{base.qualname}.{mname}` instantiates `{cls_param}(...)`; cannot convert `@classmethod` to `@_DualMethod`.', NeededInput.PROOF)
            dec_indent = ' ' * fn.col_offset
            plans.append(SpecTablePromotedClassmethodPlan(
                name=mname,
                decorator_delete_span=(cm_dec.lineno, cm_dec.end_lineno or cm_dec.lineno),
                text_edits=tuple(dual_text_edits),
                decorator_replacement=(f'{dec_indent}@_DualMethod\n',),
            ))
            continue
        if arg0.end_lineno is None or arg0.end_col_offset is None or arg0.lineno != arg0.end_lineno:
            raise NeedsInput(f'`{base.qualname}.{mname}` has a multiline `{cls_param}` parameter.', NeededInput.PROOF)
        all_arg_names = {
            a.arg for a in (
                *fn.args.posonlyargs, *fn.args.args, *fn.args.kwonlyargs,
                *(x for x in (fn.args.vararg, fn.args.kwarg) if x is not None),
            )
        }
        if 'self' in all_arg_names:
            raise NeedsInput(f'`{base.qualname}.{mname}` already defines a `self` parameter.', NeededInput.PROOF)
        for dv in (*fn.args.defaults, *(x for x in fn.args.kw_defaults if x is not None)):
            if any(isinstance(n, ast.Name) and n.id in (cls_param, 'self') for n in ast.walk(dv)):
                raise NeedsInput(f'`{base.qualname}.{mname}` references `{cls_param}`/`self` in default arguments.', NeededInput.PROOF)

        parent_by_id: dict[int, ast.AST] = {}
        for st in fn.body:
            for par in ast.walk(st):
                for ch in ast.iter_child_nodes(par):
                    parent_by_id[id(ch)] = par

        text_edits: list[_TextSpanEdit] = [_TextSpanEdit(arg0.lineno, arg0.col_offset, arg0.end_col_offset, 'self')]
        for st in fn.body:
            for sub in ast.walk(st):
                if isinstance(sub, ast.Call) and name_id(sub.func) == 'super':
                    par_s = parent_by_id.get(id(sub))
                    if sub.args or sub.keywords or not (isinstance(par_s, ast.Attribute) and par_s.value is sub and par_s.attr in safe_super_methods):
                        raise NeedsInput(f'`{base.qualname}.{mname}` calls `super()`; cannot promote `@classmethod` to an instance method.', NeededInput.PROOF)
                if isinstance(sub, ast.arg) and sub.arg in (cls_param, 'self'):
                    raise NeedsInput(f'`{base.qualname}.{mname}` shadows `{sub.arg}` in a nested scope.', NeededInput.PROOF)
                if isinstance(sub, ast.Name):
                    if sub.id == 'self':
                        raise NeedsInput(f'`{base.qualname}.{mname}` already binds/reads `self`.', NeededInput.PROOF)
                    if sub.id == cls_param:
                        if not is_load_context(sub.ctx):
                            raise NeedsInput(f'`{base.qualname}.{mname}` rebinds `{cls_param}`.', NeededInput.PROOF)
                        parent = parent_by_id.get(id(sub))
                        if isinstance(parent, ast.Attribute) and parent.value is sub:
                            if parent.attr in _UNSAFE_CLASS_DUNDERS:
                                if has_declared_name and parent.attr == '__name__' and parent.end_lineno == parent.lineno and parent.end_col_offset is not None:
                                    text_edits.append(_TextSpanEdit(parent.lineno, parent.col_offset, parent.end_col_offset, 'self.declared_name'))
                                    continue
                                raise NeedsInput(f'`{base.qualname}.{mname}` reads class dunder `{cls_param}.{parent.attr}`.', NeededInput.PROOF)
                        elif isinstance(parent, ast.Call) and parent.func is sub:
                            raise NeedsInput(f'`{base.qualname}.{mname}` instantiates `{cls_param}(...)`; cannot promote `@classmethod` to an instance method.', NeededInput.PROOF)
                        elif isinstance(parent, ast.Call) and (name_id(parent.func) or '') in ('isinstance', 'issubclass', 'type', 'super', 'getattr', 'setattr', 'hasattr', 'vars', 'dir'):
                            raise NeedsInput(f'`{base.qualname}.{mname}` passes `{cls_param}` into `{name_id(parent.func)}(...)`.', NeededInput.PROOF)
                        if sub.end_lineno is None or sub.end_col_offset is None or sub.lineno != sub.end_lineno:
                            raise NeedsInput(f'`{base.qualname}.{mname}` has multiline `{cls_param}` token.', NeededInput.PROOF)
                        text_edits.append(_TextSpanEdit(sub.lineno, sub.col_offset, sub.end_col_offset, 'self'))

        plans.append(SpecTablePromotedClassmethodPlan(
            name=mname,
            decorator_delete_span=(cm_dec.lineno, cm_dec.end_lineno or cm_dec.lineno),
            text_edits=tuple(text_edits),
        ))
    return tuple(plans)


def _collect_type_base_annotation_edits(
    node: ast.AST,
    base_name: str,
) -> tuple[_TextSpanEdit, ...]:
    edits: list[_TextSpanEdit] = []
    ann_depth = 0

    def _visit_ann(sub: ast.AST | None) -> None:
        nonlocal ann_depth
        if sub is None:
            return
        ann_depth += 1
        _visit(sub)
        ann_depth -= 1

    def _visit(sub: ast.AST) -> None:
        match sub:
            case ast.Subscript(value=ast.Name(id='type'), slice=ast.Name(id=bn)) if ann_depth > 0 and bn == base_name:
                if sub.end_lineno is not None and sub.end_col_offset is not None and sub.lineno == sub.end_lineno:
                    edits.append(_TextSpanEdit(sub.lineno, sub.col_offset, sub.end_col_offset, base_name))
                return
            case ast.AnnAssign(target=tgt, annotation=ann, value=val):
                _visit(tgt)
                _visit_ann(ann)
                if val is not None:
                    _visit(val)
                return
            case ast.FunctionDef(args=fn_args, returns=ret, decorator_list=decs, body=body) | ast.AsyncFunctionDef(args=fn_args, returns=ret, decorator_list=decs, body=body):
                for d in decs:
                    _visit(d)
                for a in (*fn_args.posonlyargs, *fn_args.args, *fn_args.kwonlyargs, *(x for x in (fn_args.vararg, fn_args.kwarg) if x is not None)):
                    _visit_ann(a.annotation)
                for dv in (*fn_args.defaults, *(x for x in fn_args.kw_defaults if x is not None)):
                    _visit(dv)
                _visit_ann(ret)
                for st in body:
                    _visit(st)
                return
        visit_children(sub, _visit)

    _visit(node)
    return tuple(edits)


def _can_detach_declared_family(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    contract: _FamilyContract,
    *,
    is_full_collapse: bool,
) -> bool:
    if not (contract.uses_declared_family and not contract.uses_value_family and is_full_collapse):
        return False
    if contract.declared_family_root is None or contract.declared_family_root.symbol != base.symbol:
        return False
    # Allow pure-data bases alongside DeclaredFamily (kept in header after detaching DeclaredFamily)
    base_name = base.facts.simple_name
    for parsed in _snapshot_modules_by_token(snapshot).get(base_name, ()):
        tree = parsed.syntax_index.module
        for node in ast.walk(tree):
            match node:
                case ast.Call(func=fn, args=args, keywords=kws):
                    fn_src = ast.unparse(fn)
                    if any(tok in fn_src for tok in ('FieldCodec', 'TypedTable', 'issubclass')):
                        if any(base_name in ast.unparse(a) for a in args) or any(base_name in ast.unparse(kw.value) for kw in kws):
                            return False
                case ast.Attribute(value=ast.Name(id=bn), attr=attr) if bn == base_name:
                    if attr in _DF_API_NAMES and attr not in _DETACHED_DF_SUPPORTED_APIS:
                        return False
    # Check inside `base.node` itself for unsupported DeclaredFamily APIs on `cls`
    for st in base.node.body:
        if isinstance(st, ast.FunctionDef) and st.args.args:
            p0 = st.args.args[0].arg
            for sub in ast.walk(st):
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == p0:
                    if sub.attr in _DF_API_NAMES and sub.attr not in _DETACHED_DF_SUPPORTED_APIS:
                        return False
    return True


def _detached_df_required_apis(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    *,
    has_leaf_refs: bool,
) -> frozenset[str]:
    used: set[str] = set()
    if has_leaf_refs:
        used.update(('member_named', 'declared_name'))
    base_name = base.facts.simple_name
    for st in base.node.body:
        if isinstance(st, ast.FunctionDef) and st.args.args:
            p0 = st.args.args[0].arg
            for sub in ast.walk(st):
                if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == p0 and sub.attr in _DETACHED_DF_SUPPORTED_APIS:
                    used.add(sub.attr)
    for parsed in _snapshot_modules_by_token(snapshot).get(base_name, ()):
        for node in ast.walk(parsed.syntax_index.module):
            match node:
                case ast.Attribute(value=ast.Name(id=bn), attr=attr) if bn == base_name and attr in _DETACHED_DF_SUPPORTED_APIS:
                    used.add(attr)
                case ast.Call(func=ast.Attribute(attr='members_with'), args=args) if any(name_id(a) == base_name for a in args):
                    used.add('members_with')
                case ast.Attribute(attr='declared_name'):
                    used.add('declared_name')
    if 'member_named' in used or 'names' in used:
        used.add('declared_name')
    return frozenset(used)


def _df_root_required_apis(
    snapshot: CodemodSourceSnapshot,
    df_root: OverlapClass,
    base: OverlapClass,
    *,
    has_zero_arg_calls: bool,
    has_leaf_refs: bool,
) -> frozenset[str]:
    used: set[str] = set()
    if has_leaf_refs:
        used.add('member_named')
    if has_zero_arg_calls:
        used.add('__call__')
    target_names = {df_root.facts.simple_name, base.facts.simple_name}
    index = snapshot.overlap_class_index
    for dsym in index.descendant_symbols(df_root.symbol):
        if dsym in index.classes_by_symbol:
            target_names.add(index.classes_by_symbol[dsym].simple_name)
    for cls_obj in (df_root, base):
        for st in cls_obj.node.body:
            if isinstance(st, ast.FunctionDef) and st.args.args:
                p0 = st.args.args[0].arg
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) and sub.value.id == p0:
                        if sub.attr in ('members_with', 'members', 'names', 'serving', 'member_names', 'declared_names'):
                            used.add('members_with')
                        elif sub.attr in ('member_named', 'member_or_default', 'member_selected', 'recorded_member', 'decode', 'from_wire'):
                            used.add('member_named')
    seen_files: set[str] = set()
    by_tok = _snapshot_modules_by_token(snapshot)
    for tname in sorted(target_names):
        for parsed in by_tok.get(tname, ()):
            if parsed.file_path in seen_files:
                continue
            seen_files.add(parsed.file_path)
            for node in ast.walk(parsed.syntax_index.module):
                match node:
                    case ast.Attribute(value=ast.Name(id=recv), attr=attr) if recv in target_names:
                        if attr in ('members_with', 'members', 'names', 'serving', 'member_names', 'declared_names'):
                            used.add('members_with')
                        elif attr in ('member_named', 'member_or_default', 'member_selected', 'recorded_member', 'decode', 'from_wire'):
                            used.add('member_named')
                    case ast.Call(func=ast.Attribute(attr='members_with'), args=args) if any(name_id(a) in target_names for a in args):
                        used.add('members_with')
    if 'members_with' in used or 'member_named' in used:
        used.add('__call__')
    return frozenset(used)


def _base_header_end_line(base_node: ast.ClassDef, source_lines: Sequence[str]) -> int:
    if not base_node.body:
        return base_node.lineno
    body0 = base_node.body[0]
    first_body_line = body0.decorator_list[0].lineno if isinstance(body0, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and body0.decorator_list else body0.lineno
    if first_body_line <= base_node.lineno:
        return base_node.lineno
    for ln in range(first_body_line - 1, base_node.lineno - 1, -1):
        code_part = source_lines[ln - 1].split('#', 1)[0].rstrip()
        if code_part.endswith(':'):
            return ln
    return base_node.lineno


def _module_uses_name_outside_class_and_imports(tree: ast.Module, excluded_class_id: int, target_name: str) -> bool:
    found = False

    def _visit(node: ast.AST) -> None:
        nonlocal found
        if found or id(node) == excluded_class_id or isinstance(node, (ast.Import, ast.ImportFrom)):
            return
        if isinstance(node, ast.Name) and node.id == target_name:
            found = True
            return
        visit_children(node, _visit)

    _visit(tree)
    return found


def _registry_usage_unsafe_reason(
    snapshot: CodemodSourceSnapshot,
    root_name: str,
    registry_attr: str,
    *,
    allow_call_on_member: bool,
) -> str | None:
    for parsed in _snapshot_modules_by_token(snapshot).get(root_name, ()):
        tree = parsed.syntax_index.module
        for node in ast.walk(tree):
            match node:
                case ast.Call(func=ast.Name(id='issubclass'), args=args):
                    if any(root_name in ast.unparse(a) and registry_attr in ast.unparse(a) for a in args):
                        return f'`{parsed.file_path}:{node.lineno}` passes `{root_name}.{registry_attr}` into `issubclass(...)`.'
                case ast.Call(func=ast.Subscript(value=ast.Attribute(value=ast.Name(id=rn), attr=ra))) if rn == root_name and ra == registry_attr and not allow_call_on_member:
                    return f'`{parsed.file_path}:{node.lineno}` instantiates `{root_name}.{registry_attr}[...]()` directly.'
    return None


def _render_direct_construct_call(
    call_node: ast.Call,
    source: str,
    base_name: str,
    base_params: Sequence[_ParamSpec],
    spec_kwargs: Sequence[tuple[str, str]],
) -> str | None:
    if any(isinstance(a, ast.Starred) for a in call_node.args) or any(kw.arg is None for kw in call_node.keywords):
        return None
    pos_params = [p for p in base_params if not p.kw_only]
    supplied_names = {kw.arg for kw in call_node.keywords if kw.arg is not None}
    for idx in range(min(len(call_node.args), len(pos_params))):
        supplied_names.add(pos_params[idx].name)
    arg_parts: list[str] = []
    for a in call_node.args:
        seg = _fast_source_segment(source, a)
        arg_parts.append(seg.strip() if seg is not None and '\n' not in seg else ast.unparse(a))
    for kw in call_node.keywords:
        seg = _fast_source_segment(source, kw)
        arg_parts.append(seg.strip() if seg is not None and '\n' not in seg else ast.unparse(kw))
    for k, v in spec_kwargs:
        if k not in supplied_names:
            arg_parts.append(f'{k}={v}')
    return f"{base_name}({', '.join(arg_parts)})"


def _scan_module_leaf_refs(
    tree: ast.AST,
    source: str,
    *,
    active_names: frozenset[str],
    excluded_class_ids: frozenset[int],
    base_name: str,
    base_params: Sequence[_ParamSpec],
    leaf_lookup_exprs: Mapping[str, str],
    leaf_spec_kwargs: Mapping[str, tuple[tuple[str, str], ...]],
    leaf_const_attrs: Mapping[str, Mapping[str, str]],
    direct_construct_mode: bool,
) -> tuple[dict[str, str], dict[str, list[_TextSpanEdit]], bool, bool, bool, set[str], set[str], set[str]]:
    unsafe: dict[str, str] = {}
    spans: dict[str, list[_TextSpanEdit]] = defaultdict(list)
    has_runtime_args = False
    has_zero_args = False
    has_value_refs = False
    referenced: set[str] = set()
    needs_table: set[str] = set()
    needs_base: set[str] = set()
    ann_depth = 0

    def _visit_ann(node: ast.AST | None) -> None:
        nonlocal ann_depth
        if node is None:
            return
        ann_depth += 1
        _visit(node)
        ann_depth -= 1

    def _mark_unsafe(leaf: str, msg: str) -> None:
        unsafe.setdefault(leaf, msg)

    def _emit_span(leaf: str, node: ast.expr | ast.stmt, repl: str) -> None:
        ln, end_ln = node.lineno, node.end_lineno
        col, end_col = node.col_offset, node.end_col_offset
        if end_ln is None or end_col is None:
            _mark_unsafe(leaf, f'unlocated reference to `{leaf}` at line {ln}')
            return
        spans[leaf].append(_TextSpanEdit(ln, col, end_col, repl, end_lineno=end_ln))

    def _visit(node: ast.AST) -> None:
        nonlocal has_runtime_args, has_zero_args, has_value_refs
        match node:
            case ast.ClassDef() if id(node) in excluded_class_ids:
                return
            case ast.Import() | ast.ImportFrom():
                return
            case ast.ClassDef(bases=bases, keywords=keywords, decorator_list=decs, body=body):
                for b in bases:
                    if (bn := name_id(b)) in active_names:
                        _mark_unsafe(bn, f'`{bn}` is subclassed at line {b.lineno}')
                for d in decs:
                    _visit(d)
                for kw in keywords:
                    _visit(kw.value)
                for st in body:
                    _visit(st)
                return
            case ast.MatchClass(cls=cls_expr, patterns=pats, kwd_patterns=kw_pats):
                if (cn := name_id(cls_expr)) in active_names:
                    _mark_unsafe(cn, f'`{cn}` is matched via `case {cn}(...)` at line {node.lineno}')
                for p in (*pats, *kw_pats):
                    _visit(p)
                return
            case ast.AnnAssign(target=tgt, annotation=ann, value=val):
                _visit(tgt)
                _visit_ann(ann)
                if val is not None:
                    _visit(val)
                return
            case ast.FunctionDef(args=fn_args, returns=ret, decorator_list=decs, body=body) | ast.AsyncFunctionDef(args=fn_args, returns=ret, decorator_list=decs, body=body):
                for d in decs:
                    _visit(d)
                for a in (*fn_args.posonlyargs, *fn_args.args, *fn_args.kwonlyargs, *(x for x in (fn_args.vararg, fn_args.kwarg) if x is not None)):
                    _visit_ann(a.annotation)
                for dv in (*fn_args.defaults, *(x for x in fn_args.kw_defaults if x is not None)):
                    _visit(dv)
                _visit_ann(ret)
                for st in body:
                    _visit(st)
                return
            case ast.Compare(left=left, comparators=comps):
                all_nodes = (left, *comps)
                if any(isinstance(n, ast.Call) and name_id(n.func) == 'type' for n in all_nodes):
                    for n in all_nodes:
                        if (ln := name_id(n)) in active_names:
                            _mark_unsafe(ln, f'`type(...)` identity check against `{ln}` at line {node.lineno}')
                _visit(left)
                for c in comps:
                    _visit(c)
                return
            case ast.Assign(targets=tgts, value=val):
                for t in tgts:
                    if isinstance(t, ast.Attribute) and (ln := name_id(t.value)) in active_names:
                        _mark_unsafe(ln, f'attribute mutation on `{ln}` at line {node.lineno}')
                for t in tgts:
                    _visit(t)
                _visit(val)
                return
            case ast.Delete(targets=tgts):
                for t in tgts:
                    if isinstance(t, ast.Attribute) and (ln := name_id(t.value)) in active_names:
                        _mark_unsafe(ln, f'attribute deletion on `{ln}` at line {node.lineno}')
                return
            case ast.Call(func=fn, args=args, keywords=kws):
                if (callee := name_id(fn)) in ('isinstance', 'issubclass') and len(args) >= 2:
                    for sub in ast.walk(args[1]):
                        if (ln := name_id(sub)) in active_names:
                            _mark_unsafe(ln, f'`{callee}(..., {ln})` runtime type test at line {node.lineno}')
                if (ln := name_id(fn)) in active_names:
                    referenced.add(ln)
                    for arg_expr in args:
                        _visit(arg_expr)
                    for kw in kws:
                        _visit(kw.value)
                    if args or kws:
                        has_runtime_args = True
                        if direct_construct_mode:
                            rendered = _render_direct_construct_call(node, source, base_name, base_params, leaf_spec_kwargs[ln])
                            if rendered is None:
                                _mark_unsafe(ln, f'variadic construction `{ln}(*args/**kwargs)` at line {node.lineno}')
                            else:
                                _emit_span(ln, node, rendered)
                                needs_base.add(ln)
                        else:
                            _mark_unsafe(ln, f'`{ln}(...)` passes runtime arguments at line {node.lineno}')
                    else:
                        has_zero_args = True
                        if direct_construct_mode:
                            rendered = _render_direct_construct_call(node, source, base_name, base_params, leaf_spec_kwargs[ln])
                            if rendered is None:
                                _mark_unsafe(ln, f'cannot render `{ln}()` at line {node.lineno}')
                            else:
                                _emit_span(ln, node, rendered)
                                needs_base.add(ln)
                        else:
                            _emit_span(ln, node, leaf_lookup_exprs[ln])
                            needs_table.add(ln)
                    return
                _visit(fn)
                for arg_expr in args:
                    _visit(arg_expr)
                for kw in kws:
                    _visit(kw.value)
                return
            case ast.Attribute(value=ast.Name(id=ln), attr=attr) if ln in active_names and is_load_context(node.ctx):
                referenced.add(ln)
                if attr in ('__name__', '__qualname__', '__mro__', '__bases__', '__subclasses__', '__dict__'):
                    _mark_unsafe(ln, f'class-dunder read `{ln}.{attr}` at line {node.lineno}')
                    return
                if direct_construct_mode:
                    if attr in leaf_const_attrs[ln]:
                        _emit_span(ln, node, leaf_const_attrs[ln][attr])
                    else:
                        _mark_unsafe(ln, f'attribute read `{ln}.{attr}` outside spec constants at line {node.lineno}')
                    return
                has_value_refs = True
                _emit_span(ln, node.value, leaf_lookup_exprs[ln])
                needs_table.add(ln)
                return
            case ast.Name(id=ln) if ln in active_names:
                referenced.add(ln)
                if ann_depth > 0:
                    _emit_span(ln, node, base_name)
                    needs_base.add(ln)
                    return
                if not is_load_context(node.ctx):
                    _mark_unsafe(ln, f'rebinds `{ln}` at line {node.lineno}')
                    return
                if direct_construct_mode:
                    _mark_unsafe(ln, f'bare class reference `{ln}` in direct-construct mode at line {node.lineno}')
                    return
                has_value_refs = True
                _emit_span(ln, node, leaf_lookup_exprs[ln])
                needs_table.add(ln)
                return
        visit_children(node, _visit)

    _visit(tree)
    return (unsafe, spans, has_runtime_args, has_zero_args, has_value_refs, referenced, needs_table, needs_base)


def _simulate_file_after_edits(source: str, edits: Sequence[PhysicalSourceEdit]) -> str:
    lines = source.splitlines(keepends=True)
    for edit in sorted(edits, key=lambda e: (e.start_line, e.end_line), reverse=True):
        lines[edit.start_line - 1 : edit.end_line] = list(edit.replacement_lines)
    return ''.join(lines)


def _check_zero_laundering_and_compression(
    sources_by_path: Mapping[str, str],
    edits: Sequence[PhysicalSourceEdit],
    base_qualname: str,
    leaf_count: int,
) -> None:
    edits_by_file: dict[str, list[PhysicalSourceEdit]] = defaultdict(list)
    for edit in edits:
        edits_by_file[edit.file_path].append(edit)
    total_before_lines = 0
    total_after_lines = 0
    total_before_chars = 0
    total_after_chars = 0
    all_old_chunks_parts: list[str] = []
    for fp, file_edits in edits_by_file.items():
        b_lines = sources_by_path[fp].splitlines()
        for ed in file_edits:
            if ed.start_line <= ed.end_line:
                all_old_chunks_parts.append('\n'.join(b_lines[ed.start_line - 1 : ed.end_line]))
    all_old_chunks = '\n'.join(all_old_chunks_parts)
    for fp, file_edits in edits_by_file.items():
        before = sources_by_path[fp]
        after = _simulate_file_after_edits(before, file_edits)
        total_before_lines += len(before.splitlines())
        total_after_lines += len(after.splitlines())
        total_before_chars += len(before)
        total_after_chars += len(after)
        before_lines = before.splitlines()
        for edit in file_edits:
            old_chunk = '\n'.join(before_lines[edit.start_line - 1 : edit.end_line]) if edit.start_line <= edit.end_line else ''
            prior_text = f'{old_chunk}\n{all_old_chunks}'
            has_prior_type_call = bool(_TYPE_CALL_RE.search(prior_text))
            for added in edit.replacement_lines:
                stripped = added.strip()
                if not stripped:
                    continue
                if _PASCAL_DEF_SHIM_RE.match(added):
                    def_head = f"def {stripped.split('(', 1)[0].split()[-1]}("
                    if def_head not in prior_text:
                        raise NeedsInput(f'Zero-shim gate refused PascalCase forwarding shim `{stripped[:60]}` while collapsing `{base_qualname}`.', NeededInput.PROOF)
                for bad in _FORBIDDEN_LAUNDERING_TOKENS:
                    if bad in stripped and bad not in prior_text:
                        raise NeedsInput(f'Zero-laundering gate refused `{bad}` in generated line `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
                if not has_prior_type_call and _TYPE_CALL_RE.search(stripped):
                    raise NeedsInput(f'Zero-laundering gate refused dynamic `type(...)` in generated line `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
                if '| None = None' in stripped and '| None = None' not in prior_text:
                    raise NeedsInput(f'Zero-laundering gate refused manufactured optional suitcase field `{stripped[:60]}` for `{base_qualname}`.', NeededInput.PROOF)
    net_loc = total_after_lines - total_before_lines
    net_chars = total_after_chars - total_before_chars
    max_allowed_net_loc = 4 if leaf_count >= 3 else (2 if (leaf_count == 2 and net_chars < 0) else 0)
    if net_loc > max_allowed_net_loc or (net_loc == 0 and net_chars >= 0):
        raise NeedsInput(
            f'Collapsing {leaf_count} member(s) of `{base_qualname}` is non-compressing ({net_loc:+d} net LOC, {net_chars:+d} net chars).',
            NeededInput.PROOF,
        )


def _prune_dropped_import_edits(
    file_path: str,
    source: str,
    tree: ast.Module,
    dropped_names: frozenset[str],
    rationale: str,
) -> tuple[list[SourceSpanEdit], set[int]]:
    edits: list[SourceSpanEdit] = []
    touched_lines: set[int] = set()
    lines = source.splitlines(keepends=True)
    for st in tree.body:
        if not isinstance(st, ast.ImportFrom) or not st.module:
            continue
        kept = [a for a in st.names if (a.asname or a.name) not in dropped_names]
        if len(kept) == len(st.names):
            continue
        end_ln = st.end_lineno or st.lineno
        touched_lines.update(range(st.lineno, end_ln + 1))
        if not kept:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=st.lineno, end_line=end_ln, replacement_lines=(), rationale=rationale))
        else:
            indent = lines[st.lineno - 1][: len(lines[st.lineno - 1]) - len(lines[st.lineno - 1].lstrip(' \t'))]
            dots = '.' * st.level
            names_src = ', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in kept)
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=file_path, start_line=st.lineno, end_line=end_ln, replacement_lines=(f'{indent}from {dots}{st.module} import {names_src}\n',), rationale=rationale))
    return (edits, touched_lines)


def _classify_family_contract(snapshot: CodemodSourceSnapshot, base: OverlapClass) -> _FamilyContract:
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    try:
        linearized_mro = tuple(verdicts.linearized(base.symbol))
    except (ValueError, NeedsInput) as error:
        raise NeedsInput(f'`{base.qualname}` has no proved MRO: {error}', NeededInput.PROOF) from error

    uses_vf = False
    uses_df = False
    uses_autoreg = False
    ar_registry_key = ''
    ar_root_cls: OverlapClass | None = None
    df_root_cls: OverlapClass | None = None

    for anc_sym in linearized_mro:
        anc_leaf = anc_sym.rsplit('.', 1)[-1]
        if anc_sym in ('builtins.object', 'abc.ABC', 'typing.Generic', 'typing_extensions.Generic'):
            continue
        if anc_leaf == 'ValueFamily':
            uses_vf = True
        if anc_leaf in _DECLARED_FAMILY_NAMES:
            uses_df = True
            continue
        if anc_leaf in _BLOCKED_BASE_NAMES:
            raise NeedsInput(f'`{base.qualname}` inherits blocked base `{anc_leaf}`.', NeededInput.SOURCE_CHANGE)
        if (anc_facts := index.classes_by_symbol.get(anc_sym)) is None:
            if (anc_ext := verdicts.ancestor(anc_sym)) is not None:
                if any(rb.rsplit('.', 1)[-1] in _DECLARED_FAMILY_NAMES for rb in anc_ext.declared_base_names):
                    uses_df = True
            continue
        anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
        if any(base_simple_name(b) == 'ValueFamily' for b in anc_cls.node.bases):
            uses_vf = True
        if any(base_simple_name(b) in _DECLARED_FAMILY_NAMES for b in anc_cls.node.bases):
            uses_df = True
            if df_root_cls is None:
                df_root_cls = anc_cls
        if anc_facts.declares_autoregister_meta or any(kw.arg == 'metaclass' and base_simple_name(kw.value) == 'AutoRegisterMeta' for kw in anc_cls.node.keywords):
            uses_autoreg = True
            if ar_root_cls is None:
                ar_root_cls = anc_cls
        if not ar_registry_key:
            for st in anc_cls.node.body:
                match st:
                    case ast.Assign(targets=[ast.Name(id='__registry_key__')], value=ast.Constant(value=str() as rk)) | ast.AnnAssign(target=ast.Name(id='__registry_key__'), value=ast.Constant(value=str() as rk)) if rk:
                        ar_registry_key = rk
                        break
        if not anc_facts.dataclass_declaration.generates_construction:
            for hook in ('__init__', '__new__'):
                if hook in anc_facts.method_names:
                    raise NeedsInput(f'`{anc_facts.qualname}.{hook}` defines a custom constructor; cannot collapse `{base.qualname}` to a spec table.', NeededInput.PROOF)
        init_sub_fn = next((st for st in anc_cls.node.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
        if init_sub_fn is not None:
            if anc_leaf not in _DECLARED_FAMILY_NAMES and anc_leaf != 'ValueFamily':
                if not _ancestor_init_subclass_is_non_enumerating(snapshot, anc_sym, allow_cls_key_table=True) and not is_replayable_init_subclass_ast(init_sub_fn):
                    raise NeedsInput(f'`{anc_cls.qualname}` defines enumerating `__init_subclass__`.', NeededInput.PROOF)
        if anc_sym == base.symbol and _node_accesses_subclasses_dunder(anc_cls.node) and not uses_vf and not uses_autoreg:
            raise NeedsInput(f'`{anc_cls.qualname}` reads `.__subclasses__()`.', NeededInput.PROOF)

    if (open_ref := _open_extension_ancestor_refusal_reason(snapshot, base)):
        raise NeedsInput(open_ref, NeededInput.SOURCE_CHANGE)
    if (kw_ref := _class_keyword_refusal_reason(base.node, allow_standard_metaclass=True, allow_declared_name=uses_df or uses_vf, allow_autoregister_meta=uses_autoreg)) != '':
        raise NeedsInput(f'`{base.qualname}` {kw_ref}', NeededInput.PROOF)

    affix = ''
    for anc_sym in linearized_mro:
        if anc_sym in index.classes_by_symbol:
            if (af := _extract_affix_keyword(OverlapClass.for_symbol(snapshot, anc_sym).node)):
                affix = af
                break

    if uses_autoreg and not uses_df:
        root_name = ar_root_cls.facts.simple_name if ar_root_cls is not None else base.facts.simple_name
    elif uses_df and not uses_vf:
        root_name = df_root_cls.facts.simple_name if df_root_cls is not None else base.facts.simple_name
    else:
        root_name = base.facts.simple_name

    return _FamilyContract(
        uses_value_family=uses_vf,
        uses_declared_family=uses_df,
        uses_autoregister=uses_autoreg and not uses_df,
        autoregister_key=ar_registry_key,
        autoregister_root=ar_root_cls,
        declared_family_root=df_root_cls,
        affix=affix,
        root_name=root_name,
        linearized_mro=linearized_mro,
    )


def _registry_annotation_edit(
    root_cls: OverlapClass,
    root_source: str,
    *,
    is_full_collapse: bool,
) -> tuple[str, int, int, str] | None:
    root_name = root_cls.facts.simple_name
    lines = root_source.splitlines(keepends=True)
    for st in root_cls.node.body:
        match st:
            case ast.AnnAssign(target=ast.Name(id='__registry__'), annotation=ann, value=None):
                ann_src = ast.unparse(ann)
                if f'type[{root_name}]' not in ann_src:
                    return None
                indent = lines[st.lineno - 1][: len(lines[st.lineno - 1]) - len(lines[st.lineno - 1].lstrip(' '))]
                replacement_val = root_name if is_full_collapse else f'{root_name} | type[{root_name}]'
                new_ann = ann_src.replace(f'type[{root_name}]', replacement_val)
                return (root_cls.file_path, st.lineno, st.end_lineno or st.lineno, f'{indent}__registry__: {new_ann}\n')
    return None


def _run_repo_leaf_scan(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    table_file_path: str,
    base_params: Sequence[_ParamSpec],
    leaf_plans: Sequence[SpecTableLeafPlan],
    mode: _SpecTableMode,
    *,
    direct_construct: bool,
) -> _LeafRefScan:
    specs_by_name = {lp.leaf.simple_name: lp.leaf for lp in leaf_plans}
    lookup_exprs = {lp.leaf.simple_name: mode.lookup_expr(lp.spec_key) for lp in leaf_plans}
    kwargs_by_name = {lp.leaf.simple_name: lp.ctor_kwargs for lp in leaf_plans}
    consts_by_name = {lp.leaf.simple_name: lp.const_attrs for lp in leaf_plans}
    excluded_ids = frozenset(id(lp.leaf.cls_obj.node) for lp in leaf_plans)
    dropped_by_mod: dict[str, set[str]] = defaultdict(set)
    for lp in leaf_plans:
        dropped_by_mod[lp.leaf.module_name].add(lp.leaf.simple_name)
    frozen_dropped = {m: frozenset(ns) for m, ns in dropped_by_mod.items()}

    unsafe_all: dict[str, str] = {}
    edits_by_file: dict[str, list[_TextSpanEdit]] = defaultdict(list)
    has_rt = False
    has_za = False
    has_val = False
    any_ref = False
    ref_leaves: set[str] = set()
    need_tbl_files: set[str] = set()
    need_base_files: set[str] = set()

    candidate_mods: dict[str, ParsedModule] = {}
    by_tok = _snapshot_modules_by_token(snapshot)
    for lname in specs_by_name:
        for pm in by_tok.get(lname, ()):
            candidate_mods[pm.file_path] = pm

    for fp, pm in sorted(candidate_mods.items()):
        tree_mod = pm.syntax_index.module
        mod_bindings = _bindings_for_parsed_module(pm, pm.module_name, fp)
        mod_bindings.collect_module(tree_mod)
        active_map = _active_targets_in_module(
            parsed=pm,
            bindings=mod_bindings,
            specs_by_name=specs_by_name,
            dropped_by_module=frozen_dropped,
        )
        if not active_map:
            continue
        active_names_mod = frozenset(active_map)
        mod_lookup = {k: lookup_exprs[active_map[k].simple_name] for k in active_names_mod}
        mod_kwargs = {k: kwargs_by_name[active_map[k].simple_name] for k in active_names_mod}
        mod_consts = {k: consts_by_name[active_map[k].simple_name] for k in active_names_mod}
        u, s, rt, za, vr, rset, nt, nb = _scan_module_leaf_refs(
            tree_mod,
            pm.source,
            active_names=active_names_mod,
            excluded_class_ids=excluded_ids,
            base_name=base.facts.simple_name,
            base_params=base_params,
            leaf_lookup_exprs=mod_lookup,
            leaf_spec_kwargs=mod_kwargs,
            leaf_const_attrs=mod_consts,
            direct_construct_mode=direct_construct,
        )
        for k, reason in u.items():
            unsafe_all.setdefault(active_map[k].simple_name, f'{fp}: {reason}')
        for sp_list in s.values():
            edits_by_file[fp].extend(sp_list)
        has_rt = has_rt or rt
        has_za = has_za or za
        has_val = has_val or vr
        if rset:
            any_ref = True
            ref_leaves.update(active_map[k].simple_name for k in rset)
        if nt and fp != table_file_path:
            need_tbl_files.add(fp)
        if nb and fp != base.file_path:
            need_base_files.add(fp)

    return _LeafRefScan(
        unsafe_by_leaf=unsafe_all,
        has_runtime_arg_calls=has_rt,
        has_zero_arg_calls=has_za,
        has_non_call_value_refs=has_val,
        has_any_refs=any_ref,
        referenced_leaves=frozenset(ref_leaves),
        edits_by_file={k: tuple(v) for k, v in edits_by_file.items()},
        needs_table_import_files=frozenset(need_tbl_files),
        needs_base_import_files=frozenset(need_base_files),
    )


def _base_mro_attr_annotation_and_default(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    linearized_mro: Sequence[str],
    attr_name: str,
) -> tuple[str, str, ast.AnnAssign | None]:
    b_ann, b_def, cv_st = _base_attr_annotation_and_default(base.node, attr_name)
    if b_ann or b_def or cv_st is not None:
        return (b_ann, b_def, cv_st)
    index = snapshot.overlap_class_index
    for anc_sym in linearized_mro[1:]:
        if anc_sym not in index.classes_by_symbol:
            continue
        anc = OverlapClass.for_symbol(snapshot, anc_sym)
        a_ann, a_def, _ = _base_attr_annotation_and_default(anc.node, attr_name)
        if a_ann or a_def:
            return (a_ann, a_def, None)
    return ('', '', None)


def _extract_pure_mixin_layers(
    snapshot: CodemodSourceSnapshot,
    leaf: OverlapClass,
    base: OverlapClass,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
    extra_base_names: Sequence[str],
    *,
    allowed_subtree_interm_syms: frozenset[str] = frozenset(),
) -> tuple[dict[str, str], dict[str, str], dict[str, ast.expr], dict[str, _ConstantMethodDecl], tuple[str, ...]] | None:
    """Resolve leaf's extra pure-data / capability mixin bases (and pure subtree intermediates) in Python C3 MRO order."""
    if not extra_base_names:
        return ({}, {}, {}, {}, ())
    index = snapshot.overlap_class_index
    extra_syms: list[str] = []
    for rb in leaf.facts.resolved_base_symbols:
        if rb == base.symbol:
            continue
        if rb.rsplit('.', 1)[-1] in ('ABC', 'object'):
            continue
        if rb not in index.classes_by_symbol:
            return None
        extra_syms.append(rb)
    if len(extra_syms) != len(extra_base_names):
        return None

    # Walk each extra base's MRO (right-to-left so leftmost extra base wins on overlap, matching Python C3 MRO)
    merged_attrs: dict[str, str] = {}
    merged_types: dict[str, str] = {}
    merged_nodes: dict[str, ast.expr] = {}
    merged_cmeths: dict[str, _ConstantMethodDecl] = {}

    for esym in reversed(extra_syms):
        emro = [esym, *(a for a in index.ancestor_symbols(esym) if a in index.classes_by_symbol)]
        for asym in reversed(emro):
            if asym in base_mro_syms or asym.rsplit('.', 1)[-1] in (_DECLARED_FAMILY_NAMES | {'ABC', 'object'}):
                continue
            if base.symbol in index.ancestor_symbols(asym) and asym not in allowed_subtree_interm_syms:
                return None
            acls = OverlapClass.for_symbol(snapshot, asym)
            aparsed = parsed_by_path[acls.file_path]
            if _has_dataclass_decorator(acls.node):
                return None
            abody = _extract_class_body_attrs(acls.node, aparsed.source, lower_descriptor_properties=False)
            if abody.unsupported_reason:
                return None
            local_nodes: dict[str, ast.expr] = {}
            for aname in abody.attr_order:
                if aname not in abody.attr_values or (rn := abody.attr_nodes.get(aname)) is None or not _is_pure_spec_value_expr(rn):
                    return None
                sub_r = _substitute_intra_class_refs(rn, local_nodes)
                if sub_r is None:
                    return None
                rnode, rsrc = sub_r
                seg = abody.attr_values[aname]
                usrc = rsrc if rnode is not rn or '\n' in seg else seg
                if '\n' in usrc:
                    usrc = ast.unparse(rnode)
                if '\n' in usrc:
                    return None
                merged_attrs[aname] = usrc
                if (at := abody.attr_annotations.get(aname, '')):
                    merged_types[aname] = at
                merged_nodes[aname] = rnode
                local_nodes[aname] = rnode
            for mfn in abody.methods:
                cm = _extract_constant_method_decl(mfn, aparsed.source)
                if cm is None:
                    return None
                merged_cmeths[cm.name] = cm

    return (merged_attrs, merged_types, merged_nodes, merged_cmeths, tuple(extra_syms))


def _intermediate_has_only_subclass_base_refs(
    snapshot: CodemodSourceSnapshot,
    interm: OverlapClass,
    allowed_subclass_node_ids: frozenset[int],
) -> bool:
    """Return True iff `interm` is only referenced in the base lists of `allowed_subclass_node_ids` (and its own def/imports)."""
    iname = interm.facts.simple_name
    interm_id = id(interm.node)
    for pm in _snapshot_modules_by_token(snapshot).get(iname, ()):
        tree = pm.syntax_index.module
        found_outside = False

        def _visit(node: ast.AST) -> None:
            nonlocal found_outside
            if found_outside:
                return
            if id(node) == interm_id or isinstance(node, (ast.Import, ast.ImportFrom)):
                return
            if isinstance(node, ast.ClassDef) and id(node) in allowed_subclass_node_ids:
                for dec in node.decorator_list:
                    _visit(dec)
                for kw in node.keywords:
                    _visit(kw.value)
                for st in node.body:
                    _visit(st)
                return
            if isinstance(node, ast.Name) and node.id == iname:
                found_outside = True
                return
            visit_children(node, _visit)

        _visit(tree)
        if found_outside:
            return False
    return True


def _check_extra_base_capabilities(
    snapshot: CodemodSourceSnapshot,
    extra_base_names: frozenset[str],
    collapsed_leaf_file_ids: frozenset[int],
) -> tuple[bool, str | None]:
    """Return (needs_capabilities_field, unsafe_reason_or_none) for extra mixin bases on collapsed leaves."""
    if not extra_base_names:
        return (False, None)
    needs_caps = False
    by_tok = _snapshot_modules_by_token(snapshot)
    seen_mods: set[str] = set()
    for ename in sorted(extra_base_names):
        for pm in by_tok.get(ename, ()):
            if pm.file_path in seen_mods:
                continue
            seen_mods.add(pm.file_path)

            def _visit(node: ast.AST) -> str | None:
                nonlocal needs_caps
                if id(node) in collapsed_leaf_file_ids or isinstance(node, (ast.Import, ast.ImportFrom)):
                    return None
                if isinstance(node, ast.ClassDef) and node.name in extra_base_names:
                    return None
                match node:
                    case ast.Call(func=ast.Attribute(attr='members_with' | 'has_capability'), args=args):
                        if any((name_id(a) or '') in extra_base_names for a in args):
                            needs_caps = True
                    case ast.Call(func=ast.Name(id='isinstance' | 'issubclass'), args=[_, target_arg]):
                        target_names = {n.id for n in ast.walk(target_arg) if isinstance(n, ast.Name)}
                        hit = target_names & extra_base_names
                        if hit:
                            return f'`{pm.file_path}:{node.lineno}` uses direct `{name_id(node.func)}(..., {sorted(hit)[0]})` on a collapsed mixin base.'
                    case ast.Name(id=nid) if nid in extra_base_names:
                        needs_caps = True
                for ch in ast.iter_child_nodes(node):
                    if (err := _visit(ch)) is not None:
                        return err
                return None

            if (err := _visit(pm.syntax_index.module)) is not None:
                return (False, err)
    return (needs_caps, None)


def _render_concrete_base_const_fallback(
    base_fn: ast.FunctionDef,
    field_name: str,
    body_indent: str,
) -> tuple[str, ...] | None:
    """Promote base_fn (if @classmethod) and prepend `if self.<field_name> is not None: return self.<field_name>`."""
    fn_copy = copy.deepcopy(base_fn)
    is_cm = any(_decorator_leaf_name(d) == 'classmethod' for d in fn_copy.decorator_list)
    fn_copy.decorator_list = [d for d in fn_copy.decorator_list if _decorator_leaf_name(d) not in ('classmethod', 'override')]
    pos_args = [*fn_copy.args.posonlyargs, *fn_copy.args.args]
    if not pos_args:
        return None
    old_recv = pos_args[0].arg
    if is_cm and old_recv != 'self':
        if old_recv in _all_param_names(fn_copy.args) and 'self' in _all_param_names(fn_copy.args):
            return None
        if fn_copy.args.posonlyargs:
            fn_copy.args.posonlyargs[0].arg = 'self'
        else:
            fn_copy.args.args[0].arg = 'self'

        def _ren(node: ast.AST) -> ast.AST | None:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                return node
            if isinstance(node, ast.Name) and node.id == old_recv:
                return ast.copy_location(ast.Name(id='self', ctx=node.ctx), node)
            return None

        new_body: list[ast.stmt] = []
        for st in fn_copy.body:
            rw = rewrite_ast(st, _ren, preorder=True)
            if not isinstance(rw, ast.stmt):
                return None
            new_body.append(rw)
        fn_copy.body = new_body
    guard_stmt = ast.parse(f'if self.{field_name} is not None:\n    return self.{field_name}').body[0]
    insert_at = 1 if (fn_copy.body and isinstance(fn_copy.body[0], ast.Expr) and isinstance(fn_copy.body[0].value, ast.Constant) and isinstance(fn_copy.body[0].value.value, str)) else 0
    fn_copy.body.insert(insert_at, guard_stmt)
    ast.fix_missing_locations(fn_copy)
    return tuple(f'{body_indent}{ln}\n' for ln in ast.unparse(fn_copy).splitlines())


def _render_template_method_on_base(
    sample_fn: ast.FunctionDef,
    template_stmts: Sequence[ast.stmt],
    slots: Sequence[_SpecTemplateSlot],
    *,
    receiver_name: str,
    kind: str,
    body_indent: str,
    base_fallback_fn: ast.FunctionDef | None = None,
) -> tuple[str, ...] | None:
    """Substitute slot placeholders with `self.<field>` and render one parameterized method on Base."""
    placeholder_map = {s.placeholder_name: s.field_name for s in slots}

    def _subst(node: ast.AST) -> ast.AST | None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return node
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in placeholder_map:
                return ast.Attribute(value=ast.Name(id='self', ctx=ast.Load()), attr=placeholder_map[node.id], ctx=ast.Load())
            if kind == 'classmethod' and node.id == receiver_name:
                return ast.Name(id='self', ctx=ast.Load())
        return None

    body_stmts: list[ast.stmt] = []
    for st in template_stmts:
        rw = rewrite_ast(copy.deepcopy(st), _subst, preorder=True)
        if not isinstance(rw, ast.stmt):
            return None
        ast.fix_missing_locations(rw)
        body_stmts.append(rw)

    args_src = _normalized_instance_args_src(sample_fn, kind)
    ret_src = f' -> {ast.unparse(sample_fn.returns)}' if sample_fn.returns is not None else ''
    lines: list[str] = []
    if kind == 'property':
        lines.append(f'{body_indent}@property\n')
    lines.append(f'{body_indent}def {sample_fn.name}({args_src}){ret_src}:\n')
    if base_fallback_fn is not None and slots:
        # Partial override: if primary slot is None, run Base's original fallback body
        fb_copy = copy.deepcopy(base_fallback_fn)
        fb_pos = [*fb_copy.args.posonlyargs, *fb_copy.args.args]
        fb_recv = fb_pos[0].arg if fb_pos else 'self'
        fb_stmts = [
            st for idx, st in enumerate(fb_copy.body)
            if not (idx == 0 and isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str))
        ]
        lines.append(f'{body_indent}    if self.{slots[0].field_name} is None:\n')
        for fbs in fb_stmts:
            if fb_recv != 'self':
                rw_fb = rewrite_ast(fbs, lambda n: ast.Name(id='self', ctx=n.ctx) if isinstance(n, ast.Name) and n.id == fb_recv else None, preorder=True)
                if isinstance(rw_fb, ast.stmt):
                    fbs = rw_fb
            ast.fix_missing_locations(fbs)
            for fl in ast.unparse(fbs).splitlines():
                lines.append(f'{body_indent}        {fl}\n')
    for st in body_stmts:
        for sl in ast.unparse(st).splitlines():
            lines.append(f'{body_indent}    {sl}\n')
    return tuple(lines)


def plan_spec_table_collapse(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
    *,
    subclasses: Sequence[SourceRewriteTarget] = (),
    min_leaves: int = 2,
) -> SpecTablePlan:
    """Build and validate the single canonical SpecTablePlan IR for collapse-family-to-spec-table."""
    base = OverlapClass.require(snapshot, target)
    index = snapshot.overlap_class_index
    parsed_by_path: dict[str, ParsedModule] = {m.file_path: m for m in snapshot.parsed_modules}
    base_parsed = parsed_by_path[base.file_path]
    contract = _classify_family_contract(snapshot, base)

    all_desc_syms = sorted(
        (sym for sym in index.descendant_symbols(base.symbol) if sym != base.symbol and sym in index.classes_by_symbol),
        key=lambda s: (index.classes_by_symbol[s].file_path, index.classes_by_symbol[s].line),
    )
    # Identify pure-data intermediate subclasses inside `base`'s subtree whose only references are subclass base lists
    subtree_interm_syms: set[str] = set()
    desc_objs_by_sym: dict[str, OverlapClass] = {sym: OverlapClass.for_symbol(snapshot, sym) for sym in all_desc_syms}
    for sym, cobj in desc_objs_by_sym.items():
        ch_syms = [d for d in index.descendant_symbols(sym) if d in desc_objs_by_sym]
        if not ch_syms or _has_dataclass_decorator(cobj.node):
            continue
        cbody = _extract_class_body_attrs(cobj.node, parsed_by_path[cobj.file_path].source, lower_descriptor_properties=False)
        if cbody.unsupported_reason:
            continue
        if any(
            an not in cbody.attr_values or (rn := cbody.attr_nodes.get(an)) is None or not _is_pure_spec_value_expr(rn)
            for an in cbody.attr_order
        ):
            continue
        if any(_extract_constant_method_decl(mfn, parsed_by_path[cobj.file_path].source) is None for mfn in cbody.methods):
            continue
        sub_node_ids = frozenset(id(desc_objs_by_sym[d].node) for d in ch_syms)
        if _intermediate_has_only_subclass_base_refs(snapshot, cobj, sub_node_ids):
            subtree_interm_syms.add(sym)
    frozen_interm_syms = frozenset(subtree_interm_syms)

    if subclasses:
        leaf_objs = tuple(OverlapClass.require(snapshot, t) for t in subclasses)
        for leaf in leaf_objs:
            is_direct = base.symbol in leaf.facts.resolved_base_symbols
            is_via_interm = any(rb in frozen_interm_syms for rb in leaf.facts.resolved_base_symbols)
            NeedsInput.fail_if(
                not (is_direct or is_via_interm),
                f'`{leaf.qualname}` is not a direct or pure-intermediate subclass of `{base.qualname}`.',
                NeededInput.SOURCE_CHANGE,
            )
    else:
        leaf_objs = tuple(
            desc_objs_by_sym[sym]
            for sym in all_desc_syms
            if not index.descendant_symbols(sym)
            and (
                base.symbol in desc_objs_by_sym[sym].facts.resolved_base_symbols
                or any(rb in frozen_interm_syms for rb in desc_objs_by_sym[sym].facts.resolved_base_symbols)
            )
        )

    min_required = max(int(min_leaves), 2)
    NeedsInput.fail_if(
        len(leaf_objs) < min_required,
        f'`{base.qualname}` has only {len(leaf_objs)} direct leaf subclass(es); need >= {min_required} for a spec table.',
        NeededInput.PROOF,
    )

    base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
    base_bindings.collect_module(base_parsed.syntax_index.module)
    base_params = _dataclass_params_for_class(snapshot, base)
    base_dc_field_names = frozenset(p.name for p in base_params)
    base_is_dc = _has_dataclass_decorator(base.node) or bool(base_params)
    if contract.uses_declared_family and not contract.uses_value_family and base_is_dc and _class_has_dataclass_flag(base.node, 'slots'):
        raise NeedsInput(f'`{base.qualname}` is a `slots=True` DeclaredFamily base; cannot bind per-spec `declared_name` without `__dict__`.', NeededInput.PROOF)

    base_mro_syms = frozenset(contract.linearized_mro)
    base_mro_defaults: dict[str, str] = {}
    for anc_sym in contract.linearized_mro:
        if anc_sym not in index.classes_by_symbol:
            continue
        anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
        anc_body = _extract_class_body_attrs(anc_cls.node, parsed_by_path[anc_cls.file_path].source, lower_descriptor_properties=False)
        for aname, aval in anc_body.attr_values.items():
            base_mro_defaults.setdefault(aname, aval)

    specs: list[_SpecLeafRecord] = []
    for leaf in leaf_objs:
        if index.descendant_symbols(leaf.symbol):
            if subclasses:
                raise NeedsInput(f'`{leaf.qualname}` has subclasses and is not a leaf.', NeededInput.SOURCE_CHANGE)
            continue
        leaf_parsed = parsed_by_path[leaf.file_path]
        if (sref := _string_import_refusal_reason(snapshot, leaf_parsed.module_name, leaf.facts.simple_name)):
            if subclasses:
                raise NeedsInput(sref, NeededInput.SOURCE_CHANGE)
            continue
        leaf_base_match = base.facts.simple_name
        if base.symbol not in leaf.facts.resolved_base_symbols:
            interm_rb = next((rb for rb in leaf.facts.resolved_base_symbols if rb in frozen_interm_syms), None)
            if interm_rb is not None:
                leaf_base_match = desc_objs_by_sym[interm_rb].facts.simple_name
        parts = _extract_spec_leaf_parts(
            leaf.node,
            leaf_parsed.source,
            leaf_base_match,
            allow_declared_name=contract.uses_declared_family or contract.uses_value_family,
            base_dc_field_names=base_dc_field_names,
            allow_extra_bases=True,
            allow_template_methods=True,
        )
        if parts is None:
            if subclasses:
                raise NeedsInput(f'`{leaf.qualname}` is not a pure data/constant-return/template leaf of `{base.qualname}`.', NeededInput.PROOF)
            continue
        leaf_attrs, leaf_attr_types, leaf_attr_nodes, leaf_const_methods, dc_overrides, raw_methods, extra_bases, body = parts
        effective_extra_bases = extra_bases if leaf_base_match == base.facts.simple_name else (leaf_base_match, *extra_bases)
        mixin_res = _extract_pure_mixin_layers(
            snapshot,
            leaf,
            base,
            base_mro_syms,
            parsed_by_path,
            effective_extra_bases,
            allowed_subtree_interm_syms=frozen_interm_syms,
        )
        if mixin_res is None:
            if subclasses:
                raise NeedsInput(f'`{leaf.qualname}` inherits non-pure mixin base(s) {effective_extra_bases}; cannot fold into `{base.qualname}` spec table.', NeededInput.PROOF)
            continue
        m_attrs, m_types, m_nodes, m_cmeths, extra_syms = mixin_res
        non_interm_extra_names = tuple(eb for eb in effective_extra_bases if eb not in {desc_objs_by_sym[s].facts.simple_name for s in frozen_interm_syms})
        non_interm_extra_syms = tuple(es for es in extra_syms if es not in frozen_interm_syms)
        attrs: dict[str, str] = {}
        attr_types: dict[str, str] = {}
        attr_nodes: dict[str, ast.expr] = {}
        for aname, aval in m_attrs.items():
            if aname not in leaf_attrs and base_mro_defaults.get(aname) == aval:
                continue
            attrs[aname] = aval
            if aname in m_types:
                attr_types[aname] = m_types[aname]
            if aname in m_nodes:
                attr_nodes[aname] = m_nodes[aname]
        attrs.update(leaf_attrs)
        attr_types.update(leaf_attr_types)
        attr_nodes.update(leaf_attr_nodes)
        const_methods = dict(m_cmeths)
        const_methods.update(leaf_const_methods)
        decl_name = _extract_declared_name(leaf.node, leaf.facts.simple_name, contract.affix, body) if (contract.uses_declared_family or contract.uses_value_family) else ''  # type: ignore[arg-type]
        specs.append(_SpecLeafRecord(
            cls_obj=leaf,
            module_name=leaf_parsed.module_name,
            declared_name=decl_name,
            class_attrs=attrs,
            class_attr_types=attr_types,
            class_attr_nodes=attr_nodes,
            const_methods=const_methods,
            dc_default_overrides=dc_overrides,
            raw_methods=raw_methods,
            extra_base_names=non_interm_extra_names,
            extra_base_symbols=non_interm_extra_syms,
        ))

    NeedsInput.fail_if(
        len(specs) < min_required,
        f'`{base.qualname}` has only {len(specs)} eligible leaf subclass(es); need >= {min_required} for a spec table.',
        NeededInput.PROOF,
    )

    leaf_files = {sp.cls_obj.file_path for sp in specs}
    table_file_path = next(iter(leaf_files)) if len(leaf_files) == 1 else base.file_path
    table_parsed = parsed_by_path[table_file_path]
    table_bindings = _bindings_for_parsed_module(table_parsed, table_parsed.module_name, table_file_path)
    table_bindings.collect_module(table_parsed.syntax_index.module)

    # For cross-file collapses into base.file_path, lift safe absolute imports from leaf modules when needed
    table_extra_imports_list: list[str] = []
    if len(leaf_files) > 1:
        def _leaf_import_map(pm: ParsedModule) -> dict[str, tuple[str, str]]:
            out: dict[str, tuple[str, str]] = {}
            for st in pm.syntax_index.module.body:
                if isinstance(st, ast.ImportFrom) and st.level == 0 and st.module:
                    for al in st.names:
                        if al.name == '*':
                            continue
                        bound = al.asname or al.name
                        line = f'from {st.module} import {al.name} as {al.asname}' if al.asname else f'from {st.module} import {al.name}'
                        out[bound] = (st.module, line)
                elif isinstance(st, ast.Import):
                    for al in st.names:
                        bound = al.asname or al.name.split('.', 1)[0]
                        line = f'import {al.name} as {al.asname}' if al.asname else f'import {al.name}'
                        out[bound] = (al.name, line)
            return out

        def _missing_names_in_expr(node: ast.expr) -> set[str]:
            miss: set[str] = set()
            for sub in ast.walk(node):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    if sub.id not in _IMPLICIT_BUILTINS and sub.id not in table_bindings.all_bound and sub.id != base.facts.simple_name:
                        miss.add(sub.id)
            return miss

        imp_cache: dict[str, dict[str, tuple[str, str]]] = {}
        lifted_lines_by_name: dict[str, str] = {}
        filtered_specs: list[_SpecLeafRecord] = []
        for sp in specs:
            if sp.cls_obj.file_path == table_file_path:
                filtered_specs.append(sp)
                continue
            if sp.raw_methods:
                if subclasses:
                    raise NeedsInput(f'Cross-file leaf `{sp.cls_obj.qualname}` defines template methods outside `{table_file_path}`.', NeededInput.SOURCE_CHANGE)
                continue
            missing: set[str] = set()
            for n in sp.class_attr_nodes.values():
                missing.update(_missing_names_in_expr(n))
            for cm in sp.const_methods.values():
                missing.update(_missing_names_in_expr(cm.value_node))
            for eb in sp.extra_base_names:
                if eb not in table_bindings.all_bound and eb != base.facts.simple_name:
                    missing.add(eb)
            if not missing:
                filtered_specs.append(sp)
                continue
            lpm = parsed_by_path[sp.cls_obj.file_path]
            lmap = imp_cache.setdefault(sp.cls_obj.file_path, _leaf_import_map(lpm))
            can_lift = True
            new_lifts: dict[str, str] = {}
            for mn in sorted(missing):
                entry = lmap.get(mn)
                if entry is None:
                    can_lift = False
                    break
                src_mod, imp_line = entry
                if src_mod == table_parsed.module_name or src_mod == lpm.module_name or src_mod.startswith(f'{lpm.module_name}.'):
                    can_lift = False
                    break
                prev = lifted_lines_by_name.get(mn)
                if prev is not None and prev != imp_line:
                    can_lift = False
                    break
                new_lifts[mn] = imp_line
            if can_lift:
                lifted_lines_by_name.update(new_lifts)
                filtered_specs.append(sp)
            elif subclasses:
                raise NeedsInput(f'Cross-file leaf `{sp.cls_obj.qualname}` references symbols not imported in `{table_file_path}`.', NeededInput.SOURCE_CHANGE)
        specs = filtered_specs
        table_extra_imports_list = sorted(set(lifted_lines_by_name.values()))
        NeedsInput.fail_if(
            len(specs) < min_required,
            f'`{base.qualname}` has only {len(specs)} cross-file-bindable leaf subclass(es); need >= {min_required}.',
            NeededInput.PROOF,
        )

    # Anti-unify non-constant sibling methods across specs (pure spec-value slots only, zero lambdas/hooks).
    # When auto-discovering (not subclasses), cluster by AST skeleton so mixed-implementation families
    # still collapse their maximal anti-unifiable template sub-family cleanly.
    used_slot_fields: set[str] = set(base_dc_field_names) | set(base_mro_defaults) | {an for sp in specs for an in sp.class_attrs}
    if not subclasses and any(sp.raw_methods for sp in specs):
        skel_buckets: dict[tuple[tuple[str, str], ...], list[_SpecLeafRecord]] = defaultdict(list)
        for sp in specs:
            skey = tuple(sorted((mn, _method_skeleton_key(fn)) for mn, fn in sp.raw_methods.items()))
            skel_buckets[skey].append(sp)
        if len(skel_buckets) > 1:
            # Prefer pure-data bucket () merged with the largest anti-unifiable template bucket if compatible, else largest bucket
            pure_bucket = skel_buckets.get((), [])
            best_tmpl_bucket: list[_SpecLeafRecord] = []
            for skey, bkt in sorted(skel_buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
                if not skey or len(bkt) < min_required:
                    continue
                tmp_used = set(used_slot_fields)
                if all(anti_unify_leaf_method_group([sp.raw_methods[mn] for sp in bkt], used_field_names=tmp_used, max_slots=4) is not None for mn, _ in skey):
                    best_tmpl_bucket = bkt
                    break
            if len(best_tmpl_bucket) >= max(len(pure_bucket), min_required):
                specs = best_tmpl_bucket
            elif len(pure_bucket) >= min_required:
                specs = pure_bucket

    raw_method_names_all: list[str] = []
    for sp in specs:
        for mn in sp.raw_methods:
            if mn not in raw_method_names_all:
                raw_method_names_all.append(mn)
    template_method_groups: dict[str, tuple[ast.FunctionDef, tuple[ast.stmt, ...], tuple[_SpecTemplateSlot, ...], str, str, dict[int, int]]] = {}
    for mname in raw_method_names_all:
        def_pairs = [(idx, sp.raw_methods[mname]) for idx, sp in enumerate(specs) if mname in sp.raw_methods]
        au = anti_unify_leaf_method_group([fn for _, fn in def_pairs], used_field_names=used_slot_fields, max_slots=4)
        if au is None:
            if subclasses:
                raise NeedsInput(f'Sibling `{mname}` overrides on `{base.qualname}` cannot be anti-unified into pure spec-table slots.', NeededInput.PROOF)
            # Filter out leaves defining this un-unifiable method if enough clean leaves remain
            bad_idxs = {idx for idx, _ in def_pairs}
            remaining = [sp for idx, sp in enumerate(specs) if idx not in bad_idxs]
            NeedsInput.fail_if(
                len(remaining) < min_required,
                f'Sibling `{mname}` overrides on `{base.qualname}` cannot be anti-unified into pure spec-table slots.',
                NeededInput.PROOF,
            )
            specs = remaining
            continue
        tmpl_stmts, slots, recv_name, kind = au
        # Ensure template body only references globals bound in base_parsed when lifted onto base
        sample_fn = def_pairs[0][1]
        if specs[def_pairs[0][0]].cls_obj.file_path != base.file_path:
            tmpl_local = _all_param_names(sample_fn.args) | names_stored_in(tmpl_stmts) | {s.placeholder_name for s in slots}
            unbound = [
                n.id for st in tmpl_stmts for n in ast.walk(st)
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                and n.id not in tmpl_local and n.id not in _IMPLICIT_BUILTINS
                and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name
            ]
            if unbound:
                raise NeedsInput(f'Anti-unified `{mname}` references `{unbound[0]}` not bound in `{base.file_path}`.', NeededInput.SOURCE_CHANGE)
        leaf_pos_map = {leaf_idx: slot_idx for slot_idx, (leaf_idx, _) in enumerate(def_pairs)}
        template_method_groups[mname] = (sample_fn, tmpl_stmts, slots, recv_name, kind, leaf_pos_map)

    all_extra_base_names = frozenset(eb for sp in specs for eb in sp.extra_base_names)
    collapsed_leaf_node_ids = frozenset(id(sp.cls_obj.node) for sp in specs)
    needs_capabilities_field, cap_unsafe_reason = _check_extra_base_capabilities(snapshot, all_extra_base_names, collapsed_leaf_node_ids)
    if cap_unsafe_reason is not None:
        raise NeedsInput(cap_unsafe_reason, NeededInput.PROOF)

    attr_order: list[str] = []
    attr_types_merged: dict[str, str] = {}
    const_method_order: list[str] = []
    const_method_meta: dict[str, _ConstantMethodDecl] = {}
    for sp in specs:
        for aname in sp.class_attrs:
            if aname not in attr_order:
                attr_order.append(aname)
            if aname not in attr_types_merged and aname in sp.class_attr_types:
                attr_types_merged[aname] = sp.class_attr_types[aname]
        for mname, decl in sp.const_methods.items():
            if mname not in const_method_order:
                const_method_order.append(mname)
                const_method_meta[mname] = decl
            elif const_method_meta[mname].kind != decl.kind:
                raise NeedsInput(f'Conflicting method kinds for `{mname}` across `{base.qualname}` leaves.', NeededInput.PROOF)

    base_fn_by_name: dict[str, ast.FunctionDef] = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
    for mname, bfn in base_fn_by_name.items():
        if _fn_is_abstract(bfn) and mname not in const_method_meta and mname not in template_method_groups:
            raise NeedsInput(f'`{base.qualname}.{mname}` is abstract and not satisfied by constant-return or anti-unified leaf overrides.', NeededInput.PROOF)

    collapsed_syms = frozenset(sp.cls_obj.symbol for sp in specs)
    deleted_interm_list: list[OverlapClass] = []
    for isym in sorted(frozen_interm_syms, key=lambda s: (desc_objs_by_sym[s].file_path, desc_objs_by_sym[s].node.lineno)):
        idescs = [d for d in index.descendant_symbols(isym) if d in desc_objs_by_sym]
        if idescs and all(d in collapsed_syms or d in frozen_interm_syms for d in idescs):
            deleted_interm_list.append(desc_objs_by_sym[isym])
    deleted_interm_syms = frozenset(c.symbol for c in deleted_interm_list)
    collapsed_and_interm_syms = collapsed_syms | deleted_interm_syms
    is_full_collapse = all(sym in collapsed_and_interm_syms for sym in index.descendant_symbols(base.symbol))

    init_subclass_hooks = plan_init_subclass_spec_hooks(
        snapshot,
        base,
        contract.linearized_mro,
        frozenset(attr_order) | frozenset(base_mro_defaults),
        has_declared_name=contract.uses_declared_family,
    )
    super_ancestor_hooks = plan_super_ancestor_dual_edits(snapshot, base, contract.linearized_mro, init_subclass_hooks)
    all_ancestor_hooks = (*init_subclass_hooks, *super_ancestor_hooks)
    hook_called_methods = frozenset(m for hp in all_ancestor_hooks for m in hp.called_method_names)
    hook_promoted_methods = frozenset(ed.method_name for hp in all_ancestor_hooks for ed in hp.ancestor_dual_edits)
    safe_super_methods = safe_super_methods_for_mro(snapshot, base, contract.linearized_mro, all_ancestor_hooks)
    cm_attr_names = (
        frozenset(attr_order)
        | frozenset(base_mro_defaults)
        | hook_called_methods
        | hook_promoted_methods
        | ({'declared_name'} if (contract.uses_declared_family and not contract.uses_value_family) else frozenset())
    )
    promoted_classmethods: tuple[SpecTablePromotedClassmethodPlan, ...] = ()
    if not contract.uses_value_family:
        promoted_classmethods = _plan_promoted_classmethods(
            snapshot,
            base,
            cm_attr_names,
            const_method_names=frozenset(const_method_order) | frozenset(template_method_groups),
            is_full_collapse=is_full_collapse,
            has_declared_name=contract.uses_declared_family,
            safe_super_methods=safe_super_methods,
        )

    detach_df = _can_detach_declared_family(snapshot, base, contract, is_full_collapse=is_full_collapse)
    prelim_detached_apis: frozenset[str] = (
        _detached_df_required_apis(snapshot, base, has_leaf_refs=False) if detach_df else frozenset()
    )

    if contract.uses_autoregister:
        NeedsInput.fail_if(not contract.autoregister_key, f'`{base.qualname}` uses `AutoRegisterMeta` without a literal `__registry_key__`.', NeededInput.PROOF)
        NeedsInput.fail_if(contract.autoregister_root is None, f'Cannot locate `AutoRegisterMeta` root for `{base.qualname}`.', NeededInput.PROOF)
        NeedsInput.fail_if(
            any(contract.autoregister_key not in sp.class_attrs for sp in specs),
            f'Not every `{base.qualname}` leaf defines registry key `{contract.autoregister_key}`.',
            NeededInput.PROOF,
        )
        if (ureason := _registry_usage_unsafe_reason(snapshot, contract.root_name, '__registry__', allow_call_on_member=False)) is not None:
            raise NeedsInput(ureason, NeededInput.PROOF)
    elif contract.uses_declared_family and not contract.uses_value_family and not detach_df:
        NeedsInput.fail_if(
            contract.declared_family_root is None,
            f'`{base.qualname}` has no normal-class `DeclaredFamily` root in the scanned repository.',
            NeededInput.PROOF,
        )
        assert contract.declared_family_root is not None
        if any(_class_body_has_binding(contract.declared_family_root.node, api) for api in ('members_with', 'member_named')) and not _class_body_has_binding(contract.declared_family_root.node, 'register_specs'):
            raise NeedsInput(f'`{contract.declared_family_root.qualname}` already overrides `members_with`/`member_named` without `register_specs`.', NeededInput.PROOF)
        if (ureason := _registry_usage_unsafe_reason(snapshot, contract.root_name, 'members_with', allow_call_on_member=True)) is not None:
            raise NeedsInput(ureason, NeededInput.PROOF)

    def _build_leaf_plans(include_declared_name: bool) -> list[SpecTableLeafPlan]:
        built: list[SpecTableLeafPlan] = []
        used_keys: set[str] = set()
        for sp_idx, sp in enumerate(specs):
            key = _spec_key_for_leaf(sp, base.facts.simple_name, contract.autoregister_key if contract.uses_autoregister else '')
            NeedsInput.fail_if(key in used_keys, f'Duplicate spec key `{key}` among `{base.qualname}` leaves.', NeededInput.PROOF)
            used_keys.add(key)
            kvs: list[tuple[str, str]] = []
            consts: dict[str, str] = {}
            if include_declared_name:
                kvs.append(('declared_name', repr(sp.declared_name)))
                consts['declared_name'] = repr(sp.declared_name)
            if needs_capabilities_field and sp.extra_base_names:
                cap_tuple = f"({', '.join(sp.extra_base_names)},)" if len(sp.extra_base_names) == 1 else f"({', '.join(sp.extra_base_names)})"
                kvs.append(('capabilities', cap_tuple))
            for fname, fval in sp.dc_default_overrides.items():
                kvs.append((fname, fval))
                consts[fname] = fval
            for aname in attr_order:
                if aname in sp.class_attrs:
                    aval = sp.class_attrs[aname]
                    if aname != contract.autoregister_key and base_mro_defaults.get(aname) == aval:
                        consts[aname] = aval
                        continue
                    kvs.append((aname, aval))
                    consts[aname] = aval
            for mname in const_method_order:
                if mname in sp.const_methods:
                    kvs.append((_const_field_name(mname), sp.const_methods[mname].return_expr_src))
            for mname, (_, _, slots, _, _, leaf_pos_map) in template_method_groups.items():
                if sp_idx in leaf_pos_map:
                    slot_idx = leaf_pos_map[sp_idx]
                    for slot in slots:
                        kvs.append((slot.field_name, slot.expr_srcs[slot_idx]))
            built.append(SpecTableLeafPlan(leaf=sp, spec_key=key, ctor_kwargs=tuple(kvs), const_attrs=consts))
        return built

    leaf_plans = _build_leaf_plans(
        include_declared_name=contract.uses_value_family or (detach_df and 'declared_name' in prelim_detached_apis),
    )

    table_name = f'_{_upper_snake(base.facts.simple_name)}_SPECS' if base.facts.simple_name.startswith('_') else f'{_upper_snake(base.facts.simple_name)}_SPECS'
    detached_df_apis: frozenset[str] = frozenset()
    if contract.uses_value_family:
        mode: _SpecTableMode = _ValueFamilySpecMode(base_name=base.facts.simple_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, mode, direct_construct=False)
    elif contract.uses_autoregister:
        mode = _AutoRegisterSpecMode(base_name=base.facts.simple_name, root_name=contract.root_name, registry_key_attr=contract.autoregister_key, table_name=table_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, mode, direct_construct=False)
    elif detach_df:
        mode = _DetachedDeclaredFamilySpecMode(base_name=base.facts.simple_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, mode, direct_construct=False)
        detached_df_apis = _detached_df_required_apis(snapshot, base, has_leaf_refs=ref_scan.has_any_refs)
        if ('declared_name' in detached_df_apis) != ('declared_name' in prelim_detached_apis):
            leaf_plans = _build_leaf_plans(include_declared_name='declared_name' in detached_df_apis)
    elif contract.uses_declared_family:
        mode = _DeclaredFamilySpecMode.select_for_base(
            base,
            contract.root_name,
            contract.declared_family_root,
            has_unique_keys=len({lp.spec_key for lp in leaf_plans}) == len(leaf_plans),
        )
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, mode, direct_construct=False)
    else:
        dict_mode = _DictTableSpecMode(base_name=base.facts.simple_name, table_name=table_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, dict_mode, direct_construct=False)
        if ref_scan.has_runtime_arg_calls:
            mode = _DirectConstructSpecMode(base_name=base.facts.simple_name)
            ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, leaf_plans, mode, direct_construct=True)
        else:
            NeedsInput.fail_if(
                not ref_scan.has_any_refs,
                f'Non-registering `{base.qualname}` leaves have zero references; delete dead classes instead of building an unused spec table.',
                NeededInput.SOURCE_CHANGE,
            )
            mode = dict_mode

    if ref_scan.unsafe_by_leaf:
        first_leaf, first_reason = next(iter(ref_scan.unsafe_by_leaf.items()))
        raise NeedsInput(f'Cannot collapse `{first_leaf}` into `{base.qualname}` spec table: {first_reason}', NeededInput.PROOF)

    # Rewrite intra-table references from later leaves to earlier collapsed siblings (e.g. `dominates = KlAnchorLossTerm`).
    leaf_name_to_idx_key: dict[str, tuple[int, str]] = {lp.leaf.simple_name: (i, lp.spec_key) for i, lp in enumerate(leaf_plans)}
    sibling_ref_fields: set[str] = set()
    table_batch_breaks: set[int] = set()
    rewritten_leaf_plans: list[SpecTableLeafPlan] = []
    batch_start_idx = 0
    for i, lp in enumerate(leaf_plans):
        new_kvs: list[tuple[str, str]] = []
        new_consts = dict(lp.const_attrs)
        needs_new_batch = False
        for k, v in lp.ctor_kwargs:
            try:
                v_tree = ast.parse(v, mode='eval')
            except SyntaxError:
                new_kvs.append((k, v))
                continue
            ref_hits = [
                n.id for n in ast.walk(v_tree)
                if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id in leaf_name_to_idx_key
            ]
            if not ref_hits:
                new_kvs.append((k, v))
                continue
            for nm in ref_hits:
                ref_i, _ = leaf_name_to_idx_key[nm]
                if ref_i >= i:
                    raise NeedsInput(f'`{lp.leaf.cls_obj.qualname}.{k}` forward-references collapsed sibling `{nm}`.', NeededInput.PROOF)
                if ref_i >= batch_start_idx:
                    needs_new_batch = True
            def _rw_sib(node: ast.AST) -> ast.AST | None:
                if isinstance(node, ast.Name) and is_load_context(node.ctx) and node.id in leaf_name_to_idx_key:
                    _, rk = leaf_name_to_idx_key[node.id]
                    return ast.parse(mode.lookup_expr(rk), mode='eval').body
                return None
            rw_v = rewrite_ast(v_tree.body, _rw_sib, preorder=True)
            v_str = ast.unparse(rw_v) if isinstance(rw_v, ast.expr) else v
            new_kvs.append((k, v_str))
            if k in new_consts:
                new_consts[k] = v_str
            sibling_ref_fields.add(k)
        if needs_new_batch:
            table_batch_breaks.add(i)
            batch_start_idx = i
        rewritten_leaf_plans.append(SpecTableLeafPlan(leaf=lp.leaf, spec_key=lp.spec_key, ctor_kwargs=tuple(new_kvs), const_attrs=new_consts))
    leaf_plans = rewritten_leaf_plans
    if sibling_ref_fields and detach_df and 'member_named' not in detached_df_apis:
        detached_df_apis = detached_df_apis | {'member_named'}

    slots_delete_spans: list[tuple[int, int]] = []
    if attr_order or const_method_order or detach_df:
        for st in base.node.body:
            if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__slots__' for t in st.targets):
                if isinstance(st.value, (ast.Tuple, ast.List)) and not st.value.elts:
                    slots_delete_spans.append((st.lineno, st.end_lineno or st.lineno))
                else:
                    raise NeedsInput(f'`{base.qualname}` declares non-empty `__slots__`; cannot add spec fields.', NeededInput.PROOF)

    base_indent = ' ' * base.node.col_offset
    body_indent = base_indent + '    '
    needs_dc = not base_is_dc
    dc_dec_line = f'{base_indent}@dataclass(frozen=True, kw_only=True)\n'
    if needs_dc:
        rel_frozen = False
        rel_mutable = False
        for rsym in (*contract.linearized_mro[1:], *(ds for ds in index.descendant_symbols(base.symbol) if ds not in collapsed_syms)):
            if rsym not in index.classes_by_symbol:
                continue
            rc = OverlapClass.for_symbol(snapshot, rsym)
            if _has_dataclass_decorator(rc.node):
                if _class_has_dataclass_flag(rc.node, 'frozen'):
                    rel_frozen = True
                else:
                    rel_mutable = True
        if rel_frozen and rel_mutable:
            raise NeedsInput(f'`{base.qualname}` has both frozen and mutable `@dataclass` relatives.', NeededInput.PROOF)
        if rel_mutable:
            dc_dec_line = f'{base_indent}@dataclass(kw_only=True)\n'

    def _safe_ann(raw: str) -> str:
        if not raw:
            return 'object'
        try:
            tree_a = ast.parse(raw, mode='eval')
        except SyntaxError:
            return 'object'
        for n in ast.walk(tree_a):
            if isinstance(n, ast.Name) and n.id not in _IMPLICIT_BUILTINS and n.id not in base_bindings.all_bound and n.id != base.facts.simple_name:
                return 'object'
        return raw

    needs_field_imp = False

    def _field_default_rhs(def_src: str, def_node: ast.expr | None) -> str:
        nonlocal needs_field_imp
        if isinstance(def_node, ast.Dict) and not def_node.keys:
            needs_field_imp = True
            return 'field(default_factory=dict)'
        if isinstance(def_node, ast.List) and not def_node.elts:
            needs_field_imp = True
            return 'field(default_factory=list)'
        if isinstance(def_node, ast.Call) and name_id(def_node.func) in ('dict', 'list', 'set') and not def_node.args and not def_node.keywords:
            needs_field_imp = True
            return f'field(default_factory={name_id(def_node.func)})'
        return def_src

    existing_param_names = frozenset(p.name for p in base_params)
    base_classvar_nodes: dict[str, ast.AnnAssign] = {
        st.target.id: st
        for st in base.node.body
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and _annotation_is_classvar_or_initvar(st.annotation)
    }
    base_plain_ann_nodes: dict[str, ast.AnnAssign] = {
        st.target.id: st
        for st in base.node.body
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and not _annotation_is_classvar_or_initvar(st.annotation)
    }
    can_omit_default_in_place = needs_dc or _class_has_dataclass_flag(base.node, 'kw_only') or not any(p.has_default for p in base_params)

    field_plans: list[SpecTableFieldPlan] = []
    if detach_df and 'declared_name' in detached_df_apis and 'declared_name' not in existing_param_names and 'declared_name' not in base_plain_ann_nodes and 'declared_name' not in base_classvar_nodes:
        field_plans.append(SpecTableFieldPlan(
            name='declared_name',
            annotation='str',
            default_rhs="''",
            is_registry_key=True,
            replace_line_span=None,
            delete_assign_spans=(),
        ))
    if needs_capabilities_field and 'capabilities' not in existing_param_names and 'capabilities' not in base_plain_ann_nodes and 'capabilities' not in base_classvar_nodes:
        field_plans.append(SpecTableFieldPlan(
            name='capabilities',
            annotation='tuple[type, ...]',
            default_rhs='()',
            is_registry_key=False,
            replace_line_span=None,
            delete_assign_spans=(),
        ))

    for aname in attr_order:
        if aname in existing_param_names and aname not in base_classvar_nodes:
            continue
        if aname == 'declared_name' and contract.uses_declared_family and not contract.uses_value_family:
            if any(fp.name == 'declared_name' for fp in field_plans):
                continue
            field_plans.append(SpecTableFieldPlan(
                name='declared_name',
                annotation='str',
                default_rhs="''",
                is_registry_key=False,
                replace_line_span=None,
                delete_assign_spans=(),
            ))
            continue
        b_ann, b_def, cv_st = _base_mro_attr_annotation_and_default(snapshot, base, contract.linearized_mro, aname)
        ann = 'object' if aname in sibling_ref_fields else _safe_ann(b_ann or attr_types_merged.get(aname, ''))
        is_reg_key = contract.uses_autoregister and aname == contract.autoregister_key
        all_leaves_supply = all(aname in sp.class_attrs for sp in specs) and is_full_collapse

        if aname in base_plain_ann_nodes:
            plain_st = base_plain_ann_nodes[aname]
            if plain_st.value is not None:
                default_rhs = _field_default_rhs(b_def, plain_st.value)
                if not is_reg_key and default_rhs == b_def:
                    continue
                if is_reg_key:
                    default_rhs = ''
                field_plans.append(SpecTableFieldPlan(
                    name=aname,
                    annotation=ann,
                    default_rhs=default_rhs,
                    is_registry_key=is_reg_key,
                    replace_line_span=(plain_st.lineno, plain_st.end_lineno or plain_st.lineno),
                    delete_assign_spans=(),
                ))
            elif (is_reg_key or all_leaves_supply) and can_omit_default_in_place:
                continue
            else:
                opt_ann = f'{ann} | None' if 'None' not in ann else ann
                field_plans.append(SpecTableFieldPlan(
                    name=aname,
                    annotation=opt_ann,
                    default_rhs='None',
                    is_registry_key=False,
                    replace_line_span=(plain_st.lineno, plain_st.end_lineno or plain_st.lineno),
                    delete_assign_spans=(),
                ))
            continue

        del_assigns: list[tuple[int, int]] = []
        if is_reg_key:
            default_rhs = ''
        elif b_def:
            def_node = next(
                (
                    st.value for st in base.node.body
                    if (isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == aname)
                    or (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname)
                ),
                None,
            )
            default_rhs = _field_default_rhs(b_def, def_node)
            for st in base.node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname:
                    del_assigns.append((st.lineno, st.end_lineno or st.lineno))
        elif all_leaves_supply and (can_omit_default_in_place or cv_st is None):
            default_rhs = ''
        else:
            ann = f'{ann} | None' if 'None' not in ann else ann
            default_rhs = 'None'
        replace_span = (cv_st.lineno, cv_st.end_lineno or cv_st.lineno) if cv_st is not None else None
        field_plans.append(SpecTableFieldPlan(
            name=aname,
            annotation=ann,
            default_rhs=default_rhs,
            is_registry_key=is_reg_key,
            replace_line_span=replace_span,
            delete_assign_spans=tuple(del_assigns),
        ))

    const_method_plans: list[SpecTableConstMethodPlan] = []
    for mname in const_method_order:
        meta = const_method_meta[mname]
        fname = _const_field_name(mname)
        ret_ann_clean = _safe_ann(meta.return_type_src) if meta.return_type_src else 'object'
        ret_sig = f' -> {ret_ann_clean}' if meta.return_type_src else ''
        base_fn = base_fn_by_name.get(mname)
        base_def_decl = _extract_constant_method_decl(base_fn, base_parsed.source) if (base_fn is not None and not _fn_is_abstract(base_fn)) else None
        base_has_concrete_non_const = base_fn is not None and not _fn_is_abstract(base_fn) and base_def_decl is None
        if base_has_concrete_non_const and base_fn is not None:
            fline = f'{body_indent}{fname}: {ret_ann_clean} | None = None\n'
            fb_lines = _render_concrete_base_const_fallback(base_fn, fname, body_indent)
            NeedsInput.fail_if(fb_lines is None, f'Cannot generate spec-field guard on concrete `{base.qualname}.{mname}`.', NeededInput.PROOF)
            assert fb_lines is not None
            mlines = fb_lines
        else:
            if base_def_decl is not None:
                fline = f'{body_indent}{fname}: {ret_ann_clean} = {base_def_decl.return_expr_src}\n'
            elif all(mname in lp.leaf.const_methods for lp in leaf_plans) and is_full_collapse:
                fline = f'{body_indent}{fname}: {ret_ann_clean}\n'
            else:
                fline = f'{body_indent}{fname}: {ret_ann_clean} | None = None\n'
            if meta.kind == 'property' and not meta.has_extra_params:
                mlines = (
                    f'{body_indent}@property\n',
                    f'{body_indent}def {mname}(self){ret_sig}: return self.{fname}\n',
                )
            else:
                mlines = (f'{body_indent}def {mname}({meta.args_src}){ret_sig}: return self.{fname}\n',)
        replace_base_span = (base_fn.decorator_list[0].lineno if base_fn.decorator_list else base_fn.lineno, base_fn.end_lineno or base_fn.lineno) if base_fn is not None else None
        const_method_plans.append(SpecTableConstMethodPlan(
            name=mname,
            kind=meta.kind,
            field_name=fname,
            field_line=fline,
            method_lines=mlines,
            replace_base_span=replace_base_span,
        ))

    template_method_plans: list[SpecTableTemplateMethodPlan] = []
    for mname, (sample_fn, tmpl_stmts, slots, recv_name, kind, leaf_pos_map) in template_method_groups.items():
        base_fn = base_fn_by_name.get(mname)
        all_cover = len(leaf_pos_map) == len(specs) and is_full_collapse
        base_fallback = base_fn if (base_fn is not None and not _fn_is_abstract(base_fn) and not all_cover) else None
        slot_flines: list[str] = []
        for slot in slots:
            s_ann = _safe_ann(slot.inferred_type)
            if all_cover:
                slot_flines.append(f'{body_indent}{slot.field_name}: {s_ann}\n')
            else:
                opt_ann = f'{s_ann} | None' if 'None' not in s_ann else s_ann
                slot_flines.append(f'{body_indent}{slot.field_name}: {opt_ann} = None\n')
        t_mlines = _render_template_method_on_base(
            sample_fn,
            tmpl_stmts,
            slots,
            receiver_name=recv_name,
            kind=kind,
            body_indent=body_indent,
            base_fallback_fn=base_fallback,
        )
        NeedsInput.fail_if(t_mlines is None, f'Cannot render anti-unified template method `{base.qualname}.{mname}`.', NeededInput.PROOF)
        assert t_mlines is not None
        replace_base_span = (base_fn.decorator_list[0].lineno if base_fn.decorator_list else base_fn.lineno, base_fn.end_lineno or base_fn.lineno) if base_fn is not None else None
        template_method_plans.append(SpecTableTemplateMethodPlan(
            name=mname,
            kind=kind,
            slot_field_lines=tuple(slot_flines),
            method_lines=t_mlines,
            replace_base_span=replace_base_span,
        ))

    emit_df_helpers = (
        contract.uses_declared_family
        and not contract.uses_value_family
        and not detach_df
        and contract.declared_family_root is not None
        and not _class_body_has_binding(contract.declared_family_root.node, 'register_specs')
    )
    df_root_apis: frozenset[str] = (
        _df_root_required_apis(
            snapshot,
            contract.declared_family_root,
            base,
            has_zero_arg_calls=ref_scan.has_zero_arg_calls,
            has_leaf_refs=(not mode.uses_dict_specs) and (ref_scan.has_any_refs or bool(sibling_ref_fields)),
        )
        if emit_df_helpers and contract.declared_family_root is not None
        else frozenset()
    )

    # Order appended field_plans so non-defaulted fields precede defaulted fields, and most-supplied fields first (maximizing positional spec args).
    # When adding @dataclass for the first time (`needs_dc`), also relocate low-frequency defaulted in-place fields after higher-frequency appended fields.
    appended_fplans = [fp for fp in field_plans if fp.replace_line_span is None]
    inplace_fplans = [fp for fp in field_plans if fp.replace_line_span is not None]
    all_supply_count = {
        nm: sum(1 for lp in leaf_plans if any(k == nm for k, _ in lp.ctor_kwargs))
        for nm in ({fp.name for fp in field_plans} | set(base_plain_ann_nodes))
    }
    relocated_inplace_names: set[str] = set()
    if needs_dc and appended_fplans:
        max_appended_def_supply = max((all_supply_count[fp.name] for fp in appended_fplans if fp.default_rhs), default=0)
        kept_inplace: list[SpecTableFieldPlan] = []
        for fp in inplace_fplans:
            rspan = fp.replace_line_span
            if rspan and (fp.default_rhs and all_supply_count[fp.name] < max_appended_def_supply):
                relocated_inplace_names.add(fp.name)
                appended_fplans.append(SpecTableFieldPlan(
                    name=fp.name,
                    annotation=fp.annotation,
                    default_rhs=fp.default_rhs,
                    is_registry_key=fp.is_registry_key,
                    replace_line_span=None,
                    delete_assign_spans=(*fp.delete_assign_spans, rspan),
                ))
            else:
                kept_inplace.append(fp)
        inplace_fplans = kept_inplace
        inplace_names_now = {fp.name for fp in inplace_fplans} | {fp.name for fp in appended_fplans}
        for pnm, plain_st in base_plain_ann_nodes.items():
            if pnm in inplace_names_now or plain_st.value is None:
                continue
            if all_supply_count.get(pnm, 0) < max_appended_def_supply:
                p_ann = _safe_ann(ast.unparse(plain_st.annotation))
                p_def = _field_default_rhs(ast.unparse(plain_st.value), plain_st.value)
                relocated_inplace_names.add(pnm)
                appended_fplans.append(SpecTableFieldPlan(
                    name=pnm,
                    annotation=p_ann,
                    default_rhs=p_def,
                    is_registry_key=False,
                    replace_line_span=None,
                    delete_assign_spans=((plain_st.lineno, plain_st.end_lineno or plain_st.lineno),),
                ))
    appended_fplans.sort(key=lambda fp: (bool(fp.default_rhs), -all_supply_count.get(fp.name, 0)))
    field_plans = [*inplace_fplans, *appended_fplans]

    # Compute exact Python dataclass field order and check if positional construction is 100% valid
    inherited_dc_params: list[_ParamSpec] = []
    if base_is_dc:
        own_dc_names = set(base_plain_ann_nodes) | {fp.name for fp in inplace_fplans}
        inherited_dc_params = [p for p in base_params if p.name not in own_dc_names]
    else:
        for anc_sym in contract.linearized_mro[1:]:
            if anc_sym in index.classes_by_symbol:
                anc_cls = OverlapClass.for_symbol(snapshot, anc_sym)
                if _has_dataclass_decorator(anc_cls.node):
                    inherited_dc_params = list(_dataclass_params_for_class(snapshot, anc_cls))
                    break

    inplace_by_name = {fp.name: fp for fp in inplace_fplans}
    body_dc_order: list[tuple[str, bool]] = []
    seen_body_fields: set[str] = set()
    for st in base.node.body:
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            nm = st.target.id
            if nm in relocated_inplace_names:
                continue
            if nm in inplace_by_name:
                body_dc_order.append((nm, bool(inplace_by_name[nm].default_rhs)))
                seen_body_fields.add(nm)
            elif not _annotation_is_classvar_or_initvar(st.annotation):
                body_dc_order.append((nm, st.value is not None))
                seen_body_fields.add(nm)
    for fp in appended_fplans:
        if fp.name not in seen_body_fields:
            body_dc_order.append((fp.name, bool(fp.default_rhs)))
            seen_body_fields.add(fp.name)
    for cm_plan in const_method_plans:
        if cm_plan.field_name not in seen_body_fields:
            body_dc_order.append((cm_plan.field_name, '=' in cm_plan.field_line))
            seen_body_fields.add(cm_plan.field_name)
    for tm in template_method_plans:
        for sfl in tm.slot_field_lines:
            snm = sfl.strip().split(':', 1)[0].strip()
            if snm not in seen_body_fields:
                body_dc_order.append((snm, '=' in sfl))
                seen_body_fields.add(snm)

    full_dc_order: list[tuple[str, bool]] = [(p.name, p.has_default) for p in inherited_dc_params if p.name not in seen_body_fields] + body_dc_order
    seen_def_flag = False
    positional_order_valid = True
    for _, has_def in full_dc_order:
        if has_def:
            seen_def_flag = True
        elif seen_def_flag:
            positional_order_valid = False
            break
    uncollapsed_pos_dc_desc = (
        not is_full_collapse
        and any(
            ds in index.classes_by_symbol
            and _has_dataclass_decorator(OverlapClass.for_symbol(snapshot, ds).node)
            and not _class_has_dataclass_flag(OverlapClass.for_symbol(snapshot, ds).node, 'kw_only')
            for ds in index.descendant_symbols(base.symbol)
            if ds not in collapsed_syms
        )
    )
    has_added_fields = bool(appended_fplans) or bool(const_method_plans) or any(tm.slot_field_lines for tm in template_method_plans)
    can_use_positional = (
        positional_order_valid
        and not uncollapsed_pos_dc_desc
        and not any(p.kw_only for p in inherited_dc_params)
        and not (base_is_dc and _class_has_dataclass_flag(base.node, 'kw_only'))
        and not (base_is_dc and any(p.kw_only for p in base_params))
    )
    if needs_dc and can_use_positional:
        dc_dec_line = f'{base_indent}@dataclass\n' if 'frozen=True' not in dc_dec_line else f'{base_indent}@dataclass(frozen=True)\n'
    needs_kw_only = base_is_dc and not _class_has_dataclass_flag(base.node, 'kw_only') and has_added_fields and not can_use_positional
    positional_field_order = tuple(nm for nm, _ in full_dc_order) if (can_use_positional and not needs_kw_only) else ()

    reg_ann_edit: tuple[str, int, int, str] | None = None
    if contract.uses_autoregister and contract.autoregister_root is not None:
        reg_ann_edit = _registry_annotation_edit(
            contract.autoregister_root,
            parsed_by_path[contract.autoregister_root.file_path].source,
            is_full_collapse=is_full_collapse,
        )

    detach_header_edit: tuple[int, int, str] | None = None
    prune_df_import = False
    base_type_ann_edits: tuple[_TextSpanEdit, ...] = ()
    module_type_ann_edits: dict[str, tuple[_TextSpanEdit, ...]] = {}
    if detach_df:
        hdr_end = _base_header_end_line(base.node, base_parsed.source.splitlines())
        kept_bases = [ast.unparse(b) for b in base.node.bases if base_simple_name(b) not in (_DECLARED_FAMILY_NAMES | {'ABC', 'object'})]
        bases_str = f"({', '.join(kept_bases)})" if kept_bases else ''
        detach_header_edit = (base.node.lineno, hdr_end, f'{base_indent}class {base.facts.simple_name}{bases_str}:\n')
        prune_df_import = not _module_uses_name_outside_class_and_imports(base_parsed.syntax_index.module, id(base.node), DeclaredFamily.__name__)
    if detach_df or (is_full_collapse and promoted_classmethods):
        base_start_ln, base_end_ln = _class_line_bounds(base.node)
        base_type_ann_edits = _collect_type_base_annotation_edits(base.node, base.facts.simple_name)
        for pm_t in _snapshot_modules_by_token(snapshot).get(base.facts.simple_name, ()):
            all_t_eds = _collect_type_base_annotation_edits(pm_t.syntax_index.module, base.facts.simple_name)
            if pm_t.file_path == base.file_path:
                all_t_eds = tuple(ed for ed in all_t_eds if not (base_start_ln <= ed.lineno <= base_end_ln))
            if all_t_eds:
                module_type_ann_edits[pm_t.file_path] = all_t_eds

    return SpecTablePlan(
        base=base,
        base_parsed=base_parsed,
        table_file_path=table_file_path,
        table_parsed=table_parsed,
        contract=contract,
        mode=mode,
        leaves=tuple(leaf_plans),
        fields=tuple(field_plans),
        const_methods=tuple(const_method_plans),
        template_methods=tuple(template_method_plans),
        promoted_classmethods=promoted_classmethods,
        base_type_ann_edits=base_type_ann_edits,
        ref_scan=ref_scan,
        is_full_collapse=is_full_collapse,
        needs_capabilities_field=needs_capabilities_field,
        needs_dataclass_decorator=needs_dc,
        dc_decorator_line=dc_dec_line,
        needs_kw_only_sentinel=needs_kw_only,
        needs_field_import=needs_field_imp,
        needs_classvar_import=emit_df_helpers or detach_df,
        needs_sequence_import=False,
        slots_delete_spans=tuple(slots_delete_spans),
        registry_ann_edit=reg_ann_edit,
        detach_header_edit=detach_header_edit,
        prune_declared_family_import=prune_df_import,
        emit_df_root_helpers=emit_df_helpers,
        detached_df_apis=detached_df_apis,
        positional_field_order=positional_field_order,
        df_root_apis=df_root_apis,
        table_extra_imports=tuple(table_extra_imports_list),
        module_type_ann_edits=module_type_ann_edits,
        deleted_intermediates=tuple(deleted_interm_list),
        needs_dual_method_class=any(bool(pm.decorator_replacement) for pm in promoted_classmethods) and '_DualMethod' not in base_bindings.all_bound,
        init_subclass_hooks=all_ancestor_hooks,
        table_batch_breaks=frozenset(table_batch_breaks),
    )


def render_spec_table_edits(
    snapshot: CodemodSourceSnapshot,
    plan: SpecTablePlan,
    *,
    rationale: str = '',
) -> tuple[NominalSourceEdit, ...]:
    """Emit all source edits directly from the validated SpecTablePlan IR and enforce zero-laundering + compression."""
    base = plan.base
    base_parsed = plan.base_parsed
    parsed_by_path: dict[str, ParsedModule] = {m.file_path: m for m in snapshot.parsed_modules}
    use_rationale = rationale or f'Collapse {len(plan.leaves)} pure-data leaf subclass(es) of `{base.qualname}` into a zero-shim declarative spec table.'

    edits: list[NominalSourceEdit] = []
    leaf_lines_by_file: dict[str, set[int]] = defaultdict(set)

    field_default_by_name: dict[str, str] = {fp.name: fp.default_rhs for fp in plan.fields if fp.default_rhs}

    def _format_ctor(lp: SpecTableLeafPlan) -> str:
        if not plan.positional_field_order:
            return f"{base.facts.simple_name}({', '.join(f'{k}={v}' for k, v in lp.ctor_kwargs)})"
        kw_map = dict(lp.ctor_kwargs)
        parts: list[str] = []
        used: set[str] = set()
        pos_order = plan.positional_field_order
        idx_p = 0
        while idx_p < len(pos_order):
            fname = pos_order[idx_p]
            if fname in kw_map:
                parts.append(kw_map[fname])
                used.add(fname)
                idx_p += 1
                continue
            # Bridge 1-2 short omitted defaults positionally when shorter than keyword arguments for following fields
            bridge: list[str] = []
            j = idx_p
            while j < len(pos_order) and j - idx_p < 2 and pos_order[j] not in kw_map:
                d_rhs = field_default_by_name.get(pos_order[j], '')
                if not d_rhs or len(d_rhs) > 8 or 'field(' in d_rhs:
                    bridge = []
                    break
                bridge.append(d_rhs)
                j += 1
            if bridge and j < len(pos_order) and pos_order[j] in kw_map:
                saved = sum(len(pos_order[k]) + 1 for k in range(j, len(pos_order)) if pos_order[k] in kw_map)
                cost = sum(len(d) + 2 for d in bridge)
                if cost < saved:
                    parts.extend(bridge)
                    idx_p = j
                    continue
            break
        for k, v in lp.ctor_kwargs:
            if k not in used:
                parts.append(f'{k}={v}')
        return f"{base.facts.simple_name}({', '.join(parts)})"

    # 1. Leaf deletions + ONE declarative spec table placed after all referenced module-level definitions
    table_entries = tuple((lp.spec_key, _format_ctor(lp)) for lp in plan.leaves)
    table_batches: list[list[tuple[str, str]]] = [[]]
    for idx_e, entry in enumerate(table_entries):
        if idx_e in plan.table_batch_breaks and table_batches[-1]:
            table_batches.append([])
        table_batches[-1].append(entry)
    table_ref_names: set[str] = set()
    for lp in plan.leaves:
        for _, v in lp.ctor_kwargs:
            try:
                vt = ast.parse(v, mode='eval')
            except SyntaxError:
                continue
            for sub in ast.walk(vt):
                if isinstance(sub, ast.Name) and is_load_context(sub.ctx):
                    table_ref_names.add(sub.id)
    deleted_in_table_ids = {id(lp.leaf.cls_obj.node) for lp in plan.leaves if lp.leaf.cls_obj.file_path == plan.table_file_path} | {
        id(ic.node) for ic in plan.deleted_intermediates if ic.file_path == plan.table_file_path
    }
    max_dep_line = 0
    for st in plan.table_parsed.syntax_index.module.body:
        if id(st) in deleted_in_table_ids:
            continue
        bound_here: set[str] = set()
        if isinstance(st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            bound_here.add(st.name)
        elif isinstance(st, ast.Assign):
            for t in st.targets:
                if (nid := name_id(t)) is not None:
                    bound_here.add(nid)
        elif isinstance(st, ast.AnnAssign) and (nid := name_id(st.target)) is not None:
            bound_here.add(nid)
        elif isinstance(st, (ast.Import, ast.ImportFrom)):
            for al in st.names:
                bound_here.add(al.asname or al.name.split('.', 1)[0])
        if bound_here & table_ref_names:
            max_dep_line = max(max_dep_line, st.end_lineno or st.lineno)
    table_leaf_idx = next(
        (i for i, lp in enumerate(plan.leaves) if lp.leaf.cls_obj.file_path == plan.table_file_path and lp.leaf.cls_obj.node.lineno > max_dep_line),
        None,
    )
    first_leaf_indent = ' ' * (plan.leaves[table_leaf_idx].leaf.cls_obj.node.col_offset if table_leaf_idx is not None else base.node.col_offset)
    table_lines = plan.mode.render_batched_table_lines(first_leaf_indent, table_batches)
    for idx, lp in enumerate(plan.leaves):
        lf_path = lp.leaf.cls_obj.file_path
        lf_src_lines = parsed_by_path[lf_path].source.splitlines()
        s_ln, raw_e = _class_line_bounds(lp.leaf.cls_obj.node)
        e_ln = _class_deletion_end_line(lf_src_lines, s_ln, raw_e)
        leaf_lines_by_file[lf_path].update(range(s_ln, e_ln + 1))
        repl = table_lines if idx == table_leaf_idx else ()
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=lf_path, start_line=s_ln, end_line=e_ln, replacement_lines=repl, rationale=use_rationale))
    for interm in plan.deleted_intermediates:
        if_path = interm.file_path
        if_src_lines = parsed_by_path[if_path].source.splitlines()
        s_ln, raw_e = _class_line_bounds(interm.node)
        e_ln = _class_deletion_end_line(if_src_lines, s_ln, raw_e)
        leaf_lines_by_file[if_path].update(range(s_ln, e_ln + 1))
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=if_path, start_line=s_ln, end_line=e_ln, replacement_lines=(), rationale=use_rationale))
    if table_leaf_idx is None and table_lines:
        table_eof = len(plan.table_parsed.source.splitlines()) + 1
        edits.append(SourceInsertion(file_path=plan.table_file_path, insertion_line=table_eof, inserted_lines=('\n', '\n', *table_lines), rationale=use_rationale))

    # 2. Base class edits from plan.fields / plan.const_methods / plan.registry_ann_edit
    base_indent = ' ' * base.node.col_offset
    body_indent = base_indent + '    '
    base_src_lines = base_parsed.source.splitlines()
    base_raw_spans: list[tuple[int, int, tuple[str, ...]]] = [(s, e, ()) for s, e in plan.slots_delete_spans]
    added_fields: list[str] = [f'{body_indent}_: KW_ONLY\n'] if plan.needs_kw_only_sentinel else []
    added_methods: list[str] = []

    if plan.registry_ann_edit is not None and plan.registry_ann_edit[0] == base.file_path:
        _, rs, re_ln, rline = plan.registry_ann_edit
        base_raw_spans.append((rs, re_ln, (rline,)))
    elif plan.registry_ann_edit is not None:
        rfp, rs, re_ln, rline = plan.registry_ann_edit
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=rfp, start_line=rs, end_line=re_ln, replacement_lines=(rline,), rationale=use_rationale))

    for fp_spec in plan.fields:
        f_line = f'{body_indent}{fp_spec.name}: {fp_spec.annotation}\n' if not fp_spec.default_rhs else f'{body_indent}{fp_spec.name}: {fp_spec.annotation} = {fp_spec.default_rhs}\n'
        for ds, de in fp_spec.delete_assign_spans:
            base_raw_spans.append((ds, de, ()))
        if fp_spec.replace_line_span is not None:
            base_raw_spans.append((fp_spec.replace_line_span[0], fp_spec.replace_line_span[1], (f_line,)))
        else:
            added_fields.append(f_line)

    for cm in plan.const_methods:
        added_fields.append(cm.field_line)
        if cm.replace_base_span is not None:
            base_raw_spans.append((cm.replace_base_span[0], cm.replace_base_span[1], cm.method_lines))
        else:
            added_methods.extend(cm.method_lines)

    for tm in plan.template_methods:
        added_fields.extend(tm.slot_field_lines)
        if tm.replace_base_span is not None:
            base_raw_spans.append((tm.replace_base_span[0], tm.replace_base_span[1], tm.method_lines))
        else:
            added_methods.extend(tm.method_lines)

    base_start, base_end = _class_line_bounds(base.node)
    in_base_ref_lines: set[int] = set()
    base_text_edits: list[_TextSpanEdit] = list(plan.base_type_ann_edits)
    for ref_ed in plan.ref_scan.edits_by_file.get(base.file_path, ()):
        if base_start <= ref_ed.lineno <= base_end:
            base_text_edits.append(ref_ed)
            in_base_ref_lines.add(ref_ed.lineno)
    for pm_plan in plan.promoted_classmethods:
        base_raw_spans.append((pm_plan.decorator_delete_span[0], pm_plan.decorator_delete_span[1], pm_plan.decorator_replacement))
        base_text_edits.extend(pm_plan.text_edits)
    if base_text_edits:
        for coalesced in _coalesce_line_span_edits(base.file_path, base_parsed.source, base_text_edits, frozenset(), use_rationale):
            base_raw_spans.append((coalesced.start_line, coalesced.end_line, coalesced.replacement_lines))

    hook_edits: list[PhysicalSourceEdit] = []
    hook_base_lines: list[str] = []
    hook_dual_in_base_file = False
    if plan.init_subclass_hooks:
        hook_edits, hook_base_lines, hook_dual_in_base_file = render_init_subclass_hook_edits(
            parsed_by_path,
            plan.init_subclass_hooks,
            base=base,
            rationale=use_rationale,
        )
        edits.extend(hook_edits)
        added_methods.extend(hook_base_lines)

    root_added_lines: list[str] = []
    df_root = plan.contract.declared_family_root
    has_register_hook = any(bool(hp.register_method_name) for hp in plan.init_subclass_hooks)
    hook_replay_stmt = '; s._register_spec()' if has_register_hook else ''
    if plan.detach_header_edit is not None:
        bname = base.facts.simple_name
        if has_register_hook:
            added_methods.append(f'{body_indent}def __post_init__(self) -> None: self._register_spec()\n')
        added_methods.append(f'{body_indent}_specs: ClassVar[tuple[{bname}, ...]] = ()\n')
        if 'members_with' in plan.detached_df_apis:
            cap_pred = '(isinstance(m, c) or any(issubclass(x, c) for x in m.capabilities))' if plan.needs_capabilities_field else 'isinstance(m, c)'
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def members_with(cls, c: type) -> tuple[{bname}, ...]: return tuple(m for m in cls._specs if {cap_pred})\n',
            ))
        if 'member_named' in plan.detached_df_apis:
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def member_named(cls, name: str) -> {bname}:\n',
                f'{body_indent}    if (m := next((m for m in cls._specs if m.declared_name == name), None)) is None: raise ValueError(name)\n',
                f'{body_indent}    return m\n',
            ))
        if 'names' in plan.detached_df_apis:
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def names(cls) -> tuple[str, ...]: return tuple(m.declared_name for m in cls._specs)\n',
            ))
    elif plan.emit_df_root_helpers and df_root is not None:
        ro_name = df_root.facts.simple_name
        ro_indent = (' ' * df_root.node.col_offset + '    ') if df_root.symbol != base.symbol else body_indent
        target_buf = root_added_lines if df_root.symbol != base.symbol else added_methods
        use_dict_specs = plan.mode.uses_dict_specs and df_root.symbol == base.symbol
        cap_check = '(isinstance(m, c) or any(issubclass(x, c) for x in m.capabilities))' if plan.needs_capabilities_field else 'isinstance(m, c)'
        specs_decl = (
            f'{ro_indent}_specs: ClassVar[dict[str, {ro_name}]] = {{}}\n'
            if use_dict_specs
            else f'{ro_indent}_specs: ClassVar[list[tuple[str, {ro_name}]]] = []\n'
        )
        reg_store = 'cls._specs[k] = s' if use_dict_specs else f'{ro_name}._specs.append((k, s))'
        reg_one = f"{ro_indent}    for k, s in specs: object.__setattr__(s, 'declared_name', k){hook_replay_stmt}; {reg_store}\n"
        reg_lines: tuple[str, ...] = (
            (reg_one,)
            if len(reg_one) <= 119
            else (
                f'{ro_indent}    for k, s in specs:\n',
                f"{ro_indent}        object.__setattr__(s, 'declared_name', k){hook_replay_stmt}\n",
                f'{ro_indent}        {reg_store}\n',
            )
        )
        add_ro_caps = (
            plan.needs_capabilities_field
            and df_root.symbol != base.symbol
            and not _class_body_has_binding(df_root.node, 'capabilities')
        )
        target_buf.extend((
            specs_decl,
            *((f'{ro_indent}capabilities: ClassVar[tuple[type, ...]] = ()\n',) if add_ro_caps else ()),
            f'{ro_indent}@classmethod\n',
            f'{ro_indent}def register_specs(cls, *specs: tuple[str, {ro_name}]) -> None:\n',
            *reg_lines,
        ))
        if '__call__' in plan.df_root_apis:
            target_buf.append(f'{ro_indent}def __call__(self) -> {ro_name}: return self\n')
        if 'members_with' in plan.df_root_apis:
            specs_iter = 'm for m in cls._specs.values()' if use_dict_specs else f'm for _, m in {ro_name}._specs'
            mw_one = f'{ro_indent}def members_with(cls, c: type): return (*super().members_with(c), *({specs_iter} if isinstance(m, cls) and {cap_check}))\n'
            if len(mw_one) <= 119:
                target_buf.extend((f'{ro_indent}@classmethod\n', mw_one))
            else:
                target_buf.extend((
                    f'{ro_indent}@classmethod\n',
                    f'{ro_indent}def members_with(cls, c: type):\n',
                    f'{ro_indent}    return (\n',
                    f'{ro_indent}        *super().members_with(c),\n',
                    f'{ro_indent}        *({specs_iter} if isinstance(m, cls) and {cap_check}),\n',
                    f'{ro_indent}    )\n',
                ))
        if 'member_named' in plan.df_root_apis:
            if use_dict_specs:
                mn_one = f'{ro_indent}def member_named(cls, n: object): return m if isinstance(n, str) and isinstance(m := cls._specs.get(n), cls) else super().member_named(n)\n'
                if len(mn_one) <= 119:
                    target_buf.extend((f'{ro_indent}@classmethod\n', mn_one))
                else:
                    target_buf.extend((
                        f'{ro_indent}@classmethod\n',
                        f'{ro_indent}def member_named(cls, n: object):\n',
                        f'{ro_indent}    m = cls._specs.get(n) if isinstance(n, str) else None\n',
                        f'{ro_indent}    return m if isinstance(m, cls) else super().member_named(n)\n',
                    ))
            else:
                mn_one = f'{ro_indent}def member_named(cls, n: str): return next((m for k, m in {ro_name}._specs if isinstance(m, cls) and k == n), None) or super().member_named(n)\n'
                if len(mn_one) <= 119:
                    target_buf.extend((f'{ro_indent}@classmethod\n', mn_one))
                else:
                    target_buf.extend((
                        f'{ro_indent}@classmethod\n',
                        f'{ro_indent}def member_named(cls, n: str):\n',
                        f'{ro_indent}    m = next((s for k, s in {ro_name}._specs if isinstance(s, cls) and k == n), None)\n',
                        f'{ro_indent}    return m if m is not None else super().member_named(n)\n',
                    ))
    elif has_register_hook and not (plan.contract.uses_declared_family and not plan.contract.uses_value_family):
        added_methods.append(f'{body_indent}def __post_init__(self) -> None: self._register_spec()\n')

    base_has_dual_class = _DualMethod.__name__ in base_parsed.class_names
    dual_class_lines: tuple[str, ...] = (
        (
            'class _DualMethod:\n',
            '    def __init__(self, f): self._f = f\n',
            '    def __get__(self, o, c=None): return self._f.__get__(c if o is None else o)\n',
        )
        if plan.needs_dual_method_class and not hook_dual_in_base_file and not base_has_dual_class
        else ()
    )
    only_stub = len(base.node.body) == 1 and (
        isinstance(base.node.body[0], ast.Pass)
        or (isinstance(base.node.body[0], ast.Expr) and isinstance(base.node.body[0].value, ast.Constant) and base.node.body[0].value.value is Ellipsis)
    )
    is_single_line_base = bool(base.node.body) and base.node.body[0].lineno == base.node.lineno
    tail_add = (*added_fields, *added_methods)
    if is_single_line_base and (tail_add or base_raw_spans or plan.needs_dataclass_decorator or plan.detach_header_edit is not None or dual_class_lines):
        st0 = base.node.body[0]
        cls_line = base_src_lines[base.node.lineno - 1]
        hdr_only = plan.detach_header_edit[2] if plan.detach_header_edit is not None else (cls_line[:st0.col_offset].rstrip() + '\n')
        dec_lines = tuple(f'{line}\n' for line in base_src_lines[base_start - 1 : base.node.lineno - 1]) if base_start < base.node.lineno else ()
        body_kept = () if only_stub else (f'{body_indent}{cls_line[st0.col_offset:].strip()}\n',)
        repl_base = (
            *dual_class_lines,
            *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()),
            *dec_lines,
            hdr_only,
            *body_kept,
            *tail_add,
        )
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_end, replacement_lines=repl_base, rationale=use_rationale))
    else:
        if plan.detach_header_edit is not None:
            hdr_s, hdr_e, hdr_line = plan.detach_header_edit
            if plan.needs_dataclass_decorator and base_start == hdr_s:
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=hdr_s, end_line=hdr_e, replacement_lines=(*dual_class_lines, plan.dc_decorator_line, hdr_line), rationale=use_rationale))
            else:
                if plan.needs_dataclass_decorator or dual_class_lines:
                    edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_start, replacement_lines=(*dual_class_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), f'{base_src_lines[base_start - 1]}\n'), rationale=use_rationale))
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=hdr_s, end_line=hdr_e, replacement_lines=(hdr_line,), rationale=use_rationale))
        elif plan.needs_dataclass_decorator or dual_class_lines:
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_start, end_line=base_start, replacement_lines=(*dual_class_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), f'{base_src_lines[base_start - 1]}\n'), rationale=use_rationale))
        merged_tail = False
        for s_l, e_l, rlines in base_raw_spans:
            if tail_add and not only_stub and s_l <= base_end <= e_l:
                rlines = (*rlines, *tail_add)
                merged_tail = True
            edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s_l, end_line=e_l, replacement_lines=rlines, rationale=use_rationale))
        if tail_add and not merged_tail:
            if only_stub:
                st0 = base.node.body[0]
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=st0.lineno, end_line=st0.end_lineno or st0.lineno, replacement_lines=tail_add, rationale=use_rationale))
            else:
                edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=base_end, end_line=base_end, replacement_lines=(f'{base_src_lines[base_end - 1]}\n', *tail_add), rationale=use_rationale))

    if root_added_lines and df_root is not None and df_root.symbol != base.symbol:
        _, r_end = _class_line_bounds(df_root.node)
        r_parsed = parsed_by_path[df_root.file_path]
        r_src_lines = r_parsed.source.splitlines()
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=df_root.file_path, start_line=r_end, end_line=r_end, replacement_lines=(f'{r_src_lines[r_end - 1]}\n', *root_added_lines), rationale=use_rationale))
        rb = _bindings_for_parsed_module(r_parsed, r_parsed.module_name, df_root.file_path)
        rb.collect_module(r_parsed.syntax_index.module)
        root_imps = [imp for nm, imp in (('ClassVar', 'from typing import ClassVar'),) if nm not in rb.all_bound]
        if root_imps:
            edits.extend(_merge_or_append_import_lines_edits(df_root.file_path, r_parsed.source, r_parsed.syntax_index.module, rb.import_nodes, tuple(root_imps), frozenset(leaf_lines_by_file.get(df_root.file_path, ())), use_rationale))

    # Base file imports
    base_skip_imp_lines = set(leaf_lines_by_file.get(base.file_path, ()))
    if plan.prune_declared_family_import:
        pruned_df_edits, pruned_df_lines = _prune_dropped_import_edits(base.file_path, base_parsed.source, base_parsed.syntax_index.module, frozenset({DeclaredFamily.__name__}), use_rationale)
        edits.extend(pruned_df_edits)
        base_skip_imp_lines.update(pruned_df_lines)
    base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
    base_bindings.collect_module(base_parsed.syntax_index.module)
    base_extra_imports: list[str] = []
    dc_imp_names: list[str] = []
    if plan.needs_dataclass_decorator and 'dataclass' not in base_bindings.all_bound:
        dc_imp_names.append('dataclass')
    if plan.needs_field_import and 'field' not in base_bindings.all_bound:
        dc_imp_names.append('field')
    if plan.needs_kw_only_sentinel and 'KW_ONLY' not in base_bindings.all_bound:
        dc_imp_names.append('KW_ONLY')
    if dc_imp_names:
        base_extra_imports.append(f"from dataclasses import {', '.join(dc_imp_names)}")
    if plan.needs_classvar_import and (df_root is None or df_root.symbol == base.symbol or plan.detach_header_edit is not None) and 'ClassVar' not in base_bindings.all_bound:
        base_extra_imports.append('from typing import ClassVar')
    if plan.needs_sequence_import and (df_root is None or df_root.symbol == base.symbol) and 'Sequence' not in base_bindings.all_bound:
        base_extra_imports.append('from collections.abc import Sequence')
    if base_extra_imports:
        edits.extend(_merge_or_append_import_lines_edits(base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes, tuple(base_extra_imports), frozenset(base_skip_imp_lines), use_rationale))

    # 3. Caller rewrites, consumer imports, dead leaf import pruning, and __all__ pruning
    all_leaf_names = frozenset(lp.leaf.simple_name for lp in plan.leaves) | frozenset(c.facts.simple_name for c in plan.deleted_intermediates)
    touched_consumer_files = set(plan.ref_scan.edits_by_file) | set(plan.module_type_ann_edits) | set(plan.ref_scan.needs_table_import_files) | set(plan.ref_scan.needs_base_import_files) | {plan.table_file_path}
    for fp in sorted(touched_consumer_files):
        pm = parsed_by_path[fp]
        skip_lns = set(leaf_lines_by_file.get(fp, ()))
        if fp == base.file_path:
            skip_lns.update(in_base_ref_lines)
        combined_text_eds = list(plan.ref_scan.edits_by_file.get(fp, ())) + list(plan.module_type_ann_edits.get(fp, ()))
        if combined_text_eds:
            edits.extend(_coalesce_line_span_edits(fp, pm.source, combined_text_eds, frozenset(skip_lns), use_rationale))
        if fp != plan.table_file_path:
            pruned_edits, pruned_lines = _prune_dropped_import_edits(fp, pm.source, pm.syntax_index.module, all_leaf_names, use_rationale)
            edits.extend(pruned_edits)
            skip_lns.update(pruned_lines)
        edits.extend(_prune_all_exports_edits(fp, pm.syntax_index.module, all_leaf_names, use_rationale))
        need_t = fp in plan.ref_scan.needs_table_import_files
        need_b = fp in plan.ref_scan.needs_base_import_files
        need_lifted = fp == plan.table_file_path and bool(plan.table_extra_imports)
        if need_t or need_b or need_lifted:
            cb = _bindings_for_parsed_module(pm, pm.module_name, fp)
            cb.collect_module(pm.syntax_index.module)
            add_imps = [
                line for line in plan.mode.extra_imports_for_consumer(base_parsed.module_name, plan.table_parsed.module_name, need_table=need_t, need_base=need_b)
                if line.rsplit(' import ', 1)[-1].strip() not in cb.all_bound
            ]
            if need_lifted:
                for line in plan.table_extra_imports:
                    if line not in add_imps:
                        add_imps.append(line)
            if add_imps:
                edits.extend(_merge_or_append_import_lines_edits(fp, pm.source, pm.syntax_index.module, cb.import_nodes, tuple(add_imps), frozenset(skip_lns), use_rationale))

    # 4. Hard zero-laundering & strictly negative net LOC / net chars gate
    _check_zero_laundering_and_compression(snapshot.sources_by_file_path, cast(Sequence[PhysicalSourceEdit], edits), base.qualname, len(plan.leaves))
    return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class CollapseFamilyToSpecTableOperation(SubclassTargetedDynamicLoweringOperation):
    """Collapse >= 2 pure-data / constant-return / default-override / template-method sibling subclasses into a declarative spec table with zero shims and zero lambdas."""

    min_leaves: int = 2

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        plan = plan_spec_table_collapse(snapshot, self.target, subclasses=self.subclasses, min_leaves=self.min_leaves)
        return render_spec_table_edits(snapshot, plan, rationale=self.rationale_text(f'Collapse {len(plan.leaves)} pure-data leaf subclass(es) of `{plan.base.qualname}` into a zero-shim declarative spec table.'))


def collapse_family_to_spec_table_operation(
    file_path: str,
    class_qualname: str,
    *,
    subclasses: Sequence[tuple[str, str]] = (),
    min_leaves: int = 2,
) -> CollapseFamilyToSpecTableOperation:
    return CollapseFamilyToSpecTableOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=class_qualname),
        subclasses=tuple(SourceRewriteTarget(file_path=fp, qualname=qn) for fp, qn in subclasses),
        min_leaves=min_leaves,
    )


__all__ = (
    'CollapseFamilyToSpecTableOperation',
    'SpecTableCandidate',
    'SpecTableConstMethodPlan',
    'SpecTableFieldPlan',
    'SpecTableLeafPlan',
    'SpecTablePlan',
    'SpecTablePromotedClassmethodPlan',
    'SpecTableTemplateMethodPlan',
    '_method_skeleton_key',
    'anti_unify_leaf_method_group',
    'collapse_family_to_spec_table_operation',
    'is_pure_data_mixin_ast',
    'is_spec_table_leaf_ast_compatible',
    'plan_spec_table_collapse',
    'render_spec_table_edits',
)
