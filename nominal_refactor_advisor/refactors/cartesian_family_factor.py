"""Orthogonal-axis Cartesian family factoring (M x N -> M + N, zero shims, zero lambdas).

Handles two structural forms of quadratic classitis under one canonical `CartesianFamilyPlan` IR:
1. `mi_axis_composition`: hollow MI cross-product leaves composing orthogonal pure-data or
   non-cooperative `@classmethod`/`@staticmethod` axis mixins -> keeps the M + N axis classes
   as O(1) owners, adds typed axis fields + delegation/binding on the base, and deletes all K
   cross-product glue `ClassDef`s.
2. `data_axis_product`: flat pure-data leaves whose attributes/names form a 2D functional-dependency
   grid (with optional 100%-exact string templates) -> emits M + N orthogonal axis entries once
   instead of repeating axis facts across all M * N rows, and deletes all K leaf `ClassDef`s.
"""

from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, cast

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, ParsedModule
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.compound_classitis import split_camel_tokens
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import init_subclass_is_non_enumerating
from nominal_refactor_advisor.refactors.collapse_protocol import _has_dataclass_decorator
from nominal_refactor_advisor.refactors.horizontal_collapse import (
    _node_accesses_subclasses_dunder,
    _prune_all_exports_edits,
)
from nominal_refactor_advisor.refactors.spec_table_collapse import (
    SpecTableConstMethodPlan,
    SpecTableFieldPlan,
    SpecTableLeafPlan,
    SpecTablePromotedClassmethodPlan,
    _AutoRegisterSpecMode,
    _BLOCKED_BASE_NAMES,
    _ConstantMethodDecl,
    _DeclaredFamilySpecMode,
    _DetachedDeclaredFamilySpecMode,
    _DictTableSpecMode,
    _DirectConstructSpecMode,
    _FamilyContract,
    _IMPLICIT_BUILTINS,
    _LeafRefScan,
    _SpecLeafRecord,
    _SpecTableMode,
    _TextSpanEdit,
    _ValueFamilySpecMode,
    _annotation_is_classvar_or_initvar,
    _base_mro_attr_annotation_and_default,
    _bindings_for_parsed_module,
    _can_detach_declared_family,
    _check_zero_laundering_and_compression,
    _class_body_has_binding,
    _class_has_dataclass_flag,
    _class_keyword_refusal_reason,
    _class_line_bounds,
    _classify_family_contract,
    _coalesce_line_span_edits,
    _const_field_name,
    _dataclass_params_for_class,
    _detached_df_required_apis,
    _df_root_required_apis,
    _extract_constant_method_decl,
    _extract_declared_name,
    _extract_spec_leaf_parts,
    _fn_is_abstract,
    _merge_or_append_import_lines_edits,
    _pack_table_items,
    _plan_promoted_classmethods,
    _prune_dropped_import_edits,
    _render_concrete_base_const_fallback,
    _run_repo_leaf_scan,
    _spec_key_for_leaf,
    _upper_snake,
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

_MAX_EMITTED_LINE_LEN = 118
_SKIP_AXIS_ANCESTORS: frozenset[str] = frozenset({
    'ABC',
    'object',
    'Generic',
    'DeclaredFamily',
    'FamilyMember',
    'ValueFamily',
    'RegisteredMembers',
})
_SNAKE_BOUNDARY_RE = re.compile(r'([a-z0-9])([A-Z])')


def _to_snake(name: str) -> str:
    s = name.lstrip('_')
    for suf in ('Capability', 'Contract', 'Mixin', 'Policy', 'Base'):
        if s.endswith(suf) and len(s) > len(suf):
            s = s[:-len(suf)]
            break
    out = _SNAKE_BOUNDARY_RE.sub(r'\1_\2', s).lower()
    return out or 'axis'


def _decorator_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Attribute):
        return dec.attr
    if isinstance(dec, ast.Call):
        return _decorator_name(dec.func)
    return ''


def _find_delimiter_splits(raw: str, start_at: int = 0) -> tuple[int, int, tuple[int, ...]] | None:
    """Find the first balanced `(...)`/`[...]`/`{...}` group at/after `start_at` that contains at least one comma at depth 1."""
    n = len(raw)
    i = start_at
    in_str: str | None = None
    escaped = False
    depth = 0
    open_pos = -1
    open_ch = ''
    close_map = {'(': ')', '[': ']', '{': '}'}
    splits: list[int] = []
    while i < n:
        ch = raw[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if in_str is not None:
            if ch == '\\':
                escaped = True
            elif len(in_str) == 3 and raw[i:i + 3] == in_str:
                in_str = None
                i += 3
                continue
            elif len(in_str) == 1 and ch == in_str:
                in_str = None
            i += 1
            continue
        if raw[i:i + 3] in ('"""', "'''"):
            in_str = raw[i:i + 3]
            i += 3
            continue
        if ch in ('"', "'"):
            in_str = ch
            i += 1
            continue
        if ch in close_map:
            if depth == 0:
                open_pos = i
                open_ch = ch
                splits = []
            depth += 1
        elif ch in (')', ']', '}'):
            depth -= 1
            if depth == 0 and open_pos != -1:
                if ch == close_map[open_ch]:
                    if splits:
                        return (open_pos, i, tuple(splits))
                    # Single-argument wrapper like `frozenset({...})` or `tuple([...])`: look inside!
                    inner_found = _find_delimiter_splits(raw, open_pos + 1)
                    if inner_found is not None and inner_found[1] < i:
                        return inner_found
                open_pos = -1
                splits = []
        elif ch == ',' and depth == 1:
            splits.append(i)
        i += 1
    return None


def _split_top_level_assign_rhs(raw: str) -> int:
    """Return index right after a top-level ` = ` assignment operator, or 0 if none."""
    in_str: str | None = None
    escaped = False
    depth = 0
    for i, ch in enumerate(raw):
        if escaped:
            escaped = False
            continue
        if in_str is not None:
            if ch == '\\':
                escaped = True
            elif ch == in_str:
                in_str = None
            continue
        if ch in ('"', "'"):
            in_str = ch
        elif ch in ('(', '[', '{'):
            depth += 1
        elif ch in (')', ']', '}'):
            depth -= 1
        elif ch == '=' and depth == 0 and i > 0 and raw[i - 1] not in ('=', '!', '<', '>') and (i + 1 >= len(raw) or raw[i + 1] != '='):
            return i + 1
    return 0


def _wrap_string_literal_line(indent: str, text: str, *, max_width: int = _MAX_EMITTED_LINE_LEN) -> tuple[str, ...] | None:
    """If `text` is a single string literal (optionally followed by `,`) exceeding `max_width`, split into adjacent string literals."""
    raw = text.rstrip('\n')
    stripped = raw.strip()
    trailing = ',' if stripped.endswith(',') else ''
    core = stripped[:-1].rstrip() if trailing else stripped
    if not core or core[0] not in ('"', "'"):
        return None
    try:
        node = ast.parse(core, mode='eval').body
    except SyntaxError:
        return None
    if not (isinstance(node, ast.Constant) and isinstance(node.value, str)):
        return None
    val = node.value
    actual_indent = raw[: len(raw) - len(raw.lstrip(' '))] or indent
    avail = max_width - len(actual_indent) - 4  # room for quotes + trailing comma
    if avail < 24:
        return None
    chunks: list[str] = []
    pos = 0
    n = len(val)
    while pos < n:
        # Greedily fit the longest chunk whose repr fits in `avail`
        hi = min(n, pos + avail)
        while hi > pos + 1 and len(repr(val[pos:hi])) > avail + 2:
            hi -= 1
        if hi < n:
            sp = val.rfind(' ', pos + 1, hi)
            if sp > pos + 8:
                hi = sp + 1
        chunks.append(repr(val[pos:hi]))
        pos = hi
    if len(chunks) <= 1:
        return None
    out: list[str] = []
    for idx, ch in enumerate(chunks):
        suf = trailing if idx == len(chunks) - 1 else ''
        out.append(f'{actual_indent}{ch}{suf}\n')
    return tuple(out)


def _wrap_call_line(indent: str, text: str, *, max_width: int = _MAX_EMITTED_LINE_LEN) -> tuple[str, ...]:
    """Recursively wrap emitted Python lines to stay <= `max_width` chars (0 >200c lines)."""
    raw = text.rstrip('\n')
    if len(raw) <= max_width:
        return (raw + '\n',)
    actual_indent = raw[: len(raw) - len(raw.lstrip(' '))] or indent
    str_wrapped = _wrap_string_literal_line(actual_indent, raw, max_width=max_width)
    if str_wrapped is not None:
        return str_wrapped
    inner_indent = actual_indent + '    '

    # Prefer delimiter group on RHS of a top-level assignment `lhs = rhs(...)`
    rhs_start = _split_top_level_assign_rhs(raw)
    found = _find_delimiter_splits(raw, rhs_start) if rhs_start else None
    if found is None:
        found = _find_delimiter_splits(raw, 0)
    if found is None:
        return (raw + '\n',)

    open_pos, close_pos, splits = found
    # Special compact form for 2-tuple `('key', Call(a=1, b=2, ...))` — wrap inside `Call(...)` directly!
    if raw[open_pos] == '(' and len(splits) == 1:
        second_start = splits[0] + 1
        while second_start < close_pos and raw[second_start] == ' ':
            second_start += 1
        nested = _find_delimiter_splits(raw, second_start)
        if nested is not None and nested[1] < close_pos and len(raw[: nested[0] + 1]) <= max_width:
            open_pos, close_pos, splits = nested

    head = raw[: open_pos + 1]
    tail = raw[close_pos:]
    inner = raw[open_pos + 1 : close_pos]
    parts: list[str] = []
    prev = 0
    for sp in splits:
        rel = sp - (open_pos + 1)
        seg = inner[prev:rel].strip()
        if seg:
            parts.append(seg)
        prev = rel + 1
    last = inner[prev:].strip()
    if last:
        parts.append(last)
    if not parts:
        return (raw + '\n',)

    # Pack short items together; recursively wrap any single item that exceeds `max_width`
    # For plain tuples `(a, b, c, ...)`, start the first item on the opening `(` line to avoid 2 wasted wrapper lines
    is_plain_tuple = raw[open_pos] == '(' and head.rstrip().endswith('(') and not head.rstrip()[:-1].strip()
    out_lines: list[str] = []
    if is_plain_tuple:
        cur = head
        cont_indent = actual_indent + ' '
        for idx, part in enumerate(parts):
            suffix = ',' if idx < len(parts) - 1 else ''
            sep = '' if cur == head else ' '
            if cur and len(cur) + len(sep) + len(part) + len(suffix) <= max_width:
                cur = f'{cur}{sep}{part}{suffix}'
                continue
            if cur and cur != head:
                out_lines.append(f'{cur}\n')
                cur = ''
            cand_single = f'{cont_indent}{part}{suffix}' if not cur else f'{cur}{part}{suffix}'
            if len(cand_single) > max_width:
                if cur == head:
                    out_lines.append(f'{head}\n')
                    cur = ''
                    cand_single = f'{cont_indent}{part}{suffix}'
                out_lines.extend(_wrap_call_line(cont_indent, cand_single + '\n', max_width=max_width))
                cur = ''
            else:
                cur = cand_single
        if cur:
            if len(cur) + len(tail) <= max_width:
                out_lines.append(f'{cur}{tail}\n')
            else:
                out_lines.append(f'{cur}\n')
                out_lines.append(f'{actual_indent}{tail}\n')
        else:
            out_lines.append(f'{actual_indent}{tail}\n')
        return tuple(out_lines)

    out_lines.append(f'{head}\n')
    cur = ''
    for idx, part in enumerate(parts):
        suffix = ',' if idx < len(parts) - 1 else ''
        cand_single = f'{inner_indent}{part}{suffix}'
        if len(cand_single) > max_width:
            if cur:
                out_lines.append(f'{cur}\n')
                cur = ''
            wrapped = _wrap_call_line(inner_indent, cand_single + '\n', max_width=max_width)
            out_lines.extend(wrapped)
            continue
        if not cur:
            cur = cand_single
        elif len(cur) + 1 + len(part) + len(suffix) <= max_width:
            cur = f'{cur} {part}{suffix}'
        else:
            out_lines.append(f'{cur}\n')
            cur = cand_single
    if cur:
        out_lines.append(f'{cur}\n')
    out_lines.append(f'{actual_indent}{tail}\n')
    return tuple(out_lines)


def _assert_line_lengths(edits: Sequence[PhysicalSourceEdit], *, max_width: int = 200) -> None:
    """Enforce zero >200c lines introduced by rendered edits."""
    for ed in edits:
        if isinstance(ed, SourceSpanEdit):
            for ln in ed.replacement_lines:
                if len(ln.rstrip('\n')) > max_width:
                    raise NeedsInput(
                        f'Generated line exceeds {max_width} chars ({len(ln.rstrip())}c) in `{ed.file_path}`.',
                        NeededInput.PROOF,
                    )


@dataclass(frozen=True)
class CartesianFactorCandidate:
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
    mode: Literal['mi_axis_composition', 'data_axis_product']
    axis_summary: str
    restated_facts_removed: int
    command: str
    step: tuple[str, ...]


@dataclass(frozen=True)
class _AxisMixinProfile:
    """Static classification of one orthogonal extra-base mixin."""

    symbol: str
    simple_name: str
    kind: Literal['marker', 'data', 'method']
    root_symbol: str
    root_simple_name: str
    own_attrs: Mapping[str, tuple[str, str]]  # attr -> (default_src, ann_src)
    own_methods: Mapping[str, tuple[ast.FunctionDef, bool, str]]  # name -> (fn, is_static, declaring_file)
    mro_symbols: tuple[str, ...]


@dataclass(frozen=True)
class CartesianAxisMethodSpec:
    """Typed delegating method generated on `Base` for a non-cooperative axis mixin method."""

    method_name: str
    params_sig: str
    call_args: str
    return_ann: str
    axis_field_name: str
    replace_base_span: tuple[int, int] | None


@dataclass(frozen=True)
class CartesianMiAxisSpec:
    """One orthogonal MI axis preserved as an O(1) owner class on `Base`."""

    field_name: str
    root_symbol: str
    type_annotation: str
    default_expr: str
    member_exprs: tuple[str, ...]
    post_init_attrs: tuple[str, ...]  # attrs already in base MRO -> object.__setattr__ in __post_init__
    post_init_fallback_attrs: tuple[str, ...]  # attrs overridden on some leaves -> set from axis when None
    property_attrs: tuple[tuple[str, str], ...]  # (attr, ann) not in base MRO -> @property
    delegated_methods: tuple[CartesianAxisMethodSpec, ...]
    is_method_bearing: bool


@dataclass(frozen=True)
class CartesianTemplateAttr:
    """100%-exact string template deriving a cell attribute from `(axis_a_code, axis_b_code)`."""

    attr_name: str
    prefix: str
    mid: str
    suffix: str
    order: Literal['ab', 'ba']


@dataclass(frozen=True)
class CartesianDataAxisSpec:
    """One orthogonal data axis table (`M` or `N` entries declared once) for Mode 2."""

    var_name: str
    key_var: str
    attr_names: tuple[str, ...]  # columns owned O(1) by this axis
    entries: tuple[tuple[str, tuple[str, ...]], ...]  # (axis_key, col_values)
    uses_key_as_code: bool  # True when axis key itself feeds a template derivation


@dataclass(frozen=True)
class CartesianCellSpec:
    """One collapsed leaf cell in the canonical `CartesianFamilyPlan`."""

    leaf: _SpecLeafRecord
    spec_key: str
    ctor_kwargs: tuple[tuple[str, str], ...]  # Mode 1: kwargs for Base(...)
    data_a_key: str = ''  # Mode 2: axis A key
    data_b_key: str = ''  # Mode 2: axis B key
    residual_values: tuple[tuple[str, str], ...] = ()  # Mode 2: cell-only (col, expr)


@dataclass(frozen=True)
class CartesianFamilyPlan:
    """Single canonical IR shared by validation and AST emission for `factor-cartesian-family`."""

    mode: Literal['mi_axis_composition', 'data_axis_product']
    base: OverlapClass
    contract: _FamilyContract
    table_mode: _SpecTableMode
    table_file_path: str
    table_parsed: ParsedModule
    table_insert_line: int
    table_indent: str
    cells: tuple[CartesianCellSpec, ...]
    mi_axes: tuple[CartesianMiAxisSpec, ...]
    data_axis_a: CartesianDataAxisSpec | None
    data_axis_b: CartesianDataAxisSpec | None
    data_templates: tuple[CartesianTemplateAttr, ...]
    data_ctor_field_order: tuple[str, ...]
    data_cell_residual_cols: tuple[str, ...]
    field_plans: tuple[SpecTableFieldPlan, ...]
    const_methods: tuple[SpecTableConstMethodPlan, ...]
    promoted_classmethods: tuple[SpecTablePromotedClassmethodPlan, ...]
    init_subclass_hooks: tuple[InitSubclassSpecHookPlan, ...]
    ref_scan: _LeafRefScan
    base_type_ann_edits: tuple[_TextSpanEdit, ...]
    module_type_ann_edits: Mapping[str, tuple[_TextSpanEdit, ...]]
    slots_delete_spans: tuple[tuple[int, int], ...]
    needs_dataclass_decorator: bool
    dc_decorator_line: str
    needs_field_import: bool
    needs_classvar_import: bool
    needs_capabilities_field: bool
    needs_dual_method_class: bool
    emit_df_root_helpers: bool
    df_root_apis: frozenset[str]
    detach_header_edit: tuple[int, int, str] | None
    detached_df_apis: frozenset[str]
    prune_declared_family_import: bool
    table_extra_imports: tuple[str, ...]
    base_extra_imports: tuple[str, ...]
    is_full_collapse: bool
    specs_before_super: bool
    restated_facts_removed: int


def _classify_axis_mixin_snapshot(
    snapshot: CodemodSourceSnapshot,
    mixin_sym: str,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
) -> _AxisMixinProfile | None:
    """Classify one extra-base mixin as marker, pure-data, or non-cooperative method-bearing axis."""
    index = snapshot.overlap_class_index
    if mixin_sym not in index.classes_by_symbol:
        return None
    mro = snapshot.class_overlap_verdicts.linearized(mixin_sym)
    own_attrs: dict[str, tuple[str, str]] = {}
    own_methods: dict[str, tuple[ast.FunctionDef, bool, str]] = {}
    axis_ancs: list[OverlapClass] = []
    for asym in mro:
        if asym in base_mro_syms or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        if asym not in index.classes_by_symbol:
            return None
        acls = OverlapClass.for_symbol(snapshot, asym)
        if _has_dataclass_decorator(acls.node):
            return None
        axis_ancs.append(acls)
        aparsed = parsed_by_path[acls.file_path]
        asrc = aparsed.source
        for st in acls.node.body:
            if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
                continue
            if isinstance(st, ast.Pass):
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                nm = st.targets[0].id
                if nm.startswith('__'):
                    return None
                if nm not in own_attrs:
                    val_s = (ast.get_source_segment(asrc, st.value) or ast.unparse(st.value)).strip()
                    own_attrs[nm] = (val_s, 'object')
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                nm = st.target.id
                if nm.startswith('__'):
                    return None
                ann_raw = (ast.get_source_segment(asrc, st.annotation) or ast.unparse(st.annotation)).strip()
                for prefix in ('ClassVar[', 'typing.ClassVar['):
                    if ann_raw.startswith(prefix) and ann_raw.endswith(']'):
                        ann_raw = ann_raw[len(prefix):-1].strip()
                        break
                val_s = (ast.get_source_segment(asrc, st.value) or ast.unparse(st.value)).strip() if st.value is not None else ''
                if nm not in own_attrs:
                    own_attrs[nm] = (val_s, ann_raw or 'object')
                elif own_attrs[nm][1] == 'object' and ann_raw:
                    own_attrs[nm] = (own_attrs[nm][0], ann_raw)
            elif isinstance(st, ast.FunctionDef):
                if st.name.startswith('__'):
                    if st.name == '__init_subclass__' and (
                        init_subclass_is_non_enumerating(st, allow_cls_key_table=True)
                        or is_replayable_init_subclass_ast(st)
                    ):
                        continue
                    return None
                decs = [_decorator_name(d) for d in st.decorator_list]
                if 'abstractmethod' in decs:
                    continue
                if not any(d in ('classmethod', 'staticmethod') for d in decs):
                    return None
                if any(isinstance(n, ast.Call) and name_id(n.func) == 'super' for n in ast.walk(st)):
                    return None
                if st.name not in own_methods:
                    own_methods[st.name] = (st, 'staticmethod' in decs, acls.file_path)
            else:
                return None

    # Verify every @classmethod on the axis only accesses cls.<attr> declared inside this axis hierarchy
    all_axis_names = frozenset(own_attrs) | frozenset(own_methods)
    for _mname, (fn, is_static, _fp) in own_methods.items():
        if is_static or not fn.args.args:
            continue
        cpar = fn.args.args[0].arg
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cpar:
                if n.attr not in all_axis_names:
                    return None

    # Root is the highest non-framework ancestor that declares at least one attr/method, else highest axis ancestor
    root_cls = axis_ancs[-1] if axis_ancs else OverlapClass.for_symbol(snapshot, mixin_sym)
    # Also check if any base_mro ancestor is a direct parent of root_cls (e.g. CurveGroupMixin / RowParserCapability / ShardOutputDirCapability)
    # If so, prefer that shared root in base_mro!
    mcls = OverlapClass.for_symbol(snapshot, mixin_sym)
    for asym in reversed(mro[1:]):
        if asym in base_mro_syms and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS and asym in index.classes_by_symbol:
            # Check if asym declares any attr or method matching own_attrs/own_methods
            ac = OverlapClass.for_symbol(snapshot, asym)
            a_names = {
                st.name for st in ac.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')
            } | {
                st.target.id for st in ac.node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
            } | {
                st.targets[0].id for st in ac.node.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
            }
            if a_names & all_axis_names:
                root_cls = ac
                break

    kind: Literal['marker', 'data', 'method'] = 'method' if own_methods else ('data' if own_attrs else 'marker')
    return _AxisMixinProfile(
        symbol=mixin_sym,
        simple_name=mcls.facts.simple_name,
        kind=kind,
        root_symbol=root_cls.symbol,
        root_simple_name=root_cls.facts.simple_name,
        own_attrs=own_attrs,
        own_methods=own_methods,
        mro_symbols=tuple(mro),
    )


def _format_delegated_method_sig_and_call(fn: ast.FunctionDef, is_static: bool, source: str) -> tuple[str, str, str] | None:
    """Extract `(params_sig, call_args, return_ann)` for a delegated `@classmethod`/`@staticmethod`."""
    args = fn.args
    pos_args = list(args.args) if is_static else list(args.args[1:])
    posonly = list(args.posonlyargs)
    if not is_static and posonly:
        posonly = posonly[1:]
    sig_parts: list[str] = ['self']
    call_parts: list[str] = []

    n_pos_total = len(posonly) + len(pos_args)
    defaults = list(args.defaults)
    def_offset = n_pos_total - len(defaults)

    def _fmt_arg(arg: ast.arg, default_node: ast.expr | None) -> str:
        s = arg.arg
        if arg.annotation is not None:
            ann = (ast.get_source_segment(source, arg.annotation) or ast.unparse(arg.annotation)).strip()
            s = f'{s}: {ann}'
        if default_node is not None:
            dv = (ast.get_source_segment(source, default_node) or ast.unparse(default_node)).strip()
            s = f'{s} = {dv}'
        return s

    for i, a in enumerate(posonly):
        d = defaults[i - def_offset] if i >= def_offset else None
        sig_parts.append(_fmt_arg(a, d))
        call_parts.append(a.arg)
    if posonly:
        sig_parts.append('/')
    for j, a in enumerate(pos_args):
        idx = len(posonly) + j
        d = defaults[idx - def_offset] if idx >= def_offset else None
        sig_parts.append(_fmt_arg(a, d))
        call_parts.append(a.arg)
    if args.vararg is not None:
        va = args.vararg
        va_s = f'*{va.arg}'
        if va.annotation is not None:
            va_s += f': {(ast.get_source_segment(source, va.annotation) or ast.unparse(va.annotation)).strip()}'
        sig_parts.append(va_s)
        call_parts.append(f'*{va.arg}')
    elif args.kwonlyargs:
        sig_parts.append('*')
    for kw_a, kw_d in zip(args.kwonlyargs, args.kw_defaults):
        sig_parts.append(_fmt_arg(kw_a, kw_d))
        call_parts.append(f'{kw_a.arg}={kw_a.arg}')
    if args.kwarg is not None:
        ka = args.kwarg
        ka_s = f'**{ka.arg}'
        if ka.annotation is not None:
            ka_s += f': {(ast.get_source_segment(source, ka.annotation) or ast.unparse(ka.annotation)).strip()}'
        sig_parts.append(ka_s)
        call_parts.append(f'**{ka.arg}')

    ret_ann = ''
    if fn.returns is not None:
        ret_ann = (ast.get_source_segment(source, fn.returns) or ast.unparse(fn.returns)).strip()
    return (', '.join(sig_parts), ', '.join(call_parts), ret_ann)


def _discover_mi_axes_for_leaves(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
    leaf_items: Sequence[tuple[_SpecLeafRecord, tuple[_AxisMixinProfile, ...]]],
    existing_base_names: frozenset[str],
    base_mro_attr_names: frozenset[str],
) -> tuple[tuple[CartesianMiAxisSpec, ...], list[dict[str, str]], list[tuple[str, ...]]] | None:
    """Cluster non-marker extra bases across `leaf_items` into orthogonal `CartesianMiAxisSpec` axes."""
    # Group every non-marker mixin profile by overlapping attrs/methods OR shared root_symbol
    non_marker_by_sym: dict[str, _AxisMixinProfile] = {}
    for _, profs in leaf_items:
        for p in profs:
            if p.kind in ('data', 'method'):
                non_marker_by_sym[p.symbol] = p
    if not non_marker_by_sym:
        return None

    # Also inspect every ancestor of each non-marker mixin (handles e.g. CalibrationSurenessGroupMixin(DefaultVisibleCurveMixin, CurveGroupMixin))
    all_profiles = dict(non_marker_by_sym)
    for p in list(non_marker_by_sym.values()):
        for asym in p.mro_symbols[1:]:
            if asym in base_mro_syms or asym in all_profiles or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                continue
            sub_p = _classify_axis_mixin_snapshot(snapshot, asym, base_mro_syms, parsed_by_path)
            if sub_p is not None and sub_p.kind in ('data', 'method'):
                all_profiles[asym] = sub_p

    # Partition attributes/methods into connected axis groups via union-find on root_symbol & member sets
    # First identify pure-axis groups: group by root_symbol, then merge groups sharing attr/method names
    sym_to_direct_attrs: dict[str, frozenset[str]] = {}
    sym_to_direct_meths: dict[str, frozenset[str]] = {}
    for sym, prof in all_profiles.items():
        acls = OverlapClass.for_symbol(snapshot, sym)
        da = frozenset(
            st.target.id for st in acls.node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and not st.target.id.startswith('__')
        ) | frozenset(
            st.targets[0].id for st in acls.node.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and not st.targets[0].id.startswith('__')
        )
        dm = frozenset(
            st.name for st in acls.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__') and 'abstractmethod' not in [_decorator_name(d) for d in st.decorator_list]
        )
        sym_to_direct_attrs[sym] = da
        sym_to_direct_meths[sym] = dm

    # Build atomic axes from each distinct (root_symbol) that contributes direct attrs/methods
    # Each member name belongs to ONE axis group
    member_to_cluster: dict[str, int] = {}
    clusters: list[set[str]] = []  # each cluster = set of member names (attrs + methods)
    cluster_roots: list[set[str]] = []

    def _add_member_set(members: frozenset[str], root_sym: str) -> None:
        if not members:
            return
        hits = sorted({member_to_cluster[m] for m in members if m in member_to_cluster})
        if not hits:
            cid = len(clusters)
            clusters.append(set(members))
            cluster_roots.append({root_sym})
            for m in members:
                member_to_cluster[m] = cid
        else:
            cid = hits[0]
            clusters[cid].update(members)
            cluster_roots[cid].add(root_sym)
            for other in hits[1:]:
                for m in clusters[other]:
                    member_to_cluster[m] = cid
                clusters[cid].update(clusters[other])
                cluster_roots[cid].update(cluster_roots[other])
                clusters[other].clear()
                cluster_roots[other].clear()
            for m in members:
                member_to_cluster[m] = cid

    for sym, prof in all_profiles.items():
        direct_m = sym_to_direct_attrs[sym] | sym_to_direct_meths[sym]
        if direct_m:
            _add_member_set(direct_m, prof.root_symbol)

    # Active non-empty member clusters = our orthogonal axes!
    active_cids = [i for i, ms in enumerate(clusters) if ms]
    if not active_cids:
        return None

    # For each leaf and each axis cluster cid, walk the leaf's extra-base MRO in C3 order
    # to find the most-derived mixin owning any member in `clusters[cid]`!
    index = snapshot.overlap_class_index
    base_node_fns = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
    used_field_names = set(existing_base_names)

    # First check per-leaf assignments across every axis
    axis_vals_per_cid: dict[int, list[str | None]] = {cid: [] for cid in active_cids}
    leaf_markers: list[tuple[str, ...]] = []
    for sp, profs in leaf_items:
        markers = [p.simple_name for p in profs if p.kind == 'marker']
        leaf_markers.append(tuple(markers))
        # Ordered extra-base MRO search order for this leaf (left-to-right across leaf's extra bases)
        ordered_extra_mro: list[str] = []
        seen_e: set[str] = set()
        for p in profs:
            if p.kind == 'marker':
                continue
            for asym in p.mro_symbols:
                if asym in base_mro_syms or asym in seen_e or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                    continue
                seen_e.add(asym)
                ordered_extra_mro.append(asym)
        for cid in active_cids:
            cmembers = clusters[cid]
            chosen_sym: str | None = None
            for cand_sym in ordered_extra_mro:
                if (sym_to_direct_attrs.get(cand_sym, frozenset()) | sym_to_direct_meths.get(cand_sym, frozenset())) & cmembers:
                    chosen_sym = cand_sym
                    break
            axis_vals_per_cid[cid].append(chosen_sym)

    # Build CartesianMiAxisSpec per active axis
    built_axes: list[CartesianMiAxisSpec] = []
    leaf_axis_assignments: list[dict[str, str]] = [{} for _ in leaf_items]

    for cid in active_cids:
        cmembers = clusters[cid]
        raw_vals = axis_vals_per_cid[cid]
        non_none_syms = [s for s in raw_vals if s is not None]
        if not non_none_syms:
            continue
        # Check if base MRO provides a default class for this axis when a leaf omits it
        base_default_sym: str | None = None
        for bsym in snapshot.class_overlap_verdicts.linearized(base.symbol)[1:]:
            if bsym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS or bsym not in index.classes_by_symbol:
                continue
            bcls = OverlapClass.for_symbol(snapshot, bsym)
            b_direct = {
                st.target.id for st in bcls.node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
            } | {
                st.targets[0].id for st in bcls.node.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
            } | {
                st.name for st in bcls.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')
            }
            if b_direct & cmembers:
                base_default_sym = bsym
                break

        if any(v is None for v in raw_vals) and base_default_sym is None:
            # Partial axis with no base default -> unsafe unless every leaf picks a mixin
            return None

        resolved_vals = [v if v is not None else base_default_sym for v in raw_vals]
        assert all(v is not None for v in resolved_vals)
        resolved_syms: list[str] = [v for v in resolved_vals if v is not None]

        # Determine common root for type annotation
        unique_syms = tuple(dict.fromkeys(resolved_syms))
        mro_sets = [set(snapshot.class_overlap_verdicts.linearized(s)) for s in unique_syms]
        common_ancs = set.intersection(*mro_sets) - {s for s in mro_sets[0] if s.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS}
        # Pick most-specific common ancestor in unique_syms[0]'s MRO
        common_root_sym: str | None = None
        for cand in snapshot.class_overlap_verdicts.linearized(unique_syms[0]):
            if cand in common_ancs and cand in index.classes_by_symbol:
                common_root_sym = cand
                break

        # Ensure every class in unique_syms defines/inherits EVERY member in cmembers
        axis_attrs: dict[str, str] = {}
        axis_meths: dict[str, tuple[ast.FunctionDef, bool, str]] = {}
        for s in unique_syms:
            axis_prof: _AxisMixinProfile | None = all_profiles.get(s)
            if axis_prof is not None:
                for an, (_dv, ann) in axis_prof.own_attrs.items():
                    if an in cmembers:
                        if an not in axis_attrs or axis_attrs[an] == 'object':
                            axis_attrs[an] = ann
                for mn, mval in axis_prof.own_methods.items():
                    if mn in cmembers and mn not in axis_meths:
                        axis_meths[mn] = mval
            elif s == base_default_sym:
                bc = OverlapClass.for_symbol(snapshot, s)
                bsrc = parsed_by_path[bc.file_path].source
                for st in bc.node.body:
                    if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id in cmembers:
                        ann = (ast.get_source_segment(bsrc, st.annotation) or ast.unparse(st.annotation)).strip()
                        for pref in ('ClassVar[', 'typing.ClassVar['):
                            if ann.startswith(pref) and ann.endswith(']'):
                                ann = ann[len(pref):-1].strip()
                                break
                        axis_attrs.setdefault(st.target.id, ann or 'object')

        # Build clean type annotation
        if common_root_sym is not None:
            root_cls = OverlapClass.for_symbol(snapshot, common_root_sym)
            type_ann = f'type[{root_cls.facts.simple_name}]'
            raw_fname = _to_snake(root_cls.facts.simple_name)
        else:
            # Disjoint roots sharing identical attr contract (e.g. DefaultVisibleCurveMixin | DefaultHiddenCurveMixin)
            root_names = list(dict.fromkeys(
                OverlapClass.for_symbol(snapshot, all_profiles[s].root_symbol if s in all_profiles else s).facts.simple_name
                for s in unique_syms
            ))
            type_ann = f"type[{' | '.join(root_names)}]"
            raw_fname = _to_snake(root_names[0])
            if raw_fname.startswith('default_') and len(raw_fname) > 8:
                raw_fname = raw_fname[len('default_'):]

        fname = raw_fname
        suffix_n = 2
        while fname in used_field_names:
            fname = f'{raw_fname}_{suffix_n}'
            suffix_n += 1
        used_field_names.add(fname)

        # Pick most frequent value as default (or base_default_sym on tie)
        freq = Counter(resolved_syms)
        best_sym = max(freq, key=lambda s: (freq[s], 1 if s == base_default_sym else 0))
        default_name = OverlapClass.for_symbol(snapshot, best_sym).facts.simple_name
        member_names = tuple(OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in unique_syms)

        # Split data attrs into post_init_attrs (always from axis), post_init_fallback_attrs
        # (from axis when leaf omits the attr, i.e. `self.<an> is None`), and property_attrs (not in base MRO).
        leaf_overridden_attrs = {an for sp, _ in leaf_items for an in sp.class_attrs}
        post_init_list: list[str] = []
        post_init_fallback_list: list[str] = []
        prop_list: list[tuple[str, str]] = []
        for an in sorted(axis_attrs):
            if an in leaf_overridden_attrs:
                post_init_fallback_list.append(an)
            elif an in base_mro_attr_names:
                post_init_list.append(an)
            else:
                prop_list.append((an, axis_attrs[an]))

        delegated_meths: list[CartesianAxisMethodSpec] = []
        for mn in sorted(axis_meths):
            fn, is_static, fp = axis_meths[mn]
            fmt = _format_delegated_method_sig_and_call(fn, is_static, parsed_by_path[fp].source)
            if fmt is None:
                return None
            p_sig, c_args, r_ann = fmt
            bfn = base_node_fns.get(mn)
            rep_span = (bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno, bfn.end_lineno or bfn.lineno) if bfn is not None else None
            delegated_meths.append(CartesianAxisMethodSpec(
                method_name=mn,
                params_sig=p_sig,
                call_args=c_args,
                return_ann=r_ann,
                axis_field_name=fname,
                replace_base_span=rep_span,
            ))

        built_axes.append(CartesianMiAxisSpec(
            field_name=fname,
            root_symbol=common_root_sym or unique_syms[0],
            type_annotation=type_ann,
            default_expr=default_name,
            member_exprs=member_names,
            post_init_attrs=tuple(post_init_list),
            post_init_fallback_attrs=tuple(post_init_fallback_list),
            property_attrs=tuple(prop_list),
            delegated_methods=tuple(delegated_meths),
            is_method_bearing=bool(delegated_meths),
        ))

        for i, s in enumerate(resolved_syms):
            sname = OverlapClass.for_symbol(snapshot, s).facts.simple_name
            if sname != default_name:
                leaf_axis_assignments[i][fname] = sname

    if not built_axes:
        return None
    return (tuple(built_axes), leaf_axis_assignments, leaf_markers)


def _unquote_str_expr(expr_src: str) -> str | None:
    try:
        node = ast.parse(expr_src, mode='eval').body
    except SyntaxError:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _synthesize_exact_string_template(
    attr_name: str,
    triples: Sequence[tuple[str, str, str]],
) -> CartesianTemplateAttr | None:
    """Synthesize a 100%-exact `f'{pre}{a}{mid}{b}{suf}'` template if every cell matches with zero drift."""
    if len(triples) < 4:
        return None
    for order in ('ab', 'ba'):
        first_vals = [t[0] if order == 'ab' else t[1] for t in triples]
        second_vals = [t[1] if order == 'ab' else t[0] for t in triples]
        targets = [t[2] for t in triples]
        if any(not f or not s for f, s in zip(first_vals, second_vals)):
            continue
        # Find common prefix before first_val[0]
        p0 = targets[0].find(first_vals[0])
        if p0 < 0:
            continue
        prefix = targets[0][:p0]
        rest0 = targets[0][p0 + len(first_vals[0]):]
        q0 = rest0.find(second_vals[0])
        if q0 < 0:
            continue
        mid = rest0[:q0]
        suffix = rest0[q0 + len(second_vals[0]):]
        if all(f'{prefix}{fv}{mid}{sv}{suffix}' == tv for fv, sv, tv in zip(first_vals, second_vals, targets)):
            return CartesianTemplateAttr(
                attr_name=attr_name,
                prefix=prefix,
                mid=mid,
                suffix=suffix,
                order=cast(Literal['ab', 'ba'], order),
            )
    return None


def is_cartesian_axis_mixin_ast(node: ast.ClassDef) -> tuple[bool, bool]:
    """Return `(is_safe_non_cooperative_axis_mixin, has_data_or_method_members)` for a candidate axis mixin `ClassDef`."""
    if _has_dataclass_decorator(node) or node.decorator_list:
        return (False, False)
    has_members = False
    for st in node.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            has_members = True
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name.startswith('__') and st.name.endswith('__'):
                return (False, False)
            decs = {_decorator_name(d) for d in st.decorator_list}
            if decs - {'classmethod', 'staticmethod', 'abstractmethod'}:
                return (False, False)
            if 'abstractmethod' in decs:
                continue
            if not (decs & {'classmethod', 'staticmethod'}):
                return (False, False)
            if any(isinstance(n, ast.Call) and name_id(n.func) == 'super' for n in ast.walk(st)):
                return (False, False)
            has_members = True
            continue
        return (False, False)
    return (True, has_members)


def _discover_data_axis_product_rows(
    base_name: str,
    leaf_names: Sequence[str],
    leaf_attrs: Sequence[Mapping[str, str]],
    attr_order: Sequence[str],
    registry_key_attr: str,
) -> tuple[CartesianDataAxisSpec, CartesianDataAxisSpec, tuple[CartesianTemplateAttr, ...], list[tuple[str, str]], tuple[str, ...], int] | None:
    """Discover a 2D functional-dependency + template Cartesian factorization over `(leaf_names, leaf_attrs)`.

    Returns `(axis_a, axis_b, templates, leaf_key_pairs, residual_cols, restated_facts_removed)` or `None`.
    """
    k_leaves = len(leaf_names)
    if k_leaves < 4 or len(attr_order) < 2:
        return None
    common_attrs = [a for a in attr_order if all(a in la for la in leaf_attrs)]
    if len(common_attrs) < 2:
        return None

    cand_splits: list[tuple[str, list[tuple[str, str]]]] = []
    toks = [split_camel_tokens(ln) for ln in leaf_names]
    while all(len(t) > 1 for t in toks) and len({t[-1] for t in toks}) == 1:
        toks = [t[:-1] for t in toks]
    while all(len(t) > 1 for t in toks) and len({t[0] for t in toks}) == 1:
        toks = [t[1:] for t in toks]
    for split_mode in ('head1', 'tail1'):
        pairs: list[tuple[str, str]] = []
        valid = True
        for t in toks:
            if len(t) < 2:
                valid = False
                break
            if split_mode == 'head1':
                pairs.append((t[0].lower(), ''.join(t[1:]).lower()))
            else:
                pairs.append((''.join(t[:-1]).lower(), t[-1].lower()))
        if valid:
            a_set = {p[0] for p in pairs}
            b_set = {p[1] for p in pairs}
            if 2 <= len(a_set) < k_leaves and 2 <= len(b_set) < k_leaves and len(set(pairs)) == k_leaves:
                if k_leaves / (len(a_set) * len(b_set)) >= 0.5:
                    cand_splits.append(('lexical', pairs))

    low_card = [a for a in common_attrs if a != registry_key_attr and 2 <= len({la[a] for la in leaf_attrs}) <= max(2, k_leaves // 2)]
    for i, ca in enumerate(low_card):
        for cb in low_card[i + 1:]:
            pairs = [(la[ca], la[cb]) for la in leaf_attrs]
            a_set = {p[0] for p in pairs}
            b_set = {p[1] for p in pairs}
            uniq_cells = len(set(pairs))
            if 2 <= len(a_set) < k_leaves and 2 <= len(b_set) < k_leaves and uniq_cells >= 4 and uniq_cells / (len(a_set) * len(b_set)) >= 0.5:
                cand_splits.append((f'attr:{ca}:{cb}', pairs))

    best_result = None
    best_savings = 0

    for split_kind, pairs in cand_splits:
        a_keys = tuple(dict.fromkeys(p[0] for p in pairs))
        b_keys = tuple(dict.fromkeys(p[1] for p in pairs))
        m_cnt, n_cnt = len(a_keys), len(b_keys)

        a_cols: list[str] = []
        b_cols: list[str] = []
        a_map: dict[str, dict[str, str]] = {ak: {} for ak in a_keys}
        b_map: dict[str, dict[str, str]] = {bk: {} for bk in b_keys}
        remaining: list[str] = []

        for col in common_attrs:
            if col == registry_key_attr:
                remaining.append(col)
                continue
            by_a: dict[str, set[str]] = defaultdict(set)
            by_b: dict[str, set[str]] = defaultdict(set)
            for la, (ak, bk) in zip(leaf_attrs, pairs):
                v = la[col]
                by_a[ak].add(v)
                by_b[bk].add(v)
            fd_a = all(len(vs) == 1 for vs in by_a.values()) and len({next(iter(vs)) for vs in by_a.values()}) >= 2
            fd_b = all(len(vs) == 1 for vs in by_b.values()) and len({next(iter(vs)) for vs in by_b.values()}) >= 2
            if fd_a and not fd_b:
                a_cols.append(col)
                for ak, vs in by_a.items():
                    a_map[ak][col] = next(iter(vs))
            elif fd_b and not fd_a:
                b_cols.append(col)
                for bk, vs in by_b.items():
                    b_map[bk][col] = next(iter(vs))
            elif fd_a and fd_b:
                if m_cnt <= n_cnt:
                    a_cols.append(col)
                    for ak, vs in by_a.items():
                        a_map[ak][col] = next(iter(vs))
                else:
                    b_cols.append(col)
                    for bk, vs in by_b.items():
                        b_map[bk][col] = next(iter(vs))
            else:
                remaining.append(col)

        a_code_variants: list[tuple[bool, dict[str, str]]] = [
            (True, {ak: ak for ak in a_keys}),
        ]
        if split_kind == 'lexical' and len({ak[0] for ak in a_keys}) == len(a_keys):
            a_code_variants.append((True, {ak: ak[0] for ak in a_keys}))
        b_code_variants: list[tuple[bool, dict[str, str]]] = [
            (True, {bk: bk for bk in b_keys}),
        ]
        for bc in b_cols:
            b_code_variants.append((False, {bk: b_map[bk][bc] for bk in b_keys}))

        templates: list[CartesianTemplateAttr] = []
        used_a_code: dict[str, str] | None = None
        used_b_code_col: str | None = None
        final_remaining: list[str] = []

        for col in remaining:
            unquoted = [_unquote_str_expr(la[col]) for la in leaf_attrs]
            if any(u is None for u in unquoted):
                final_remaining.append(col)
                continue
            str_vals = [u for u in unquoted if u is not None]
            matched_tmpl: CartesianTemplateAttr | None = None
            for _is_a_raw, a_cmap in a_code_variants:
                for is_b_raw, b_cmap in b_code_variants:
                    if not is_b_raw and not b_cols:
                        continue
                    triples = [(a_cmap[ak], b_cmap[bk], sv) for (ak, bk), sv in zip(pairs, str_vals)]
                    tmpl = _synthesize_exact_string_template(col, triples)
                    if tmpl is not None:
                        matched_tmpl = tmpl
                        used_a_code = a_cmap
                        if not is_b_raw:
                            used_b_code_col = next(bc for bc in b_cols if all(b_map[bk][bc] == b_cmap[bk] for bk in b_keys))
                        break
                if matched_tmpl is not None:
                    break
            if matched_tmpl is not None:
                templates.append(matched_tmpl)
            else:
                final_remaining.append(col)

        factored_cols = len(a_cols) + len(b_cols) + len(templates)
        if factored_cols == 0:
            continue
        old_facts = k_leaves * factored_cols
        new_facts = m_cnt * len(a_cols) + n_cnt * len(b_cols) + len(templates)
        savings = old_facts - new_facts
        if savings <= 0:
            continue
        if not a_cols and not templates:
            continue
        if not b_cols and not templates:
            continue

        if savings > best_savings:
            best_savings = savings
            u_base = _upper_snake(base_name)
            eff_pairs = [(used_a_code[ak] if used_a_code is not None else ak, bk) for ak, bk in pairs]
            a_entries = tuple((used_a_code[ak] if used_a_code is not None else ak, tuple(a_map[ak][c] for c in a_cols)) for ak in a_keys)
            b_entries = tuple((bk, tuple(b_map[bk][c] for c in b_cols)) for bk in b_keys)
            axis_a = CartesianDataAxisSpec(
                var_name=f'_{u_base}_A',
                key_var='_a',
                attr_names=tuple(a_cols),
                entries=a_entries,
                uses_key_as_code=bool(templates),
            )
            axis_b = CartesianDataAxisSpec(
                var_name=f'_{u_base}_B',
                key_var='_b' if used_b_code_col is None else f'_{used_b_code_col}',
                attr_names=tuple(b_cols),
                entries=b_entries,
                uses_key_as_code=bool(templates and used_b_code_col is None),
            )
            best_result = (axis_a, axis_b, tuple(templates), eff_pairs, tuple(final_remaining), savings)

    return best_result


def _discover_data_axis_product(
    base_name: str,
    specs: Sequence[_SpecLeafRecord],
    attr_order: Sequence[str],
    registry_key_attr: str,
) -> tuple[CartesianDataAxisSpec, CartesianDataAxisSpec, tuple[CartesianTemplateAttr, ...], list[tuple[str, str]], tuple[str, ...], int] | None:
    return _discover_data_axis_product_rows(
        base_name,
        [sp.cls_obj.facts.simple_name for sp in specs],
        [sp.class_attrs for sp in specs],
        attr_order,
        registry_key_attr,
    )


def screen_data_axis_product_attrs(
    base_name: str,
    leaf_names: Sequence[str],
    leaf_attrs: Sequence[Mapping[str, str]],
    registry_key_attr: str = '',
) -> tuple[tuple[int, int], int] | None:
    """Screen whether `(leaf_names, leaf_attrs)` has a compressing Mode 2 2D data-axis product; returns `((M, N), savings)` or `None`."""
    attr_order: list[str] = []
    for la in leaf_attrs:
        for k in la:
            if k not in attr_order:
                attr_order.append(k)
    res = _discover_data_axis_product_rows(base_name, leaf_names, leaf_attrs, attr_order, registry_key_attr)
    if res is None:
        return None
    ax_a, ax_b, _tmpls, _pairs, _rem, savings = res
    return ((len(ax_a.entries), len(ax_b.entries)), savings)


def _compute_table_insert_line(
    table_parsed: ParsedModule,
    cells: Sequence[CartesianCellSpec],
    extra_exprs: Sequence[str],
    base_end_line: int,
    base_file_path: str,
) -> int:
    """Place the emitted registration table after every top-level symbol referenced by its cell/axis expressions."""
    table_fp = table_parsed.file_path
    first_leaf_line = min(
        (c.leaf.cls_obj.node.lineno for c in cells if c.leaf.cls_obj.file_path == table_fp),
        default=base_end_line,
    )
    ref_names: set[str] = set()
    for expr_s in extra_exprs:
        try:
            tree = ast.parse(expr_s, mode='eval')
        except SyntaxError:
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and is_load_context(n.ctx):
                ref_names.add(n.id)
    for cell in cells:
        for _, v in cell.ctor_kwargs:
            try:
                tree = ast.parse(v, mode='eval')
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and is_load_context(n.ctx):
                    ref_names.add(n.id)
        for _, v in cell.residual_values:
            try:
                tree = ast.parse(v, mode='eval')
            except SyntaxError:
                continue
            for n in ast.walk(tree):
                if isinstance(n, ast.Name) and is_load_context(n.ctx):
                    ref_names.add(n.id)

    deleted_names = {c.leaf.cls_obj.facts.simple_name for c in cells}
    max_dep_line = base_end_line if table_fp == base_file_path else 0
    for st in table_parsed.syntax_index.module.body:
        names: list[str] = []
        if isinstance(st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(st.name)
        elif isinstance(st, ast.Assign):
            names.extend(t.id for t in st.targets if isinstance(t, ast.Name))
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            names.append(st.target.id)
        if any(nm in ref_names and nm not in deleted_names for nm in names):
            end_l = st.end_lineno or st.lineno
            if end_l > max_dep_line:
                max_dep_line = end_l
    return max(first_leaf_line, max_dep_line)


def plan_cartesian_family_factor(
    snapshot: CodemodSourceSnapshot,
    target: SourceRewriteTarget,
    *,
    subclasses: Sequence[SourceRewriteTarget] = (),
    min_leaves: int = 3,
) -> CartesianFamilyPlan:
    """Build the single canonical `CartesianFamilyPlan` IR (Mode 1 MI axes or Mode 2 data axes)."""
    base = OverlapClass.require(snapshot, target)
    index = snapshot.overlap_class_index
    parsed_by_path: dict[str, ParsedModule] = {m.file_path: m for m in snapshot.parsed_modules}
    base_parsed = parsed_by_path[base.file_path]
    contract = _classify_family_contract(snapshot, base)

    mro_tails = {sym.rsplit('.', 1)[-1] for sym in contract.linearized_mro}
    blocked = _BLOCKED_BASE_NAMES - ({'ValueFamily', 'WireValue'} if (contract.uses_value_family or contract.uses_declared_family) else set()) - ({'AutoRegisterMeta', 'KeyedAutoRegistry', 'AutoRegistry'} if contract.uses_autoregister else set())
    NeedsInput.fail_if(
        any(t in blocked for t in mro_tails) or base.facts.simple_name in ('WireRecord', 'CoercedWireRecord'),
        f'`{base.qualname}` inherits blocked framework base.',
        NeededInput.PROOF,
    )
    kw_ref = _class_keyword_refusal_reason(
        base.node,
        allow_standard_metaclass=contract.uses_autoregister,
        allow_declared_name=contract.uses_declared_family or contract.uses_value_family,
        allow_autoregister_meta=contract.uses_autoregister,
    )
    NeedsInput.fail_if(bool(kw_ref), f'`{base.qualname}` {kw_ref}.', NeededInput.PROOF)

    # Ensure no custom __init__/__new__ on non-dataclass ancestors
    for asym in contract.linearized_mro:
        if asym not in index.classes_by_symbol or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        ac = OverlapClass.for_symbol(snapshot, asym)
        if not _has_dataclass_decorator(ac.node) and any(
            isinstance(st, ast.FunctionDef) and st.name in ('__init__', '__new__') for st in ac.node.body
        ):
            raise NeedsInput(f'Ancestor `{ac.qualname}` defines custom `__init__`/`__new__`.', NeededInput.PROOF)

    # Check .__subclasses__() reads on base
    if not contract.uses_value_family and not contract.uses_autoregister:
        if _node_accesses_subclasses_dunder(base.node):
            raise NeedsInput(f'`{base.qualname}` is inspected via `.__subclasses__()`.', NeededInput.PROOF)
        sub_tok = f'{base.facts.simple_name}.__subclasses__'
        for pm in parsed_by_path.values():
            if sub_tok in pm.source:
                raise NeedsInput(f'`{base.qualname}` is inspected via `.__subclasses__()`.', NeededInput.PROOF)

    # Collect candidate direct leaves
    direct_children = sorted(
        (OverlapClass.for_symbol(snapshot, cs) for cs in index.children_by_symbol.get(base.symbol, ()) if cs in index.classes_by_symbol),
        key=lambda c: (c.file_path, c.node.lineno),
    )
    if subclasses:
        wanted = {OverlapClass.require(snapshot, st).symbol for st in subclasses}
        cand_leaves = [c for c in direct_children if c.symbol in wanted]
    else:
        cand_leaves = [c for c in direct_children if not index.children_by_symbol.get(c.symbol)]

    NeedsInput.fail_if(len(cand_leaves) < min_leaves, f'`{base.qualname}` has fewer than {min_leaves} leaf subclasses.', NeededInput.PROOF)

    base_is_dc = _has_dataclass_decorator(base.node)
    base_params = _dataclass_params_for_class(snapshot, base) if base_is_dc else ()
    base_dc_field_names = frozenset(p.name for p in base_params)
    base_mro_syms = frozenset(contract.linearized_mro)

    # Extract leaf parts + classify extra-base mixins
    mi_candidates: list[tuple[_SpecLeafRecord, tuple[_AxisMixinProfile, ...]]] = []
    data_candidates: list[_SpecLeafRecord] = []

    for leaf in cand_leaves:
        if index.children_by_symbol.get(leaf.symbol):
            continue
        l_parsed = parsed_by_path[leaf.file_path]
        parts = _extract_spec_leaf_parts(
            leaf.node,
            l_parsed.source,
            base.facts.simple_name,
            allow_declared_name=contract.uses_declared_family or contract.uses_value_family,
            base_dc_field_names=base_dc_field_names,
            allow_extra_bases=True,
            allow_template_methods=False,
        )
        if parts is None:
            continue
        leaf_attrs, leaf_attr_types, leaf_attr_nodes, leaf_const_methods, dc_overrides, raw_methods, extra_bases, body = parts
        if raw_methods:
            continue
        decl_name = (
            _extract_declared_name(leaf.node, leaf.facts.simple_name, contract.affix, body)  # type: ignore[arg-type]
            if (contract.uses_declared_family or contract.uses_value_family)
            else ''
        )
        # Resolve extra bases to symbols
        resolved_extra_syms: list[str] = []
        extra_ok = True
        for rb in leaf.facts.resolved_base_symbols:
            if rb == base.symbol or rb.rsplit('.', 1)[-1] in ('ABC', 'object'):
                continue
            resolved_extra_syms.append(rb)
        if extra_bases and len(resolved_extra_syms) != len(extra_bases):
            extra_ok = False

        sp_rec = _SpecLeafRecord(
            cls_obj=leaf,
            module_name=l_parsed.module_name,
            declared_name=decl_name,
            class_attrs=leaf_attrs,
            class_attr_types=leaf_attr_types,
            class_attr_nodes=leaf_attr_nodes,
            const_methods=leaf_const_methods,
            dc_default_overrides=dc_overrides,
            raw_methods={},
            extra_base_names=extra_bases,
            extra_base_symbols=tuple(resolved_extra_syms),
        )
        if extra_bases and extra_ok:
            profs: list[_AxisMixinProfile] = []
            for esym in resolved_extra_syms:
                prof = _classify_axis_mixin_snapshot(snapshot, esym, base_mro_syms, parsed_by_path)
                if prof is None:
                    extra_ok = False
                    break
                profs.append(prof)
            if extra_ok and any(p.kind in ('data', 'method') for p in profs):
                mi_candidates.append((sp_rec, tuple(profs)))
            elif extra_ok and all(p.kind == 'marker' for p in profs):
                data_candidates.append(sp_rec)
        elif not extra_bases:
            data_candidates.append(sp_rec)

    # Also include 0-extra-base leaves in mi_candidates when base itself provides defaults for the MI axes (e.g., CurveMetricStyle's OptimizerMetricStyle/DefaultCurveMetricStyle)
    base_mro_attr_names: set[str] = set()
    existing_base_names: set[str] = set(base_dc_field_names)
    for asym in contract.linearized_mro:
        if asym not in index.classes_by_symbol or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        ac = OverlapClass.for_symbol(snapshot, asym)
        for st in ac.node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                base_mro_attr_names.add(st.target.id)
                existing_base_names.add(st.target.id)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                base_mro_attr_names.add(st.targets[0].id)
                existing_base_names.add(st.targets[0].id)
            elif isinstance(st, ast.FunctionDef):
                existing_base_names.add(st.name)

    mode_chosen: Literal['mi_axis_composition', 'data_axis_product']
    mi_axes: tuple[CartesianMiAxisSpec, ...] = ()
    data_axis_a: CartesianDataAxisSpec | None = None
    data_axis_b: CartesianDataAxisSpec | None = None
    data_templates: tuple[CartesianTemplateAttr, ...] = ()
    data_residual_cols: tuple[str, ...] = ()
    chosen_specs: list[_SpecLeafRecord] = []
    leaf_axis_kwargs: list[dict[str, str]] = []
    leaf_markers: list[tuple[str, ...]] = []
    data_leaf_pairs: list[tuple[str, str]] = []
    restated_facts_removed = 0

    # Prefer Mode 1 (mi_axis_composition) when >= min_leaves MI-axis leaves exist!
    if len(mi_candidates) >= min_leaves:
        # Try including plain 0-extra-base sibling leaves too so full collapse works cleanly (e.g., CurveMetricStyle)
        combined_mi = list(mi_candidates) + [(sp, ()) for sp in data_candidates if not sp.extra_base_names]
        combined_mi.sort(key=lambda it: (it[0].cls_obj.file_path, it[0].cls_obj.node.lineno))
        mi_res = _discover_mi_axes_for_leaves(
            snapshot, base, base_mro_syms, parsed_by_path, combined_mi,
            frozenset(existing_base_names), frozenset(base_mro_attr_names),
        )
        if mi_res is None:
            mi_res = _discover_mi_axes_for_leaves(
                snapshot, base, base_mro_syms, parsed_by_path, mi_candidates,
                frozenset(existing_base_names), frozenset(base_mro_attr_names),
            )
            combined_mi = list(mi_candidates)
        if mi_res is not None:
            mi_axes, leaf_axis_kwargs, leaf_markers = mi_res
            chosen_specs = [sp for sp, _ in combined_mi]
            mode_chosen = 'mi_axis_composition'
            # Restated facts saved: each leaf inherits attrs/methods from axes without copying
            restated_facts_removed = sum(
                len(chosen_specs) * (len(ax.post_init_attrs) + len(ax.post_init_fallback_attrs) + len(ax.property_attrs) + len(ax.delegated_methods))
                for ax in mi_axes
            )

    if not chosen_specs:
        # Try Mode 2 (data_axis_product)
        pure_data_specs = [sp for sp in data_candidates if not sp.const_methods]
        NeedsInput.fail_if(
            len(pure_data_specs) < 4,
            f'`{base.qualname}` has neither >= {min_leaves} orthogonal MI-axis leaves nor >= 4 2D data-axis leaves.',
            NeededInput.PROOF,
        )
        attr_order_all: list[str] = []
        for sp in pure_data_specs:
            for an in sp.class_attrs:
                if an not in attr_order_all:
                    attr_order_all.append(an)
        d_res = _discover_data_axis_product(base.facts.simple_name, pure_data_specs, attr_order_all, contract.autoregister_key)
        NeedsInput.fail_if(
            d_res is None,
            f'`{base.qualname}` leaves do not form a compressing 2D functional-dependency Cartesian product.',
            NeededInput.PROOF,
        )
        assert d_res is not None
        data_axis_a, data_axis_b, data_templates, data_leaf_pairs, data_residual_cols, restated_facts_removed = d_res
        chosen_specs = pure_data_specs
        leaf_markers = [() for _ in chosen_specs]
        mode_chosen = 'data_axis_product'

    # Restrict to same-file table placement (or base.file_path)
    leaf_files = {sp.cls_obj.file_path for sp in chosen_specs}
    table_file_path = next(iter(leaf_files)) if len(leaf_files) == 1 else base.file_path
    table_parsed = parsed_by_path[table_file_path]
    is_full_collapse = len(chosen_specs) == len(direct_children) and all(not index.children_by_symbol.get(c.symbol) for c in direct_children)

    # Plan __init_subclass__ hooks & MRO-exact super() ancestor promotions via spec_table_hooks
    attr_order: list[str] = []
    for sp in chosen_specs:
        for an in sp.class_attrs:
            if an not in attr_order:
                attr_order.append(an)
    const_method_order: list[str] = []
    const_method_meta: dict[str, _ConstantMethodDecl] = {}
    for sp in chosen_specs:
        for mn, cm in sp.const_methods.items():
            if mn not in const_method_meta:
                const_method_order.append(mn)
                const_method_meta[mn] = cm

    all_spec_attr_names = (
        frozenset(attr_order)
        | frozenset(ax.field_name for ax in mi_axes)
        | frozenset(an for ax in mi_axes for an in ax.post_init_attrs)
        | frozenset(an for ax in mi_axes for an in ax.post_init_fallback_attrs)
        | frozenset(an for ax in mi_axes for an, _ in ax.property_attrs)
        | frozenset(m.method_name for ax in mi_axes for m in ax.delegated_methods)
    )
    init_subclass_hooks = plan_init_subclass_spec_hooks(
        snapshot,
        base,
        contract.linearized_mro,
        all_spec_attr_names,
        has_declared_name=contract.uses_declared_family or contract.uses_value_family,
    )
    super_hooks = plan_super_ancestor_dual_edits(snapshot, base, contract.linearized_mro, init_subclass_hooks)
    if super_hooks:
        init_subclass_hooks = (*init_subclass_hooks, *super_hooks)
    safe_super = safe_super_methods_for_mro(snapshot, base, contract.linearized_mro, init_subclass_hooks)

    promoted_cms = _plan_promoted_classmethods(
        snapshot,
        base,
        all_spec_attr_names,
        const_method_names=frozenset(const_method_order),
        is_full_collapse=is_full_collapse,
        has_declared_name=contract.uses_declared_family or contract.uses_value_family,
        safe_super_methods=safe_super,
    )

    # Build table mode & scan leaf references across the entire repo
    detach_df = (
        _can_detach_declared_family(snapshot, base, contract, is_full_collapse=is_full_collapse)
        and not any(bool(hp.register_method_name) for hp in init_subclass_hooks)
    )
    prelim_detached_apis = _detached_df_required_apis(snapshot, base, has_leaf_refs=True) if detach_df else frozenset()
    needs_caps = any(bool(ms) for ms in leaf_markers)

    # Build SpecTableLeafPlan records for _run_repo_leaf_scan
    def _build_scan_leaf_plans(include_decl_name: bool) -> list[SpecTableLeafPlan]:
        out: list[SpecTableLeafPlan] = []
        for idx, sp in enumerate(chosen_specs):
            key = _spec_key_for_leaf(sp, base.facts.simple_name, contract.autoregister_key)
            kvs: list[tuple[str, str]] = []
            if include_decl_name and sp.declared_name:
                kvs.append(('declared_name', repr(sp.declared_name)))
            for an in attr_order:
                if an in sp.class_attrs:
                    kvs.append((an, sp.class_attrs[an]))
            if mode_chosen == 'mi_axis_composition':
                for fn, fv in leaf_axis_kwargs[idx].items():
                    kvs.append((fn, fv))
            if needs_caps and leaf_markers[idx]:
                m_tup = ', '.join(leaf_markers[idx]) + (',' if len(leaf_markers[idx]) == 1 else '')
                kvs.append(('capabilities', f'({m_tup})'))
            for mn in const_method_order:
                if mn in sp.const_methods:
                    kvs.append((_const_field_name(mn), sp.const_methods[mn].return_expr_src))
            out.append(SpecTableLeafPlan(leaf=sp, spec_key=key, ctor_kwargs=tuple(kvs), const_attrs=dict(sp.class_attrs)))
        return out

    scan_plans = _build_scan_leaf_plans(contract.uses_value_family or (detach_df and 'declared_name' in prelim_detached_apis))
    table_name = f'_{_upper_snake(base.facts.simple_name)}_SPECS' if base.facts.simple_name.startswith('_') else f'{_upper_snake(base.facts.simple_name)}_SPECS'

    detached_df_apis: frozenset[str] = frozenset()
    if contract.uses_value_family:
        table_mode: _SpecTableMode = _ValueFamilySpecMode(base_name=base.facts.simple_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    elif contract.uses_autoregister:
        table_mode = _AutoRegisterSpecMode(base_name=base.facts.simple_name, root_name=contract.root_name, registry_key_attr=contract.autoregister_key, table_name=table_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    elif detach_df:
        table_mode = _DetachedDeclaredFamilySpecMode(base_name=base.facts.simple_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
        detached_df_apis = _detached_df_required_apis(snapshot, base, has_leaf_refs=ref_scan.has_any_refs)
        if ('declared_name' in detached_df_apis) != ('declared_name' in prelim_detached_apis):
            scan_plans = _build_scan_leaf_plans('declared_name' in detached_df_apis)
    elif contract.uses_declared_family:
        table_mode = _DeclaredFamilySpecMode(base_name=base.facts.simple_name, root_name=contract.root_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    else:
        dict_mode = _DictTableSpecMode(base_name=base.facts.simple_name, table_name=table_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, dict_mode, direct_construct=False)
        if ref_scan.has_runtime_arg_calls:
            table_mode = _DirectConstructSpecMode(base_name=base.facts.simple_name)
            ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=True)
        else:
            NeedsInput.fail_if(not ref_scan.has_any_refs, f'Non-registering `{base.qualname}` leaves have zero references.', NeededInput.SOURCE_CHANGE)
            table_mode = dict_mode

    if ref_scan.unsafe_by_leaf:
        first_leaf, first_reason = next(iter(ref_scan.unsafe_by_leaf.items()))
        raise NeedsInput(f'Cannot factor `{first_leaf}` into `{base.qualname}`: {first_reason}', NeededInput.PROOF)

    # Check __slots__
    slots_delete_spans: list[tuple[int, int]] = []
    for st in base.node.body:
        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__slots__' for t in st.targets):
            if isinstance(st.value, (ast.Tuple, ast.List)) and not st.value.elts:
                slots_delete_spans.append((st.lineno, st.end_lineno or st.lineno))
            else:
                raise NeedsInput(f'`{base.qualname}` declares non-empty `__slots__`.', NeededInput.PROOF)

    base_indent = ' ' * base.node.col_offset
    body_indent = base_indent + '    '
    needs_dc = not base_is_dc
    dc_dec_line = f'{base_indent}@dataclass(frozen=True, kw_only=True)\n'
    collapsed_syms = frozenset(sp.cls_obj.symbol for sp in chosen_specs)
    if needs_dc:
        rel_frozen = rel_mutable = False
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

    base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
    base_bindings.collect_module(base_parsed.syntax_index.module)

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

    field_plans: list[SpecTableFieldPlan] = []
    if detach_df and 'declared_name' in detached_df_apis and 'declared_name' not in base_dc_field_names and 'declared_name' not in base_plain_ann_nodes and 'declared_name' not in base_classvar_nodes:
        field_plans.append(SpecTableFieldPlan(name='declared_name', annotation='str', default_rhs='', is_registry_key=False, replace_line_span=None, delete_assign_spans=()))

    for aname in attr_order:
        if aname in base_dc_field_names:
            continue
        is_reg_key = contract.uses_autoregister and aname == contract.autoregister_key
        b_ann, b_def, _ = _base_mro_attr_annotation_and_default(snapshot, base, contract.linearized_mro, aname)
        if b_ann:
            ann = _safe_ann(b_ann)
        else:
            leaf_anns = list(dict.fromkeys(sp.class_attr_types[aname] for sp in chosen_specs if aname in sp.class_attr_types))
            if len(leaf_anns) == 1:
                ann = _safe_ann(leaf_anns[0])
            elif leaf_anns and all(a.startswith('type[') and a.endswith(']') for a in leaf_anns):
                ann = 'type[object]'
            else:
                ann = 'object'
        cv_st = base_classvar_nodes.get(aname)
        plain_st = base_plain_ann_nodes.get(aname)
        all_supply = all(aname in sp.class_attrs for sp in chosen_specs)

        # For AutoRegisterMeta registry key (e.g. `gguf_value_type = None`), preserve default `None` on base class
        # so AutoRegisterMeta.__new__ skips registering the abstract base class itself!
        if is_reg_key and b_def == 'None':
            del_assigns = tuple(
                (st.lineno, st.end_lineno or st.lineno)
                for st in base.node.body
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname
            )
            opt_ann = f'{ann} | None' if 'None' not in ann else ann
            rep_sp = (cv_st.lineno, cv_st.end_lineno or cv_st.lineno) if cv_st is not None else ((plain_st.lineno, plain_st.end_lineno or plain_st.lineno) if plain_st is not None else None)
            field_plans.append(SpecTableFieldPlan(
                name=aname,
                annotation=opt_ann,
                default_rhs='None',
                is_registry_key=True,
                replace_line_span=rep_sp,
                delete_assign_spans=del_assigns,
            ))
            continue

        if plain_st is not None:
            if b_def:
                def_rhs = _field_default_rhs(b_def, plain_st.value)
                if not is_reg_key and def_rhs == b_def:
                    continue
                field_plans.append(SpecTableFieldPlan(name=aname, annotation=ann, default_rhs='' if is_reg_key else def_rhs, is_registry_key=is_reg_key, replace_line_span=(plain_st.lineno, plain_st.end_lineno or plain_st.lineno), delete_assign_spans=()))
            elif all_supply:
                continue
            else:
                opt_ann = f'{ann} | None' if 'None' not in ann else ann
                field_plans.append(SpecTableFieldPlan(name=aname, annotation=opt_ann, default_rhs='None', is_registry_key=False, replace_line_span=(plain_st.lineno, plain_st.end_lineno or plain_st.lineno), delete_assign_spans=()))
            continue

        del_assigns_list: list[tuple[int, int]] = []
        if b_def:
            def_node = next(
                (
                    st.value for st in base.node.body
                    if (isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id == aname)
                    or (isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname)
                ),
                None,
            )
            def_rhs = _field_default_rhs(b_def, def_node)
            for st in base.node.body:
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and st.targets[0].id == aname:
                    del_assigns_list.append((st.lineno, st.end_lineno or st.lineno))
        elif all_supply and not needs_dc:
            def_rhs = ''
        elif all_supply:
            def_rhs = ''
        else:
            ann = f'{ann} | None' if 'None' not in ann else ann
            def_rhs = 'None'
        rep_sp = (cv_st.lineno, cv_st.end_lineno or cv_st.lineno) if cv_st is not None else None
        field_plans.append(SpecTableFieldPlan(
            name=aname,
            annotation=ann,
            default_rhs=def_rhs,
            is_registry_key=is_reg_key,
            replace_line_span=rep_sp,
            delete_assign_spans=tuple(del_assigns_list),
        ))

    # Add Mode 1 orthogonal MI axis fields
    base_extra_imports: list[str] = []
    for ax in mi_axes:
        field_plans.append(SpecTableFieldPlan(
            name=ax.field_name,
            annotation=ax.type_annotation,
            default_rhs=ax.default_expr,
            is_registry_key=False,
            replace_line_span=None,
            delete_assign_spans=(),
        ))
    if needs_caps:
        field_plans.append(SpecTableFieldPlan(
            name='capabilities',
            annotation='tuple[type, ...]',
            default_rhs='()',
            is_registry_key=False,
            replace_line_span=None,
            delete_assign_spans=(),
        ))

    # Constant-return leaf method overrides (e.g. CurveMetricStyle.format_label)
    base_fn_by_name = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
    const_method_plans: list[SpecTableConstMethodPlan] = []
    const_needs_dual = False
    for mn in const_method_order:
        meta = const_method_meta[mn]
        fname = _const_field_name(mn)
        ret_ann_clean = _safe_ann(meta.return_type_src) if meta.return_type_src else 'object'
        ret_sig = f' -> {ret_ann_clean}' if meta.return_type_src else ''
        bfn = base_fn_by_name.get(mn)
        base_is_cm = bfn is not None and any(_decorator_name(d) == 'classmethod' for d in bfn.decorator_list)
        base_def_decl = _extract_constant_method_decl(bfn, base_parsed.source) if (bfn is not None and not _fn_is_abstract(bfn)) else None
        base_has_concrete_non_const = bfn is not None and not _fn_is_abstract(bfn) and base_def_decl is None
        if base_has_concrete_non_const and bfn is not None:
            fline = f'{body_indent}{fname}: {ret_ann_clean} | None = None\n'
            fb_lines = _render_concrete_base_const_fallback(bfn, fname, body_indent)
            NeedsInput.fail_if(fb_lines is None, f'Cannot generate spec-field guard on concrete `{base.qualname}.{mn}`.', NeededInput.PROOF)
            assert fb_lines is not None
            # Compact single-return base fallback into one ternary return when <=118c (saves ~45c)
            if (
                len(fb_lines) == 4
                and fb_lines[1].strip() == f'if self.{fname} is not None:'
                and fb_lines[2].strip() == f'return self.{fname}'
                and fb_lines[3].strip().startswith('return ')
            ):
                orig_ret = fb_lines[3].strip()[len('return '):]
                tern = f'{body_indent}    return self.{fname} if self.{fname} is not None else {orig_ret}\n'
                if len(tern) <= _MAX_EMITTED_LINE_LEN + 1:
                    fb_lines = (fb_lines[0], tern)
            if not is_full_collapse and base_is_cm:
                mlines: tuple[str, ...] = (f'{body_indent}@_DualMethod\n', *fb_lines)
                const_needs_dual = True
            else:
                mlines = fb_lines
        else:
            if base_def_decl is not None:
                fline = f'{body_indent}{fname}: {ret_ann_clean} = {base_def_decl.return_expr_src}\n'
            else:
                fline = f'{body_indent}{fname}: {ret_ann_clean} | None = None\n'
            if meta.kind == 'property' and not meta.has_extra_params:
                mlines = (f'{body_indent}@property\n', f'{body_indent}def {mn}(self){ret_sig}: return self.{fname}\n')
            elif not is_full_collapse and (base_is_cm or meta.kind == 'classmethod'):
                mlines = (f'{body_indent}@_DualMethod\n', f'{body_indent}def {mn}({meta.args_src}){ret_sig}: return self.{fname}\n')
                const_needs_dual = True
            else:
                mlines = (f'{body_indent}def {mn}({meta.args_src}){ret_sig}: return self.{fname}\n',)
        rep_sp = (bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno, bfn.end_lineno or bfn.lineno) if bfn is not None else None
        const_method_plans.append(SpecTableConstMethodPlan(
            name=mn, kind=meta.kind, field_name=fname, field_line=fline, method_lines=mlines, replace_base_span=rep_sp,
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
            has_leaf_refs=ref_scan.has_any_refs,
        )
        if emit_df_helpers and contract.declared_family_root is not None
        else frozenset()
    )

    # Build final CartesianCellSpec list
    cells: list[CartesianCellSpec] = []
    for idx, lp in enumerate(scan_plans):
        if mode_chosen == 'data_axis_product':
            ak, bk = data_leaf_pairs[idx]
            res_vals = tuple((c, lp.leaf.class_attrs[c]) for c in data_residual_cols)
            cells.append(CartesianCellSpec(
                leaf=lp.leaf,
                spec_key=lp.spec_key,
                ctor_kwargs=lp.ctor_kwargs,
                data_a_key=ak,
                data_b_key=bk,
                residual_values=res_vals,
            ))
        else:
            cells.append(CartesianCellSpec(
                leaf=lp.leaf,
                spec_key=lp.spec_key,
                ctor_kwargs=lp.ctor_kwargs,
            ))

    # Order fields cleanly (non-default before default for appended fields)
    appended_fplans = [fp for fp in field_plans if fp.replace_line_span is None]
    inplace_fplans = [fp for fp in field_plans if fp.replace_line_span is not None]
    appended_fplans.sort(key=lambda fp: bool(fp.default_rhs))
    ordered_field_plans = tuple((*inplace_fplans, *appended_fplans))

    # Compute exact constructor field order for Mode 2
    data_ctor_field_order = tuple(fp.name for fp in ordered_field_plans)

    # Detach header edit if detaching DeclaredFamily
    detach_header_edit: tuple[int, int, str] | None = None
    prune_df_import = False
    if detach_df:
        new_bases = [ast.unparse(b) for b in base.node.bases if base_simple_name(b) != DeclaredFamily.__name__]
        base_hdr = f"class {base.facts.simple_name}({', '.join(new_bases)}):" if new_bases else f'class {base.facts.simple_name}:'
        hdr_end = base.node.body[0].lineno - 1
        detach_header_edit = (base.node.lineno, hdr_end, f'{base_indent}{base_hdr}\n')
        prune_df_import = not any(
            isinstance(st, ast.ClassDef) and st.name != base.facts.simple_name and any(base_simple_name(b) == DeclaredFamily.__name__ for b in st.bases)
            for st in base_parsed.syntax_index.module.body
        )

    # Check if any axis class lives in another module and needs importing into base.file_path
    for ax in mi_axes:
        for mname in ax.member_exprs:
            if mname not in base_bindings.all_bound:
                # Find defining module in index
                for sym, cls_f in index.classes_by_symbol.items():
                    if cls_f.simple_name == mname and cls_f.module_name != base_parsed.module_name:
                        imp_line = f'from {cls_f.module_name} import {mname}'
                        if imp_line not in base_extra_imports:
                            base_extra_imports.append(imp_line)
                        break

    _, base_end_line = _class_line_bounds(base.node)
    extra_dep_exprs: list[str] = []
    for ax in mi_axes:
        extra_dep_exprs.extend(ax.member_exprs)
    table_insert_line = _compute_table_insert_line(table_parsed, cells, extra_dep_exprs, base_end_line, base.file_path)
    table_indent = ' ' * cells[0].leaf.cls_obj.node.col_offset if cells else ''

    needs_dual = const_needs_dual or any(bool(pm.decorator_replacement) for pm in promoted_cms) or any(bool(hp.ancestor_dual_edits) for hp in init_subclass_hooks)
    needs_cv = emit_df_helpers or (detach_header_edit is not None)

    chosen_syms = {c.leaf.cls_obj.symbol for c in cells}
    surviving_same_file_lines = [
        c.node.lineno for c in direct_children
        if c.symbol not in chosen_syms and c.file_path == table_file_path
    ]
    collapsed_same_file_lines = [
        c.leaf.cls_obj.node.lineno for c in cells
        if c.leaf.cls_obj.file_path == table_file_path
    ]
    specs_before_super = bool(
        collapsed_same_file_lines
        and surviving_same_file_lines
        and min(collapsed_same_file_lines) < min(surviving_same_file_lines)
    )

    return CartesianFamilyPlan(
        mode=mode_chosen,
        base=base,
        contract=contract,
        table_mode=table_mode,
        table_file_path=table_file_path,
        table_parsed=table_parsed,
        table_insert_line=table_insert_line,
        table_indent=table_indent,
        cells=tuple(cells),
        mi_axes=mi_axes,
        data_axis_a=data_axis_a,
        data_axis_b=data_axis_b,
        data_templates=data_templates,
        data_ctor_field_order=data_ctor_field_order,
        data_cell_residual_cols=data_residual_cols,
        field_plans=ordered_field_plans,
        const_methods=tuple(const_method_plans),
        promoted_classmethods=promoted_cms,
        init_subclass_hooks=init_subclass_hooks,
        ref_scan=ref_scan,
        base_type_ann_edits=(),
        module_type_ann_edits={},
        slots_delete_spans=tuple(slots_delete_spans),
        needs_dataclass_decorator=needs_dc,
        dc_decorator_line=dc_dec_line,
        needs_field_import=needs_field_imp,
        needs_classvar_import=needs_cv,
        needs_capabilities_field=needs_caps,
        needs_dual_method_class=needs_dual,
        emit_df_root_helpers=emit_df_helpers,
        df_root_apis=df_root_apis,
        detach_header_edit=detach_header_edit,
        detached_df_apis=detached_df_apis,
        prune_declared_family_import=prune_df_import,
        table_extra_imports=(),
        base_extra_imports=tuple(base_extra_imports),
        is_full_collapse=is_full_collapse,
        specs_before_super=specs_before_super,
        restated_facts_removed=restated_facts_removed,
    )


def _render_mode1_table_lines(plan: CartesianFamilyPlan) -> tuple[str, ...]:
    """Render Mode 1 (`mi_axis_composition`) compact `<=118c` spec registrations (auto-selecting packed tuple loop when shorter)."""
    bname = plan.base.facts.simple_name
    indent = plan.table_indent

    # Option A: direct per-cell `Base(k=v, ...)` entries
    entries: list[tuple[str, str]] = []
    for cell in plan.cells:
        kw_str = ', '.join(f'{k}={v}' for k, v in cell.ctor_kwargs)
        entries.append((cell.spec_key, f'{bname}({kw_str})'))
    raw_direct = plan.table_mode.render_table_lines(indent, entries)
    direct_lines: list[str] = []
    for ln in raw_direct:
        direct_lines.extend(_wrap_call_line(indent, ln))

    if len(plan.cells) < 3:
        return tuple(direct_lines)

    # Option B: packed typed tuple comprehension with default-fill for sparse optional columns
    # Collect column order & default RHS for every kwarg appearing across cells
    col_order: list[str] = []
    col_vals: dict[str, list[str | None]] = {}
    for cell in plan.cells:
        for k, _ in cell.ctor_kwargs:
            if k not in col_vals:
                col_order.append(k)
                col_vals[k] = []
    for cell in plan.cells:
        kw_map = dict(cell.ctor_kwargs)
        for k in col_order:
            col_vals[k].append(kw_map.get(k))

    # Build known default RHS map from field_plans and const_methods
    default_rhs_by_col: dict[str, str] = {fp.name: fp.default_rhs for fp in plan.field_plans if fp.default_rhs}
    for cm in plan.const_methods:
        if ' = ' in cm.field_line:
            default_rhs_by_col[cm.field_name] = cm.field_line.rsplit(' = ', 1)[1].strip()

    # Verify every optional column has a known default RHS
    can_pack = True
    use_none_sentinel: dict[str, bool] = {}
    for k in col_order:
        vals = col_vals[k]
        if any(v is None for v in vals):
            if k not in default_rhs_by_col:
                can_pack = False
                break
            def_rhs = default_rhs_by_col[k]
            # Use compact `None` sentinel when shorter than default and no cell passes literal `None`
            can_sentinel = (
                def_rhs != 'None'
                and len(def_rhs) > 6
                and not any(v == 'None' for v in vals if v is not None)
                and 'field(' not in def_rhs
            )
            use_none_sentinel[k] = can_sentinel
        else:
            use_none_sentinel[k] = False

    if not can_pack or not col_order:
        return tuple(direct_lines)

    need_sk = isinstance(plan.table_mode, (_DeclaredFamilySpecMode, _DictTableSpecMode))
    tuple_vars: list[str] = ['_sk'] if need_sk else []
    ctor_parts: list[str] = []
    for idx, k in enumerate(col_order):
        vname = f'_v{idx}'
        tuple_vars.append(vname)
        if use_none_sentinel[k]:
            ctor_parts.append(f'{k}={default_rhs_by_col[k]} if {vname} is None else {vname}')
        else:
            ctor_parts.append(f'{k}={vname}')
    ctor_expr = f"{bname}({', '.join(ctor_parts)})"
    var_lhs = ', '.join(tuple_vars)

    row_items: list[str] = []
    for ci, cell in enumerate(plan.cells):
        elems: list[str] = [repr(cell.spec_key)] if need_sk else []
        for k in col_order:
            v = col_vals[k][ci]
            if v is None:
                elems.append('None' if use_none_sentinel[k] else default_rhs_by_col[k])
            else:
                elems.append(v)
        row_items.append(elems[0] if len(elems) == 1 else f"({', '.join(elems)})")

    packed_lines: list[str] = []
    if isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        packed_lines.append(f'{indent}{bname}.register_specs(*(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    (_sk, {ctor_expr})\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}        ', f'{indent}        {ri},\n'))
        packed_lines.append(f'{indent}    )\n')
        packed_lines.append(f'{indent}))\n')
    elif isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
        packed_lines.append(f'{indent}{bname}._specs = tuple(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}        ', f'{indent}        {ri},\n'))
        packed_lines.append(f'{indent}    )\n')
        packed_lines.append(f'{indent})\n')
    elif isinstance(plan.table_mode, _ValueFamilySpecMode):
        packed_lines.append(f'{indent}{bname}.register_all(tuple(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}        ', f'{indent}        {ri},\n'))
        packed_lines.append(f'{indent}    )\n')
        packed_lines.append(f'{indent}))\n')
    elif isinstance(plan.table_mode, _AutoRegisterSpecMode):
        root_name = plan.table_mode.root_name
        key_attr = plan.table_mode.registry_key_attr
        if key_attr not in col_order:
            return tuple(direct_lines)
        key_v = f'_v{col_order.index(key_attr)}'
        packed_lines.append(f'{indent}for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent}):\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {root_name}.__registry__[{key_v}] = {ctor_expr}\n'))
    else:
        tname = plan.table_mode.table_name if isinstance(plan.table_mode, _DictTableSpecMode) else f'_{_upper_snake(bname)}_SPECS'
        packed_lines.append(f'{indent}{tname} = {{\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    _sk: {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}        ', f'{indent}        {ri},\n'))
        packed_lines.append(f'{indent}    )\n')
        packed_lines.append(f'{indent}}}\n')

    # Also try a flat top-level loop for `_DeclaredFamilySpecMode` (`for ... in (...): Base.register_specs((_sk, Base(...)))`)
    # which saves 4 spaces of indentation per wrapped row line!
    if isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        loop_lines: list[str] = [f'{indent}for {var_lhs} in (\n']
        for ri in row_items:
            loop_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        loop_lines.append(f'{indent}):\n')
        loop_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {bname}.register_specs((_sk, {ctor_expr}))\n'))
        if sum(len(l) for l in loop_lines) < sum(len(l) for l in packed_lines):
            packed_lines = loop_lines

    if sum(len(l) for l in packed_lines) < sum(len(l) for l in direct_lines):
        return tuple(packed_lines)
    return tuple(direct_lines)


def _render_mode2_table_lines(plan: CartesianFamilyPlan) -> tuple[str, ...]:
    """Render Mode 2 (`data_axis_product`) O(M + N) orthogonal axis tables + compact cell loop (`<=118c`)."""
    assert plan.data_axis_a is not None and plan.data_axis_b is not None
    bname = plan.base.facts.simple_name
    indent = plan.table_indent
    ax_a = plan.data_axis_a
    ax_b = plan.data_axis_b
    lines: list[str] = []

    def _is_identity_axis(ax: CartesianDataAxisSpec) -> bool:
        return len(ax.attr_names) == 1 and all(_unquote_str_expr(vals[0]) == k for k, vals in ax.entries)

    a_identity = _is_identity_axis(ax_a)
    b_identity = _is_identity_axis(ax_b)

    def _emit_axis_dict(ax: CartesianDataAxisSpec, is_ident: bool) -> None:
        if not ax.attr_names or is_ident:
            return
        if len(ax.attr_names) == 1:
            items = [f'{k!r}: {vals[0]}' for k, vals in ax.entries]
        else:
            items = [f"{k!r}: ({', '.join(vals)})" for k, vals in ax.entries]
        one = f"{indent}{ax.var_name} = {{{', '.join(items)}}}\n"
        if len(one) <= _MAX_EMITTED_LINE_LEN + 1:
            lines.append(one)
        else:
            lines.append(f'{indent}{ax.var_name} = {{\n')
            lines.extend(_pack_table_items(indent, items))
            lines.append(f'{indent}}}\n')

    _emit_axis_dict(ax_a, a_identity)
    _emit_axis_dict(ax_b, b_identity)

    # Build variable bindings per cell tuple: (_sk if needed and not derivable, _a, _b, *residual_vars)
    need_spec_key = isinstance(plan.table_mode, (_DeclaredFamilySpecMode, _DetachedDeclaredFamilySpecMode, _DictTableSpecMode))
    res_cols = plan.data_cell_residual_cols
    need_a_var = bool(ax_a.attr_names) or ax_a.uses_key_as_code
    need_b_var = bool(ax_b.attr_names) or ax_b.uses_key_as_code

    # Check if `spec_key` itself is an exact string template of `(data_a_key, data_b_key)` (e.g. `f'{_a}_{_b}'`)
    sk_expr = '_sk'
    store_sk_in_tuple = need_spec_key
    if need_spec_key and need_a_var and need_b_var:
        sk_tmpl = _synthesize_exact_string_template('spec_key', [(c.data_a_key, c.data_b_key, c.spec_key) for c in plan.cells])
        if sk_tmpl is not None:
            sk_expr = (
                f"f'{sk_tmpl.prefix}{{_a}}{sk_tmpl.mid}{{_b}}{sk_tmpl.suffix}'"
                if sk_tmpl.order == 'ab'
                else f"f'{sk_tmpl.prefix}{{_b}}{sk_tmpl.mid}{{_a}}{sk_tmpl.suffix}'"
            )
            store_sk_in_tuple = False

    tuple_vars: list[str] = []
    if store_sk_in_tuple:
        tuple_vars.append('_sk')
    if need_a_var:
        tuple_vars.append('_a')
    if need_b_var:
        tuple_vars.append('_b')
    for rc in res_cols:
        tuple_vars.append(f'_{rc}')

    cell_items: list[str] = []
    for cell in plan.cells:
        elems: list[str] = []
        if store_sk_in_tuple:
            elems.append(repr(cell.spec_key))
        if need_a_var:
            elems.append(repr(cell.data_a_key))
        if need_b_var:
            elems.append(repr(cell.data_b_key))
        res_dict = dict(cell.residual_values)
        for rc in res_cols:
            elems.append(res_dict[rc])
        if len(elems) == 1:
            cell_items.append(elems[0])
        else:
            cell_items.append(f"({', '.join(elems)})")

    # Build kwarg expressions for Base(...)
    val_expr_by_col: dict[str, str] = {}
    for i, c in enumerate(ax_a.attr_names):
        if a_identity:
            val_expr_by_col[c] = '_a'
        else:
            val_expr_by_col[c] = f'{ax_a.var_name}[_a]' if len(ax_a.attr_names) == 1 else f'{ax_a.var_name}[_a][{i}]'
    for i, c in enumerate(ax_b.attr_names):
        if b_identity:
            val_expr_by_col[c] = '_b'
        else:
            val_expr_by_col[c] = f'{ax_b.var_name}[_b]' if len(ax_b.attr_names) == 1 else f'{ax_b.var_name}[_b][{i}]'
    for rc in res_cols:
        val_expr_by_col[rc] = f'_{rc}'
    for tmpl in plan.data_templates:
        a_expr = '_a'
        b_expr = val_expr_by_col[ax_b.key_var.lstrip('_')] if ax_b.key_var != '_b' and ax_b.key_var.lstrip('_') in val_expr_by_col else '_b'
        f_expr = f"f'{tmpl.prefix}{{{a_expr}}}{tmpl.mid}{{{b_expr}}}{tmpl.suffix}'" if tmpl.order == 'ab' else f"f'{tmpl.prefix}{{{b_expr}}}{tmpl.mid}{{{a_expr}}}{tmpl.suffix}'"
        val_expr_by_col[tmpl.attr_name] = f_expr

    ctor_args: list[str] = []
    for fname in plan.data_ctor_field_order:
        if fname == 'declared_name' and isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
            ctor_args.append(f'declared_name={sk_expr}')
        elif fname in val_expr_by_col:
            ctor_args.append(f'{fname}={val_expr_by_col[fname]}')
    ctor_expr = f"{bname}({', '.join(ctor_args)})"
    var_lhs = ', '.join(tuple_vars)

    if isinstance(plan.table_mode, _AutoRegisterSpecMode):
        root_name = plan.table_mode.root_name
        key_attr = plan.table_mode.registry_key_attr
        lines.append(f'{indent}for {var_lhs} in (\n')
        lines.extend(_pack_table_items(indent, cell_items, force_trailing_comma=True))
        lines.append(f'{indent}):\n')
        reg_stmt = f'{indent}    {root_name}.__registry__[{val_expr_by_col[key_attr]}] = {ctor_expr}\n'
        lines.extend(_wrap_call_line(f'{indent}    ', reg_stmt))
    elif isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        lines.append(f'{indent}{bname}.register_specs(*(\n')
        item_expr = f'{indent}    ({sk_expr}, {ctor_expr})\n'
        lines.extend(_wrap_call_line(f'{indent}    ', item_expr))
        lines.append(f'{indent}    for {var_lhs} in (\n')
        lines.extend(_pack_table_items(f'{indent}    ', cell_items, force_trailing_comma=True))
        lines.append(f'{indent}    )\n')
        lines.append(f'{indent}))\n')
    elif isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
        lines.append(f'{indent}{bname}._specs = tuple(\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        lines.append(f'{indent}    for {var_lhs} in (\n')
        lines.extend(_pack_table_items(f'{indent}    ', cell_items, force_trailing_comma=True))
        lines.append(f'{indent}    )\n')
        lines.append(f'{indent})\n')
    elif isinstance(plan.table_mode, _ValueFamilySpecMode):
        lines.append(f'{indent}{bname}.register_all(tuple(\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        lines.append(f'{indent}    for {var_lhs} in (\n')
        lines.extend(_pack_table_items(f'{indent}    ', cell_items, force_trailing_comma=True))
        lines.append(f'{indent}    )\n')
        lines.append(f'{indent}))\n')
    else:
        tname = plan.table_mode.table_name if isinstance(plan.table_mode, _DictTableSpecMode) else f'_{_upper_snake(bname)}_SPECS'
        lines.append(f'{indent}{tname} = {{\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {sk_expr}: {ctor_expr}\n'))
        lines.append(f'{indent}    for {var_lhs} in (\n')
        lines.extend(_pack_table_items(f'{indent}    ', cell_items, force_trailing_comma=True))
        lines.append(f'{indent}    )\n')
        lines.append(f'{indent}}}\n')
    return tuple(lines)


def render_cartesian_family_edits(
    snapshot: CodemodSourceSnapshot,
    plan: CartesianFamilyPlan,
    *,
    rationale: str = '',
) -> tuple[NominalSourceEdit, ...]:
    """Emit all physical source edits from `CartesianFamilyPlan` with strict zero-laundering, compression & <=118c gates."""
    base = plan.base
    parsed_by_path: dict[str, ParsedModule] = {m.file_path: m for m in snapshot.parsed_modules}
    base_parsed = parsed_by_path[base.file_path]
    base_src_lines = base_parsed.source.splitlines()
    base_indent = ' ' * base.node.col_offset
    body_indent = base_indent + '    '
    use_rationale = rationale or f'Factor {len(plan.cells)} Cartesian leaf subclasses of `{base.qualname}` via `{plan.mode}`.'

    edits: list[NominalSourceEdit] = []

    # 1. Delete collapsed leaf ClassDefs and emit factored table at `table_insert_line`
    table_lines = _render_mode1_table_lines(plan) if plan.mode == 'mi_axis_composition' else _render_mode2_table_lines(plan)
    leaf_lines_by_file: dict[str, set[int]] = defaultdict(set)
    table_emitted = False

    # Group deletions per file
    del_spans_by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for cell in plan.cells:
        ls, le = _class_line_bounds(cell.leaf.cls_obj.node)
        del_spans_by_file[cell.leaf.cls_obj.file_path].append((ls, le))
        leaf_lines_by_file[cell.leaf.cls_obj.file_path].update(range(ls, le + 1))

    for fp, spans in sorted(del_spans_by_file.items()):
        spans.sort()
        # Extend deletions to absorb trailing blank lines between consecutive deleted classes
        f_lines = parsed_by_path[fp].source.splitlines()
        for i, (ls, le) in enumerate(spans):
            ext_end = le
            while ext_end < len(f_lines) and not f_lines[ext_end].strip():
                if i + 1 < len(spans) and ext_end + 1 >= spans[i + 1][0]:
                    ext_end += 1
                    continue
                if ext_end - le < 2:
                    ext_end += 1
                else:
                    break
            if fp == plan.table_file_path and not table_emitted and ls <= plan.table_insert_line <= ext_end:
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=fp, start_line=ls, end_line=ext_end, replacement_lines=(*table_lines, '\n'), rationale=use_rationale,
                ))
                table_emitted = True
            else:
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=fp, start_line=ls, end_line=ext_end, replacement_lines=(), rationale=use_rationale,
                ))

    if not table_emitted:
        t_lines = plan.table_parsed.source.splitlines()
        ins_line = min(max(plan.table_insert_line, 1), len(t_lines))
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=plan.table_file_path,
            start_line=ins_line,
            end_line=ins_line,
            replacement_lines=(f'{t_lines[ins_line - 1]}\n', '\n', *table_lines),
            rationale=use_rationale,
        ))

    # 2. Base class edits (fields, axis binding __post_init__, properties, delegated methods, promoted classmethods, hooks)
    base_raw_spans: list[tuple[int, int, tuple[str, ...]]] = []
    for ds, de in plan.slots_delete_spans:
        base_raw_spans.append((ds, de, ()))

    added_fields: list[str] = []
    added_methods: list[str] = []
    for fp_spec in plan.field_plans:
        f_line = (
            f'{body_indent}{fp_spec.name}: {fp_spec.annotation} = {fp_spec.default_rhs}\n'
            if fp_spec.default_rhs
            else f'{body_indent}{fp_spec.name}: {fp_spec.annotation}\n'
        )
        if len(f_line.rstrip('\n')) > _MAX_EMITTED_LINE_LEN and ' | ' in fp_spec.annotation and fp_spec.annotation.startswith('type[') and fp_spec.annotation.endswith(']'):
            inner_u = fp_spec.annotation[5:-1]
            u_parts = [u.strip() for u in inner_u.split(' | ')]
            f_lines_tup: tuple[str, ...] = (
                f'{body_indent}{fp_spec.name}: type[\n',
                *(f'{body_indent}    {u}{" |" if idx < len(u_parts) - 1 else ""}\n' for idx, u in enumerate(u_parts)),
                f'{body_indent}] = {fp_spec.default_rhs}\n' if fp_spec.default_rhs else f'{body_indent}]\n',
            )
        else:
            f_lines_tup = (f_line,)
        for ds, de in fp_spec.delete_assign_spans:
            base_raw_spans.append((ds, de, ()))
        if fp_spec.replace_line_span is not None:
            base_raw_spans.append((fp_spec.replace_line_span[0], fp_spec.replace_line_span[1], f_lines_tup))
        else:
            added_fields.extend(f_lines_tup)

    # Mode 1 axis bindings (__post_init__ + @property + delegated methods)
    post_init_by_axis: list[tuple[str, tuple[str, ...]]] = []
    post_init_fallbacks: list[tuple[str, str]] = []
    for ax in plan.mi_axes:
        if ax.post_init_attrs:
            post_init_by_axis.append((ax.field_name, ax.post_init_attrs))
        for an in ax.post_init_fallback_attrs:
            post_init_fallbacks.append((an, ax.field_name))
        for an, ann in ax.property_attrs:
            added_methods.extend((
                f'{body_indent}@property\n',
                *_wrap_call_line(body_indent, f'{body_indent}def {an}(self) -> {ann}: return self.{ax.field_name}.{an}\n'),
            ))
        for dm in ax.delegated_methods:
            ret_s = f' -> {dm.return_ann}' if dm.return_ann else ''
            one = f'{body_indent}def {dm.method_name}({dm.params_sig}){ret_s}: return self.{dm.axis_field_name}.{dm.method_name}({dm.call_args})\n'
            if len(one) <= _MAX_EMITTED_LINE_LEN + 1:
                mlines: tuple[str, ...] = (one,)
            else:
                mlines = (
                    *_wrap_call_line(body_indent, f'{body_indent}def {dm.method_name}({dm.params_sig}){ret_s}:\n'),
                    *_wrap_call_line(f'{body_indent}    ', f'{body_indent}    return self.{dm.axis_field_name}.{dm.method_name}({dm.call_args})\n'),
                )
            if dm.replace_base_span is not None:
                base_raw_spans.append((dm.replace_base_span[0], dm.replace_base_span[1], mlines))
            else:
                added_methods.extend(mlines)

    for cm in plan.const_methods:
        added_fields.append(cm.field_line)
        if cm.replace_base_span is not None:
            base_raw_spans.append((cm.replace_base_span[0], cm.replace_base_span[1], cm.method_lines))
        else:
            added_methods.extend(cm.method_lines)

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
            parsed_by_path, plan.init_subclass_hooks, base=base, rationale=use_rationale,
        )
        edits.extend(hook_edits)
        added_methods.extend(hook_base_lines)

    has_register_hook = any(bool(hp.register_method_name) for hp in plan.init_subclass_hooks)
    if post_init_by_axis or post_init_fallbacks or (has_register_hook and plan.detach_header_edit is not None):
        pi_lines: list[str] = []
        total_pi = sum(len(attrs) for _, attrs in post_init_by_axis)
        if total_pi >= 2:
            bind_lhs: list[str] = []
            bind_rhs: list[str] = []
            tuple_entries: list[str] = []
            for idx, (afield, attrs) in enumerate(post_init_by_axis):
                if len(attrs) >= 2:
                    var = f'_a{idx}'
                    bind_lhs.append(var)
                    bind_rhs.append(f'self.{afield}')
                    for an in attrs:
                        tuple_entries.append(f'({an!r}, {var}.{an})')
                else:
                    an = attrs[0]
                    tuple_entries.append(f'({an!r}, self.{afield}.{an})')
            if bind_lhs:
                pi_lines.append(f"{body_indent}    {', '.join(bind_lhs)} = {', '.join(bind_rhs)}\n")
            pi_lines.append(f'{body_indent}    for _k, _v in (\n')
            pi_lines.extend(_pack_table_items(f'{body_indent}    ', tuple_entries))
            pi_lines.append(f'{body_indent}    ):\n')
            pi_lines.append(f'{body_indent}        object.__setattr__(self, _k, _v)\n')
        elif total_pi == 1:
            afield, attrs = post_init_by_axis[0]
            pi_lines.append(f'{body_indent}    object.__setattr__(self, {attrs[0]!r}, self.{afield}.{attrs[0]})\n')
        for fb_an, fb_ax in post_init_fallbacks:
            fb_line = f'{body_indent}    if self.{fb_an} is None: object.__setattr__(self, {fb_an!r}, self.{fb_ax}.{fb_an})\n'
            if len(fb_line) <= _MAX_EMITTED_LINE_LEN + 1:
                pi_lines.append(fb_line)
            else:
                pi_lines.append(f'{body_indent}    if self.{fb_an} is None:\n')
                pi_lines.append(f'{body_indent}        object.__setattr__(self, {fb_an!r}, self.{fb_ax}.{fb_an})\n')
        if has_register_hook and plan.detach_header_edit is not None:
            pi_lines.append(f'{body_indent}    self._register_spec()\n')
        if len(pi_lines) == 1 and len(f'{body_indent}def __post_init__(self) -> None: {pi_lines[0].strip()}\n') <= _MAX_EMITTED_LINE_LEN + 1:
            added_methods.append(f'{body_indent}def __post_init__(self) -> None: {pi_lines[0].strip()}\n')
        else:
            added_methods.append(f'{body_indent}def __post_init__(self) -> None:\n')
            added_methods.extend(pi_lines)

    # Capability-preserving `members_with(c)` checking MI axis classes + marker capabilities!
    def _render_cap_gen_lines(gen_indent: str, specs_ref: str, extra_cond: str, pred_exprs: Sequence[str]) -> tuple[str, ...]:
        pred = f"(isinstance(m, c) or {' or '.join(pred_exprs)})" if pred_exprs else 'isinstance(m, c)'
        full = f'{gen_indent}*(m for _, m in {specs_ref} if {extra_cond} and {pred}),\n'
        if len(full) <= _MAX_EMITTED_LINE_LEN + 1:
            return (full,)
        if not pred_exprs:
            return (
                f'{gen_indent}*(m for _, m in {specs_ref}\n',
                f'{gen_indent}    if {extra_cond} and isinstance(m, c)),\n',
            )
        one_pred = f"{gen_indent}    isinstance(m, c) or {' or '.join(pred_exprs)})),\n"
        if len(f'{gen_indent}*(m for _, m in {specs_ref} if {extra_cond} and (\n') <= _MAX_EMITTED_LINE_LEN + 1 and len(one_pred) <= _MAX_EMITTED_LINE_LEN + 1:
            return (
                f'{gen_indent}*(m for _, m in {specs_ref} if {extra_cond} and (\n',
                one_pred,
            )
        cond_lines: list[str] = [f'{gen_indent}    if {extra_cond} and (\n', f'{gen_indent}        isinstance(m, c)\n']
        for pe in pred_exprs:
            cond_lines.append(f'{gen_indent}        or {pe}\n')
        cond_lines.append(f'{gen_indent}    )),\n')
        return (f'{gen_indent}*(m for _, m in {specs_ref}\n', *cond_lines)

    axis_check_exprs = [f'issubclass(m.{ax.field_name}, c)' for ax in plan.mi_axes]
    if plan.needs_capabilities_field:
        axis_check_exprs.append('any(issubclass(x, c) for x in m.capabilities)')
    cap_pred = f"(isinstance(m, c) or {' or '.join(axis_check_exprs)})" if axis_check_exprs else 'isinstance(m, c)'

    root_added_lines: list[str] = []
    df_root = plan.contract.declared_family_root
    hook_replay_stmt = '; s._register_spec()' if has_register_hook else ''
    if plan.detach_header_edit is not None:
        bname = base.facts.simple_name
        added_methods.append(f'{body_indent}_specs: ClassVar[tuple[{bname}, ...]] = ()\n')
        if 'members_with' in plan.detached_df_apis:
            mw_det = f'{body_indent}    return tuple(m for m in cls._specs if {cap_pred})\n'
            if len(mw_det) <= _MAX_EMITTED_LINE_LEN + 1:
                det_body: tuple[str, ...] = (mw_det,)
            else:
                det_body = (
                    f'{body_indent}    return tuple(\n',
                    f'{body_indent}        m for m in cls._specs\n',
                    f'{body_indent}        if {cap_pred}\n',
                    f'{body_indent}    )\n',
                )
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def members_with(cls, c: type) -> tuple[{bname}, ...]:\n',
                *det_body,
            ))
        if 'member_named' in plan.detached_df_apis:
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def member_named(cls, n: str) -> {bname}:\n',
                f'{body_indent}    if (m := next((m for m in cls._specs if m.declared_name == n), None)) is None:\n',
                f'{body_indent}        raise ValueError(n)\n',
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
        specs_ref = 'cls._specs' if df_root.symbol == base.symbol else f'{ro_name}._specs'
        ro_preds: list[str] = (
            ['any(issubclass(x, c) for x in m.capabilities)']
            if (plan.needs_capabilities_field and df_root.symbol != base.symbol)
            else (axis_check_exprs if df_root.symbol == base.symbol else [])
        )
        reg_body = f"{ro_indent}    for k, s in specs: object.__setattr__(s, 'declared_name', k){hook_replay_stmt}; {specs_ref}.append((k, s))\n"
        if len(reg_body) > _MAX_EMITTED_LINE_LEN + 1:
            reg_lines: tuple[str, ...] = (
                f'{ro_indent}    for k, s in specs:\n',
                f"{ro_indent}        object.__setattr__(s, 'declared_name', k){hook_replay_stmt}\n",
                f'{ro_indent}        {specs_ref}.append((k, s))\n',
            )
        else:
            reg_lines = (reg_body,)
        target_buf.extend((
            f'{ro_indent}_specs: ClassVar[list[tuple[str, {ro_name}]]] = []\n',
            *((f'{ro_indent}capabilities: ClassVar[tuple[type, ...]] = ()\n',) if plan.needs_capabilities_field and df_root.symbol != base.symbol and not _class_body_has_binding(df_root.node, 'capabilities') else ()),
            f'{ro_indent}@classmethod\n',
            f'{ro_indent}def register_specs(cls, *specs: tuple[str, {ro_name}]) -> None:\n',
            *reg_lines,
        ))
        if '__call__' in plan.df_root_apis:
            target_buf.append(f'{ro_indent}def __call__(self) -> {ro_name}: return self\n')
        if 'members_with' in plan.df_root_apis:
            ro_cap_check = f"(isinstance(m, c) or {' or '.join(ro_preds)})" if ro_preds else 'isinstance(m, c)'
            if plan.specs_before_super:
                mw_line = f'{ro_indent}    return (*(m for _, m in {specs_ref} if isinstance(m, cls) and {ro_cap_check}), *super().members_with(c))\n'
                mw_multi: tuple[str, ...] = (
                    f'{ro_indent}    return (\n',
                    *_render_cap_gen_lines(f'{ro_indent}        ', specs_ref, 'isinstance(m, cls)', ro_preds),
                    f'{ro_indent}        *super().members_with(c),\n',
                    f'{ro_indent}    )\n',
                )
            else:
                mw_line = f'{ro_indent}    return (*super().members_with(c), *(m for _, m in {specs_ref} if isinstance(m, cls) and {ro_cap_check}))\n'
                mw_multi = (
                    f'{ro_indent}    return (\n',
                    f'{ro_indent}        *super().members_with(c),\n',
                    *_render_cap_gen_lines(f'{ro_indent}        ', specs_ref, 'isinstance(m, cls)', ro_preds),
                    f'{ro_indent}    )\n',
                )
            target_buf.extend((
                f'{ro_indent}@classmethod\n',
                f'{ro_indent}def members_with(cls, c: type) -> tuple[object, ...]:\n',
                *((mw_line,) if len(mw_line) <= _MAX_EMITTED_LINE_LEN + 1 else mw_multi),
            ))
        if 'member_named' in plan.df_root_apis:
            mn_line = f'{ro_indent}    return next((m for k, m in {specs_ref} if isinstance(m, cls) and k == n), None) or super().member_named(n)\n'
            target_buf.extend((
                f'{ro_indent}@classmethod\n',
                f'{ro_indent}def member_named(cls, n: str) -> object:\n',
                *(
                    (mn_line,)
                    if len(mn_line) <= _MAX_EMITTED_LINE_LEN + 1
                    else (
                        f'{ro_indent}    m = next((s for k, s in {specs_ref} if isinstance(s, cls) and k == n), None)\n',
                        f'{ro_indent}    return m if m is not None else super().member_named(n)\n',
                    )
                ),
            ))
        if df_root.symbol != base.symbol and plan.mi_axes and 'members_with' in plan.df_root_apis:
            added_methods.extend((
                f'{body_indent}@classmethod\n',
                f'{body_indent}def members_with(cls, c: type) -> tuple[object, ...]:\n',
                f'{body_indent}    return (\n',
                f'{body_indent}        *super().members_with(c),\n',
                *_render_cap_gen_lines(f'{body_indent}        ', f'{ro_name}._specs', 'isinstance(m, cls) and not isinstance(m, c)', axis_check_exprs),
                f'{body_indent}    )\n',
            ))

    dual_class_lines: tuple[str, ...] = (
        (
            'class _DualMethod:\n',
            '    def __init__(self, f): self._f = f\n',
            '    def __get__(self, o, c=None): return self._f.__get__(c if o is None else o)\n',
        )
        if plan.needs_dual_method_class and not hook_dual_in_base_file
        else ()
    )

    tail_add = tuple((*added_fields, *added_methods))
    if plan.detach_header_edit is not None:
        dh_s, dh_e, dh_line = plan.detach_header_edit
        wrapped_dh = _wrap_call_line(base_indent, dh_line)
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=base.file_path,
            start_line=dh_s,
            end_line=dh_e,
            replacement_lines=(*dual_class_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), *wrapped_dh),
            rationale=use_rationale,
        ))
    elif plan.needs_dataclass_decorator or dual_class_lines:
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=base.file_path,
            start_line=base_start,
            end_line=base_start,
            replacement_lines=(*dual_class_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), f'{base_src_lines[base_start - 1]}\n'),
            rationale=use_rationale,
        ))

    merged_tail = False
    for s_l, e_l, rlines in sorted(base_raw_spans):
        if tail_add and s_l <= base_end <= e_l:
            rlines = (*rlines, *tail_add)
            merged_tail = True
        edits.append(SourceSpanEdit.from_replacement_lines(file_path=base.file_path, start_line=s_l, end_line=e_l, replacement_lines=rlines, rationale=use_rationale))
    if tail_add and not merged_tail:
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=base.file_path, start_line=base_end, end_line=base_end, replacement_lines=(f'{base_src_lines[base_end - 1]}\n', *tail_add), rationale=use_rationale,
        ))

    if root_added_lines and df_root is not None and df_root.symbol != base.symbol:
        _, r_end = _class_line_bounds(df_root.node)
        r_parsed = parsed_by_path[df_root.file_path]
        r_src_lines = r_parsed.source.splitlines()
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=df_root.file_path, start_line=r_end, end_line=r_end, replacement_lines=(f'{r_src_lines[r_end - 1]}\n', *root_added_lines), rationale=use_rationale,
        ))
        rb = _bindings_for_parsed_module(r_parsed, r_parsed.module_name, df_root.file_path)
        rb.collect_module(r_parsed.syntax_index.module)
        if 'ClassVar' not in rb.all_bound:
            edits.extend(_merge_or_append_import_lines_edits(
                df_root.file_path, r_parsed.source, r_parsed.syntax_index.module, rb.import_nodes,
                ('from typing import ClassVar',), frozenset(leaf_lines_by_file.get(df_root.file_path, ())), use_rationale,
            ))

    # Base file imports
    base_skip_imp_lines = set(leaf_lines_by_file.get(base.file_path, ()))
    if plan.prune_declared_family_import:
        pruned_df_edits, pruned_df_lines = _prune_dropped_import_edits(base.file_path, base_parsed.source, base_parsed.syntax_index.module, frozenset({DeclaredFamily.__name__}), use_rationale)
        edits.extend(pruned_df_edits)
        base_skip_imp_lines.update(pruned_df_lines)
    base_bindings = _bindings_for_parsed_module(base_parsed, base_parsed.module_name, base.file_path)
    base_bindings.collect_module(base_parsed.syntax_index.module)
    base_add_imps: list[str] = list(plan.base_extra_imports)
    dc_imp_names: list[str] = []
    if plan.needs_dataclass_decorator and 'dataclass' not in base_bindings.all_bound:
        dc_imp_names.append('dataclass')
    if plan.needs_field_import and 'field' not in base_bindings.all_bound:
        dc_imp_names.append('field')
    if dc_imp_names:
        base_add_imps.append(f"from dataclasses import {', '.join(dc_imp_names)}")
    if plan.needs_classvar_import and (df_root is None or df_root.symbol == base.symbol or plan.detach_header_edit is not None) and 'ClassVar' not in base_bindings.all_bound:
        base_add_imps.append('from typing import ClassVar')
    if base_add_imps:
        edits.extend(_merge_or_append_import_lines_edits(
            base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes,
            tuple(dict.fromkeys(base_add_imps)), frozenset(base_skip_imp_lines), use_rationale,
        ))

    # 3. Consumer rewrites & import/export pruning
    generated_edits_count = len(edits)
    all_leaf_names = frozenset(c.leaf.cls_obj.facts.simple_name for c in plan.cells)
    touched_consumer_files = set(plan.ref_scan.edits_by_file) | set(plan.module_type_ann_edits) | set(plan.ref_scan.needs_table_import_files) | set(plan.ref_scan.needs_base_import_files) | {plan.table_file_path}
    for fp in sorted(touched_consumer_files):
        pm = parsed_by_path[fp]
        skip_lns = set(leaf_lines_by_file.get(fp, ()))
        if fp == base.file_path:
            skip_lns.update(in_base_ref_lines)
        combined = list(plan.ref_scan.edits_by_file.get(fp, ())) + list(plan.module_type_ann_edits.get(fp, ()))
        if combined:
            edits.extend(_coalesce_line_span_edits(fp, pm.source, combined, frozenset(skip_lns), use_rationale))
        if fp != plan.table_file_path:
            pe, pl = _prune_dropped_import_edits(fp, pm.source, pm.syntax_index.module, all_leaf_names, use_rationale)
            edits.extend(pe)
            skip_lns.update(pl)
        edits.extend(_prune_all_exports_edits(fp, pm.syntax_index.module, all_leaf_names, use_rationale))
        need_t = fp in plan.ref_scan.needs_table_import_files
        need_b = fp in plan.ref_scan.needs_base_import_files
        if need_t or need_b:
            cb = _bindings_for_parsed_module(pm, pm.module_name, fp)
            cb.collect_module(pm.syntax_index.module)
            add_imps = [
                line for line in plan.table_mode.extra_imports_for_consumer(base_parsed.module_name, plan.table_parsed.module_name, need_table=need_t, need_base=need_b)
                if line.rsplit(' import ', 1)[-1].strip() not in cb.all_bound
            ]
            if add_imps:
                edits.extend(_merge_or_append_import_lines_edits(fp, pm.source, pm.syntax_index.module, cb.import_nodes, tuple(add_imps), frozenset(skip_lns), use_rationale))

    # 4. Hard gates: zero laundering, strictly negative net LOC & net chars, and 0 >200c generated lines
    phys_edits = cast(Sequence[PhysicalSourceEdit], edits)
    _assert_line_lengths(phys_edits[:generated_edits_count])
    _check_zero_laundering_and_compression(snapshot.sources_by_file_path, phys_edits, base.qualname, len(plan.cells))
    return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class FactorCartesianFamilyOperation(RepositorySourceReprovedOperation):
    """Factor a Cartesian M x N family (orthogonal MI axes or 2D functional-dependency data axes) into M + N owners with zero shims."""

    subclasses: tuple[SourceRewriteTarget, ...] = ()
    min_leaves: int = 3

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        plan = plan_cartesian_family_factor(snapshot, self.target, subclasses=self.subclasses, min_leaves=self.min_leaves)
        return render_cartesian_family_edits(
            snapshot,
            plan,
            rationale=self.rationale_text(f'Factor {len(plan.cells)} Cartesian leaf subclasses of `{plan.base.qualname}` via `{plan.mode}`.'),
        )


def factor_cartesian_family_operation(
    file_path: str,
    class_qualname: str,
    *,
    subclasses: Sequence[tuple[str, str]] = (),
    min_leaves: int = 3,
) -> FactorCartesianFamilyOperation:
    return FactorCartesianFamilyOperation(
        target=SourceRewriteTarget(file_path=file_path, qualname=class_qualname),
        subclasses=tuple(SourceRewriteTarget(file_path=fp, qualname=qn) for fp, qn in subclasses),
        min_leaves=min_leaves,
    )


__all__ = (
    'CartesianAxisMethodSpec',
    'CartesianCellSpec',
    'CartesianDataAxisSpec',
    'CartesianFactorCandidate',
    'CartesianFamilyPlan',
    'CartesianMiAxisSpec',
    'CartesianTemplateAttr',
    'FactorCartesianFamilyOperation',
    'factor_cartesian_family_operation',
    'is_cartesian_axis_mixin_ast',
    'plan_cartesian_family_factor',
    'render_cartesian_family_edits',
    'screen_data_axis_product_attrs',
)
