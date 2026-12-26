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
import builtins
import io
import re
import tokenize
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, cast

from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import SubclassTargetedDynamicLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, ParsedModule
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    PhysicalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.compound_classitis import split_camel_tokens
from nominal_refactor_advisor.class_overlap import _DualMethod
from nominal_refactor_advisor.declared_family import DeclaredFamily
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import init_subclass_is_non_enumerating
from nominal_refactor_advisor.refactors.collapse_protocol import _has_dataclass_decorator
from nominal_refactor_advisor.refactors.hollow_enum_collapse import _fast_source_segment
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
    _DECLARED_FAMILY_NAMES,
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
    _ancestor_init_subclass_is_non_enumerating,
    _annotation_is_classvar_or_initvar,
    _base_mro_attr_annotation_and_default,
    _bindings_for_parsed_module,
    _can_detach_declared_family,
    _check_zero_laundering_and_compression,
    _class_body_has_binding,
    _class_has_dataclass_flag,
    _class_keyword_refusal_reason,
    _class_line_bounds,
    _coalesce_line_span_edits,
    _collect_type_base_annotation_edits,
    _const_field_name,
    _dataclass_params_for_class,
    _detached_df_required_apis,
    _df_root_required_apis,
    _extract_affix_keyword,
    _extract_constant_method_decl,
    _extract_declared_name,
    _extract_spec_leaf_parts,
    _fn_is_abstract,
    _merge_or_append_import_lines_edits,
    _open_extension_ancestor_refusal_reason,
    _pack_table_items,
    _plan_promoted_classmethods,
    _prune_dropped_import_edits,
    _render_concrete_base_const_fallback,
    _run_repo_leaf_scan,
    _snapshot_modules_by_token,
    _spec_key_for_leaf,
    _upper_snake,
)
from nominal_refactor_advisor.refactors.spec_table_hooks import (
    AncestorDualMethodEdit,
    InitSubclassSpecHookPlan,
    _ancestor_dual_ready_methods,
    _classmethod_is_dual_safe,
    _collect_ancestor_dual_method_edits,
    is_default_falsy_kwarg_noop_init_subclass,
    is_replayable_init_subclass_ast,
    plan_init_subclass_spec_hooks,
    plan_super_ancestor_dual_edits,
    render_init_subclass_hook_edits,
    safe_super_methods_for_mro,
)
from nominal_refactor_advisor.semantic_match import as_ast, base_simple_name, is_load_context, name_id

_MAX_EMITTED_LINE_LEN = 118
_CARTESIAN_IMPLICIT_BUILTINS: frozenset[str] = _IMPLICIT_BUILTINS | frozenset(dir(builtins))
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
_SKIP_DUAL_CM_NAMES: frozenset[str] = frozenset({
    'register_specs',
    'members_with',
    'member_named',
    'names',
    'register_all',
    'composed',
})
_UNSAFE_DUAL_DUNDERS: frozenset[str] = frozenset({
    '__name__',
    '__qualname__',
    '__mro__',
    '__subclasses__',
    '__bases__',
    '__dict__',
})


_QUOTE_CHARS: tuple[str, str] = ('"', "'")
_CLASSVAR_PREFIXES: tuple[str, str] = ('ClassVar[', 'typing.ClassVar[')
_TRIVIAL_BASE_NAMES: tuple[str, str] = ('ABC', 'object')
_IMPORT_STMT_TYPES = (ast.Import, ast.ImportFrom)
_FUNC_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True, slots=True)
class _RootLookupDeclaredFamilySpecMode(_DeclaredFamilySpecMode):
    """DeclaredFamily spec mode routing lookup and registration through a shorter root class (e.g. `LossTerm`)."""

    root_module: str

    def lookup_expr(self, key: str) -> str:
        return f'{self.root_name}.member_named({key!r})'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        prefix = f'{indent}{self.base_name}.register_specs('
        repl = f'{indent}{self.root_name}.register_specs('
        return tuple(
            line.replace(prefix, repl, 1) if line.startswith(prefix) else line
            for line in super().render_table_lines(indent, entries)
        )

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        out: list[str] = []
        if need_table:
            out.append(f'from {self.root_module} import {self.root_name}')
        if need_base and self.base_name != self.root_name:
            out.append(f'from {base_module} import {self.base_name}')
        return out




@dataclass(frozen=True, slots=True)
class _IndexedDetachedSpecMode(_DetachedDeclaredFamilySpecMode):
    """Detached DeclaredFamily spec mode indexing `Base._specs[i]` when zero name-based lookups exist."""

    index_by_key: Mapping[str, int]

    def lookup_expr(self, key: str) -> str:
        return f'{self.base_name}._specs[{self.index_by_key[key]}]'


@dataclass(frozen=True, slots=True)
class _IndexedTupleSpecMode(_SpecTableMode):
    """Compact tuple table `TABLE = (Base(...), ...)` with `TABLE[i]` lookup for non-registering families."""

    base_name: str
    table_name: str
    index_by_key: Mapping[str, int]

    def lookup_expr(self, key: str) -> str:
        return f'{self.table_name}[{self.index_by_key[key]}]'

    def render_table_lines(self, indent: str, entries: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        ctors = [ctor for _, ctor in entries]
        single = f"{indent}{self.table_name} = ({', '.join(ctors)}{',' if len(ctors) == 1 else ''})\n"
        if len(single) <= _MAX_EMITTED_LINE_LEN + 1:
            return (single,)
        return (
            f'{indent}{self.table_name} = (\n',
            *_pack_table_items(indent, ctors, force_trailing_comma=True),
            f'{indent})\n',
        )

    def extra_imports_for_consumer(self, base_module: str, table_module: str, *, need_table: bool, need_base: bool) -> list[str]:
        out: list[str] = []
        if need_table:
            out.append(f'from {table_module} import {self.table_name}')
        if need_base:
            out.append(f'from {base_module} import {self.base_name}')
        return out


def _classmethod_calls_cls_ctor(fn: ast.FunctionDef) -> bool:
    """Return True iff `@classmethod` `fn` instantiates `cls(...)` directly."""
    if not fn.args.args:
        return False
    cls_p = fn.args.args[0].arg
    for n in ast.walk(fn):
        match n:
            case ast.Call(func=ast.Name(id=fid)) if fid == cls_p:
                return True
    return False


def _module_transitively_imports(
    parsed_by_mod: Mapping[str, ParsedModule],
    start_mod: str,
    target_mod: str,
) -> bool:
    """Return True if `start_mod` directly or transitively imports `target_mod` at module top level."""
    if start_mod == target_mod:
        return True
    visited: set[str] = {start_mod}
    queue: list[str] = [start_mod]
    while queue:
        cur = queue.pop()
        pm = parsed_by_mod.get(cur)
        if pm is None:
            continue
        for st in pm.syntax_index.module.body:
            deps: list[str] = []
            match st:
                case ast.Import(names=aliases):
                    deps.extend(al.name for al in aliases)
                case ast.ImportFrom(level=0, module=str() as mod_name, names=aliases) if mod_name:
                    deps.append(mod_name)
                    for al in aliases:
                        if al.name != '*':
                            cand_sub = f'{mod_name}.{al.name}'
                            if cand_sub in parsed_by_mod:
                                deps.append(cand_sub)
            for dep in deps:
                if dep == target_mod:
                    return True
                if dep in parsed_by_mod and dep not in visited:
                    visited.add(dep)
                    queue.append(dep)
    return False


def _plan_extra_base_dual_classmethods(
    base: OverlapClass,
    *,
    already_promoted: frozenset[str],
    const_method_names: frozenset[str],
    safe_super_methods: frozenset[str],
    ancestor_dual_names: frozenset[str],
) -> tuple[SpecTablePromotedClassmethodPlan, ...]:
    """Promote remaining `base` `@classmethod`s that return/pass `cls`, call `super().<safe>()`, or transitively call dual methods."""
    cms: dict[str, ast.FunctionDef] = {}
    for st in base.node.body:
        if not isinstance(st, ast.FunctionDef) or st.name.startswith('__') or st.name in _SKIP_DUAL_CM_NAMES or st.name in already_promoted or st.name in const_method_names:
            continue
        if not st.args.args:
            continue
        decs = [_decorator_name(d) for d in st.decorator_list]
        if decs.count('classmethod') == 1 and not (set(decs) - {'classmethod', 'override'}):
            cms[st.name] = st
    if not cms:
        return ()

    def _fn_triggers(fn: ast.FunctionDef, known_dual: set[str]) -> bool:
        cls_p = fn.args.args[0].arg
        parent_by_id: dict[int, ast.AST] = {}
        for par in ast.walk(fn):
            for ch in ast.iter_child_nodes(par):
                parent_by_id[id(ch)] = par
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Call) and name_id(n.value.func) == 'super' and not n.value.args and not n.value.keywords and n.attr in safe_super_methods:
                return True
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cls_p and n.attr in known_dual:
                return True
            if isinstance(n, ast.Name) and n.id == cls_p and is_load_context(n.ctx):
                p_node = parent_by_id.get(id(n))
                if not (isinstance(p_node, ast.Attribute) and p_node.value is n) and not (isinstance(p_node, ast.Call) and p_node.func is n):
                    return True
        return False

    def _fn_is_dual_safe(fn: ast.FunctionDef) -> bool:
        cls_p = fn.args.args[0].arg
        parent_by_id: dict[int, ast.AST] = {}
        for par in ast.walk(fn):
            for ch in ast.iter_child_nodes(par):
                parent_by_id[id(ch)] = par
        for n in ast.walk(fn):
            if isinstance(n, ast.Call) and name_id(n.func) == 'super':
                p_sup = parent_by_id.get(id(n))
                if n.args or n.keywords or not (isinstance(p_sup, ast.Attribute) and p_sup.value is n and p_sup.attr in safe_super_methods):
                    return False
            if isinstance(n, ast.Name) and n.id == cls_p and is_load_context(n.ctx):
                p_cls = parent_by_id.get(id(n))
                if isinstance(p_cls, ast.Attribute) and p_cls.value is n and p_cls.attr in _UNSAFE_DUAL_DUNDERS:
                    return False
                if isinstance(p_cls, ast.Call) and p_cls.func is n:
                    return False
        return True

    known_dual: set[str] = set(already_promoted) | set(const_method_names) | set(ancestor_dual_names) | {'selection_key', 'declared_name'}
    selected: list[str] = []
    selected_set: set[str] = set(already_promoted) | set(const_method_names)
    changed = True
    while changed:
        changed = False
        for mname, fn in cms.items():
            if mname in selected_set:
                continue
            if _fn_triggers(fn, known_dual) and _fn_is_dual_safe(fn):
                known_dual.add(mname)
                selected_set.add(mname)
                selected.append(mname)
                changed = True

    out: list[SpecTablePromotedClassmethodPlan] = []
    for mname in selected:
        fn = cms[mname]
        cm_dec = next(d for d in fn.decorator_list if _decorator_name(d) == 'classmethod')
        dec_indent = ' ' * fn.col_offset
        out.append(SpecTablePromotedClassmethodPlan(
            name=mname,
            decorator_delete_span=(cm_dec.lineno, cm_dec.end_lineno or cm_dec.lineno),
            text_edits=(),
            decorator_replacement=(f'{dec_indent}@_DualMethod\n',),
        ))
    return tuple(out)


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
        if raw[i:i + 3] in _TRIPLE_QUOTE_TOKENS:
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


def _split_plain_string_chunks(val: str, avail: int) -> list[str]:
    chunks: list[str] = []
    pos = 0
    n = len(val)
    while pos < n:
        hi = min(n, pos + avail)
        while hi > pos + 1 and len(repr(val[pos:hi])) > avail + 2:
            hi -= 1
        if hi < n:
            sp = val.rfind(' ', pos + 1, hi)
            if sp > pos + 8:
                hi = sp + 1
        chunks.append(repr(val[pos:hi]))
        pos = hi
    return chunks


def _wrap_string_literal_line(indent: str, text: str, *, max_width: int = _MAX_EMITTED_LINE_LEN) -> tuple[str, ...] | None:
    """If `text` is a single string/f-string literal or `kw='...'` / `kw=f'...'` exceeding `max_width`, split cleanly."""
    raw = text.rstrip('\n')
    stripped = raw.strip()
    trailing = ',' if stripped.endswith(',') else ''
    core = stripped[:-1].rstrip() if trailing else stripped
    kw_prefix = ''
    def _is_str_start(txt: str) -> bool:
        return bool(txt) and (txt[0] in _QUOTE_CHARS or (len(txt) >= 2 and txt[0].lower() in {'f', 'r'} and txt[1] in _QUOTE_CHARS))

    if core and not _is_str_start(core) and '=' in core:
        lhs, rhs = core.split('=', 1)
        lhs_s, rhs_s = lhs.strip(), rhs.strip()
        if lhs_s.isidentifier() and _is_str_start(rhs_s):
            kw_prefix = f'{lhs_s}='
            core = rhs_s
    if not _is_str_start(core):
        return None
    try:
        node = ast.parse(core, mode='eval').body
    except SyntaxError:
        return None
    actual_indent = raw[: len(raw) - len(raw.lstrip(' '))] or indent
    chunk_indent = f'{actual_indent}    ' if kw_prefix else actual_indent
    avail = max_width - len(chunk_indent) - 4  # room for quotes + trailing comma
    if avail < 24:
        return None
    chunks: list[str] = []
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        chunks = _split_plain_string_chunks(node.value, avail)
    elif isinstance(node, ast.JoinedStr):
        # Split JoinedStr into valid adjacent plain string + single-interpolation f-string chunks
        pieces: list[str] = []
        for part in node.values:
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pieces.extend(_split_plain_string_chunks(part.value, avail))
            elif isinstance(part, ast.FormattedValue):
                pieces.append(ast.unparse(ast.JoinedStr(values=[part])))
            else:
                return None
        cur = ''
        for p in pieces:
            if not cur:
                cur = p
            elif len(cur) + 1 + len(p) <= avail + 2:
                cur = f'{cur} {p}'
            else:
                chunks.append(cur)
                cur = p
        if cur:
            chunks.append(cur)
    else:
        return None
    if len(chunks) <= 1:
        return None
    if kw_prefix:
        return (
            f'{actual_indent}{kw_prefix}(\n',
            *(f'{chunk_indent}{ch}\n' for ch in chunks),
            f'{actual_indent}){trailing}\n',
        )
    out: list[str] = []
    for idx, ch in enumerate(chunks):
        suf = trailing if idx == len(chunks) - 1 else ''
        out.append(f'{actual_indent}{ch}{suf}\n')
    return tuple(out)


def _wrap_single_arg_call_string(actual_indent: str, raw: str, *, max_width: int = _MAX_EMITTED_LINE_LEN) -> tuple[str, ...]:
    """Wrap a single-argument call/tuple like `Clause('...long...')` or `Clause(f'...long...')`."""
    lpar = raw.find('(')
    rpar = raw.rfind(')')
    if lpar < 0 or rpar <= lpar + 1:
        return ()
    head = raw[: lpar + 1]
    inner = raw[lpar + 1 : rpar].strip()
    tail = raw[rpar:]
    inner_indent = actual_indent + '    '
    wrapped_inner = _wrap_string_literal_line(inner_indent, f'{inner_indent}{inner}', max_width=max_width)
    return (f'{head}\n', *wrapped_inner, f'{actual_indent}{tail}\n') if wrapped_inner else ()


def _wrap_call_line(indent: str, text: str, *, max_width: int = _MAX_EMITTED_LINE_LEN) -> tuple[str, ...]:
    """Recursively wrap emitted Python lines to stay <= `max_width` chars (0 >200c lines)."""
    raw = text.rstrip('\n')
    if len(raw) <= max_width:
        return (raw + '\n',)
    actual_indent = raw[: len(raw) - len(raw.lstrip(' '))] or indent
    if (str_wrapped := _wrap_string_literal_line(actual_indent, raw, max_width=max_width)):
        return str_wrapped
    inner_indent = actual_indent + '    '

    # Prefer delimiter group on RHS of a top-level assignment `lhs = rhs(...)`
    rhs_start = _split_top_level_assign_rhs(raw)
    found = _find_delimiter_splits(raw, rhs_start) if rhs_start else None
    if not found:
        found = _find_delimiter_splits(raw, 0)
    if not found:
        if (single_wrapped := _wrap_single_arg_call_string(actual_indent, raw, max_width=max_width)):
            return single_wrapped
        return (raw + '\n',)

    open_pos, close_pos, splits = found
    # Special compact form for 2-tuple `('key', Call(a=1, b=2, ...))` — wrap inside `Call(...)` directly!
    if raw[open_pos] == '(' and len(splits) == 1:
        second_start = splits[0] + 1
        while second_start < close_pos and raw[second_start] == ' ':
            second_start += 1
        nested = _find_delimiter_splits(raw, second_start)
        if nested and nested[1] < close_pos and len(raw[: nested[0] + 1]) <= max_width:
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


_TRIPLE_QUOTE_TOKENS = ('"""', "'''")


def _is_unparenthesized_from_import(stripped: str) -> bool:
    return stripped.startswith('from ') and ' import ' in stripped and '(' not in stripped


def _split_long_string_tokens_in_line(raw: str, *, max_width: int = 180) -> tuple[str, ...]:
    if len(raw) <= max_width:
        return (f'{raw}\n',)
    indent = raw[: len(raw) - len(raw.lstrip(' '))]
    cont_indent = f'{indent}    '
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(raw).readline))
    except tokenize.TokenError:
        return (f'{raw}\n',)
    str_toks = [
        t for t in toks
        if t.type == tokenize.STRING
        and t.start[0] == 1
        and t.end[0] == 1
        and (t.end[1] - t.start[1]) >= 80
        and not t.string.lstrip('rRbBuUfF').startswith(_TRIPLE_QUOTE_TOKENS)
        and not any(ch in t.string[:3].lower() for ch in ('f', 'b'))
    ]
    if not str_toks:
        return (f'{raw}\n',)
    tok = max(str_toks, key=lambda t: t.end[1] - t.start[1])
    try:
        val = str(ast.literal_eval(tok.string))
    except (SyntaxError, ValueError):
        return (f'{raw}\n',)
    if len(val) < 60:
        return (f'{raw}\n',)
    chunk_len = max(40, max_width - len(cont_indent) - 16)
    chunks = [repr(val[i : i + chunk_len]) for i in range(0, len(val), chunk_len)]
    if len(chunks) <= 1:
        return (f'{raw}\n',)
    prefix = raw[: tok.start[1]]
    suffix = raw[tok.end[1] :]
    need_parens = not (prefix.rstrip().endswith('(') and suffix.lstrip().startswith(')'))
    open_p = '(' if need_parens else ''
    close_p = ')' if need_parens else ''
    out = [f'{prefix}{open_p}{chunks[0]}\n']
    for ch in chunks[1:-1]:
        out.append(f'{cont_indent}{ch}\n')
    out.append(f'{cont_indent}{chunks[-1]}{close_p}{suffix}\n')
    return tuple(out)


def _wrap_overlong_generated_line(line: str, *, HardLimit: int = 200, target_width: int = 180) -> tuple[str, ...]:
    raw = line.rstrip('\n')
    if len(raw) <= HardLimit:
        return (f'{raw}\n',)
    indent = raw[: len(raw) - len(raw.lstrip(' '))]
    if _is_unparenthesized_from_import(raw.lstrip()):
        mod_part, names_part = raw.lstrip().split(' import ', 1)
        return _wrap_call_line(indent, f'{indent}{mod_part} import ({names_part})\n', max_width=target_width)
    if raw.lstrip().startswith(('def ', 'async def ')) and ': return ' in raw:
        head_part, ret_part = raw.split(': return ', 1)
        wrapped_h = _wrap_call_line(indent, f'{head_part}:\n', max_width=target_width)
        wrapped_r = _wrap_call_line(f'{indent}    ', f'{indent}    return {ret_part}\n', max_width=target_width)
        cand_lines = (*wrapped_h, *wrapped_r)
    else:
        cand_lines = _wrap_call_line(indent, f'{raw}\n', max_width=target_width)
    final_lines: list[str] = []
    for cl in cand_lines:
        craw = cl.rstrip('\n')
        if len(craw) > HardLimit:
            final_lines.extend(_split_long_string_tokens_in_line(craw, max_width=target_width))
        else:
            final_lines.append(cl)
    return tuple(final_lines)


def _wrap_overlong_generated_edits(edits: list[NominalSourceEdit], count: int, *, max_width: int = 200) -> None:
    phys_list = cast(list[PhysicalSourceEdit], edits)
    for idx in range(min(count, len(phys_list))):
        ed = phys_list[idx]
        if ed.start_line <= ed.end_line and any(len(ln.rstrip('\n')) > max_width for ln in ed.replacement_lines):
            wrapped_lines = tuple(
                wl
                for ln in ed.replacement_lines
                for wl in (_wrap_overlong_generated_line(ln, HardLimit=max_width) if len(ln.rstrip('\n')) > max_width else (ln,))
            )
            edits[idx] = SourceSpanEdit.from_replacement_lines(
                file_path=ed.file_path,
                start_line=ed.start_line,
                end_line=ed.end_line,
                replacement_lines=wrapped_lines,
                rationale=ed.rationale,
            )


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
    mode: Literal['mi_axis_composition', 'data_axis_product', 'marker_capability_lattice']
    axis_summary: str
    restated_facts_removed: int
    command: str
    step: tuple[str, ...]


@dataclass(frozen=True)
class _AxisMixinProfile:
    """Static classification of one orthogonal extra-base mixin."""

    symbol: str
    simple_name: str
    kind: Literal['marker', 'data', 'method', 'coop_classmethod', 'coop_stateful_instance']
    root_symbol: str
    root_simple_name: str
    own_attrs: Mapping[str, tuple[str, str]]  # attr -> (default_src, ann_src)
    own_methods: Mapping[str, tuple[ast.FunctionDef, Literal['classmethod', 'staticmethod', 'instance'], str]]  # name -> (fn, mkind, file_path)
    mro_symbols: tuple[str, ...]
    instance_state_attrs: frozenset[str] = frozenset()
    needs_owner_methods: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CartesianCooperativeStepEdit:
    """In-place rewrite of a mixin `@classmethod` to a typed `_step_*` method taking `owner: Base` (and `_acc` when cooperative)."""

    file_path: str
    mixin_symbol: str
    root_symbol: str
    orig_method_name: str
    step_method_name: str
    replace_span: tuple[int, int]
    replacement_lines: tuple[str, ...]
    root_insert_line: int
    root_method_lines: tuple[str, ...]


@dataclass(frozen=True)
class CartesianCooperativeMethodSpec:
    """Typed cooperative reduction method generated on `Base` over an ordered axis tuple."""

    method_name: str
    kind: Literal['classmethod_step', 'instance_and', 'instance_pipe', 'instance_override_tuple']
    axis_field_name: str
    root_simple_name: str
    params_sig: str
    call_args: str
    return_ann: str
    seed_expr: str
    step_method_name: str
    threaded_param_name: str = ''
    tuple_default_elem1: str = ''
    replace_base_span: tuple[int, int] | None = None


@dataclass(frozen=True)
class CartesianAxisMethodSpec:
    """Typed delegating method generated on `Base` for a non-cooperative axis mixin method."""

    method_name: str
    params_sig: str
    call_args: str
    return_ann: str
    axis_field_name: str
    replace_base_span: tuple[int, int] | None
    call_kind: Literal['classmethod_direct', 'instance_unbound', 'classmethod_step'] = 'classmethod_direct'
    step_method_name: str = ''


@dataclass(frozen=True)
class CartesianMiAxisSpec:
    """One orthogonal MI axis preserved as an O(1) owner class (or ordered tuple of owners) on `Base`."""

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
    is_tuple_axis: bool = False
    is_stateful_tuple: bool = False
    cooperative_methods: tuple[CartesianCooperativeMethodSpec, ...] = ()
    cooperative_step_edits: tuple[CartesianCooperativeStepEdit, ...] = ()
    static_default_fields: tuple[tuple[str, str, str], ...] = ()


@dataclass(frozen=True)
class CartesianTemplateAttr:
    """100%-exact string template deriving a cell attribute from `(axis_a_code, axis_b_code)`."""

    attr_name: str
    prefix: str
    mid: str
    suffix: str
    order: Literal['ab', 'ba']


@dataclass(frozen=True)
class CartesianPerAxisTemplateAttr:
    """Per-axis string template or common prefix/suffix decomposition stored O(M) on Axis A."""

    attr_name: str
    kind: Literal['axis_b_exact', 'axis_b_residual', 'prefix_residual']
    pre_col_idx: int  # index in Axis A value tuple
    suf_col_idx: int  # index in Axis A value tuple, or -1 if `const_suffix` is shared
    const_mid: str
    const_suffix: str


@dataclass(frozen=True)
class CartesianDataAxisSpec:
    """One orthogonal data axis table (`M` or `N` entries declared once) for Mode 2."""

    def slice_for_keys(self, used_order: Sequence[str], cell_keys: list[str]) -> tuple[CartesianDataAxisSpec, list[str]]:
        entry_by_k = dict(self.entries)
        if self.is_indexed_tuple:
            remap = {k: str(i) for i, k in enumerate(used_order)}
            sliced = tuple((remap[k], entry_by_k[k]) for k in used_order if k in entry_by_k)
            new_keys = [remap[k] for k in cell_keys]
        else:
            sliced = tuple((k, entry_by_k[k]) for k in used_order if k in entry_by_k)
            new_keys = cell_keys
        return (
            CartesianDataAxisSpec(
                var_name=self.var_name,
                key_var=self.key_var,
                attr_names=self.attr_names,
                entries=sliced,
                uses_key_as_code=self.uses_key_as_code,
                is_indexed_tuple=self.is_indexed_tuple,
            ),
            new_keys,
        )

    var_name: str
    key_var: str
    attr_names: tuple[str, ...]  # columns owned O(1) by this axis (may include synthetic `_pre_*`/`_suf_*` template cols)
    entries: tuple[tuple[str, tuple[str, ...]], ...]  # (axis_key, col_values)
    uses_key_as_code: bool  # True when axis key itself feeds a template derivation
    is_indexed_tuple: bool = False  # True when axis keys are 0-based ints indexing a compact tuple instead of a dict


@dataclass(frozen=True)
class CartesianCellSpec:
    """One collapsed leaf cell in the canonical `CartesianFamilyPlan`."""

    leaf: _SpecLeafRecord
    spec_key: str
    ctor_kwargs: tuple[tuple[str, str], ...]  # Mode 1: kwargs for Base(...)
    data_a_key: str = ''  # Mode 2: axis A key
    data_b_key: str = ''  # Mode 2: axis B key
    residual_values: tuple[tuple[str, str], ...] = ()  # Mode 2: cell-only (col, expr)
    owner_cls_symbol: str = ''  # Non-empty when instantiated via a kept behavioral intermediate subtype
    owner_cls_name: str = ''


@dataclass(frozen=True)
class CartesianFileTablePlacement:
    """One per-file registration table placement (single-file or cross-file registering family)."""

    file_path: str
    parsed: ParsedModule
    insert_line: int
    indent: str
    cell_indices: tuple[int, ...]
    extra_imports: tuple[str, ...] = ()
    wave_batches: tuple[tuple[int, ...], ...] = ()


@dataclass(frozen=True)
class CartesianFamilyPlan:
    """Single canonical IR shared by validation and AST emission for `factor-cartesian-family`."""

    mode: Literal['mi_axis_composition', 'data_axis_product', 'marker_capability_lattice']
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
    data_per_axis_templates: tuple[CartesianPerAxisTemplateAttr, ...] = ()
    data_wrapper_by_col: Mapping[str, str] = field(default_factory=dict)
    has_stateful_tuple_axis: bool = False
    needs_replace_import: bool = False
    needs_partial_sub_dict_clear: bool = False
    cooperative_step_edits: tuple[CartesianCooperativeStepEdit, ...] = ()
    per_file_tables: tuple[CartesianFileTablePlacement, ...] = ()
    deleted_intermediate_spans: tuple[tuple[str, int, int], ...] = ()
    needs_selection_key_dual: bool = False
    base_field_defaults: Mapping[str, str] = field(default_factory=dict)
    surviving_noop_init_classes: tuple[OverlapClass, ...] = ()
    dc_positional_fields: tuple[str, ...] = ()
    kept_behavioral_intermediates: tuple[OverlapClass, ...] = ()


def _non_doc_stmts(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    stmts = list(body)
    if stmts and isinstance(stmts[0], ast.Expr) and isinstance(stmts[0].value, ast.Constant) and isinstance(stmts[0].value.value, str):
        stmts = stmts[1:]
    return stmts


def _is_super_init_call(stmt: ast.stmt) -> bool:
    match stmt:
        case ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Call(func=ast.Name(id='super'), args=[]), attr='__init__'))):
            return True
    return False


def _is_cooperative_noop_init(fn: ast.FunctionDef) -> bool:
    """Match pure cooperative `def __init__(self, **kwargs): super().__init__(**kwargs)`."""
    if fn.name != '__init__':
        return False
    stmts = _non_doc_stmts(fn.body)
    return len(stmts) == 1 and _is_super_init_call(stmts[0])


def _extract_stateful_coop_init_attrs(fn: ast.FunctionDef) -> frozenset[str] | None:
    """Match `def __init__(self, **kwargs): super().__init__(**kwargs); self._x = ...` and return initialized `self.<attr>` names."""
    if fn.name != '__init__' or not fn.args.args:
        return None
    self_name = fn.args.args[0].arg
    stmts = _non_doc_stmts(fn.body)
    if not stmts or not _is_super_init_call(stmts[0]):
        return None
    attrs: set[str] = set()
    for st in stmts[1:]:
        match st:
            case ast.Assign(targets=[ast.Attribute(value=ast.Name(id=s), attr=an)]) if s == self_name:
                attrs.add(an)
            case ast.AnnAssign(target=ast.Attribute(value=ast.Name(id=s), attr=an), value=val) if s == self_name and val is not None:
                attrs.add(an)
            case _:
                return None
    return frozenset(attrs)


def _method_non_receiver_param_names(fn: ast.FunctionDef, is_static: bool) -> list[str]:
    pos = [*fn.args.posonlyargs, *fn.args.args]
    if not is_static and pos:
        pos = pos[1:]
    return [a.arg for a in pos] + [a.arg for a in fn.args.kwonlyargs]


def _call_matches_passthrough_args(call: ast.Call, fn: ast.FunctionDef, is_static: bool) -> bool:
    """Return True iff `call` forwards the exact positional/keyword non-receiver params of `fn`."""
    pos = [*fn.args.posonlyargs, *fn.args.args]
    if not is_static and pos:
        pos = pos[1:]
    if len(call.args) != len(pos):
        return False
    for a_expr, p_arg in zip(call.args, pos):
        if not (isinstance(a_expr, ast.Name) and a_expr.id == p_arg.arg):
            return False
    kw_names = [a.arg for a in fn.args.kwonlyargs]
    if len(call.keywords) != len(kw_names):
        return False
    for kw, kn in zip(call.keywords, kw_names):
        if kw.arg != kn or not (isinstance(kw.value, ast.Name) and kw.value.id == kn):
            return False
    return True


def _find_single_super_same_method_call(fn: ast.FunctionDef, is_static: bool) -> ast.Call | None:
    """Return the unique `super().<fn.name>(*same_args)` call in `fn`, or `None` if 0, >1, or any other `super()` call exists."""
    hits: list[ast.Call] = []
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Call) and name_id(node.func.value.func) == 'super':
                if node.func.attr != fn.name or node.func.value.args or node.func.value.keywords:
                    return None
                if not _call_matches_passthrough_args(node, fn, is_static):
                    return None
                hits.append(node)
            elif name_id(node.func) == 'super':
                # Will also be visited as part of the outer Attribute+Call above; check parent below
                continue
    # Ensure total raw `super(` calls equals `len(hits)` (no bare `super()` without `.fn.name(...)`)
    raw_supers = sum(1 for n in ast.walk(fn) if isinstance(n, ast.Call) and name_id(n.func) == 'super')
    if len(hits) != 1 or raw_supers != 1:
        return None
    return hits[0]


def _fn_has_self_writes(fn: ast.FunctionDef, self_name: str) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == self_name and not is_load_context(node.ctx):
            return True
    return False


def _classify_stateful_coop_method(
    base_fn: ast.FunctionDef,
    mixin_fn: ast.FunctionDef,
    base_src: str,
) -> tuple[Literal['instance_and', 'instance_pipe', 'instance_override_tuple'], str, str] | None:
    """Classify one stateful cooperative instance method against its root `base_fn`."""
    super_call = _find_single_super_same_method_call(mixin_fn, is_static=False)
    if super_call is None:
        return None
    b_stmts = [st for st in _non_doc_stmts(base_fn.body) if not isinstance(st, ast.Delete)]
    m_stmts = _non_doc_stmts(mixin_fn.body)
    if len(b_stmts) != 1 or not isinstance(b_stmts[0], ast.Return) or b_stmts[0].value is None or not m_stmts:
        return None
    b_ret = b_stmts[0].value
    pos_names = [a.arg for a in base_fn.args.args[1:]]

    # 1. Boolean AND short-circuit: base returns `True`; mixin starts with `if not super().m(...): return False`
    #    or `return super().m(...) and ...`
    if isinstance(b_ret, ast.Constant) and b_ret.value is True:
        match m_stmts[0]:
            case ast.If(
                test=ast.UnaryOp(op=ast.Not(), operand=call_n),
                body=[ast.Return(value=ast.Constant(value=False))],
                orelse=[],
            ) if call_n is super_call:
                return ('instance_and', '', '')
            case ast.Return(value=ast.BoolOp(op=ast.And(), values=[call_n, *_])) if call_n is super_call:
                return ('instance_and', '', '')

    # 2. Accumulator pipeline: base returns `param_k`; mixin starts with `param_k = super().m(...)`
    if isinstance(b_ret, ast.Name) and b_ret.id in pos_names:
        pname = b_ret.id
        match m_stmts[0]:
            case ast.Assign(targets=[ast.Name(id=lhs)], value=call_n) if lhs == pname and call_n is super_call:
                return ('instance_pipe', pname, '')

    # 3. Override-filtered 2-tuple pipeline: base returns `(list(param_k), const)`; mixin starts with `v0, _ = super().m(...)`
    if isinstance(b_ret, ast.Tuple) and len(b_ret.elts) == 2:
        e0, e1 = b_ret.elts
        threaded: str | None = None
        if isinstance(e0, ast.Call) and name_id(e0.func) == 'list' and len(e0.args) == 1 and isinstance(e0.args[0], ast.Name) and e0.args[0].id in pos_names:
            threaded = f'list({e0.args[0].id})'
        elif isinstance(e0, ast.Name) and e0.id in pos_names:
            threaded = e0.id
        if threaded is not None and isinstance(e1, ast.Constant):
            match m_stmts[0]:
                case ast.Assign(targets=[ast.Tuple(elts=[ast.Name(), ast.Name(id='_')])], value=call_n) if call_n is super_call:
                    e1_src = (_fast_source_segment(base_src, e1) or ast.unparse(e1)).strip()
                    return ('instance_override_tuple', threaded, e1_src)
    return None


def _extract_cartesian_leaf_parts(
    cls_node: ast.ClassDef,
    source: str,
    base_short_name: str,
    *,
    allow_declared_name: bool,
    base_dc_field_names: frozenset[str],
) -> tuple[dict[str, str], dict[str, str], dict[str, ast.expr], dict[str, _ConstantMethodDecl], dict[str, str], dict[str, ast.FunctionDef], tuple[str, ...], object] | None:
    """Extract hollow leaf attrs/methods/extra-bases, also accepting tuple-unpacking assigns (`a, b = v1, v2`)."""
    parts = _extract_spec_leaf_parts(
        cls_node,
        source,
        base_short_name,
        allow_declared_name=allow_declared_name,
        base_dc_field_names=base_dc_field_names,
        allow_extra_bases=True,
        allow_template_methods=False,
    )
    if parts is not None:
        return parts
    # Fallback ONLY for leaves whose sole extra statement shape is tuple-unpacking `a, b = v1, v2`
    if cls_node.decorator_list:
        return None
    has_tuple_assign = any(
        isinstance(st, ast.Assign)
        and len(st.targets) == 1
        and isinstance(st.targets[0], ast.Tuple)
        and isinstance(st.value, ast.Tuple)
        and len(st.targets[0].elts) == len(st.value.elts)
        and all(isinstance(e, ast.Name) and not e.id.startswith('__') for e in st.targets[0].elts)
        for st in cls_node.body
    )
    if not has_tuple_assign:
        return None
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    attr_nodes: dict[str, ast.expr] = {}
    body_stmts: list[ast.stmt] = []
    for st in cls_node.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            body_stmts.append(st)
            continue
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1:
            t0 = st.targets[0]
            if isinstance(t0, ast.Name) and not t0.id.startswith('__'):
                attrs[t0.id] = (ast.get_source_segment(source, st.value) or ast.unparse(st.value)).strip()
                attr_nodes[t0.id] = st.value
                body_stmts.append(st)
                continue
            if isinstance(t0, ast.Tuple) and isinstance(st.value, ast.Tuple) and len(t0.elts) == len(st.value.elts):
                if all(isinstance(e, ast.Name) and not e.id.startswith('__') for e in t0.elts):
                    for te, ve in zip(t0.elts, st.value.elts):
                        assert isinstance(te, ast.Name)
                        attrs[te.id] = (ast.get_source_segment(source, ve) or ast.unparse(ve)).strip()
                        attr_nodes[te.id] = ve
                    body_stmts.append(st)
                    continue
        return None
    extra_bases = tuple(
        bn for b in cls_node.bases
        if (bn := base_simple_name(b)) is not None and bn != base_short_name and bn not in ('ABC', 'object')
    )
    return (attrs, attr_types, attr_nodes, {}, {}, {}, extra_bases, body_stmts)


def _classify_axis_mixin_snapshot(
    snapshot: CodemodSourceSnapshot,
    mixin_sym: str,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
    *,
    base_mro_member_names: frozenset[str] = frozenset(),
) -> _AxisMixinProfile | None:
    """Classify one extra-base mixin as marker, pure-data, non-cooperative method/instance axis, or cooperative super() axis."""
    index = snapshot.overlap_class_index
    if mixin_sym not in index.classes_by_symbol:
        return None
    mro = snapshot.class_overlap_verdicts.linearized(mixin_sym)
    own_attrs: dict[str, tuple[str, str]] = {}
    own_methods: dict[str, tuple[ast.FunctionDef, Literal['classmethod', 'staticmethod', 'instance'], str]] = {}
    axis_ancs: list[OverlapClass] = []
    has_coop_cm = False
    has_coop_stateful_init = False
    has_coop_instance = False
    state_attrs: set[str] = set()
    needs_owner_methods: set[str] = set()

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
                if st.name == '__init__':
                    init_a = _extract_stateful_coop_init_attrs(st)
                    if init_a is None:
                        return None
                    has_coop_stateful_init = True
                    state_attrs.update(init_a)
                    continue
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
                if set(decs) - {'classmethod', 'staticmethod'}:
                    return None
                has_super = any(isinstance(n, ast.Call) and name_id(n.func) == 'super' for n in ast.walk(st))
                if 'classmethod' in decs:
                    if has_super:
                        if _find_single_super_same_method_call(st, is_static=False) is None:
                            return None
                        has_coop_cm = True
                    if st.name not in own_methods:
                        own_methods[st.name] = (st, 'classmethod', acls.file_path)
                elif 'staticmethod' in decs:
                    if has_super:
                        return None
                    if st.name not in own_methods:
                        own_methods[st.name] = (st, 'staticmethod', acls.file_path)
                else:
                    # Plain instance method: either stateless non-cooperative OR cooperative stateful/stateless instance method
                    if has_super:
                        if _find_single_super_same_method_call(st, is_static=False) is None:
                            return None
                        if not has_coop_stateful_init and st.args.args and _fn_has_self_writes(st, st.args.args[0].arg):
                            return None
                        has_coop_instance = True
                    elif not has_coop_stateful_init:
                        if st.args.args and _fn_has_self_writes(st, st.args.args[0].arg):
                            return None
                    if st.name not in own_methods:
                        own_methods[st.name] = (st, 'instance', acls.file_path)
            else:
                return None

    # Verify receiver attribute accesses on own_methods
    mcls = OverlapClass.for_symbol(snapshot, mixin_sym)
    direct_own_names = frozenset(
        st.name for st in mcls.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')
    ) | frozenset(
        st.target.id for st in mcls.node.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
    ) | frozenset(
        st.targets[0].id for st in mcls.node.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
    )
    all_axis_names = frozenset(own_attrs) | frozenset(own_methods) | frozenset(state_attrs)
    allowed_names = all_axis_names | base_mro_member_names
    for mname, (fn, mkind, _fp) in own_methods.items():
        if mkind == 'staticmethod' or not fn.args.args:
            continue
        cpar = fn.args.args[0].arg
        for n in ast.walk(fn):
            if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == cpar:
                if n.attr not in allowed_names:
                    return None
                if mkind == 'classmethod' and n.attr in base_mro_member_names and n.attr not in direct_own_names:
                    needs_owner_methods.add(mname)

    if has_coop_stateful_init or has_coop_instance:
        # Ensure all non-__init__ methods are instance methods (cooperative capability contract)
        if any(mk != 'instance' for _fn, mk, _fp in own_methods.values()):
            return None
        kind: Literal['marker', 'data', 'method', 'coop_classmethod', 'coop_stateful_instance'] = 'coop_stateful_instance'
    elif has_coop_cm:
        kind = 'coop_classmethod'
    else:
        kind = 'method' if own_methods else ('data' if own_attrs else 'marker')

    # Root is the highest non-framework ancestor that declares at least one attr/method, preferring shared root in base_mro
    root_cls = axis_ancs[-1] if axis_ancs else mcls
    for asym in reversed(mro[1:]):
        if asym in base_mro_syms and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS and asym in index.classes_by_symbol:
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

    return _AxisMixinProfile(
        symbol=mixin_sym,
        simple_name=mcls.facts.simple_name,
        kind=kind,
        root_symbol=root_cls.symbol,
        root_simple_name=root_cls.facts.simple_name,
        own_attrs=own_attrs,
        own_methods=own_methods,
        mro_symbols=tuple(mro),
        instance_state_attrs=frozenset(state_attrs),
        needs_owner_methods=frozenset(needs_owner_methods),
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


def _has_external_mixin_refs(
    snapshot: CodemodSourceSnapshot,
    mixin_sym: str,
    allowed_sub_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
) -> bool:
    """Return True if `mixin_sym` has any subclass outside `allowed_sub_syms` or any non-base code reference."""
    index = snapshot.overlap_class_index
    for cs in index.children_by_symbol.get(mixin_sym, ()):
        if cs not in allowed_sub_syms:
            return True
    mcls = OverlapClass.for_symbol(snapshot, mixin_sym)
    mname = mcls.facts.simple_name
    # Check AST references outside class headers (bases) and outside imports
    for pm in _snapshot_modules_by_token(snapshot).get(mname, ()):
        tree = pm.syntax_index.module
        # Collect AST ids of base expressions on allowed subclasses & imports
        base_node_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for b in node.bases:
                    for sub in ast.walk(b):
                        base_node_ids.add(id(sub))
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for sub in ast.walk(node):
                    base_node_ids.add(id(sub))
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == mname and id(node) not in base_node_ids:
                return True
    return False


def _rewrite_classmethod_to_step(
    mixin_cls: OverlapClass,
    root_cls: OverlapClass,
    fn: ast.FunctionDef,
    source: str,
    *,
    base_name: str,
    is_coop: bool,
    owner_redirect_attrs: frozenset[str],
    emit_root_stub: bool = True,
) -> CartesianCooperativeStepEdit | None:
    """Rewrite a mixin `@classmethod def m(cls, ...)` in place to `@classmethod def _step_m(cls, owner: Base, [_acc: Ret,] ...)`."""
    if not fn.args.args:
        return None
    cls_param = fn.args.args[0].arg
    step_name = f'_step_{fn.name}'
    ret_ann = (ast.get_source_segment(source, fn.returns) or ast.unparse(fn.returns)).strip() if fn.returns is not None else 'object'
    super_call = _find_single_super_same_method_call(fn, is_static=False) if is_coop else None
    if is_coop and super_call is None:
        return None

    fn_start = fn.decorator_list[0].lineno if fn.decorator_list else fn.lineno
    fn_end = fn.end_lineno or fn.lineno
    src_lines = source.splitlines()
    indent = ' ' * fn.col_offset

    # Collect exact (lineno, col_offset, end_col_offset, replacement) text edits inside `fn`
    line_edits: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
    if super_call is not None and super_call.end_lineno == super_call.lineno and super_call.end_col_offset is not None:
        line_edits[super_call.lineno].append((super_call.col_offset, super_call.end_col_offset, '_acc'))
    elif super_call is not None:
        return None

    for node in ast.walk(fn):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == cls_param:
            if node.attr in owner_redirect_attrs and node.value.end_col_offset is not None:
                line_edits[node.value.lineno].append((node.value.col_offset, node.value.end_col_offset, 'owner'))

    # Rebuild def header line(s) cleanly
    fmt = _format_delegated_method_sig_and_call(fn, False, source)
    if fmt is None:
        return None
    p_sig, _c_args, r_ann_str = fmt
    # `p_sig` starts with `self` -> strip `self`
    rest_params = p_sig[4:].lstrip(', ')
    extra_sig = f'cls, owner: {base_name}, _acc: {ret_ann}' if is_coop else f'cls, owner: {base_name}'
    full_sig = f'{extra_sig}, {rest_params}' if rest_params else extra_sig
    ret_part = f' -> {r_ann_str}' if r_ann_str else ''
    hdr_lines = _wrap_call_line(indent, f'{indent}def {step_name}({full_sig}){ret_part}:\n')

    # Find first body line after def header
    first_body_ln = fn.body[0].lineno
    new_lines: list[str] = [f'{indent}@classmethod\n', *hdr_lines]
    for abs_ln in range(first_body_ln, fn_end + 1):
        line_txt = src_lines[abs_ln - 1]
        eds = sorted(line_edits.get(abs_ln, ()), key=lambda e: e[0], reverse=True)
        for c0, c1, rep in eds:
            line_txt = line_txt[:c0] + rep + line_txt[c1:]
        new_lines.append(line_txt + '\n')

    # Build 1-line base stub on `root_cls` (omitted for unrooted union axes where every arm implements `_step_*`)
    _, r_end = _class_line_bounds(root_cls.node)
    r_indent = ' ' * root_cls.node.col_offset + '    '
    if not emit_root_stub:
        root_body: tuple[str, ...] = ()
    elif is_coop:
        root_one = f'{r_indent}def {step_name}({full_sig}){ret_part}: return _acc\n'
        root_body = (
            (f'{r_indent}@classmethod\n', root_one)
            if len(root_one) <= _MAX_EMITTED_LINE_LEN + 1
            else (f'{r_indent}@classmethod\n', *_wrap_call_line(r_indent, f'{r_indent}def {step_name}({full_sig}){ret_part}:\n'), f'{r_indent}    return _acc\n')
        )
    else:
        root_one = f'{r_indent}def {step_name}({full_sig}){ret_part}: raise NotImplementedError\n'
        root_body = (
            (f'{r_indent}@classmethod\n', root_one)
            if len(root_one) <= _MAX_EMITTED_LINE_LEN + 1
            else (f'{r_indent}@classmethod\n', *_wrap_call_line(r_indent, f'{r_indent}def {step_name}({full_sig}){ret_part}:\n'), f'{r_indent}    raise NotImplementedError\n')
        )

    return CartesianCooperativeStepEdit(
        file_path=mixin_cls.file_path,
        mixin_symbol=mixin_cls.symbol,
        root_symbol=root_cls.symbol,
        orig_method_name=fn.name,
        step_method_name=step_name,
        replace_span=(fn_start, fn_end),
        replacement_lines=tuple(new_lines),
        root_insert_line=r_end,
        root_method_lines=root_body,
    )


def _extract_root_seed_expr(root_fn: ast.FunctionDef, root_src: str) -> str | None:
    """If `root_fn` is a 1-statement `@classmethod` returning an expression, rewrite `cls.<x>` -> `self.<x>` and return it."""
    stmts = _non_doc_stmts(root_fn.body)
    if len(stmts) != 1 or not isinstance(stmts[0], ast.Return) or stmts[0].value is None or not root_fn.args.args:
        return None
    cpar = root_fn.args.args[0].arg
    val = stmts[0].value
    if val.lineno != val.end_lineno or val.end_col_offset is None:
        return None
    line_txt = root_src.splitlines()[val.lineno - 1]
    base_col = val.col_offset
    edits: list[tuple[int, int, str]] = []
    for n in ast.walk(val):
        if isinstance(n, ast.Name) and n.id == cpar and n.end_col_offset is not None:
            edits.append((n.col_offset - base_col, n.end_col_offset - base_col, 'self'))
    seg = line_txt[val.col_offset : val.end_col_offset]
    for c0, c1, rep in sorted(edits, key=lambda e: e[0], reverse=True):
        seg = seg[:c0] + rep + seg[c1:]
    return seg.strip()


def _discover_mi_axes_for_leaves(
    snapshot: CodemodSourceSnapshot,
    base: OverlapClass,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
    leaf_items: Sequence[tuple[_SpecLeafRecord, tuple[_AxisMixinProfile, ...]]],
    existing_base_names: frozenset[str],
    base_mro_attr_names: frozenset[str],
    base_mro_member_names: frozenset[str],
) -> tuple[tuple[CartesianMiAxisSpec, ...], list[dict[str, str]], list[tuple[str, ...]]] | None:
    """Cluster non-marker extra bases across `leaf_items` into orthogonal `CartesianMiAxisSpec` axes (Mode 1A/1B/1C)."""
    non_marker_by_sym: dict[str, _AxisMixinProfile] = {}
    for _, profs in leaf_items:
        for p in profs:
            if p.kind != 'marker':
                non_marker_by_sym[p.symbol] = p
    if not non_marker_by_sym:
        return None

    # Inspect ancestors of non-marker mixins ONLY when they share members with base_mro or another axis mixin
    # (prevents internal private helpers like `_BoardCapabilityMixin._board` from spawning bogus axes)
    all_profiles = dict(non_marker_by_sym)
    for p in list(non_marker_by_sym.values()):
        for asym in p.mro_symbols[1:]:
            if asym in base_mro_syms or asym in all_profiles or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                continue
            sub_p = _classify_axis_mixin_snapshot(
                snapshot, asym, base_mro_syms, parsed_by_path, base_mro_member_names=base_mro_member_names,
            )
            if sub_p is not None and sub_p.kind != 'marker':
                sub_names = frozenset(sub_p.own_attrs) | frozenset(sub_p.own_methods)
                if sub_p.root_symbol in base_mro_syms or (sub_names & base_mro_member_names):
                    all_profiles[asym] = sub_p

    sym_to_direct_attrs: dict[str, frozenset[str]] = {}
    sym_to_direct_meths: dict[str, frozenset[str]] = {}
    for sym in all_profiles:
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

    # Union-find clusters of member names across orthogonal axes
    member_to_cluster: dict[str, int] = {}
    clusters: list[set[str]] = []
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

    active_cids = [i for i, ms in enumerate(clusters) if ms]
    if not active_cids:
        return None

    index = snapshot.overlap_class_index
    base_node_fns = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
    used_field_names = set(existing_base_names)
    collapsed_syms = frozenset(sp.cls_obj.symbol for sp, _ in leaf_items)
    allowed_mixin_sub_syms = collapsed_syms | frozenset(all_profiles)

    # Walk each leaf's EXACT C3 MRO before `base.symbol` so multi-mixin cooperative chains keep exact Python C3 order
    leaf_markers: list[tuple[str, ...]] = []
    leaf_ordered_extra_mros: list[tuple[str, ...]] = []
    for sp, profs in leaf_items:
        leaf_markers.append(tuple(p.simple_name for p in profs if p.kind == 'marker'))
        full_mro = snapshot.class_overlap_verdicts.linearized(sp.cls_obj.symbol)
        extra_mro: list[str] = []
        for asym in full_mro[1:]:
            if asym == base.symbol or asym in base_mro_syms or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                continue
            if asym in all_profiles:
                extra_mro.append(asym)
        leaf_ordered_extra_mros.append(tuple(extra_mro))

    # Classify each cluster as single-choice vs cooperative tuple axis
    leaf_overridden_attrs = {an for sp, _ in leaf_items for an in sp.class_attrs}
    built_axes: list[CartesianMiAxisSpec] = []
    leaf_axis_assignments: list[dict[str, str]] = [{} for _ in leaf_items]

    for cid in active_cids:
        cmembers = clusters[cid]
        # Collect ALL matching mixins in C3 order per leaf for this cluster
        per_leaf_matches: list[tuple[str, ...]] = []
        for extra_mro_t in leaf_ordered_extra_mros:
            matched = tuple(
                cand for cand in extra_mro_t
                if (sym_to_direct_attrs.get(cand, frozenset()) | sym_to_direct_meths.get(cand, frozenset())) & cmembers
            )
            per_leaf_matches.append(matched)

        all_matched_syms = tuple(dict.fromkeys(s for tup in per_leaf_matches for s in tup))
        if not all_matched_syms:
            continue

        # Classify this cluster strictly by direct methods belonging to `cmembers` (not inherited methods from other clusters!)
        is_coop_cm = any(
            mn in cmembers
            and all_profiles[s].own_methods[mn][1] == 'classmethod'
            and _find_single_super_same_method_call(all_profiles[s].own_methods[mn][0], is_static=False) is not None
            for s in all_matched_syms
            for mn in sym_to_direct_meths[s]
            if mn in all_profiles[s].own_methods
        )
        is_coop_stateful = any(all_profiles[s].kind == 'coop_stateful_instance' for s in all_matched_syms)

        # ---- CASE A: Mode 1B-b Cooperative Stateful Instance Tuple (e.g. AdaptiveLossManifoldPolicy) ----
        if is_coop_stateful:
            if not all(
                all_profiles[s].kind == 'coop_stateful_instance'
                or (
                    all_profiles[s].kind == 'method'
                    and all(mk == 'instance' for _fn, mk, _fp in all_profiles[s].own_methods.values())
                )
                for s in all_matched_syms
            ):
                return None
            # Verify pairwise disjointness of `self.<attr>` state across distinct capability mixins
            seen_state: set[str] = set()
            for s in all_matched_syms:
                sa = all_profiles[s].instance_state_attrs
                if seen_state & sa:
                    return None
                seen_state.update(sa)
            # Find shared cooperative root in base_mro_syms
            mro_sets = [set(snapshot.class_overlap_verdicts.linearized(s)) for s in all_matched_syms]
            common_ancs = set.intersection(*mro_sets) & base_mro_syms
            root_sym = next((cand for cand in snapshot.class_overlap_verdicts.linearized(all_matched_syms[0]) if cand in common_ancs and cand in index.classes_by_symbol), None)
            if root_sym is None:
                return None
            root_cls = OverlapClass.for_symbol(snapshot, root_sym)
            root_src = parsed_by_path[root_cls.file_path].source
            root_fns = {st.name: st for st in root_cls.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')}

            # Classify every overridden method against root_cls
            coop_meths: list[CartesianCooperativeMethodSpec] = []
            meth_names = sorted({mn for s in all_matched_syms for mn in sym_to_direct_meths[s] if mn in cmembers})
            raw_fname = _to_snake(root_cls.facts.simple_name)
            if not raw_fname.endswith('s'):
                raw_fname = f'{raw_fname}s' if not raw_fname.endswith('y') else f'{raw_fname[:-1]}ies'
            fname = raw_fname
            suffix_n = 2
            while fname in used_field_names:
                fname = f'{raw_fname}_{suffix_n}'
                suffix_n += 1
            used_field_names.add(fname)

            for mn in meth_names:
                rfn = root_fns.get(mn)
                if rfn is None:
                    return None
                fmt = _format_delegated_method_sig_and_call(rfn, False, root_src)
                if fmt is None:
                    return None
                p_sig, c_args, r_ann = fmt
                # Verify EVERY mixin implementing `mn` matches the EXACT SAME cooperative reduction kind
                agreed_kind: Literal['instance_and', 'instance_pipe', 'instance_override_tuple'] | None = None
                agreed_param = ''
                agreed_def1 = ''
                for s in all_matched_syms:
                    if mn not in sym_to_direct_meths[s]:
                        continue
                    mfn = all_profiles[s].own_methods[mn][0]
                    c_res = _classify_stateful_coop_method(rfn, mfn, root_src)
                    if c_res is None:
                        return None
                    ck, cp, cd1 = c_res
                    if agreed_kind is None:
                        agreed_kind, agreed_param, agreed_def1 = ck, cp, cd1
                    elif (ck, cp, cd1) != (agreed_kind, agreed_param, agreed_def1):
                        return None
                if agreed_kind is None:
                    return None
                bfn = base_node_fns.get(mn)
                rep_sp = (bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno, bfn.end_lineno or bfn.lineno) if bfn is not None else None
                coop_meths.append(CartesianCooperativeMethodSpec(
                    method_name=mn,
                    kind=agreed_kind,
                    axis_field_name=fname,
                    root_simple_name=root_cls.facts.simple_name,
                    params_sig=p_sig,
                    call_args=c_args,
                    return_ann=r_ann,
                    seed_expr='',
                    step_method_name=mn,
                    threaded_param_name=agreed_param,
                    tuple_default_elem1=agreed_def1,
                    replace_base_span=rep_sp,
                ))

            member_names = tuple(OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in all_matched_syms)
            built_axes.append(CartesianMiAxisSpec(
                field_name=fname,
                root_symbol=root_sym,
                type_annotation=f'tuple[type[{root_cls.facts.simple_name}], ...]',
                default_expr='()',
                member_exprs=member_names,
                post_init_attrs=(),
                post_init_fallback_attrs=(),
                property_attrs=(),
                delegated_methods=(),
                is_method_bearing=True,
                is_tuple_axis=True,
                is_stateful_tuple=True,
                cooperative_methods=tuple(coop_meths),
            ))
            for i, tup in enumerate(per_leaf_matches):
                if tup:
                    names = [OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in tup]
                    t_src = f"({names[0]},)" if len(names) == 1 else f"({', '.join(names)})"
                    leaf_axis_assignments[i][fname] = t_src
            continue

        # ---- CASE B: Mode 1B-a Cooperative @classmethod Pipeline Tuple (e.g. GalleryPollView lenses) ----
        if is_coop_cm:
            # Verify zero external callers/subclasses on every cooperative mixin we rewrite
            if any(_has_external_mixin_refs(snapshot, s, allowed_mixin_sub_syms, parsed_by_path) for s in all_matched_syms):
                return None
            mro_sets = [set(snapshot.class_overlap_verdicts.linearized(s)) for s in all_matched_syms]
            common_ancs = set.intersection(*mro_sets) & base_mro_syms
            root_sym = None
            for cand in snapshot.class_overlap_verdicts.linearized(all_matched_syms[0]):
                if cand in common_ancs and cand in index.classes_by_symbol:
                    cnode_r = OverlapClass.for_symbol(snapshot, cand).node
                    c_direct_r = {st.name for st in cnode_r.body if isinstance(st, ast.FunctionDef)}
                    if c_direct_r & cmembers:
                        root_sym = cand
                        break
            if root_sym is None:
                root_sym = next((cand for cand in snapshot.class_overlap_verdicts.linearized(all_matched_syms[0]) if cand in common_ancs and cand in index.classes_by_symbol), None)
            if root_sym is None:
                return None
            root_cls = OverlapClass.for_symbol(snapshot, root_sym)
            root_src = parsed_by_path[root_cls.file_path].source
            root_fns = {st.name: st for st in root_cls.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')}

            raw_fname = _to_snake(root_cls.facts.simple_name)
            if not raw_fname.endswith('s'):
                raw_fname = f'{raw_fname}es' if raw_fname.endswith('s') else (f'{raw_fname}s' if not raw_fname.endswith('y') else f'{raw_fname[:-1]}ies')
            fname = raw_fname
            suffix_n = 2
            while fname in used_field_names:
                fname = f'{raw_fname}_{suffix_n}'
                suffix_n += 1
            used_field_names.add(fname)

            # Collect any subset class attrs declared on mixins in this cluster (e.g. PresetCurvesLensMixin.default_preset)
            static_def_fields: list[tuple[str, str, str]] = []
            owner_redirect: set[str] = set(base_mro_member_names)
            for an in sorted(cmembers):
                if any(an in sym_to_direct_meths[s] for s in all_matched_syms):
                    continue
                decl_vals: list[tuple[str, str]] = []
                for s in all_matched_syms:
                    if an in all_profiles[s].own_attrs:
                        decl_vals.append(all_profiles[s].own_attrs[an])
                if decl_vals and len({dv for dv, _ in decl_vals if dv}) == 1:
                    dv_s = next(dv for dv, _ in decl_vals if dv)
                    ann_s = next((a for _, a in decl_vals if a != 'object'), 'object')
                    owner_redirect.add(an)
                    if an not in leaf_overridden_attrs and an not in base_mro_attr_names:
                        static_def_fields.append((an, ann_s, dv_s))
                    elif an in leaf_overridden_attrs:
                        static_def_fields.append((an, ann_s, dv_s))

            # Build step edits for every cooperative method on every mixin in all_matched_syms
            meth_names = sorted({mn for s in all_matched_syms for mn in sym_to_direct_meths[s] if mn in cmembers})
            coop_meths = []
            step_edits: list[CartesianCooperativeStepEdit] = []
            for mn in meth_names:
                rfn = root_fns.get(mn)
                if rfn is None:
                    return None
                seed_expr = _extract_root_seed_expr(rfn, root_src)
                if seed_expr is None:
                    return None
                fmt = _format_delegated_method_sig_and_call(rfn, False, root_src)
                if fmt is None:
                    return None
                p_sig, c_args, r_ann = fmt
                for s in all_matched_syms:
                    if mn not in sym_to_direct_meths[s]:
                        continue
                    mcls = OverlapClass.for_symbol(snapshot, s)
                    mfn, _mk, mfp = all_profiles[s].own_methods[mn]
                    # Only redirect attrs that are on owner (Base) or leaf-overridden, NOT mixin-internal methods like `_board`
                    ed = _rewrite_classmethod_to_step(
                        mcls,
                        root_cls,
                        mfn,
                        parsed_by_path[mfp].source,
                        base_name=base.facts.simple_name,
                        is_coop=True,
                        owner_redirect_attrs=frozenset(owner_redirect),
                    )
                    if ed is None:
                        return None
                    step_edits.append(ed)
                bfn = base_node_fns.get(mn)
                rep_sp = (bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno, bfn.end_lineno or bfn.lineno) if bfn is not None else None
                coop_meths.append(CartesianCooperativeMethodSpec(
                    method_name=mn,
                    kind='classmethod_step',
                    axis_field_name=fname,
                    root_simple_name=root_cls.facts.simple_name,
                    params_sig=p_sig,
                    call_args=c_args,
                    return_ann=r_ann,
                    seed_expr=seed_expr,
                    step_method_name=f'_step_{mn}',
                    replace_base_span=rep_sp,
                ))

            member_names = tuple(OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in all_matched_syms)
            built_axes.append(CartesianMiAxisSpec(
                field_name=fname,
                root_symbol=root_sym,
                type_annotation=f'tuple[type[{root_cls.facts.simple_name}], ...]',
                default_expr='()',
                member_exprs=member_names,
                post_init_attrs=(),
                post_init_fallback_attrs=(),
                property_attrs=(),
                delegated_methods=(),
                is_method_bearing=True,
                is_tuple_axis=True,
                is_stateful_tuple=False,
                cooperative_methods=tuple(coop_meths),
                cooperative_step_edits=tuple(step_edits),
                static_default_fields=tuple(static_def_fields),
            ))
            for i, tup in enumerate(per_leaf_matches):
                if tup:
                    names = [OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in tup]
                    t_src = f"({names[0]},)" if len(names) == 1 else f"({', '.join(names)})"
                    leaf_axis_assignments[i][fname] = t_src
            continue

        # ---- CASE C: Single-Choice Orthogonal Axis (Mode 1A data/classmethod + Mode 1C instance_unbound / classmethod_step) ----
        raw_vals: list[str | None] = [tup[0] if tup else None for tup in per_leaf_matches]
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
            return None

        resolved_syms: list[str] = [v if v is not None else cast(str, base_default_sym) for v in raw_vals if (v is not None or base_default_sym is not None)]
        if len(resolved_syms) != len(raw_vals):
            return None

        unique_syms = tuple(dict.fromkeys(resolved_syms))
        mro_sets = [set(snapshot.class_overlap_verdicts.linearized(s)) for s in unique_syms]
        common_ancs = set.intersection(*mro_sets) - {s for s in mro_sets[0] if s.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS}
        common_root_sym: str | None = None
        for cand in snapshot.class_overlap_verdicts.linearized(unique_syms[0]):
            if cand in common_ancs and cand in index.classes_by_symbol:
                cn_c = OverlapClass.for_symbol(snapshot, cand).node
                c_dir = {
                    st.name for st in cn_c.body if isinstance(st, ast.FunctionDef)
                } | {
                    st.target.id for st in cn_c.body if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name)
                } | {
                    st.targets[0].id for st in cn_c.body if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name)
                }
                if c_dir & cmembers:
                    common_root_sym = cand
                    break
        if common_root_sym is None:
            for cand in snapshot.class_overlap_verdicts.linearized(unique_syms[0]):
                if cand in common_ancs and cand in index.classes_by_symbol:
                    common_root_sym = cand
                    break

        axis_attrs: dict[str, str] = {}
        axis_meths: dict[str, tuple[ast.FunctionDef, Literal['classmethod', 'staticmethod', 'instance'], str]] = {}
        axis_attr_present_count: Counter[str] = Counter()
        axis_attr_defaults: dict[str, set[str]] = defaultdict(set)
        methods_needing_owner: set[str] = set()
        for s in unique_syms:
            axis_prof: _AxisMixinProfile | None = all_profiles.get(s)
            if axis_prof is not None:
                methods_needing_owner.update(axis_prof.needs_owner_methods & cmembers)
                for an, (dv, ann) in axis_prof.own_attrs.items():
                    if an in cmembers:
                        axis_attr_present_count[an] += 1
                        if dv:
                            axis_attr_defaults[an].add(dv)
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
                        axis_attr_present_count[st.target.id] += 1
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

        freq = Counter(resolved_syms)
        best_sym = max(freq, key=lambda s: (freq[s], 1 if s == base_default_sym else 0))
        default_name = OverlapClass.for_symbol(snapshot, best_sym).facts.simple_name
        member_names = tuple(OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in unique_syms)

        post_init_list: list[str] = []
        post_init_fallback_list: list[str] = []
        prop_list: list[tuple[str, str]] = []
        static_def_fields = []
        for an in sorted(axis_attrs):
            every_member_has = axis_attr_present_count[an] == len(unique_syms) or an in base_mro_attr_names
            if not every_member_has:
                # Subset axis attr (e.g. `_JsonlDirCorpusSpec.glob_pattern` or `_SuffixCountCorpusSpec.suffixes`)
                if an in leaf_overridden_attrs:
                    continue  # Already becomes a Base dataclass field via `attr_order`!
                defs = axis_attr_defaults.get(an, set())
                if len(defs) == 1:
                    static_def_fields.append((an, axis_attrs[an], next(iter(defs))))
                else:
                    return None
                continue
            if an in leaf_overridden_attrs:
                post_init_fallback_list.append(an)
            elif an in base_mro_attr_names:
                post_init_list.append(an)
            else:
                prop_list.append((an, axis_attrs[an]))

        delegated_meths: list[CartesianAxisMethodSpec] = []
        step_edits = []
        for mn in sorted(axis_meths):
            fn, mkind, fp = axis_meths[mn]
            fmt = _format_delegated_method_sig_and_call(fn, mkind == 'staticmethod', parsed_by_path[fp].source)
            if fmt is None:
                return None
            p_sig, c_args, r_ann = fmt
            bfn = base_node_fns.get(mn)
            rep_span = (bfn.decorator_list[0].lineno if bfn.decorator_list else bfn.lineno, bfn.end_lineno or bfn.lineno) if bfn is not None else None
            if mkind == 'instance':
                # Mode 1C: unbound call `self.<axis>.<method>(self, <args>)` requires common_root_sym in base_mro_syms declaring `mn`
                if common_root_sym is None or common_root_sym not in base_mro_syms:
                    return None
                r_cls = OverlapClass.for_symbol(snapshot, common_root_sym)
                if not any(isinstance(st, ast.FunctionDef) and st.name == mn for st in r_cls.node.body):
                    return None
                call_kind: Literal['classmethod_direct', 'instance_unbound', 'classmethod_step'] = 'instance_unbound'
                step_mname = ''
            elif mkind == 'classmethod' and mn in methods_needing_owner:
                # Mode 1B-a formatter/capability calling `cls.<base_method>` (rooted on base MRO OR unrooted union where every arm defines `mn`)
                has_rooted_step = common_root_sym is not None and common_root_sym in base_mro_syms
                has_unrooted_union = common_root_sym is None and all(
                    s in all_profiles and mn in sym_to_direct_meths[s] for s in unique_syms
                )
                if not has_rooted_step and not has_unrooted_union:
                    return None
                if any(_has_external_mixin_refs(snapshot, s, allowed_mixin_sub_syms, parsed_by_path) for s in unique_syms if s in all_profiles):
                    return None
                r_cls = OverlapClass.for_symbol(snapshot, common_root_sym) if (has_rooted_step and common_root_sym is not None) else base
                for s in unique_syms:
                    if s not in all_profiles or mn not in sym_to_direct_meths[s]:
                        continue
                    mcls = OverlapClass.for_symbol(snapshot, s)
                    mfn, _mk2, mfp = all_profiles[s].own_methods[mn]
                    ed = _rewrite_classmethod_to_step(
                        mcls,
                        r_cls,
                        mfn,
                        parsed_by_path[mfp].source,
                        base_name=base.facts.simple_name,
                        is_coop=False,
                        owner_redirect_attrs=base_mro_member_names,
                        emit_root_stub=has_rooted_step,
                    )
                    if ed is None:
                        return None
                    step_edits.append(ed)
                call_kind = 'classmethod_step'
                step_mname = f'_step_{mn}'
            else:
                call_kind = 'classmethod_direct'
                step_mname = ''
            delegated_meths.append(CartesianAxisMethodSpec(
                method_name=mn,
                params_sig=p_sig,
                call_args=c_args,
                return_ann=r_ann,
                axis_field_name=fname,
                replace_base_span=rep_span,
                call_kind=call_kind,
                step_method_name=step_mname,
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
            cooperative_step_edits=tuple(step_edits),
            static_default_fields=tuple(static_def_fields),
        ))

        for i, s in enumerate(resolved_syms):
            sname = OverlapClass.for_symbol(snapshot, s).facts.simple_name
            if sname != default_name:
                leaf_axis_assignments[i][fname] = sname

    if not built_axes:
        return None
    return (tuple(built_axes), leaf_axis_assignments, leaf_markers)


_VIRTUAL_DATA_AXIS_COLS: frozenset[str] = frozenset({'_owner', '_caps'})


def _unquote_str_expr(expr_src: str) -> str | None:
    s = expr_src.strip()
    is_simple_quoted = len(s) >= 2 and s[0] == s[-1]
    if is_simple_quoted and (s[0] in _QUOTE_CHARS and '\\' not in s):
        inner = s[1:-1]
        if s[0] not in inner and '\n' not in inner:
            return inner
    try:
        node = ast.parse(s, mode='eval').body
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
    """Return `(is_safe_axis_mixin, has_data_or_method_members)` for a candidate axis mixin `ClassDef` (Mode 1A/1B/1C)."""
    if _has_dataclass_decorator(node) or node.decorator_list:
        return (False, False)
    has_members = False
    has_coop_init = False
    for st in node.body:
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            continue
        if isinstance(st, ast.Pass):
            continue
        if isinstance(st, (ast.Assign, ast.AnnAssign)):
            has_members = True
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name == '__init__':
                if _extract_stateful_coop_init_attrs(st) is None and not _is_cooperative_noop_init(st):
                    return (False, False)
                has_coop_init = True
                continue
            if st.name.startswith('__') and st.name.endswith('__'):
                if st.name == '__init_subclass__' and (
                    init_subclass_is_non_enumerating(st, allow_cls_key_table=True)
                    or is_replayable_init_subclass_ast(st)
                ):
                    continue
                return (False, False)
            decs = {_decorator_name(d) for d in st.decorator_list}
            if decs - {'classmethod', 'staticmethod', 'abstractmethod'}:
                return (False, False)
            if 'abstractmethod' in decs:
                continue
            has_super = any(isinstance(n, ast.Call) and name_id(n.func) == 'super' for n in ast.walk(st))
            if 'classmethod' in decs:
                if has_super and _find_single_super_same_method_call(st, is_static=False) is None:
                    return (False, False)
                has_members = True
                continue
            if 'staticmethod' in decs:
                if has_super:
                    return (False, False)
                has_members = True
                continue
            # Plain instance method: either stateless non-cooperative OR cooperative stateful
            if has_super:
                if not has_coop_init or _find_single_super_same_method_call(st, is_static=False) is None:
                    return (False, False)
            elif not has_coop_init:
                if st.args.args and _fn_has_self_writes(st, st.args.args[0].arg):
                    return (False, False)
            has_members = True
            continue
        return (False, False)
    return (True, has_members)


_SAFE_UNIFORM_WRAPPERS: frozenset[str] = frozenset({'Path', 'frozenset', 'tuple', 'set', 'Decimal', 'UUID'})


def _common_prefix_str(strs: Sequence[str]) -> str:
    if not strs:
        return ''
    s0 = strs[0]
    for s in strs[1:]:
        n = min(len(s0), len(s))
        i = 0
        while i < n and s0[i] == s[i]:
            i += 1
        s0 = s0[:i]
        if not s0:
            return ''
    return s0


def _try_per_axis_string_template(
    col: str,
    a_keys: Sequence[str],
    pairs: Sequence[tuple[str, str]],
    str_vals: Sequence[str],
) -> tuple[Literal['axis_b_exact', 'axis_b_residual', 'prefix_residual'], dict[str, tuple[str, str]], str, str, list[str] | None, int] | None:
    """Attempt per-Axis-A string decomposition (`axis_b_exact`, `axis_b_residual`, or `prefix_residual`).

    Returns `(kind, per_a_pre_suf, const_mid, const_suf, cell_residuals_or_None, char_savings)` or `None`.
    """
    by_a: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (ak, bk), sv in zip(pairs, str_vals):
        by_a[ak].append((bk, sv))
    multi_a_count = sum(1 for items in by_a.values() if len(items) >= 2)
    if multi_a_count == 0:
        return None

    # 1. Exact `pre_a + bk + suf_a`
    exact_map: dict[str, tuple[str, str]] = {}
    exact_ok = multi_a_count >= 2 and all(len(items) >= 2 for items in by_a.values())
    if exact_ok:
        for ak in a_keys:
            items = by_a[ak]
            bk0, sv0 = items[0]
            if not bk0:
                exact_ok = False
                break
            # Find occurrence of bk0 in sv0 that matches every (bk, sv) in this ak group
            matched_ps: tuple[str, str] | None = None
            start = 0
            while True:
                pos = sv0.find(bk0, start)
                if pos < 0:
                    break
                pre = sv0[:pos]
                suf = sv0[pos + len(bk0):]
                if all(sv == f'{pre}{bk}{suf}' for bk, sv in items):
                    matched_ps = (pre, suf)
                    break
                start = pos + 1
            if matched_ps is None:
                exact_ok = False
                break
            exact_map[ak] = matched_ps
    if exact_ok:
        orig_chars = sum(len(sv) for sv in str_vals)
        sufs = {ps[1] for ps in exact_map.values()}
        new_chars = sum(len(ps[0]) + (0 if len(sufs) == 1 else len(ps[1])) for ps in exact_map.values()) + (len(next(iter(sufs))) if len(sufs) == 1 else 0)
        if orig_chars - new_chars >= 20:
            const_suf = next(iter(sufs)) if len(sufs) == 1 else ''
            return ('axis_b_exact', exact_map, '', const_suf, None, orig_chars - new_chars)

    # 2. Axis-A common prefix + bk + const_mid + residual + const_suf (e.g. `Paper Title (Part 1: Subtitle)`)
    lcp_by_a = {
        ak: (_common_prefix_str([sv for _, sv in by_a[ak]]) if len(by_a[ak]) >= 2 else '')
        for ak in a_keys
    }
    if all(len(p) >= 10 for p in lcp_by_a.values()):
        # Check if after `lcp_a`, every cell starts with `bk`
        if all(bk and sv[len(lcp_by_a[ak]):].startswith(bk) for (ak, bk), sv in zip(pairs, str_vals)):
            after_b = [sv[len(lcp_by_a[ak]) + len(bk):] for (ak, bk), sv in zip(pairs, str_vals)]
            # Detect shared delimiter prefix (e.g. `': '`, `' - '`) and shared 1-char closing suffix (e.g. `')'`)
            shared_mid = _common_prefix_str(after_b)
            # Trim shared_mid to punctuation/space delimiter (never swallow real words!)
            mid_clean = ''
            for ch in shared_mid:
                if not ch.isalnum():
                    mid_clean += ch
                else:
                    break
            after_mid = [s[len(mid_clean):] for s in after_b]
            const_suf = ''
            if after_mid and all(s.endswith(')') for s in after_mid):
                const_suf = ')'
                after_mid = [s[:-1] for s in after_mid]
            orig_chars = sum(len(sv) for sv in str_vals)
            new_chars = sum(len(p) for p in lcp_by_a.values()) + sum(len(r) for r in after_mid)
            if orig_chars - new_chars >= 30:
                return ('axis_b_residual', {ak: (lcp_by_a[ak], '') for ak in a_keys}, mid_clean, const_suf, after_mid, orig_chars - new_chars)

    # 3. Plain Axis-A common prefix + residual (tolerating singleton groups with `pre=''`)
    trimmed_lcp = {ak: (p if len(p) >= 6 else '') for ak, p in lcp_by_a.items()}
    if any(trimmed_lcp.values()):
        res_list = [sv[len(trimmed_lcp[ak]):] for (ak, _bk), sv in zip(pairs, str_vals)]
        orig_chars = sum(len(sv) for sv in str_vals)
        new_chars = sum(len(p) for p in trimmed_lcp.values()) + sum(len(r) for r in res_list)
        if orig_chars - new_chars >= 40:
            return ('prefix_residual', {ak: (trimmed_lcp[ak], '') for ak in a_keys}, '', '', res_list, orig_chars - new_chars)

    return None


def _try_uniform_call_wrapper(exprs: Sequence[str]) -> tuple[str, list[str]] | None:
    """If every expr in `exprs` is a 1-arg call `W(arg)` for the same safe wrapper `W`, return `(W, [arg_src, ...])`."""
    wrapper: str | None = None
    inner_args: list[str] = []
    for ex in exprs:
        try:
            node = ast.parse(ex, mode='eval').body
        except SyntaxError:
            return None
        match node:
            case ast.Call(func=ast.Name(id=w), args=[arg0], keywords=[]) if w in _SAFE_UNIFORM_WRAPPERS:
                if wrapper is None:
                    wrapper = w
                elif wrapper != w:
                    return None
                arg_s = ast.get_source_segment(ex, arg0) or ast.unparse(arg0)
                inner_args.append(arg_s.strip())
            case _:
                return None
    if wrapper is None or len(inner_args) < 4:
        return None
    return (wrapper, inner_args)


def _discover_data_axis_product_rows(
    base_name: str,
    leaf_names: Sequence[str],
    leaf_attrs: Sequence[Mapping[str, str]],
    attr_order: Sequence[str],
    registry_key_attr: str,
    base_defaults: Mapping[str, str] | None = None,
    *,
    short_axis_names: bool = True,
) -> tuple[CartesianDataAxisSpec, CartesianDataAxisSpec, tuple[CartesianTemplateAttr, ...], tuple[CartesianPerAxisTemplateAttr, ...], list[tuple[str, str]], tuple[str, ...], list[dict[str, str]], dict[str, str], int] | None:
    """Discover a 2D functional-dependency + template Cartesian factorization over `(leaf_names, leaf_attrs)`.

    Supports real attributes, optional attributes with defaults, virtual structural axes (`_owner`, `_caps`),
    multi-token lexical splits, and per-axis string prefix/suffix templates.
    Returns `(axis_a, axis_b, templates, per_axis_templates, leaf_key_pairs, residual_cols, residual_val_overrides, wrapper_by_col, restated_facts_removed)` or `None`.
    """
    k_leaves = len(leaf_names)
    if k_leaves < 4 or len(attr_order) < 2:
        return None
    base_def_map = dict(base_defaults or ())
    virtual_cols = _VIRTUAL_DATA_AXIS_COLS
    effective_attrs: list[dict[str, str]] = []
    common_attrs: list[str] = []
    for a in attr_order:
        present = sum(1 for la in leaf_attrs if a in la)
        if present >= 2 or a in base_def_map or a in virtual_cols:
            common_attrs.append(a)
    if len(common_attrs) < 2:
        return None
    for la in leaf_attrs:
        row: dict[str, str] = {}
        for a in common_attrs:
            if a in la:
                row[a] = la[a]
            elif a in base_def_map:
                row[a] = base_def_map[a]
            elif a == '_caps':
                row[a] = '()'
            else:
                row[a] = 'None'
        effective_attrs.append(row)

    cand_splits: list[tuple[str, list[tuple[str, str]]]] = []
    toks = [split_camel_tokens(ln) for ln in leaf_names]
    while all(len(t) > 1 for t in toks) and len({t[-1] for t in toks}) == 1:
        toks = [t[:-1] for t in toks]
    while all(len(t) > 1 for t in toks) and len({t[0] for t in toks}) == 1:
        toks = [t[1:] for t in toks]

    def _add_lexical_split(pairs: list[tuple[str, str]], label: str) -> None:
        a_set = {p[0] for p in pairs}
        b_set = {p[1] for p in pairs}
        if 2 <= len(a_set) < k_leaves and 2 <= len(b_set) < k_leaves and len(set(pairs)) == k_leaves:
            fill = k_leaves / (len(a_set) * len(b_set))
            if fill >= 0.5 or (fill >= 0.25 and k_leaves - (len(a_set) + len(b_set)) >= 3):
                cand_splits.append((label, pairs))

    lexical_splitters: tuple[tuple[int, Callable[[Sequence[str]], tuple[str, str]]], ...] = (
        (2, lambda t: (t[0].lower(), ''.join(t[1:]).lower())),
        (3, lambda t: ('_'.join(x.lower() for x in t[:2]), '_'.join(x.lower() for x in t[2:]))),
        (2, lambda t: (''.join(t[:-1]).lower(), t[-1].lower())),
        (3, lambda t: ('_'.join(x.lower() for x in t[:-2]), '_'.join(x.lower() for x in t[-2:]))),
        (2, lambda t: ('_'.join(x.lower() for x in t[:-1]), t[-1].lower())),
    )
    for need_toks, splitter_fn in lexical_splitters:
        if all(len(t) >= need_toks for t in toks):
            _add_lexical_split([splitter_fn(t) for t in toks], 'lexical')

    # Shared separator token before trailing axis (e.g. `SemanticCompletenessPart1` -> `('semantic_completeness', '1')`)
    if all(len(t) >= 3 for t in toks) and len({t[-2].lower() for t in toks}) == 1:
        sep_pairs = [('_'.join(x.lower() for x in t[:-2]), t[-1].lower()) for t in toks]
        _add_lexical_split(sep_pairs, 'lexical_sep')

    _TRIVIAL_AXIS_VALS = frozenset({'None', '', "''", '""', '()', 'False', 'True', '0'})
    low_card: list[str] = []
    for a in common_attrs:
        if a == registry_key_attr:
            continue
        vc = Counter(la[a] for la in effective_attrs)
        card = len(vc)
        max_card = min(24, max(2, k_leaves // 2)) if a in virtual_cols else max(2, k_leaves // 2)
        non_triv_rep = sum(1 for v, cnt in vc.items() if cnt >= 2 and v not in _TRIVIAL_AXIS_VALS)
        any_rep = sum(1 for cnt in vc.values() if cnt >= 2)
        if 2 <= card <= max_card and (non_triv_rep >= 2 or (card <= 3 and any_rep >= 2)):
            low_card.append(a)
    for i, ca in enumerate(low_card):
        for cb in low_card[i + 1:]:
            pairs = [(la[ca], la[cb]) for la in effective_attrs]
            a_set = {p[0] for p in pairs}
            b_set = {p[1] for p in pairs}
            uniq_cells = len(set(pairs))
            fill = uniq_cells / (len(a_set) * len(b_set))
            if 2 <= len(a_set) < k_leaves and 2 <= len(b_set) < k_leaves and uniq_cells >= 4:
                if fill >= 0.5 or (fill >= 0.20 and (k_leaves - len(a_set) - len(b_set)) >= 2):
                    cand_splits.append((f'attr:{ca}:{cb}', pairs))

    # Single structural axis + per-axis string templates (e.g. `SelfStudyDocument`: 6 domains x path/title prefixes)
    for ca in low_card:
        card = len({la[ca] for la in effective_attrs})
        if 2 <= card <= min(16, max(2, k_leaves // 2)):
            cand_splits.append((f'axis_tmpl:{ca}', [(la[ca], '') for la in effective_attrs]))

    best_result = None
    best_score = (0, 0)

    for split_kind, pairs in cand_splits:
        is_single_axis_tmpl = split_kind.startswith('axis_tmpl:')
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
            for la, (ak, bk) in zip(effective_attrs, pairs):
                v = la[col]
                by_a[ak].add(v)
                by_b[bk].add(v)
            fd_a = all(len(vs) == 1 for vs in by_a.values()) and len({next(iter(vs)) for vs in by_a.values()}) >= 2
            fd_b = (not is_single_axis_tmpl) and all(len(vs) == 1 for vs in by_b.values()) and len({next(iter(vs)) for vs in by_b.values()}) >= 2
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
        per_axis_templates: list[CartesianPerAxisTemplateAttr] = []
        residual_overrides: list[dict[str, str]] = [{} for _ in range(k_leaves)]
        wrapper_by_col: dict[str, str] = {}
        used_a_code: dict[str, str] | None = None
        used_b_code_col: str | None = None
        final_remaining: list[str] = []
        per_axis_char_savings = 0

        for col in remaining:
            if col in virtual_cols:
                final_remaining.append(col)
                continue
            unquoted = [_unquote_str_expr(la[col]) for la in effective_attrs]
            if any(u is None for u in unquoted):
                # Check uniform constructor wrapper (e.g. `Path(...)`)
                w_hit = _try_uniform_call_wrapper([la[col] for la in effective_attrs])
                if w_hit:
                    w_name, w_args = w_hit
                    wrapper_by_col[col] = w_name
                    for ci, wa in enumerate(w_args):
                        residual_overrides[ci][col] = wa
                final_remaining.append(col)
                continue
            str_vals = [u for u in unquoted if u is not None]
            matched_tmpl: CartesianTemplateAttr | None = None
            if not is_single_axis_tmpl:
                for _is_a_raw, a_cmap in a_code_variants:
                    for is_b_raw, b_cmap in b_code_variants:
                        if not is_b_raw and not b_cols:
                            continue
                        triples = [(a_cmap[ak], b_cmap[bk], sv) for (ak, bk), sv in zip(pairs, str_vals)]
                        tmpl = _synthesize_exact_string_template(col, triples)
                        if tmpl:
                            matched_tmpl = tmpl
                            used_a_code = a_cmap
                            if not is_b_raw:
                                used_b_code_col = next(bc for bc in b_cols if all(b_map[bk][bc] == b_cmap[bk] for bk in b_keys))
                            break
                    if matched_tmpl:
                        break
            if matched_tmpl:
                templates.append(matched_tmpl)
                continue

            # Try per-Axis-A string template / prefix decomposition (e.g. `relative_path` & `title`)
            pa_hit = _try_per_axis_string_template(col, a_keys, pairs, str_vals)
            if pa_hit:
                pa_kind, pa_pre_suf, pa_mid, pa_const_suf, pa_res_list, pa_csave = pa_hit
                pre_col_name = f'_pre_{col}'
                pre_idx = len(a_cols)
                a_cols.append(pre_col_name)
                for ak in a_keys:
                    a_map[ak][pre_col_name] = repr(pa_pre_suf[ak][0])
                suf_idx = -1
                if pa_kind == 'axis_b_exact' and not pa_const_suf and any(ps[1] for ps in pa_pre_suf.values()):
                    suf_col_name = f'_suf_{col}'
                    suf_idx = len(a_cols)
                    a_cols.append(suf_col_name)
                    for ak in a_keys:
                        a_map[ak][suf_col_name] = repr(pa_pre_suf[ak][1])
                per_axis_templates.append(CartesianPerAxisTemplateAttr(
                    attr_name=col,
                    kind=pa_kind,
                    pre_col_idx=pre_idx,
                    suf_col_idx=suf_idx,
                    const_mid=pa_mid,
                    const_suffix=pa_const_suf,
                ))
                per_axis_char_savings += pa_csave
                if pa_res_list:
                    final_remaining.append(col)
                    for ci, r_str in enumerate(pa_res_list):
                        residual_overrides[ci][col] = repr(r_str)
            else:
                final_remaining.append(col)

        real_a_cols = [c for c in a_cols if not c.startswith(('_pre_', '_suf_'))]
        factored_cols = len(real_a_cols) + len(b_cols) + len(templates) + len(per_axis_templates)
        if factored_cols == 0:
            continue

        # Compute exact repeated-value char savings on both axes (ignoring trivial default literals like `'None'`)
        a_counts = Counter(p[0] for p in pairs)
        b_counts = Counter(p[1] for p in pairs)
        a_char_save = sum(
            (a_counts[ak] - 1) * max(0, sum(len(a_map[ak][c]) for c in real_a_cols if a_map[ak][c] not in _TRIVIAL_AXIS_VALS) - 2)
            for ak in a_keys
        ) + per_axis_char_savings
        b_char_save = sum(
            (b_counts[bk] - 1) * max(0, sum(len(b_map[bk][c]) for c in b_cols if b_map[bk][c] not in _TRIVIAL_AXIS_VALS) - 2)
            for bk in b_keys
        )
        # Reject sparse axes where <2 non-trivial keys actually repeat (e.g. `None` x12 + 7 singleton regexes)
        if split_kind.startswith('attr:'):
            a_rep_keys = sum(1 for ak in a_keys if a_counts[ak] >= 2)
            b_rep_keys = sum(1 for bk in b_keys if b_counts[bk] >= 2)
            if a_rep_keys < 2 or b_rep_keys < 2:
                continue

        old_facts = k_leaves * factored_cols
        new_facts = m_cnt * (len(real_a_cols) + len(per_axis_templates)) + (0 if is_single_axis_tmpl else n_cnt * len(b_cols)) + len(templates)
        savings = old_facts - new_facts
        if savings <= 0:
            continue
        is_1x1_plain = False if (templates or per_axis_templates) else (len(real_a_cols) < 2 and len(b_cols) < 2)
        if is_single_axis_tmpl:
            if not per_axis_templates or per_axis_char_savings < 60:
                continue
        elif split_kind.startswith('attr:') and is_1x1_plain:
            if len(real_a_cols) < 2 and len(b_cols) < 2:
                major_a = a_char_save >= 120 and b_rep_keys >= 2
                major_b = b_char_save >= 120 and a_rep_keys >= 2
                both_compress = (a_char_save >= 14 and b_char_save >= 14) and savings >= 4
                if not (major_a or major_b or both_compress):
                    continue
        has_a_contribution = bool(a_cols) or bool(templates) or bool(per_axis_templates)
        has_b_contribution = is_single_axis_tmpl or bool(b_cols) or bool(templates) or any(pt.kind in ('axis_b_exact', 'axis_b_residual') for pt in per_axis_templates)
        if not has_a_contribution or not has_b_contribution:
            continue

        # Rank by real char compression + fact savings (preferring true 2-axis over 1-axis when both exist)
        two_axis_bonus = 0 if is_single_axis_tmpl else 40
        score = (savings * 8 + a_char_save + b_char_save + two_axis_bonus + (50 if split_kind == 'lexical_sep' else 0), savings)
        if score > best_score:
            best_score = score
            u_base = _upper_snake(base_name)
            a_vname = '_A' if short_axis_names else f'_{u_base}_A'
            b_vname = '_B' if short_axis_names else f'_{u_base}_B'
            use_idx_tuples = (split_kind.startswith(('attr:', 'axis_tmpl:')) and not templates)
            if use_idx_tuples:
                a_idx_map = {ak: str(i) for i, ak in enumerate(a_keys)}
                b_idx_map = {bk: str(i) for i, bk in enumerate(b_keys)}
                eff_pairs = [(a_idx_map[ak], '' if is_single_axis_tmpl else b_idx_map[bk]) for ak, bk in pairs]
                a_entries = tuple((a_idx_map[ak], tuple(a_map[ak][c] for c in a_cols)) for ak in a_keys)
                b_entries = () if is_single_axis_tmpl else tuple((b_idx_map[bk], tuple(b_map[bk][c] for c in b_cols)) for bk in b_keys)
            else:
                eff_pairs = [(used_a_code[ak] if used_a_code else ak, bk) for ak, bk in pairs]
                a_entries = tuple((used_a_code[ak] if used_a_code else ak, tuple(a_map[ak][c] for c in a_cols)) for ak in a_keys)
                b_entries = tuple((bk, tuple(b_map[bk][c] for c in b_cols)) for bk in b_keys)
            uses_b_in_pa = any(pt.kind in ('axis_b_exact', 'axis_b_residual') for pt in per_axis_templates)
            axis_a = CartesianDataAxisSpec(
                var_name=a_vname,
                key_var='_a',
                attr_names=tuple(a_cols),
                entries=a_entries,
                uses_key_as_code=bool(templates),
                is_indexed_tuple=use_idx_tuples,
            )
            axis_b = CartesianDataAxisSpec(
                var_name=b_vname,
                key_var='_b' if used_b_code_col is None else f'_{used_b_code_col}',
                attr_names=tuple(b_cols),
                entries=b_entries,
                uses_key_as_code=bool((templates and used_b_code_col is None) or uses_b_in_pa),
                is_indexed_tuple=use_idx_tuples,
            )
            best_result = (axis_a, axis_b, tuple(templates), tuple(per_axis_templates), eff_pairs, tuple(final_remaining), residual_overrides, wrapper_by_col, savings)

    return best_result


def _discover_data_axis_product(
    base_name: str,
    specs: Sequence[_SpecLeafRecord],
    attr_order: Sequence[str],
    registry_key_attr: str,
    base_defaults: Mapping[str, str] | None = None,
) -> tuple[CartesianDataAxisSpec, CartesianDataAxisSpec, tuple[CartesianTemplateAttr, ...], tuple[CartesianPerAxisTemplateAttr, ...], list[tuple[str, str]], tuple[str, ...], list[dict[str, str]], dict[str, str], int] | None:
    return _discover_data_axis_product_rows(
        base_name,
        [sp.cls_obj.facts.simple_name for sp in specs],
        [sp.class_attrs for sp in specs],
        attr_order,
        registry_key_attr,
        base_defaults,
    )


def screen_data_axis_product_attrs(
    base_name: str,
    leaf_names: Sequence[str],
    leaf_attrs: Sequence[Mapping[str, str]],
    registry_key_attr: str = '',
    base_defaults: Mapping[str, str] | None = None,
) -> tuple[tuple[int, int], int] | None:
    """Screen whether `(leaf_names, leaf_attrs)` has a compressing Mode 2 2D data-axis product; returns `((M, N), savings)` or `None`."""
    attr_order: list[str] = []
    for la in leaf_attrs:
        for k in la:
            if k not in attr_order:
                attr_order.append(k)
    res = _discover_data_axis_product_rows(base_name, leaf_names, leaf_attrs, attr_order, registry_key_attr, base_defaults)
    if res is None:
        return None
    ax_a, ax_b, _tmpls, _patmpls, _pairs, _rem, _rov, _wcol, savings = res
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
    ref_spec_keys: set[str] = set()

    def _collect_expr_deps(expr_s: str) -> None:
        try:
            tree = ast.parse(expr_s, mode='eval')
        except SyntaxError:
            return
        for n in ast.walk(tree):
            match n:
                case ast.Name(id=nid, ctx=ctx) if is_load_context(ctx):
                    ref_names.add(nid)
                case ast.Call(func=ast.Attribute(attr='member_named'), args=[ast.Constant(value=str() as sk)]):
                    ref_spec_keys.add(sk)

    for expr_s in extra_exprs:
        _collect_expr_deps(expr_s)
    for cell in cells:
        for _, v in cell.ctor_kwargs:
            _collect_expr_deps(v)
        for _, v in cell.residual_values:
            _collect_expr_deps(v)

    deleted_names = {c.leaf.cls_obj.facts.simple_name for c in cells}
    own_spec_keys = {c.spec_key for c in cells}
    ext_spec_keys = ref_spec_keys - own_spec_keys
    max_dep_line = base_end_line if table_fp == base_file_path else 0
    for st in table_parsed.syntax_index.module.body:
        names: list[str] = []
        if isinstance(st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.append(st.name)
        elif isinstance(st, ast.Assign):
            names.extend(t.id for t in st.targets if isinstance(t, ast.Name))
        elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            names.append(st.target.id)
        hit = any(nm in ref_names and nm not in deleted_names for nm in names)
        if not hit and ext_spec_keys and isinstance(st, (ast.Expr, ast.For)):
            has_reg = any(
                isinstance(n, ast.Attribute) and n.attr == 'register_specs'
                for n in ast.walk(st)
            )
            if has_reg and any(
                isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value in ext_spec_keys
                for n in ast.walk(st)
            ):
                hit = True
        if hit:
            end_l = st.end_lineno or st.lineno
            if end_l > max_dep_line:
                max_dep_line = end_l
    return max(first_leaf_line, max_dep_line)


def _classify_cartesian_family_contract(snapshot: CodemodSourceSnapshot, base: OverlapClass) -> _FamilyContract:
    """Classify the registration contract on `base`'s MRO, permitting pure cooperative `__init__` on non-dataclass ancestors."""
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
            if '__new__' in anc_facts.method_names:
                raise NeedsInput(f'`{anc_facts.qualname}.__new__` defines a custom constructor; cannot factor `{base.qualname}`.', NeededInput.PROOF)
            if '__init__' in anc_facts.method_names:
                init_fn = next((st for st in anc_cls.node.body if isinstance(st, ast.FunctionDef) and st.name == '__init__'), None)
                if init_fn is None or not _is_cooperative_noop_init(init_fn):
                    raise NeedsInput(f'`{anc_facts.qualname}.__init__` defines a custom constructor; cannot factor `{base.qualname}`.', NeededInput.PROOF)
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


def _extract_init_subclass_const_assigns(cls_node: ast.ClassDef, source: str) -> dict[str, str]:
    """Extract unconditional `cls.<attr> = <const>` assignments inside `__init_subclass__`."""
    init_fn = next((st for st in cls_node.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
    if init_fn is None or not init_fn.args.args:
        return {}
    cpar = init_fn.args.args[0].arg
    out: dict[str, str] = {}
    for st in _non_doc_stmts(init_fn.body):
        match st:
            case ast.Assign(
                targets=[ast.Attribute(value=ast.Name(id=cname), attr=aname)],
                value=ast.Constant() as cval,
            ) if cname == cpar and not aname.startswith('__'):
                out[aname] = (ast.get_source_segment(source, cval) or ast.unparse(cval)).strip()
    return out


def _class_has_declared_name_none(cls_node: ast.ClassDef) -> bool:
    """Return True iff `cls_node` explicitly passes `declared_name=None` in its class header."""
    for kw in cls_node.keywords:
        match kw:
            case ast.keyword(arg='declared_name', value=ast.Constant(value=None)):
                return True
    return False


def _owner_has_unimplemented_abstract_methods(
    snapshot: CodemodSourceSnapshot,
    owner_sym: str,
) -> bool:
    """Return True iff `owner_sym` still has any unimplemented `@abstractmethod` in its linearized MRO."""
    index = snapshot.overlap_class_index
    if owner_sym not in index.classes_by_symbol:
        return True
    try:
        mro = snapshot.class_overlap_verdicts.linearized(owner_sym)
    except (ValueError, NeedsInput):
        return True
    abstract_names: set[str] = set()
    for sym in reversed(mro):
        if sym not in index.classes_by_symbol:
            continue
        cls_o = OverlapClass.for_symbol(snapshot, sym)
        for st in cls_o.node.body:
            if isinstance(st, ast.FunctionDef):
                if _fn_is_abstract(st):
                    abstract_names.add(st.name)
                else:
                    abstract_names.discard(st.name)
    return bool(abstract_names)


def _is_safe_kept_behavioral_intermediate(
    snapshot: CodemodSourceSnapshot,
    child: OverlapClass,
    base_mro_syms: frozenset[str],
    parsed_by_path: Mapping[str, ParsedModule],
    *,
    require_declared_name_none: bool,
) -> tuple[dict[str, str], dict[str, str], dict[str, ast.expr], tuple[OverlapClass, ...]] | None:
    """Return `(inherited_attrs, attr_types, attr_nodes, extra_mro)` iff `child` is a safe kept subtype owner."""
    if _has_dataclass_decorator(child.node) or child.node.decorator_list:
        return None
    if require_declared_name_none and not _class_has_declared_name_none(child.node):
        return None
    for kw in child.node.keywords:
        if kw.arg == 'affix':
            return None
    index = snapshot.overlap_class_index
    try:
        mro = snapshot.class_overlap_verdicts.linearized(child.symbol)
    except (ValueError, NeedsInput):
        return None
    extra_mro: list[OverlapClass] = []
    for asym in mro:
        if asym in base_mro_syms or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        if asym not in index.classes_by_symbol:
            return None
        ac = OverlapClass.for_symbol(snapshot, asym)
        if _has_dataclass_decorator(ac.node):
            return None
        extra_mro.append(ac)
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    attr_nodes: dict[str, ast.expr] = {}
    for ac in reversed(extra_mro):
        ap = parsed_by_path.get(ac.file_path)
        if ap is None:
            return None
        for st in ac.node.body:
            match st:
                case ast.Expr(value=ast.Constant(value=str())) | ast.Pass():
                    continue
                case ast.Assign(targets=[ast.Name(id=nm)], value=val):
                    if nm == '__slots__':
                        if not (isinstance(val, (ast.Tuple, ast.List)) and not val.elts):
                            return None
                        continue
                    if nm.startswith('__'):
                        return None
                    attrs[nm] = (ast.get_source_segment(ap.source, val) or ast.unparse(val)).strip()
                    attr_nodes[nm] = val
                case ast.AnnAssign(target=ast.Name(id=nm), annotation=ann_node, value=val):
                    if nm.startswith('__'):
                        return None
                    ann_raw = (ast.get_source_segment(ap.source, ann_node) or ast.unparse(ann_node)).strip()
                    for pref in _CLASSVAR_PREFIXES:
                        if ann_raw.startswith(pref) and ann_raw.endswith(']'):
                            ann_raw = ann_raw[len(pref):-1].strip()
                            break
                    if ann_raw:
                        attr_types[nm] = ann_raw
                    if val is not None:
                        attrs[nm] = (ast.get_source_segment(ap.source, val) or ast.unparse(val)).strip()
                        attr_nodes[nm] = val
                case ast.FunctionDef(name=fn_name):
                    if fn_name == '__new__':
                        return None
                    if fn_name == '__init__' and not _is_cooperative_noop_init(st):
                        return None
                    if fn_name == '__init_subclass__':
                        if (
                            not init_subclass_is_non_enumerating(st, allow_cls_key_table=True)
                            and not is_default_falsy_kwarg_noop_init_subclass(st, ())
                            and not is_replayable_init_subclass_ast(st)
                        ):
                            return None
                case _:
                    return None
    return (attrs, attr_types, attr_nodes, tuple(extra_mro))


def _is_foldable_hollow_intermediate_ast(
    cls_node: ast.ClassDef,
    source: str,
    *,
    require_declared_name_none: bool,
) -> tuple[dict[str, str], dict[str, str], dict[str, ast.expr]] | None:
    """Return `(class_attrs, attr_types, attr_nodes)` iff `cls_node` is a pure hollow intermediate sub-base."""
    if cls_node.decorator_list:
        return None
    if require_declared_name_none and not _class_has_declared_name_none(cls_node):
        return None
    for kw in cls_node.keywords:
        if kw.arg != 'declared_name':
            return None
    attrs: dict[str, str] = {}
    attr_types: dict[str, str] = {}
    attr_nodes: dict[str, ast.expr] = {}
    for st in cls_node.body:
        match st:
            case ast.Expr(value=ast.Constant(value=str())) | ast.Pass():
                continue
            case ast.Assign(targets=[ast.Name(id=nm)], value=val):
                if nm.startswith('__'):
                    return None
                attrs[nm] = (_fast_source_segment(source, val) or ast.unparse(val)).strip()
                attr_nodes[nm] = val
            case ast.AnnAssign(target=ast.Name(id=nm), annotation=ann_node, value=val):
                if nm.startswith('__'):
                    return None
                ann_raw = (_fast_source_segment(source, ann_node) or ast.unparse(ann_node)).strip()
                for pref in _CLASSVAR_PREFIXES:
                    if ann_raw.startswith(pref) and ann_raw.endswith(']'):
                        ann_raw = ann_raw[len(pref):-1].strip()
                        break
                if ann_raw:
                    attr_types[nm] = ann_raw
                if val is not None:
                    attrs[nm] = (_fast_source_segment(source, val) or ast.unparse(val)).strip()
                    attr_nodes[nm] = val
            case _:
                return None
    return (attrs, attr_types, attr_nodes)


def _prune_redundant_capability_symbols(
    snapshot: CodemodSourceSnapshot,
    cap_syms: Sequence[str],
) -> tuple[str, ...]:
    """Deduplicate capability symbols and drop any ancestor already implied by a more-derived capability."""
    uniq = tuple(dict.fromkeys(cap_syms))
    if len(uniq) <= 1:
        return uniq
    verdicts = snapshot.class_overlap_verdicts
    strict_ancs: set[str] = set()
    for sym in uniq:
        try:
            mro = verdicts.linearized(sym)
        except (ValueError, NeedsInput):
            continue
        strict_ancs.update(mro[1:])
    return tuple(sym for sym in uniq if sym not in strict_ancs)


def _intermediate_has_non_base_refs(
    snapshot: CodemodSourceSnapshot,
    interm: OverlapClass,
    collapsed_and_interm_syms: frozenset[str],
) -> bool:
    """Return True if `interm` is referenced outside class-base lists of collapsed descendants or in `__all__`."""
    index = snapshot.overlap_class_index
    for cs in index.children_by_symbol.get(interm.symbol, ()):
        if cs not in collapsed_and_interm_syms:
            return True
    iname = interm.facts.simple_name
    for pm in _snapshot_modules_by_token(snapshot).get(iname, ()):
        tree = pm.syntax_index.module
        skip_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for b in node.bases:
                    for sub in ast.walk(b):
                        skip_ids.add(id(sub))
            elif isinstance(node, _IMPORT_STMT_TYPES):
                for sub in ast.walk(node):
                    skip_ids.add(id(sub))
        for node in ast.walk(tree):
            match node:
                case ast.Name(id=nid) if nid == iname and id(node) not in skip_ids:
                    return True
                case ast.Constant(value=val) if val == iname:
                    for st in tree.body:
                        if isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == '__all__' for t in st.targets):
                            if any(sub is node for sub in ast.walk(st.value)):
                                return True
    return False


def _surviving_subclass_is_instantiated(
    snapshot: CodemodSourceSnapshot,
    surviving_syms: Sequence[str],
) -> bool:
    """Return True if any surviving subclass (or its descendant) is directly instantiated via `Sub(...)`."""
    index = snapshot.overlap_class_index
    names: set[str] = set()
    for sym in surviving_syms:
        if sym in index.classes_by_symbol:
            names.add(index.classes_by_symbol[sym].simple_name)
        for dsym in index.descendant_symbols(sym):
            if dsym in index.classes_by_symbol:
                names.add(index.classes_by_symbol[dsym].simple_name)
    if not names:
        return False
    by_tok = _snapshot_modules_by_token(snapshot)
    seen_fps: set[str] = set()
    for nm in sorted(names):
        for pm in by_tok.get(nm, ()):
            if pm.file_path in seen_fps:
                continue
            seen_fps.add(pm.file_path)
            for node in ast.walk(pm.syntax_index.module):
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Name) and node.func.id in names:
                        return True
                    if isinstance(node.func, ast.Attribute) and node.func.attr in names:
                        return True
    return False


def _rewrite_intra_leaf_refs_in_expr(
    expr_src: str,
    ref_map: Mapping[str, str],
) -> tuple[str, frozenset[str]]:
    """Rewrite load-context references to collapsed sibling leaf names using `ref_map`."""
    if not ref_map:
        return (expr_src, frozenset())
    try:
        tree = ast.parse(expr_src, mode='eval')
    except SyntaxError:
        return (expr_src, frozenset())
    local_targets = {
        n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and not is_load_context(n.ctx)
    }
    hits: list[ast.Name] = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.Name) and is_load_context(n.ctx) and n.id in ref_map and n.id not in local_targets
    ]
    if not hits:
        return (expr_src, frozenset())
    matched_names = frozenset(h.id for h in hits)
    if '\n' not in expr_src and all(h.end_col_offset is not None for h in hits):
        out = expr_src
        for h in sorted(hits, key=lambda n: n.col_offset, reverse=True):
            assert h.end_col_offset is not None
            out = out[:h.col_offset] + ref_map[h.id] + out[h.end_col_offset:]
        return (out, matched_names)
    # Multi-line expression fallback via AST node replacement
    class _LeafNameRewriter(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.AST:
            if is_load_context(node.ctx) and node.id in ref_map and node.id not in local_targets:
                return ast.parse(ref_map[node.id], mode='eval').body
            return node
    new_tree = _LeafNameRewriter().visit(tree)
    ast.fix_missing_locations(new_tree)
    return (ast.unparse(new_tree), matched_names)


def _compute_wave_batches(
    cell_indices: Sequence[int],
    same_file_deps: Mapping[int, frozenset[int]],
    lineno_by_idx: Mapping[int, int],
) -> tuple[tuple[int, ...], ...] | None:
    """Partition `cell_indices` into acyclic topological waves preserving source order."""
    idx_set = set(cell_indices)
    wave_of: dict[int, int] = {}
    for idx in cell_indices:
        deps = same_file_deps.get(idx, frozenset()) & idx_set
        if any(lineno_by_idx[d] >= lineno_by_idx[idx] for d in deps):
            return None
        w = 0
        for d in deps:
            if d not in wave_of:
                return None
            if wave_of[d] + 1 > w:
                w = wave_of[d] + 1
        wave_of[idx] = w
    max_w = max(wave_of.values(), default=0)
    return tuple(tuple(idx for idx in cell_indices if wave_of[idx] == w) for w in range(max_w + 1))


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
    contract = _classify_cartesian_family_contract(snapshot, base)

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

    # Ensure no custom __init__/__new__ on non-dataclass ancestors (except pure cooperative `super().__init__(**kwargs)`)
    for asym in contract.linearized_mro:
        if asym not in index.classes_by_symbol or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        ac = OverlapClass.for_symbol(snapshot, asym)
        if not _has_dataclass_decorator(ac.node):
            for st in ac.node.body:
                if isinstance(st, ast.FunctionDef) and st.name == '__new__':
                    raise NeedsInput(f'Ancestor `{ac.qualname}` defines custom `__new__`.', NeededInput.PROOF)
                if isinstance(st, ast.FunctionDef) and st.name == '__init__' and not _is_cooperative_noop_init(st):
                    raise NeedsInput(f'Ancestor `{ac.qualname}` defines custom `__init__`.', NeededInput.PROOF)

    # Check .__subclasses__() reads on base (indexed by token — O(1) instead of scanning all modules)
    if not contract.uses_value_family and not contract.uses_autoregister:
        if _node_accesses_subclasses_dunder(base.node):
            raise NeedsInput(f'`{base.qualname}` is inspected via `.__subclasses__()`.', NeededInput.PROOF)
        sub_tok = f'{base.facts.simple_name}.__subclasses__'
        for pm in _snapshot_modules_by_token(snapshot).get(base.facts.simple_name, ()):
            if sub_tok in pm.source:
                raise NeedsInput(f'`{base.qualname}` is inspected via `.__subclasses__()`.', NeededInput.PROOF)

    # Collect candidate leaves (direct + multi-level foldable hollow intermediates)
    direct_children = sorted(
        (OverlapClass.for_symbol(snapshot, cs) for cs in index.children_by_symbol.get(base.symbol, ()) if cs in index.classes_by_symbol),
        key=lambda c: (c.file_path, c.node.lineno),
    )
    base_is_dc = _has_dataclass_decorator(base.node)
    base_params = _dataclass_params_for_class(snapshot, base) if base_is_dc else ()
    base_dc_field_names = frozenset(p.name for p in base_params)
    base_mro_syms = frozenset(contract.linearized_mro)

    # Precompute base MRO member names (attrs + methods) so axis mixins reading base MRO attrs/methods are recognized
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
            elif isinstance(st, ast.FunctionDef) and not st.name.startswith('__'):
                existing_base_names.add(st.name)
    base_mro_member_names = frozenset(existing_base_names) | frozenset(base_mro_attr_names)

    # Multi-level BFS through foldable hollow intermediates AND kept behavioral subtype intermediates
    # Each entry: (leaf_cls, hollow_chain, owner_cls, kept_extra_mro, kept_attrs, kept_types, kept_nodes)
    type _IntermStep = tuple[OverlapClass, dict[str, str], dict[str, str], dict[str, ast.expr], tuple[_AxisMixinProfile, ...]]
    type _LeafWalkEntry = tuple[
        OverlapClass,
        tuple[_IntermStep, ...],
        OverlapClass | None,
        tuple[OverlapClass, ...],
        dict[str, str],
        dict[str, str],
        dict[str, ast.expr],
    ]
    cand_leaf_entries: list[_LeafWalkEntry] = []
    foldable_interms_by_sym: dict[str, OverlapClass] = {}
    kept_behavioral_by_sym: dict[str, OverlapClass] = {}
    require_dn_none = contract.uses_declared_family or contract.uses_value_family

    def _walk_descendants(
        parent_cls: OverlapClass,
        chain: tuple[_IntermStep, ...],
        visited_syms: set[str],
        owner_cls: OverlapClass | None,
        kept_extra_mro: tuple[OverlapClass, ...],
        kept_attrs: dict[str, str],
        kept_types: dict[str, str],
        kept_nodes: dict[str, ast.expr],
    ) -> None:
        children = sorted(
            (OverlapClass.for_symbol(snapshot, cs) for cs in index.children_by_symbol.get(parent_cls.symbol, ()) if cs in index.classes_by_symbol),
            key=lambda c: (c.file_path, c.node.lineno),
        )
        chain_syms = {base.symbol, *(step[0].symbol for step in chain), *(kc.symbol for kc in kept_extra_mro)}
        for child in children:
            if child.symbol in visited_syms:
                continue
            visited_syms.add(child.symbol)
            if not index.children_by_symbol.get(child.symbol):
                cand_leaf_entries.append((child, chain, owner_cls, kept_extra_mro, kept_attrs, kept_types, kept_nodes))
                continue
            if _has_dataclass_decorator(child.node):
                continue
            c_parsed = parsed_by_path.get(child.file_path)
            if c_parsed is None:
                continue
            # 1. Try pure foldable hollow intermediate first (deletable when 0 non-base refs)
            hollow_parts = _is_foldable_hollow_intermediate_ast(
                child.node, c_parsed.source, require_declared_name_none=require_dn_none,
            )
            if hollow_parts is not None:
                i_attrs, i_types, i_nodes = hollow_parts
                i_extra_syms = [
                    rb for rb in child.facts.resolved_base_symbols
                    if rb not in chain_syms and rb.rsplit('.', 1)[-1] not in ('ABC', 'object')
                ]
                i_raw_extra = [
                    bn for b in child.node.bases
                    if (bn := base_simple_name(b)) is not None
                    and bn != parent_cls.facts.simple_name
                    and bn != base.facts.simple_name
                    and bn not in {kc.facts.simple_name for kc in kept_extra_mro}
                    and bn not in ('ABC', 'object')
                ]
                if len(i_extra_syms) == len(i_raw_extra):
                    i_profs: list[_AxisMixinProfile] = []
                    i_ok = True
                    for esym in i_extra_syms:
                        prof = _classify_axis_mixin_snapshot(
                            snapshot, esym, base_mro_syms, parsed_by_path, base_mro_member_names=base_mro_member_names,
                        )
                        if prof is None:
                            i_ok = False
                            break
                        i_profs.append(prof)
                    if i_ok and (not (contract.uses_declared_family or contract.uses_value_family or contract.uses_autoregister) or all(p.kind in ('marker', 'data') for p in i_profs)):
                        foldable_interms_by_sym[child.symbol] = child
                        _walk_descendants(
                            child,
                            (*chain, (child, i_attrs, i_types, i_nodes, tuple(i_profs))),
                            visited_syms,
                            owner_cls,
                            kept_extra_mro,
                            kept_attrs,
                            kept_types,
                            kept_nodes,
                        )
                        continue
            # 2. Kept behavioral subtype intermediate (keeps `child` as concrete MRO owner; folds its descendants!)
            if contract.uses_declared_family or contract.uses_value_family or contract.uses_autoregister:
                kept_parts = _is_safe_kept_behavioral_intermediate(
                    snapshot, child, base_mro_syms, parsed_by_path, require_declared_name_none=require_dn_none,
                )
                if kept_parts is not None:
                    k_attrs, k_types, k_nodes, k_extra_mro = kept_parts
                    kept_behavioral_by_sym[child.symbol] = child
                    _walk_descendants(
                        child,
                        chain,
                        visited_syms,
                        child,
                        k_extra_mro,
                        k_attrs,
                        k_types,
                        k_nodes,
                    )

    _walk_descendants(base, (), {base.symbol}, None, (), {}, {}, {})
    cand_leaf_entries.sort(key=lambda it: (it[0].file_path, it[0].node.lineno))
    if subclasses:
        wanted = {OverlapClass.require(snapshot, st).symbol for st in subclasses}
        cand_leaf_entries = [it for it in cand_leaf_entries if it[0].symbol in wanted]

    NeedsInput.fail_if(len(cand_leaf_entries) < min_leaves, f'`{base.qualname}` has fewer than {min_leaves} leaf subclasses.', NeededInput.PROOF)

    # Pre-scan leaf attribute names across candidates so kept behavioral intermediates only forward overridden/base fields
    all_leaf_defined_attrs: set[str] = set(base_mro_attr_names)
    for leaf_pre, interm_pre, owner_pre, _kmro_pre, _ka_pre, _kt_pre, _kn_pre in cand_leaf_entries:
        for _ic, ia_pre, _it, _in, _ip in interm_pre:
            all_leaf_defined_attrs.update(ia_pre)
        for st_p in leaf_pre.node.body:
            if isinstance(st_p, ast.Assign) and len(st_p.targets) == 1 and isinstance(st_p.targets[0], ast.Name) and not st_p.targets[0].id.startswith('__'):
                all_leaf_defined_attrs.add(st_p.targets[0].id)
            elif isinstance(st_p, ast.AnnAssign) and isinstance(st_p.target, ast.Name) and not st_p.target.id.startswith('__'):
                all_leaf_defined_attrs.add(st_p.target.id)

    # Extract leaf parts + classify extra-base mixins (direct and folded through hollow/kept intermediates)
    mi_candidates: list[tuple[_SpecLeafRecord, tuple[_AxisMixinProfile, ...]]] = []
    data_candidates: list[_SpecLeafRecord] = []
    data_markers_by_sym: dict[str, tuple[str, ...]] = {}
    data_marker_profs_by_sym: dict[str, tuple[_AxisMixinProfile, ...]] = {}
    foldable_data_extra: list[tuple[_SpecLeafRecord, tuple[_AxisMixinProfile, ...]]] = []
    lattice_candidates: list[tuple[_SpecLeafRecord, tuple[str, ...], tuple[str, ...], OverlapClass | None, tuple[OverlapClass, ...]]] = []
    # For each lattice candidate: (folded_spec_rec, raw_extra_cap_syms, hollow_interm_chain_syms, kept_owner_cls, kept_extra_mro)
    abstract_owner_cache: dict[str, bool] = {}

    def _is_abstract_owner(osym: str) -> bool:
        if osym not in abstract_owner_cache:
            abstract_owner_cache[osym] = _owner_has_unimplemented_abstract_methods(snapshot, osym)
        return abstract_owner_cache[osym]

    def _pure_data_attr_expr(prof: _AxisMixinProfile, an: str, dv: str) -> str:
        if dv:
            try:
                node_dv = ast.parse(dv, mode='eval').body
                if isinstance(node_dv, ast.Constant):
                    return dv
            except SyntaxError:
                pass
        return f'{prof.simple_name}.{an}'

    for leaf, interm_chain, owner_cls, kept_extra_mro, kept_attrs, kept_types, kept_nodes in cand_leaf_entries:
        if index.children_by_symbol.get(leaf.symbol):
            continue
        effective_owner_sym = owner_cls.symbol if owner_cls is not None else base.symbol
        l_parsed = parsed_by_path[leaf.file_path]
        # Direct parent short name in leaf's bases (could be hollow interm, kept owner, or base)
        direct_parent_candidates = [
            *(step[0].facts.simple_name for step in reversed(interm_chain)),
            *((owner_cls.facts.simple_name,) if owner_cls is not None else ()),
            base.facts.simple_name,
        ]
        leaf_base_names = {bn for b in leaf.node.bases if (bn := base_simple_name(b)) is not None}
        parent_short = next((pn for pn in direct_parent_candidates if pn in leaf_base_names), direct_parent_candidates[0])
        parts = _extract_cartesian_leaf_parts(
            leaf.node,
            l_parsed.source,
            parent_short,
            allow_declared_name=contract.uses_declared_family or contract.uses_value_family,
            base_dc_field_names=base_dc_field_names,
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
        chain_syms = {base.symbol, *(step[0].symbol for step in interm_chain), *(kc.symbol for kc in kept_extra_mro)}
        chain_names = {base.facts.simple_name, *(step[0].facts.simple_name for step in interm_chain), *(kc.facts.simple_name for kc in kept_extra_mro)}
        extra_bases = tuple(eb for eb in extra_bases if eb not in chain_names)
        resolved_extra_syms: list[str] = []
        extra_ok = True
        for rb in leaf.facts.resolved_base_symbols:
            if rb in chain_syms or rb.rsplit('.', 1)[-1] in ('ABC', 'object'):
                continue
            resolved_extra_syms.append(rb)
        if extra_bases and len(resolved_extra_syms) != len(extra_bases):
            extra_ok = False

        leaf_profs: list[_AxisMixinProfile] = []
        if extra_bases and extra_ok:
            for esym in resolved_extra_syms:
                prof = _classify_axis_mixin_snapshot(
                    snapshot, esym, base_mro_syms, parsed_by_path, base_mro_member_names=base_mro_member_names,
                )
                if prof is None:
                    extra_ok = False
                    break
                leaf_profs.append(prof)
        if not extra_ok:
            continue

        # Build folded attrs (kept intermediates + hollow intermediates + pure-data extra bases + leaf own attrs + __init_subclass__ const assigns)
        combined_profs: list[_AxisMixinProfile] = []
        for _icls, _ia, _it, _in, iprofs in interm_chain:
            combined_profs.extend(iprofs)
        combined_profs.extend(leaf_profs)

        all_pure_data_or_marker = all(p.kind in ('marker', 'data') for p in combined_profs)
        if not interm_chain and owner_cls is None:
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
            if leaf_profs and any(p.kind != 'marker' for p in leaf_profs):
                mi_candidates.append((sp_rec, tuple(leaf_profs)))
                if all_pure_data_or_marker:
                    foldable_data_extra.append((sp_rec, tuple(leaf_profs)))
            elif leaf_profs and all(p.kind == 'marker' for p in leaf_profs):
                data_candidates.append(sp_rec)
                data_markers_by_sym[sp_rec.cls_obj.symbol] = tuple(p.simple_name for p in leaf_profs)
                data_marker_profs_by_sym[sp_rec.cls_obj.symbol] = tuple(leaf_profs)
            else:
                data_candidates.append(sp_rec)

        # Build folded record for Mode 1D (marker_capability_lattice / kept behavioral subtype trees) or multi-level Mode 1A/1B/1C
        if all_pure_data_or_marker and not _is_abstract_owner(effective_owner_sym):
            merged_attrs: dict[str, str] = {}
            merged_types: dict[str, str] = {}
            merged_nodes: dict[str, ast.expr] = {}
            # 0. Kept behavioral intermediate class attrs (only attrs declared on base MRO or overridden by leaves)
            for an_k, av_k in kept_attrs.items():
                if an_k in all_leaf_defined_attrs:
                    merged_attrs[an_k] = av_k
                    if an_k in kept_nodes:
                        merged_nodes[an_k] = kept_nodes[an_k]
            for an_k, at_k in kept_types.items():
                if an_k in all_leaf_defined_attrs:
                    merged_types[an_k] = at_k
            # 1. Pure-data extra base attrs (outer-to-inner)
            for p in combined_profs:
                if p.kind == 'data':
                    for an, (dv, ann) in p.own_attrs.items():
                        merged_attrs[an] = _pure_data_attr_expr(p, an, dv)
                        if ann and ann != 'object':
                            merged_types[an] = ann
            # 2. Hollow intermediate class attrs (outer-to-inner)
            for _icls, i_attrs, i_types, i_nodes, _iprofs in interm_chain:
                merged_attrs.update(i_attrs)
                merged_types.update(i_types)
                merged_nodes.update(i_nodes)
            # 3. Leaf's own class attrs
            merged_attrs.update(leaf_attrs)
            merged_types.update(leaf_attr_types)
            merged_nodes.update(leaf_attr_nodes)
            # 4. Unconditional `__init_subclass__` `cls.<attr> = <const>` from any data extra base (runs after body!)
            for p in combined_profs:
                if p.kind == 'data':
                    for p_anc_sym in p.mro_symbols:
                        if p_anc_sym in base_mro_syms or p_anc_sym not in index.classes_by_symbol:
                            continue
                        p_anc = OverlapClass.for_symbol(snapshot, p_anc_sym)
                        p_src = parsed_by_path[p_anc.file_path].source
                        for an, cv_src in _extract_init_subclass_const_assigns(p_anc.node, p_src).items():
                            merged_attrs[an] = cv_src
            folded_rec = _SpecLeafRecord(
                cls_obj=leaf,
                module_name=l_parsed.module_name,
                declared_name=decl_name,
                class_attrs=merged_attrs,
                class_attr_types=merged_types,
                class_attr_nodes=merged_nodes,
                const_methods=leaf_const_methods,
                dc_default_overrides=dc_overrides,
                raw_methods={},
                extra_base_names=tuple(p.simple_name for p in combined_profs),
                extra_base_symbols=tuple(p.symbol for p in combined_profs),
            )
            lattice_candidates.append((
                folded_rec,
                tuple(p.symbol for p in combined_profs),
                tuple(step[0].symbol for step in interm_chain),
                owner_cls,
                kept_extra_mro,
            ))
        elif interm_chain and owner_cls is None and any(p.kind != 'marker' for p in combined_profs):
            # Multi-level hollow intermediate carrying method-bearing orthogonal MI mixins (e.g. GameDataCorpus)
            merged_attrs_m: dict[str, str] = {}
            merged_types_m: dict[str, str] = {}
            merged_nodes_m: dict[str, ast.expr] = {}
            for _icls, i_attrs, i_types, i_nodes, _iprofs in interm_chain:
                merged_attrs_m.update(i_attrs)
                merged_types_m.update(i_types)
                merged_nodes_m.update(i_nodes)
            merged_attrs_m.update(leaf_attrs)
            merged_types_m.update(leaf_attr_types)
            merged_nodes_m.update(leaf_attr_nodes)
            mi_rec = _SpecLeafRecord(
                cls_obj=leaf,
                module_name=l_parsed.module_name,
                declared_name=decl_name,
                class_attrs=merged_attrs_m,
                class_attr_types=merged_types_m,
                class_attr_nodes=merged_nodes_m,
                const_methods=leaf_const_methods,
                dc_default_overrides=dc_overrides,
                raw_methods={},
                extra_base_names=tuple(p.simple_name for p in combined_profs),
                extra_base_symbols=tuple(p.symbol for p in combined_profs),
            )
            mi_candidates.append((mi_rec, tuple(combined_profs)))

    mode_chosen: Literal['mi_axis_composition', 'data_axis_product', 'marker_capability_lattice']
    mi_axes: tuple[CartesianMiAxisSpec, ...] = ()
    data_axis_a: CartesianDataAxisSpec | None = None
    data_axis_b: CartesianDataAxisSpec | None = None
    data_templates: tuple[CartesianTemplateAttr, ...] = ()
    data_per_axis_templates: tuple[CartesianPerAxisTemplateAttr, ...] = ()
    data_residual_cols: tuple[str, ...] = ()
    data_residual_overrides: list[dict[str, str]] = []
    data_wrapper_by_col: dict[str, str] = {}
    base_defaults_map: dict[str, str] = {}
    chosen_specs: list[_SpecLeafRecord] = []
    leaf_axis_kwargs: list[dict[str, str]] = []
    leaf_markers: list[tuple[str, ...]] = []
    leaf_marker_syms: list[tuple[str, ...]] = []
    data_leaf_pairs: list[tuple[str, str]] = []
    deleted_interm_syms: set[str] = set()
    kept_interm_syms: set[str] = set()
    leaf_owner_classes: list[OverlapClass | None] = []
    used_kept_behavioral_mro: dict[str, OverlapClass] = {}
    restated_facts_removed = 0

    # Priority 1: Mode 1A/1B/1C (mi_axis_composition) when orthogonal non-marker MI axes exist
    if len(mi_candidates) >= 2 and (len(mi_candidates) + len(data_candidates)) >= min_leaves:
        combined_mi = list(mi_candidates) + [
            (sp, data_marker_profs_by_sym.get(sp.cls_obj.symbol, ())) for sp in data_candidates
        ]
        combined_mi.sort(key=lambda it: (it[0].cls_obj.file_path, it[0].cls_obj.node.lineno))
        mi_res = _discover_mi_axes_for_leaves(
            snapshot, base, base_mro_syms, parsed_by_path, combined_mi,
            frozenset(existing_base_names), frozenset(base_mro_attr_names), base_mro_member_names,
        )
        if mi_res is None and len(mi_candidates) >= min_leaves:
            mi_res = _discover_mi_axes_for_leaves(
                snapshot, base, base_mro_syms, parsed_by_path, mi_candidates,
                frozenset(existing_base_names), frozenset(base_mro_attr_names), base_mro_member_names,
            )
            combined_mi = list(mi_candidates)
        if mi_res is not None:
            cand_axes, cand_axis_kw, cand_markers = mi_res
            # Prefer Mode 1D (marker_capability_lattice) if Mode 1A only covers a smaller subset while Mode 1D covers strictly more leaves
            if len(combined_mi) >= len(lattice_candidates):
                mi_axes, leaf_axis_kwargs, leaf_markers = cand_axes, cand_axis_kw, cand_markers
                chosen_specs = [sp for sp, _ in combined_mi]
                mode_chosen = 'mi_axis_composition'
                restated_facts_removed = sum(
                    len(chosen_specs) * (
                        len(ax.post_init_attrs)
                        + len(ax.post_init_fallback_attrs)
                        + len(ax.property_attrs)
                        + len(ax.delegated_methods)
                        + len(ax.cooperative_methods)
                    )
                    for ax in mi_axes
                )

    # Priority 2: Mode 2 (data_axis_product) on direct pure_data_specs ONLY when lattice_candidates does not cover strictly more leaves
    if not chosen_specs and len(lattice_candidates) <= len(data_candidates) + len(foldable_data_extra):
        pure_data_specs = [sp for sp in data_candidates if not sp.const_methods]
        folded_markers_by_sym: dict[str, tuple[str, ...]] = dict(data_markers_by_sym)
        for fsp, fprofs in foldable_data_extra:
            if fsp.const_methods:
                continue
            merged_attrs_d = dict(fsp.class_attrs)
            merged_types_d = dict(fsp.class_attr_types)
            for p in fprofs:
                if p.kind == 'data':
                    for an, (_dv, ann) in p.own_attrs.items():
                        if an not in merged_attrs_d:
                            merged_attrs_d[an] = f'{p.simple_name}.{an}'
                            merged_types_d[an] = ann
            folded_rec_d = _SpecLeafRecord(
                cls_obj=fsp.cls_obj,
                module_name=fsp.module_name,
                declared_name=fsp.declared_name,
                class_attrs=merged_attrs_d,
                class_attr_types=merged_types_d,
                class_attr_nodes=fsp.class_attr_nodes,
                const_methods=fsp.const_methods,
                dc_default_overrides=fsp.dc_default_overrides,
                raw_methods={},
                extra_base_names=fsp.extra_base_names,
                extra_base_symbols=fsp.extra_base_symbols,
            )
            pure_data_specs.append(folded_rec_d)
            folded_markers_by_sym[fsp.cls_obj.symbol] = tuple(p.simple_name for p in fprofs if p.kind == 'marker')
        pure_data_specs.sort(key=lambda sp: (sp.cls_obj.file_path, sp.cls_obj.node.lineno))

        if len(pure_data_specs) >= 4:
            attr_order_all: list[str] = []
            for sp in pure_data_specs:
                for an in sp.class_attrs:
                    if an not in attr_order_all:
                        attr_order_all.append(an)
            for an in attr_order_all:
                _, b_def, _ = _base_mro_attr_annotation_and_default(snapshot, base, contract.linearized_mro, an)
                if b_def:
                    base_defaults_map[an] = b_def
            d_res = _discover_data_axis_product(
                base.facts.simple_name, pure_data_specs, attr_order_all, contract.autoregister_key, base_defaults_map,
            )
            if d_res is not None:
                (
                    data_axis_a,
                    data_axis_b,
                    data_templates,
                    data_per_axis_templates,
                    data_leaf_pairs,
                    data_residual_cols,
                    data_residual_overrides,
                    data_wrapper_by_col,
                    restated_facts_removed,
                ) = d_res
                chosen_specs = pure_data_specs
                leaf_markers = [folded_markers_by_sym.get(sp.cls_obj.symbol, ()) for sp in chosen_specs]
                mode_chosen = 'data_axis_product'

    # Priority 3: Mode 1D (marker_capability_lattice / kept behavioral subtype trees) — M x 2^k capability lattice + multi-level folding
    if not chosen_specs and len(lattice_candidates) >= min_leaves:
        # Pre-filter kept behavioral intermediates whose concrete `@classmethod`s touching spec/base attrs cannot be promoted
        # to `@_DualMethod`, leaving those branches as untouched surviving subclasses instead of aborting the entire family.
        if any(ocls is not None for _, _, _, ocls, _ in lattice_candidates):
            cand_spec_attrs_pre: set[str] = set(base_mro_attr_names)
            if contract.uses_declared_family or contract.uses_value_family:
                cand_spec_attrs_pre.update(('declared_name', 'selection_key'))
            for sp_pre, _, _, _, _ in lattice_candidates:
                cand_spec_attrs_pre.update(sp_pre.class_attrs)
            base_ready_pre: set[str] = set(safe_super_methods_for_mro(snapshot, base, contract.linearized_mro, ()))
            for asym_p in reversed(contract.linearized_mro):
                if asym_p not in index.classes_by_symbol or asym_p.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                    continue
                ac_p = OverlapClass.for_symbol(snapshot, asym_p)
                base_ready_pre.update(_ancestor_dual_ready_methods(ac_p))
                for st_p in ac_p.node.body:
                    if (
                        isinstance(st_p, ast.FunctionDef)
                        and not st_p.name.startswith('__')
                        and st_p.name not in _SKIP_DUAL_CM_NAMES
                        and st_p.args.args
                    ):
                        decs_p = {_decorator_name(d) for d in st_p.decorator_list}
                        if 'classmethod' in decs_p and 'abstractmethod' not in decs_p and _classmethod_is_dual_safe(st_p, safe_super_methods=frozenset(base_ready_pre)):
                            base_ready_pre.add(st_p.name)
            bad_kept_owners: set[str] = set()
            owner_mro_map: dict[str, tuple[OverlapClass, ...]] = {}
            for _, _, _, ocls_p, kmro_p in lattice_candidates:
                if ocls_p is not None and ocls_p.symbol not in owner_mro_map:
                    owner_mro_map[ocls_p.symbol] = kmro_p
            for osym_p, kmro_p in owner_mro_map.items():
                topo_p = sorted(
                    kmro_p,
                    key=lambda kc: (len(snapshot.class_overlap_verdicts.linearized(kc.symbol)), kc.file_path, kc.node.lineno),
                )
                ready_p: dict[str, set[str]] = {}
                owner_bad = False
                for kc_p in topo_p:
                    kc_mro_p = snapshot.class_overlap_verdicts.linearized(kc_p.symbol)
                    kc_safe_p = set(base_ready_pre)
                    for anc_s in kc_mro_p[1:]:
                        if anc_s in ready_p:
                            kc_safe_p.update(ready_p[anc_s])
                    kc_now_p = set(_ancestor_dual_ready_methods(kc_p))
                    for st_k in kc_p.node.body:
                        if (
                            not isinstance(st_k, ast.FunctionDef)
                            or st_k.name.startswith('__')
                            or st_k.name in _SKIP_DUAL_CM_NAMES
                            or not st_k.args.args
                        ):
                            continue
                        decs_kp = {_decorator_name(d) for d in st_k.decorator_list}
                        if 'classmethod' not in decs_kp or 'abstractmethod' in decs_kp:
                            continue
                        if _classmethod_is_dual_safe(st_k, safe_super_methods=frozenset(kc_safe_p)):
                            kc_now_p.add(st_k.name)
                        else:
                            cpar_kp = st_k.args.args[0].arg
                            if any(
                                isinstance(n, ast.Attribute)
                                and isinstance(n.value, ast.Name)
                                and n.value.id == cpar_kp
                                and (n.attr in cand_spec_attrs_pre or n.attr in kc_safe_p)
                                for n in ast.walk(st_k)
                            ):
                                owner_bad = True
                                break
                    if owner_bad:
                        break
                    ready_p[kc_p.symbol] = kc_safe_p | kc_now_p
                if owner_bad:
                    bad_kept_owners.add(osym_p)
            if bad_kept_owners:
                lattice_candidates = [it for it in lattice_candidates if it[3] is None or it[3].symbol not in bad_kept_owners]
    if not chosen_specs and len(lattice_candidates) >= min_leaves:
        lattice_candidates.sort(key=lambda it: (it[0].cls_obj.file_path, it[0].cls_obj.node.lineno))
        used_interm_syms = {isym for _, _, ichain, _, _ in lattice_candidates for isym in ichain}
        used_kept_owners = {ocls.symbol for _, _, _, ocls, _ in lattice_candidates if ocls is not None}
        collapsed_and_interm = frozenset(sp.cls_obj.symbol for sp, _, _, _, _ in lattice_candidates) | frozenset(used_interm_syms)
        # Partition folded hollow intermediates into kept (referenced outside base lists OR inherited by surviving/kept classes) vs deleted
        for isym in sorted(used_interm_syms):
            icls = foldable_interms_by_sym[isym]
            has_surviving_desc = any(dsym not in collapsed_and_interm for dsym in index.descendant_symbols(isym))
            if has_surviving_desc or _intermediate_has_non_base_refs(snapshot, icls, collapsed_and_interm):
                kept_interm_syms.add(isym)
        changed_k = True
        while changed_k:
            changed_k = False
            for isym in sorted(used_interm_syms - kept_interm_syms):
                if any(dsym in kept_interm_syms for dsym in index.descendant_symbols(isym)):
                    kept_interm_syms.add(isym)
                    changed_k = True
        deleted_interm_syms.update(used_interm_syms - kept_interm_syms)
        resolved_cap_syms: list[tuple[str, ...]] = []
        for _sp, extra_caps, ichain, _ocls, _kmro in lattice_candidates:
            raw_caps: list[str] = list(extra_caps)
            for isym in ichain:
                if isym in kept_interm_syms:
                    raw_caps.append(isym)
            pruned_syms = _prune_redundant_capability_symbols(snapshot, raw_caps)
            resolved_cap_syms.append(pruned_syms)
        leaves_with_caps = sum(1 for cs in resolved_cap_syms if cs)
        all_dc_lattice = all(_has_dataclass_decorator(sp.cls_obj.node) for sp, _, _, _, _ in lattice_candidates)
        varying_attr_cols = {
            an
            for sp, _, _, _, _ in lattice_candidates
            for an in sp.class_attrs
        } | {
            mn
            for sp, _, _, _, _ in lattice_candidates
            for mn in sp.const_methods
        }
        is_multi_attr_registering = (
            (contract.uses_declared_family or contract.uses_value_family or contract.uses_autoregister)
            and (len(varying_attr_cols) >= 2 or len(lattice_candidates) >= 5 or all_dc_lattice)
        )
        if (
            leaves_with_caps >= 2
            or len(used_interm_syms) >= 1
            or bool(used_kept_owners)
            or all_dc_lattice
            or is_multi_attr_registering
        ):
            chosen_specs = [sp for sp, _, _, _, _ in lattice_candidates]
            leaf_owner_classes = [ocls for _, _, _, ocls, _ in lattice_candidates]
            for _, _, _, _ocls, kmro in lattice_candidates:
                for kc in kmro:
                    used_kept_behavioral_mro[kc.symbol] = kc
            leaf_marker_syms = resolved_cap_syms
            leaf_markers = [
                tuple(OverlapClass.for_symbol(snapshot, s).facts.simple_name for s in cs)
                for cs in resolved_cap_syms
            ]
            leaf_axis_kwargs = [{} for _ in chosen_specs]
            mode_chosen = 'marker_capability_lattice'
            restated_facts_removed = sum(len(ms) for ms in leaf_markers) + len(used_interm_syms) + len(used_kept_owners)

            # Upgrade Mode 1D lattice to true Mode 2 (`data_axis_product`, M x N -> M + N) whenever
            # the full lattice (incl. virtual `_owner` & `_caps` axes + const methods + folded attrs)
            # admits a compressing orthogonal-axis / per-axis-template factorization!
            if len(chosen_specs) >= 4:
                lat_attr_order: list[str] = []
                skip_decl_name_lat = contract.uses_declared_family and not contract.uses_value_family
                for sp_l in chosen_specs:
                    for an in sp_l.class_attrs:
                        if an == 'declared_name' and skip_decl_name_lat:
                            continue
                        if an not in lat_attr_order:
                            lat_attr_order.append(an)
                    for mn in sp_l.const_methods:
                        cfn = _const_field_name(mn)
                        if cfn not in lat_attr_order:
                            lat_attr_order.append(cfn)
                distinct_owners_l = {
                    (oc.facts.simple_name if oc else base.facts.simple_name)
                    for oc in leaf_owner_classes
                }
                has_multi_owners_l = len(distinct_owners_l) >= 2
                caps_strs_l = [
                    (f"({', '.join(ms)}{',' if len(ms) == 1 else ''})" if ms else '()')
                    for ms in leaf_markers
                ]
                has_multi_caps_l = len(set(caps_strs_l)) >= 2
                if has_multi_owners_l:
                    lat_attr_order.append('_owner')
                if has_multi_caps_l:
                    lat_attr_order.append('_caps')
                for an in lat_attr_order:
                    if an.startswith('_'):
                        continue
                    _, b_def, _ = _base_mro_attr_annotation_and_default(snapshot, base, contract.linearized_mro, an)
                    if b_def:
                        base_defaults_map[an] = b_def
                lat_rows: list[dict[str, str]] = []
                for idx_l, sp_l in enumerate(chosen_specs):
                    r_l = dict(sp_l.class_attrs)
                    for mn, cm in sp_l.const_methods.items():
                        r_l[_const_field_name(mn)] = cm.return_expr_src
                    if has_multi_owners_l:
                        oc_l = leaf_owner_classes[idx_l]
                        r_l['_owner'] = oc_l.facts.simple_name if oc_l else base.facts.simple_name
                    if has_multi_caps_l:
                        r_l['_caps'] = caps_strs_l[idx_l]
                    lat_rows.append(r_l)
                # Avoid `_A`/`_B` name collision with existing bindings in base/leaf files
                t_file_check = next(iter({sp.cls_obj.file_path for sp in chosen_specs})) if len({sp.cls_obj.file_path for sp in chosen_specs}) == 1 else base.file_path
                t_bind_check = _bindings_for_parsed_module(parsed_by_path[t_file_check], parsed_by_path[t_file_check].module_name, t_file_check)
                t_bind_check.collect_module(parsed_by_path[t_file_check].syntax_index.module)
                use_short_ax = '_A' not in t_bind_check.all_bound and '_B' not in t_bind_check.all_bound
                d_res_lat = _discover_data_axis_product_rows(
                    base.facts.simple_name,
                    [sp_l.cls_obj.facts.simple_name for sp_l in chosen_specs],
                    lat_rows,
                    lat_attr_order,
                    contract.autoregister_key,
                    base_defaults_map,
                    short_axis_names=use_short_ax,
                )
                if d_res_lat:
                    (
                        data_axis_a,
                        data_axis_b,
                        data_templates,
                        data_per_axis_templates,
                        data_leaf_pairs,
                        data_residual_cols,
                        data_residual_overrides,
                        data_wrapper_by_col,
                        d_savings,
                    ) = d_res_lat
                    mode_chosen = 'data_axis_product'
                    restated_facts_removed = max(restated_facts_removed, d_savings)

    NeedsInput.fail_if(
        not chosen_specs,
        f'`{base.qualname}` leaves do not form an orthogonal MI-axis, 2D data-axis, or marker-capability lattice.',
        NeededInput.PROOF,
    )

    # Guard against external consumers calling `issubclass(param, ...)` on parameters annotated `type[Base]` / `type[Root]`
    # (collapsing leaf classes into spec instances would raise `TypeError: issubclass() arg 1 must be a class`).
    issub_target_names: set[str] = {base.facts.simple_name}
    if contract.declared_family_root is not None:
        issub_target_names.add(contract.declared_family_root.facts.simple_name)
    by_tok_sub = _snapshot_modules_by_token(snapshot)
    checked_sub_fps: set[str] = set()
    for tname in sorted(issub_target_names):
        for pm_s in by_tok_sub.get(tname, ()):
            if pm_s.file_path in checked_sub_fps:
                continue
            checked_sub_fps.add(pm_s.file_path)
            if 'issubclass' not in pm_s.source:
                continue
            for fn_s in ast.walk(pm_s.syntax_index.module):
                if not isinstance(fn_s, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if fn_s.name in ('members_with', '__init_subclass__'):
                    continue
                typed_params: set[str] = set()
                for arg_s in (
                    *fn_s.args.posonlyargs,
                    *fn_s.args.args,
                    *fn_s.args.kwonlyargs,
                ):
                    if arg_s.annotation is None:
                        continue
                    for sub_a in ast.walk(arg_s.annotation):
                        match sub_a:
                            case ast.Subscript(value=ast.Name(id='type'), slice=ast.Name(id=bn)) if bn in issub_target_names:
                                typed_params.add(arg_s.arg)
                                break
                if not typed_params:
                    continue
                for call_s in ast.walk(fn_s):
                    match call_s:
                        case ast.Call(func=ast.Name(id='issubclass'), args=[ast.Name(id=pn), *_]) if pn in typed_params:
                            raise NeedsInput(
                                f'`{base.qualname}` parameter `{pn}` is passed to `issubclass(...)` in `{pm_s.file_path}:{call_s.lineno}`; cannot collapse classes into spec instances safely.',
                                NeededInput.PROOF,
                            )

    # Guard against constructor-factory `@classmethod`s on `base` calling `cls(...)` (would drop collapsed spec fields)
    for st in base.node.body:
        if isinstance(st, ast.FunctionDef) and not st.name.startswith('__') and st.name not in _SKIP_DUAL_CM_NAMES:
            if any(_decorator_name(d) == 'classmethod' for d in st.decorator_list) and _classmethod_calls_cls_ctor(st):
                raise NeedsInput(
                    f'`{base.qualname}.{st.name}` instantiates `cls(...)`; cannot collapse leaves into spec instances safely.',
                    NeededInput.PROOF,
                )

    # Guard against inherited required `@dataclass` fields from strict ancestors not provided by every collapsed leaf
    anc_defaulted_fields: set[str] = set()
    for asym in contract.linearized_mro:
        if asym not in index.classes_by_symbol:
            continue
        acls_dc = OverlapClass.for_symbol(snapshot, asym)
        for st in acls_dc.node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                anc_defaulted_fields.add(st.target.id)
            elif isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                anc_defaulted_fields.add(st.targets[0].id)
    for asym in contract.linearized_mro[1:]:
        if asym not in index.classes_by_symbol or asym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
            continue
        acls_dc = OverlapClass.for_symbol(snapshot, asym)
        if not _has_dataclass_decorator(acls_dc.node):
            continue
        for st in acls_dc.node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is None and not _annotation_is_classvar_or_initvar(st.annotation):
                req_fn = st.target.id
                if req_fn not in anc_defaulted_fields and not all(req_fn in sp.class_attrs for sp in chosen_specs):
                    raise NeedsInput(
                        f'`{base.qualname}` inherits required dataclass field `{req_fn}` from `{acls_dc.qualname}` not supplied by leaves.',
                        NeededInput.PROOF,
                    )

    # Compute table placement(s): single-file OR per-file local registration blocks for cross-file registering families
    leaf_files = {sp.cls_obj.file_path for sp in chosen_specs}
    table_file_path = next(iter(leaf_files)) if len(leaf_files) == 1 else base.file_path
    table_parsed = parsed_by_path[table_file_path]
    chosen_sym_set = frozenset(sp.cls_obj.symbol for sp in chosen_specs)
    all_desc_syms = frozenset(index.descendant_symbols(base.symbol))
    surviving_desc_syms = all_desc_syms - chosen_sym_set - deleted_interm_syms
    is_full_collapse = not surviving_desc_syms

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
        | frozenset(an for ax in mi_axes for an, _, _ in ax.static_default_fields)
        | frozenset(m.method_name for ax in mi_axes for m in ax.delegated_methods)
        | frozenset(cm.method_name for ax in mi_axes for cm in ax.cooperative_methods)
    )
    init_subclass_hooks = plan_init_subclass_spec_hooks(
        snapshot,
        base,
        contract.linearized_mro,
        all_spec_attr_names,
        has_declared_name=contract.uses_declared_family or contract.uses_value_family,
        leaf_nodes=[sp.cls_obj.node for sp in chosen_specs],
    )
    super_hooks = plan_super_ancestor_dual_edits(snapshot, base, contract.linearized_mro, init_subclass_hooks)
    if super_hooks:
        init_subclass_hooks = (*init_subclass_hooks, *super_hooks)
    # Build table mode & scan leaf references across the entire repo
    detach_df = (
        _can_detach_declared_family(snapshot, base, contract, is_full_collapse=is_full_collapse)
        and not any(bool(hp.register_method_name) for hp in init_subclass_hooks)
    )
    # Also promote strict-ancestor `@classmethod`s reading collapsed spec attrs, `declared_name`, or `selection_key`
    strict_anc_objs = [
        OverlapClass.for_symbol(snapshot, asym)
        for asym in contract.linearized_mro[1:]
        if asym != base.symbol and asym in index.classes_by_symbol and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS
    ]
    if strict_anc_objs and not detach_df:
        extra_attr_seeds = set(all_spec_attr_names)
        if contract.uses_declared_family or contract.uses_value_family:
            extra_attr_seeds.update(('declared_name', 'selection_key'))
        extra_meth_seeds = frozenset(
            dm.method_name
            for ax in mi_axes
            if ax.root_symbol in contract.linearized_mro
            for dm in ax.delegated_methods
            if dm.call_kind == 'classmethod_direct'
        )
        # Iterate to fixpoint so ancestor `@classmethod`s calling newly promoted ancestor `@_DualMethod`s (e.g. `card_label -> metric_key`) are promoted too.
        extra_attr_seeds.update(ed.method_name for hp in init_subclass_hooks for ed in hp.ancestor_dual_edits)
        while True:
            already_anc_keys = {(ed.class_symbol, ed.method_name) for hp in init_subclass_hooks for ed in hp.ancestor_dual_edits}
            extra_anc_eds, extra_dual_files, _ = _collect_ancestor_dual_method_edits(
                strict_anc_objs, extra_meth_seeds, attr_seeds=frozenset(extra_attr_seeds),
            )
            new_anc_eds = tuple(ed for ed in extra_anc_eds if (ed.class_symbol, ed.method_name) not in already_anc_keys)
            if not new_anc_eds:
                break
            extra_attr_seeds.update(ed.method_name for ed in new_anc_eds)
            init_subclass_hooks = (
                *init_subclass_hooks,
                InitSubclassSpecHookPlan(
                    ancestor=strict_anc_objs[0],
                    register_method_name='',
                    register_method_lines=(),
                    called_method_names=frozenset(),
                    assigned_attr_names=frozenset(),
                    ancestor_dual_edits=new_anc_eds,
                    needs_dual_files=extra_dual_files,
                ),
            )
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
    anc_dual_names = frozenset(ed.method_name for hp in init_subclass_hooks for ed in hp.ancestor_dual_edits)
    extra_base_duals = _plan_extra_base_dual_classmethods(
        base,
        already_promoted=frozenset(pm.name for pm in promoted_cms),
        const_method_names=frozenset(const_method_order),
        safe_super_methods=safe_super,
        ancestor_dual_names=anc_dual_names,
    )
    if extra_base_duals:
        promoted_cms = (*promoted_cms, *extra_base_duals)

    # Promote concrete `@classmethod`s on used kept behavioral intermediates (and their extra MRO mixins) to `@_DualMethod`
    kept_behavioral_classes = tuple(
        sorted(used_kept_behavioral_mro.values(), key=lambda c: (c.file_path, c.node.lineno))
    )
    if kept_behavioral_classes:
        base_ready_methods = (
            set(safe_super)
            | {pm_i.name for pm_i in promoted_cms}
            | set(_ancestor_dual_ready_methods(base))
        )
        kept_dual_edits_list: list[AncestorDualMethodEdit] = []
        kept_dual_files: set[str] = set()
        seen_kept_dual: set[tuple[str, str]] = {
            (ed.class_symbol, ed.method_name) for hp in init_subclass_hooks for ed in hp.ancestor_dual_edits
        }
        # Order kept classes topologically (ancestors before descendants) via MRO length
        topo_kept = sorted(
            kept_behavioral_classes,
            key=lambda kc: (len(snapshot.class_overlap_verdicts.linearized(kc.symbol)), kc.file_path, kc.node.lineno),
        )
        kept_ready_by_sym: dict[str, set[str]] = {}
        spec_check_attrs = all_spec_attr_names | ({'declared_name', 'selection_key'} if (contract.uses_declared_family or contract.uses_value_family) else set())
        for kc in topo_kept:
            kc_mro = snapshot.class_overlap_verdicts.linearized(kc.symbol)
            kc_safe_super = set(base_ready_methods)
            for anc_s in kc_mro[1:]:
                if anc_s in kept_ready_by_sym:
                    kc_safe_super.update(kept_ready_by_sym[anc_s])
            kc_ready_now = set(_ancestor_dual_ready_methods(kc))
            for st in kc.node.body:
                if (
                    not isinstance(st, ast.FunctionDef)
                    or st.name.startswith('__')
                    or st.name in _SKIP_DUAL_CM_NAMES
                    or not st.args.args
                ):
                    continue
                decs_k = {_decorator_name(d) for d in st.decorator_list}
                if 'classmethod' not in decs_k or 'abstractmethod' in decs_k:
                    continue
                kkey = (kc.symbol, st.name)
                if kkey in seen_kept_dual:
                    kc_ready_now.add(st.name)
                    continue
                if _classmethod_is_dual_safe(st, safe_super_methods=frozenset(kc_safe_super)):
                    cm_dec_k = next(d for d in st.decorator_list if _decorator_name(d) == 'classmethod')
                    kept_dual_edits_list.append(AncestorDualMethodEdit(
                        file_path=kc.file_path,
                        class_symbol=kc.symbol,
                        method_name=st.name,
                        decorator_start_line=cm_dec_k.lineno,
                        decorator_end_line=cm_dec_k.end_lineno or cm_dec_k.lineno,
                        decorator_indent=' ' * st.col_offset,
                    ))
                    kept_dual_files.add(kc.file_path)
                    seen_kept_dual.add(kkey)
                    kc_ready_now.add(st.name)
                else:
                    cpar_k = st.args.args[0].arg
                    touches_spec = any(
                        isinstance(n, ast.Attribute)
                        and isinstance(n.value, ast.Name)
                        and n.value.id == cpar_k
                        and (n.attr in spec_check_attrs or n.attr in kc_safe_super)
                        for n in ast.walk(st)
                    )
                    if touches_spec:
                        raise NeedsInput(
                            f'Kept intermediate `{kc.qualname}.{st.name}` cannot be promoted to `@_DualMethod`.',
                            NeededInput.PROOF,
                        )
            kept_ready_by_sym[kc.symbol] = kc_safe_super | kc_ready_now
        if kept_dual_edits_list:
            init_subclass_hooks = (
                *init_subclass_hooks,
                InitSubclassSpecHookPlan(
                    ancestor=kept_behavioral_classes[0],
                    register_method_name='',
                    register_method_lines=(),
                    called_method_names=frozenset(),
                    assigned_attr_names=frozenset(),
                    ancestor_dual_edits=tuple(kept_dual_edits_list),
                    needs_dual_files=frozenset(kept_dual_files),
                ),
            )
        # Also replay any replayable `__init_subclass__` on kept behavioral intermediates (e.g. `VisualKindShardSpec`)
        already_hook_syms = {hp.ancestor.symbol for hp in init_subclass_hooks if hp.register_method_name}
        for kc in topo_kept:
            if kc.symbol in already_hook_syms:
                continue
            kc_init_sub = next((st for st in kc.node.body if isinstance(st, ast.FunctionDef) and st.name == '__init_subclass__'), None)
            if kc_init_sub is None:
                continue
            if (
                init_subclass_is_non_enumerating(kc_init_sub, allow_cls_key_table=True)
                or is_default_falsy_kwarg_noop_init_subclass(kc_init_sub, ())
            ):
                continue
            kc_hooks = plan_init_subclass_spec_hooks(
                snapshot,
                kc,
                (kc.symbol,),
                all_spec_attr_names,
                has_declared_name=contract.uses_declared_family or contract.uses_value_family,
                leaf_nodes=[sp.cls_obj.node for sp in chosen_specs],
            )
            if kc_hooks:
                init_subclass_hooks = (*init_subclass_hooks, *kc_hooks)
                already_hook_syms.add(kc.symbol)

    # On partial collapse, `@_DualMethod` receives `Base` on instances and `type[Base]` on classes;
    # widen `type[Base]` return annotations on promoted dual methods to `Base | type[Base]`.
    if not is_full_collapse and promoted_cms:
        bname_dual = base.facts.simple_name
        base_fn_map = {st.name: st for st in base.node.body if isinstance(st, ast.FunctionDef)}
        widened_cms: list[SpecTablePromotedClassmethodPlan] = []
        for pm_item in promoted_cms:
            fn_m = base_fn_map.get(pm_item.name)
            if pm_item.decorator_replacement and fn_m is not None and fn_m.returns is not None:
                ret_s = fn_m.returns.lineno
                ret_e = fn_m.returns.end_lineno or ret_s
                raw_ret_eds = tuple(
                    ed for ed in _collect_type_base_annotation_edits(fn_m, bname_dual) if ret_s <= ed.lineno <= ret_e
                )
                if raw_ret_eds:
                    extra_ret = tuple(
                        _TextSpanEdit(
                            lineno=ed.lineno,
                            col_offset=ed.col_offset,
                            end_col_offset=ed.end_col_offset,
                            replacement=f'{bname_dual} | type[{bname_dual}]',
                            end_lineno=ed.end_lineno,
                        )
                        for ed in raw_ret_eds
                    )
                    widened_cms.append(SpecTablePromotedClassmethodPlan(
                        name=pm_item.name,
                        decorator_delete_span=pm_item.decorator_delete_span,
                        text_edits=(*pm_item.text_edits, *extra_ret),
                        decorator_replacement=pm_item.decorator_replacement,
                    ))
                    continue
            widened_cms.append(pm_item)
        promoted_cms = tuple(widened_cms)

    # DeclaredFamily owns `declared_name: ClassVar[str]` and `register_specs` sets it per spec; never redeclare as an instance field
    if contract.uses_declared_family and not contract.uses_value_family and not detach_df:
        attr_order = [an for an in attr_order if an != 'declared_name']

    def _scoped_detached_df_apis(has_refs: bool) -> frozenset[str]:
        raw_apis = _detached_df_required_apis(snapshot, base, has_leaf_refs=has_refs)
        if 'declared_name' not in raw_apis or has_refs or 'member_named' in raw_apis or 'names' in raw_apis:
            return raw_apis
        # `_detached_df_required_apis` adds `declared_name` whenever ANY unrelated class in a consumer module reads `.declared_name`;
        # verify whether `base` itself, its MRO, or any scope referencing `base` / collapsed leaves actually reads `.declared_name`.
        bname_d = base.facts.simple_name
        relevant_toks = {bname_d, *(sp.cls_obj.facts.simple_name for sp in chosen_specs)}
        if any(
            isinstance(n, ast.Attribute)
            and n.attr == 'declared_name'
            and isinstance(n.value, ast.Name)
            and n.value.id in {'cls', 'self', bname_d}
            for asym in contract.linearized_mro
            if asym in index.classes_by_symbol and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS
            for n in ast.walk(OverlapClass.for_symbol(snapshot, asym).node)
        ):
            return raw_apis
        for parsed_d in _snapshot_modules_by_token(snapshot).get(bname_d, ()):
            for top_st in parsed_d.syntax_index.module.body:
                if isinstance(top_st, ast.ClassDef) and top_st.name == bname_d:
                    continue
                if isinstance(top_st, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    sub_scopes = (
                        [m for m in top_st.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
                        if isinstance(top_st, ast.ClassDef)
                        else [top_st]
                    )
                    for sc in sub_scopes:
                        has_dn = False
                        has_rel = False
                        for sub_n in ast.walk(sc):
                            if isinstance(sub_n, ast.Attribute) and sub_n.attr == 'declared_name':
                                has_dn = True
                            elif isinstance(sub_n, ast.Name) and sub_n.id in relevant_toks:
                                has_rel = True
                            if has_dn and has_rel:
                                break
                        if has_dn and has_rel:
                            # If `bname_d` ONLY appears in `for <var> in Base.members_with(...)` and `<var>` is never
                            # passed as an argument/stored and `<var>.declared_name` is never read, `declared_name` is unused here.
                            base_name_nodes = [n for n in ast.walk(sc) if isinstance(n, ast.Name) and n.id in relevant_toks]
                            loop_vars: set[str] = set()
                            covered_nodes: set[int] = set()
                            for st_l in ast.walk(sc):
                                match st_l:
                                    case ast.For(
                                        target=ast.Name(id=lv),
                                        iter=ast.Call(
                                            func=ast.Attribute(value=ast.Name(id=bn0) as bn0_n, attr='members_with'),
                                            args=[ast.Name(id=bn1) as bn1_n],
                                            keywords=[],
                                        ),
                                    ) if bn0 == bname_d and bn1 == bname_d:
                                        loop_vars.add(lv)
                                        covered_nodes.add(id(bn0_n))
                                        covered_nodes.add(id(bn1_n))
                            if loop_vars and all(id(n) in covered_nodes for n in base_name_nodes):
                                lv_par: dict[int, ast.AST] = {}
                                for par_n in ast.walk(sc):
                                    for ch_n in ast.iter_child_nodes(par_n):
                                        lv_par[id(ch_n)] = par_n
                                lv_safe = True
                                for n_lv in ast.walk(sc):
                                    if isinstance(n_lv, ast.Name) and n_lv.id in loop_vars and is_load_context(n_lv.ctx):
                                        p_lv = lv_par.get(id(n_lv))
                                        if not (isinstance(p_lv, ast.Attribute) and p_lv.value is n_lv and p_lv.attr != 'declared_name'):
                                            lv_safe = False
                                            break
                                if lv_safe:
                                    continue
                            return raw_apis
                else:
                    has_dn = False
                    has_rel = False
                    for sub_n in ast.walk(top_st):
                        if isinstance(sub_n, ast.Attribute) and sub_n.attr == 'declared_name':
                            has_dn = True
                        elif isinstance(sub_n, ast.Name) and sub_n.id in relevant_toks:
                            has_rel = True
                        if has_dn and has_rel:
                            return raw_apis
        return raw_apis - frozenset({'declared_name'})

    prelim_detached_apis = _scoped_detached_df_apis(has_refs=True) if detach_df else frozenset()
    df_root_is_strict_anc = (
        contract.uses_declared_family
        and not contract.uses_value_family
        and not detach_df
        and contract.declared_family_root is not None
        and contract.declared_family_root.symbol != base.symbol
    )
    needs_caps = any(bool(ms) for ms in leaf_markers) or (df_root_is_strict_anc and bool(mi_axes))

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
    root_lookup_mod: str | None = None
    chosen_leaf_name_set = frozenset(sp.cls_obj.facts.simple_name for sp in chosen_specs)
    has_intra_leaf_refs_pre = any(
        any(tok in v for tok in chosen_leaf_name_set)
        for sp in chosen_specs
        for v in sp.class_attrs.values()
    )
    if contract.uses_value_family:
        table_mode: _SpecTableMode = _ValueFamilySpecMode(base_name=base.facts.simple_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    elif contract.uses_autoregister:
        table_mode = _AutoRegisterSpecMode(base_name=base.facts.simple_name, root_name=contract.root_name, registry_key_attr=contract.autoregister_key, table_name=table_name)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    elif detach_df:
        raw_no_ref_apis = _scoped_detached_df_apis(has_refs=False)
        # Paper 1 Thm 3.2: dropping `declared_name` is only sound if every collapsed leaf stays
        # distinct by its own retained fields/methods/capabilities; otherwise distinct nominal
        # members collapse into equal frozen dataclass instances (`A() == B()`).
        non_dn_sigs = [
            tuple((k, v) for k, v in lp.ctor_kwargs if k != 'declared_name')
            for lp in scan_plans
        ]
        if len(set(non_dn_sigs)) < len(scan_plans):
            raw_no_ref_apis = raw_no_ref_apis | frozenset({'declared_name'})
        if not has_intra_leaf_refs_pre and not (raw_no_ref_apis & {'member_named', 'names'}):
            idx_map_det = {lp.spec_key: i for i, lp in enumerate(scan_plans)}
            table_mode = _IndexedDetachedSpecMode(base_name=base.facts.simple_name, index_by_key=idx_map_det)
            ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
            detached_df_apis = raw_no_ref_apis
        else:
            table_mode = _DetachedDeclaredFamilySpecMode(base_name=base.facts.simple_name)
            ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
            detached_df_apis = _scoped_detached_df_apis(has_refs=ref_scan.has_any_refs)
            if len(set(non_dn_sigs)) < len(scan_plans):
                detached_df_apis = detached_df_apis | frozenset({'declared_name'})
        if ('declared_name' in detached_df_apis) != ('declared_name' in prelim_detached_apis):
            scan_plans = _build_scan_leaf_plans('declared_name' in detached_df_apis)
    elif contract.uses_declared_family:
        df_r_mod = contract.declared_family_root
        if (
            df_r_mod is not None
            and df_r_mod.symbol != base.symbol
            and len(contract.root_name) < len(base.facts.simple_name)
        ):
            root_lookup_mod = parsed_by_path[df_r_mod.file_path].module_name
            table_mode = _RootLookupDeclaredFamilySpecMode(
                base_name=base.facts.simple_name,
                root_name=contract.root_name,
                root_module=root_lookup_mod,
            )
        else:
            use_compact_df = (
                bool(df_r_mod and df_r_mod.symbol == base.symbol)
                and not _class_body_has_binding(base.node, 'register_specs')
                and len({lp.spec_key for lp in scan_plans}) == len(scan_plans)
            )
            table_mode = _DeclaredFamilySpecMode.for_base(base, contract.root_name, compact=use_compact_df)
        ref_scan = _run_repo_leaf_scan(snapshot, base, table_file_path, base_params, scan_plans, table_mode, direct_construct=False)
    else:
        if not has_intra_leaf_refs_pre:
            idx_map_tup = {lp.spec_key: i for i, lp in enumerate(scan_plans)}
            dict_mode: _SpecTableMode = _IndexedTupleSpecMode(base_name=base.facts.simple_name, table_name=table_name, index_by_key=idx_map_tup)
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

    _BUILTIN_ZERO_FACTORIES: dict[str, str] = {
        "''": 'str',
        '""': 'str',
        '0': 'int',
        '0.0': 'float',
        'False': 'bool',
        'None': 'type(None)',
        '()': 'tuple',
        '[]': 'list',
        '{}': 'dict',
        'set()': 'set',
        'frozenset()': 'frozenset',
    }
    # On partial collapse, detect attr names defined on sibling mixins of surviving subclasses (not on `base` itself);
    # emitting a plain default `attr = val` on `base` would shadow those sibling mixins in surviving subclasses' MROs!
    surviving_sibling_mixin_attrs: set[str] = set()
    has_surviving_dc_descendant = False
    if not is_full_collapse:
        base_mro_set = frozenset(contract.linearized_mro)
        for ssym in surviving_desc_syms:
            if ssym not in index.classes_by_symbol:
                continue
            if _has_dataclass_decorator(OverlapClass.for_symbol(snapshot, ssym).node):
                has_surviving_dc_descendant = True
            try:
                s_mro = snapshot.class_overlap_verdicts.linearized(ssym)
            except (ValueError, NeedsInput):
                continue
            for msym in s_mro[1:]:
                if msym == base.symbol or msym in base_mro_set or msym not in index.classes_by_symbol:
                    continue
                if msym in surviving_desc_syms:
                    continue
                mcls = OverlapClass.for_symbol(snapshot, msym)
                for st in mcls.node.body:
                    if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                        surviving_sibling_mixin_attrs.add(st.targets[0].id)
                    elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
                        surviving_sibling_mixin_attrs.add(st.target.id)

    field_plans: list[SpecTableFieldPlan] = []
    base_known_defaults: dict[str, str] = {}
    forced_explicit_defaults: dict[str, str] = {}
    if detach_df and 'declared_name' in detached_df_apis and 'declared_name' not in base_dc_field_names and 'declared_name' not in base_plain_ann_nodes and 'declared_name' not in base_classvar_nodes:
        field_plans.append(SpecTableFieldPlan(name='declared_name', annotation='str', default_rhs='', is_registry_key=False, replace_line_span=None, delete_assign_spans=()))
    existing_fp_names = {fp.name for fp in field_plans}

    for aname in attr_order:
        if aname in base_dc_field_names or aname in existing_fp_names:
            continue
        is_reg_key = contract.uses_autoregister and aname == contract.autoregister_key
        b_ann, b_def, _ = _base_mro_attr_annotation_and_default(snapshot, base, contract.linearized_mro, aname)
        if b_def:
            base_known_defaults[aname] = b_def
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
            if aname in surviving_sibling_mixin_attrs and cv_st is None and def_node is None:
                if (zfac := _BUILTIN_ZERO_FACTORIES.get(b_def.strip())) is not None:
                    needs_field_imp = True
                    def_rhs = f'field(default_factory={zfac})'
                elif not has_surviving_dc_descendant and not base_is_dc:
                    # Emit required annotation-only field (zero `base.__dict__` entry -> zero sibling-mixin shadowing)
                    # and supply `b_def` explicitly on collapsed cells that omit `aname`.
                    def_rhs = ''
                    forced_explicit_defaults[aname] = b_def
                else:
                    raise NeedsInput(
                        f'Adding dataclass field `{aname}` on `{base.qualname}` would shadow sibling mixin attribute on surviving subclass.',
                        NeededInput.PROOF,
                    )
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

    # Add Mode 1 orthogonal MI axis fields + static defaults + stateful `_caps`
    static_defaults_by_name: dict[str, tuple[str, str]] = {}
    for ax in mi_axes:
        for san, sann, sdef in ax.static_default_fields:
            static_defaults_by_name[san] = (sann, sdef)
    # Upgrade any leaf-overridden static default field (e.g. `default_preset: str = 'core_signal'`) from `None` to its mixin default
    upgraded_field_plans: list[SpecTableFieldPlan] = []
    seen_fp_names: set[str] = set()
    for fp_item in field_plans:
        seen_fp_names.add(fp_item.name)
        if fp_item.name in static_defaults_by_name and fp_item.default_rhs == 'None':
            sann, sdef = static_defaults_by_name[fp_item.name]
            upgraded_field_plans.append(SpecTableFieldPlan(
                name=fp_item.name,
                annotation=_safe_ann(sann),
                default_rhs=sdef,
                is_registry_key=fp_item.is_registry_key,
                replace_line_span=fp_item.replace_line_span,
                delete_assign_spans=fp_item.delete_assign_spans,
            ))
        else:
            upgraded_field_plans.append(fp_item)
    field_plans = upgraded_field_plans
    for san, (sann, sdef) in static_defaults_by_name.items():
        if san not in seen_fp_names and san not in base_dc_field_names:
            seen_fp_names.add(san)
            field_plans.append(SpecTableFieldPlan(
                name=san,
                annotation=_safe_ann(sann),
                default_rhs=sdef,
                is_registry_key=False,
                replace_line_span=None,
                delete_assign_spans=(),
            ))

    base_extra_imports: list[str] = []
    has_stateful_tuple = any(ax.is_stateful_tuple for ax in mi_axes)
    stateful_axis_count = sum(1 for ax in mi_axes if ax.is_stateful_tuple)
    for ax in mi_axes:
        field_plans.append(SpecTableFieldPlan(
            name=ax.field_name,
            annotation=ax.type_annotation,
            default_rhs=ax.default_expr,
            is_registry_key=False,
            replace_line_span=None,
            delete_assign_spans=(),
        ))
        if ax.is_stateful_tuple:
            needs_field_imp = True
            r_name = OverlapClass.for_symbol(snapshot, ax.root_symbol).facts.simple_name
            caps_fname = '_caps' if stateful_axis_count == 1 else f'_{ax.field_name}'
            field_plans.append(SpecTableFieldPlan(
                name=caps_fname,
                annotation=f'tuple[{r_name}, ...]',
                default_rhs='field(default=(), init=False, repr=False, compare=False)',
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

    # Partial-collapse safety for surviving non-dataclass subclasses instantiated with 0 args (e.g. MixedTarget/VideoClipsCorpusSpec):
    # Give each surviving non-dataclass direct child a 0-arg `def __init__(self) -> None: pass` so `Sub()` stays 0-arg and strict Base field types stay unwidened.
    needs_partial_sub_dict_clear = False
    surviving_noop_inits: tuple[OverlapClass, ...] = ()
    if not is_full_collapse and needs_dc:
        kept_behav_syms = frozenset(used_kept_behavioral_mro)
        surviving_subs = [
            c for c in direct_children
            if c.symbol not in collapsed_syms and c.symbol not in deleted_interm_syms and c.symbol not in kept_behav_syms
        ]
        if surviving_subs and all(
            not _has_dataclass_decorator(sc.node)
            and not any(isinstance(st, ast.FunctionDef) and st.name == '__init__' for st in sc.node.body)
            and all(
                not _has_dataclass_decorator(OverlapClass.for_symbol(snapshot, dsym).node)
                and not any(isinstance(st, ast.FunctionDef) and st.name == '__init__' for st in OverlapClass.for_symbol(snapshot, dsym).node.body)
                for dsym in index.descendant_symbols(sc.symbol)
                if dsym in index.classes_by_symbol
            )
            for sc in surviving_subs
        ) and _surviving_subclass_is_instantiated(snapshot, [sc.symbol for sc in surviving_subs]):
            has_req_plain = any(st.value is None for st in base_plain_ann_nodes.values())
            has_req_field = has_req_plain or any(not fp_item.default_rhs for fp_item in field_plans)
            if has_req_field:
                surviving_noop_inits = tuple(surviving_subs)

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
        | (frozenset({'members_with'}) if (needs_caps or mi_axes) else frozenset())
        if emit_df_helpers and contract.declared_family_root is not None
        else frozenset()
    )
    # Drop unused `member_named` on `df_root` when zero collapsed-leaf refs are rewritten and no repo consumer calls `member_named`
    if (
        'member_named' in df_root_apis
        and not ref_scan.has_any_refs
        and contract.declared_family_root is not None
    ):
        mn_targets = {contract.declared_family_root.facts.simple_name, base.facts.simple_name}
        by_tok_mn = _snapshot_modules_by_token(snapshot)
        mn_used = False
        for tn in sorted(mn_targets):
            for pm_m in by_tok_mn.get(tn, ()):
                if 'member_named' in pm_m.source:
                    mn_used = True
                    break
            if mn_used:
                break
        if not mn_used:
            df_root_apis = df_root_apis - frozenset({'member_named'})
    # Drop unused `def __call__(self)` on pure classmethod-only `DeclaredFamily` roots when zero instance methods exist
    if (
        '__call__' in df_root_apis
        and not ref_scan.has_zero_arg_calls
        and not base_is_dc
        and not has_stateful_tuple
        and not any(dm.call_kind == 'instance_unbound' for ax in mi_axes for dm in ax.delegated_methods)
        and contract.declared_family_root is not None
    ):
        fam_syms_chk = (
            *contract.linearized_mro,
            *index.descendant_symbols(contract.declared_family_root.symbol),
        )
        has_inst_method = False
        for fsym in fam_syms_chk:
            if fsym not in index.classes_by_symbol or fsym.rsplit('.', 1)[-1] in _SKIP_AXIS_ANCESTORS:
                continue
            fcls = OverlapClass.for_symbol(snapshot, fsym)
            if _has_dataclass_decorator(fcls.node):
                has_inst_method = True
                break
            for fst in fcls.node.body:
                if isinstance(fst, ast.FunctionDef) and not (fst.name.startswith('__') and fst.name.endswith('__')):
                    fdecs = {_decorator_name(d) for d in fst.decorator_list}
                    if not (fdecs & {'classmethod', 'staticmethod'}):
                        has_inst_method = True
                        break
            if has_inst_method:
                break
        if not has_inst_method:
            df_root_apis = df_root_apis - frozenset({'__call__'})

    # Build final CartesianCellSpec list
    cells: list[CartesianCellSpec] = []
    for idx, lp in enumerate(scan_plans):
        cell_kws = lp.ctor_kwargs
        if forced_explicit_defaults:
            present_k = {k for k, _ in cell_kws}
            extra_k = tuple((k, v) for k, v in forced_explicit_defaults.items() if k not in present_k)
            if extra_k:
                cell_kws = (*cell_kws, *extra_k)
        ocls = leaf_owner_classes[idx] if idx < len(leaf_owner_classes) else None
        ocls_sym = ocls.symbol if ocls else ''
        ocls_name = ocls.facts.simple_name if ocls else ''
        ak = bk = ''
        res_tup: tuple[tuple[str, str], ...] = ()
        if mode_chosen == 'data_axis_product':
            ak, bk = data_leaf_pairs[idx]
            ov = data_residual_overrides[idx] if idx < len(data_residual_overrides) else {}
            kw_map_m2 = dict(cell_kws)
            cell_val_lookup: dict[str, str] = {
                **base_defaults_map,
                **lp.leaf.class_attrs,
                **kw_map_m2,
                '_owner': ocls_name or base.facts.simple_name,
                '_caps': kw_map_m2.get('capabilities', '()'),
                **ov,
            }
            res_tup = tuple((rcol, cell_val_lookup.get(rcol, 'None')) for rcol in data_residual_cols)
        cells.append(CartesianCellSpec(
            leaf=lp.leaf,
            spec_key=lp.spec_key,
            ctor_kwargs=cell_kws,
            data_a_key=ak,
            data_b_key=bk,
            residual_values=res_tup,
            owner_cls_symbol=ocls_sym,
            owner_cls_name=ocls_name,
        ))

    # Order fields cleanly (non-default before default for appended fields)
    appended_fplans = [fp for fp in field_plans if fp.replace_line_span is None]
    inplace_fplans = [fp for fp in field_plans if fp.replace_line_span is not None]
    appended_fplans.sort(key=lambda fp: bool(fp.default_rhs))
    ordered_field_plans = tuple((*inplace_fplans, *appended_fplans))

    # Drop `kw_only=True` on newly-added `@dataclass` when no ancestor/surviving-descendant is a `@dataclass`
    # and all emitted fields satisfy non-default-before-default order (enables shorter positional table constructors).
    dc_positional_fields: tuple[str, ...] = ()
    if needs_dc:
        has_dc_relative = any(
            rsym in index.classes_by_symbol and _has_dataclass_decorator(OverlapClass.for_symbol(snapshot, rsym).node)
            for rsym in (*contract.linearized_mro[1:], *(ds for ds in index.descendant_symbols(base.symbol) if ds not in collapsed_syms))
        )
        if not has_dc_relative:
            inplace_by_name = {fp.name: fp for fp in inplace_fplans}
            body_dc_order: list[tuple[int, str, bool]] = []
            for st in base.node.body:
                if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    fname_b = st.target.id
                    if fname_b in inplace_by_name:
                        fp_b = inplace_by_name[fname_b]
                        if 'init=False' not in fp_b.default_rhs:
                            body_dc_order.append((st.lineno, fname_b, bool(fp_b.default_rhs)))
                    elif not _annotation_is_classvar_or_initvar(st.annotation):
                        raw_v = (ast.get_source_segment(base_parsed.source, st.value) or ast.unparse(st.value)) if st.value is not None else ''
                        if 'init=False' not in raw_v:
                            body_dc_order.append((st.lineno, fname_b, st.value is not None))
            body_dc_order.sort(key=lambda it: it[0])
            full_dc_fields: list[tuple[str, bool]] = [(fn, hd) for _, fn, hd in body_dc_order]
            for fp_a in appended_fplans:
                if 'init=False' not in fp_a.default_rhs:
                    full_dc_fields.append((fp_a.name, bool(fp_a.default_rhs)))
            for cm_p in const_method_plans:
                full_dc_fields.append((cm_p.field_name, True))
            seen_def_f = False
            pos_valid = True
            for _fn_c, has_def_c in full_dc_fields:
                if has_def_c:
                    seen_def_f = True
                elif seen_def_f:
                    pos_valid = False
                    break
            if pos_valid and full_dc_fields:
                dc_positional_fields = tuple(fn for fn, _ in full_dc_fields)
                dc_dec_line = f'{base_indent}@dataclass\n' if rel_mutable else f'{base_indent}@dataclass(frozen=True)\n'

    # Compute exact constructor field order for Mode 2 (including const-method fields!)
    const_fnames_m2 = tuple(cm.field_name for cm in const_method_plans)
    data_ctor_field_order = (
        dc_positional_fields
        if dc_positional_fields
        else tuple(dict.fromkeys((*(fp.name for fp in ordered_field_plans), *const_fnames_m2)))
    )

    # Detach header edit if detaching DeclaredFamily
    detach_header_edit: tuple[int, int, str] | None = None
    prune_df_import = False
    if detach_df:
        overridden_by_emitted = {
            dm.method_name for ax in mi_axes for dm in ax.delegated_methods
        } | {
            cm.method_name for ax in mi_axes for cm in ax.cooperative_methods
        } | {
            st.name for st in base.node.body if isinstance(st, ast.FunctionDef) and not st.name.startswith('__')
        }
        covered_axis_ancs: set[str] = set()
        for ax in mi_axes:
            covered_axis_ancs.update(snapshot.class_overlap_verdicts.linearized(ax.root_symbol))
        drop_base_names: set[str] = {DeclaredFamily.__name__}
        base_sym_by_simple = {s.rsplit('.', 1)[-1]: s for s in base.facts.resolved_base_symbols}
        if overridden_by_emitted and covered_axis_ancs:
            for b_expr in base.node.bases:
                b_simple = base_simple_name(b_expr)
                if not b_simple or b_simple == DeclaredFamily.__name__:
                    continue
                b_sym = base_sym_by_simple.get(b_simple)
                if b_sym is None or b_sym not in covered_axis_ancs or b_sym not in index.classes_by_symbol:
                    continue
                b_mro = snapshot.class_overlap_verdicts.linearized(b_sym)
                b_cls_methods: set[str] = set()
                has_unoverridden_cm = False
                for asym in b_mro:
                    if asym not in index.classes_by_symbol:
                        continue
                    ac = OverlapClass.for_symbol(snapshot, asym)
                    for st in ac.node.body:
                        if isinstance(st, ast.FunctionDef) and not st.name.startswith('__'):
                            b_cls_methods.add(st.name)
                            if any(_decorator_name(d) == 'classmethod' for d in st.decorator_list) and st.name in overridden_by_emitted:
                                has_unoverridden_cm = True
                if has_unoverridden_cm and b_cls_methods <= overridden_by_emitted:
                    drop_base_names.add(b_simple)
        new_bases = [ast.unparse(b) for b in base.node.bases if base_simple_name(b) not in drop_base_names]
        base_hdr = f"class {base.facts.simple_name}({', '.join(new_bases)}):" if new_bases else f'class {base.facts.simple_name}:'
        hdr_end = base.node.body[0].lineno - 1
        detach_header_edit = (base.node.lineno, hdr_end, f'{base_indent}{base_hdr}\n')
        prune_df_import = not any(
            isinstance(st, ast.ClassDef) and st.name != base.facts.simple_name and any(base_simple_name(b) == DeclaredFamily.__name__ for b in st.bases)
            for st in base_parsed.syntax_index.module.body
        )

    # Rewrite `type[Base]` -> `Base` annotations across base + consumer modules when detaching or full-collapsing classmethod/stateful families
    base_type_ann_edits: tuple[_TextSpanEdit, ...] = ()
    module_type_ann_edits: dict[str, tuple[_TextSpanEdit, ...]] = {}
    if detach_df or (is_full_collapse and (promoted_cms or has_stateful_tuple)):
        base_s_ln, base_e_ln = _class_line_bounds(base.node)
        base_type_ann_edits = _collect_type_base_annotation_edits(base.node, base.facts.simple_name)
        for pm_t in _snapshot_modules_by_token(snapshot).get(base.facts.simple_name, ()):
            all_t_eds = _collect_type_base_annotation_edits(pm_t.syntax_index.module, base.facts.simple_name)
            if pm_t.file_path == base.file_path:
                all_t_eds = tuple(ed for ed in all_t_eds if not (base_s_ln <= ed.lineno <= base_e_ln))
            if all_t_eds:
                module_type_ann_edits[pm_t.file_path] = all_t_eds

    # Collect all cooperative step edits from MI axes
    all_coop_step_edits = tuple(ed for ax in mi_axes for ed in ax.cooperative_step_edits)

    # Check whether `selection_key` needs a `@_DualMethod` on `df_root` (e.g. `DeclaredFamilyCliMixin` or `.selection_key()` callers)
    needs_selection_key_dual = False
    if emit_df_helpers and contract.declared_family_root is not None:
        df_r = contract.declared_family_root
        if not _class_body_has_binding(df_r.node, 'selection_key'):
            sk_names = {df_r.facts.simple_name, base.facts.simple_name}
            has_sk_caller = any(
                'selection_key' in parsed_by_path[OverlapClass.for_symbol(snapshot, asym).file_path].source
                for asym in contract.linearized_mro
                if asym in index.classes_by_symbol and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS
            )
            if not has_sk_caller:
                by_tok_sk = _snapshot_modules_by_token(snapshot)
                for tn in sorted(sk_names):
                    if any('selection_key' in pm.source for pm in by_tok_sk.get(tn, ())):
                        has_sk_caller = True
                        break
            if has_sk_caller:
                needs_selection_key_dual = True

    # Rewrite intra-leaf references for registering modes + validate free names per table file
    is_registering_mode = (
        contract.uses_value_family
        or contract.uses_autoregister
        or (contract.uses_declared_family and not detach_df)
    )
    use_per_file_tables = len(leaf_files) > 1 and is_registering_mode
    leaf_lookup_map: dict[str, str] = (
        {c.leaf.cls_obj.facts.simple_name: table_mode.lookup_expr(c.spec_key) for c in cells}
        if is_registering_mode
        else {}
    )
    leaf_idx_by_name: dict[str, int] = {c.leaf.cls_obj.facts.simple_name: idx for idx, c in enumerate(cells)}
    leaf_file_by_idx: dict[int, str] = {idx: c.leaf.cls_obj.file_path for idx, c in enumerate(cells)}
    leaf_lineno_by_idx: dict[int, int] = {idx: c.leaf.cls_obj.node.lineno for idx, c in enumerate(cells)}

    rewritten_cells: list[CartesianCellSpec] = []
    same_file_deps: dict[int, set[int]] = defaultdict(set)
    for idx, cell_sp in enumerate(cells):
        new_kws: list[tuple[str, str]] = []
        for k, v in cell_sp.ctor_kwargs:
            if leaf_lookup_map:
                new_v, hit_names = _rewrite_intra_leaf_refs_in_expr(v, leaf_lookup_map)
                for hn in hit_names:
                    dep_i = leaf_idx_by_name[hn]
                    if dep_i == idx:
                        raise NeedsInput(f'Self-referential leaf expression in `{cell_sp.leaf.cls_obj.qualname}`.', NeededInput.PROOF)
                    if leaf_file_by_idx[dep_i] == leaf_file_by_idx[idx]:
                        same_file_deps[idx].add(dep_i)
                new_kws.append((k, new_v))
            else:
                new_kws.append((k, v))
        new_res: list[tuple[str, str]] = []
        for k, v in cell_sp.residual_values:
            if leaf_lookup_map:
                new_v, hit_names = _rewrite_intra_leaf_refs_in_expr(v, leaf_lookup_map)
                for hn in hit_names:
                    dep_i = leaf_idx_by_name[hn]
                    if dep_i == idx:
                        raise NeedsInput(f'Self-referential leaf expression in `{cell_sp.leaf.cls_obj.qualname}`.', NeededInput.PROOF)
                    if leaf_file_by_idx[dep_i] == leaf_file_by_idx[idx]:
                        same_file_deps[idx].add(dep_i)
                new_res.append((k, new_v))
            else:
                new_res.append((k, v))
        rewritten_cells.append(CartesianCellSpec(
            leaf=cell_sp.leaf,
            spec_key=cell_sp.spec_key,
            ctor_kwargs=tuple(new_kws),
            data_a_key=cell_sp.data_a_key,
            data_b_key=cell_sp.data_b_key,
            residual_values=tuple(new_res),
            owner_cls_symbol=cell_sp.owner_cls_symbol,
            owner_cls_name=cell_sp.owner_cls_name,
        ))
    cells = rewritten_cells

    # Check if any axis symbol referenced by `base.file_path` lives in another module (never introducing an import cycle!)
    parsed_by_mod: dict[str, ParsedModule] = {pm.module_name: pm for pm in parsed_by_path.values()}
    base_needed_axis_names: list[str] = []
    for ax in mi_axes:
        if ax.root_symbol in index.classes_by_symbol:
            base_needed_axis_names.append(index.classes_by_symbol[ax.root_symbol].simple_name)
        if ax.default_expr.isidentifier():
            base_needed_axis_names.append(ax.default_expr)
        if not use_per_file_tables and table_file_path == base.file_path:
            base_needed_axis_names.extend(ax.member_exprs)
    for mname in dict.fromkeys(base_needed_axis_names):
        if mname not in base_bindings.all_bound:
            for _sym, cls_f in index.classes_by_symbol.items():
                if cls_f.simple_name == mname and cls_f.module_name != base_parsed.module_name:
                    if _module_transitively_imports(parsed_by_mod, cls_f.module_name, base_parsed.module_name):
                        raise NeedsInput(
                            f'Importing `{mname}` from `{cls_f.module_name}` into `{base_parsed.module_name}` would create an import cycle.',
                            NeededInput.PROOF,
                        )
                    imp_line = f'from {cls_f.module_name} import {mname}'
                    if imp_line not in base_extra_imports:
                        base_extra_imports.append(imp_line)
                    break

    # Build per-file table placements + validate free names against each placement file's bindings
    deleted_leaf_names = frozenset(c.leaf.cls_obj.facts.simple_name for c in cells)
    extra_imp_bound_base = {imp.rsplit(' import ', 1)[-1].strip() for imp in base_extra_imports if ' import ' in imp}
    _, base_end_line = _class_line_bounds(base.node)
    extra_dep_exprs: list[str] = list(dict.fromkeys(base_needed_axis_names))

    if use_per_file_tables:
        grouped_indices: dict[str, list[int]] = defaultdict(list)
        for idx, cell_sp in enumerate(cells):
            grouped_indices[cell_sp.leaf.cls_obj.file_path].append(idx)
        placement_groups: list[tuple[str, list[int]]] = sorted(grouped_indices.items())
    else:
        placement_groups = [(table_file_path, list(range(len(cells))))]

    per_file_tables: list[CartesianFileTablePlacement] = []
    cap_sym_by_name: dict[str, str] = {}
    for cs_tup in leaf_marker_syms:
        for cs in cs_tup:
            if cs in index.classes_by_symbol:
                cap_sym_by_name[index.classes_by_symbol[cs].simple_name] = cs
    for ax in mi_axes:
        for mname in ax.member_exprs:
            if mname not in cap_sym_by_name:
                for sym_a, cls_fa in index.classes_by_symbol.items():
                    if cls_fa.simple_name == mname:
                        cap_sym_by_name[mname] = sym_a
                        break

    for c_k in cells:
        if c_k.owner_cls_symbol and c_k.owner_cls_name:
            cap_sym_by_name[c_k.owner_cls_name] = c_k.owner_cls_symbol

    leaf_symbol_origins: dict[str, str] = {}
    ambiguous_leaf_symbols: set[str] = set()
    source_origin_fps = sorted(
        {base.file_path}
        | {c_k.leaf.cls_obj.file_path for c_k in cells}
        | {ic.file_path for ic in foldable_interms_by_sym.values()}
    )
    for l_fp in source_origin_fps:
        l_parsed = parsed_by_path[l_fp]
        l_b = _bindings_for_parsed_module(l_parsed, l_parsed.module_name, l_fp)
        l_b.collect_module(l_parsed.syntax_index.module)
        imported_here: set[str] = set()
        for imp_n in l_b.import_nodes:
            if (imp_f := as_ast(imp_n, ast.ImportFrom)):
                res_m = l_b._resolve_import_from_module(imp_f)
                if res_m:
                    for al in imp_f.names:
                        if al.name != '*' and not al.asname:
                            imported_here.add(al.name)
                            prev_o = leaf_symbol_origins.get(al.name)
                            if prev_o and prev_o != res_m:
                                ambiguous_leaf_symbols.add(al.name)
                            else:
                                leaf_symbol_origins[al.name] = res_m
        for b_nm in l_b.all_bound:
            if b_nm in imported_here or b_nm in deleted_leaf_names:
                continue
            prev_o = leaf_symbol_origins.get(b_nm)
            if prev_o and prev_o != l_parsed.module_name:
                ambiguous_leaf_symbols.add(b_nm)
            else:
                leaf_symbol_origins[b_nm] = l_parsed.module_name
    for amb_nm in ambiguous_leaf_symbols:
        leaf_symbol_origins.pop(amb_nm, None)

    for p_fp, p_indices in placement_groups:
        p_parsed = parsed_by_path[p_fp]
        p_bindings = _bindings_for_parsed_module(p_parsed, p_parsed.module_name, p_fp)
        p_bindings.collect_module(p_parsed.syntax_index.module)
        p_extra_imps: list[str] = []
        p_bound = set(p_bindings.all_bound) | set(_CARTESIAN_IMPLICIT_BUILTINS) | {base.facts.simple_name, contract.root_name}
        if p_fp == base.file_path:
            p_bound.update(extra_imp_bound_base)
        else:
            if base.facts.simple_name not in p_bindings.all_bound:
                if _module_transitively_imports(parsed_by_mod, base_parsed.module_name, p_parsed.module_name):
                    raise NeedsInput(
                        f'Importing `{base.facts.simple_name}` from `{base_parsed.module_name}` into `{p_parsed.module_name}` would create an import cycle.',
                        NeededInput.PROOF,
                    )
                p_extra_imps.append(f'from {base_parsed.module_name} import {base.facts.simple_name}')
            if root_lookup_mod is not None and contract.root_name not in p_bindings.all_bound:
                if _module_transitively_imports(parsed_by_mod, root_lookup_mod, p_parsed.module_name):
                    raise NeedsInput(
                        f'Importing `{contract.root_name}` from `{root_lookup_mod}` into `{p_parsed.module_name}` would create an import cycle.',
                        NeededInput.PROOF,
                    )
                p_extra_imps.append(f'from {root_lookup_mod} import {contract.root_name}')
            needs_ar_root_imp = contract.uses_autoregister and contract.root_name != base.facts.simple_name
            if needs_ar_root_imp and contract.root_name not in p_bindings.all_bound:
                ar_mod = parsed_by_path[contract.autoregister_root.file_path].module_name if contract.autoregister_root is not None else base_parsed.module_name
                if _module_transitively_imports(parsed_by_mod, ar_mod, p_parsed.module_name):
                    raise NeedsInput(
                        f'Importing `{contract.root_name}` from `{ar_mod}` into `{p_parsed.module_name}` would create an import cycle.',
                        NeededInput.PROOF,
                    )
                p_extra_imps.append(f'from {ar_mod} import {contract.root_name}')

        p_check_exprs: list[str] = []
        p_owner_names: list[str] = []
        for ci in p_indices:
            cell_sp = cells[ci]
            p_check_exprs.extend(v for _, v in cell_sp.ctor_kwargs)
            p_check_exprs.extend(v for _, v in cell_sp.residual_values)
            if cell_sp.owner_cls_name:
                p_check_exprs.append(cell_sp.owner_cls_name)
                p_owner_names.append(cell_sp.owner_cls_name)
        if not use_per_file_tables:
            if data_axis_a is not None:
                for _, vals in data_axis_a.entries:
                    p_check_exprs.extend(vals)
            if data_axis_b is not None:
                for _, vals in data_axis_b.entries:
                    p_check_exprs.extend(vals)

        for ex_s in p_check_exprs:
            try:
                ex_tree = ast.parse(ex_s, mode='eval')
            except SyntaxError:
                raise NeedsInput(f'Unparseable cell expression `{ex_s}` in `{base.qualname}`.', NeededInput.PROOF)
            local_targets = {
                n.id for n in ast.walk(ex_tree) if isinstance(n, ast.Name) and not is_load_context(n.ctx)
            }
            for n in ast.walk(ex_tree):
                if isinstance(n, ast.Name) and is_load_context(n.ctx):
                    if n.id in local_targets:
                        continue
                    if n.id in deleted_leaf_names:
                        raise NeedsInput(
                            f'Table expression for `{base.qualname}` references collapsed leaf `{n.id}`.',
                            NeededInput.PROOF,
                        )
                    if n.id not in p_bound:
                        # Auto-import capability/axis class or leaf-module binding folded from another module (only if acyclic!)
                        if (cap_sym := cap_sym_by_name.get(n.id)) is not None and cap_sym in index.classes_by_symbol:
                            cap_mod = index.classes_by_symbol[cap_sym].module_name
                            if cap_mod != p_parsed.module_name and not _module_transitively_imports(parsed_by_mod, cap_mod, p_parsed.module_name):
                                imp_l = f'from {cap_mod} import {n.id}'
                                if imp_l not in p_extra_imps:
                                    p_extra_imps.append(imp_l)
                                p_bound.add(n.id)
                                continue
                        if (orig_mod := leaf_symbol_origins.get(n.id)) and orig_mod != p_parsed.module_name:
                            if orig_mod not in parsed_by_mod or not _module_transitively_imports(parsed_by_mod, orig_mod, p_parsed.module_name):
                                imp_l = f'from {orig_mod} import {n.id}'
                                if imp_l not in p_extra_imps:
                                    p_extra_imps.append(imp_l)
                                p_bound.add(n.id)
                                continue
                        unique_syms = index.symbols_by_simple_name.get(n.id, ())
                        if len(unique_syms) == 1 and unique_syms[0] in index.classes_by_symbol:
                            u_mod = index.classes_by_symbol[unique_syms[0]].module_name
                            if u_mod != p_parsed.module_name and not _module_transitively_imports(parsed_by_mod, u_mod, p_parsed.module_name):
                                imp_l = f'from {u_mod} import {n.id}'
                                if imp_l not in p_extra_imps:
                                    p_extra_imps.append(imp_l)
                                p_bound.add(n.id)
                                continue
                        raise NeedsInput(
                            f'Table expression for `{base.qualname}` references `{n.id}` not bound in `{p_fp}`.',
                            NeededInput.PROOF,
                        )

        p_waves = _compute_wave_batches(
            p_indices,
            {k: frozenset(v) for k, v in same_file_deps.items()},
            leaf_lineno_by_idx,
        )
        if p_waves is None:
            raise NeedsInput(
                f'Intra-leaf references in `{p_fp}` for `{base.qualname}` are cyclic or forward-ordered.',
                NeededInput.PROOF,
            )
        p_cells = [cells[ci] for ci in p_indices]
        p_dep_exprs = tuple(dict.fromkeys((*(extra_dep_exprs if p_fp == base.file_path else ()), *p_owner_names)))
        p_ins_line = _compute_table_insert_line(
            p_parsed,
            p_cells,
            p_dep_exprs,
            base_end_line if p_fp == base.file_path else 0,
            base.file_path,
        )
        p_indent = ' ' * p_cells[0].leaf.cls_obj.node.col_offset if p_cells else ''
        per_file_tables.append(CartesianFileTablePlacement(
            file_path=p_fp,
            parsed=p_parsed,
            insert_line=p_ins_line,
            indent=p_indent,
            cell_indices=tuple(p_indices),
            extra_imports=tuple(dict.fromkeys(p_extra_imps)),
            wave_batches=p_waves,
        ))

    table_insert_line = per_file_tables[0].insert_line if len(per_file_tables) == 1 else base_end_line
    table_indent = per_file_tables[0].indent if per_file_tables else ''

    deleted_intermediate_spans: list[tuple[str, int, int]] = []
    for isym in sorted(deleted_interm_syms):
        icls = foldable_interms_by_sym[isym]
        is_l, ie_l = _class_line_bounds(icls.node)
        deleted_intermediate_spans.append((icls.file_path, is_l, ie_l))

    needs_dual = (
        const_needs_dual
        or needs_selection_key_dual
        or any(bool(pm.decorator_replacement) for pm in promoted_cms)
        or any(bool(hp.ancestor_dual_edits) for hp in init_subclass_hooks)
        or (
            not is_full_collapse
            and any(
                dm.call_kind == 'classmethod_direct' and ax.root_symbol in contract.linearized_mro
                for ax in mi_axes
                for dm in ax.delegated_methods
            )
        )
    )
    needs_cv = emit_df_helpers or (detach_header_edit is not None)

    chosen_syms = {c.leaf.cls_obj.symbol for c in cells}
    surviving_same_file_lines = [
        c.node.lineno for c in direct_children
        if c.symbol not in chosen_syms and c.symbol not in deleted_interm_syms and c.file_path == table_file_path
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
        base_type_ann_edits=base_type_ann_edits,
        module_type_ann_edits=module_type_ann_edits,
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
        data_per_axis_templates=data_per_axis_templates,
        data_wrapper_by_col=data_wrapper_by_col,
        has_stateful_tuple_axis=has_stateful_tuple,
        needs_replace_import=has_stateful_tuple,
        needs_partial_sub_dict_clear=needs_partial_sub_dict_clear,
        cooperative_step_edits=all_coop_step_edits,
        per_file_tables=tuple(per_file_tables),
        deleted_intermediate_spans=tuple(deleted_intermediate_spans),
        needs_selection_key_dual=needs_selection_key_dual,
        base_field_defaults=base_known_defaults,
        surviving_noop_init_classes=surviving_noop_inits,
        dc_positional_fields=dc_positional_fields,
        kept_behavioral_intermediates=kept_behavioral_classes,
    )


def _render_mode1_cells_lines(
    plan: CartesianFamilyPlan,
    cells: Sequence[CartesianCellSpec],
    indent: str,
) -> tuple[str, ...]:
    """Render Mode 1 / Mode 1D compact `<=118c` spec registrations for one wave of cells."""
    bname = plan.base.facts.simple_name

    # Option A: direct per-cell `Owner(v0, ...)` / `Owner(k=v, ...)` entries
    pos_fields = plan.dc_positional_fields
    distinct_owners = tuple(dict.fromkeys((c.owner_cls_name or bname) for c in cells))
    single_owner = distinct_owners[0] if len(distinct_owners) == 1 else ''
    has_multi_owners = len(distinct_owners) > 1
    entries: list[tuple[str, str]] = []
    for cell in cells:
        kw_map_a = dict(cell.ctor_kwargs)
        pos_args_a: list[str] = []
        used_pos_a: set[str] = set()
        for pf in pos_fields:
            if pf in kw_map_a:
                pos_args_a.append(kw_map_a[pf])
                used_pos_a.add(pf)
            else:
                break
        rem_kw_a = [f'{k}={v}' for k, v in cell.ctor_kwargs if k not in used_pos_a]
        arg_str = ', '.join((*pos_args_a, *rem_kw_a))
        owner_n = cell.owner_cls_name or bname
        entries.append((cell.spec_key, f'{owner_n}({arg_str})'))
    raw_direct = plan.table_mode.render_table_lines(indent, entries)
    direct_lines: list[str] = []
    for ln in raw_direct:
        direct_lines.extend(_wrap_call_line(indent, ln))

    if len(cells) < 3:
        return tuple(direct_lines)

    # Option B: packed typed tuple comprehension with default-fill for sparse optional columns
    # Collect column order & default RHS for every kwarg appearing across cells
    col_order: list[str] = []
    col_vals: dict[str, list[str | None]] = {}
    for cell in cells:
        for k, _ in cell.ctor_kwargs:
            if k not in col_vals:
                col_order.append(k)
                col_vals[k] = []
    if pos_fields:
        pos_rank = {fn: i for i, fn in enumerate(pos_fields)}
        col_order.sort(key=lambda k: (0, pos_rank[k]) if k in pos_rank else (1, col_order.index(k)))
    for cell in cells:
        kw_map = dict(cell.ctor_kwargs)
        for k in col_order:
            col_vals[k].append(kw_map.get(k))

    # Build known default RHS map from base MRO defaults, field_plans (incl. default_factory), and const_methods
    _FACTORY_IMMUTABLE_EXPR: dict[str, str] = {
        'field(default_factory=tuple)': '()',
        'field(default_factory=frozenset)': 'frozenset()',
        'field(default_factory=str)': "''",
        'field(default_factory=int)': '0',
        'field(default_factory=float)': '0.0',
        'field(default_factory=bool)': 'False',
        'field(default_factory=type(None))': 'None',
    }
    _FACTORY_MUTABLE_EXPR: dict[str, str] = {
        'field(default_factory=list)': '[]',
        'field(default_factory=dict)': '{}',
        'field(default_factory=set)': 'set()',
    }
    default_rhs_by_col: dict[str, str] = dict(plan.base_field_defaults)
    mutable_factory_cols: set[str] = set()
    for fp in plan.field_plans:
        if not fp.default_rhs:
            continue
        dr = fp.default_rhs.strip()
        if 'field(' not in dr:
            default_rhs_by_col[fp.name] = dr
        elif dr in _FACTORY_IMMUTABLE_EXPR:
            default_rhs_by_col[fp.name] = _FACTORY_IMMUTABLE_EXPR[dr]
        elif dr in _FACTORY_MUTABLE_EXPR:
            default_rhs_by_col[fp.name] = _FACTORY_MUTABLE_EXPR[dr]
            mutable_factory_cols.add(fp.name)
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
            if k in mutable_factory_cols:
                if any(v == 'None' for v in vals if v is not None):
                    can_pack = False
                    break
                use_none_sentinel[k] = True
                continue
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
    tuple_vars: list[str] = ['_k'] if need_sk else []
    if has_multi_owners:
        tuple_vars.append('_c')
    ctor_parts: list[str] = []
    pos_prefix_open = bool(pos_fields)
    for idx, k in enumerate(col_order):
        vname = f'v{idx}'
        tuple_vars.append(vname)
        val_e = f'{default_rhs_by_col[k]} if {vname} is None else {vname}' if use_none_sentinel[k] else vname
        if pos_prefix_open and idx < len(pos_fields) and pos_fields[idx] == k:
            ctor_parts.append(val_e)
        else:
            pos_prefix_open = False
            ctor_parts.append(f'{k}={val_e}')
    ctor_cls_expr = '_c' if has_multi_owners else (single_owner or bname)
    ctor_expr = f"{ctor_cls_expr}({', '.join(ctor_parts)})"
    var_lhs = ', '.join(tuple_vars)

    raw_rows: list[list[str]] = []
    lit_counts: Counter[str] = Counter()
    for ci, cell in enumerate(cells):
        elems: list[str] = [repr(cell.spec_key)] if need_sk else []
        if has_multi_owners:
            elems.append(cell.owner_cls_name or bname)
        for k in col_order:
            v = col_vals[k][ci]
            cell_v = ('None' if use_none_sentinel[k] else default_rhs_by_col[k]) if v is None else v
            elems.append(cell_v)
            if len(cell_v) >= 16:
                lit_counts[cell_v] += 1
        raw_rows.append(elems)

    hoisted_consts: list[tuple[str, str]] = []
    hoist_map: dict[str, str] = {}
    for expr_s, cnt in lit_counts.most_common(3):
        if cnt < 3 or (cnt - 1) * (len(expr_s) - 3) <= len(expr_s) + 12:
            continue
        try:
            enode = ast.parse(expr_s, mode='eval').body
        except SyntaxError:
            continue
        if isinstance(enode, ast.Constant) or (isinstance(enode, ast.Tuple) and all(isinstance(e, ast.Constant) for e in enode.elts)):
            cname = f'_c{len(hoisted_consts)}'
            hoisted_consts.append((cname, expr_s))
            hoist_map[expr_s] = cname

    row_items: list[str] = []
    for elems in raw_rows:
        mapped = [hoist_map.get(e, e) for e in elems]
        row_items.append(mapped[0] if len(mapped) == 1 else f"({', '.join(mapped)})")

    reg_owner = (
        plan.table_mode.lookup_expr('_').partition('.')[0]
        if isinstance(plan.table_mode, _DeclaredFamilySpecMode)
        else bname
    )
    packed_lines: list[str] = []
    for cname, expr_s in hoisted_consts:
        packed_lines.extend(_wrap_call_line(indent, f'{indent}{cname} = {expr_s}\n'))
    if isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        packed_lines.append(f'{indent}{reg_owner}.register_specs(*(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    (_k, {ctor_expr})\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent})))\n')
    elif isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
        packed_lines.append(f'{indent}{bname}._specs = tuple(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent}))\n')
    elif isinstance(plan.table_mode, _ValueFamilySpecMode):
        packed_lines.append(f'{indent}{bname}.register_all(tuple(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent})))\n')
    elif isinstance(plan.table_mode, _AutoRegisterSpecMode):
        root_name = plan.table_mode.root_name
        key_attr = plan.table_mode.registry_key_attr
        if key_attr not in col_order:
            return tuple(direct_lines)
        key_v = f'v{col_order.index(key_attr)}'
        packed_lines.append(f'{indent}for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent}):\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {root_name}.__registry__[{key_v}] = {ctor_expr}\n'))
    elif isinstance(plan.table_mode, _IndexedTupleSpecMode):
        packed_lines.append(f'{indent}{plan.table_mode.table_name} = tuple(\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent}))\n')
    else:
        tname = plan.table_mode.table_name if isinstance(plan.table_mode, _DictTableSpecMode) else f'_{_upper_snake(bname)}_SPECS'
        packed_lines.append(f'{indent}{tname} = {{\n')
        packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    _k: {ctor_expr}\n'))
        packed_lines.append(f'{indent}    for {var_lhs} in (\n')
        for ri in row_items:
            packed_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        packed_lines.append(f'{indent})}}\n')

    # Also try a flat top-level loop for `_DeclaredFamilySpecMode` (`for ... in (...): Base.register_specs((_k, Base(...)))`)
    # which saves 4 spaces of indentation per wrapped row line!
    if isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        loop_lines: list[str] = []
        for cname, expr_s in hoisted_consts:
            loop_lines.extend(_wrap_call_line(indent, f'{indent}{cname} = {expr_s}\n'))
        loop_lines.append(f'{indent}for {var_lhs} in (\n')
        for ri in row_items:
            loop_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ri},\n'))
        loop_lines.append(f'{indent}):\n')
        loop_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {reg_owner}.register_specs((_k, {ctor_expr}))\n'))
        if sum(len(l) for l in loop_lines) < sum(len(l) for l in packed_lines):
            packed_lines = loop_lines

    if sum(len(l) for l in packed_lines) < sum(len(l) for l in direct_lines):
        best_lines: list[str] = list(packed_lines)
    else:
        best_lines = list(direct_lines)

    # Option C: when cells span multiple concrete `owner_cls` subtypes with sparse disjoint columns
    # (e.g. `ExternalBenchmark` subclasses), grouping by owner eliminates cross-owner `None` padding
    # and repeated owner names.
    if has_multi_owners and isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        groups_by_owner: dict[str, list[CartesianCellSpec]] = {}
        for c in cells:
            groups_by_owner.setdefault(c.owner_cls_name or bname, []).append(c)
        if 2 <= len(groups_by_owner) < len(cells):
            grouped_lines: list[str] = []
            for _oname, gcells in groups_by_owner.items():
                grouped_lines.extend(_render_mode1_cells_lines(plan, gcells, indent))
            if sum(len(l) for l in grouped_lines) < sum(len(l) for l in best_lines):
                best_lines = grouped_lines
    return tuple(best_lines)


def _render_mode1_table_lines(
    plan: CartesianFamilyPlan,
    placement: CartesianFileTablePlacement | None = None,
) -> tuple[str, ...]:
    """Render Mode 1 / Mode 1D table lines for `placement` (or the whole plan), respecting topological waves."""
    if placement is None:
        return _render_mode1_cells_lines(plan, plan.cells, plan.table_indent)
    out: list[str] = []
    batches = placement.wave_batches if placement.wave_batches else (placement.cell_indices,)
    for batch in batches:
        b_cells = [plan.cells[ci] for ci in batch]
        out.extend(_render_mode1_cells_lines(plan, b_cells, placement.indent))
    return tuple(out)


def _escape_fstr_lit(text: str) -> str:
    return text.replace('\\', '\\\\').replace("'", "\\'").replace('{', '{{').replace('}', '}}')


def _render_mode2_table_lines(
    plan: CartesianFamilyPlan,
    placement: CartesianFileTablePlacement | None = None,
) -> tuple[str, ...]:
    """Render Mode 2 (`data_axis_product`) O(M + N) orthogonal axis tables + compact cell loop (`<=118c`)."""
    assert plan.data_axis_a is not None and plan.data_axis_b is not None
    bname = plan.base.facts.simple_name
    indent = placement.indent if placement else plan.table_indent
    is_multi_file = bool(placement) and len(plan.per_file_tables) > 1
    if placement and is_multi_file:
        if placement.wave_batches and len(placement.wave_batches) > 1:
            return _render_mode1_table_lines(plan, placement)
        target_cells = [plan.cells[ci] for ci in placement.cell_indices]
        if len(target_cells) < 4:
            return _render_mode1_table_lines(plan, placement)
    else:
        target_cells = list(plan.cells)

    ax_a = plan.data_axis_a
    ax_b = plan.data_axis_b

    # When rendering a multi-file placement, slice axis tables to keys used in this file
    cell_a_keys = [c.data_a_key for c in target_cells]
    cell_b_keys = [c.data_b_key for c in target_cells]
    if is_multi_file:
        ax_a, cell_a_keys = ax_a.slice_for_keys(tuple(dict.fromkeys(cell_a_keys)), cell_a_keys)
        if ax_b.entries:
            ax_b, cell_b_keys = ax_b.slice_for_keys(tuple(dict.fromkeys(cell_b_keys)), cell_b_keys)
        if (len(ax_a.entries) <= 1 and len(ax_b.entries) <= 1) and not (plan.data_templates or plan.data_per_axis_templates):
            return _render_mode1_table_lines(plan, placement)

    lines: list[str] = []
    virtual_axis_set = _VIRTUAL_DATA_AXIS_COLS

    def _is_identity_axis(ax: CartesianDataAxisSpec) -> bool:
        if ax.is_indexed_tuple or len(ax.attr_names) != 1:
            return False
        col0 = ax.attr_names[0]
        if col0.startswith(('_pre_', '_suf_')) or col0 in virtual_axis_set:
            return False
        return all(_unquote_str_expr(vals[0]) == k for k, vals in ax.entries)

    def _singleton_bool_axis(ax: CartesianDataAxisSpec) -> tuple[str, str]:
        if len(ax.attr_names) != 1 or len(ax.entries) < 3:
            return ('', '')
        vals = [vs[0] for _, vs in ax.entries]
        if not all(v in ('True', 'False') for v in vals):
            return ('', '')
        trues = [k for k, vs in ax.entries if vs[0] == 'True']
        falses = [k for k, vs in ax.entries if vs[0] == 'False']
        if len(trues) == 1:
            return ('==', trues[0])
        if len(falses) == 1:
            return ('!=', falses[0])
        return ('', '')

    a_identity = _is_identity_axis(ax_a)
    b_identity = _is_identity_axis(ax_b)
    a_bool_cmp = ('', '') if a_identity else _singleton_bool_axis(ax_a)
    b_bool_cmp = ('', '') if b_identity else _singleton_bool_axis(ax_b)
    a_has_bool = bool(a_bool_cmp[0])
    b_has_bool = bool(b_bool_cmp[0])
    a_const_val = ax_a.entries[0][1][0] if (len(ax_a.entries) == 1 and len(ax_a.attr_names) == 1 and not ax_a.uses_key_as_code) else ''
    b_const_val = ax_b.entries[0][1][0] if (len(ax_b.entries) == 1 and len(ax_b.attr_names) == 1 and not ax_b.uses_key_as_code) else ''

    def _pack_wrapped_items(base_ind: str, items: Sequence[str], *, force_trailing_comma: bool = False) -> list[str]:
        raw_packed = _pack_table_items(base_ind, items, force_trailing_comma=force_trailing_comma)
        out: list[str] = []
        for ln in raw_packed:
            out.extend(_wrap_call_line(f'{base_ind}    ', ln))
        return out

    def _emit_axis_dict(ax: CartesianDataAxisSpec) -> None:
        if not ax.attr_names or not ax.entries:
            return
        if ax.is_indexed_tuple:
            if len(ax.attr_names) == 1:
                items = [vals[0] for _, vals in ax.entries]
            else:
                items = [f"({', '.join(vals)})" for _, vals in ax.entries]
            trailing = ',' if len(items) == 1 else ''
            one = f"{indent}{ax.var_name} = ({', '.join(items)}{trailing})\n"
            if len(one) <= _MAX_EMITTED_LINE_LEN + 1:
                lines.append(one)
            else:
                lines.append(f'{indent}{ax.var_name} = (\n')
                lines.extend(_pack_wrapped_items(indent, items, force_trailing_comma=True))
                lines.append(f'{indent})\n')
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
            lines.extend(_pack_wrapped_items(indent, items))
            lines.append(f'{indent}}}\n')

    if not (a_identity or a_has_bool or a_const_val):
        _emit_axis_dict(ax_a)
    if not (b_identity or b_has_bool or b_const_val):
        _emit_axis_dict(ax_b)

    need_spec_key = isinstance(plan.table_mode, (_DeclaredFamilySpecMode, _DictTableSpecMode)) or (
        isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode) and 'declared_name' in plan.detached_df_apis
    )
    res_cols = plan.data_cell_residual_cols
    need_a_var = (bool(ax_a.attr_names) and not a_const_val) or ax_a.uses_key_as_code
    need_b_var = (bool(ax_b.attr_names) and not b_const_val) or ax_b.uses_key_as_code

    sk_expr = '_sk'
    store_sk_in_tuple = need_spec_key
    both_axis_vars = need_a_var and need_b_var
    if need_spec_key and both_axis_vars:
        if (sk_tmpl := _synthesize_exact_string_template('spec_key', [(ak, bk, c.spec_key) for ak, bk, c in zip(cell_a_keys, cell_b_keys, target_cells)])):
            pre_s = _escape_fstr_lit(sk_tmpl.prefix)
            mid_s = _escape_fstr_lit(sk_tmpl.mid)
            suf_s = _escape_fstr_lit(sk_tmpl.suffix)
            sk_expr = (
                f"f'{pre_s}{{_a}}{mid_s}{{_b}}{suf_s}'"
                if sk_tmpl.order == 'ab'
                else f"f'{pre_s}{{_b}}{mid_s}{{_a}}{suf_s}'"
            )
            store_sk_in_tuple = False

    def _res_var_name(rc: str) -> str:
        return '_own' if rc == '_owner' else ('_cap' if rc == '_caps' else f'_{rc}')

    tuple_vars: list[str] = []
    if store_sk_in_tuple:
        tuple_vars.append('_sk')
    if need_a_var:
        tuple_vars.append('_a')
    if need_b_var:
        tuple_vars.append('_b')
    for rc in res_cols:
        tuple_vars.append(_res_var_name(rc))

    cell_items: list[str] = []
    for ak, bk, cell in zip(cell_a_keys, cell_b_keys, target_cells):
        elems: list[str] = []
        if store_sk_in_tuple:
            elems.append(repr(cell.spec_key))
        if need_a_var:
            elems.append(ak if ax_a.is_indexed_tuple else repr(ak))
        if need_b_var:
            elems.append(bk if ax_b.is_indexed_tuple else repr(bk))
        res_dict = dict(cell.residual_values)
        for rc in res_cols:
            elems.append(res_dict[rc])
        if len(elems) == 1:
            cell_items.append(elems[0])
        else:
            cell_items.append(f"({', '.join(elems)})")

    # Build kwarg expressions for Owner(...) / Base(...)
    col_alias_map = {'_caps': 'capabilities'}

    def _build_ctor_expr(use_unpacked_a: bool) -> tuple[str, dict[str, str]]:
        val_expr_by_col: dict[str, str] = {}
        owner_expr = ''

        def _store_col(raw_col: str, expr_s: str) -> None:
            nonlocal owner_expr
            if raw_col == '_owner':
                owner_expr = expr_s
            else:
                val_expr_by_col[col_alias_map.get(raw_col, raw_col)] = expr_s

        for i, c in enumerate(ax_a.attr_names):
            if c.startswith(('_pre_', '_suf_')):
                continue
            if a_const_val:
                _store_col(c, a_const_val)
            elif a_identity:
                _store_col(c, '_a')
            elif a_has_bool:
                k_lit = a_bool_cmp[1] if ax_a.is_indexed_tuple else repr(a_bool_cmp[1])
                _store_col(c, f'_a {a_bool_cmp[0]} {k_lit}')
            elif use_unpacked_a and len(ax_a.attr_names) > 1:
                _store_col(c, f'_a{i}')
            else:
                _store_col(c, f'{ax_a.var_name}[_a]' if len(ax_a.attr_names) == 1 else f'{ax_a.var_name}[_a][{i}]')
        for i, c in enumerate(ax_b.attr_names):
            if b_const_val:
                _store_col(c, b_const_val)
            elif b_identity:
                _store_col(c, '_b')
            elif b_has_bool:
                k_lit = b_bool_cmp[1] if ax_b.is_indexed_tuple else repr(b_bool_cmp[1])
                _store_col(c, f'_b {b_bool_cmp[0]} {k_lit}')
            else:
                _store_col(c, f'{ax_b.var_name}[_b]' if len(ax_b.attr_names) == 1 else f'{ax_b.var_name}[_b][{i}]')
        for rc in res_cols:
            rv = _res_var_name(rc)
            _store_col(rc, f'{plan.data_wrapper_by_col[rc]}({rv})' if rc in plan.data_wrapper_by_col else rv)
        for tmpl in plan.data_templates:
            a_expr = '_a'
            b_expr = val_expr_by_col[ax_b.key_var.lstrip('_')] if ax_b.key_var != '_b' and ax_b.key_var.lstrip('_') in val_expr_by_col else '_b'
            pre_s = _escape_fstr_lit(tmpl.prefix)
            mid_s = _escape_fstr_lit(tmpl.mid)
            suf_s = _escape_fstr_lit(tmpl.suffix)
            f_expr = f"f'{pre_s}{{{a_expr}}}{mid_s}{{{b_expr}}}{suf_s}'" if tmpl.order == 'ab' else f"f'{pre_s}{{{b_expr}}}{mid_s}{{{a_expr}}}{suf_s}'"
            val_expr_by_col[tmpl.attr_name] = f_expr
        for pt in plan.data_per_axis_templates:
            if use_unpacked_a and len(ax_a.attr_names) > 1:
                pre_e = f'_a{pt.pre_col_idx}'
            else:
                pre_e = f'{ax_a.var_name}[_a]' if len(ax_a.attr_names) == 1 else f'{ax_a.var_name}[_a][{pt.pre_col_idx}]'
            if pt.kind == 'axis_b_exact':
                if pt.suf_col_idx >= 0:
                    suf_e = f'_a{pt.suf_col_idx}' if (use_unpacked_a and len(ax_a.attr_names) > 1) else f'{ax_a.var_name}[_a][{pt.suf_col_idx}]'
                    val_expr_by_col[pt.attr_name] = f"f'{{{pre_e}}}{{_b}}{{{suf_e}}}'"
                else:
                    suf_s = _escape_fstr_lit(pt.const_suffix)
                    val_expr_by_col[pt.attr_name] = f"f'{{{pre_e}}}{{_b}}{suf_s}'"
            elif pt.kind == 'axis_b_residual':
                mid_s = _escape_fstr_lit(pt.const_mid)
                suf_s = _escape_fstr_lit(pt.const_suffix)
                val_expr_by_col[pt.attr_name] = f"f'{{{pre_e}}}{{_b}}{mid_s}{{{_res_var_name(pt.attr_name)}}}{suf_s}'"
            else:
                val_expr_by_col[pt.attr_name] = f"f'{{{pre_e}}}{{{_res_var_name(pt.attr_name)}}}'"

        ctor_cls = owner_expr or bname
        if ctor_cls == bname:
            distinct_o = tuple(dict.fromkeys((c.owner_cls_name or bname) for c in target_cells))
            if len(distinct_o) == 1:
                ctor_cls = distinct_o[0]

        ctor_args: list[str] = []
        pos_fields_2 = plan.dc_positional_fields
        pos_open_2 = bool(pos_fields_2)
        pos_idx_2 = 0
        for fname in plan.data_ctor_field_order:
            if fname == 'declared_name' and isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
                v_e2 = val_expr_by_col.get('declared_name', sk_expr)
            elif fname in val_expr_by_col:
                v_e2 = val_expr_by_col[fname]
            else:
                if pos_open_2 and pos_idx_2 < len(pos_fields_2) and pos_fields_2[pos_idx_2] == fname:
                    pos_open_2 = False
                continue
            if pos_open_2 and pos_idx_2 < len(pos_fields_2) and pos_fields_2[pos_idx_2] == fname:
                ctor_args.append(v_e2)
                pos_idx_2 += 1
            else:
                pos_open_2 = False
                ctor_args.append(f'{fname}={v_e2}')
        return f"{ctor_cls}({', '.join(ctor_args)})", val_expr_by_col

    ctor_expr, val_expr_by_col = _build_ctor_expr(use_unpacked_a=False)
    var_lhs = ', '.join(tuple_vars)

    # Detect exact 100%-dense 2D Cartesian product (`for _a in ... for _b in ...`, zero M*N cell table!)
    is_full_product = (
        need_a_var
        and need_b_var
        and not res_cols
        and not store_sk_in_tuple
        and len(ax_a.entries) >= 2
        and len(ax_b.entries) >= 2
        and len(target_cells) == len(ax_a.entries) * len(ax_b.entries)
        and [(ak, bk) for ak, bk in zip(cell_a_keys, cell_b_keys)]
        == [(k_a, k_b) for k_a, _ in ax_a.entries for k_b, _ in ax_b.entries]
    )
    a_iter_expr = f'range({len(ax_a.entries)})' if ax_a.is_indexed_tuple else (
        f"({', '.join(repr(k) for k, _ in ax_a.entries)})" if (a_identity or a_has_bool or not ax_a.attr_names) else ax_a.var_name
    )
    b_iter_expr = f'range({len(ax_b.entries)})' if ax_b.is_indexed_tuple else (
        f"({', '.join(repr(k) for k, _ in ax_b.entries)})" if (b_identity or b_has_bool or not ax_b.attr_names) else ax_b.var_name
    )

    def _for_in_header_lines(base_ind: str, lhs: str, *, lead: str = 'for ') -> list[str]:
        one = f'{base_ind}{lead}{lhs} in (\n'
        if len(one) <= _MAX_EMITTED_LINE_LEN + 1:
            return [one]
        return list(_wrap_call_line(base_ind, f'{base_ind}{lead}({lhs}) in (\n'))

    if isinstance(plan.table_mode, _AutoRegisterSpecMode):
        root_name = plan.table_mode.root_name
        key_attr = plan.table_mode.registry_key_attr
        if is_full_product:
            lines.append(f'{indent}for _a in {a_iter_expr}:\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}:\n')
            lines.extend(_wrap_call_line(f'{indent}        ', f'{indent}        {root_name}.__registry__[{val_expr_by_col[key_attr]}] = {ctor_expr}\n'))
        else:
            lines.extend(_for_in_header_lines(indent, var_lhs))
            lines.extend(_pack_wrapped_items(indent, cell_items, force_trailing_comma=True))
            lines.append(f'{indent}):\n')
            reg_stmt = f'{indent}    {root_name}.__registry__[{val_expr_by_col[key_attr]}] = {ctor_expr}\n'
            lines.extend(_wrap_call_line(f'{indent}    ', reg_stmt))
    elif isinstance(plan.table_mode, _DeclaredFamilySpecMode):
        reg_owner_2 = plan.table_mode.lookup_expr('_').partition('.')[0]
        if is_full_product:
            lines.append(f'{indent}{reg_owner_2}.register_specs(*(\n')
            lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    ({sk_expr}, {ctor_expr})\n'))
            lines.append(f'{indent}    for _a in {a_iter_expr}\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}\n')
            lines.append(f'{indent}))\n')
        else:
            gen_lines: list[str] = [f'{indent}{reg_owner_2}.register_specs(*(\n']
            item_expr = f'{indent}    ({sk_expr}, {ctor_expr})\n'
            gen_lines.extend(_wrap_call_line(f'{indent}    ', item_expr))
            gen_lines.extend(_for_in_header_lines(f'{indent}    ', var_lhs))
            gen_lines.extend(_pack_wrapped_items(f'{indent}    ', cell_items, force_trailing_comma=True))
            gen_lines.append(f'{indent}    )\n')
            gen_lines.append(f'{indent}))\n')
            unpack_a = len(ax_a.attr_names) > 1 and not a_identity and not (a_has_bool or a_const_val)
            loop_ctor, _ = _build_ctor_expr(use_unpacked_a=unpack_a)
            loop_lines: list[str] = _for_in_header_lines(indent, var_lhs)
            loop_lines.extend(_pack_wrapped_items(indent, cell_items, force_trailing_comma=True))
            loop_lines.append(f'{indent}):\n')
            if unpack_a:
                a_vars = ', '.join(f'_a{i}' for i in range(len(ax_a.attr_names)))
                loop_lines.append(f'{indent}    {a_vars} = {ax_a.var_name}[_a]\n')
            loop_lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {reg_owner_2}.register_specs(({sk_expr}, {loop_ctor}))\n'))
            lines.extend(loop_lines if sum(len(l) for l in loop_lines) < sum(len(l) for l in gen_lines) else gen_lines)
    elif isinstance(plan.table_mode, _DetachedDeclaredFamilySpecMode):
        lines.append(f'{indent}{bname}._specs = tuple(\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        if is_full_product:
            lines.append(f'{indent}    for _a in {a_iter_expr}\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}\n')
        else:
            lines.extend(_for_in_header_lines(f'{indent}    ', var_lhs))
            lines.extend(_pack_wrapped_items(f'{indent}    ', cell_items, force_trailing_comma=True))
            lines.append(f'{indent}    )\n')
        lines.append(f'{indent})\n')
    elif isinstance(plan.table_mode, _ValueFamilySpecMode):
        lines.append(f'{indent}{bname}.register_all(tuple(\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        if is_full_product:
            lines.append(f'{indent}    for _a in {a_iter_expr}\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}\n')
        else:
            lines.extend(_for_in_header_lines(f'{indent}    ', var_lhs))
            lines.extend(_pack_wrapped_items(f'{indent}    ', cell_items, force_trailing_comma=True))
            lines.append(f'{indent}    )\n')
        lines.append(f'{indent}))\n')
    elif isinstance(plan.table_mode, _IndexedTupleSpecMode):
        lines.append(f'{indent}{plan.table_mode.table_name} = tuple(\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {ctor_expr}\n'))
        if is_full_product:
            lines.append(f'{indent}    for _a in {a_iter_expr}\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}\n')
        else:
            lines.extend(_for_in_header_lines(f'{indent}    ', var_lhs))
            lines.extend(_pack_wrapped_items(f'{indent}    ', cell_items, force_trailing_comma=True))
            lines.append(f'{indent}    )\n')
        lines.append(f'{indent})\n')
    else:
        tname = plan.table_mode.table_name if isinstance(plan.table_mode, _DictTableSpecMode) else f'_{_upper_snake(bname)}_SPECS'
        lines.append(f'{indent}{tname} = {{\n')
        lines.extend(_wrap_call_line(f'{indent}    ', f'{indent}    {sk_expr}: {ctor_expr}\n'))
        if is_full_product:
            lines.append(f'{indent}    for _a in {a_iter_expr}\n')
            lines.append(f'{indent}    for _b in {b_iter_expr}\n')
        else:
            lines.extend(_for_in_header_lines(f'{indent}    ', var_lhs))
            lines.extend(_pack_wrapped_items(f'{indent}    ', cell_items, force_trailing_comma=True))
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

    # 1. Delete collapsed leaf + zero-ref hollow intermediate ClassDefs and emit per-file factored tables
    placements = plan.per_file_tables if plan.per_file_tables else (
        CartesianFileTablePlacement(
            file_path=plan.table_file_path,
            parsed=plan.table_parsed,
            insert_line=plan.table_insert_line,
            indent=plan.table_indent,
            cell_indices=tuple(range(len(plan.cells))),
        ),
    )
    placement_by_file: dict[str, CartesianFileTablePlacement] = {pl.file_path: pl for pl in placements}
    table_lines_by_file: dict[str, tuple[str, ...]] = {}
    for pl in placements:
        table_lines_by_file[pl.file_path] = (
            _render_mode2_table_lines(plan, pl)
            if plan.mode == 'data_axis_product'
            else _render_mode1_table_lines(plan, pl)
        )
    leaf_lines_by_file: dict[str, set[int]] = defaultdict(set)
    table_emitted_files: set[str] = set()

    # Group deletions per file (collapsed leaves + zero-ref deleted hollow intermediates)
    del_spans_by_file: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for cell in plan.cells:
        ls, le = _class_line_bounds(cell.leaf.cls_obj.node)
        del_spans_by_file[cell.leaf.cls_obj.file_path].append((ls, le))
        leaf_lines_by_file[cell.leaf.cls_obj.file_path].update(range(ls, le + 1))
    for i_fp, i_s, i_e in plan.deleted_intermediate_spans:
        del_spans_by_file[i_fp].append((i_s, i_e))
        leaf_lines_by_file[i_fp].update(range(i_s, i_e + 1))

    for fp, spans in sorted(del_spans_by_file.items()):
        spans.sort()
        # Extend deletions to absorb trailing blank lines between consecutive deleted classes
        f_lines = parsed_by_path[fp].source.splitlines()
        pl_fp = placement_by_file.get(fp)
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
            if pl_fp is not None and fp not in table_emitted_files and ls <= pl_fp.insert_line <= ext_end:
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=fp, start_line=ls, end_line=ext_end, replacement_lines=(*table_lines_by_file[fp], '\n'), rationale=use_rationale,
                ))
                table_emitted_files.add(fp)
            else:
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=fp, start_line=ls, end_line=ext_end, replacement_lines=(), rationale=use_rationale,
                ))

    for pl in placements:
        if pl.file_path not in table_emitted_files:
            t_lines = pl.parsed.source.splitlines()
            ins_line = min(max(pl.insert_line, 1), len(t_lines))
            edits.append(SourceSpanEdit.from_replacement_lines(
                file_path=pl.file_path,
                start_line=ins_line,
                end_line=ins_line,
                replacement_lines=(f'{t_lines[ins_line - 1]}\n', '\n', *table_lines_by_file[pl.file_path]),
                rationale=use_rationale,
            ))

    # Strip `ClassVar[...]` on non-framework repo ancestors and kept behavioral intermediates when `base` promotes that attr to a dataclass field
    added_dc_field_names = {fp.name for fp in plan.field_plans if fp.name != '_caps'}
    cv_strip_classes: list[OverlapClass] = [
        OverlapClass.for_symbol(snapshot, asym)
        for asym in plan.contract.linearized_mro[1:]
        if asym in snapshot.overlap_class_index.classes_by_symbol and asym.rsplit('.', 1)[-1] not in _SKIP_AXIS_ANCESTORS
    ]
    seen_cv_syms = {c.symbol for c in cv_strip_classes}
    for kc in plan.kept_behavioral_intermediates:
        if kc.symbol not in seen_cv_syms:
            seen_cv_syms.add(kc.symbol)
            cv_strip_classes.append(kc)
    for acls in cv_strip_classes:
        a_parsed = parsed_by_path.get(acls.file_path)
        if a_parsed is None:
            continue
        a_src_lines = a_parsed.source.splitlines()
        for st in acls.node.body:
            if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.target.id in added_dc_field_names and _annotation_is_classvar_or_initvar(st.annotation):
                raw_ann = (ast.get_source_segment(a_parsed.source, st.annotation) or ast.unparse(st.annotation)).strip()
                inner_ann = raw_ann
                for pref in ('ClassVar[', 'typing.ClassVar['):
                    if inner_ann.startswith(pref) and inner_ann.endswith(']'):
                        inner_ann = inner_ann[len(pref):-1].strip()
                        break
                if inner_ann != raw_ann and st.lineno == (st.end_lineno or st.lineno):
                    orig_line = a_src_lines[st.lineno - 1]
                    rep_line = orig_line.replace(raw_ann, inner_ann, 1)
                    if rep_line != orig_line:
                        edits.append(SourceSpanEdit.from_replacement_lines(
                            file_path=acls.file_path,
                            start_line=st.lineno,
                            end_line=st.lineno,
                            replacement_lines=(rep_line + '\n',),
                            rationale=use_rationale,
                        ))

    # Annotate unannotated `ast.Assign` overrides of inherited `@dataclass` fields on surviving `@dataclass` descendants
    # (Python `@dataclass` ignores unannotated `x = val` overrides and leaves required kw-only parent fields unsatisfied).
    if plan.needs_dataclass_decorator or _has_dataclass_decorator(base.node):
        dc_ann_by_name: dict[str, str] = {fp.name: fp.annotation for fp in plan.field_plans if fp.name != '_caps'}
        if not plan.is_full_collapse and dc_ann_by_name:
            collapsed_and_del_s = {c.leaf.cls_obj.symbol for c in plan.cells}
            idx_ov = snapshot.overlap_class_index
            for dsym in idx_ov.descendant_symbols(base.symbol):
                if dsym in collapsed_and_del_s or dsym not in idx_ov.classes_by_symbol:
                    continue
                dcls = OverlapClass.for_symbol(snapshot, dsym)
                if not _has_dataclass_decorator(dcls.node):
                    continue
                d_parsed = parsed_by_path.get(dcls.file_path)
                if d_parsed is None:
                    continue
                d_lines = d_parsed.source.splitlines()
                d_bind = _bindings_for_parsed_module(d_parsed, d_parsed.module_name, dcls.file_path)
                d_bind.collect_module(d_parsed.syntax_index.module)
                for st in dcls.node.body:
                    if (
                        isinstance(st, ast.Assign)
                        and len(st.targets) == 1
                        and isinstance(st.targets[0], ast.Name)
                        and st.targets[0].id in dc_ann_by_name
                        and st.lineno == (st.end_lineno or st.lineno)
                    ):
                        nm_d = st.targets[0].id
                        raw_ann_d = dc_ann_by_name[nm_d]
                        ann_d = raw_ann_d
                        try:
                            ta = ast.parse(raw_ann_d, mode='eval')
                            if any(
                                isinstance(n, ast.Name)
                                and n.id not in _CARTESIAN_IMPLICIT_BUILTINS
                                and n.id not in d_bind.all_bound
                                for n in ast.walk(ta)
                            ):
                                ann_d = 'object'
                        except SyntaxError:
                            ann_d = 'object'
                        orig_d = d_lines[st.lineno - 1]
                        ind_d = ' ' * st.col_offset
                        val_d = (ast.get_source_segment(d_parsed.source, st.value) or ast.unparse(st.value)).strip()
                        rep_d = f'{ind_d}{nm_d}: {ann_d} = {val_d}'
                        if rep_d != orig_d and len(rep_d) <= _MAX_EMITTED_LINE_LEN:
                            edits.append(SourceSpanEdit.from_replacement_lines(
                                file_path=dcls.file_path,
                                start_line=st.lineno,
                                end_line=st.lineno,
                                replacement_lines=(rep_d + '\n',),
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

    # 1b. Cooperative `@classmethod` step rewrites on axis mixins + default step stubs on their root classes
    if plan.cooperative_step_edits:
        root_stubs_by_loc: dict[tuple[str, str, int], list[tuple[str, tuple[str, ...]]]] = defaultdict(list)
        seen_root_steps: set[tuple[str, str]] = set()
        for cs_ed in plan.cooperative_step_edits:
            edits.append(SourceSpanEdit.from_replacement_lines(
                file_path=cs_ed.file_path,
                start_line=cs_ed.replace_span[0],
                end_line=cs_ed.replace_span[1],
                replacement_lines=cs_ed.replacement_lines,
                rationale=use_rationale,
            ))
            rkey = (cs_ed.root_symbol, cs_ed.step_method_name)
            if rkey not in seen_root_steps and cs_ed.root_method_lines:
                seen_root_steps.add(rkey)
                root_stubs_by_loc[(cs_ed.file_path, cs_ed.root_symbol, cs_ed.root_insert_line)].append(
                    (cs_ed.step_method_name, cs_ed.root_method_lines),
                )
        for (r_fp, r_sym, r_ins_line), stub_items in sorted(root_stubs_by_loc.items()):
            r_lines_all = [ln for _, mls in stub_items for ln in mls]
            if r_sym == base.symbol:
                added_methods.extend(r_lines_all)
            else:
                r_src_lines = parsed_by_path[r_fp].source.splitlines()
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=r_fp,
                    start_line=r_ins_line,
                    end_line=r_ins_line,
                    replacement_lines=(f'{r_src_lines[r_ins_line - 1]}\n', *r_lines_all),
                    rationale=use_rationale,
                ))

    # Mode 1 axis bindings (__post_init__ + @property + delegated & cooperative methods)
    post_init_by_axis: list[tuple[str, tuple[str, ...]]] = []
    post_init_fallbacks: list[tuple[str, str]] = []
    stateful_tuple_axes: list[tuple[str, str]] = []
    stateful_ax_count = sum(1 for ax in plan.mi_axes if ax.is_stateful_tuple)
    for ax in plan.mi_axes:
        caps_attr = '_caps' if stateful_ax_count == 1 else f'_{ax.field_name}'
        if ax.is_stateful_tuple:
            stateful_tuple_axes.append((caps_attr, ax.field_name))
        if ax.post_init_attrs:
            post_init_by_axis.append((ax.field_name, ax.post_init_attrs))
        for an in ax.post_init_fallback_attrs:
            if any(fp.name == an and fp.default_rhs == 'None' for fp in plan.field_plans):
                post_init_fallbacks.append((an, ax.field_name))
        for an, ann in ax.property_attrs:
            added_methods.extend((
                f'{body_indent}@property\n',
                *_wrap_call_line(body_indent, f'{body_indent}def {an}(self) -> {ann}: return self.{ax.field_name}.{an}\n'),
            ))
        for dm in ax.delegated_methods:
            ret_s = f' -> {dm.return_ann}' if dm.return_ann else ''
            uses_super_fallback = (
                dm.call_kind == 'classmethod_direct'
                and ax.root_symbol in plan.contract.linearized_mro
                and ax.root_symbol in snapshot.overlap_class_index.classes_by_symbol
                and ax.default_expr == snapshot.overlap_class_index.classes_by_symbol[ax.root_symbol].simple_name
            )
            if dm.call_kind == 'instance_unbound':
                call_expr = f'self.{dm.axis_field_name}.{dm.method_name}(self, {dm.call_args})' if dm.call_args else f'self.{dm.axis_field_name}.{dm.method_name}(self)'
            elif dm.call_kind == 'classmethod_step':
                call_expr = f'self.{dm.axis_field_name}.{dm.step_method_name}(self, {dm.call_args})' if dm.call_args else f'self.{dm.axis_field_name}.{dm.step_method_name}(self)'
            elif uses_super_fallback:
                call_expr = (
                    f'super().{dm.method_name}({dm.call_args}) '
                    f'if self.{dm.axis_field_name} is {ax.default_expr} '
                    f'else self.{dm.axis_field_name}.{dm.method_name}({dm.call_args})'
                )
            else:
                call_expr = f'self.{dm.axis_field_name}.{dm.method_name}({dm.call_args})'
            one = f'{body_indent}def {dm.method_name}({dm.params_sig}){ret_s}: return {call_expr}\n'
            if len(one) <= _MAX_EMITTED_LINE_LEN + 1:
                mlines: tuple[str, ...] = (one,)
            else:
                mlines = (
                    *_wrap_call_line(body_indent, f'{body_indent}def {dm.method_name}({dm.params_sig}){ret_s}:\n'),
                    *_wrap_call_line(f'{body_indent}    ', f'{body_indent}    return {call_expr}\n'),
                )
            if uses_super_fallback and not plan.is_full_collapse:
                mlines = (f'{body_indent}@_DualMethod\n', *mlines)
            if dm.replace_base_span is not None:
                base_raw_spans.append((dm.replace_base_span[0], dm.replace_base_span[1], mlines))
            else:
                added_methods.extend(mlines)
        for coop_m in ax.cooperative_methods:
            ret_s = f' -> {coop_m.return_ann}' if coop_m.return_ann else ''
            hdr_lines = _wrap_call_line(body_indent, f'{body_indent}def {coop_m.method_name}({coop_m.params_sig}){ret_s}:\n')
            m_body: list[str] = []
            if coop_m.kind == 'classmethod_step':
                step_call_args = f'self, _acc, {coop_m.call_args}' if coop_m.call_args else 'self, _acc'
                acc_init = f'_acc: {coop_m.return_ann} = {coop_m.seed_expr}' if coop_m.return_ann else f'_acc = {coop_m.seed_expr}'
                m_body.extend(_wrap_call_line(f'{body_indent}    ', f'{body_indent}    {acc_init}\n'))
                m_body.append(f'{body_indent}    for _m in reversed(self.{coop_m.axis_field_name}):\n')
                m_body.extend(_wrap_call_line(f'{body_indent}        ', f'{body_indent}        _acc = _m.{coop_m.step_method_name}({step_call_args})\n'))
                m_body.append(f'{body_indent}    return _acc\n')
            elif coop_m.kind == 'instance_and':
                one_and = f'{body_indent}def {coop_m.method_name}({coop_m.params_sig}){ret_s}: return all(_c.{coop_m.step_method_name}({coop_m.call_args}) for _c in self.{caps_attr})\n'
                if len(one_and) <= _MAX_EMITTED_LINE_LEN + 1:
                    hdr_lines = ()
                    m_body = [one_and]
                else:
                    m_body.extend(_wrap_call_line(f'{body_indent}    ', f'{body_indent}    return all(_c.{coop_m.step_method_name}({coop_m.call_args}) for _c in self.{caps_attr})\n'))
            elif coop_m.kind == 'instance_pipe':
                tp = coop_m.threaded_param_name
                m_body.append(f'{body_indent}    for _c in self.{caps_attr}:\n')
                m_body.extend(_wrap_call_line(f'{body_indent}        ', f'{body_indent}        {tp} = _c.{coop_m.step_method_name}({coop_m.call_args})\n'))
                m_body.append(f'{body_indent}    return {tp}\n')
            else:  # 'instance_override_tuple'
                m_body.append(f'{body_indent}    for _c in reversed(self.{caps_attr}):\n')
                chk = f'{body_indent}        if type(_c).{coop_m.step_method_name} is not {coop_m.root_simple_name}.{coop_m.step_method_name}:\n'
                m_body.extend(_wrap_call_line(f'{body_indent}        ', chk))
                m_body.extend(_wrap_call_line(f'{body_indent}            ', f'{body_indent}            return _c.{coop_m.step_method_name}({coop_m.call_args})\n'))
                m_body.append(f'{body_indent}    return ({coop_m.threaded_param_name}, {coop_m.tuple_default_elem1})\n')
            cmlines = (*hdr_lines, *m_body)
            if coop_m.replace_base_span is not None:
                base_raw_spans.append((coop_m.replace_base_span[0], coop_m.replace_base_span[1], cmlines))
            else:
                added_methods.extend(cmlines)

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
        seen_hook_keys: set[tuple[str, int, int, tuple[str, ...]]] = set()
        for he in hook_edits:
            if isinstance(he, SourceSpanEdit):
                hkey = (he.file_path, he.start_line, he.end_line, he.replacement_lines)
                if hkey in seen_hook_keys:
                    continue
                seen_hook_keys.add(hkey)
            edits.append(he)
        added_methods.extend(hook_base_lines)

    has_register_hook = any(bool(hp.register_method_name) for hp in plan.init_subclass_hooks)
    bname_local = base.facts.simple_name
    df_root = plan.contract.declared_family_root
    sync_axis_caps = bool(plan.mi_axes and df_root is not None and df_root.symbol != base.symbol and plan.detach_header_edit is None)
    if post_init_by_axis or post_init_fallbacks or plan.has_stateful_tuple_axis or plan.needs_partial_sub_dict_clear or sync_axis_caps or (has_register_hook and plan.detach_header_edit is not None):
        pi_lines: list[str] = []
        if plan.needs_partial_sub_dict_clear:
            pi_lines.append(f'{body_indent}    if type(self) is not {bname_local}: self.__dict__.clear(); return\n')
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
        for caps_a, ax_f in stateful_tuple_axes:
            caps_line = f'{body_indent}    object.__setattr__(self, {caps_a!r}, tuple(c() for c in reversed(self.{ax_f})))\n'
            pi_lines.extend(_wrap_call_line(f'{body_indent}    ', caps_line))
        if sync_axis_caps:
            ax_cap_exprs = [f'*self.{ax.field_name}' if ax.is_tuple_axis else f'self.{ax.field_name}' for ax in plan.mi_axes]
            cap_sync_line = f"{body_indent}    object.__setattr__(self, 'capabilities', (*self.capabilities, {', '.join(ax_cap_exprs)}))\n"
            pi_lines.extend(_wrap_call_line(f'{body_indent}    ', cap_sync_line))
        if has_register_hook and plan.detach_header_edit is not None:
            pi_lines.append(f'{body_indent}    self._register_spec()\n')
        single_pi = pi_lines[0].strip() if len(pi_lines) == 1 else ''
        if single_pi and not single_pi.startswith(('if ', 'for ', 'while ', 'try:')) and len(f'{body_indent}def __post_init__(self) -> None: {single_pi}\n') <= _MAX_EMITTED_LINE_LEN + 1:
            added_methods.append(f'{body_indent}def __post_init__(self) -> None: {single_pi}\n')
        else:
            added_methods.append(f'{body_indent}def __post_init__(self) -> None:\n')
            added_methods.extend(pi_lines)
    if plan.has_stateful_tuple_axis:
        has_dn_field = any(fp.name == 'declared_name' for fp in plan.field_plans)
        if plan.contract.uses_declared_family and plan.detach_header_edit is None and not has_dn_field:
            added_methods.extend((
                f'{body_indent}def __call__(self) -> {bname_local}:\n',
                f'{body_indent}    r = replace(self)\n',
                f"{body_indent}    object.__setattr__(r, 'declared_name', self.declared_name)\n",
                f'{body_indent}    return r\n',
            ))
        else:
            added_methods.append(f'{body_indent}def __call__(self) -> {bname_local}: return replace(self)\n')
    elif (
        any(dm.call_kind == 'instance_unbound' for ax in plan.mi_axes for dm in ax.delegated_methods)
        and not _class_body_has_binding(base.node, '__call__')
    ):
        added_methods.append(f'{body_indent}def __call__(self) -> {bname_local}: return self\n')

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

    axis_check_exprs = [
        f'any(issubclass(x, c) for x in m.{ax.field_name})' if ax.is_tuple_axis else f'issubclass(m.{ax.field_name}, c)'
        for ax in plan.mi_axes
    ]
    if plan.needs_capabilities_field:
        axis_check_exprs.append('any(issubclass(x, c) for x in m.capabilities)')
    cap_pred = f"(isinstance(m, c) or {' or '.join(axis_check_exprs)})" if axis_check_exprs else 'isinstance(m, c)'

    root_added_lines: list[str] = []
    hook_replay_stmt = '; s._register_spec()' if has_register_hook else ''
    if plan.detach_header_edit is not None:
        bname = base.facts.simple_name
        added_methods.append(f'{body_indent}_specs: ClassVar[tuple[{bname}, ...]] = ()\n')
        if 'members_with' in plan.detached_df_apis:
            mw_one = f'{body_indent}def members_with(cls, c: type) -> tuple[{bname}, ...]: return tuple(m for m in cls._specs if {cap_pred})\n'
            if len(mw_one) <= _MAX_EMITTED_LINE_LEN + 1:
                added_methods.extend((f'{body_indent}@classmethod\n', mw_one))
            else:
                mw_det = f'{body_indent}    return tuple(m for m in cls._specs if {cap_pred})\n'
                if len(mw_det) <= _MAX_EMITTED_LINE_LEN + 1:
                    det_body: tuple[str, ...] = (mw_det,)
                elif len(f'{body_indent}        if {cap_pred}\n') <= _MAX_EMITTED_LINE_LEN + 1:
                    det_body = (
                        f'{body_indent}    return tuple(\n',
                        f'{body_indent}        m for m in cls._specs\n',
                        f'{body_indent}        if {cap_pred}\n',
                        f'{body_indent}    )\n',
                    )
                else:
                    det_cond: list[str] = [
                        f'{body_indent}    return tuple(\n',
                        f'{body_indent}        m for m in cls._specs\n',
                        f'{body_indent}        if (\n',
                        f'{body_indent}            isinstance(m, c)\n',
                    ]
                    for pe in axis_check_exprs:
                        det_cond.append(f'{body_indent}            or {pe}\n')
                    det_cond.extend((f'{body_indent}        )\n', f'{body_indent}    )\n'))
                    det_body = tuple(det_cond)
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
        specs_ref = 'cls._specs'
        use_dict_specs = plan.table_mode.uses_dict_specs and df_root.symbol == base.symbol
        ro_preds: list[str] = (
            ['any(issubclass(x, c) for x in m.capabilities)']
            if (plan.needs_capabilities_field and df_root.symbol != base.symbol)
            else (axis_check_exprs if df_root.symbol == base.symbol else [])
        )
        reg_store = f'{specs_ref}[k] = s' if use_dict_specs else f'{specs_ref}.append((k, s))'
        reg_body = f"{ro_indent}    for k, s in specs: object.__setattr__(s, 'declared_name', k){hook_replay_stmt}; {reg_store}\n"
        if len(reg_body) > _MAX_EMITTED_LINE_LEN + 1:
            reg_lines: tuple[str, ...] = (
                f'{ro_indent}    for k, s in specs:\n',
                f"{ro_indent}        object.__setattr__(s, 'declared_name', k){hook_replay_stmt}\n",
                f'{ro_indent}        {reg_store}\n',
            )
        else:
            reg_lines = (reg_body,)
        add_ro_caps = (
            plan.needs_capabilities_field
            and df_root.symbol != base.symbol
            and not _class_body_has_binding(df_root.node, 'capabilities')
        )
        specs_decl = f'{ro_indent}_specs: ClassVar[dict[str, {ro_name}]] = {{}}\n' if use_dict_specs else f'{ro_indent}_specs: ClassVar[list[tuple[str, {ro_name}]]] = []\n'
        target_buf.extend((
            specs_decl,
            *((f'{ro_indent}capabilities: tuple[type, ...] = ()\n',) if add_ro_caps else ()),
            f'{ro_indent}@classmethod\n',
            f'{ro_indent}def register_specs(cls, *specs: tuple[str, object]) -> None:\n'
            if len(ro_name) > 12
            else f'{ro_indent}def register_specs(cls, *specs: tuple[str, {ro_name}]) -> None:\n',
            *reg_lines,
        ))
        if has_register_hook and not any(hp.ancestor.symbol in plan.contract.linearized_mro for hp in plan.init_subclass_hooks if hp.register_method_name):
            if not _class_body_has_binding(base.node, '_register_spec'):
                added_methods.append(f'{body_indent}def _register_spec(self) -> None: pass\n')
        if plan.needs_selection_key_dual:
            target_buf.extend((
                f'{ro_indent}@_DualMethod\n',
                f'{ro_indent}def selection_key(cls): return cls.declared_name\n',
            ))
        if '__call__' in plan.df_root_apis and not (plan.has_stateful_tuple_axis and df_root.symbol == base.symbol):
            target_buf.append(f'{ro_indent}def __call__(self) -> {ro_name}: return self\n')
        if 'members_with' in plan.df_root_apis:
            ro_cap_check = f"(isinstance(m, c) or {' or '.join(ro_preds)})" if ro_preds else 'isinstance(m, c)'
            specs_iter = f'm for m in {specs_ref}.values()' if use_dict_specs else f'm for _, m in {specs_ref}'
            if plan.specs_before_super:
                mw_line = f'{ro_indent}    return (*({specs_iter} if isinstance(m, cls) and {ro_cap_check}), *super().members_with(c))\n'
                mw_multi: tuple[str, ...] = (
                    f'{ro_indent}    return (\n',
                    *(
                        (f'{ro_indent}        *(m for m in {specs_ref}.values() if isinstance(m, cls) and {ro_cap_check}),\n',)
                        if use_dict_specs and len(f'{ro_indent}        *(m for m in {specs_ref}.values() if isinstance(m, cls) and {ro_cap_check}),\n') <= _MAX_EMITTED_LINE_LEN + 1
                        else _render_cap_gen_lines(f'{ro_indent}        ', f'{specs_ref}.items()' if use_dict_specs else specs_ref, 'isinstance(m, cls)', ro_preds)
                    ),
                    f'{ro_indent}        *super().members_with(c),\n',
                    f'{ro_indent}    )\n',
                )
            else:
                mw_line = f'{ro_indent}    return (*super().members_with(c), *({specs_iter} if isinstance(m, cls) and {ro_cap_check}))\n'
                mw_multi = (
                    f'{ro_indent}    return (\n',
                    f'{ro_indent}        *super().members_with(c),\n',
                    *(
                        (f'{ro_indent}        *(m for m in {specs_ref}.values() if isinstance(m, cls) and {ro_cap_check}),\n',)
                        if use_dict_specs and len(f'{ro_indent}        *(m for m in {specs_ref}.values() if isinstance(m, cls) and {ro_cap_check}),\n') <= _MAX_EMITTED_LINE_LEN + 1
                        else _render_cap_gen_lines(f'{ro_indent}        ', f'{specs_ref}.items()' if use_dict_specs else specs_ref, 'isinstance(m, cls)', ro_preds)
                    ),
                    f'{ro_indent}    )\n',
                )
            mw_one_r = f'{ro_indent}def members_with(cls, c: type): {mw_line.strip()}\n'
            if len(mw_one_r) <= _MAX_EMITTED_LINE_LEN + 1:
                target_buf.extend((f'{ro_indent}@classmethod\n', mw_one_r))
            else:
                target_buf.extend((
                    f'{ro_indent}@classmethod\n',
                    f'{ro_indent}def members_with(cls, c: type):\n',
                    *((mw_line,) if len(mw_line) <= _MAX_EMITTED_LINE_LEN + 1 else mw_multi),
                ))
        if 'member_named' in plan.df_root_apis:
            if use_dict_specs:
                mn_line = f'{ro_indent}    return {specs_ref}[n] if isinstance(n, str) and n in {specs_ref} and isinstance({specs_ref}[n], cls) else super().member_named(n)\n'
                mn_short = f'{ro_indent}    return m if isinstance(n, str) and isinstance(m := {specs_ref}.get(n), cls) else super().member_named(n)\n'
                mn_one_r = f'{ro_indent}def member_named(cls, n: object): {mn_short.strip()}\n'
                if len(mn_one_r) <= _MAX_EMITTED_LINE_LEN + 1:
                    target_buf.extend((f'{ro_indent}@classmethod\n', mn_one_r))
                else:
                    target_buf.extend((
                        f'{ro_indent}@classmethod\n',
                        f'{ro_indent}def member_named(cls, n: object):\n',
                        *(
                            (mn_short,)
                            if len(mn_short) <= _MAX_EMITTED_LINE_LEN + 1
                            else (
                                f'{ro_indent}    m = {specs_ref}.get(n) if isinstance(n, str) else None\n',
                                f'{ro_indent}    return m if isinstance(m, cls) else super().member_named(n)\n',
                            )
                        ),
                    ))
            else:
                mn_line = f'{ro_indent}    return next((m for k, m in {specs_ref} if isinstance(m, cls) and k == n), None) or super().member_named(n)\n'
                mn_one_r = f'{ro_indent}def member_named(cls, n: object): {mn_line.strip()}\n'
                if len(mn_one_r) <= _MAX_EMITTED_LINE_LEN + 1:
                    target_buf.extend((f'{ro_indent}@classmethod\n', mn_one_r))
                else:
                    target_buf.extend((
                        f'{ro_indent}@classmethod\n',
                        f'{ro_indent}def member_named(cls, n: object):\n',
                        *(
                            (mn_line,)
                            if len(mn_line) <= _MAX_EMITTED_LINE_LEN + 1
                            else (
                                f'{ro_indent}    m = next((s for k, s in {specs_ref} if isinstance(s, cls) and k == n), None)\n',
                                f'{ro_indent}    return m if m is not None else super().member_named(n)\n',
                            )
                        ),
                    ))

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
    emit_dual_before_root = bool(
        dual_class_lines
        and df_root is not None
        and df_root.file_path == base.file_path
        and df_root.node.lineno < base.node.lineno
    )
    base_dual_lines: tuple[str, ...] = () if emit_dual_before_root else dual_class_lines
    if emit_dual_before_root and df_root is not None:
        r_start, _ = _class_line_bounds(df_root.node)
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=df_root.file_path,
            start_line=r_start,
            end_line=r_start,
            replacement_lines=(*dual_class_lines, f'{base_src_lines[r_start - 1]}\n'),
            rationale=use_rationale,
        ))

    tail_add = tuple((*added_fields, *added_methods))
    if plan.detach_header_edit is not None:
        dh_s, dh_e, dh_line = plan.detach_header_edit
        wrapped_dh = _wrap_call_line(base_indent, dh_line)
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=base.file_path,
            start_line=dh_s,
            end_line=dh_e,
            replacement_lines=(*base_dual_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), *wrapped_dh),
            rationale=use_rationale,
        ))
    elif plan.needs_dataclass_decorator or base_dual_lines:
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=base.file_path,
            start_line=base_start,
            end_line=base_start,
            replacement_lines=(*base_dual_lines, *((plan.dc_decorator_line,) if plan.needs_dataclass_decorator else ()), f'{base_src_lines[base_start - 1]}\n'),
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

    for sc in plan.surviving_noop_init_classes:
        sc_parsed = parsed_by_path[sc.file_path]
        sc_src_lines = sc_parsed.source.splitlines()
        sc_body_indent = ' ' * sc.node.col_offset + '    '
        st0 = sc.node.body[0]
        if isinstance(st0, ast.Expr) and isinstance(st0.value, ast.Constant) and isinstance(st0.value.value, str):
            ins_ln = st0.end_lineno or st0.lineno
        else:
            ins_ln = st0.lineno - 1
        edits.append(SourceSpanEdit.from_replacement_lines(
            file_path=sc.file_path,
            start_line=ins_ln,
            end_line=ins_ln,
            replacement_lines=(f'{sc_src_lines[ins_ln - 1]}\n', f'{sc_body_indent}def __init__(self) -> None: pass\n'),
            rationale=use_rationale,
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
    if plan.needs_replace_import and 'replace' not in base_bindings.all_bound:
        dc_imp_names.append('replace')
    if dc_imp_names:
        base_add_imps.append(f"from dataclasses import {', '.join(dc_imp_names)}")
    if plan.needs_classvar_import and (df_root is None or df_root.symbol == base.symbol or plan.detach_header_edit is not None) and 'ClassVar' not in base_bindings.all_bound:
        base_add_imps.append('from typing import ClassVar')
    if base_add_imps:
        edits.extend(_merge_or_append_import_lines_edits(
            base.file_path, base_parsed.source, base_parsed.syntax_index.module, base_bindings.import_nodes,
            tuple(dict.fromkeys(base_add_imps)), frozenset(base_skip_imp_lines), use_rationale,
        ))

    # 3. Consumer rewrites & import/export pruning (plus per-file table extra imports)
    generated_edits_count = len(edits)
    all_leaf_names = frozenset(c.leaf.cls_obj.facts.simple_name for c in plan.cells)
    touched_consumer_files = (
        set(plan.ref_scan.edits_by_file)
        | set(plan.module_type_ann_edits)
        | set(plan.ref_scan.needs_table_import_files)
        | set(plan.ref_scan.needs_base_import_files)
        | set(placement_by_file)
    )
    for fp in sorted(touched_consumer_files):
        pm = parsed_by_path[fp]
        skip_lns = set(leaf_lines_by_file.get(fp, ()))
        if fp == base.file_path:
            skip_lns.update(in_base_ref_lines)
        combined = list(plan.ref_scan.edits_by_file.get(fp, ())) + list(plan.module_type_ann_edits.get(fp, ()))
        if combined:
            for c_ed in _coalesce_line_span_edits(fp, pm.source, combined, frozenset(skip_lns), use_rationale):
                if isinstance(c_ed, SourceSpanEdit) and any(len(l.rstrip('\n')) > 180 for l in c_ed.replacement_lines):
                    wrapped_c = tuple(
                        wl
                        for l in c_ed.replacement_lines
                        for wl in (_wrap_call_line('', l) if len(l.rstrip('\n')) > 180 else (l,))
                    )
                    edits.append(SourceSpanEdit.from_replacement_lines(
                        file_path=c_ed.file_path,
                        start_line=c_ed.start_line,
                        end_line=c_ed.end_line,
                        replacement_lines=wrapped_c,
                        rationale=c_ed.rationale,
                    ))
                else:
                    edits.append(c_ed)
        if fp != plan.table_file_path or len(placements) > 1:
            pruned_eds, pruned_lns = _prune_dropped_import_edits(fp, pm.source, pm.syntax_index.module, all_leaf_names, use_rationale)
            for p_ed in pruned_eds:
                if any(len(l.rstrip('\n')) > _MAX_EMITTED_LINE_LEN for l in p_ed.replacement_lines):
                    wrapped_p: list[str] = []
                    for l in p_ed.replacement_lines:
                        raw_l = l.rstrip('\n')
                        if len(raw_l) > _MAX_EMITTED_LINE_LEN and _is_unparenthesized_from_import(raw_l.lstrip()):
                            ind_l = raw_l[: len(raw_l) - len(raw_l.lstrip(' '))]
                            mod_part, names_part = raw_l.lstrip().split(' import ', 1)
                            wrapped_p.extend(_wrap_call_line(ind_l, f'{ind_l}{mod_part} import ({names_part})\n'))
                        else:
                            wrapped_p.extend(_wrap_call_line('', l))
                    edits.append(SourceSpanEdit.from_replacement_lines(
                        file_path=p_ed.file_path, start_line=p_ed.start_line, end_line=p_ed.end_line,
                        replacement_lines=tuple(wrapped_p), rationale=p_ed.rationale,
                    ))
                else:
                    edits.append(p_ed)
            skip_lns.update(pruned_lns)
        for all_ed in cast(list[SourceSpanEdit], _prune_all_exports_edits(fp, pm.syntax_index.module, all_leaf_names, use_rationale)):
            if any(len(l.rstrip('\n')) > _MAX_EMITTED_LINE_LEN for l in all_ed.replacement_lines):
                wrapped_a = tuple(wl for l in all_ed.replacement_lines for wl in _wrap_call_line('', l))
                edits.append(SourceSpanEdit.from_replacement_lines(
                    file_path=all_ed.file_path, start_line=all_ed.start_line, end_line=all_ed.end_line,
                    replacement_lines=wrapped_a, rationale=all_ed.rationale,
                ))
            else:
                edits.append(all_ed)
        need_t = fp in plan.ref_scan.needs_table_import_files
        need_b = fp in plan.ref_scan.needs_base_import_files
        pl_extra = placement_by_file[fp].extra_imports if fp in placement_by_file else ()
        if need_t or need_b or pl_extra:
            cb = _bindings_for_parsed_module(pm, pm.module_name, fp)
            cb.collect_module(pm.syntax_index.module)
            add_imps = [
                line for line in (
                    *plan.table_mode.extra_imports_for_consumer(base_parsed.module_name, plan.table_parsed.module_name, need_table=need_t, need_base=need_b),
                    *pl_extra,
                )
                if line.rsplit(' import ', 1)[-1].strip() not in cb.all_bound
            ]
            if add_imps:
                edits.extend(_merge_or_append_import_lines_edits(fp, pm.source, pm.syntax_index.module, cb.import_nodes, tuple(dict.fromkeys(add_imps)), frozenset(skip_lns), use_rationale))

    # 4. Hard gates: zero laundering, strictly negative net LOC & net chars, and 0 >200c generated lines
    _wrap_overlong_generated_edits(edits, len(edits))
    phys_edits = cast(Sequence[PhysicalSourceEdit], edits)
    _assert_line_lengths(phys_edits[:generated_edits_count])
    _check_zero_laundering_and_compression(
        snapshot.sources_by_file_path,
        phys_edits,
        base.qualname,
        len(plan.cells) + len(plan.deleted_intermediate_spans),
    )
    return tuple(edits)


@dataclass(frozen=True, kw_only=True)
class FactorCartesianFamilyOperation(SubclassTargetedDynamicLoweringOperation):
    """Factor a Cartesian M x N family (orthogonal MI axes or 2D functional-dependency data axes) into M + N owners with zero shims."""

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
    'CartesianCooperativeMethodSpec',
    'CartesianCooperativeStepEdit',
    'CartesianDataAxisSpec',
    'CartesianFactorCandidate',
    'CartesianFamilyPlan',
    'CartesianFileTablePlacement',
    'CartesianMiAxisSpec',
    'CartesianPerAxisTemplateAttr',
    'CartesianTemplateAttr',
    'FactorCartesianFamilyOperation',
    '_extract_cartesian_leaf_parts',
    '_is_cooperative_noop_init',
    '_is_foldable_hollow_intermediate_ast',
    'factor_cartesian_family_operation',
    'is_cartesian_axis_mixin_ast',
    'plan_cartesian_family_factor',
    'render_cartesian_family_edits',
    'screen_data_axis_product_attrs',
)
