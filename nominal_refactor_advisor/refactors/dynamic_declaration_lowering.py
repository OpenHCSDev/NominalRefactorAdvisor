"""Unified declaration lowering for dynamic class factories (`declare_*`, `@register_*`, `make_dataclass`, `new_class`, 3-arg `type()`)."""

from __future__ import annotations

import ast
from pathlib import Path
import builtins
import copy
import difflib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar

from nominal_refactor_advisor.ast_tools import ParsedModule, rewrite_ast
from nominal_refactor_advisor.class_symbols import (
    _factory_callee_name,
    _synthetic_dynamic_class_defs,
)
from nominal_refactor_advisor.codemod_paths import SourcePathCandidateSet, SourcePathResolutionAuthority
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation, SourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot, NominalEditBatch
from nominal_refactor_advisor.codemod_selection_context import CodemodSelectorContext
from nominal_refactor_advisor.codemod_selector_models import SourceRewriteTarget
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceInsertion,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.registration_facets import _string_constant
from nominal_refactor_advisor.scan_cache import ScanCache
from nominal_refactor_advisor.semantic_match import as_ast, is_load_context, name_id

_FACTORY_IMPORT_NAMES: frozenset[str] = frozenset({
    'declare_member',
    'declare_members',
    'declare_record',
    'declare_records',
    'declare_dataclass_member',
    'declare_dataclass_members',
    'register_member',
    'register_dataclass_member',
    'register_record',
    'make_dataclass',
    'new_class',
})

_HELPER_IMPORT_LINES: tuple[tuple[str, str], ...] = (
    ('dataclass', 'from dataclasses import dataclass\n'),
    ('ClassVar', 'from typing import ClassVar\n'),
    ('abstractmethod', 'from abc import abstractmethod\n'),
    ('cached_property', 'from functools import cached_property\n'),
    ('Self', 'from typing import Self\n'),
)

_DOC_KEYWORD_NAMES: frozenset[str] = frozenset({'_doc', 'doc'})


def _as_any_func(node: ast.stmt) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    fn = as_ast(node, ast.FunctionDef)
    return fn if fn else as_ast(node, ast.AsyncFunctionDef)


def _statement_bound_names(st: ast.stmt) -> set[str]:
    bound: set[str] = set()
    if (imp := as_ast(st, ast.Import)):
        for alias in imp.names:
            bound.add(alias.asname or alias.name.split('.', 1)[0])
    elif (imp_f := as_ast(st, ast.ImportFrom)):
        for alias in imp_f.names:
            if alias.name != '*':
                bound.add(alias.asname or alias.name)
    elif (cls_n := as_ast(st, ast.ClassDef)):
        bound.add(cls_n.name)
    elif (fn_n := _as_any_func(st)):
        bound.add(fn_n.name)
    elif (asgn := as_ast(st, ast.Assign)):
        for tgt in asgn.targets:
            for sub in ast.walk(tgt):
                if (nm := name_id(sub)):
                    bound.add(nm)
    elif (ann := as_ast(st, ast.AnnAssign)):
        if (nm := name_id(ann.target)):
            bound.add(nm)
    for syn in _synthetic_dynamic_class_defs(st):
        bound.add(syn.name)
    return bound


def _top_level_bound_names(tree: ast.Module) -> set[str]:
    bound: set[str] = set()
    for st in tree.body:
        bound.update(_statement_bound_names(st))
    return bound


def _module_has_future_annotations(tree: ast.Module) -> bool:
    for st in tree.body:
        if (imp_f := as_ast(st, ast.ImportFrom)) and imp_f.module == '__future__':
            if any(alias.name == 'annotations' for alias in imp_f.names):
                return True
    return False


def _unbound_load_name(node: ast.AST, bound_above: frozenset[str]) -> str | None:
    if (nm_node := as_ast(node, ast.Name)) is None or not is_load_context(nm_node.ctx):
        return None
    return None if nm_node.id in bound_above else nm_node.id


def _expr_has_unbound_load(expr: ast.expr, bound_above: frozenset[str]) -> bool:
    return any(_unbound_load_name(sub, bound_above) is not None for sub in ast.walk(expr))


def _quote_unbound_names_in_expr(expr: ast.expr, bound_above: frozenset[str]) -> ast.expr:
    rewritten = rewrite_ast(
        expr,
        lambda n: ast.copy_location(ast.Constant(value=nm), n) if (nm := _unbound_load_name(n, bound_above)) is not None else None,
        preorder=True,
    )
    return as_ast(rewritten, ast.expr) or expr


def _quote_forward_ref_annotations(stmt: ast.stmt, bound_above: frozenset[str]) -> ast.stmt:
    if (ann_st := as_ast(stmt, ast.AnnAssign)):
        if not _expr_has_unbound_load(ann_st.annotation, bound_above):
            return stmt
        cloned = copy.deepcopy(ann_st)
        cloned.annotation = _quote_unbound_names_in_expr(cloned.annotation, bound_above)
        return cloned
    if (fn_st := _as_any_func(stmt)):
        all_args = [
            *fn_st.args.posonlyargs,
            *fn_st.args.args,
            *fn_st.args.kwonlyargs,
            *([fn_st.args.vararg] if fn_st.args.vararg else []),
            *([fn_st.args.kwarg] if fn_st.args.kwarg else []),
        ]
        ann_exprs = [a.annotation for a in all_args if a.annotation] + ([fn_st.returns] if fn_st.returns else [])
        if not any(_expr_has_unbound_load(ae, bound_above) for ae in ann_exprs):
            return stmt
        cloned_fn = copy.deepcopy(fn_st)
        for arg in (
            *cloned_fn.args.posonlyargs,
            *cloned_fn.args.args,
            *cloned_fn.args.kwonlyargs,
            *([cloned_fn.args.vararg] if cloned_fn.args.vararg else []),
            *([cloned_fn.args.kwarg] if cloned_fn.args.kwarg else []),
        ):
            if arg.annotation and _expr_has_unbound_load(arg.annotation, bound_above):
                arg.annotation = _quote_unbound_names_in_expr(arg.annotation, bound_above)
        if cloned_fn.returns and _expr_has_unbound_load(cloned_fn.returns, bound_above):
            cloned_fn.returns = _quote_unbound_names_in_expr(cloned_fn.returns, bound_above)
        return cloned_fn
    return stmt


def _stmt_call(stmt: ast.stmt) -> ast.Call | None:
    if (asgn := as_ast(stmt, ast.Assign)):
        return as_ast(asgn.value, ast.Call)
    if (ann := as_ast(stmt, ast.AnnAssign)) and ann.value:
        return as_ast(ann.value, ast.Call)
    if (expr_s := as_ast(stmt, ast.Expr)):
        return as_ast(expr_s.value, ast.Call)
    return None


def _extract_doc_literal(stmt: ast.stmt, cls_name: str) -> str:
    call = _stmt_call(stmt)
    if not call:
        return ''
    for kw in call.keywords:
        if kw.arg in _DOC_KEYWORD_NAMES:
            if (doc_s := _string_constant(kw.value)):
                return doc_s
    for arg in call.args:
        d_node = as_ast(arg, ast.Dict)
        if not d_node:
            continue
        for k_n, v_n in zip(d_node.keys, d_node.values):
            if not k_n or _string_constant(k_n) != cls_name:
                continue
            tup = as_ast(v_n, ast.Tuple)
            inner_d: ast.expr = tup.elts[1] if (tup and len(tup.elts) == 2) else v_n
            spec_d = as_ast(inner_d, ast.Dict)
            if not spec_d:
                continue
            for sk, sv in zip(spec_d.keys, spec_d.values):
                if sk and _string_constant(sk) in _DOC_KEYWORD_NAMES:
                    if (doc_s := _string_constant(sv)):
                        return doc_s
    return ''


def _render_decorated_register_method(
    orig_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    synth_fn: ast.FunctionDef | ast.AsyncFunctionDef,
    src_lines: Sequence[str],
) -> list[str]:
    out: list[str] = [f'    @{ast.unparse(dec)}\n' for dec in synth_fn.decorator_list]
    def_line_idx = orig_fn.lineno - 1
    end_line_idx = orig_fn.end_lineno or orig_fn.lineno
    raw_fn_lines = list(src_lines[def_line_idx:end_line_idx])
    if not raw_fn_lines:
        return [*out, *(f'    {ln}\n' for ln in ast.unparse(synth_fn).splitlines())]
    first_ln = raw_fn_lines[0]
    prefix = 'async def ' if as_ast(orig_fn, ast.AsyncFunctionDef) else 'def '
    stripped = first_ln.lstrip()
    head_match = f'{prefix}{orig_fn.name}('
    if stripped.startswith(head_match):
        lead_ws = first_ln[: len(first_ln) - len(stripped)]
        raw_fn_lines[0] = f'{lead_ws}{prefix}{synth_fn.name}({stripped[len(head_match):]}'
    for rln in raw_fn_lines:
        clean = rln if rln.endswith('\n') else f'{rln}\n'
        out.append(f'    {clean}' if clean.strip() else '\n')
    return out


_COMPOUND_STMT_PREFIXES = ('if ', 'for ', 'while ', 'with ', 'try:', 'match ', 'def ', 'async ', 'class ', '@')


def _compact_one_line_method_lines(unp_lines: list[str]) -> list[str] | None:
    if len(unp_lines) < 2 or not unp_lines[-2].endswith(':'):
        return None
    if not unp_lines[-2].lstrip().startswith(('def ', 'async def ')):
        return None
    if any(not dl.startswith('@') for dl in unp_lines[:-2]):
        return None
    body_one = unp_lines[-1].lstrip()
    if body_one.startswith(_COMPOUND_STMT_PREFIXES):
        return None
    one_liner = f'    {unp_lines[-2]} {body_one}'
    if len(one_liner) > 118:
        return None
    return [*(f'    {dl}\n' for dl in unp_lines[:-2]), f'{one_liner}\n']


def _render_synthetic_class_lines(
    syn: ast.ClassDef,
    orig_stmt: ast.stmt,
    src_lines: Sequence[str],
    *,
    bound_above: frozenset[str] | None = None,
) -> tuple[list[str], set[str]]:
    needed_helpers: set[str] = set()
    lines: list[str] = []
    for dec in syn.decorator_list:
        dec_s = ast.unparse(dec)
        if dec_s == 'dataclass' or dec_s.startswith('dataclass('):
            needed_helpers.add('dataclass')
        lines.append(f'@{dec_s}\n')
    header_parts = [ast.unparse(b) for b in syn.bases] + [f'{kw.arg}={ast.unparse(kw.value)}' for kw in syn.keywords if kw.arg]
    if header_parts:
        joined = ', '.join(header_parts)
        header = f'class {syn.name}({joined}):\n'
        if len(header) > 119 and len(header_parts) > 1:
            lines.append(f'class {syn.name}(\n')
            for hp in header_parts:
                lines.append(f'    {hp},\n')
            lines.append('):\n')
        else:
            lines.append(header)
    else:
        lines.append(f'class {syn.name}:\n')

    doc_str = _extract_doc_literal(orig_stmt, syn.name)
    body_lines: list[str] = []
    if doc_str and '\n' not in doc_str:
        body_lines.append(f'    {doc_str!r}\n')

    orig_reg_fn = _as_any_func(orig_stmt)
    for b_st in syn.body:
        if as_ast(b_st, ast.Pass):
            continue
        s_fn = _as_any_func(b_st)
        if orig_reg_fn and s_fn:
            if s_fn.args is orig_reg_fn.args:
                for dec in s_fn.decorator_list:
                    ds = ast.unparse(dec)
                    if ds in ('abstractmethod', 'cached_property'):
                        needed_helpers.add(ds)
                if any((nm := as_ast(sub, ast.Name)) and nm.id == 'Self' for sub in ast.walk(s_fn)):
                    needed_helpers.add('Self')
                body_lines.extend(_render_decorated_register_method(orig_reg_fn, s_fn, src_lines))
                continue
        render_st = _quote_forward_ref_annotations(b_st, bound_above) if bound_above is not None else b_st
        unp = ast.unparse(render_st)
        if 'ClassVar[' in unp:
            needed_helpers.add('ClassVar')
        if '@abstractmethod' in unp:
            needed_helpers.add('abstractmethod')
        if '@cached_property' in unp:
            needed_helpers.add('cached_property')
        if any((nm := as_ast(sub, ast.Name)) and nm.id == 'Self' for sub in ast.walk(render_st)):
            needed_helpers.add('Self')
        unp_lines = unp.splitlines()
        if (compact_lines := _compact_one_line_method_lines(unp_lines)) is not None:
            body_lines.extend(compact_lines)
            continue
        for uln in unp_lines:
            body_lines.append(f'    {uln}\n')
    if not body_lines:
        body_lines.append('    pass\n')
    lines.extend(body_lines)
    return (lines, needed_helpers)


def _find_multi_factory_dict_idx(call: ast.Call) -> int:
    if len(call.args) >= 3 and as_ast(call.args[2], ast.Dict):
        return 2
    callee = _factory_callee_name(call.func) or ''
    has_rec_dict = 'record' in callee and len(call.args) >= 2
    if has_rec_dict and as_ast(call.args[1], ast.Dict):
        return 1
    return -1


def _slice_multi_factory_statement(
    stmt: ast.stmt,
    kept_names: frozenset[str],
) -> list[str]:
    call = _stmt_call(stmt)
    if not call:
        return [f'{ast.unparse(stmt)}\n']
    dict_idx = _find_multi_factory_dict_idx(call)
    if dict_idx < 0:
        return [f'{ast.unparse(stmt)}\n']
    orig_dict = as_ast(call.args[dict_idx], ast.Dict)
    if not orig_dict:
        return [f'{ast.unparse(stmt)}\n']
    new_keys: list[ast.expr | None] = []
    new_vals: list[ast.expr] = []
    kept_order: list[str] = []
    for k_n, v_n in zip(orig_dict.keys, orig_dict.values):
        k_str = _string_constant(k_n) if k_n else ''
        if k_str in kept_names:
            new_keys.append(k_n)
            new_vals.append(v_n)
            kept_order.append(k_str)
    new_args = list(call.args)
    new_args[dict_idx] = ast.Dict(keys=new_keys, values=new_vals)
    new_call = ast.Call(func=call.func, args=new_args, keywords=list(call.keywords))
    if as_ast(stmt, ast.Assign):
        lhs = f'{kept_order[0]},' if len(kept_order) == 1 else ', '.join(kept_order)
        return [f'{lhs} = {ast.unparse(new_call)}\n']
    return [f'{ast.unparse(new_call)}\n']


def prune_unused_factory_imports(source: str, file_path: str) -> str:
    try:
        tree = ast.parse(source, filename=file_path)
    except SyntaxError:
        return source
    used_names: set[str] = set()
    for st in tree.body:
        if as_ast(st, ast.Import) or as_ast(st, ast.ImportFrom):
            continue
        for n in ast.walk(st):
            if (nm := name_id(n)) and nm in _FACTORY_IMPORT_NAMES:
                used_names.add(nm)
            elif (cs := _string_constant(n)) and cs in _FACTORY_IMPORT_NAMES:
                used_names.add(cs)
    lines = source.splitlines(keepends=True)
    replacements: list[tuple[int, int, list[str]]] = []
    for st in tree.body:
        imp = as_ast(st, ast.ImportFrom)
        if not imp or not imp.module:
            continue
        bound_here = [a.asname or a.name for a in imp.names]
        if not any(bn in _FACTORY_IMPORT_NAMES and bn not in used_names for bn in bound_here):
            continue
        kept_aliases = [a for a in imp.names if (a.asname or a.name) not in _FACTORY_IMPORT_NAMES or (a.asname or a.name) in used_names]
        end_ln = imp.end_lineno or imp.lineno
        if not kept_aliases:
            replacements.append((imp.lineno, end_ln, []))
        else:
            rendered = ', '.join(f'{a.name} as {a.asname}' if a.asname else a.name for a in kept_aliases)
            dots = '.' * imp.level
            replacements.append((imp.lineno, end_ln, [f'from {dots}{imp.module} import {rendered}\n']))
    if not replacements:
        return source
    for s_ln, e_ln, rep in reversed(replacements):
        lines[s_ln - 1 : e_ln] = rep
    return ''.join(lines)


def _statement_start_line(stmt: ast.stmt) -> int:
    fn_node = _as_any_func(stmt)
    if fn_node and fn_node.decorator_list:
        return min(stmt.lineno, *(d.lineno for d in fn_node.decorator_list))
    return stmt.lineno


def _lower_dynamic_classes_with_spans(
    source: str,
    file_path: str,
    target_names: frozenset[str] = frozenset(),
    *,
    lower_all: bool = False,
    prune_imports: bool = True,
) -> tuple[str, tuple[str, ...], tuple[tuple[int, int, tuple[str, ...]], ...]]:
    """Lower dynamic class factory statements in `source` into canonical `class` syntax, tracking restorable spans."""
    tree = ast.parse(source, filename=file_path)
    src_lines = source.splitlines(keepends=True)
    bound = _top_level_bound_names(tree)
    needed_helpers: set[str] = set()
    lowered_names: list[str] = []
    span_rewrites: list[tuple[int, int, list[str], tuple[str, ...] | None]] = []

    has_future_ann = _module_has_future_annotations(tree)
    live_bound: set[str] = set(dir(builtins)) | {h for h, _ in _HELPER_IMPORT_LINES}

    for stmt in tree.body:
        synths = _synthetic_dynamic_class_defs(stmt)
        if not synths:
            live_bound.update(_statement_bound_names(stmt))
            continue
        selected = list(synths) if lower_all else [s for s in synths if s.name in target_names]
        if not selected:
            live_bound.update(_statement_bound_names(stmt))
            continue
        selected_set = frozenset(s.name for s in selected)
        kept_set = frozenset(s.name for s in synths if s.name not in selected_set)
        chunk_lines: list[str] = []
        if kept_set:
            chunk_lines.extend(_slice_multi_factory_statement(stmt, kept_set))
            live_bound.update(kept_set)
        for syn in selected:
            c_lines, c_helpers = _render_synthetic_class_lines(
                syn,
                stmt,
                src_lines,
                bound_above=None if has_future_ann else frozenset(live_bound),
            )
            chunk_lines.extend(c_lines)
            needed_helpers.update(c_helpers)
            lowered_names.append(syn.name)
            live_bound.add(syn.name)
        live_bound.update(_statement_bound_names(stmt))
        s_ln = _statement_start_line(stmt)
        e_ln = stmt.end_lineno or stmt.lineno
        orig_stmt_lines = None if kept_set else tuple(src_lines[s_ln - 1 : e_ln])
        span_rewrites.append((s_ln, e_ln, chunk_lines, orig_stmt_lines))

    if not lowered_names:
        return (source, (), ())

    extra_imps = [imp_line for h_name, imp_line in _HELPER_IMPORT_LINES if h_name in needed_helpers and h_name not in bound]
    insert_idx = 0
    if extra_imps:
        for st in tree.body:
            if as_ast(st, ast.Expr) and insert_idx == 0:
                insert_idx = st.end_lineno or st.lineno
            elif (imp_f := as_ast(st, ast.ImportFrom)) and imp_f.module == '__future__':
                insert_idx = imp_f.end_lineno or imp_f.lineno
            else:
                break

    out_lines: list[str] = []
    restorable_spans: list[tuple[int, int, tuple[str, ...]]] = []
    cursor = 0
    inserted_imps = not extra_imps

    def _emit_unchanged_until(limit_idx: int) -> None:
        nonlocal cursor, inserted_imps
        if not inserted_imps and insert_idx <= limit_idx:
            out_lines.extend(src_lines[cursor:insert_idx])
            out_lines.extend(extra_imps)
            inserted_imps = True
            cursor = insert_idx
        out_lines.extend(src_lines[cursor:limit_idx])
        cursor = limit_idx

    for s_ln, e_ln, rep, orig_stmt_lines in span_rewrites:
        _emit_unchanged_until(s_ln - 1)
        low_s = len(out_lines)
        out_lines.extend(rep)
        low_e = len(out_lines)
        if orig_stmt_lines is not None and low_s < low_e:
            restorable_spans.append((low_s, low_e, orig_stmt_lines))
        cursor = e_ln
    _emit_unchanged_until(len(src_lines))
    if not inserted_imps:
        out_lines.extend(extra_imps)

    raw_src = ''.join(out_lines)
    if prune_imports:
        return (prune_unused_factory_imports(raw_src, file_path), tuple(lowered_names), ())
    return (raw_src, tuple(lowered_names), tuple(restorable_spans))


def lower_dynamic_classes_in_source(
    source: str,
    file_path: str,
    target_names: frozenset[str] = frozenset(),
    *,
    lower_all: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Lower dynamic class factory statements in `source` into canonical `class` syntax."""
    lowered_src, lowered_names, _ = _lower_dynamic_classes_with_spans(
        source,
        file_path,
        target_names,
        lower_all=lower_all,
        prune_imports=True,
    )
    return (lowered_src, lowered_names)


def diff_to_nominal_edits(
    file_path: str,
    orig_source: str,
    final_source: str,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    if orig_source == final_source:
        return ()
    orig_lines = orig_source.splitlines(keepends=True)
    final_lines = final_source.splitlines(keepends=True)
    matcher = difflib.SequenceMatcher(a=orig_lines, b=final_lines, autojunk=False)
    edits: list[NominalSourceEdit] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == 'equal':
            continue
        rep = tuple(final_lines[j1:j2])
        if i1 < i2:
            edits.append(SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=i1 + 1,
                end_line=i2,
                replacement_lines=rep,
                rationale=rationale,
            ))
        elif orig_lines and i1 < len(orig_lines):
            edits.append(SourceInsertion(
                file_path=file_path,
                insertion_line=i1 + 1,
                inserted_lines=rep,
                rationale=rationale,
            ))
        elif orig_lines:
            last_ln = len(orig_lines)
            tail = orig_lines[-1] if orig_lines[-1].endswith('\n') else f'{orig_lines[-1]}\n'
            edits.append(SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=last_ln,
                end_line=last_ln,
                replacement_lines=(tail, *rep),
                rationale=rationale,
            ))
    return tuple(edits)


def _resolve_target_for_snapshot(
    snapshot: CodemodSourceSnapshot,
    cand_set: SourcePathCandidateSet,
    parsed_by_path: Mapping[str, object],
    target: SourceRewriteTarget,
) -> tuple[str, str]:
    raw_fp = target.file_path or ''
    qn = target.qualname or ''
    if raw_fp:
        if raw_fp in parsed_by_path:
            return (raw_fp, qn)
        matches = SourcePathResolutionAuthority(requested_path=raw_fp, candidate_set=cand_set).matching_paths()
        return (matches[0] if len(matches) == 1 else raw_fp, qn)
    if target.target_id and target.target_id in snapshot.source_index.target_by_id:
        resolved = snapshot.source_index.target_by_id[target.target_id]
        return (resolved.file_path, resolved.qualname)
    return ('', qn)


def _snapshot_lowering_lookup(
    snapshot: CodemodSourceSnapshot,
) -> tuple[Mapping[str, ParsedModule], SourcePathCandidateSet, Mapping[tuple[str, str], str]]:
    def _build() -> tuple[Mapping[str, ParsedModule], SourcePathCandidateSet, Mapping[tuple[str, str], str]]:
        parsed_map = {m.file_path: m for m in snapshot.parsed_modules}
        cands = SourcePathCandidateSet.from_paths(tuple(parsed_map))
        loc_map = {(decl.file_path, decl.qualname): sym for sym, decl in snapshot.overlap_class_index.classes_by_symbol.items()}
        return (parsed_map, cands, loc_map)

    return snapshot.derived(('_dynamic_lowering_lookup',), _build)


def _collect_dynamic_names_for_family(
    snapshot: CodemodSourceSnapshot,
    root_target: SourceRewriteTarget,
    subclasses: Sequence[SourceRewriteTarget],
    *,
    full_descendant_subtree: bool = True,
) -> dict[str, set[str]]:
    parsed_by_path, cand_set, by_loc = _snapshot_lowering_lookup(snapshot)
    synth_names_by_file: dict[str, frozenset[str]] = {}

    def _synths_in_file(fp: str) -> frozenset[str]:
        if fp not in synth_names_by_file:
            if fp not in parsed_by_path:
                synth_names_by_file[fp] = frozenset()
            else:
                pm = parsed_by_path[fp]
                synth_names_by_file[fp] = frozenset(
                    syn.name for st in pm.syntax_index.module.body for syn in _synthetic_dynamic_class_defs(st)
                )
        return synth_names_by_file[fp]

    root_key = _resolve_target_for_snapshot(snapshot, cand_set, parsed_by_path, root_target)
    sub_keys = tuple(_resolve_target_for_snapshot(snapshot, cand_set, parsed_by_path, sub_t) for sub_t in subclasses)
    candidates: list[tuple[str, str]] = [root_key, *sub_keys]

    cidx = snapshot.overlap_class_index
    seen_anc_queries: set[str] = set()

    def _add_symbol_and_ancestors(sym: str) -> None:
        if sym in cidx.classes_by_symbol:
            decl = cidx.classes_by_symbol[sym]
            candidates.append((decl.file_path, decl.qualname))
        if sym in seen_anc_queries:
            return
        seen_anc_queries.add(sym)
        for anc_s in cidx.ancestor_symbols(sym):
            if anc_s in cidx.classes_by_symbol:
                ad = cidx.classes_by_symbol[anc_s]
                candidates.append((ad.file_path, ad.qualname))

    if root_key in by_loc:
        root_sym = by_loc[root_key]
        _add_symbol_and_ancestors(root_sym)
        if not sub_keys:
            for desc_s in cidx.descendant_symbols(root_sym):
                if full_descendant_subtree or (
                    (dc := cidx.classes_by_symbol.get(desc_s)) is not None and root_sym in dc.resolved_base_symbols
                ):
                    _add_symbol_and_ancestors(desc_s)
    for skey in sub_keys:
        if skey in by_loc:
            _add_symbol_and_ancestors(by_loc[skey])

    needed: dict[str, set[str]] = defaultdict(set)
    for fp, qn in candidates:
        top_name = qn.split('.', 1)[0]
        if fp and top_name in _synths_in_file(fp):
            needed[fp].add(top_name)
    return needed


def _edit_outside_overlay(edit: NominalSourceEdit, overlay: Mapping[str, str]) -> bool:
    affected: tuple[str, ...] = tuple(edit.affected_file_paths)
    return not any(p in overlay for p in affected)


@ScanCache.cached
def _lower_dynamic_classes_overlay_cached(
    source: str,
    file_path: str,
    target_names: frozenset[str],
) -> tuple[str, tuple[str, ...], tuple[tuple[int, int, tuple[str, ...]], ...]]:
    return _lower_dynamic_classes_with_spans(
        source,
        file_path,
        target_names,
        prune_imports=False,
    )


def _restore_untouched_lowered_spans(
    orig_source: str,
    overlay_source: str,
    post_virt_source: str,
    file_path: str,
    restorable_spans: Sequence[tuple[int, int, tuple[str, ...]]],
) -> str:
    if not restorable_spans:
        return prune_unused_factory_imports(post_virt_source, file_path)
    overlay_lines = overlay_source.splitlines(keepends=True)
    post_lines = post_virt_source.splitlines(keepends=True)
    opcodes = difflib.SequenceMatcher(a=overlay_lines, b=post_lines, autojunk=False).get_opcodes()
    non_equal = [(ci1, ci2) for tag, ci1, ci2, _cj1, _cj2 in opcodes if tag != 'equal']
    equal_blocks = [(i1, i2, j1) for tag, i1, i2, j1, _j2 in opcodes if tag == 'equal']

    replacements: list[tuple[int, int, tuple[str, ...]]] = []
    for low_s, low_e, orig_stmt_lines in restorable_spans:
        if any(not (ci2 < low_s or ci1 > low_e) for ci1, ci2 in non_equal):
            continue
        for i1, i2, j1 in equal_blocks:
            if i1 <= low_s and low_e <= i2:
                j_s = j1 + (low_s - i1)
                j_e = j1 + (low_e - i1)
                replacements.append((j_s, j_e, orig_stmt_lines))
                break

    if not replacements:
        return prune_unused_factory_imports(post_virt_source, file_path)

    # Never restore a dynamic base/type back to a factory call if a surviving explicit `class` in `post_virt_source`
    # still inherits from it or references it in class bases / type annotations (prevents mypy [valid-type]/[misc]).
    protected_type_names: set[str] = set()
    try:
        post_tree = ast.parse(post_virt_source, filename=file_path)
    except SyntaxError:
        post_tree = None
    if post_tree is not None:
        import re as _re_ident
        _ident_tok = _re_ident.compile(r'[A-Za-z_][A-Za-z0-9_]*')

        def _collect_ann_type_names(ann_node: ast.AST | None, out: set[str]) -> None:
            if ann_node is None:
                return
            for sub in ast.walk(ann_node):
                if isinstance(sub, ast.Name):
                    out.add(sub.id)
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    out.update(_ident_tok.findall(sub.value))

        def _collect_stmt_protected_types(stmt: ast.AST, out: set[str]) -> None:
            for node in ast.walk(stmt):
                if isinstance(node, ast.ClassDef):
                    for b in node.bases:
                        _collect_ann_type_names(b, out)
                    for kw in node.keywords:
                        _collect_ann_type_names(kw.value, out)
                elif isinstance(node, ast.AnnAssign):
                    _collect_ann_type_names(node.annotation, out)
                elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    for arg in (*node.args.posonlyargs, *node.args.args, *node.args.kwonlyargs):
                        _collect_ann_type_names(arg.annotation, out)
                    if node.args.vararg is not None:
                        _collect_ann_type_names(node.args.vararg.annotation, out)
                    if node.args.kwarg is not None:
                        _collect_ann_type_names(node.args.kwarg.annotation, out)
                    _collect_ann_type_names(node.returns, out)
                elif hasattr(ast, 'TypeAlias') and isinstance(node, ast.TypeAlias):
                    _collect_ann_type_names(node.value, out)
                elif (
                    isinstance(node, ast.Call)
                    and len(node.args) >= 1
                    and (
                        (isinstance(node.func, ast.Name) and node.func.id == 'cast')
                        or (isinstance(node.func, ast.Attribute) and node.func.attr == 'cast')
                    )
                ):
                    _collect_ann_type_names(node.args[0], out)

        repl_syn_names: list[tuple[tuple[int, int, tuple[str, ...]], set[str]]] = []
        for repl_item in replacements:
            orig_chunk = ''.join(repl_item[2])
            try:
                orig_tree = ast.parse(orig_chunk)
                syn_names = {syn.name for ost in orig_tree.body for syn in _synthetic_dynamic_class_defs(ost)}
            except SyntaxError:
                syn_names = set()
            repl_syn_names.append((repl_item, syn_names))

        while repl_syn_names:
            restored_line_ranges = [(item[0] + 1, item[1]) for item, _ in repl_syn_names]
            protected_type_names.clear()
            for st in post_tree.body:
                if not any(rs <= st.lineno <= re_ln for rs, re_ln in restored_line_ranges):
                    _collect_stmt_protected_types(st, protected_type_names)
            next_repls = [(item, s_names) for item, s_names in repl_syn_names if not (s_names & protected_type_names)]
            if len(next_repls) == len(repl_syn_names):
                break
            repl_syn_names = next_repls

        replacements = [item for item, _ in repl_syn_names]
        if not replacements:
            return prune_unused_factory_imports(post_virt_source, file_path)

    cand_lines = list(post_lines)
    for j_s, j_e, orig_stmt_lines in sorted(replacements, reverse=True):
        cand_lines[j_s:j_e] = list(orig_stmt_lines)
    cand_src = ''.join(cand_lines)

    # Also prune any helper imports added strictly by lowering if no longer referenced
    helper_lines_added = {imp_line for _h, imp_line in _HELPER_IMPORT_LINES if imp_line not in orig_source}
    if helper_lines_added:
        try:
            cand_tree = ast.parse(cand_src, filename=file_path)
            used_names: set[str] = set()
            for node in ast.walk(cand_tree):
                if (nm := as_ast(node, ast.Name)):
                    used_names.add(nm.id)
            drop_helper_lines = {
                imp_line
                for h_name, imp_line in _HELPER_IMPORT_LINES
                if imp_line in helper_lines_added and h_name not in used_names
            }
            if drop_helper_lines:
                cand_src = ''.join(ln for ln in cand_src.splitlines(keepends=True) if ln not in drop_helper_lines)
        except SyntaxError:
            return prune_unused_factory_imports(post_virt_source, file_path)

    cleaned = prune_unused_factory_imports(cand_src, file_path)
    try:
        ast.parse(cleaned, filename=file_path)
    except SyntaxError:
        return prune_unused_factory_imports(post_virt_source, file_path)
    return cleaned


def lower_dynamic_targets_overlay(
    snapshot: CodemodSourceSnapshot,
    root_target: SourceRewriteTarget,
    subclasses: Sequence[SourceRewriteTarget],
    *,
    full_descendant_subtree: bool = True,
) -> tuple[CodemodSourceSnapshot, dict[str, str], dict[str, tuple[tuple[int, int, tuple[str, ...]], ...]]]:
    needed = _collect_dynamic_names_for_family(
        snapshot,
        root_target,
        subclasses,
        full_descendant_subtree=full_descendant_subtree,
    )
    if not needed:
        return (snapshot, {}, {})
    overlay: dict[str, str] = {}
    spans_by_path: dict[str, tuple[tuple[int, int, tuple[str, ...]], ...]] = {}
    for fp, names in sorted(needed.items()):
        lowered_src, changed, spans = _lower_dynamic_classes_overlay_cached(
            snapshot.sources_by_file_path[fp],
            fp,
            frozenset(names),
        )
        if changed:
            overlay[fp] = lowered_src
            spans_by_path[fp] = spans
    if not overlay:
        return (snapshot, {}, {})
    _ = snapshot.overlap_class_index
    return (snapshot.with_virtual_sources(overlay), overlay, spans_by_path)


def _outside_edit_net_loc(
    snapshot: CodemodSourceSnapshot,
    outside_edits: Sequence[NominalSourceEdit],
) -> tuple[int, int]:
    if not outside_edits:
        return (0, 0)
    outside_rewrites = NominalEditBatch(snapshot, tuple(outside_edits)).planned_rewrites
    after_by_path = snapshot.apply_rewrites(outside_rewrites)
    net_loc = 0
    net_chars = 0
    for fp, after_src in after_by_path.items():
        before_src = snapshot.sources_by_file_path.get(fp, '')
        net_loc += len(after_src.splitlines()) - len(before_src.splitlines())
        net_chars += len(after_src) - len(before_src)
    return (net_loc, net_chars)


def _max_allowed_overlay_net_loc(*, full_descendant_subtree: bool, net_chars: int) -> int:
    if full_descendant_subtree:
        return 4
    return 1 if net_chars <= 0 else 0


def run_with_lowered_dynamic_targets(
    snapshot: CodemodSourceSnapshot,
    root_target: SourceRewriteTarget,
    subclasses: Sequence[SourceRewriteTarget],
    plan_and_render: Callable[[CodemodSourceSnapshot], tuple[NominalSourceEdit, ...]],
    *,
    rationale: str,
    full_descendant_subtree: bool = True,
    precomputed: tuple[
        CodemodSourceSnapshot,
        Mapping[str, str],
        Mapping[str, tuple[tuple[int, int, tuple[str, ...]], ...]],
    ]
    | None = None,
) -> tuple[NominalSourceEdit, ...]:
    """Execute `plan_and_render` transparently across both `ClassDef` and dynamic-factory (`declare_*`/`@register_*`) families."""
    lowered_snapshot, overlay, spans_by_path = (
        precomputed
        if precomputed
        else lower_dynamic_targets_overlay(
            snapshot,
            root_target,
            subclasses,
            full_descendant_subtree=full_descendant_subtree,
        )
    )
    if not overlay:
        return plan_and_render(snapshot)

    virtual_edits = plan_and_render(lowered_snapshot)
    rewritten_by_path = lowered_snapshot.apply_rewrites(
        NominalEditBatch(lowered_snapshot, virtual_edits).planned_rewrites
    )

    outside_edits: list[NominalSourceEdit] = [
        ved for ved in virtual_edits if _edit_outside_overlay(ved, overlay)
    ]
    out_edits: list[NominalSourceEdit] = list(outside_edits)
    ext_loc, ext_chars = _outside_edit_net_loc(snapshot, outside_edits)
    real_overlay_net_loc = ext_loc
    real_overlay_net_chars = ext_chars
    for fp in sorted(overlay):
        if fp not in rewritten_by_path:
            continue
        orig_src = snapshot.sources_by_file_path[fp]
        cleaned_final = _restore_untouched_lowered_spans(
            orig_src,
            overlay[fp],
            rewritten_by_path[fp],
            fp,
            spans_by_path.get(fp, ()),
        )
        file_edits = diff_to_nominal_edits(fp, orig_src, cleaned_final, rationale)
        if file_edits:
            real_overlay_net_loc += len(cleaned_final.splitlines()) - len(orig_src.splitlines())
            real_overlay_net_chars += len(cleaned_final) - len(orig_src)
            out_edits.extend(file_edits)
    max_real_net = _max_allowed_overlay_net_loc(
        full_descendant_subtree=full_descendant_subtree,
        net_chars=real_overlay_net_chars,
    )
    if real_overlay_net_loc > max_real_net:
        raise NeedsInput(
            f'Materializing dynamic target(s) while collapsing `{root_target.qualname}` is non-compressing ({real_overlay_net_loc:+d} net LOC).',
            NeededInput.PROOF,
        )
    return tuple(out_edits)

@dataclass(frozen=True, kw_only=True)
class DynamicTargetLoweringOperation(RepositorySourceReprovedOperation):
    """Base operation that transparently lowers dynamic class factory targets in-memory before `source_edits_from_snapshot`."""

    lower_full_descendant_subtree: ClassVar[bool] = False

    def dynamic_base_target(self) -> SourceRewriteTarget | None:
        return self.target

    def dynamic_subclass_targets(self) -> tuple[SourceRewriteTarget, ...]:
        return ()

    def _snapshot_with_uncreated_files(self, context: CodemodSelectorContext) -> CodemodSourceSnapshot:
        snapshot = context.execution_snapshot()
        uncreated = tuple(c for c in self.source_file_creations(context) if c.file_path not in snapshot.sources_by_file_path)
        return snapshot.with_source_file_creations(uncreated) if uncreated else snapshot

    def lowered_snapshot(
        self, snapshot: CodemodSourceSnapshot
    ) -> tuple[
        CodemodSourceSnapshot,
        Mapping[str, str],
        Mapping[str, tuple[tuple[int, int, tuple[str, ...]], ...]],
    ]:
        base_target = self.dynamic_base_target()
        if base_target is None:
            return (snapshot, {}, {})
        sub_targets = self.dynamic_subclass_targets()
        full_sub = type(self).lower_full_descendant_subtree
        return snapshot.retained_operation_derivation(
            (DynamicTargetLoweringOperation, base_target, sub_targets, full_sub),
            lambda: lower_dynamic_targets_overlay(
                snapshot,
                base_target,
                sub_targets,
                full_descendant_subtree=full_sub,
            ),
        )

    def lowered_execution_snapshot(self, context: CodemodSelectorContext) -> CodemodSourceSnapshot:
        return self.lowered_snapshot(self._snapshot_with_uncreated_files(context))[0]

    def source_edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        snapshot = self._snapshot_with_uncreated_files(context)
        base_target = self.dynamic_base_target()
        if base_target is None:
            return snapshot.retained_operation_derivation(
                (self, SourceReprovedOperation.source_edits),
                lambda: self.required_reproof(lambda: self.source_edits_from_snapshot(snapshot)),
            )
        rat = self.rationale_text(f'Collapse `{self.target.qualname or ""}` family.')
        full_sub = type(self).lower_full_descendant_subtree
        return snapshot.retained_operation_derivation(
            (self, SourceReprovedOperation.source_edits),
            lambda: self.required_reproof(
                lambda: run_with_lowered_dynamic_targets(
                    snapshot,
                    base_target,
                    self.dynamic_subclass_targets(),
                    self.source_edits_from_snapshot,
                    rationale=rat,
                    full_descendant_subtree=full_sub,
                    precomputed=self.lowered_snapshot(snapshot),
                )
            ),
        )


def _collect_transitive_dynamic_dependencies(
    snapshot: CodemodSourceSnapshot,
    seed_file_path: str,
    seed_names: frozenset[str],
    *,
    lower_all_in_seed: bool,
) -> dict[str, set[str]]:
    parsed_by_path, _cand_set, by_loc = _snapshot_lowering_lookup(snapshot)
    cidx = snapshot.overlap_class_index

    def _build_synths_index() -> tuple[dict[str, dict[str, ast.ClassDef]], dict[str, tuple[tuple[str, str], ...]], dict[str, str]]:
        s_by_file: dict[str, dict[str, ast.ClassDef]] = {}
        d_by_name: dict[str, list[tuple[str, str]]] = defaultdict(list)
        f_by_mod: dict[str, str] = {}
        for p_fp, pm in parsed_by_path.items():
            f_by_mod[pm.module_name] = p_fp
            smap = {syn.name: syn for st in pm.syntax_index.module.body for syn in _synthetic_dynamic_class_defs(st)}
            if smap:
                s_by_file[p_fp] = smap
                for s_nm in smap:
                    d_by_name[s_nm].append((p_fp, s_nm))
        return (s_by_file, {k: tuple(v) for k, v in d_by_name.items()}, f_by_mod)

    synths_by_file, dyn_by_name, file_by_mod = snapshot.derived(('_dynamic_synths_index',), _build_synths_index)
    if seed_file_path not in synths_by_file:
        return {}
    initial_names = set(synths_by_file[seed_file_path]) if lower_all_in_seed else (set(seed_names) & set(synths_by_file[seed_file_path]))
    if not initial_names:
        return {}
    needed: dict[str, set[str]] = defaultdict(set)
    queue: list[tuple[str, str]] = [(seed_file_path, nm) for nm in sorted(initial_names)]
    seen: set[tuple[str, str]] = set()

    while queue:
        fp, nm = queue.pop()
        if (fp, nm) in seen or nm not in synths_by_file.get(fp, {}):
            continue
        seen.add((fp, nm))
        if not snapshot.read_only_violation_paths((fp,)):
            needed[fp].add(nm)
        if (sym := by_loc.get((fp, nm))) is not None:
            for anc_sym in cidx.ancestor_symbols(sym):
                if (anc_decl := cidx.classes_by_symbol.get(anc_sym)) is not None:
                    afp, aqn = anc_decl.file_path, anc_decl.qualname.split('.', 1)[0]
                    if aqn in synths_by_file.get(afp, {}) and (afp, aqn) not in seen:
                        queue.append((afp, aqn))
        syn_cls = synths_by_file[fp][nm]
        ref_idents: set[str] = set()

        def _collect_ann_idents(expr: ast.expr) -> None:
            for sub in ast.walk(expr):
                if isinstance(sub, ast.Name):
                    ref_idents.add(sub.id)
                elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                    try:
                        p_ann = ast.parse(sub.value, mode='eval').body
                    except SyntaxError:
                        continue
                    for p_sub in ast.walk(p_ann):
                        if isinstance(p_sub, ast.Name):
                            ref_idents.add(p_sub.id)

        for b in syn_cls.bases:
            _collect_ann_idents(b)
        for bst in syn_cls.body:
            if isinstance(bst, ast.AnnAssign):
                _collect_ann_idents(bst.annotation)
            elif isinstance(bst, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for arg in (*bst.args.posonlyargs, *bst.args.args, *bst.args.kwonlyargs):
                    if arg.annotation:
                        _collect_ann_idents(arg.annotation)
                if bst.returns:
                    _collect_ann_idents(bst.returns)
        import_map: dict[str, tuple[str, str]] = {}
        if fp in parsed_by_path:
            for m_st in parsed_by_path[fp].syntax_index.module.body:
                if (imp_st := as_ast(m_st, ast.ImportFrom)) and imp_st.module:
                    imp_fp = file_by_mod.get(imp_st.module)
                    if imp_fp:
                        for alias in imp_st.names:
                            import_map[alias.asname or alias.name] = (imp_fp, alias.name)
        for ident in ref_idents:
            if ident in synths_by_file.get(fp, {}):
                if (fp, ident) not in seen:
                    queue.append((fp, ident))
            elif ident in import_map:
                ifp, inm = import_map[ident]
                if inm in synths_by_file.get(ifp, {}) and (ifp, inm) not in seen:
                    queue.append((ifp, inm))
            elif len(dyn_by_name.get(ident, ())) == 1:
                dfp, dnm = dyn_by_name[ident][0]
                if (dfp, dnm) not in seen and ident in snapshot.sources_by_file_path.get(fp, ''):
                    queue.append((dfp, dnm))
    return dict(needed)


@dataclass(frozen=True, kw_only=True)
class MaterializeDynamicFactoryOperation(RepositorySourceReprovedOperation):
    """Materialize dynamic class factory call(s) (`declare_*`, `@register_*`, `make_dataclass`, `new_class`, 3-arg `type()`) and any upstream dynamic MRO/annotation dependencies root-base-first into real Python `class` declarations (Pattern 183)."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        parsed_by_path, cand_set, _ = _snapshot_lowering_lookup(snapshot)
        file_path, _ = _resolve_target_for_snapshot(snapshot, cand_set, parsed_by_path, self.target)
        if file_path not in snapshot.sources_by_file_path and self.target.file_path:
            abs_cand = str(Path(self.target.file_path).resolve())
            if abs_cand in snapshot.sources_by_file_path:
                file_path = abs_cand
        NeedsInput.fail_if(file_path not in snapshot.sources_by_file_path, f'Unknown source path `{self.target.file_path or file_path}`.', NeededInput.OPERATION)
        sym = (self.target.qualname or '').strip()
        lower_all = not sym or sym == '*'
        seed_names = frozenset() if lower_all else frozenset({sym.split('.', 1)[0]})
        needed_by_file = _collect_transitive_dynamic_dependencies(
            snapshot,
            file_path,
            seed_names,
            lower_all_in_seed=lower_all,
        )
        NeedsInput.fail_if(not needed_by_file, f'No dynamic class factory declaration matching `{sym or "*"}` found in `{file_path}`.', NeededInput.PROOF)
        all_edits: list[NominalSourceEdit] = []
        all_lowered: list[str] = []
        for fp, names in sorted(needed_by_file.items()):
            orig_src = snapshot.sources_by_file_path[fp]
            is_full_seed = lower_all and fp == file_path
            new_src, lowered = lower_dynamic_classes_in_source(
                orig_src,
                fp,
                frozenset() if is_full_seed else frozenset(names),
                lower_all=is_full_seed,
            )
            if lowered:
                all_lowered.extend(lowered)
                use_rat = self.rationale_text(f"Materialize dynamic class factory declaration(s) {', '.join(lowered)} into explicit Python `class` statement(s).")
                all_edits.extend(diff_to_nominal_edits(fp, orig_src, new_src, use_rat))
        NeedsInput.fail_if(not all_lowered, f'No dynamic class factory declaration matching `{sym or "*"}` found in `{file_path}`.', NeededInput.PROOF)
        return tuple(all_edits)


def materialize_dynamic_factory_operation(target_file: str, target_symbol: str = '') -> MaterializeDynamicFactoryOperation:
    return MaterializeDynamicFactoryOperation(
        target=SourceRewriteTarget(file_path=target_file, qualname=target_symbol.strip()),
    )


__all__ = ('DynamicTargetLoweringOperation', 'MaterializeDynamicFactoryOperation', 'diff_to_nominal_edits', 'lower_dynamic_classes_in_source', 'materialize_dynamic_factory_operation', 'prune_unused_factory_imports', 'run_with_lowered_dynamic_targets')
