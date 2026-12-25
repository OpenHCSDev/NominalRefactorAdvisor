"""Unified declaration lowering for dynamic class factories (`declare_*`, `@register_*`, `make_dataclass`, `new_class`, 3-arg `type()`)."""

from __future__ import annotations

import ast
import difflib
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from nominal_refactor_advisor.class_symbols import (
    _factory_callee_name,
    _synthetic_dynamic_class_defs,
)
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
from nominal_refactor_advisor.semantic_match import as_ast, name_id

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
)

_DOC_KEYWORD_NAMES: frozenset[str] = frozenset({'_doc', 'doc'})


def _as_any_func(node: ast.stmt) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
    fn = as_ast(node, ast.FunctionDef)
    return fn if fn else as_ast(node, ast.AsyncFunctionDef)


def _top_level_bound_names(tree: ast.Module) -> set[str]:
    bound: set[str] = set()
    for st in tree.body:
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
    return bound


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


def _render_synthetic_class_lines(
    syn: ast.ClassDef,
    orig_stmt: ast.stmt,
    src_lines: Sequence[str],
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
            if len(s_fn.body) == len(orig_reg_fn.body):
                for dec in s_fn.decorator_list:
                    ds = ast.unparse(dec)
                    if ds in ('abstractmethod', 'cached_property'):
                        needed_helpers.add(ds)
                body_lines.extend(_render_decorated_register_method(orig_reg_fn, s_fn, src_lines))
                continue
        unp = ast.unparse(b_st)
        if 'ClassVar[' in unp:
            needed_helpers.add('ClassVar')
        if '@abstractmethod' in unp:
            needed_helpers.add('abstractmethod')
        if '@cached_property' in unp:
            needed_helpers.add('cached_property')
        for uln in unp.splitlines():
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


def lower_dynamic_classes_in_source(
    source: str,
    file_path: str,
    target_names: frozenset[str] = frozenset(),
    *,
    lower_all: bool = False,
) -> tuple[str, tuple[str, ...]]:
    """Lower dynamic class factory statements in `source` into canonical `class` syntax."""
    tree = ast.parse(source, filename=file_path)
    src_lines = source.splitlines(keepends=True)
    bound = _top_level_bound_names(tree)
    needed_helpers: set[str] = set()
    lowered_names: list[str] = []
    span_rewrites: list[tuple[int, int, list[str]]] = []

    for stmt in tree.body:
        synths = _synthetic_dynamic_class_defs(stmt)
        if not synths:
            continue
        selected = list(synths) if lower_all else [s for s in synths if s.name in target_names]
        if not selected:
            continue
        selected_set = frozenset(s.name for s in selected)
        kept_set = frozenset(s.name for s in synths if s.name not in selected_set)
        chunk_lines: list[str] = []
        if kept_set:
            chunk_lines.extend(_slice_multi_factory_statement(stmt, kept_set))
        for syn in selected:
            c_lines, c_helpers = _render_synthetic_class_lines(syn, stmt, src_lines)
            chunk_lines.extend(c_lines)
            needed_helpers.update(c_helpers)
            lowered_names.append(syn.name)
        span_rewrites.append((_statement_start_line(stmt), stmt.end_lineno or stmt.lineno, chunk_lines))

    if not lowered_names:
        return (source, ())

    out_lines = list(src_lines)
    for s_ln, e_ln, rep in reversed(span_rewrites):
        out_lines[s_ln - 1 : e_ln] = rep

    extra_imps = [imp_line for h_name, imp_line in _HELPER_IMPORT_LINES if h_name in needed_helpers and h_name not in bound]
    if extra_imps:
        insert_idx = 0
        for st in tree.body:
            if as_ast(st, ast.Expr) and insert_idx == 0:
                insert_idx = st.end_lineno or st.lineno
            elif (imp_f := as_ast(st, ast.ImportFrom)) and imp_f.module == '__future__':
                insert_idx = imp_f.end_lineno or imp_f.lineno
            else:
                break
        out_lines[insert_idx:insert_idx] = extra_imps

    lowered_src = prune_unused_factory_imports(''.join(out_lines), file_path)
    return (lowered_src, tuple(lowered_names))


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


def _collect_dynamic_names_for_family(
    snapshot: CodemodSourceSnapshot,
    root_target: SourceRewriteTarget,
    subclasses: Sequence[SourceRewriteTarget],
) -> dict[str, set[str]]:
    parsed_by_path = {m.file_path: m for m in snapshot.parsed_modules}
    synth_names_by_file: dict[str, frozenset[str]] = {}

    def _synths_in_file(fp: str) -> frozenset[str]:
        if fp not in synth_names_by_file:
            if fp not in parsed_by_path:
                synth_names_by_file[fp] = frozenset()
            else:
                pm = parsed_by_path[fp]
                synth_names_by_file[fp] = frozenset(
                    syn.name for st in pm.module.body for syn in _synthetic_dynamic_class_defs(st)
                )
        return synth_names_by_file[fp]

    root_qn = root_target.qualname or ''
    candidates: list[tuple[str, str]] = [(root_target.file_path or '', root_qn)]
    for sub_t in subclasses:
        candidates.append((sub_t.file_path or '', sub_t.qualname or ''))

    cidx = snapshot.compact_class_index
    by_loc = {(decl.file_path, decl.qualname): sym for sym, decl in cidx.classes_by_symbol.items()}
    root_key = (root_target.file_path or '', root_qn)
    if root_key in by_loc:
        root_sym = by_loc[root_key]
        for anc_s in cidx.ancestor_symbols(root_sym):
            if anc_s in cidx.classes_by_symbol:
                ad = cidx.classes_by_symbol[anc_s]
                candidates.append((ad.file_path, ad.qualname))
        if not subclasses:
            for desc_s in cidx.descendant_symbols(root_sym):
                if desc_s in cidx.classes_by_symbol:
                    dd = cidx.classes_by_symbol[desc_s]
                    candidates.append((dd.file_path, dd.qualname))
        else:
            for sub_t in subclasses:
                skey = (sub_t.file_path or '', sub_t.qualname or '')
                if skey in by_loc:
                    for anc_s in cidx.ancestor_symbols(by_loc[skey]):
                        if anc_s in cidx.classes_by_symbol:
                            ad = cidx.classes_by_symbol[anc_s]
                            candidates.append((ad.file_path, ad.qualname))

    needed: dict[str, set[str]] = defaultdict(set)
    for fp, qn in candidates:
        top_name = qn.split('.', 1)[0]
        if fp and top_name in _synths_in_file(fp):
            needed[fp].add(top_name)
    return needed


def _edit_outside_overlay(edit: NominalSourceEdit, overlay: Mapping[str, str]) -> bool:
    affected: tuple[str, ...] = tuple(edit.affected_file_paths)
    return not any(p in overlay for p in affected)


def run_with_lowered_dynamic_targets(
    snapshot: CodemodSourceSnapshot,
    root_target: SourceRewriteTarget,
    subclasses: Sequence[SourceRewriteTarget],
    plan_and_render: Callable[[CodemodSourceSnapshot], tuple[NominalSourceEdit, ...]],
    *,
    rationale: str,
) -> tuple[NominalSourceEdit, ...]:
    """Execute `plan_and_render` transparently across both `ClassDef` and dynamic-factory (`declare_*`/`@register_*`) families."""
    needed = _collect_dynamic_names_for_family(snapshot, root_target, subclasses)
    if not needed:
        return plan_and_render(snapshot)

    overlay: dict[str, str] = {}
    for fp, names in sorted(needed.items()):
        lowered_src, changed = lower_dynamic_classes_in_source(
            snapshot.sources_by_file_path[fp],
            fp,
            frozenset(names),
        )
        if changed:
            overlay[fp] = lowered_src
    if not overlay:
        return plan_and_render(snapshot)

    lowered_snapshot = snapshot.with_virtual_sources(overlay)
    virtual_edits = plan_and_render(lowered_snapshot)
    rewritten_by_path = lowered_snapshot.validate_rewrites(
        NominalEditBatch(lowered_snapshot, virtual_edits).planned_rewrites
    )

    out_edits: list[NominalSourceEdit] = [
        ved for ved in virtual_edits if _edit_outside_overlay(ved, overlay)
    ]
    for fp, virt_src in sorted(overlay.items()):
        post_virt = rewritten_by_path[fp] if fp in rewritten_by_path else virt_src
        cleaned_final = prune_unused_factory_imports(post_virt, fp)
        out_edits.extend(diff_to_nominal_edits(fp, snapshot.sources_by_file_path[fp], cleaned_final, rationale))
    return tuple(out_edits)


@dataclass(frozen=True, kw_only=True)
class DynamicTargetLoweringOperation(RepositorySourceReprovedOperation):
    """Base operation that transparently lowers dynamic class factory targets in-memory before `source_edits_from_snapshot`."""

    def dynamic_subclass_targets(self) -> tuple[SourceRewriteTarget, ...]:
        return ()

    def source_edits(self, context: CodemodSelectorContext) -> tuple[NominalSourceEdit, ...]:
        snapshot = context.execution_snapshot()
        uncreated = tuple(c for c in self.source_file_creations(context) if c.file_path not in snapshot.sources_by_file_path)
        if uncreated:
            snapshot = snapshot.with_source_file_creations(uncreated)
        rat = self.rationale_text(f'Collapse `{self.target.qualname or ""}` family.')
        return snapshot.retained_operation_derivation(
            (self, SourceReprovedOperation.source_edits),
            lambda: self.required_reproof(
                lambda: run_with_lowered_dynamic_targets(
                    snapshot,
                    self.target,
                    self.dynamic_subclass_targets(),
                    self.source_edits_from_snapshot,
                    rationale=rat,
                )
            ),
        )


@dataclass(frozen=True, kw_only=True)
class SubclassTargetedDynamicLoweringOperation(DynamicTargetLoweringOperation):
    """Base operation for family collapses declaring `subclasses: tuple[SourceRewriteTarget, ...] = ()`."""

    subclasses: tuple[SourceRewriteTarget, ...] = ()

    def dynamic_subclass_targets(self) -> tuple[SourceRewriteTarget, ...]:
        return self.subclasses


@dataclass(frozen=True, kw_only=True)
class MaterializeDynamicFactoryOperation(RepositorySourceReprovedOperation):
    """Materialize dynamic class factory call(s) (`declare_*`, `@register_*`, `make_dataclass`, `new_class`, 3-arg `type()`) into real Python `class` declarations (Pattern 183)."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        file_path = self.target.file_path or ''
        NeedsInput.fail_if(file_path not in snapshot.sources_by_file_path, f'Unknown source path `{file_path}`.', NeededInput.OPERATION)
        orig_src = snapshot.sources_by_file_path[file_path]
        sym = (self.target.qualname or '').strip()
        lower_all = not sym or sym == '*'
        new_src, lowered = lower_dynamic_classes_in_source(
            orig_src,
            file_path,
            frozenset() if lower_all else frozenset({sym.split('.', 1)[0]}),
            lower_all=lower_all,
        )
        NeedsInput.fail_if(not lowered, f'No dynamic class factory declaration matching `{sym or "*"}` found in `{file_path}`.', NeededInput.PROOF)
        use_rat = self.rationale_text(f"Materialize dynamic class factory declaration(s) {', '.join(lowered)} into explicit Python `class` statement(s).")
        return diff_to_nominal_edits(file_path, orig_src, new_src, use_rat)


def materialize_dynamic_factory_operation(target_file: str, target_symbol: str = '') -> MaterializeDynamicFactoryOperation:
    return MaterializeDynamicFactoryOperation(
        target=SourceRewriteTarget(file_path=target_file, qualname=target_symbol.strip()),
    )


__all__ = (
    'DynamicTargetLoweringOperation',
    'MaterializeDynamicFactoryOperation',
    'SubclassTargetedDynamicLoweringOperation',
    'diff_to_nominal_edits',
    'lower_dynamic_classes_in_source',
    'materialize_dynamic_factory_operation',
    'prune_unused_factory_imports',
    'run_with_lowered_dynamic_targets',
)
