"""Strictly nominal dissolution of non-escaping procedure classes, stateless singletons, 1-field scalar wrappers, 1-member enums, and dead internal classes.

Invariants (slop.md):
- Never flattens multi-field escaping value records into tuples, dicts, NamedTuples, or TypedDicts.
- Never emits ``functools.partial``, ``_fn_*`` callable slots, ``*_SPECS`` instance tables, or ``match`` switches replacing polymorphic dispatch.
- Operates strictly on 0-subclass, non-registering (passive/no-base) classes with 0 ``isinstance``/``issubclass`` checks and 0 test references.
"""

from __future__ import annotations

import ast
import builtins
import keyword
import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.collapse_mixin import _bindings_for_parsed_module

_CAMEL_RE = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_IDENT_TOKEN_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')
_BUILTIN_NAMES: frozenset[str] = frozenset(dir(builtins)) | frozenset({'Self', 'Any', 'Callable', 'Sequence', 'Mapping', 'Iterable', 'Iterator', 'ClassVar', 'Final', 'Literal'})

# Only truly passive non-registering bases (excludes DataclassPayloadProjection, ParsedModuleFact, RefactorConcept, DeclaredFamily, Family, etc.)
_PASSIVE_BASES: frozenset[str] = frozenset(
    {
        'object',
        'ABC',
        'SemanticRecord',
        'StoredDataclassState',
        'FastSlottedState',
    }
)
_ENUM_BASES: frozenset[str] = frozenset({'Enum', 'StrEnum', 'IntEnum'})
_ALLOWED_METHOD_DECS: frozenset[str] = frozenset({'staticmethod', 'classmethod', 'property', 'cached_property'})


def _snake_prefix(class_name: str, *, private: bool) -> str:
    cleaned = class_name.lstrip('_')
    snake = _CAMEL_RE.sub('_', cleaned).lower() if cleaned else 'helper'
    return f'_{snake}' if private else snake


def _dec_name(dec: ast.expr) -> str:
    if isinstance(dec, ast.Call):
        dec = dec.func
    if isinstance(dec, ast.Name):
        return dec.id
    if isinstance(dec, ast.Attribute):
        return dec.attr
    return ''


def _is_dataclass_dec(dec: ast.expr) -> bool:
    if _dec_name(dec) != 'dataclass':
        return False
    if isinstance(dec, ast.Call):
        for kw in dec.keywords:
            if kw.arg not in ('frozen', 'slots', 'kw_only', 'eq', 'repr', 'order', 'unsafe_hash'):
                return False
    return True


def _is_docstring_expr(stmt: ast.stmt, idx: int) -> bool:
    return idx == 0 and isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str)


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _node_byte_span(node: ast.AST, offsets: list[int], source: str) -> tuple[int, int]:
    s_line = getattr(node, 'lineno')
    s_col = getattr(node, 'col_offset')
    e_line = getattr(node, 'end_lineno')
    e_col = getattr(node, 'end_col_offset')
    s_line_text = source[offsets[s_line - 1] :].splitlines(keepends=True)[0]
    e_line_text = source[offsets[e_line - 1] :].splitlines(keepends=True)[0]
    start = offsets[s_line - 1] + len(s_line_text.encode('utf-8')[:s_col].decode('utf-8'))
    end = offsets[e_line - 1] + len(e_line_text.encode('utf-8')[:e_col].decode('utf-8'))
    return (start, end)


def _node_src(node: ast.AST, offsets: list[int], source: str) -> str:
    s, e = _node_byte_span(node, offsets, source)
    return source[s:e]


def _clean_one_line_expr(node: ast.AST, offsets: list[int], source: str) -> str | None:
    raw = _node_src(node, offsets, source)
    if '\n' not in raw:
        return raw
    if '#' in raw:
        cand = ast.unparse(node)
    else:
        cand = ' '.join(part.strip() for part in raw.splitlines() if part.strip())
    if '\n' in cand:
        return None
    try:
        ast.parse(cand, mode='eval')
    except SyntaxError:
        cand = ast.unparse(node)
        if '\n' in cand:
            return None
        try:
            ast.parse(cand, mode='eval')
        except SyntaxError:
            return None
    return cand


def _apply_byte_replacements(source: str, replacements: Sequence[tuple[int, int, str]]) -> str:
    if not replacements:
        return source
    ordered = sorted(replacements, key=lambda it: (it[0], it[1]))
    prev_end = -1
    for s, e, _ in ordered:
        if s < prev_end:
            raise NeedsInput('Overlapping AST rewrite spans during procedure class dissolution.', NeededInput.PROOF)
        prev_end = e
    out: list[str] = []
    cursor = 0
    for s, e, rep in ordered:
        out.append(source[cursor:s])
        out.append(rep)
        cursor = e
    out.append(source[cursor:])
    return ''.join(out)


def _parent_map(tree: ast.AST) -> dict[int, ast.AST]:
    parents: dict[int, ast.AST] = {}
    for par in ast.walk(tree):
        for ch in ast.iter_child_nodes(par):
            parents[id(ch)] = par
    return parents


def _is_in_annotation(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    cur = node
    while id(cur) in parents:
        par = parents[id(cur)]
        if isinstance(par, ast.Subscript):
            v = par.value
            vn = v.id if isinstance(v, ast.Name) else (v.attr if isinstance(v, ast.Attribute) else '')
            if vn in ('type', 'Type'):
                return False
        if isinstance(par, ast.arg) and par.annotation is cur:
            return True
        if isinstance(par, (ast.FunctionDef, ast.AsyncFunctionDef)) and par.returns is cur:
            return True
        if isinstance(par, ast.AnnAssign) and par.annotation is cur:
            return True
        if isinstance(par, ast.TypeAlias) and par.value is cur:
            return True
        cur = par
    return False


def _module_used_top_names(mod: ast.Module) -> set[str]:
    used: set[str] = set()
    for n in ast.walk(mod):
        if isinstance(n, ast.Name):
            used.add(n.id)
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            used.add(n.name)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                used.add(a.asname or a.name.split('.', 1)[0])
    return used


def _fresh_name(base: str, used: set[str]) -> str:
    cand = base if not keyword.iskeyword(base) else f'{base}_fn'
    if cand not in used:
        used.add(cand)
        return cand
    i = 2
    while f'{cand}_{i}' in used:
        i += 1
    res = f'{cand}_{i}'
    used.add(res)
    return res


def _snapshot_files_by_token(snapshot: CodemodSourceSnapshot) -> dict[str, frozenset[str]]:
    def _build() -> dict[str, frozenset[str]]:
        by_tok: dict[str, set[str]] = {}
        for parsed in snapshot.parsed_modules:
            fp = parsed.file_path
            for tok in set(_IDENT_TOKEN_RE.findall(parsed.source)):
                by_tok.setdefault(tok, set()).add(fp)
        return {k: frozenset(v) for k, v in by_tok.items()}

    return snapshot.retained_operation_derivation(('procedure_dissolve_files_by_token_v2',), _build)


def _snapshot_parsed_by_fp(snapshot: CodemodSourceSnapshot) -> dict[str, object]:
    return snapshot.retained_operation_derivation(
        ('procedure_dissolve_parsed_by_fp_v1',),
        lambda: {pm.file_path: pm for pm in snapshot.parsed_modules},
    )


def _snapshot_subclassed_symbols(snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    def _build() -> frozenset[str]:
        idx = snapshot.overlap_class_index
        parents: set[str] = set()
        for cf in idx.classes_by_symbol.values():
            parents.update(cf.resolved_base_symbols)
        return frozenset(parents)

    return snapshot.retained_operation_derivation(('procedure_dissolve_subclassed_syms_v1',), _build)


def _pyproject_protected_tokens(snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    def _build() -> frozenset[str]:
        if not snapshot.parsed_modules:
            return frozenset()
        first_p = Path(snapshot.parsed_modules[0].file_path)
        for anc in (first_p.parent, *first_p.parents):
            pp = anc / 'pyproject.toml'
            if pp.is_file():
                try:
                    return frozenset(_IDENT_TOKEN_RE.findall(pp.read_text(encoding='utf-8')))
                except OSError:
                    return frozenset()
        return frozenset()

    return snapshot.retained_operation_derivation(('procedure_dissolve_pyproject_tokens',), _build)


def _plan_owner_all_prune(
    mod: ast.Module,
    cname: str,
    offsets: list[int],
    source: str,
) -> tuple[bool, list[tuple[int, int, str]], set[int]]:
    """Return ``(ok, replacements, excluded_node_ids)`` pruning ``cname`` from literal ``__all__`` if present."""
    reps: list[tuple[int, int, str]] = []
    excl: set[int] = set()
    for st in mod.body:
        if isinstance(st, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            targets = st.targets if isinstance(st, ast.Assign) else ([st.target] if isinstance(st, (ast.AugAssign, ast.AnnAssign)) else [])
            if any(isinstance(t, ast.Name) and t.id == '__all__' for t in targets):
                val = st.value
                if not isinstance(st, ast.Assign) or not isinstance(val, (ast.Tuple, ast.List)) or not all(
                    isinstance(el, ast.Constant) and isinstance(el.value, str) for el in val.elts
                ):
                    if any(isinstance(n, ast.Constant) and n.value == cname for n in ast.walk(st)):
                        return (False, [], set())
                    continue
                kept = [el.value for el in val.elts if isinstance(el, ast.Constant) and el.value != cname]
                if len(kept) != len(val.elts):
                    excl.update(id(x) for x in ast.walk(st))
                    s_b, e_b = _node_byte_span(st, offsets, source)
                    bo, bc = ('[', ']') if isinstance(val, ast.List) else ('(', ')')
                    if not kept:
                        rep = f'__all__ = {bo}{bc}'
                    elif len(kept) == 1 and bo == '(':
                        rep = f'__all__ = ({kept[0]!r},)'
                    else:
                        rep = f"__all__ = {bo}{', '.join(repr(x) for x in kept)}{bc}"
                    reps.append((s_b, e_b, rep))
    return (True, reps, excl)


def _check_global_non_polymorphic_class(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    mod: ast.Module,
    cls_node: ast.ClassDef,
    *,
    max_other_files: int = 5,
) -> tuple[str | None, tuple[str, ...]]:
    """Verify ``cls_node`` has 0 subclasses, 0 test refs, 0 dynamic reflection, and <= max_other_files consumer modules."""
    cname = cls_node.name
    if Path(file_path).name == '__init__.py':
        return (f'`{cname}` is declared in `__init__.py`.', ())
    if cls_node.keywords:
        return (f'`{cname}` uses metaclass or class keywords.', ())
    if cname in _pyproject_protected_tokens(snapshot):
        return (f'`{cname}` is referenced in `pyproject.toml`.', ())

    other_fps = sorted(_snapshot_files_by_token(snapshot).get(cname, frozenset()) - {file_path})
    if any('/tests/' in fp.replace('\\', '/') or Path(fp).name.startswith('test_') for fp in other_fps):
        return (f'`{cname}` is referenced in tests.', ())
    if len(other_fps) > max_other_files:
        return (f'`{cname}` appears in {len(other_fps)} other module(s) (> {max_other_files}).', ())

    sym = f'{owner_module_name}.{cname}'
    if sym in _snapshot_subclassed_symbols(snapshot):
        return (f'`{cname}` has subclasses.', ())

    parsed_by_fp = _snapshot_parsed_by_fp(snapshot)
    inside_cls = {id(n) for n in ast.walk(cls_node)}
    actual_consumer_fps: list[str] = []

    for fp in (file_path, *other_fps):
        pm = parsed_by_fp.get(fp)
        if pm is None or not isinstance(pm.module, ast.Module):
            continue
        t = pm.module
        if fp != file_path:
            # Check if fp actually imports cname from owner_module_name
            b = _bindings_for_parsed_module(pm, pm.module_name, fp)
            b.collect_module(t)
            matching_imps = [
                im
                for im in b.import_nodes
                if isinstance(im, ast.ImportFrom)
                and ((res := b._resolve_import_from_module(im)) == owner_module_name or res.endswith(f'.{owner_module_name}'))
                and any(a.name == cname for a in im.names)
            ]
            if not matching_imps:
                short_mod = owner_module_name.rsplit('.', 1)[-1]
                if short_mod in pm.source and any(isinstance(n, ast.Attribute) and n.attr == cname for n in ast.walk(t)):
                    return (f'`{cname}` may be accessed via module attribute on `{short_mod}` in `{fp}`.', ())
                # Unrelated homonym or comment/docstring token in fp
                continue
            if any(a.name == cname and a.asname and a.asname != cname for a in matching_imps[0].names) or len(matching_imps) > 1:
                return (f'`{cname}` has aliased or duplicate import in `{fp}`.', ())
            # Refuse if consumer module re-exports cname in __all__
            for st in t.body:
                if isinstance(st, ast.Assign) and any(isinstance(tg, ast.Name) and tg.id == '__all__' for tg in st.targets):
                    if any(isinstance(c, ast.Constant) and c.value == cname for c in ast.walk(st)):
                        return (f'`{cname}` is re-exported in `__all__` of `{fp}`.', ())
            actual_consumer_fps.append(fp)

        for other in ast.walk(t):
            if fp == file_path and id(other) in inside_cls:
                continue
            if isinstance(other, ast.ClassDef) and other is not cls_node:
                for bnode in other.bases:
                    if cname in {n.id for n in ast.walk(bnode) if isinstance(n, ast.Name)}:
                        return (f'`{cname}` is subclassed by `{other.name}`.', ())
            if isinstance(other, ast.Call) and isinstance(other.func, ast.Name) and other.func.id in ('isinstance', 'issubclass', 'getattr', 'hasattr', 'setattr'):
                if any(isinstance(n, ast.Name) and n.id == cname for a in other.args for n in ast.walk(a)):
                    return (f'`{cname}` is used in `{other.func.id}(...)`.', ())

    return (None, tuple(actual_consumer_fps))


@dataclass(frozen=True)
class _MethodInfo:
    node: ast.FunctionDef
    kind: str  # 'instance' | 'classmethod' | 'staticmethod' | 'property' | 'cached_property'
    new_name: str


def _format_extra_params(fn: ast.FunctionDef, offsets: list[int], source: str, *, skip_first: bool) -> str | None:
    args = fn.args
    if args.posonlyargs:
        return None
    pos_args = args.args[1:] if skip_first else args.args
    n_def = len(args.defaults)
    def_start = len(pos_args) - n_def
    if def_start < 0:
        return None
    parts: list[str] = []
    for idx, a in enumerate(pos_args):
        ann = ''
        if a.annotation is not None:
            ann_c = _clean_one_line_expr(a.annotation, offsets, source)
            if ann_c is None:
                return None
            ann = f': {ann_c}'
        if idx >= def_start:
            d_c = _clean_one_line_expr(args.defaults[idx - def_start], offsets, source)
            if d_c is None:
                return None
            parts.append(f'{a.arg}{ann} = {d_c}' if ann else f'{a.arg}={d_c}')
        else:
            parts.append(f'{a.arg}{ann}')
    if args.vararg is not None:
        v_ann = ''
        if args.vararg.annotation is not None:
            vc = _clean_one_line_expr(args.vararg.annotation, offsets, source)
            if vc is None:
                return None
            v_ann = f': {vc}'
        parts.append(f'*{args.vararg.arg}{v_ann}')
    elif args.kwonlyargs:
        parts.append('*')
    for a, kd in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        ann = ''
        if a.annotation is not None:
            ac = _clean_one_line_expr(a.annotation, offsets, source)
            if ac is None:
                return None
            ann = f': {ac}'
        if kd is not None:
            kdc = _clean_one_line_expr(kd, offsets, source)
            if kdc is None:
                return None
            parts.append(f'{a.arg}{ann} = {kdc}' if ann else f'{a.arg}={kdc}')
        else:
            parts.append(f'{a.arg}{ann}')
    if args.kwarg is not None:
        k_ann = ''
        if args.kwarg.annotation is not None:
            kc = _clean_one_line_expr(args.kwarg.annotation, offsets, source)
            if kc is None:
                return None
            k_ann = f': {kc}'
        parts.append(f'**{args.kwarg.arg}{k_ann}')
    return ', '.join(parts)


def _emit_function_block(
    fn: ast.FunctionDef,
    new_name: str,
    full_sig: str,
    inner_reps: list[tuple[int, int, str]],
    offsets: list[int],
    source: str,
) -> str | None:
    ret_src = ''
    if fn.returns is not None:
        r_s, r_e = _node_byte_span(fn.returns, offsets, source)
        r_sub = [(s - r_s, e - r_s, r) for s, e, r in inner_reps if r_s <= s and e <= r_e]
        raw_ret = _apply_byte_replacements(source[r_s:r_e], r_sub)
        if '\n' in raw_ret:
            if '#' in raw_ret:
                return None
            raw_ret = ' '.join(p.strip() for p in raw_ret.splitlines() if p.strip())
            try:
                ast.parse(raw_ret, mode='eval')
            except SyntaxError:
                return None
        ret_src = f' -> {raw_ret}'

    b_start_ln = statement_start_line(fn.body[0])
    b_end_ln = fn.end_lineno or fn.lineno
    if b_start_ln == fn.lineno:
        b0_s, b0_e = _node_byte_span(fn.body[0], offsets, source)
        sh0 = [(s - b0_s, e - b0_s, r) for s, e, r in inner_reps if b0_s <= s and e <= b0_e]
        one_stmt = _apply_byte_replacements(source[b0_s:b0_e], sh0)
        return f'def {new_name}({full_sig}){ret_src}:\n    {one_stmt}\n'
    b_s = offsets[b_start_ln - 1]
    b_e = offsets[b_end_ln]
    sh = [(s - b_s, e - b_s, r) for s, e, r in inner_reps if b_s <= s and e <= b_e]
    raw_b = _apply_byte_replacements(source[b_s:b_e], sh)
    ded: list[str] = []
    for ln in raw_b.splitlines(keepends=True):
        ded.append(ln[4:] if ln.startswith('    ') else ('\n' if not ln.strip() else ln))
    if ded and not ded[-1].endswith('\n'):
        ded[-1] += '\n'
    return f'def {new_name}({full_sig}){ret_src}:\n' + ''.join(ded)


def _passes_receiver_cluster_guard(mod: ast.Module, emitted_blocks: Sequence[str]) -> bool:
    """Ensure owner module never reaches >= 4 top-level functions taking the same local class as args[0]."""
    local_classes = {st.name for st in mod.body if isinstance(st, ast.ClassDef)}
    if not local_classes:
        return True
    counts: dict[str, int] = defaultdict(int)
    for st in mod.body:
        if isinstance(st, ast.FunctionDef) and st.args.args:
            ann = st.args.args[0].annotation
            if isinstance(ann, ast.Name) and ann.id in local_classes:
                counts[ann.id] += 1
    new_counts: dict[str, int] = defaultdict(int)
    for blk in emitted_blocks:
        try:
            bmod = ast.parse(blk)
        except SyntaxError:
            return False
        for st in bmod.body:
            if isinstance(st, ast.FunctionDef) and st.args.args:
                ann = st.args.args[0].annotation
                if isinstance(ann, ast.Name) and ann.id in local_classes:
                    new_counts[ann.id] += 1
    for cls_nm, added in new_counts.items():
        if added > 0 and counts[cls_nm] + added >= 4:
            return False
    return True


def _rewrite_consumer_import_stmt(
    pm_mod: ast.Module,
    pm_source: str,
    pm_offsets: list[int],
    owner_module_name: str,
    pm_bindings,
    old_cname: str,
    needed_imports_from_owner: Sequence[str],
) -> tuple[bool, tuple[int, int, str] | None, set[int]]:
    """Replace `old_cname` in `from owner_mod import ...` with `needed_imports_from_owner`."""
    matching = [
        im
        for im in pm_bindings.import_nodes
        if isinstance(im, ast.ImportFrom)
        and ((res := pm_bindings._resolve_import_from_module(im)) == owner_module_name or res.endswith(f'.{owner_module_name}'))
        and any(a.name == old_cname for a in im.names)
    ]
    if len(matching) != 1:
        return (False, None, set())
    im = matching[0]
    if im.col_offset != 0:
        return (False, None, set())
    for sym in needed_imports_from_owner:
        if sym in pm_bindings.all_bound and sym != old_cname:
            # Check if already imported from owner_module_name
            already = any(a.name == sym and (a.asname or a.name) == sym for a in im.names)
            if not already:
                return (False, None, set())
    kept_aliases: list[str] = []
    inserted = False
    for a in im.names:
        if a.name == old_cname:
            if not inserted:
                for sym in needed_imports_from_owner:
                    if sym not in kept_aliases and not any(x.name == sym for x in im.names if x.name != old_cname):
                        kept_aliases.append(sym)
                inserted = True
        else:
            kept_aliases.append(f'{a.name} as {a.asname}' if a.asname else a.name)
    s_ln = statement_start_line(im)
    e_ln = im.end_lineno or im.lineno
    s_b, e_b = pm_offsets[s_ln - 1], pm_offsets[e_ln]
    mod_spec = f"{'.' * im.level}{im.module or ''}"
    rep = f"from {mod_spec} import {', '.join(kept_aliases)}\n" if kept_aliases else ''
    excl = {id(x) for x in ast.walk(im)}
    return (True, (s_b, e_b, rep), excl)


def _try_plan_dead_unreferenced_class(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    consumer_fps: Sequence[str],
    all_reps: Sequence[tuple[int, int, str]],
    all_excl: set[int],
) -> dict[str, list[tuple[int, int, str]]] | None:
    parsed_by_fp = {pm.file_path: pm for pm in snapshot.parsed_modules}
    cname_d = cls_node.name
    consumer_imp_prunes: dict[str, list[tuple[int, int, str]]] = {}
    for cfp in consumer_fps:
        pm = parsed_by_fp.get(cfp)
        if pm is None or not isinstance(pm.module, ast.Module) or Path(cfp).name == '__init__.py':
            return None
        c_offs = _line_offsets(pm.source)
        b = _bindings_for_parsed_module(pm, pm.module_name, cfp)
        b.collect_module(pm.module)
        ok_imp, imp_rep, imp_excl = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname_d, ())
        if not ok_imp or imp_rep is None:
            return None
        for n in ast.walk(pm.module):
            if id(n) in imp_excl:
                continue
            if (isinstance(n, ast.Name) and n.id == cname_d) or (isinstance(n, ast.Constant) and n.value == cname_d):
                return None
        consumer_imp_prunes[cfp] = [imp_rep]
    for b in cls_node.bases:
        bn = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bn not in (_PASSIVE_BASES | _ENUM_BASES):
            return None
    for dec in cls_node.decorator_list:
        if not _is_dataclass_dec(dec):
            return None
    cname = cls_node.name
    inside = {id(n) for n in ast.walk(cls_node)} | all_excl
    for n in ast.walk(mod):
        if id(n) in inside:
            continue
        if isinstance(n, ast.Name) and n.id == cname:
            return None
        if isinstance(n, ast.Constant) and n.value == cname:
            return None
    cls_s = offsets[statement_start_line(cls_node) - 1]
    cls_e = offsets[cls_node.end_lineno or cls_node.lineno]
    return {file_path: [*all_reps, (cls_s, cls_e, '')], **consumer_imp_prunes}


def _try_plan_single_member_enum(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: Mapping[int, ast.AST],
    consumer_fps: Sequence[str],
    all_reps: Sequence[tuple[int, int, str]],
    all_excl: set[int],
) -> dict[str, list[tuple[int, int, str]]] | None:
    if cls_node.decorator_list or len(cls_node.bases) != 1:
        return None
    base_name = cls_node.bases[0].id if isinstance(cls_node.bases[0], ast.Name) else (
        cls_node.bases[0].attr if isinstance(cls_node.bases[0], ast.Attribute) else ''
    )
    if base_name not in _ENUM_BASES:
        return None
    member_name: str | None = None
    member_val: str | int | None = None
    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if (
            isinstance(st, ast.Assign)
            and len(st.targets) == 1
            and isinstance(st.targets[0], ast.Name)
            and isinstance(st.value, ast.Constant)
            and isinstance(st.value.value, (str, int))
            and not isinstance(st.value.value, bool)
        ):
            if member_name is not None:
                return None
            member_name = st.targets[0].id
            member_val = st.value.value
            continue
        return None
    if member_name is None or member_val is None:
        return None
    val_repr = repr(member_val)
    type_name = 'str' if isinstance(member_val, str) else 'int'
    cname = cls_node.name

    def _rewrite_mod(t_mod: ast.Module, t_src: str, t_offs: list[int], t_parents: Mapping[int, ast.AST], excl: set[int]) -> list[tuple[int, int, str]] | None:
        reps: list[tuple[int, int, str]] = []
        for n in ast.walk(t_mod):
            if id(n) in excl:
                continue
            if isinstance(n, ast.Constant) and n.value == cname:
                return None
            if not isinstance(n, ast.Name) or n.id != cname:
                continue
            if _is_in_annotation(n, t_parents):
                s, e = _node_byte_span(n, t_offs, t_src)
                reps.append((s, e, type_name))
                continue
            par = t_parents.get(id(n))
            if isinstance(par, ast.Attribute) and par.value is n and par.attr == member_name and isinstance(par.ctx, ast.Load):
                gpar = t_parents.get(id(par))
                if isinstance(gpar, ast.Attribute) and gpar.value is par and gpar.attr in ('value', 'name') and isinstance(gpar.ctx, ast.Load):
                    s, e = _node_byte_span(gpar, t_offs, t_src)
                    reps.append((s, e, repr(member_name) if gpar.attr == 'name' else val_repr))
                else:
                    s, e = _node_byte_span(par, t_offs, t_src)
                    reps.append((s, e, val_repr))
                continue
            return None
        return reps

    inside_owner = {id(n) for n in ast.walk(cls_node)} | all_excl
    owner_reps = _rewrite_mod(mod, source, offsets, parents, inside_owner)
    if owner_reps is None:
        return None
    cls_s = offsets[statement_start_line(cls_node) - 1]
    cls_e = offsets[cls_node.end_lineno or cls_node.lineno]
    out: dict[str, list[tuple[int, int, str]]] = {file_path: [*all_reps, *owner_reps, (cls_s, cls_e, '')]}

    parsed_by_fp = {pm.file_path: pm for pm in snapshot.parsed_modules}
    for cfp in consumer_fps:
        pm = parsed_by_fp[cfp]
        assert isinstance(pm.module, ast.Module)
        c_offs = _line_offsets(pm.source)
        c_par = _parent_map(pm.module)
        b = _bindings_for_parsed_module(pm, pm.module_name, cfp)
        b.collect_module(pm.module)
        ok_imp, imp_rep, imp_excl = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, ())
        if not ok_imp or imp_rep is None:
            return None
        c_reps = _rewrite_mod(pm.module, pm.source, c_offs, c_par, imp_excl)
        if c_reps is None:
            return None
        out[cfp] = [imp_rep, *c_reps]
    return out


def _try_plan_zero_field_class(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: Mapping[int, ast.AST],
    consumer_fps: Sequence[str],
    all_reps: Sequence[tuple[int, int, str]],
    all_excl: set[int],
) -> dict[str, list[tuple[int, int, str]]] | None:
    for dec in cls_node.decorator_list:
        if not _is_dataclass_dec(dec):
            return None
    for b in cls_node.bases:
        bname = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bname not in _PASSIVE_BASES:
            return None
    cname = cls_node.name
    prefix = _snake_prefix(cname, private=not bool(consumer_fps))
    used_names = _module_used_top_names(mod)
    parsed_by_fp = {pm.file_path: pm for pm in snapshot.parsed_modules}
    for cfp in consumer_fps:
        cpm = parsed_by_fp[cfp]
        if isinstance(cpm.module, ast.Module):
            used_names |= _module_used_top_names(cpm.module)

    consts: dict[str, tuple[ast.stmt, str]] = {}
    methods: dict[str, _MethodInfo] = {}
    body_order: list[tuple[str, str]] = []
    has_cached_prop = False

    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            nm = st.targets[0].id
            if nm.startswith('__'):
                return None
            consts[nm] = (st, _fresh_name(f'{prefix}_{nm}'.upper() if nm.isupper() else f'{prefix}_{nm}', used_names))
            body_order.append(('const', nm))
            continue
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ann_s = ast.unparse(st.annotation)
            if not ann_s.startswith('ClassVar') or st.value is None:
                return None
            nm = st.target.id
            if nm.startswith('__'):
                return None
            consts[nm] = (st, _fresh_name(f'{prefix}_{nm}', used_names))
            body_order.append(('const', nm))
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name == '__init__':
                # Only allow empty 0-arg __init__(self): pass
                if len(st.args.args) != 1 or st.args.kwonlyargs or st.args.vararg or st.args.kwarg:
                    return None
                if not all(isinstance(bs, ast.Pass) or _is_docstring_expr(bs, bi) for bi, bs in enumerate(st.body)):
                    return None
                continue
            if st.name.startswith('__') and st.name.endswith('__'):
                return None
            decs = [_dec_name(d) for d in st.decorator_list]
            if any(d not in _ALLOWED_METHOD_DECS for d in decs) or len(decs) > 1:
                return None
            kind = decs[0] if decs else 'instance'
            if kind == 'cached_property':
                has_cached_prop = True
            if kind != 'staticmethod' and (not st.args.args or st.args.posonlyargs):
                return None
            for sub in ast.walk(st):
                if isinstance(sub, (ast.ClassDef, ast.Yield, ast.YieldFrom, ast.Await)):
                    return None
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'super':
                    return None
            methods[st.name] = _MethodInfo(st, kind, _fresh_name(f'{prefix}_{st.name.lstrip("_")}', used_names))
            body_order.append(('method', st.name))
            continue
        return None

    if not methods and not consts:
        return None

    # Validate self/cls/cname uses inside methods
    for minfo in methods.values():
        fn = minfo.node
        recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
        fn_parents = _parent_map(fn)
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in tuple(filter(None, (recv, cname))):
                if _is_in_annotation(sub, fn_parents):
                    return None
                par = fn_parents.get(id(sub))
                if not (isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load)):
                    return None
                attr = par.attr
                if attr in consts:
                    continue
                if attr in methods:
                    m_t = methods[attr]
                    gpar = fn_parents.get(id(par))
                    if m_t.kind in ('property', 'cached_property'):
                        if isinstance(gpar, ast.Call) and gpar.func is par:
                            return None
                    elif not (isinstance(gpar, ast.Call) and gpar.func is par):
                        return None
                    continue
                return None

    def _plan_module_uses(
        t_mod: ast.Module,
        t_src: str,
        t_offs: list[int],
        t_parents: Mapping[int, ast.AST],
        excl_ids: set[int],
    ) -> tuple[list[tuple[int, int, str]], set[str]] | None:
        reps: list[tuple[int, int, str]] = []
        used_syms: set[str] = set()
        singleton_vars_by_scope: dict[int, set[str]] = {}

        def _enclosing_scope(node: ast.AST) -> ast.AST:
            cur = node
            while id(cur) in t_parents:
                cur = t_parents[id(cur)]
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                    return cur
            return t_mod

        for n in ast.walk(t_mod):
            if id(n) in excl_ids:
                continue
            if isinstance(n, ast.Constant) and n.value == cname:
                return None
            if not isinstance(n, ast.Name) or n.id != cname:
                continue
            par = t_parents.get(id(n))
            if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
                attr = par.attr
                if attr in consts:
                    s, e = _node_byte_span(par, t_offs, t_src)
                    reps.append((s, e, consts[attr][1]))
                    used_syms.add(consts[attr][1])
                    continue
                if attr in methods and methods[attr].kind not in ('property', 'cached_property'):
                    gpar = t_parents.get(id(par))
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        s, e = _node_byte_span(par, t_offs, t_src)
                        reps.append((s, e, methods[attr].new_name))
                        used_syms.add(methods[attr].new_name)
                        continue
                return None
            if isinstance(par, ast.Call) and par.func is n and not par.args and not par.keywords:
                gpar = t_parents.get(id(par))
                if isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load):
                    attr = gpar.attr
                    if attr in consts:
                        s, e = _node_byte_span(gpar, t_offs, t_src)
                        reps.append((s, e, consts[attr][1]))
                        used_syms.add(consts[attr][1])
                        continue
                    if attr in methods:
                        mt = methods[attr]
                        ggpar = t_parents.get(id(gpar))
                        if mt.kind in ('property', 'cached_property'):
                            s, e = _node_byte_span(gpar, t_offs, t_src)
                            reps.append((s, e, f'{mt.new_name}()'))
                            used_syms.add(mt.new_name)
                            continue
                        if isinstance(ggpar, ast.Call) and ggpar.func is gpar:
                            s, e = _node_byte_span(gpar, t_offs, t_src)
                            reps.append((s, e, mt.new_name))
                            used_syms.add(mt.new_name)
                            continue
                    return None
                if isinstance(gpar, ast.Assign) and len(gpar.targets) == 1 and isinstance(gpar.targets[0], ast.Name) and not has_cached_prop:
                    sc = _enclosing_scope(gpar)
                    sv_nm = gpar.targets[0].id
                    if isinstance(sc, ast.Module) and (_snapshot_files_by_token(snapshot).get(sv_nm, frozenset()) - {file_path}):
                        return None
                    singleton_vars_by_scope.setdefault(id(sc), set()).add(sv_nm)
                    sl, el = statement_start_line(gpar), gpar.end_lineno or gpar.lineno
                    reps.append((t_offs[sl - 1], t_offs[el], ''))
                    continue
                if isinstance(gpar, ast.AnnAssign) and isinstance(gpar.target, ast.Name) and isinstance(gpar.annotation, ast.Name) and gpar.annotation.id == cname and not has_cached_prop:
                    sc = _enclosing_scope(gpar)
                    sv_nm = gpar.target.id
                    if isinstance(sc, ast.Module) and (_snapshot_files_by_token(snapshot).get(sv_nm, frozenset()) - {file_path}):
                        return None
                    singleton_vars_by_scope.setdefault(id(sc), set()).add(sv_nm)
                    sl, el = statement_start_line(gpar), gpar.end_lineno or gpar.lineno
                    reps.append((t_offs[sl - 1], t_offs[el], ''))
                    excl_ids.add(id(gpar.annotation))
                    continue
            if id(n) in excl_ids:
                continue
            return None

        # Second check: verify no annotation Name slipped through before AnnAssign registered it, and rewrite singleton_vars
        for sc_node in [t_mod, *(x for x in ast.walk(t_mod) if isinstance(x, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(x) not in excl_ids)]:
            svars = singleton_vars_by_scope.get(id(sc_node))
            if not svars:
                continue
            stores = [
                x
                for x in ast.walk(sc_node)
                if isinstance(x, ast.Name) and x.id in svars and isinstance(x.ctx, (ast.Store, ast.Del))
            ]
            if len(stores) != len(svars):
                return None
            for x in ast.walk(sc_node):
                if not isinstance(x, ast.Name) or x.id not in svars or isinstance(x.ctx, ast.Store):
                    continue
                par = t_parents.get(id(x))
                if not (isinstance(par, ast.Attribute) and par.value is x and isinstance(par.ctx, ast.Load)):
                    return None
                attr = par.attr
                if attr in consts:
                    s, e = _node_byte_span(par, t_offs, t_src)
                    reps.append((s, e, consts[attr][1]))
                    used_syms.add(consts[attr][1])
                    continue
                if attr in methods:
                    mt = methods[attr]
                    gpar = t_parents.get(id(par))
                    if mt.kind in ('property', 'cached_property'):
                        s, e = _node_byte_span(par, t_offs, t_src)
                        reps.append((s, e, f'{mt.new_name}()'))
                        used_syms.add(mt.new_name)
                        continue
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        s, e = _node_byte_span(par, t_offs, t_src)
                        reps.append((s, e, mt.new_name))
                        used_syms.add(mt.new_name)
                        continue
                return None
        return (reps, used_syms)

    # Emit top-level constants and functions in body_order
    emitted_blocks: list[str] = []
    for item_kind, item_nm in body_order:
        if item_kind == 'const':
            cst, new_cnm = consts[item_nm]
            val = cst.value if isinstance(cst, (ast.Assign, ast.AnnAssign)) else None
            if val is None:
                return None
            val_s = _node_src(val, offsets, source)
            emitted_blocks.append(f'{new_cnm} = {val_s}\n')
        else:
            minfo = methods[item_nm]
            fn = minfo.node
            recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
            sig = _format_extra_params(fn, offsets, source, skip_first=minfo.kind != 'staticmethod')
            if sig is None:
                return None
            fn_p = _parent_map(fn)
            inner_reps: list[tuple[int, int, str]] = []
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Name) and sub.id in tuple(filter(None, (recv, cname))):
                    par = fn_p.get(id(sub))
                    if isinstance(par, ast.Attribute) and par.value is sub:
                        ps, pe = _node_byte_span(par, offsets, source)
                        if par.attr in consts:
                            inner_reps.append((ps, pe, consts[par.attr][1]))
                        elif par.attr in methods:
                            mt = methods[par.attr]
                            if mt.kind in ('property', 'cached_property'):
                                inner_reps.append((ps, pe, f'{mt.new_name}()'))
                            else:
                                inner_reps.append((ps, pe, mt.new_name))
            blk = _emit_function_block(fn, minfo.new_name, sig, inner_reps, offsets, source)
            if blk is None:
                return None
            emitted_blocks.append(blk)

    if not _passes_receiver_cluster_guard(mod, emitted_blocks):
        return None

    inside_owner = {id(n) for n in ast.walk(cls_node)} | set(all_excl)
    # Pre-exclude AnnAssign annotations for `v: Cls = Cls()`
    for st_chk in ast.walk(mod):
        if (
            isinstance(st_chk, ast.AnnAssign)
            and id(st_chk) not in inside_owner
            and isinstance(st_chk.target, ast.Name)
            and isinstance(st_chk.annotation, ast.Name)
            and st_chk.annotation.id == cname
            and isinstance(st_chk.value, ast.Call)
            and isinstance(st_chk.value.func, ast.Name)
            and st_chk.value.func.id == cname
            and not st_chk.value.args
            and not st_chk.value.keywords
            and not has_cached_prop
        ):
            inside_owner.add(id(st_chk.annotation))

    owner_plan = _plan_module_uses(mod, source, offsets, parents, inside_owner)
    if owner_plan is None:
        return None
    owner_reps, _ = owner_plan
    cls_s = offsets[statement_start_line(cls_node) - 1]
    cls_e = offsets[cls_node.end_lineno or cls_node.lineno]
    out: dict[str, list[tuple[int, int, str]]] = {
        file_path: [*all_reps, *owner_reps, (cls_s, cls_e, '\n'.join(emitted_blocks))]
    }

    for cfp in consumer_fps:
        pm = parsed_by_fp[cfp]
        assert isinstance(pm.module, ast.Module)
        c_offs = _line_offsets(pm.source)
        c_par = _parent_map(pm.module)
        b = _bindings_for_parsed_module(pm, pm.module_name, cfp)
        b.collect_module(pm.module)
        # Find import nodes first to exclude them during AST walk
        ok_pre, _, imp_excl = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, ())
        if not ok_pre:
            return None
        c_excl = set(imp_excl)
        for st_chk in ast.walk(pm.module):
            if (
                isinstance(st_chk, ast.AnnAssign)
                and isinstance(st_chk.target, ast.Name)
                and isinstance(st_chk.annotation, ast.Name)
                and st_chk.annotation.id == cname
                and isinstance(st_chk.value, ast.Call)
                and isinstance(st_chk.value.func, ast.Name)
                and st_chk.value.func.id == cname
                and not st_chk.value.args
                and not st_chk.value.keywords
                and not has_cached_prop
            ):
                c_excl.add(id(st_chk.annotation))
        c_plan = _plan_module_uses(pm.module, pm.source, c_offs, c_par, c_excl)
        if c_plan is None:
            return None
        c_reps, c_used = c_plan
        ok_imp, imp_rep, _ = _rewrite_consumer_import_stmt(
            pm.module, pm.source, c_offs, owner_module_name, b, cname, sorted(c_used)
        )
        if not ok_imp or imp_rep is None:
            return None
        out[cfp] = [imp_rep, *c_reps]
    return out


def _extract_dataclass_default_expr(val: ast.expr | None, offsets: list[int], source: str) -> tuple[bool, str | None]:
    """Return ``(ok, default_expr_or_None)`` for a dataclass field value."""
    if val is None:
        return (True, None)
    if isinstance(val, ast.Call):
        fn = val.func
        leaf = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else '')
        if leaf == 'field':
            kws = {k.arg: k.value for k in val.keywords if k.arg is not None}
            if any(k.arg is None for k in val.keywords):
                return (False, None)
            if 'init' in kws and isinstance(kws['init'], ast.Constant) and kws['init'].value is False:
                return (False, None)
            if 'default' in kws:
                c = _clean_one_line_expr(kws['default'], offsets, source)
                return (c is not None, c)
            if 'default_factory' in kws:
                df = kws['default_factory']
                if isinstance(df, ast.Name) and df.id == 'tuple':
                    return (True, '()')
                if isinstance(df, ast.Name) and df.id == 'frozenset':
                    return (True, 'frozenset()')
                return (False, None)
            return (True, None)
    c = _clean_one_line_expr(val, offsets, source)
    return (c is not None, c)


def _try_plan_single_field_scalar_box(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: Mapping[int, ast.AST],
    consumer_fps: Sequence[str],
    all_reps: Sequence[tuple[int, int, str]],
    all_excl: set[int],
) -> dict[str, list[tuple[int, int, str]]] | None:
    if len(consumer_fps) > 5:
        return None
    for b in cls_node.bases:
        bname = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bname not in _PASSIVE_BASES:
            return None
    is_dc = False
    for dec in cls_node.decorator_list:
        if _is_dataclass_dec(dec):
            is_dc = True
        else:
            return None

    cname = cls_node.name
    prefix = _snake_prefix(cname, private=not bool(consumer_fps))
    used_names = _module_used_top_names(mod)
    parsed_by_fp = {pm.file_path: pm for pm in snapshot.parsed_modules}
    for cfp in consumer_fps:
        cpm = parsed_by_fp[cfp]
        if isinstance(cpm.module, ast.Module):
            used_names |= _module_used_top_names(cpm.module)

    field_name: str | None = None
    inner_type_src: str | None = None
    default_src: str | None = None
    methods: dict[str, _MethodInfo] = {}
    method_order: list[str] = []
    init_node: ast.FunctionDef | None = None

    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if is_dc and isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ann_u = ast.unparse(st.annotation)
            if ann_u.startswith('ClassVar'):
                return None
            if field_name is not None:
                return None
            ok_def, def_s = _extract_dataclass_default_expr(st.value, offsets, source)
            if not ok_def:
                return None
            it_c = _clean_one_line_expr(st.annotation, offsets, source)
            if it_c is None or cname in set(_IDENT_TOKEN_RE.findall(it_c)):
                return None
            field_name = st.target.id
            inner_type_src = it_c
            default_src = def_s
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name == '__init__' and not is_dc:
                init_node = st
                continue
            if st.name.startswith('__') and st.name.endswith('__'):
                return None
            decs = [_dec_name(d) for d in st.decorator_list]
            if any(d not in ('staticmethod', 'classmethod', 'property') for d in decs) or len(decs) > 1:
                return None
            kind = decs[0] if decs else 'instance'
            if kind != 'staticmethod' and (not st.args.args or st.args.posonlyargs):
                return None
            for sub in ast.walk(st):
                if isinstance(sub, (ast.ClassDef, ast.Yield, ast.YieldFrom, ast.Await)):
                    return None
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'super':
                    return None
            methods[st.name] = _MethodInfo(st, kind, _fresh_name(f'{prefix}_{st.name.lstrip("_")}', used_names))
            method_order.append(st.name)
            continue
        return None

    if not is_dc:
        if init_node is None or init_node.decorator_list or len(init_node.args.args) != 2 or init_node.args.posonlyargs or init_node.args.kwonlyargs or init_node.args.vararg or init_node.args.kwarg:
            return None
        recv_a, val_a = init_node.args.args
        if val_a.annotation is None or len(init_node.body) != 1:
            return None
        b0 = init_node.body[0]
        if not (
            isinstance(b0, ast.Assign)
            and len(b0.targets) == 1
            and isinstance(b0.targets[0], ast.Attribute)
            and isinstance(b0.targets[0].value, ast.Name)
            and b0.targets[0].value.id == recv_a.arg
            and isinstance(b0.value, ast.Name)
            and b0.value.id == val_a.arg
        ):
            return None
        if b0.targets[0].attr != val_a.arg:
            return None
        it_c = _clean_one_line_expr(val_a.annotation, offsets, source)
        if it_c is None or cname in set(_IDENT_TOKEN_RE.findall(it_c)):
            return None
        if init_node.args.defaults:
            dc = _clean_one_line_expr(init_node.args.defaults[0], offsets, source)
            if dc is None:
                return None
            default_src = dc
        field_name = val_a.arg
        inner_type_src = it_c

    if field_name is None or inner_type_src is None:
        return None
    # FreeFunctionReceiverClusterDetector is enforced accurately for local classes by _passes_receiver_cluster_guard

    def _extract_ctor_arg_src(call: ast.Call, c_offs: list[int], c_src: str) -> str | None:
        if len(call.args) == 1 and not call.keywords and not isinstance(call.args[0], ast.Starred):
            return _node_src(call.args[0], c_offs, c_src)
        if not call.args and len(call.keywords) == 1 and call.keywords[0].arg == field_name:
            return _node_src(call.keywords[0].value, c_offs, c_src)
        if not call.args and not call.keywords and default_src is not None:
            return default_src
        return None

    emitted_funcs: list[str] = []
    classmethod_returns_box: set[str] = set()

    for mname in method_order:
        minfo = methods[mname]
        fn = minfo.node
        recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
        fn_parents = _parent_map(fn)
        inner_reps: list[tuple[int, int, str]] = []

        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id == recv and minfo.kind in ('instance', 'property'):
                if _is_in_annotation(sub, fn_parents):
                    s, e = _node_byte_span(sub, offsets, source)
                    inner_reps.append((s, e, inner_type_src))
                    continue
                par = fn_parents.get(id(sub))
                if isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load):
                    attr = par.attr
                    ps, pe = _node_byte_span(par, offsets, source)
                    if attr == field_name:
                        inner_reps.append((ps, pe, recv))
                        continue
                    if attr in methods:
                        mt = methods[attr]
                        gpar = fn_parents.get(id(par))
                        if mt.kind == 'property':
                            if isinstance(gpar, ast.Call) and gpar.func is par:
                                return None
                            inner_reps.append((ps, pe, f'{mt.new_name}({recv})'))
                            continue
                        if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is par:
                            cs, ce = _node_byte_span(gpar, offsets, source)
                            if gpar.args or gpar.keywords:
                                inner_reps.append((cs, pe + 1, f'{mt.new_name}({recv}, '))
                            else:
                                inner_reps.append((cs, ce, f'{mt.new_name}({recv})'))
                            continue
                        if mt.kind in ('staticmethod', 'classmethod') and isinstance(gpar, ast.Call) and gpar.func is par:
                            inner_reps.append((ps, pe, mt.new_name))
                            continue
                return None
            if isinstance(sub, ast.Name) and (sub.id == cname or (minfo.kind == 'classmethod' and sub.id == recv)):
                if _is_in_annotation(sub, fn_parents):
                    s, e = _node_byte_span(sub, offsets, source)
                    inner_reps.append((s, e, inner_type_src))
                    continue
                par = fn_parents.get(id(sub))
                if isinstance(par, ast.Call) and par.func is sub:
                    arg_s = _extract_ctor_arg_src(par, offsets, source)
                    if arg_s is None:
                        return None
                    if minfo.kind == 'classmethod':
                        if not (isinstance(fn.returns, ast.Name) and fn.returns.id == cname):
                            return None
                        classmethod_returns_box.add(mname)
                    cs, ce = _node_byte_span(par, offsets, source)
                    inner_reps.append((cs, ce, f'({arg_s})'))
                    continue
                if isinstance(par, ast.Attribute) and par.value is sub and par.attr in methods and methods[par.attr].kind in ('staticmethod', 'classmethod'):
                    gpar = fn_parents.get(id(par))
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        ps, pe = _node_byte_span(par, offsets, source)
                        inner_reps.append((ps, pe, methods[par.attr].new_name))
                        continue
                return None

        extra_params = _format_extra_params(fn, offsets, source, skip_first=minfo.kind != 'staticmethod')
        if extra_params is None:
            return None
        if minfo.kind in ('instance', 'property'):
            full_params = f'{recv}: {inner_type_src}, {extra_params}' if extra_params else f'{recv}: {inner_type_src}'
        else:
            full_params = extra_params
        blk = _emit_function_block(fn, minfo.new_name, full_params, inner_reps, offsets, source)
        if blk is None:
            return None
        emitted_funcs.append(blk)

    if not _passes_receiver_cluster_guard(mod, emitted_funcs):
        return None

    # Identify identifiers inside inner_type_src so cross-file annotations can import them if needed
    inner_type_ast = ast.parse(inner_type_src, mode='eval').body
    inner_type_names = {n.id for n in ast.walk(inner_type_ast) if isinstance(n, ast.Name)} - _BUILTIN_NAMES
    owner_bindings = _bindings_for_parsed_module(
        next(pm for pm in snapshot.parsed_modules if pm.file_path == file_path),
        owner_module_name,
        file_path,
    )
    owner_bindings.collect_module(mod)

    def _plan_box_in_module(
        t_mod: ast.Module,
        t_src: str,
        t_offs: list[int],
        t_parents: Mapping[int, ast.AST],
        excl_ids: set[int],
    ) -> tuple[list[tuple[int, int, str]], set[str], bool] | None:
        ext_reps: list[tuple[int, int, str]] = []
        used_syms: set[str] = set()
        wrote_ann = False

        funcs_returning_box: set[str] = {
            st.name
            for st in t_mod.body
            if isinstance(st, ast.FunctionDef) and isinstance(st.returns, ast.Name) and st.returns.id == cname
        }
        func_box_param_positions: dict[str, set[int]] = {}
        func_box_param_names: dict[str, set[str]] = {}
        for st in t_mod.body:
            if isinstance(st, ast.FunctionDef):
                for idx_a, a in enumerate(st.args.args):
                    if isinstance(a.annotation, ast.Name) and a.annotation.id == cname:
                        func_box_param_positions.setdefault(st.name, set()).add(idx_a)
                        func_box_param_names.setdefault(st.name, set()).add(a.arg)
                for a in st.args.kwonlyargs:
                    if isinstance(a.annotation, ast.Name) and a.annotation.id == cname:
                        func_box_param_names.setdefault(st.name, set()).add(a.arg)

        def _is_box_producing_expr(expr: ast.expr) -> bool:
            if isinstance(expr, ast.Call):
                if isinstance(expr.func, ast.Name) and (expr.func.id == cname or expr.func.id in funcs_returning_box):
                    return True
                if (
                    isinstance(expr.func, ast.Attribute)
                    and isinstance(expr.func.value, ast.Name)
                    and expr.func.value.id == cname
                    and expr.func.attr in classmethod_returns_box
                ):
                    return True
            return False

        def _rewrite_box_attr_use(recv_expr_src: str, attr_node: ast.Attribute) -> bool:
            attr = attr_node.attr
            ps, pe = _node_byte_span(attr_node, t_offs, t_src)
            if attr == field_name:
                ext_reps.append((ps, pe, recv_expr_src))
                return True
            if attr in methods:
                mt = methods[attr]
                gpar = t_parents.get(id(attr_node))
                if mt.kind == 'property':
                    ext_reps.append((ps, pe, f'{mt.new_name}({recv_expr_src})'))
                    used_syms.add(mt.new_name)
                    return True
                if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is attr_node:
                    cs, ce = _node_byte_span(gpar, t_offs, t_src)
                    used_syms.add(mt.new_name)
                    if gpar.args or gpar.keywords:
                        ext_reps.append((cs, pe + 1, f'{mt.new_name}({recv_expr_src}, '))
                    else:
                        ext_reps.append((cs, ce, f'{mt.new_name}({recv_expr_src})'))
                    return True
            return False

        # Support module-level `CONST = Box(...)` constants too!
        mod_const_boxes: set[str] = set()
        for st in t_mod.body:
            if id(st) in excl_ids:
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name) and _is_box_producing_expr(st.value):
                mod_const_boxes.add(st.targets[0].id)
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and isinstance(st.annotation, ast.Name) and st.annotation.id == cname and st.value is not None and _is_box_producing_expr(st.value):
                mod_const_boxes.add(st.target.id)

        fn_scopes: list[ast.AST] = [n for n in ast.walk(t_mod) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(n) not in excl_ids]
        box_vars_by_scope: dict[int, set[str]] = {}
        if mod_const_boxes:
            box_vars_by_scope[id(t_mod)] = mod_const_boxes

        for sc in fn_scopes:
            assert isinstance(sc, (ast.FunctionDef, ast.AsyncFunctionDef))
            bvars: set[str] = set()
            for a in (*sc.args.posonlyargs, *sc.args.args, *sc.args.kwonlyargs):
                if isinstance(a.annotation, ast.Name) and a.annotation.id == cname:
                    bvars.add(a.arg)
                elif a.annotation is not None and any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(a.annotation)):
                    return None
            if sc.returns is not None and not (isinstance(sc.returns, ast.Name) and sc.returns.id == cname):
                if any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(sc.returns)):
                    return None
            for st in ast.walk(sc):
                if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                    if _is_box_producing_expr(st.value) or (isinstance(st.value, ast.Name) and st.value.id in mod_const_boxes):
                        bvars.add(st.targets[0].id)
                    elif st.targets[0].id in bvars:
                        return None
                elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                    if isinstance(st.annotation, ast.Name) and st.annotation.id == cname:
                        bvars.add(st.target.id)
                    elif any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(st.annotation)):
                        return None
            if bvars:
                for sub in ast.iter_child_nodes(sc):
                    for d in ast.walk(sub):
                        if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if any(isinstance(x, ast.Name) and x.id in bvars for x in ast.walk(d)):
                                return None
                box_vars_by_scope[id(sc)] = bvars

        # Verify module-level box constants are never imported externally and only used safely in t_mod
        if mod_const_boxes:
            for mc in mod_const_boxes:
                if _snapshot_files_by_token(snapshot).get(mc, frozenset()) - {file_path}:
                    return None
            for n in ast.walk(t_mod):
                if id(n) in excl_ids or not isinstance(n, ast.Name) or n.id not in mod_const_boxes or isinstance(n.ctx, ast.Store):
                    continue
                if isinstance(n.ctx, ast.Del):
                    return None
                par = t_parents.get(id(n))
                if isinstance(par, ast.arg) and par in [d for st in t_mod.body if isinstance(st, ast.FunctionDef) for d in st.args.defaults]:
                    continue
                # Allow as default value of parameter annotated `: Box`!
                if isinstance(par, (ast.FunctionDef, ast.AsyncFunctionDef)) and (n in par.args.defaults or n in par.args.kw_defaults):
                    continue
                if isinstance(par, ast.AnnAssign) and par.value is n and isinstance(par.annotation, ast.Name) and par.annotation.id == cname:
                    continue
                if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
                    if _rewrite_box_attr_use(n.id, par):
                        continue
                return None

        for sc in fn_scopes:
            if id(sc) not in box_vars_by_scope:
                continue
            bvars = box_vars_by_scope[id(sc)]
            assert isinstance(sc, (ast.FunctionDef, ast.AsyncFunctionDef))
            sc_returns_box = isinstance(sc.returns, ast.Name) and sc.returns.id == cname
            for n in ast.walk(sc):
                if not isinstance(n, ast.Name) or n.id not in bvars or isinstance(n.ctx, ast.Store):
                    continue
                if isinstance(n.ctx, ast.Del):
                    return None
                par = t_parents.get(id(n))
                if isinstance(par, ast.Return) and par.value is n and sc_returns_box:
                    continue
                if isinstance(par, ast.Call) and isinstance(par.func, ast.Name):
                    fn_nm = par.func.id
                    if n in par.args and par.args.index(n) in func_box_param_positions.get(fn_nm, set()):
                        continue
                if isinstance(par, ast.keyword) and par.value is n:
                    gpar = t_parents.get(id(par))
                    if isinstance(gpar, ast.Call) and isinstance(gpar.func, ast.Name) and par.arg in func_box_param_names.get(gpar.func.id, set()):
                        continue
                if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
                    if _rewrite_box_attr_use(n.id, par):
                        continue
                return None

        for n in ast.walk(t_mod):
            if id(n) in excl_ids:
                continue
            if isinstance(n, ast.Constant) and n.value == cname:
                return None
            if not isinstance(n, ast.Name) or n.id != cname:
                continue
            if _is_in_annotation(n, t_parents):
                par = t_parents.get(id(n))
                if not isinstance(par, (ast.arg, ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign)):
                    return None
                if isinstance(par, ast.AnnAssign) and isinstance(t_parents.get(id(par)), ast.ClassDef):
                    return None
                s, e = _node_byte_span(n, t_offs, t_src)
                ext_reps.append((s, e, inner_type_src))
                wrote_ann = True
                continue
            par = t_parents.get(id(n))
            if isinstance(par, ast.Call) and par.func is n:
                arg_s = _extract_ctor_arg_src(par, t_offs, t_src)
                if arg_s is None:
                    return None
                gpar = t_parents.get(id(par))
                if isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load):
                    if not _rewrite_box_attr_use(f'({arg_s})', gpar):
                        return None
                    continue
                if isinstance(gpar, (ast.Assign, ast.AnnAssign, ast.Return)) and gpar.value is par:
                    cs, ce = _node_byte_span(par, t_offs, t_src)
                    ext_reps.append((cs, ce, f'({arg_s})'))
                    continue
                return None
            if isinstance(par, ast.Attribute) and par.value is n and par.attr in methods and methods[par.attr].kind in ('classmethod', 'staticmethod'):
                mt = methods[par.attr]
                gpar = t_parents.get(id(par))
                if not (isinstance(gpar, ast.Call) and gpar.func is par):
                    return None
                ggpar = t_parents.get(id(gpar))
                used_syms.add(mt.new_name)
                if par.attr in classmethod_returns_box:
                    if isinstance(ggpar, ast.Attribute) and ggpar.value is gpar:
                        ps, pe = _node_byte_span(par, t_offs, t_src)
                        _, ce = _node_byte_span(gpar, t_offs, t_src)
                        call_rest = t_src[pe:ce]
                        if not _rewrite_box_attr_use(f'{mt.new_name}{call_rest}', ggpar):
                            return None
                        continue
                    if not (
                        (isinstance(ggpar, ast.Assign) and ggpar.value is gpar and len(ggpar.targets) == 1 and isinstance(ggpar.targets[0], ast.Name))
                        or (isinstance(ggpar, ast.AnnAssign) and ggpar.value is gpar and isinstance(ggpar.target, ast.Name))
                        or (isinstance(ggpar, ast.Return) and ggpar.value is gpar)
                    ):
                        return None
                ps, pe = _node_byte_span(par, t_offs, t_src)
                ext_reps.append((ps, pe, mt.new_name))
                continue
            return None

        return (ext_reps, used_syms, wrote_ann)

    inside_owner = {id(n) for n in ast.walk(cls_node)} | set(all_excl)
    owner_res = _plan_box_in_module(mod, source, offsets, parents, inside_owner)
    if owner_res is None:
        return None
    owner_reps, _, _ = owner_res
    cls_s = offsets[statement_start_line(cls_node) - 1]
    cls_e = offsets[cls_node.end_lineno or cls_node.lineno]
    out: dict[str, list[tuple[int, int, str]]] = {
        file_path: [*all_reps, *owner_reps, (cls_s, cls_e, '\n'.join(emitted_funcs))]
    }

    for cfp in consumer_fps:
        pm = parsed_by_fp[cfp]
        assert isinstance(pm.module, ast.Module)
        c_offs = _line_offsets(pm.source)
        c_par = _parent_map(pm.module)
        b = _bindings_for_parsed_module(pm, pm.module_name, cfp)
        b.collect_module(pm.module)
        ok_pre, _, imp_excl = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, ())
        if not ok_pre:
            return None
        c_res = _plan_box_in_module(pm.module, pm.source, c_offs, c_par, imp_excl)
        if c_res is None:
            return None
        c_reps, c_used, c_wrote_ann = c_res
        extra_owner_type_imps: list[str] = []
        if c_wrote_ann:
            for tnm in sorted(inner_type_names):
                if tnm in b.all_bound:
                    continue
                # Can only import from owner_mod if tnm is locally defined in owner_mod!
                if tnm in owner_bindings.local_defs:
                    extra_owner_type_imps.append(tnm)
                else:
                    return None
        needed_imps = sorted(c_used | set(extra_owner_type_imps))
        ok_imp, imp_rep, _ = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, needed_imps)
        if not ok_imp or imp_rep is None:
            return None
        out[cfp] = [imp_rep, *c_reps]
    return out


def _try_plan_non_escaping_procedure(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    owner_module_name: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: Mapping[int, ast.AST],
    consumer_fps: Sequence[str],
    all_reps: Sequence[tuple[int, int, str]],
    all_excl: set[int],
) -> dict[str, list[tuple[int, int, str]]] | None:
    if len(consumer_fps) > 5:
        return None
    for b in cls_node.bases:
        bname = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bname not in _PASSIVE_BASES:
            return None
    is_dc = False
    for dec in cls_node.decorator_list:
        if _is_dataclass_dec(dec):
            is_dc = True
        else:
            return None

    cname = cls_node.name
    prefix = _snake_prefix(cname, private=not bool(consumer_fps))
    used_names = _module_used_top_names(mod)
    parsed_by_fp = {pm.file_path: pm for pm in snapshot.parsed_modules}
    for cfp in consumer_fps:
        cpm = parsed_by_fp[cfp]
        if isinstance(cpm.module, ast.Module):
            used_names |= _module_used_top_names(cpm.module)

    fields: list[tuple[str, str, str | None]] = []
    methods: dict[str, _MethodInfo] = {}
    method_order: list[str] = []
    init_node: ast.FunctionDef | None = None
    has_cached_prop = False

    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if is_dc and isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ann_u = ast.unparse(st.annotation)
            if ann_u.startswith('ClassVar'):
                return None
            ok_def, d_src = _extract_dataclass_default_expr(st.value, offsets, source)
            if not ok_def:
                return None
            t_src = _clean_one_line_expr(st.annotation, offsets, source)
            if t_src is None or cname in set(_IDENT_TOKEN_RE.findall(t_src)):
                return None
            fields.append((st.target.id, t_src, d_src))
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name == '__init__' and not is_dc:
                init_node = st
                continue
            if st.name.startswith('__') and st.name.endswith('__'):
                return None
            decs = [_dec_name(d) for d in st.decorator_list]
            if any(d not in _ALLOWED_METHOD_DECS for d in decs) or len(decs) > 1:
                return None
            kind = decs[0] if decs else 'instance'
            if kind == 'cached_property':
                has_cached_prop = True
            if kind != 'staticmethod' and (not st.args.args or st.args.posonlyargs):
                return None
            for sub in ast.walk(st):
                if isinstance(sub, (ast.ClassDef, ast.Yield, ast.YieldFrom, ast.Await)):
                    return None
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'super':
                    return None
            methods[st.name] = _MethodInfo(st, kind, _fresh_name(f'{prefix}_{st.name.lstrip("_")}', used_names))
            method_order.append(st.name)
            continue
        return None

    if not is_dc:
        if init_node is None or init_node.decorator_list or init_node.args.posonlyargs or init_node.args.vararg or init_node.args.kwarg or not init_node.args.args:
            return None
        recv_init = init_node.args.args[0].arg
        pos_init = init_node.args.args[1:]
        n_def = len(init_node.args.defaults)
        def_s = len(pos_init) - n_def
        param_meta: dict[str, tuple[str, str | None]] = {}
        param_seq: list[str] = []
        for i, a in enumerate(pos_init):
            ann_s = _clean_one_line_expr(a.annotation, offsets, source) if a.annotation is not None else 'object'
            d_s = _clean_one_line_expr(init_node.args.defaults[i - def_s], offsets, source) if i >= def_s else None
            if ann_s is None or (i >= def_s and d_s is None):
                return None
            param_meta[a.arg] = (ann_s, d_s)
            param_seq.append(a.arg)
        for a, kd in zip(init_node.args.kwonlyargs, init_node.args.kw_defaults, strict=True):
            ann_s = _clean_one_line_expr(a.annotation, offsets, source) if a.annotation is not None else 'object'
            d_s = _clean_one_line_expr(kd, offsets, source) if kd is not None else None
            if ann_s is None or (kd is not None and d_s is None):
                return None
            param_meta[a.arg] = (ann_s, d_s)
            param_seq.append(a.arg)
        attr_by_param: dict[str, str] = {}
        for ist in init_node.body:
            if (
                isinstance(ist, ast.Assign)
                and len(ist.targets) == 1
                and isinstance(ist.targets[0], ast.Attribute)
                and isinstance(ist.targets[0].value, ast.Name)
                and ist.targets[0].value.id == recv_init
                and isinstance(ist.value, ast.Name)
                and ist.value.id in param_meta
            ):
                attr_by_param[ist.value.id] = ist.targets[0].attr
            else:
                return None
        if set(attr_by_param) != set(param_seq) or len(set(attr_by_param.values())) != len(param_seq):
            return None
        fields = [(p, param_meta[p][0], param_meta[p][1]) for p in param_seq]
        field_attr_to_param = {attr_by_param[p]: p for p in param_seq}
    else:
        field_attr_to_param = {fnm: fnm for fnm, _, _ in fields}

    if not fields or not methods or len(fields) > 10:
        return None

    field_param_names = [fnm for fnm, _, _ in fields]
    field_defaults = {fnm: d for fnm, _, d in fields if d is not None}
    kw_param_for_field = {fnm: f'_f_{fnm.lstrip("_")}' for fnm in field_param_names}

    def _bind_ctor_call_kwargs(call: ast.Call, c_offs: list[int], c_src: str) -> dict[str, str] | None:
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            return None
        if len(call.args) > len(field_param_names):
            return None
        bound: dict[str, str] = {}
        for idx_a, a in enumerate(call.args):
            ac = _clean_one_line_expr(a, c_offs, c_src)
            if ac is None:
                return None
            bound[field_param_names[idx_a]] = ac
        for kw in call.keywords:
            assert kw.arg is not None
            if kw.arg not in kw_param_for_field or kw.arg in bound:
                return None
            kc = _clean_one_line_expr(kw.value, c_offs, c_src)
            if kc is None:
                return None
            bound[kw.arg] = kc
        for fnm in field_param_names:
            if fnm not in bound:
                if fnm in field_defaults:
                    bound[fnm] = field_defaults[fnm]
                else:
                    return None
        return bound

    def _format_bound_field_kwargs(bound: Mapping[str, str]) -> str:
        return ', '.join(f'{kw_param_for_field[fnm]}={bound[fnm]}' for fnm in field_param_names)

    factories: dict[str, ast.FunctionDef] = {}
    for mname, minfo in methods.items():
        if minfo.kind == 'classmethod':
            fn = minfo.node
            if not fn.body or not isinstance(fn.body[-1], ast.Return) or not isinstance(fn.body[-1].value, ast.Call):
                return None
            rcall = fn.body[-1].value
            recv = fn.args.args[0].arg
            if not (isinstance(rcall.func, ast.Name) and rcall.func.id in (recv, cname)):
                return None
            fn_p = _parent_map(fn)
            for sub in ast.walk(fn):
                if sub is rcall.func:
                    continue
                if isinstance(sub, ast.Name) and sub.id in (recv, cname) and not _is_in_annotation(sub, fn_p):
                    return None
            if _bind_ctor_call_kwargs(rcall, offsets, source) is None:
                return None
            factories[mname] = fn

    # Check internal method accesses (also refuse cached_property accessed > 1 time inside methods)
    internal_cached_reads = 0
    for mname, minfo in methods.items():
        if minfo.kind == 'classmethod':
            continue
        fn = minfo.node
        recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
        fn_p = _parent_map(fn)
        fn_arg_names = {a.arg for a in (*fn.args.args, *fn.args.kwonlyargs)}
        if fn_arg_names & set(kw_param_for_field.values()):
            return None
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in tuple(filter(None, (recv, cname))):
                if _is_in_annotation(sub, fn_p):
                    return None
                par = fn_p.get(id(sub))
                if not (isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load)):
                    return None
                if sub.id == cname:
                    if par.attr in methods and methods[par.attr].kind == 'staticmethod':
                        gpar = fn_p.get(id(par))
                        if isinstance(gpar, ast.Call) and gpar.func is par:
                            continue
                    return None
                if par.attr in field_attr_to_param:
                    continue
                if par.attr in methods and par.attr not in factories:
                    mt = methods[par.attr]
                    gpar = fn_p.get(id(par))
                    if mt.kind in ('property', 'cached_property'):
                        if mt.kind == 'cached_property':
                            internal_cached_reads += 1
                        if isinstance(gpar, ast.Call) and gpar.func is par:
                            return None
                        continue
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        continue
                return None
    if has_cached_prop and internal_cached_reads > 0:
        return None

    needed_factory_combos: dict[tuple[str, str], str] = {}

    def _get_factory_combo_name(fac_name: str, target_mname: str) -> str:
        key = (fac_name, target_mname)
        if key not in needed_factory_combos:
            needed_factory_combos[key] = _fresh_name(f'{prefix}_{fac_name.lstrip("_")}_{target_mname.lstrip("_")}', used_names)
        return needed_factory_combos[key]

    def _plan_proc_in_module(
        t_mod: ast.Module,
        t_src: str,
        t_offs: list[int],
        t_parents: Mapping[int, ast.AST],
        excl_ids: set[int],
    ) -> tuple[list[tuple[int, int, str]], set[str]] | None:
        ext_reps: list[tuple[int, int, str]] = []
        used_syms: set[str] = set()

        def _enclosing_fn(node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
            cur = node
            while id(cur) in t_parents:
                cur = t_parents[id(cur)]
                if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    return cur
            return None

        handled_ctor_calls: set[int] = set()
        handled_ann_names: set[int] = set()

        for fn_scope in (n for n in ast.walk(t_mod) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(n) not in excl_ids):
            fn_local_names = {x.id for x in ast.walk(fn_scope) if isinstance(x, ast.Name)}
            for st in ast.walk(fn_scope):
                if not isinstance(st, (ast.Assign, ast.AnnAssign)) or not isinstance(st.value, ast.Call):
                    continue
                call = st.value
                is_direct_ctor = isinstance(call.func, ast.Name) and call.func.id == cname
                is_factory_ctor = (
                    isinstance(call.func, ast.Attribute)
                    and isinstance(call.func.value, ast.Name)
                    and call.func.value.id == cname
                    and call.func.attr in factories
                )
                if not (is_direct_ctor or is_factory_ctor):
                    continue
                if _enclosing_fn(st) is not fn_scope:
                    return None
                if isinstance(st, ast.Assign):
                    if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
                        return None
                    vname = st.targets[0].id
                    store_target = st.targets[0]
                else:
                    if not isinstance(st.target, ast.Name) or not (isinstance(st.annotation, ast.Name) and st.annotation.id == cname):
                        return None
                    vname = st.target.id
                    store_target = st.target
                    handled_ann_names.add(id(st.annotation))

                v_uses = [x for x in ast.walk(fn_scope) if isinstance(x, ast.Name) and x.id == vname and x is not store_target]
                if not v_uses or any(isinstance(x.ctx, (ast.Store, ast.Del)) for x in v_uses):
                    return None
                if has_cached_prop and len(v_uses) > 1:
                    return None
                for sub in ast.iter_child_nodes(fn_scope):
                    for d in ast.walk(sub):
                        if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            if any(isinstance(x, ast.Name) and x.id == vname for x in ast.walk(d)):
                                return None

                if is_factory_ctor:
                    # Handle `v = Cls.factory(...); ... v.m()` when len(v_uses) == 1
                    if len(v_uses) != 1:
                        return None
                    assert isinstance(call.func, ast.Attribute)
                    fac_nm = call.func.attr
                    vu = v_uses[0]
                    par = t_parents.get(id(vu))
                    if not (isinstance(par, ast.Attribute) and par.value is vu and isinstance(par.ctx, ast.Load)):
                        return None
                    t_attr = par.attr
                    if t_attr not in methods or t_attr in factories or methods[t_attr].kind == 'staticmethod':
                        return None
                    t_mt = methods[t_attr]
                    gpar = t_parents.get(id(par))
                    _, fe = _node_byte_span(call.func, t_offs, t_src)
                    _, ce_fac = _node_byte_span(call, t_offs, t_src)
                    fac_call_args_inner = t_src[fe + 1 : ce_fac - 1].strip()
                    if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
                        return None
                    if t_mt.kind in ('property', 'cached_property'):
                        combo_nm = _get_factory_combo_name(fac_nm, t_attr)
                        used_syms.add(combo_nm)
                        ps, pe = _node_byte_span(par, t_offs, t_src)
                        ext_reps.append((ps, pe, f'{combo_nm}({fac_call_args_inner})'))
                    elif (
                        t_mt.kind == 'instance'
                        and isinstance(gpar, ast.Call)
                        and gpar.func is par
                        and not gpar.args
                        and not gpar.keywords
                        and len(t_mt.node.args.args) == 1
                        and not t_mt.node.args.kwonlyargs
                        and t_mt.node.args.vararg is None
                        and t_mt.node.args.kwarg is None
                    ):
                        combo_nm = _get_factory_combo_name(fac_nm, t_attr)
                        used_syms.add(combo_nm)
                        cs, ce = _node_byte_span(gpar, t_offs, t_src)
                        ext_reps.append((cs, ce, f'{combo_nm}({fac_call_args_inner})'))
                    else:
                        return None
                    handled_ctor_calls.add(id(call.func.value))
                    s_ln = statement_start_line(st)
                    e_ln = st.end_lineno or st.lineno
                    ext_reps.append((t_offs[s_ln - 1], t_offs[e_ln], ''))
                    continue

                bound = _bind_ctor_call_kwargs(call, t_offs, t_src)
                if bound is None:
                    return None
                s_ln = statement_start_line(st)
                e_ln = st.end_lineno or st.lineno
                stmt_indent = ' ' * st.col_offset

                # If used > 1 time or args may have side effects, bind once into local temporaries at `st`!
                rebound_in_fn = {
                    x.id for x in ast.walk(fn_scope) if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))
                }
                all_simple_immut = all(
                    isinstance((ea := ast.parse(es, mode='eval').body), ast.Constant)
                    or (isinstance(ea, ast.Name) and ea.id not in rebound_in_fn)
                    for es in bound.values()
                )
                if len(v_uses) == 1 and all_simple_immut:
                    use_bound = bound
                    stmt_rep = ''
                else:
                    # Emit `_v_f1 = ...` at `st` in exact field order (only if call has no out-of-order kw side effects)
                    if call.keywords and len(call.keywords) > 1:
                        kw_order = [k.arg for k in call.keywords if k.arg is not None]
                        expected_sub = [f for f in field_param_names if f in kw_order]
                        if kw_order != expected_sub:
                            return None
                    tmp_bound: dict[str, str] = {}
                    lhs_list: list[str] = []
                    rhs_list: list[str] = []
                    for fnm in field_param_names:
                        es = bound[fnm]
                        ea = ast.parse(es, mode='eval').body
                        if isinstance(ea, ast.Constant):
                            tmp_bound[fnm] = es
                        else:
                            t_var = _fresh_name(f'_{vname.lstrip("_")}_{fnm.lstrip("_")}', fn_local_names)
                            tmp_bound[fnm] = t_var
                            lhs_list.append(t_var)
                            rhs_list.append(es)
                    use_bound = tmp_bound
                    if not lhs_list:
                        stmt_rep = ''
                    elif len(lhs_list) == 1:
                        stmt_rep = f'{stmt_indent}{lhs_list[0]} = {rhs_list[0]}\n'
                    else:
                        stmt_rep = f"{stmt_indent}{', '.join(lhs_list)} = {', '.join(rhs_list)}\n"

                kw_str = _format_bound_field_kwargs(use_bound)
                for vu in v_uses:
                    par = t_parents.get(id(vu))
                    if not (isinstance(par, ast.Attribute) and par.value is vu and isinstance(par.ctx, ast.Load)):
                        return None
                    ps, pe = _node_byte_span(par, t_offs, t_src)
                    if par.attr in field_attr_to_param:
                        ext_reps.append((ps, pe, f'({use_bound[field_attr_to_param[par.attr]]})'))
                        continue
                    if par.attr in methods and par.attr not in factories:
                        mt = methods[par.attr]
                        gpar = t_parents.get(id(par))
                        if mt.kind in ('property', 'cached_property'):
                            ext_reps.append((ps, pe, f'{mt.new_name}({kw_str})'))
                            used_syms.add(mt.new_name)
                            continue
                        if mt.kind == 'staticmethod' and isinstance(gpar, ast.Call) and gpar.func is par:
                            ext_reps.append((ps, pe, mt.new_name))
                            used_syms.add(mt.new_name)
                            continue
                        if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is par:
                            if any(isinstance(k, ast.keyword) and k.arg is None for k in gpar.keywords):
                                return None
                            cs, ce = _node_byte_span(gpar, t_offs, t_src)
                            used_syms.add(mt.new_name)
                            if gpar.args or gpar.keywords:
                                call_inner = t_src[pe + 1 : ce - 1]
                                ext_reps.append((cs, ce, f'{mt.new_name}({call_inner}, {kw_str})'))
                            else:
                                ext_reps.append((cs, ce, f'{mt.new_name}({kw_str})'))
                            continue
                    return None
                handled_ctor_calls.add(id(call))
                ext_reps.append((t_offs[s_ln - 1], t_offs[e_ln], stmt_rep))

        for n in ast.walk(t_mod):
            if id(n) in excl_ids or id(n) in handled_ann_names or id(n) in handled_ctor_calls:
                continue
            if isinstance(n, ast.Constant) and n.value == cname:
                return None
            if not isinstance(n, ast.Name) or n.id != cname:
                continue
            par = t_parents.get(id(n))
            if isinstance(par, ast.Call) and par.func is n:
                if id(par) in handled_ctor_calls:
                    continue
                bound = _bind_ctor_call_kwargs(par, t_offs, t_src)
                if bound is None:
                    return None
                kw_str = _format_bound_field_kwargs(bound)
                gpar = t_parents.get(id(par))
                if not (isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load)):
                    return None
                if gpar.attr not in methods or gpar.attr in factories:
                    return None
                mt = methods[gpar.attr]
                ggpar = t_parents.get(id(gpar))
                if mt.kind in ('property', 'cached_property'):
                    gs, ge = _node_byte_span(gpar, t_offs, t_src)
                    ext_reps.append((gs, ge, f'{mt.new_name}({kw_str})'))
                    used_syms.add(mt.new_name)
                    continue
                if mt.kind == 'instance' and isinstance(ggpar, ast.Call) and ggpar.func is gpar:
                    if any(isinstance(k, ast.keyword) and k.arg is None for k in ggpar.keywords):
                        return None
                    cs, ce = _node_byte_span(ggpar, t_offs, t_src)
                    _, ge = _node_byte_span(gpar, t_offs, t_src)
                    used_syms.add(mt.new_name)
                    if ggpar.args or ggpar.keywords:
                        call_inner = t_src[ge + 1 : ce - 1]
                        ext_reps.append((cs, ce, f'{mt.new_name}({call_inner}, {kw_str})'))
                    else:
                        ext_reps.append((cs, ce, f'{mt.new_name}({kw_str})'))
                    continue
                return None
            if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
                if par.attr in methods and methods[par.attr].kind == 'staticmethod':
                    gpar = t_parents.get(id(par))
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        ps, pe = _node_byte_span(par, t_offs, t_src)
                        ext_reps.append((ps, pe, methods[par.attr].new_name))
                        used_syms.add(methods[par.attr].new_name)
                        continue
                    return None
                if par.attr in factories:
                    gpar = t_parents.get(id(par))
                    if not (isinstance(gpar, ast.Call) and gpar.func is par):
                        return None
                    ggpar = t_parents.get(id(gpar))
                    if not (isinstance(ggpar, ast.Attribute) and ggpar.value is gpar and isinstance(ggpar.ctx, ast.Load)):
                        return None
                    t_attr = ggpar.attr
                    if t_attr not in methods or t_attr in factories or methods[t_attr].kind == 'staticmethod':
                        return None
                    t_mt = methods[t_attr]
                    gggpar = t_parents.get(id(ggpar))
                    if t_mt.kind in ('property', 'cached_property'):
                        combo_nm = _get_factory_combo_name(par.attr, t_attr)
                        used_syms.add(combo_nm)
                        ps, pe = _node_byte_span(par, t_offs, t_src)
                        _, ge = _node_byte_span(gpar, t_offs, t_src)
                        _, gge = _node_byte_span(ggpar, t_offs, t_src)
                        ext_reps.append((ps, gge, f'{combo_nm}{t_src[pe:ge]}'))
                        continue
                    if (
                        t_mt.kind == 'instance'
                        and isinstance(gggpar, ast.Call)
                        and gggpar.func is ggpar
                        and not gggpar.args
                        and not gggpar.keywords
                        and len(t_mt.node.args.args) == 1
                        and not t_mt.node.args.kwonlyargs
                        and t_mt.node.args.vararg is None
                        and t_mt.node.args.kwarg is None
                    ):
                        combo_nm = _get_factory_combo_name(par.attr, t_attr)
                        used_syms.add(combo_nm)
                        ps, pe = _node_byte_span(par, t_offs, t_src)
                        _, ge = _node_byte_span(gpar, t_offs, t_src)
                        _, ce = _node_byte_span(gggpar, t_offs, t_src)
                        ext_reps.append((ps, ce, f'{combo_nm}{t_src[pe:ge]}'))
                        continue
                    return None
            return None

        return (ext_reps, used_syms)

    inside_owner = {id(n) for n in ast.walk(cls_node)} | set(all_excl)
    owner_plan = _plan_proc_in_module(mod, source, offsets, parents, inside_owner)
    if owner_plan is None:
        return None
    owner_reps, _ = owner_plan

    consumer_plans: dict[str, tuple[tuple[int, int, str], list[tuple[int, int, str]]]] = {}
    for cfp in consumer_fps:
        pm = parsed_by_fp[cfp]
        assert isinstance(pm.module, ast.Module)
        c_offs = _line_offsets(pm.source)
        c_par = _parent_map(pm.module)
        b = _bindings_for_parsed_module(pm, pm.module_name, cfp)
        b.collect_module(pm.module)
        ok_pre, _, imp_excl = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, ())
        if not ok_pre:
            return None
        c_plan = _plan_proc_in_module(pm.module, pm.source, c_offs, c_par, imp_excl)
        if c_plan is None:
            return None
        c_reps, c_used = c_plan
        ok_imp, imp_rep, _ = _rewrite_consumer_import_stmt(pm.module, pm.source, c_offs, owner_module_name, b, cname, sorted(c_used))
        if not ok_imp or imp_rep is None:
            return None
        consumer_plans[cfp] = (imp_rep, c_reps)

    field_kw_sig = ', '.join(f'{kw_param_for_field[fnm]}: {ft_s}' for fnm, ft_s, _ in fields)
    forward_field_kwargs = ', '.join(f'{kw_param_for_field[fnm]}={kw_param_for_field[fnm]}' for fnm in field_param_names)

    emitted_blocks: list[str] = []
    for mname in method_order:
        if mname in factories:
            continue
        minfo = methods[mname]
        fn = minfo.node
        recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
        extra_p = _format_extra_params(fn, offsets, source, skip_first=minfo.kind != 'staticmethod')
        if extra_p is None:
            return None
        if minfo.kind == 'staticmethod':
            full_sig = extra_p
        elif not extra_p:
            full_sig = f'*, {field_kw_sig}'
        elif '*' in [p.strip() for p in extra_p.split(',')] or any(p.strip().startswith('*') and not p.strip().startswith('**') for p in extra_p.split(',')):
            if '**' in extra_p:
                return None
            full_sig = f'{extra_p}, {field_kw_sig}'
        else:
            if '**' in extra_p:
                return None
            full_sig = f'{extra_p}, *, {field_kw_sig}'

        fn_p = _parent_map(fn)
        inner_reps: list[tuple[int, int, str]] = []
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Name) and sub.id in tuple(filter(None, (recv, cname))):
                par = fn_p.get(id(sub))
                if not (isinstance(par, ast.Attribute) and par.value is sub):
                    continue
                ps, pe = _node_byte_span(par, offsets, source)
                if sub.id == cname and par.attr in methods and methods[par.attr].kind == 'staticmethod':
                    inner_reps.append((ps, pe, methods[par.attr].new_name))
                    continue
                if par.attr in field_attr_to_param:
                    inner_reps.append((ps, pe, kw_param_for_field[field_attr_to_param[par.attr]]))
                    continue
                if par.attr in methods:
                    mt = methods[par.attr]
                    gpar = fn_p.get(id(par))
                    if mt.kind in ('property', 'cached_property'):
                        inner_reps.append((ps, pe, f'{mt.new_name}({forward_field_kwargs})'))
                    elif mt.kind == 'staticmethod':
                        inner_reps.append((ps, pe, mt.new_name))
                    elif mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is par:
                        if any(isinstance(k, ast.keyword) and k.arg is None for k in gpar.keywords):
                            return None
                        cs, ce = _node_byte_span(gpar, offsets, source)
                        if gpar.args or gpar.keywords:
                            inner_reps.append((ps, pe, mt.new_name))
                            inner_reps.append((ce - 1, ce, f', {forward_field_kwargs})'))
                        else:
                            inner_reps.append((cs, ce, f'{mt.new_name}({forward_field_kwargs})'))

        blk = _emit_function_block(fn, minfo.new_name, full_sig, inner_reps, offsets, source)
        if blk is None:
            return None
        emitted_blocks.append(blk)

    for (fac_name, t_mname), combo_nm in needed_factory_combos.items():
        fac_fn = factories[fac_name]
        t_mt = methods[t_mname]
        fac_params = _format_extra_params(fac_fn, offsets, source, skip_first=True)
        if fac_params is None:
            return None
        rcall = fac_fn.body[-1].value
        assert isinstance(rcall, ast.Call)
        bound = _bind_ctor_call_kwargs(rcall, offsets, source)
        assert bound is not None
        kw_str = _format_bound_field_kwargs(bound)
        rs, re_off = _node_byte_span(rcall, offsets, source)
        # Clone fac_fn returns annotation from target method t_mt.node
        fac_clone = ast.FunctionDef(
            name=fac_fn.name,
            args=fac_fn.args,
            body=fac_fn.body,
            decorator_list=[],
            returns=t_mt.node.returns,
            lineno=fac_fn.lineno,
            col_offset=fac_fn.col_offset,
            end_lineno=fac_fn.end_lineno,
            end_col_offset=fac_fn.end_col_offset,
        )
        blk = _emit_function_block(fac_clone, combo_nm, fac_params, [(rs, re_off, f'{t_mt.new_name}({kw_str})')], offsets, source)
        if blk is None:
            return None
        emitted_blocks.append(blk)

    if not _passes_receiver_cluster_guard(mod, emitted_blocks):
        return None

    cls_s = offsets[statement_start_line(cls_node) - 1]
    cls_e = offsets[cls_node.end_lineno or cls_node.lineno]
    out: dict[str, list[tuple[int, int, str]]] = {
        file_path: [*all_reps, *owner_reps, (cls_s, cls_e, '\n'.join(emitted_blocks))]
    }
    for cfp, (imp_rep, c_reps) in consumer_plans.items():
        out[cfp] = [imp_rep, *c_reps]
    return out


def is_dissolvable_procedure_class_ast(cls_node: ast.ClassDef) -> bool:
    """Fast syntactic filter for leverage discovery."""
    if cls_node.keywords:
        return False
    if len(cls_node.bases) == 1:
        b0 = cls_node.bases[0]
        bn = b0.id if isinstance(b0, ast.Name) else (b0.attr if isinstance(b0, ast.Attribute) else '')
        if bn in _ENUM_BASES:
            return len(cls_node.body) <= 3 and not cls_node.decorator_list
    for b in cls_node.bases:
        bn = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bn not in _PASSIVE_BASES:
            return False
    for dec in cls_node.decorator_list:
        if not _is_dataclass_dec(dec):
            return False
    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if isinstance(st, (ast.FunctionDef, ast.AnnAssign, ast.Assign)):
            if isinstance(st, ast.FunctionDef) and st.name != '__init__' and st.name.startswith('__') and st.name.endswith('__'):
                return False
            continue
        return False
    return True


@dataclass(frozen=True, kw_only=True)
class DissolveProcedureClassOperation(RepositorySourceReprovedOperation):
    """Dissolve a 0-subclass stateless singleton, non-escaping procedure class, 1-field scalar wrapper, 1-member enum, or dead internal class."""

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        file_path = self.target.file_path
        qualname = self.target.qualname or ''
        NeedsInput.fail_if(
            not qualname or '.' in qualname or file_path not in snapshot.sources_by_file_path,
            f'`{qualname}` in `{file_path}` is not a top-level class target.',
            NeededInput.OPERATION,
        )
        parsed = snapshot.parsed_module_for_source_path(file_path)
        mod = parsed.module
        assert isinstance(mod, ast.Module)
        cls_node = next((st for st in mod.body if isinstance(st, ast.ClassDef) and st.name == qualname), None)
        NeedsInput.fail_if(cls_node is None, f'Top-level class `{qualname}` not found in `{file_path}`.', NeededInput.OPERATION)
        assert cls_node is not None

        refusal, consumer_fps = _check_global_non_polymorphic_class(
            snapshot, file_path, parsed.module_name, mod, cls_node, max_other_files=5
        )
        if refusal:
            raise NeedsInput(refusal, NeededInput.PROOF)

        source = snapshot.sources_by_file_path[file_path]
        offsets = _line_offsets(source)
        parents = _parent_map(mod)
        ok_all, all_reps, all_excl = _plan_owner_all_prune(mod, qualname, offsets, source)
        NeedsInput.fail_if(not ok_all, f'`{qualname}` is exported via dynamic `__all__` in `{file_path}`.', NeededInput.PROOF)

        dead_plan = _try_plan_dead_unreferenced_class(
            snapshot, file_path, parsed.module_name, cls_node, mod, source, offsets, consumer_fps, all_reps, all_excl
        )
        if dead_plan is not None:
            reps_by_fp: dict[str, list[tuple[int, int, str]]] | None = dead_plan
        else:
            reps_by_fp = (
                _try_plan_single_member_enum(
                    snapshot, file_path, parsed.module_name, cls_node, mod, source, offsets, parents, consumer_fps, all_reps, all_excl
                )
                or _try_plan_zero_field_class(
                    snapshot, file_path, parsed.module_name, cls_node, mod, source, offsets, parents, consumer_fps, all_reps, all_excl
                )
                or _try_plan_single_field_scalar_box(
                    snapshot, file_path, parsed.module_name, cls_node, mod, source, offsets, parents, consumer_fps, all_reps, all_excl
                )
                or _try_plan_non_escaping_procedure(
                    snapshot, file_path, parsed.module_name, cls_node, mod, source, offsets, parents, consumer_fps, all_reps, all_excl
                )
            )

        NeedsInput.fail_if(
            reps_by_fp is None,
            f'`{qualname}` has escaping instances, polymorphic contracts, or unsupported body statements; preserving nominal class.',
            NeededInput.PROOF,
        )
        assert reps_by_fp is not None

        rationale = self.rationale_text(
            f'Dissolves 0-subclass wrapper/procedure class `{qualname}` into typed module functions (strictly nominal, zero tuple/dict bags).'
        )
        edits: list[NominalSourceEdit] = []
        total_old_lines = 0
        total_new_lines = 0
        for fp, freps in sorted(reps_by_fp.items()):
            f_src = snapshot.sources_by_file_path[fp]
            new_f_src = _apply_byte_replacements(f_src, freps)
            new_f_src = re.sub(r'\n{4,}', '\n\n\n', new_f_src)
            try:
                ast.parse(new_f_src, filename=fp)
            except SyntaxError as exc:
                raise NeedsInput(f'Dissolving `{qualname}` produced invalid syntax in `{fp}` ({exc}).', NeededInput.PROOF) from exc
            old_lns = f_src.splitlines(keepends=True)
            new_lns = new_f_src.splitlines(keepends=True)
            total_old_lines += len(old_lns)
            total_new_lines += len(new_lns)
            if new_f_src != f_src:
                edits.append(
                    SourceSpanEdit.from_replacement_lines(
                        file_path=fp,
                        start_line=1,
                        end_line=max(len(old_lns), 1),
                        replacement_lines=tuple(new_lns),
                        rationale=rationale,
                    )
                )

        NeedsInput.fail_if(
            total_new_lines > total_old_lines + 4,
            f'Dissolving `{qualname}` increases line count too much ({total_old_lines} -> {total_new_lines}).',
            NeededInput.PROOF,
        )
        return tuple(edits)


__all__ = (
    'DissolveProcedureClassOperation',
    'is_dissolvable_procedure_class_ast',
)
