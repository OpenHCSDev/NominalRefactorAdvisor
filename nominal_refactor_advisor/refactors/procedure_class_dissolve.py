"""Strictly nominal dissolution of file-local stateless singletons, non-escaping procedure classes, 1-field scalar wrappers, and 1-member enums.

Invariants (slop.md):
- Never flattens multi-field escaping value records into tuples, dicts, NamedTuples, or TypedDicts.
- Never emits ``functools.partial``, ``_fn_*`` callable slots, ``*_SPECS`` instance tables, or ``match`` switches replacing polymorphic dispatch.
- Operates strictly on 1-file-only, 0-subclass, uninherited (or passive marker-base) classes with 0 ``isinstance``/``issubclass`` checks and 0 ``__all__`` exports.
"""

from __future__ import annotations

import ast
import keyword
import re
from dataclasses import dataclass

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.codemod_reproof import RepositorySourceReprovedOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import NominalSourceEdit, SourceSpanEdit
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.refactors.collapse_shadow_enum import _module_all_exported_names

_CAMEL_RE = re.compile(r'(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])')
_PASSIVE_MARKER_BASES: frozenset[str] = frozenset({'object', 'ABC'})
_STATELESS_PASSIVE_BASES: frozenset[str] = frozenset(
    {
        'object',
        'ABC',
        'SemanticRecord',
        'StoredDataclassState',
        'FastSlottedState',
        'DataclassPayloadProjection',
        'CodemodPayloadRecord',
    }
)
_ENUM_BASES: frozenset[str] = frozenset({'Enum', 'StrEnum', 'IntEnum'})
_ALLOWED_METHOD_DECS: frozenset[str] = frozenset({'staticmethod', 'classmethod', 'property'})


def _snake_prefix(class_name: str) -> str:
    cleaned = class_name.lstrip('_')
    snake = _CAMEL_RE.sub('_', cleaned).lower() if cleaned else 'helper'
    return f'_{snake}'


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


def _apply_byte_replacements(source: str, replacements: list[tuple[int, int, str]]) -> str:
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


def _is_in_annotation(node: ast.AST, parents: dict[int, ast.AST]) -> bool:
    cur = node
    while id(cur) in parents:
        par = parents[id(cur)]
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


_IDENT_TOKEN_RE = re.compile(r'\b[A-Za-z_][A-Za-z0-9_]*\b')


def _snapshot_files_by_token(snapshot: CodemodSourceSnapshot) -> dict[str, frozenset[str]]:
    def _build() -> dict[str, frozenset[str]]:
        by_tok: dict[str, set[str]] = {}
        for parsed in snapshot.parsed_modules:
            fp = parsed.file_path
            for tok in set(_IDENT_TOKEN_RE.findall(parsed.source)):
                by_tok.setdefault(tok, set()).add(fp)
        return {k: frozenset(v) for k, v in by_tok.items()}

    return snapshot.retained_operation_derivation(('procedure_dissolve_files_by_token',), _build)


def _is_strictly_file_local_class(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    mod: ast.Module,
    cls_node: ast.ClassDef,
) -> str | None:
    cname = cls_node.name
    if cls_node.keywords:
        return f'`{cname}` uses metaclass or class keywords.'
    if cname in _module_all_exported_names(mod):
        return f'`{cname}` is exported in `__all__`.'
    other_fps = _snapshot_files_by_token(snapshot).get(cname, frozenset()) - {file_path}
    if other_fps:
        return f'`{cname}` appears in {len(other_fps)} other module(s).'
    inside_cls = {id(n) for n in ast.walk(cls_node)}
    for other in ast.walk(mod):
        if isinstance(other, ast.ClassDef) and other is not cls_node:
            for b in other.bases:
                if cname in {n.id for n in ast.walk(b) if isinstance(n, ast.Name)}:
                    return f'`{cname}` is subclassed by `{other.name}`.'
        if isinstance(other, ast.Constant) and other.value == cname and id(other) not in inside_cls:
            return f'`{cname}` is referenced as a string literal in its module.'
        if isinstance(other, ast.Call) and isinstance(other.func, ast.Name) and other.func.id in ('isinstance', 'issubclass', 'getattr', 'hasattr', 'setattr'):
            if any(isinstance(n, ast.Name) and n.id == cname for a in other.args for n in ast.walk(a)):
                return f'`{cname}` is used in `{other.func.id}(...)`.'
    return None


@dataclass(frozen=True)
class _MethodInfo:
    node: ast.FunctionDef
    kind: str  # 'instance' | 'classmethod' | 'staticmethod' | 'property'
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
        ann = f': {_node_src(a.annotation, offsets, source)}' if a.annotation is not None else ''
        if '\n' in ann:
            return None
        if idx >= def_start:
            d_src = _node_src(args.defaults[idx - def_start], offsets, source)
            if '\n' in d_src:
                return None
            parts.append(f'{a.arg}{ann} = {d_src}' if ann else f'{a.arg}={d_src}')
        else:
            parts.append(f'{a.arg}{ann}')
    if args.vararg is not None:
        v_ann = f': {_node_src(args.vararg.annotation, offsets, source)}' if args.vararg.annotation is not None else ''
        if '\n' in v_ann:
            return None
        parts.append(f'*{args.vararg.arg}{v_ann}')
    elif args.kwonlyargs:
        parts.append('*')
    for a, kd in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        ann = f': {_node_src(a.annotation, offsets, source)}' if a.annotation is not None else ''
        if '\n' in ann:
            return None
        if kd is not None:
            kd_src = _node_src(kd, offsets, source)
            if '\n' in kd_src:
                return None
            parts.append(f'{a.arg}{ann} = {kd_src}' if ann else f'{a.arg}={kd_src}')
        else:
            parts.append(f'{a.arg}{ann}')
    if args.kwarg is not None:
        k_ann = f': {_node_src(args.kwarg.annotation, offsets, source)}' if args.kwarg.annotation is not None else ''
        if '\n' in k_ann:
            return None
        parts.append(f'**{args.kwarg.arg}{k_ann}')
    return ', '.join(parts)


def _try_plan_single_member_enum(
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: dict[int, ast.AST],
) -> list[tuple[int, int, str]] | None:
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
    inside = {id(n) for n in ast.walk(cls_node)}
    reps: list[tuple[int, int, str]] = []
    for n in ast.walk(mod):
        if id(n) in inside or not isinstance(n, ast.Name) or n.id != cname:
            continue
        if _is_in_annotation(n, parents):
            s, e = _node_byte_span(n, offsets, source)
            reps.append((s, e, type_name))
            continue
        par = parents.get(id(n))
        if isinstance(par, ast.Attribute) and par.value is n and par.attr == member_name:
            gpar = parents.get(id(par))
            if isinstance(gpar, ast.Attribute) and gpar.value is par and gpar.attr in ('value', 'name'):
                s, e = _node_byte_span(gpar, offsets, source)
                reps.append((s, e, repr(member_name) if gpar.attr == 'name' else val_repr))
            else:
                s, e = _node_byte_span(par, offsets, source)
                reps.append((s, e, val_repr))
            continue
        return None
    cls_start_ln = statement_start_line(cls_node)
    cls_end_ln = cls_node.end_lineno or cls_node.lineno
    reps.append((offsets[cls_start_ln - 1], offsets[cls_end_ln], ''))
    return reps


def _try_plan_stateless_singleton(
    snapshot: CodemodSourceSnapshot,
    file_path: str,
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: dict[int, ast.AST],
) -> list[tuple[int, int, str]] | None:
    for dec in cls_node.decorator_list:
        if not _is_dataclass_dec(dec):
            return None
    for b in cls_node.bases:
        bname = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bname not in _STATELESS_PASSIVE_BASES:
            return None
    cname = cls_node.name
    prefix = _snake_prefix(cname)
    used_names = _module_used_top_names(mod)
    consts: dict[str, tuple[ast.stmt, str]] = {}
    methods: dict[str, _MethodInfo] = {}
    body_order: list[tuple[str, str]] = []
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
            if st.value is None or any(_is_dataclass_dec(d) for d in cls_node.decorator_list):
                ann_s = ast.unparse(st.annotation)
                if not ann_s.startswith('ClassVar'):
                    return None
            if st.value is None:
                return None
            nm = st.target.id
            if nm.startswith('__'):
                return None
            consts[nm] = (st, _fresh_name(f'{prefix}_{nm}', used_names))
            body_order.append(('const', nm))
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name.startswith('__') and st.name.endswith('__'):
                return None
            decs = [_dec_name(d) for d in st.decorator_list]
            if any(d not in _ALLOWED_METHOD_DECS for d in decs) or len(decs) > 1:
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
            body_order.append(('method', st.name))
            continue
        return None
    if not methods:
        return None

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
                    if m_t.kind == 'property':
                        if isinstance(gpar, ast.Call) and gpar.func is par:
                            return None
                    else:
                        if not (isinstance(gpar, ast.Call) and gpar.func is par):
                            return None
                    continue
                return None

    inside_cls = {id(n) for n in ast.walk(cls_node)}
    singleton_vars_by_scope: dict[int, set[str]] = {}
    delete_stmt_spans: list[tuple[int, int]] = []
    direct_call_rewrites: list[tuple[int, int, str]] = []

    def _enclosing_scope_node(node: ast.AST) -> ast.AST:
        cur = node
        while id(cur) in parents:
            cur = parents[id(cur)]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Module)):
                return cur
        return mod

    for n in ast.walk(mod):
        if id(n) in inside_cls or not isinstance(n, ast.Name) or n.id != cname:
            continue
        par = parents.get(id(n))
        if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
            attr = par.attr
            if attr in consts:
                s, e = _node_byte_span(par, offsets, source)
                direct_call_rewrites.append((s, e, consts[attr][1]))
                continue
            if attr in methods and methods[attr].kind != 'property':
                gpar = parents.get(id(par))
                if isinstance(gpar, ast.Call) and gpar.func is par:
                    s, e = _node_byte_span(par, offsets, source)
                    direct_call_rewrites.append((s, e, methods[attr].new_name))
                    continue
            return None
        if isinstance(par, ast.Call) and par.func is n and not par.args and not par.keywords:
            gpar = parents.get(id(par))
            if isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load):
                attr = gpar.attr
                if attr in consts:
                    s, e = _node_byte_span(gpar, offsets, source)
                    direct_call_rewrites.append((s, e, consts[attr][1]))
                    continue
                if attr in methods:
                    m_t = methods[attr]
                    ggpar = parents.get(id(gpar))
                    if m_t.kind == 'property':
                        s, e = _node_byte_span(gpar, offsets, source)
                        direct_call_rewrites.append((s, e, f'{m_t.new_name}()'))
                        continue
                    if isinstance(ggpar, ast.Call) and ggpar.func is gpar:
                        s, e = _node_byte_span(gpar, offsets, source)
                        direct_call_rewrites.append((s, e, m_t.new_name))
                        continue
                return None
            if isinstance(gpar, ast.Assign) and len(gpar.targets) == 1 and isinstance(gpar.targets[0], ast.Name) and gpar.value is par:
                vname = gpar.targets[0].id
                sc = _enclosing_scope_node(gpar)
                singleton_vars_by_scope.setdefault(id(sc), set()).add(vname)
                s_ln = statement_start_line(gpar)
                e_ln = gpar.end_lineno or gpar.lineno
                delete_stmt_spans.append((offsets[s_ln - 1], offsets[e_ln]))
                continue
            if isinstance(gpar, ast.AnnAssign) and isinstance(gpar.target, ast.Name) and gpar.value is par:
                if not (isinstance(gpar.annotation, ast.Name) and gpar.annotation.id == cname):
                    return None
                vname = gpar.target.id
                sc = _enclosing_scope_node(gpar)
                singleton_vars_by_scope.setdefault(id(sc), set()).add(vname)
                s_ln = statement_start_line(gpar)
                e_ln = gpar.end_lineno or gpar.lineno
                delete_stmt_spans.append((offsets[s_ln - 1], offsets[e_ln]))
                continue
            return None
        if isinstance(par, ast.AnnAssign) and par.annotation is n and isinstance(par.value, ast.Call) and isinstance(par.value.func, ast.Name) and par.value.func.id == cname and not par.value.args and not par.value.keywords:
            continue
        return None

    deleted_ranges = sorted(delete_stmt_spans)

    def _in_deleted_stmt(pos: int) -> bool:
        return any(ds <= pos < de for ds, de in deleted_ranges)

    scope_nodes_by_id = {id(sc): sc for sc in ast.walk(mod) if id(sc) in singleton_vars_by_scope}
    for sc_id, vnames in singleton_vars_by_scope.items():
        sc_node = scope_nodes_by_id[sc_id]
        if isinstance(sc_node, ast.Module):
            if vnames & _module_all_exported_names(mod):
                return None
            tok_map = _snapshot_files_by_token(snapshot)
            if any((tok_map.get(vn, frozenset()) - {file_path}) for vn in vnames):
                return None
        for sub in ast.walk(sc_node):
            if id(sub) in inside_cls or not isinstance(sub, ast.Name) or sub.id not in vnames:
                continue
            s_pos, _ = _node_byte_span(sub, offsets, source)
            if _in_deleted_stmt(s_pos):
                continue
            if isinstance(sub.ctx, (ast.Store, ast.Del)):
                return None
            par = parents.get(id(sub))
            if not (isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load)):
                return None
            attr = par.attr
            if attr in consts:
                ps, pe = _node_byte_span(par, offsets, source)
                direct_call_rewrites.append((ps, pe, consts[attr][1]))
            elif attr in methods:
                m_t = methods[attr]
                gpar = parents.get(id(par))
                if m_t.kind == 'property':
                    ps, pe = _node_byte_span(par, offsets, source)
                    direct_call_rewrites.append((ps, pe, f'{m_t.new_name}()'))
                elif isinstance(gpar, ast.Call) and gpar.func is par:
                    ps, pe = _node_byte_span(par, offsets, source)
                    direct_call_rewrites.append((ps, pe, m_t.new_name))
                else:
                    return None
            else:
                return None

    emitted_blocks: list[str] = []
    for kind_tag, member_nm in body_order:
        if kind_tag == 'const':
            st, new_cn = consts[member_nm]
            if isinstance(st, ast.Assign):
                val_s = _node_src(st.value, offsets, source)
                emitted_blocks.append(f'{new_cn} = {val_s}\n')
            elif isinstance(st, ast.AnnAssign) and st.value is not None:
                val_s = _node_src(st.value, offsets, source)
                emitted_blocks.append(f'{new_cn} = {val_s}\n')
        else:
            minfo = methods[member_nm]
            fn = minfo.node
            recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg
            params_src = _format_extra_params(fn, offsets, source, skip_first=minfo.kind != 'staticmethod')
            if params_src is None:
                return None
            ret_src = f' -> {_node_src(fn.returns, offsets, source)}' if fn.returns is not None else ''
            if '\n' in ret_src:
                return None
            fn_parents = _parent_map(fn)
            inner_reps: list[tuple[int, int, str]] = []
            for sub in ast.walk(fn):
                if isinstance(sub, ast.Name) and sub.id in tuple(filter(None, (recv, cname))):
                    par = fn_parents.get(id(sub))
                    if isinstance(par, ast.Attribute) and par.value is sub:
                        ps, pe = _node_byte_span(par, offsets, source)
                        if par.attr in consts:
                            inner_reps.append((ps, pe, consts[par.attr][1]))
                        elif par.attr in methods:
                            mt = methods[par.attr]
                            inner_reps.append((ps, pe, f'{mt.new_name}()' if mt.kind == 'property' else mt.new_name))
            body_start_ln = statement_start_line(fn.body[0])
            body_end_ln = fn.end_lineno or fn.lineno
            if body_start_ln == fn.lineno:
                b0_s, b0_e = _node_byte_span(fn.body[0], offsets, source)
                sh0 = [(s - b0_s, e - b0_s, r) for s, e, r in inner_reps if b0_s <= s and e <= b0_e]
                one_stmt = _apply_byte_replacements(source[b0_s:b0_e], sh0)
                emitted_blocks.append(f'def {minfo.new_name}({params_src}){ret_src}:\n    {one_stmt}\n')
            else:
                b_start_off = offsets[body_start_ln - 1]
                b_end_off = offsets[body_end_ln]
                shifted_reps = [(s - b_start_off, e - b_start_off, r) for s, e, r in inner_reps if b_start_off <= s and e <= b_end_off]
                rewritten_raw_body = _apply_byte_replacements(source[b_start_off:b_end_off], shifted_reps)
                dedented: list[str] = []
                for ln in rewritten_raw_body.splitlines(keepends=True):
                    dedented.append(ln[4:] if ln.startswith('    ') else ('\n' if not ln.strip() else ln))
                if dedented and not dedented[-1].endswith('\n'):
                    dedented[-1] += '\n'
                emitted_blocks.append(f'def {minfo.new_name}({params_src}){ret_src}:\n' + ''.join(dedented))

    cls_s_ln = statement_start_line(cls_node)
    cls_e_ln = cls_node.end_lineno or cls_node.lineno
    return [
        *direct_call_rewrites,
        *((ds, de, '') for ds, de in delete_stmt_spans),
        (offsets[cls_s_ln - 1], offsets[cls_e_ln], '\n'.join(emitted_blocks)),
    ]


def _try_plan_single_field_scalar_box(
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: dict[int, ast.AST],
) -> list[tuple[int, int, str]] | None:
    if cls_node.bases or not cls_node.decorator_list or not all(_is_dataclass_dec(d) for d in cls_node.decorator_list):
        return None
    cname = cls_node.name
    prefix = _snake_prefix(cname)
    used_names = _module_used_top_names(mod)

    field_name: str | None = None
    inner_type_src: str | None = None
    methods: dict[str, _MethodInfo] = {}
    method_order: list[str] = []

    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
            ann_u = ast.unparse(st.annotation)
            if ann_u.startswith('ClassVar'):
                return None
            if field_name is not None or st.value is not None:
                return None
            field_name = st.target.id
            inner_type_src = _node_src(st.annotation, offsets, source)
            if '\n' in inner_type_src or cname in {n.id for n in ast.walk(st.annotation) if isinstance(n, ast.Name)}:
                return None
            continue
        if isinstance(st, ast.FunctionDef):
            if st.name.startswith('__') and st.name.endswith('__'):
                return None
            decs = [_dec_name(d) for d in st.decorator_list]
            if any(d not in _ALLOWED_METHOD_DECS for d in decs) or len(decs) > 1:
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

    if field_name is None or inner_type_src is None:
        return None

    def _extract_ctor_arg_src(call: ast.Call) -> str | None:
        if len(call.args) == 1 and not call.keywords and not isinstance(call.args[0], ast.Starred):
            arg_node = call.args[0]
        elif not call.args and len(call.keywords) == 1 and call.keywords[0].arg == field_name:
            arg_node = call.keywords[0].value
        else:
            return None
        return _node_src(arg_node, offsets, source)

    emitted_funcs: list[str] = []
    classmethod_returns_box: set[str] = set()
    for mname in method_order:
        minfo = methods[mname]
        fn = minfo.node
        if minfo.kind == 'classmethod' and fn.returns is not None and isinstance(fn.returns, ast.Name) and fn.returns.id == cname:
            classmethod_returns_box.add(mname)

    for mname in method_order:
        minfo = methods[mname]
        fn = minfo.node
        fn_parents = _parent_map(fn)
        inner_reps: list[tuple[int, int, str]] = []
        recv = '' if minfo.kind == 'staticmethod' else fn.args.args[0].arg

        local_box_vars: set[str] = set()
        for sub in ast.walk(fn):
            if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
                if isinstance(sub.value, ast.Call) and isinstance(sub.value.func, ast.Name) and sub.value.func.id in tuple(filter(None, (recv if minfo.kind == 'classmethod' else '', cname))):
                    local_box_vars.add(sub.targets[0].id)

        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Name):
                continue
            if sub.id == cname and _is_in_annotation(sub, fn_parents):
                s, e = _node_byte_span(sub, offsets, source)
                inner_reps.append((s, e, inner_type_src))
                continue
            if minfo.kind in ('instance', 'property') and sub.id == recv:
                par = fn_parents.get(id(sub))
                if isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load):
                    ps, pe = _node_byte_span(par, offsets, source)
                    if par.attr == field_name:
                        inner_reps.append((ps, pe, recv))
                        continue
                    if par.attr in methods:
                        mt = methods[par.attr]
                        gpar = fn_parents.get(id(par))
                        if mt.kind == 'property':
                            inner_reps.append((ps, pe, f'{mt.new_name}({recv})'))
                            continue
                        if mt.kind == 'staticmethod' and isinstance(gpar, ast.Call) and gpar.func is par:
                            inner_reps.append((ps, pe, mt.new_name))
                            continue
                        if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is par:
                            cs, ce = _node_byte_span(gpar, offsets, source)
                            if gpar.args or gpar.keywords:
                                inner_reps.append((cs, pe + 1, f'{mt.new_name}({recv}, '))
                            else:
                                inner_reps.append((cs, ce, f'{mt.new_name}({recv})'))
                            continue
                return None
            if sub.id in local_box_vars and not isinstance(sub.ctx, ast.Store):
                par = fn_parents.get(id(sub))
                if isinstance(par, ast.Return) and par.value is sub and mname in classmethod_returns_box:
                    continue
                if isinstance(par, ast.Attribute) and par.value is sub and isinstance(par.ctx, ast.Load):
                    ps, pe = _node_byte_span(par, offsets, source)
                    if par.attr == field_name:
                        inner_reps.append((ps, pe, sub.id))
                        continue
                    if par.attr in methods and methods[par.attr].kind == 'property':
                        inner_reps.append((ps, pe, f'{methods[par.attr].new_name}({sub.id})'))
                        continue
                return None
            if sub.id in tuple(filter(None, (recv if minfo.kind == 'classmethod' else '', cname))):
                par = fn_parents.get(id(sub))
                if isinstance(par, ast.Call) and par.func is sub:
                    arg_s = _extract_ctor_arg_src(par)
                    if arg_s is None:
                        return None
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
        if fn.returns is not None:
            r_s, r_e = _node_byte_span(fn.returns, offsets, source)
            r_sub = [(s - r_s, e - r_s, r) for s, e, r in inner_reps if r_s <= s and e <= r_e]
            ret_src = ' -> ' + _apply_byte_replacements(source[r_s:r_e], r_sub)
            if '\n' in ret_src:
                return None
        else:
            ret_src = ''

        body_start_ln = statement_start_line(fn.body[0])
        body_end_ln = fn.end_lineno or fn.lineno
        if body_start_ln == fn.lineno:
            b0_s, b0_e = _node_byte_span(fn.body[0], offsets, source)
            sh0 = [(s - b0_s, e - b0_s, r) for s, e, r in inner_reps if b0_s <= s and e <= b0_e]
            one_stmt = _apply_byte_replacements(source[b0_s:b0_e], sh0)
            emitted_funcs.append(f'def {minfo.new_name}({full_params}){ret_src}:\n    {one_stmt}\n')
        else:
            b_s = offsets[body_start_ln - 1]
            b_e = offsets[body_end_ln]
            sh = [(s - b_s, e - b_s, r) for s, e, r in inner_reps if b_s <= s and e <= b_e]
            raw_b = _apply_byte_replacements(source[b_s:b_e], sh)
            ded: list[str] = []
            for ln in raw_b.splitlines(keepends=True):
                ded.append(ln[4:] if ln.startswith('    ') else ('\n' if not ln.strip() else ln))
            if ded and not ded[-1].endswith('\n'):
                ded[-1] += '\n'
            emitted_funcs.append(f'def {minfo.new_name}({full_params}){ret_src}:\n' + ''.join(ded))

    inside_cls = {id(n) for n in ast.walk(cls_node)}
    funcs_returning_box: set[str] = {
        st.name
        for st in mod.body
        if isinstance(st, ast.FunctionDef) and isinstance(st.returns, ast.Name) and st.returns.id == cname
    }
    func_box_param_positions: dict[str, set[int]] = {}
    func_box_param_names: dict[str, set[str]] = {}
    for st in mod.body:
        if isinstance(st, ast.FunctionDef):
            for idx, a in enumerate(st.args.args):
                if isinstance(a.annotation, ast.Name) and a.annotation.id == cname:
                    func_box_param_positions.setdefault(st.name, set()).add(idx)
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

    ext_reps: list[tuple[int, int, str]] = []

    def _rewrite_box_attr_use(recv_expr_src: str, attr_node: ast.Attribute) -> bool:
        attr = attr_node.attr
        ps, pe = _node_byte_span(attr_node, offsets, source)
        if attr == field_name:
            ext_reps.append((ps, pe, recv_expr_src))
            return True
        if attr in methods:
            mt = methods[attr]
            gpar = parents.get(id(attr_node))
            if mt.kind == 'property':
                ext_reps.append((ps, pe, f'{mt.new_name}({recv_expr_src})'))
                return True
            if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is attr_node:
                cs, ce = _node_byte_span(gpar, offsets, source)
                if gpar.args or gpar.keywords:
                    ext_reps.append((cs, pe + 1, f'{mt.new_name}({recv_expr_src}, '))
                else:
                    ext_reps.append((cs, ce, f'{mt.new_name}({recv_expr_src})'))
                return True
        return False

    scopes: list[ast.AST] = [mod, *(n for n in ast.walk(mod) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(n) not in inside_cls)]
    box_vars_by_scope: dict[int, set[str]] = {}
    for sc in scopes:
        bvars: set[str] = set()
        if isinstance(sc, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for a in (*sc.args.posonlyargs, *sc.args.args, *sc.args.kwonlyargs):
                if isinstance(a.annotation, ast.Name) and a.annotation.id == cname:
                    bvars.add(a.arg)
                elif a.annotation is not None and any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(a.annotation)):
                    return None
            if sc.returns is not None and not (isinstance(sc.returns, ast.Name) and sc.returns.id == cname):
                if any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(sc.returns)):
                    return None
        body_stmts = sc.body if isinstance(sc, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef)) else ()
        for st in ast.walk(sc) if not isinstance(sc, ast.Module) else body_stmts:
            if id(st) in inside_cls:
                continue
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                if _is_box_producing_expr(st.value):
                    bvars.add(st.targets[0].id)
                elif st.targets[0].id in bvars:
                    return None
            elif isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name):
                if isinstance(st.annotation, ast.Name) and st.annotation.id == cname:
                    bvars.add(st.target.id)
                elif any(isinstance(x, ast.Name) and x.id == cname for x in ast.walk(st.annotation)):
                    return None
        if bvars:
            if isinstance(sc, ast.Module):
                return None
            for sub in ast.iter_child_nodes(sc):
                for d in ast.walk(sub):
                    if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if any(isinstance(x, ast.Name) and x.id in bvars for x in ast.walk(d)):
                            return None
            box_vars_by_scope[id(sc)] = bvars

    for sc in scopes:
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
            par = parents.get(id(n))
            if isinstance(par, ast.Return) and par.value is n and sc_returns_box:
                continue
            if isinstance(par, ast.Call) and isinstance(par.func, ast.Name):
                fn_nm = par.func.id
                if n in par.args and par.args.index(n) in func_box_param_positions.get(fn_nm, set()):
                    continue
            if isinstance(par, ast.keyword) and par.value is n:
                gpar = parents.get(id(par))
                if isinstance(gpar, ast.Call) and isinstance(gpar.func, ast.Name) and par.arg in func_box_param_names.get(gpar.func.id, set()):
                    continue
            if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
                if _rewrite_box_attr_use(n.id, par):
                    continue
            return None

    for n in ast.walk(mod):
        if id(n) in inside_cls or not isinstance(n, ast.Name) or n.id != cname:
            continue
        if _is_in_annotation(n, parents):
            par = parents.get(id(n))
            if not isinstance(par, (ast.arg, ast.FunctionDef, ast.AsyncFunctionDef, ast.AnnAssign)):
                return None
            s, e = _node_byte_span(n, offsets, source)
            ext_reps.append((s, e, inner_type_src))
            continue
        par = parents.get(id(n))
        if isinstance(par, ast.Call) and par.func is n:
            arg_s = _extract_ctor_arg_src(par)
            if arg_s is None:
                return None
            gpar = parents.get(id(par))
            if isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load):
                if not _rewrite_box_attr_use(f'({arg_s})', gpar):
                    return None
                continue
            if isinstance(gpar, (ast.Assign, ast.AnnAssign, ast.Return)) and gpar.value is par:
                cs, ce = _node_byte_span(par, offsets, source)
                ext_reps.append((cs, ce, f'({arg_s})'))
                continue
            return None
        if isinstance(par, ast.Attribute) and par.value is n and par.attr in methods and methods[par.attr].kind in ('classmethod', 'staticmethod'):
            mt = methods[par.attr]
            gpar = parents.get(id(par))
            if not (isinstance(gpar, ast.Call) and gpar.func is par):
                return None
            ggpar = parents.get(id(gpar))
            if par.attr in classmethod_returns_box and isinstance(ggpar, ast.Attribute) and ggpar.value is gpar:
                ps, pe = _node_byte_span(par, offsets, source)
                _, ce = _node_byte_span(gpar, offsets, source)
                call_rest = source[pe:ce]
                if not _rewrite_box_attr_use(f'{mt.new_name}{call_rest}', ggpar):
                    return None
                continue
            ps, pe = _node_byte_span(par, offsets, source)
            ext_reps.append((ps, pe, mt.new_name))
            continue
        return None

    cls_s_ln = statement_start_line(cls_node)
    cls_e_ln = cls_node.end_lineno or cls_node.lineno
    ext_reps.append((offsets[cls_s_ln - 1], offsets[cls_e_ln], '\n'.join(emitted_funcs)))
    return ext_reps


def _try_plan_non_escaping_procedure(
    cls_node: ast.ClassDef,
    mod: ast.Module,
    source: str,
    offsets: list[int],
    parents: dict[int, ast.AST],
) -> list[tuple[int, int, str]] | None:
    for b in cls_node.bases:
        bname = b.id if isinstance(b, ast.Name) else (b.attr if isinstance(b, ast.Attribute) else '')
        if bname not in _PASSIVE_MARKER_BASES:
            return None
    is_dc = False
    for dec in cls_node.decorator_list:
        if _is_dataclass_dec(dec):
            is_dc = True
        else:
            return None

    cname = cls_node.name
    prefix = _snake_prefix(cname)
    used_names = _module_used_top_names(mod)

    fields: list[tuple[str, str, str | None]] = []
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
            if st.value is not None and isinstance(st.value, ast.Call):
                return None
            t_src = _node_src(st.annotation, offsets, source)
            d_src = _node_src(st.value, offsets, source) if st.value is not None else None
            if '\n' in t_src or (d_src is not None and '\n' in d_src):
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
            ann_s = _node_src(a.annotation, offsets, source) if a.annotation is not None else 'object'
            d_s = _node_src(init_node.args.defaults[i - def_s], offsets, source) if i >= def_s else None
            if '\n' in ann_s or (d_s is not None and '\n' in d_s):
                return None
            param_meta[a.arg] = (ann_s, d_s)
            param_seq.append(a.arg)
        for a, kd in zip(init_node.args.kwonlyargs, init_node.args.kw_defaults, strict=True):
            ann_s = _node_src(a.annotation, offsets, source) if a.annotation is not None else 'object'
            d_s = _node_src(kd, offsets, source) if kd is not None else None
            if '\n' in ann_s or (d_s is not None and '\n' in d_s):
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

    if not fields or not methods:
        return None

    field_param_names = [fnm for fnm, _, _ in fields]
    field_defaults = {fnm: d for fnm, _, d in fields if d is not None}
    kw_param_for_field = {fnm: f'_f_{fnm.lstrip("_")}' for fnm in field_param_names}

    def _bind_ctor_call_kwargs(call: ast.Call) -> dict[str, str] | None:
        if any(isinstance(a, ast.Starred) for a in call.args) or any(k.arg is None for k in call.keywords):
            return None
        if len(call.args) > len(field_param_names):
            return None
        bound: dict[str, str] = {}
        for idx, a in enumerate(call.args):
            bound[field_param_names[idx]] = _node_src(a, offsets, source)
        for kw in call.keywords:
            assert kw.arg is not None
            if kw.arg not in kw_param_for_field or kw.arg in bound:
                return None
            bound[kw.arg] = _node_src(kw.value, offsets, source)
        for fnm in field_param_names:
            if fnm not in bound:
                if fnm in field_defaults:
                    bound[fnm] = field_defaults[fnm]
                else:
                    return None
        return bound

    def _format_bound_field_kwargs(bound: dict[str, str]) -> str:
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
            if _bind_ctor_call_kwargs(rcall) is None:
                return None
            factories[mname] = fn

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
                    if mt.kind == 'property':
                        if isinstance(gpar, ast.Call) and gpar.func is par:
                            return None
                        continue
                    if isinstance(gpar, ast.Call) and gpar.func is par:
                        continue
                return None

    inside_cls = {id(n) for n in ast.walk(cls_node)}
    ext_reps: list[tuple[int, int, str]] = []
    needed_factory_combos: dict[tuple[str, str], str] = {}

    def _get_factory_combo_name(fac_name: str, target_mname: str) -> str:
        key = (fac_name, target_mname)
        if key not in needed_factory_combos:
            needed_factory_combos[key] = _fresh_name(f'{prefix}_{fac_name.lstrip("_")}_{target_mname.lstrip("_")}', used_names)
        return needed_factory_combos[key]

    def _enclosing_fn(node: ast.AST) -> ast.FunctionDef | ast.AsyncFunctionDef | None:
        cur = node
        while id(cur) in parents:
            cur = parents[id(cur)]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return cur
        return None

    handled_ctor_calls: set[int] = set()
    handled_ann_names: set[int] = set()

    for fn_scope in (n for n in ast.walk(mod) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and id(n) not in inside_cls):
        for st in ast.walk(fn_scope):
            if not isinstance(st, (ast.Assign, ast.AnnAssign)) or not isinstance(st.value, ast.Call):
                continue
            call = st.value
            if not (isinstance(call.func, ast.Name) and call.func.id == cname):
                continue
            if _enclosing_fn(st) is not fn_scope:
                return None
            if isinstance(st, ast.Assign):
                if len(st.targets) != 1 or not isinstance(st.targets[0], ast.Name):
                    return None
                vname = st.targets[0].id
            else:
                if not isinstance(st.target, ast.Name) or not (isinstance(st.annotation, ast.Name) and st.annotation.id == cname):
                    return None
                vname = st.target.id
                handled_ann_names.add(id(st.annotation))
            bound = _bind_ctor_call_kwargs(call)
            if bound is None:
                return None
            store_target = st.targets[0] if isinstance(st, ast.Assign) else st.target
            v_uses = [x for x in ast.walk(fn_scope) if isinstance(x, ast.Name) and x.id == vname and x is not store_target]
            if not v_uses or any(isinstance(x.ctx, (ast.Store, ast.Del)) for x in v_uses):
                return None
            if len(v_uses) > 1:
                rebound_in_fn = {
                    x.id
                    for x in ast.walk(fn_scope)
                    if isinstance(x, ast.Name) and isinstance(x.ctx, (ast.Store, ast.Del))
                }
                for arg_expr_s in bound.values():
                    arg_ast = ast.parse(arg_expr_s, mode='eval').body
                    if isinstance(arg_ast, ast.Constant):
                        continue
                    if isinstance(arg_ast, ast.Name) and arg_ast.id not in rebound_in_fn:
                        continue
                    if (
                        isinstance(arg_ast, ast.Attribute)
                        and isinstance(arg_ast.value, ast.Name)
                        and arg_ast.value.id not in rebound_in_fn
                    ):
                        continue
                    return None
            for sub in ast.iter_child_nodes(fn_scope):
                for d in ast.walk(sub):
                    if isinstance(d, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if any(isinstance(x, ast.Name) and x.id == vname for x in ast.walk(d)):
                            return None
            kw_str = _format_bound_field_kwargs(bound)
            for vu in v_uses:
                par = parents.get(id(vu))
                if not (isinstance(par, ast.Attribute) and par.value is vu and isinstance(par.ctx, ast.Load)):
                    return None
                ps, pe = _node_byte_span(par, offsets, source)
                if par.attr in field_attr_to_param:
                    ext_reps.append((ps, pe, f'({bound[field_attr_to_param[par.attr]]})'))
                    continue
                if par.attr in methods and par.attr not in factories:
                    mt = methods[par.attr]
                    gpar = parents.get(id(par))
                    if mt.kind == 'property':
                        ext_reps.append((ps, pe, f'{mt.new_name}({kw_str})'))
                        continue
                    if mt.kind == 'staticmethod' and isinstance(gpar, ast.Call) and gpar.func is par:
                        ext_reps.append((ps, pe, mt.new_name))
                        continue
                    if mt.kind == 'instance' and isinstance(gpar, ast.Call) and gpar.func is par:
                        if any(isinstance(k, ast.keyword) and k.arg is None for k in gpar.keywords):
                            return None
                        cs, ce = _node_byte_span(gpar, offsets, source)
                        if gpar.args or gpar.keywords:
                            ext_reps.append((cs, pe, mt.new_name))
                            ext_reps.append((ce - 1, ce, f', {kw_str})'))
                        else:
                            ext_reps.append((cs, ce, f'{mt.new_name}({kw_str})'))
                        continue
                return None
            handled_ctor_calls.add(id(call))
            s_ln = statement_start_line(st)
            e_ln = st.end_lineno or st.lineno
            ext_reps.append((offsets[s_ln - 1], offsets[e_ln], ''))

    for n in ast.walk(mod):
        if id(n) in inside_cls or id(n) in handled_ann_names or not isinstance(n, ast.Name) or n.id != cname:
            continue
        par = parents.get(id(n))
        if isinstance(par, ast.Call) and par.func is n:
            if id(par) in handled_ctor_calls:
                continue
            bound = _bind_ctor_call_kwargs(par)
            if bound is None:
                return None
            kw_str = _format_bound_field_kwargs(bound)
            gpar = parents.get(id(par))
            if not (isinstance(gpar, ast.Attribute) and gpar.value is par and isinstance(gpar.ctx, ast.Load)):
                return None
            if gpar.attr not in methods or gpar.attr in factories:
                return None
            mt = methods[gpar.attr]
            ggpar = parents.get(id(gpar))
            if mt.kind == 'property':
                gs, ge = _node_byte_span(gpar, offsets, source)
                ext_reps.append((gs, ge, f'{mt.new_name}({kw_str})'))
                continue
            if mt.kind == 'instance' and isinstance(ggpar, ast.Call) and ggpar.func is gpar:
                if any(isinstance(k, ast.keyword) and k.arg is None for k in ggpar.keywords):
                    return None
                cs, ce = _node_byte_span(ggpar, offsets, source)
                _, ge = _node_byte_span(gpar, offsets, source)
                if ggpar.args or ggpar.keywords:
                    call_inner = source[ge + 1 : ce - 1]
                    ext_reps.append((cs, ce, f'{mt.new_name}({call_inner}, {kw_str})'))
                else:
                    ext_reps.append((cs, ce, f'{mt.new_name}({kw_str})'))
                continue
            return None
        if isinstance(par, ast.Attribute) and par.value is n and isinstance(par.ctx, ast.Load):
            if par.attr in methods and methods[par.attr].kind == 'staticmethod':
                gpar = parents.get(id(par))
                if isinstance(gpar, ast.Call) and gpar.func is par:
                    ps, pe = _node_byte_span(par, offsets, source)
                    ext_reps.append((ps, pe, methods[par.attr].new_name))
                    continue
                return None
            if par.attr in factories:
                gpar = parents.get(id(par))
                if not (isinstance(gpar, ast.Call) and gpar.func is par):
                    return None
                ggpar = parents.get(id(gpar))
                if not (isinstance(ggpar, ast.Attribute) and ggpar.value is gpar and isinstance(ggpar.ctx, ast.Load)):
                    return None
                t_attr = ggpar.attr
                if t_attr not in methods or t_attr in factories or methods[t_attr].kind == 'staticmethod':
                    return None
                t_mt = methods[t_attr]
                gggpar = parents.get(id(ggpar))
                if t_mt.kind == 'property':
                    combo_nm = _get_factory_combo_name(par.attr, t_attr)
                    ps, pe = _node_byte_span(par, offsets, source)
                    _, ge = _node_byte_span(gpar, offsets, source)
                    _, gge = _node_byte_span(ggpar, offsets, source)
                    ext_reps.append((ps, gge, f'{combo_nm}{source[pe:ge]}'))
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
                    ps, pe = _node_byte_span(par, offsets, source)
                    _, ge = _node_byte_span(gpar, offsets, source)
                    _, ce = _node_byte_span(gggpar, offsets, source)
                    ext_reps.append((ps, ce, f'{combo_nm}{source[pe:ge]}'))
                    continue
                return None
        return None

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

        ret_src = f' -> {_node_src(fn.returns, offsets, source)}' if fn.returns is not None else ''
        if '\n' in ret_src:
            return None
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
                    if mt.kind == 'property':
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

        b_start_ln = statement_start_line(fn.body[0])
        b_end_ln = fn.end_lineno or fn.lineno
        if b_start_ln == fn.lineno:
            b0_s, b0_e = _node_byte_span(fn.body[0], offsets, source)
            sh0 = [(s - b0_s, e - b0_s, r) for s, e, r in inner_reps if b0_s <= s and e <= b0_e]
            one_stmt = _apply_byte_replacements(source[b0_s:b0_e], sh0)
            emitted_blocks.append(f'def {minfo.new_name}({full_sig}){ret_src}:\n    {one_stmt}\n')
        else:
            b_s = offsets[b_start_ln - 1]
            b_e = offsets[b_end_ln]
            sh = [(s - b_s, e - b_s, r) for s, e, r in inner_reps if b_s <= s and e <= b_e]
            raw_b = _apply_byte_replacements(source[b_s:b_e], sh)
            ded: list[str] = []
            for ln in raw_b.splitlines(keepends=True):
                ded.append(ln[4:] if ln.startswith('    ') else ('\n' if not ln.strip() else ln))
            if ded and not ded[-1].endswith('\n'):
                ded[-1] += '\n'
            emitted_blocks.append(f'def {minfo.new_name}({full_sig}){ret_src}:\n' + ''.join(ded))

    for (fac_name, t_mname), combo_nm in needed_factory_combos.items():
        fac_fn = factories[fac_name]
        t_mt = methods[t_mname]
        fac_params = _format_extra_params(fac_fn, offsets, source, skip_first=True)
        if fac_params is None:
            return None
        ret_src = f' -> {_node_src(t_mt.node.returns, offsets, source)}' if t_mt.node.returns is not None else ''
        if '\n' in ret_src:
            return None
        rcall = fac_fn.body[-1].value
        assert isinstance(rcall, ast.Call)
        bound = _bind_ctor_call_kwargs(rcall)
        assert bound is not None
        kw_str = _format_bound_field_kwargs(bound)
        rs, re_off = _node_byte_span(rcall, offsets, source)
        b_start_ln = statement_start_line(fac_fn.body[0])
        b_end_ln = fac_fn.end_lineno or fac_fn.lineno
        if b_start_ln == fac_fn.lineno:
            emitted_blocks.append(f'def {combo_nm}({fac_params}){ret_src}:\n    return {t_mt.new_name}({kw_str})\n')
        else:
            b_s = offsets[b_start_ln - 1]
            b_e = offsets[b_end_ln]
            raw_b = _apply_byte_replacements(source[b_s:b_e], [(rs - b_s, re_off - b_s, f'{t_mt.new_name}({kw_str})')])
            ded = [ln[4:] if ln.startswith('    ') else ('\n' if not ln.strip() else ln) for ln in raw_b.splitlines(keepends=True)]
            if ded and not ded[-1].endswith('\n'):
                ded[-1] += '\n'
            emitted_blocks.append(f'def {combo_nm}({fac_params}){ret_src}:\n' + ''.join(ded))

    cls_s_ln = statement_start_line(cls_node)
    cls_e_ln = cls_node.end_lineno or cls_node.lineno
    ext_reps.append((offsets[cls_s_ln - 1], offsets[cls_e_ln], '\n'.join(emitted_blocks)))
    return ext_reps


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
        if bn not in _STATELESS_PASSIVE_BASES:
            return False
    for dec in cls_node.decorator_list:
        if not _is_dataclass_dec(dec):
            return False
    has_fn_or_field = False
    for idx, st in enumerate(cls_node.body):
        if _is_docstring_expr(st, idx) or isinstance(st, ast.Pass):
            continue
        if isinstance(st, (ast.FunctionDef, ast.AnnAssign, ast.Assign)):
            if isinstance(st, ast.FunctionDef) and st.name != '__init__' and st.name.startswith('__') and st.name.endswith('__'):
                return False
            has_fn_or_field = True
            continue
        return False
    return has_fn_or_field


@dataclass(frozen=True, kw_only=True)
class DissolveProcedureClassOperation(RepositorySourceReprovedOperation):
    """Dissolve a file-local stateless singleton, non-escaping procedure class, 1-field scalar wrapper, or 1-member enum into module functions."""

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

        if refusal := _is_strictly_file_local_class(snapshot, file_path, mod, cls_node):
            raise NeedsInput(refusal, NeededInput.PROOF)

        source = snapshot.sources_by_file_path[file_path]
        offsets = _line_offsets(source)
        parents = _parent_map(mod)

        replacements = (
            _try_plan_single_member_enum(cls_node, mod, source, offsets, parents)
            or _try_plan_stateless_singleton(snapshot, file_path, cls_node, mod, source, offsets, parents)
            or _try_plan_single_field_scalar_box(cls_node, mod, source, offsets, parents)
            or _try_plan_non_escaping_procedure(cls_node, mod, source, offsets, parents)
        )
        NeedsInput.fail_if(
            replacements is None,
            f'`{qualname}` has escaping instances, polymorphic contracts, or unsupported body statements; preserving nominal class.',
            NeededInput.PROOF,
        )
        assert replacements is not None
        new_source = _apply_byte_replacements(source, replacements)
        new_source = re.sub(r'\n{4,}', '\n\n\n', new_source)
        try:
            ast.parse(new_source, filename=file_path)
        except SyntaxError as exc:
            raise NeedsInput(f'Dissolving `{qualname}` produced invalid syntax ({exc}).', NeededInput.PROOF) from exc

        old_lines = source.splitlines(keepends=True)
        new_lines = new_source.splitlines(keepends=True)
        NeedsInput.fail_if(
            len(new_lines) > len(old_lines),
            f'Dissolving `{qualname}` increases line count ({len(old_lines)} -> {len(new_lines)}).',
            NeededInput.PROOF,
        )
        rationale = self.rationale_text(
            f'Dissolves file-local 0-subclass wrapper/procedure class `{qualname}` into plain module functions (strictly nominal, zero tuple/dict bags).'
        )
        return (
            SourceSpanEdit.from_replacement_lines(
                file_path=file_path,
                start_line=1,
                end_line=max(len(old_lines), 1),
                replacement_lines=tuple(new_lines),
                rationale=rationale,
            ),
        )


__all__ = (
    'DissolveProcedureClassOperation',
    'is_dissolvable_procedure_class_ast',
)
