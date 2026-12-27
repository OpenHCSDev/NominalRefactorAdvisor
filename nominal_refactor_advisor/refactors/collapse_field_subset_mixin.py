"""Collapse zero-method, zero-non-base-reference field-subset & empty compound MI mixins.

Eliminates the combinatorial power-set / ``C(N, 2)`` explosion of 0–2-field
``@dataclass``, ``WireRecord``, ``DeclaredFamily(declared_name=None)``, and empty
compound-MI intermediate classes that carry zero methods, zero runtime identity or
contract consumers, and net-bloat LOC/chars relative to inlining into their
``2..max_children`` direct subclasses.

Paper 1 grounding:
- Never copies behavior (Theorem 4.7): refuses any class declaring a method,
  ``@property``, ``__post_init__``, or ``__init_subclass__``.
- Never erases runtime nominal identity or contracts (Theorem 4.8, Paper 4):
  requires zero non-base references anywhere in the repository, excludes
  ``Enum``/``Protocol``/``TypedDict``/``NamedTuple``/registered families, and
  protects ancestors of any class participating in ``.inherited_from(...)`` MRO
  shared-field introspection.
- Preserves exact Python C3 MRO across all children and diamond descendants,
  exact ``dataclasses.fields()`` order, and ``kw_only`` / ``frozen`` / ``slots``
  semantics.
- Enforces strict ``net_classes == -1`` and ``net_loc < 0`` and ``net_chars < 0``
  with ``<= 190c`` wrapped output and zero shims.
"""

from __future__ import annotations

import ast
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from nominal_refactor_advisor.ast_field_decoders import statement_start_line
from nominal_refactor_advisor.ast_projection import CallKeywords
from nominal_refactor_advisor.ast_tools import ParsedModule
from nominal_refactor_advisor.class_overlap import InconsistentDeclaredC3, c3_merge as _c3_merge
from nominal_refactor_advisor.refactors.dynamic_declaration_lowering import DynamicTargetLoweringOperation
from nominal_refactor_advisor.codemod_runtime import CodemodSourceSnapshot
from nominal_refactor_advisor.codemod_source_edits import (
    NominalSourceEdit,
    SourceSpanEdit,
)
from nominal_refactor_advisor.needed_input import NeededInput, NeedsInput
from nominal_refactor_advisor.python_module_identity import PythonModulePathIdentity
from nominal_refactor_advisor.refactors.class_overlap import OverlapClass
from nominal_refactor_advisor.refactors.collapse_mixin import (
    _KNOWN_EMPTY_EXTERNAL_SYMBOLS,
    _TRIVIAL_BASES,
    _TopLevelBindingsCollector,
    _ancestor_closure_for_symbols,
    _append_folded_member_edits,
    _apply_cross_file_import_edits,
    _ast_leaf_name,
    _bindings_for_parsed_module,
    _class_line_bounds,
    _collect_cross_file_imports,
    _append_import_lines_edit,
    _dataclass_field_name,
    _dc_field_positional_kind,
    _declared_member_names,
    _format_from_import_lines,
    _module_has_future_annotations,
    _declared_type_param_names,
    _decorator_leaf_name,
    _extract_mixin_member_lines,
    _following_attr_doc,
    _generic_base_param_names,
    _has_annassign_fields,
    _intervening_mro_refusal,
    _is_dataclass_decorator,
    _is_docstring_or_pass,
    _is_empty_slots_stmt,
    _is_none_const,
    _kept_mixin_body_statements,
    _lineage_symbols,
    _merge_or_append_import_lines_edits,
    _non_direct_import_refusal_reason,
    _open_extension_ancestor_refusal_reason,
    _optional_overlap_class,
    _partial_c3_mro,
    _reconcile_mixin_decorators,
    _registered_family_refusal_reason,
    _resolve_symbol_following_aliases,
    _snapshot_modules_by_token,
    _string_import_refusal_reason,
    _subscript_args,
    _apply_type_param_substitutions, _wrap_overlong_single_line,
)
from nominal_refactor_advisor.refactors.collapse_protocol import _AllExportFinder, _AnyReferenceFinder
from nominal_refactor_advisor.refactors.module_move_redirects import _SourceModuleObjectReads
from nominal_refactor_advisor.refactors.restated_bases import ClassHeaderSpanSourceAuthority
from nominal_refactor_advisor.semantic_match import (
    as_ast,
    base_simple_name as _base_simple_name,
    constant_bool,
    is_ast,
    iter_ast_nodes,
    name_id,
    single_assign_target,
)

_DEFAULT_MAX_CHILDREN: int = 256
_FORBIDDEN_LINEAGE_TAILS: frozenset[str] = frozenset(
    {
        'RefactorConcept',
        'Enum',
        'IntEnum',
        'StrEnum',
        'Flag',
        'IntFlag',
        'ReprEnum',
        'Protocol',
        'TypedDict',
        'NamedTuple',
        'StageCliSpec',
        'CliFlagMixin',
    }
)
_BLOCKED_CLASS_KEYWORDS: frozenset[str] = frozenset({'affix', 'extensible'})
_FORBIDDEN_MEMBER_NAMES: frozenset[str] = frozenset(
    {
        '__init_subclass__',
        '__registry__',
        '__registry_key__',
        '__registry_family__',
        '__match_args__',
        '__slots__',
        'entry_point_group',
    }
)


def _is_skippable_mixin_body_stmt(stmt: ast.stmt, idx: int, skip_doc_indices: set[int]) -> bool:
    if idx in skip_doc_indices:
        return True
    return _is_docstring_or_pass(stmt, idx) or _is_empty_slots_stmt(stmt)


_ALLOWED_MICRO_METHOD_DECORATORS: frozenset[str] = frozenset(
    {'property', 'cached_property', 'classmethod', 'staticmethod', 'override', 'abstractmethod'}
)


def _is_abstractmethod_fn(fn: ast.FunctionDef) -> bool:
    return any(_decorator_leaf_name(d) == 'abstractmethod' for d in fn.decorator_list)


def _is_small_micro_mixin_method(fn: ast.FunctionDef) -> bool:
    if fn.name in _FORBIDDEN_MEMBER_NAMES or (fn.name.startswith('__') and fn.name.endswith('__')):
        return False
    for dec in fn.decorator_list:
        if _decorator_leaf_name(dec) not in _ALLOWED_MICRO_METHOD_DECORATORS:
            return False
    if _is_abstractmethod_fn(fn):
        return True
    eff_body = [s for idx, s in enumerate(fn.body) if not (idx == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))]
    if len(eff_body) != 1:
        return False
    if (eff_body[0].end_lineno or eff_body[0].lineno) - eff_body[0].lineno + 1 >= 6:
        return False
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == 'super':
            return False
        if isinstance(sub, (ast.ClassDef, ast.Yield, ast.YieldFrom, ast.Await)):
            return False
    return True


def is_field_subset_mixin_ast_candidate(node: ast.ClassDef) -> bool:
    """Fast syntactic screen for empty intermediates, field-subset mixins, and 2-child 1-method micro-mixins."""
    kws = CallKeywords.of(node.keywords)
    if kws.splats or any(k.name in _BLOCKED_CLASS_KEYWORDS for k in kws.named):
        return False
    for dec in node.decorator_list:
        if not _is_dataclass_decorator(dec) and _decorator_leaf_name(dec) != 'total_ordering':
            return False
    skip_doc_indices: set[int] = set()
    callable_count = 0
    body = node.body
    for idx, stmt in enumerate(body):
        if _is_skippable_mixin_body_stmt(stmt, idx, skip_doc_indices):
            continue
        if ann_stmt := as_ast(stmt, ast.AnnAssign):
            nm = name_id(ann_stmt.target)
            if not nm or nm in _FORBIDDEN_MEMBER_NAMES:
                return False
            if _ast_leaf_name(ann_stmt.annotation) == 'KW_ONLY':
                return False
            if _following_attr_doc(body, idx):
                skip_doc_indices.add(idx + 1)
            continue
        if assign_stmt := as_ast(stmt, ast.Assign):
            nm = name_id(single_assign_target(assign_stmt))
            if not nm or nm in _FORBIDDEN_MEMBER_NAMES:
                return False
            if _following_attr_doc(body, idx):
                skip_doc_indices.add(idx + 1)
            continue
        if fn_stmt := as_ast(stmt, ast.FunctionDef):
            if not _is_small_micro_mixin_method(fn_stmt):
                return False
            if not _is_abstractmethod_fn(fn_stmt):
                callable_count += 1
                if callable_count > 6:
                    return False
            continue
        return False
    return True


def _parsed_modules_by_path(snapshot: CodemodSourceSnapshot) -> Mapping[str, ParsedModule]:
    return snapshot.retained_operation_derivation(
        ('field_subset_parsed_by_path',),
        lambda: {m.file_path: m for m in snapshot.parsed_modules},
    )


def _module_top_bindings(snapshot: CodemodSourceSnapshot, parsed: ParsedModule) -> _TopLevelBindingsCollector:
    def _build() -> _TopLevelBindingsCollector:
        bindings = _bindings_for_parsed_module(parsed, parsed.module_name, parsed.file_path)
        if mod := as_ast(parsed.module, ast.Module):
            bindings.collect_module(mod)
        return bindings

    return snapshot.retained_operation_derivation(('field_subset_module_bindings', parsed.file_path), _build)


def _inherited_from_sensitive_symbols(snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    """Return every class symbol (and its ancestors/descendants) participating in ``.inherited_from(...)``."""

    def _build() -> frozenset[str]:
        by_tok = _snapshot_modules_by_token(snapshot)
        candidates = by_tok.get('inherited_from', ())
        if not candidates:
            return frozenset()
        index = snapshot.overlap_class_index
        sensitive_roots: set[str] = set()
        for parsed in candidates:
            mod = as_ast(parsed.module, ast.Module)
            if not mod:
                continue
            class_stack: list[str] = []

            def _walk(node: ast.AST) -> None:
                if cls_def := as_ast(node, ast.ClassDef):
                    class_stack.append(cls_def.name)
                    for stmt in cls_def.body:
                        _walk(stmt)
                    class_stack.pop()
                    return
                if call := as_ast(node, ast.Call):
                    attr = as_ast(call.func, ast.Attribute)
                    if attr and attr.attr == 'inherited_from':
                        recv_name = name_id(attr.value)
                        if recv_name in ('cls', 'self') and class_stack:
                            sym = f"{parsed.module_name}.{'.'.join(class_stack)}"
                            if sym in index.classes_by_symbol:
                                sensitive_roots.add(sym)
                                return
                        if recv_name:
                            local_sym = f'{parsed.module_name}.{recv_name}'
                            if local_sym in index.classes_by_symbol:
                                sensitive_roots.add(local_sym)
                                return
                            for sym in index.symbols_by_simple_name.get(recv_name, ()):
                                sensitive_roots.add(sym)
                                return
                        for cls_sym, cf in index.classes_by_symbol.items():
                            if cf.file_path == parsed.file_path:
                                sensitive_roots.add(cls_sym)
                        return
                for subnode in ast.iter_child_nodes(node):
                    _walk(subnode)

            _walk(mod)
        if not sensitive_roots:
            return frozenset()
        sensitive: set[str] = set()
        for root_sym in sensitive_roots:
            sensitive.add(root_sym)
            sensitive.update(index.ancestor_symbols(root_sym))
            for desc in index.descendant_symbols(root_sym):
                sensitive.add(desc)
                sensitive.update(index.ancestor_symbols(desc))
        return frozenset(sensitive)

    return snapshot.retained_operation_derivation(('field_subset_inherited_from_sensitive',), _build)


def _direct_bases_introspected_names(snapshot: CodemodSourceSnapshot) -> frozenset[str]:
    """Return simple class names whose ``.__bases__`` is directly accessed anywhere in the snapshot."""

    def _build() -> frozenset[str]:
        by_tok = _snapshot_modules_by_token(snapshot)
        found: set[str] = set()
        for parsed in by_tok.get('__bases__', ()):
            for attr in iter_ast_nodes(parsed.module, ast.Attribute):
                if attr.attr != '__bases__':
                    continue
                if nm := name_id(attr.value):
                    found.add(nm)
        return frozenset(found)

    return snapshot.retained_operation_derivation(('field_subset_direct_bases_introspected',), _build)


def _line_byte_offsets(source: str) -> list[int]:
    offs = [0]
    for ln in source.splitlines(keepends=True):
        offs.append(offs[-1] + len(ln))
    return offs


def _ast_byte_span(node: ast.AST, offs: list[int], source: str) -> tuple[int, int]:
    sl, sc = getattr(node, 'lineno'), getattr(node, 'col_offset')
    el, ec = getattr(node, 'end_lineno'), getattr(node, 'end_col_offset')
    slt = source[offs[sl - 1] :].splitlines(keepends=True)[0]
    elt = source[offs[el - 1] :].splitlines(keepends=True)[0]
    return (
        offs[sl - 1] + len(slt.encode('utf-8')[:sc].decode('utf-8')),
        offs[el - 1] + len(elt.encode('utf-8')[:ec].decode('utf-8')),
    )


_GENERIC_DESCRIPTOR_WRAPPERS: frozenset[str] = frozenset(
    {'AliasProperty', 'ClassAliasProperty', 'ConstantProperty', 'CollectionAttributeProjection'}
)


def _is_pure_instance_annotation_name(node: ast.AST, parents: Mapping[int, ast.AST]) -> bool:
    cur: ast.AST = node
    in_ann = False
    while id(cur) in parents:
        par = parents[id(cur)]
        if isinstance(par, ast.Subscript):
            v = par.value
            vname = v.id if isinstance(v, ast.Name) else (v.attr if isinstance(v, ast.Attribute) else '')
            if vname in ('type', 'Type'):
                return False
            if vname in _GENERIC_DESCRIPTOR_WRAPPERS and par.slice is cur:
                gpar = parents.get(id(par))
                if isinstance(gpar, ast.Call) and gpar.func is par:
                    in_ann = True
                    break
        if isinstance(par, ast.Call) and _ast_leaf_name(par.func) == 'cast' and len(par.args) == 2 and par.args[0] is cur and not par.keywords:
            in_ann = True
            break
        if isinstance(par, ast.arg) and par.annotation is cur:
            in_ann = True
            break
        if isinstance(par, (ast.FunctionDef, ast.AsyncFunctionDef)) and par.returns is cur:
            in_ann = True
            break
        if isinstance(par, ast.AnnAssign) and par.annotation is cur:
            in_ann = True
            break
        if isinstance(par, ast.TypeAlias) and par.value is cur:
            in_ann = True
            break
        if isinstance(par, ast.TypeVar) and getattr(par, 'bound', None) is cur:
            in_ann = True
            break
        if isinstance(par, ast.keyword) and par.arg == 'bound':
            gpar = parents.get(id(par))
            if isinstance(gpar, ast.Call) and _ast_leaf_name(gpar.func) == 'TypeVar':
                in_ann = True
                break
        cur = par
    return in_ann


def _project_generic_mixin_union(
    mixin: OverlapClass,
    children: Sequence[OverlapClass],
    sub_node: ast.Subscript,
) -> str | None:
    mixin_tps = _declared_type_param_names(mixin.node)
    if not mixin_tps:
        return None
    call_args = [ast.unparse(a) for a in _subscript_args(sub_node)]
    if len(call_args) != len(mixin_tps):
        return None
    mixin_simple = mixin.facts.simple_name
    arms: list[str] = []
    for child in children:
        cname = child.facts.simple_name
        child_tps = _declared_type_param_names(child.node)
        mbase = next((b for b in child.node.bases if _base_simple_name(b) == mixin_simple), None)
        if mbase is None:
            return None
        if not isinstance(mbase, ast.Subscript):
            if child_tps:
                return None
            arms.append(cname)
            continue
        b_args = _subscript_args(mbase)
        if len(b_args) != len(mixin_tps):
            return None
        b_names = [a.id if isinstance(a, ast.Name) else '' for a in b_args]
        if not child_tps:
            # Concrete specialization on child: sound only when caller args match child's base args or are Any/object
            if all(ca in (ast.unparse(ba), 'Any', 'object') for ca, ba in zip(call_args, b_args, strict=True)):
                arms.append(cname)
            else:
                return None
        else:
            proj_c: list[str] = []
            for ctp in child_tps:
                if ctp not in b_names:
                    return None
                proj_c.append(call_args[b_names.index(ctp)])
            arms.append(f"{cname}[{', '.join(proj_c)}]")
    return ' | '.join(arms)


def _runtime_type_tuple_redirect_kind(node: ast.Name, parents: Mapping[int, ast.AST], *, require_inside_fn: bool) -> str | None:
    if require_inside_fn:
        cur: ast.AST = node
        inside_fn = False
        while id(cur) in parents:
            cur = parents[id(cur)]
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inside_fn = True
                break
        if not inside_fn:
            return None
    par = parents.get(id(node))
    if isinstance(par, ast.Call) and isinstance(par.func, ast.Name) and par.func.id in ('isinstance', 'issubclass') and len(par.args) == 2 and par.args[1] is node and not par.keywords:
        return 'tuple_wrap'
    if isinstance(par, ast.ExceptHandler) and par.type is node:
        return 'tuple_wrap'
    if isinstance(par, ast.Tuple) and isinstance(par.ctx, ast.Load):
        gpar = parents.get(id(par))
        if isinstance(gpar, ast.Call) and isinstance(gpar.func, ast.Name) and gpar.func.id in ('isinstance', 'issubclass') and len(gpar.args) == 2 and gpar.args[1] is par and not gpar.keywords:
            return 'tuple_splice'
        if isinstance(gpar, ast.ExceptHandler) and gpar.type is par:
            return 'tuple_splice'
    return None


def _plan_non_base_annotation_and_all_redirects(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    mixin_parsed: ParsedModule,
    children: Sequence[OverlapClass],
    parsed_by_path: Mapping[str, ParsedModule],
    rationale: str,
) -> tuple[str, dict[str, list[tuple[int, int, str]]], dict[str, list[str]], set[str]]:
    """Prove ``mixin`` has zero runtime/type-object refs; plan ``__all__`` pruning and ``Child1 | Child2`` annotation rewrites.

    Returns ``(refusal_reason, line_replacements_by_fp, extra_imports_by_fp, external_importer_fps_to_clean)``.
    """
    mixin_simple = mixin.facts.simple_name
    mixin_mod = mixin_parsed.module_name
    children_by_file: dict[str, list[OverlapClass]] = defaultdict(list)
    for child in children:
        children_by_file[child.file_path].append(child)
    child_names = [c.facts.simple_name for c in children]
    can_tuple_redirect = 2 <= len(children) <= 6 and len(set(child_names)) == len(child_names)
    can_union_redirect = (
        can_tuple_redirect
        and not _declared_type_param_names(mixin.node)
        and not any(_declared_type_param_names(c.node) for c in children)
    )
    can_generic_union_redirect = can_tuple_redirect and bool(_declared_type_param_names(mixin.node))
    union_text = ' | '.join(child_names)
    tuple_elems_text = ', '.join(child_names)
    import_graph = snapshot.class_overlap_verdicts.module_imports

    # Map each child's (simple_name, module_name, file_path, end_lineno)
    child_meta = [
        (c.facts.simple_name, parsed_by_path[c.file_path].module_name, c.file_path, c.node.end_lineno or c.node.lineno)
        for c in children
    ]

    byte_reps_by_fp: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    extra_imports_by_fp: dict[str, list[str]] = defaultdict(list)
    ext_importer_fps: set[str] = set()
    new_mod_edges: set[tuple[str, str]] = set()

    for parsed in _snapshot_modules_by_token(snapshot).get(mixin_simple, ()):
        fp = parsed.file_path
        tree = as_ast(parsed.module, ast.Module)
        if not tree:
            continue
        parents: dict[int, ast.AST] = {}
        for pnode in ast.walk(tree):
            for ch_node in ast.iter_child_nodes(pnode):
                parents[id(ch_node)] = pnode

        offs = _line_byte_offsets(parsed.source)
        all_stmt_ids: set[int] = set()
        if mixin_simple in _AllExportFinder.in_module(tree).all_names:
            if Path(fp).name == '__init__.py':
                return (f'`{mixin.qualname}` is exported via package `__all__` in `{fp}`.', {}, {}, set())
            pruned_any_all = False
            for st in tree.body:
                if (
                    isinstance(st, ast.Assign)
                    and len(st.targets) == 1
                    and isinstance(st.targets[0], ast.Name)
                    and st.targets[0].id == '__all__'
                    and isinstance(st.value, (ast.Tuple, ast.List))
                    and all(isinstance(el, ast.Constant) and isinstance(el.value, str) for el in st.value.elts)
                ):
                    kept_names = [el.value for el in st.value.elts if isinstance(el, ast.Constant) and el.value != mixin_simple]
                    if len(kept_names) != len(st.value.elts):
                        all_stmt_ids.update(id(x) for x in ast.walk(st))
                        s_b, e_b = _ast_byte_span(st, offs, parsed.source)
                        br_open, br_close = ('[', ']') if isinstance(st.value, ast.List) else ('(', ')')
                        if not kept_names:
                            rep_all = f'__all__ = {br_open}{br_close}'
                        elif len(kept_names) == 1 and br_open == '(':
                            rep_all = f'__all__ = ({kept_names[0]!r},)'
                        else:
                            rep_all = f"__all__ = {br_open}{', '.join(repr(x) for x in kept_names)}{br_close}"
                        byte_reps_by_fp[fp].append((s_b, e_b, rep_all))
                        pruned_any_all = True
            if not pruned_any_all:
                return (f'`{mixin.qualname}` is exported via non-literal `__all__` in `{fp}`.', {}, {}, set())

        bindings = _module_top_bindings(snapshot, parsed)
        matching_imports = [
            imp_from
            for im in bindings.import_nodes
            if (imp_from := as_ast(im, ast.ImportFrom))
            and (
                (res := bindings._resolve_import_from_module(imp_from)) == mixin_mod
                or res.endswith(f'.{mixin_mod}')
            )
            and any(a.name == mixin_simple for a in imp_from.names)
        ]
        for im in matching_imports:
            if any(a.name == mixin_simple and a.asname and a.asname != mixin_simple for a in im.names):
                return (f'`{mixin.qualname}` is imported with a rename alias in `{fp}:{im.lineno}`.', {}, {}, set())

        if fp != mixin.file_path and not matching_imports:
            if mixin_simple in bindings.local_defs or mixin_simple in bindings.import_stmt_by_name:
                continue
            short_mod = mixin_mod.rsplit('.', 1)[-1]
            if short_mod not in parsed.source:
                continue

        syntax = parsed.syntax_index
        excluded_ids: set[int] = set(all_stmt_ids)
        for im in matching_imports:
            excluded_ids.update(id(x) for x in ast.walk(im))
        if fp == mixin.file_path and mixin.node.lineno in syntax.classes_by_line:
            excluded_ids.update(id(x) for x in ast.walk(syntax.classes_by_line[mixin.node.lineno]))
        for child in children_by_file.get(fp, ()):
            if child.node.lineno in syntax.classes_by_line:
                child_ast = syntax.classes_by_line[child.node.lineno]
                for base in child_ast.bases:
                    if _base_simple_name(base) == mixin_simple:
                        target_b = base.value if isinstance(base, ast.Subscript) else base
                        excluded_ids.update(id(x) for x in ast.walk(target_b))

        # Walk module AST for any remaining references to mixin_simple
        same_file_max_child_end_pre = max((cend for _, _, cfp, cend in child_meta if cfp == fp), default=0)
        ann_nodes: list[tuple[ast.AST, str, str]] = []
        for node in ast.walk(tree):
            if id(node) in excluded_ids:
                continue
            if isinstance(node, ast.Constant) and node.value == mixin_simple:
                return (f'`{mixin.qualname}` is referenced as string literal in `{fp}:{getattr(node, "lineno", 0)}`.', {}, {}, set())
            if isinstance(node, ast.Name) and node.id == mixin_simple:
                if isinstance(node.ctx, ast.Load):
                    par_n = parents.get(id(node))
                    if (
                        can_generic_union_redirect
                        and isinstance(par_n, ast.Subscript)
                        and par_n.value is node
                        and not any(isinstance(sn, ast.Name) and sn.id == mixin_simple for sn in ast.walk(par_n.slice))
                        and _is_pure_instance_annotation_name(par_n, parents)
                    ):
                        proj_u = _project_generic_mixin_union(mixin, children, par_n)
                        if proj_u is not None:
                            ann_nodes.append((par_n, 'ann_custom', proj_u))
                            continue
                    if can_union_redirect and _is_pure_instance_annotation_name(node, parents):
                        ann_nodes.append((node, 'ann', union_text))
                        continue
                    if can_tuple_redirect and (rt_kind := _runtime_type_tuple_redirect_kind(node, parents, require_inside_fn=same_file_max_child_end_pre >= node.lineno)) is not None:
                        ann_nodes.append((node, rt_kind, ''))
                        continue
                return (
                    f'`{mixin.qualname}` has non-annotation reference at `{fp}:{node.lineno}`; '
                    'multi-child collapse only redirects pure type annotations and isinstance/issubclass/except tuples.',
                    {},
                    {},
                    set(),
                )

        if matching_imports and fp not in children_by_file and fp != mixin.file_path:
            ext_importer_fps.add(fp)

        if ann_nodes:
            if fp.replace('\\', '/').startswith(str(Path(mixin.file_path).anchor)) and '/tests/' in fp.replace('\\', '/'):
                return (f'`{mixin.qualname}` is referenced in test module `{fp}`.', {}, {}, set())
            has_future = _module_has_future_annotations(tree)
            same_file_max_child_end = max((cend for _, _, cfp, cend in child_meta if cfp == fp), default=0)
            # Verify every child can be bound in `fp` without collision or import cycle
            for cname, cmod, cfp, _ in child_meta:
                if cfp == fp:
                    continue
                already_bound_same = False
                if cname in bindings.all_bound:
                    if any(
                        isinstance(im, ast.ImportFrom)
                        and ((res := bindings._resolve_import_from_module(im)) == cmod or res.endswith(f'.{cmod}'))
                        and any((a.asname or a.name) == cname and a.name == cname for a in im.names)
                        for im in bindings.import_nodes
                    ):
                        already_bound_same = True
                    else:
                        return (f'`{fp}` already binds `{cname}` to another symbol; cannot redirect `{mixin_simple}` -> `{union_text}`.', {}, {}, set())
                if not already_bound_same:
                    if cmod in import_graph.imports and parsed.module_name in import_graph.reachable(cmod):
                        return (f'redirecting `{mixin_simple}` -> `{union_text}` in `{fp}` would close an import cycle with `{cmod}`.', {}, {}, set())
                    if (cmod, parsed.module_name) in new_mod_edges:
                        return (f'redirecting `{mixin_simple}` -> `{union_text}` creates mutual import between `{parsed.module_name}` and `{cmod}`.', {}, {}, set())
                    new_mod_edges.add((parsed.module_name, cmod))
                    imp_ln = f'from {cmod} import {cname}'
                    if imp_ln not in extra_imports_by_fp[fp]:
                        extra_imports_by_fp[fp].append(imp_ln)

            for n, rkind, custom_u in ann_nodes:
                if rkind == 'tuple_wrap':
                    rep = f'({tuple_elems_text})'
                elif rkind == 'tuple_splice':
                    rep = tuple_elems_text
                else:
                    u_str = custom_u or union_text
                    par = parents.get(id(n))
                    # Do not quote inside cast(...) first argument or Generic[...] descriptor calls when future annotations are off
                    in_runtime_eval_ann = isinstance(par, ast.Call) or (
                        isinstance(par, ast.Subscript) and _ast_leaf_name(par.value) in _GENERIC_DESCRIPTOR_WRAPPERS
                    )
                    need_quote = (not has_future) and same_file_max_child_end >= getattr(n, 'lineno', 0)
                    if need_quote and in_runtime_eval_ann:
                        return (f'import-time runtime annotation `{mixin_simple}` at `{fp}:{getattr(n, "lineno", 0)}` precedes child declaration.', {}, {}, set())
                    if need_quote:
                        rep = f"'{u_str}'"
                    elif isinstance(par, ast.Attribute) or (isinstance(par, ast.Subscript) and par.value is n):
                        rep = f'({u_str})'
                    else:
                        rep = u_str
                s_b, e_b = _ast_byte_span(n, offs, parsed.source)
                byte_reps_by_fp[fp].append((s_b, e_b, rep))

    return ('', dict(byte_reps_by_fp), dict(extra_imports_by_fp), ext_importer_fps)

def _base_symbol_map(snapshot: CodemodSourceSnapshot, cls_obj: OverlapClass) -> dict[int, str]:
    verdicts = snapshot.class_overlap_verdicts
    brefs = cls_obj.facts.base_references
    if cls_obj.facts.base_references_are_complete and len(brefs) == len(cls_obj.node.bases):
        return {
            i: _resolve_symbol_following_aliases(snapshot, qn)
            for i, r in enumerate(brefs)
            if (qn := '.'.join(r.resolved_parts))
        }
    try:
        rsyms = verdicts.bases(cls_obj.symbol)[: len(cls_obj.node.bases)]
    except (ValueError, NeedsInput):
        rsyms = cls_obj.facts.resolved_base_symbols
    mapping: dict[int, str] = {}
    used: set[int] = set()
    for i, base in enumerate(cls_obj.node.bases):
        if sp := _base_simple_name(base):
            for ri, sym in enumerate(rsyms):
                if ri not in used and sym.rsplit('.', 1)[-1] == sp:
                    mapping[i] = _resolve_symbol_following_aliases(snapshot, sym)
                    used.add(ri)
                    break
    return mapping


def _all_children_c3_consistent(
    snapshot: CodemodSourceSnapshot,
    overrides: Mapping[str, tuple[str, ...]],
    child_symbols: Sequence[str],
) -> tuple[bool, str]:
    """Verify simultaneous C3 MRO consistency across all children and every diamond descendant."""
    verdicts = snapshot.class_overlap_verdicts
    index = snapshot.overlap_class_index
    for sym, bases in overrides.items():
        if len(bases) > 1:
            if len(set(bases)) != len(bases):
                return (False, sym)
            memo: dict[str, tuple[str, ...] | None] = {}
            pseqs: list[list[str]] = []
            for base_sym in bases:
                m = _partial_c3_mro(snapshot, base_sym, overrides, memo, set())
                if not m:
                    return (False, sym)
                pseqs.append(list(m))
            pseqs.append(list(bases))
            if not _c3_merge(pseqs):
                return (False, sym)

    checked: set[str] = set()
    to_check: list[str] = []
    for csym in child_symbols:
        for sym in (csym, *sorted(index.descendant_symbols(csym))):
            if sym not in checked:
                checked.add(sym)
                to_check.append(sym)
    pmemo: dict[str, tuple[str, ...] | None] = {}
    for sym in to_check:
        label = index.classes_by_symbol[sym].qualname if sym in index.classes_by_symbol else sym
        try:
            verdicts.linearized_with(sym, overrides)
            continue
        except (InconsistentDeclaredC3, ValueError):
            return (False, label)
        except NeedsInput:
            pass
        try:
            verdicts.linearized(sym)
        except InconsistentDeclaredC3:
            return (False, label)
        except (ValueError, NeedsInput):
            if not _partial_c3_mro(snapshot, sym, overrides, pmemo, set()):
                return (False, label)
        else:
            return (False, label)
    return (True, '')


@dataclass(frozen=True)
class _PlannedChildFold:
    child: OverlapClass
    rebuilt_override: tuple[str, ...]
    edits: tuple[NominalSourceEdit, ...]
    imports_to_add: tuple[str, ...]
    needs_dc_field_import: bool


def _has_dataclass_true_kwarg(cls_node: ast.ClassDef, kw_name: str) -> bool:
    for dec in cls_node.decorator_list:
        if not _is_dataclass_decorator(dec):
            continue
        call = as_ast(dec, ast.Call)
        if not call:
            continue
        kws = CallKeywords.of(call.keywords)
        if kw_name in kws.by_name and constant_bool(kws.by_name[kw_name]) is True:
            return True
    return False


def _dataclass_reordering_is_order_safe(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    child: OverlapClass,
    *,
    force_field_kw_only: bool | None,
) -> bool:
    """True when moving ``mixin``'s fields after a left dataclass base cannot alter runtime behavior."""
    if not (_has_dataclass_true_kwarg(mixin.node, 'kw_only') or force_field_kw_only is True):
        return False
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    for sym in (child.symbol, *index.descendant_symbols(child.symbol)):
        if verdicts.field_order_reads.first_read(sym):
            return False
        if sym in index.classes_by_symbol:
            cf = index.classes_by_symbol[sym]
            if verdicts.uses.constructions_of(cf, positional=True):
                return False
            if cls_obj := _optional_overlap_class(snapshot, sym):
                if _has_dataclass_true_kwarg(cls_obj.node, 'order'):
                    return False
    return True


def _should_skip_promoted_base(
    nm: str,
    rs: str,
    existing_bnames: frozenset[str],
    child_spec_gen: bool,
    rem_ancs: frozenset[str],
) -> bool:
    if not nm or nm in _TRIVIAL_BASES:
        return True
    if nm in existing_bnames or (nm == 'Generic' and child_spec_gen):
        return True
    return bool(rs and rs in rem_ancs)


def _conflicting_unresolved_external_promotion(
    snapshot: CodemodSourceSnapshot,
    promoted_entries: Sequence[tuple[str, str]],
    right_syms: Sequence[str],
) -> str:
    if not promoted_entries or not right_syms:
        return ''
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts

    def _is_unres_ext(sym: str) -> bool:
        if sym in _KNOWN_EMPTY_EXTERNAL_SYMBOLS or sym in index.classes_by_symbol:
            return False
        return not verdicts.ancestor(sym)

    r_pkgs = frozenset(
        a.split('.', 1)[0]
        for a in _ancestor_closure_for_symbols(snapshot, right_syms)
        if '.' in a and _is_unres_ext(a)
    )
    if not r_pkgs:
        return ''
    for src_t, sym in promoted_entries:
        if not sym:
            return src_t
        if '.' not in sym or not _is_unres_ext(sym):
            continue
        if sym.split('.', 1)[0] in r_pkgs:
            return sym
    return ''


def _left_dataclass_ancestor_name(
    snapshot: CodemodSourceSnapshot,
    left_syms: Sequence[str],
) -> str:
    index = snapshot.overlap_class_index
    for asym in _ancestor_closure_for_symbols(snapshot, left_syms):
        if asym not in index.classes_by_symbol:
            continue
        af = index.classes_by_symbol[asym]
        if not af.dataclass_declaration.generates_construction:
            continue
        ac = _optional_overlap_class(snapshot, asym)
        has_fields = _has_annassign_fields(ac.node) if ac else bool(af.own_dataclass_field_names)
        if has_fields:
            return af.qualname
    return ''


def _wrap_member_lines(lines: Sequence[str], *, limit: int = 190) -> list[str]:
    out: list[str] = []
    for ln in lines:
        if len(ln.rstrip('\r\n')) > limit:
            out.extend(_wrap_overlong_single_line(ln, limit=limit).splitlines(keepends=True))
        else:
            out.append(ln)
    return out


def _plan_single_child_fold(
    snapshot: CodemodSourceSnapshot,
    mixin: OverlapClass,
    mixin_source: str,
    mixin_parsed: ParsedModule,
    mixin_base_syms: Mapping[int, str],
    mixin_tparams: tuple[str, ...],
    child: OverlapClass,
    parsed_by_path: Mapping[str, ParsedModule],
    rationale: str,
    *,
    self_ref_reps: Sequence[tuple[int, int, int, str]] = (),
) -> _PlannedChildFold:
    index = snapshot.overlap_class_index
    verdicts = snapshot.class_overlap_verdicts
    mixin_simple = mixin.facts.simple_name
    child_members = _declared_member_names(child.node)
    child_source = snapshot.sources_by_file_path[child.file_path]
    child_header = ClassHeaderSpanSourceAuthority(child.node, child_source)
    NeedsInput.fail_if(
        not child_header.can_rewrite,
        f'`{child.qualname}` has an unrewritable class header.',
        NeededInput.OPERATION,
    )
    dropped_bases = tuple(b for b in child.node.bases if _base_simple_name(b) == mixin_simple)
    NeedsInput.fail_if(
        not dropped_bases,
        f'`{child.qualname}` does not directly list `{mixin_simple}` in its bases.',
        NeededInput.SOURCE_CHANGE,
    )
    dropped_sub_args = _subscript_args(dropped_bases[0])
    if mixin_tparams:
        if len(dropped_sub_args) == len(mixin_tparams):
            type_param_subs = {
                p: ast.unparse(a)
                for p, a in zip(mixin_tparams, dropped_sub_args, strict=True)
                if ast.unparse(a) != p
            }
        else:
            child_tp_set = frozenset(_declared_type_param_names(child.node)) | frozenset(
                _generic_base_param_names(child.node)
            )
            if unbound := [p for p in mixin_tparams if p not in child_tp_set]:
                raise NeedsInput(
                    f"`{mixin.node.name}` declares type parameter(s) {', '.join(unbound)} "
                    f'not bound on `{child.node.name}`.',
                    NeededInput.PROOF,
                )
            type_param_subs = {}
    else:
        type_param_subs = {}

    child_base_syms = _base_symbol_map(snapshot, child)
    mixin_pos = next(i for i, b in enumerate(child.node.bases) if _base_simple_name(b) == mixin_simple)
    rem_child_syms = tuple(
        child_base_syms[i]
        for i, b in enumerate(child.node.bases)
        if _base_simple_name(b) != mixin_simple and i in child_base_syms
    )
    rem_ancs = _ancestor_closure_for_symbols(snapshot, rem_child_syms)
    existing_bnames = frozenset(_base_simple_name(b) for b in child.node.bases)
    child_spec_gen = bool(dropped_sub_args)
    promoted_entries: list[tuple[str, str]] = []
    promoted_nodes: list[ast.expr] = []
    for i, base_node in enumerate(mixin.node.bases):
        nm = _base_simple_name(base_node)
        rs = mixin_base_syms.get(i, '')
        if _should_skip_promoted_base(nm, rs, existing_bnames, child_spec_gen, rem_ancs):
            continue
        base_txt = ast.unparse(base_node)
        if type_param_subs:
            base_txt = _apply_type_param_substitutions([base_txt], type_param_subs)[0]
        promoted_entries.append((base_txt, rs))
        promoted_nodes.append(base_node)

    rebuilt_bases: list[str] = []
    rebuilt_syms: list[str] = []
    inserted_p = False
    for i, base_node in enumerate(child.node.bases):
        if _base_simple_name(base_node) == mixin_simple:
            if not inserted_p:
                for src_t, sym in promoted_entries:
                    rebuilt_bases.append(src_t)
                    if sym and sym != 'builtins.object':
                        rebuilt_syms.append(sym)
                inserted_p = True
        else:
            rebuilt_bases.append(child_header.item_source_in(child_header.source, base_node))
            if (sym := child_base_syms.get(i, '')) and sym != 'builtins.object':
                rebuilt_syms.append(sym)

    right_syms = tuple(
        child_base_syms[i] for i in range(mixin_pos + 1, len(child.node.bases)) if i in child_base_syms
    )
    if bad_ext := _conflicting_unresolved_external_promotion(snapshot, promoted_entries, right_syms):
        raise NeedsInput(
            f"promoting unresolved external base `{bad_ext}` from `{mixin.qualname}` "
            f"ahead of `{child.qualname}`'s remaining bases cannot be proved C3-consistent.",
            NeededInput.PROOF,
        )

    try:
        implicit_child = verdicts.bases(child.symbol)[len(child.node.bases) :]
    except (ValueError, NeedsInput):
        implicit_child = ()
    rebuilt_override = tuple(s for s in (*rebuilt_syms, *implicit_child) if s and s != 'builtins.object')

    xfer_dec_lines, xfer_dc, force_field_kw_only = _reconcile_mixin_decorators(
        mixin, mixin_source, child, child_members
    )
    inherited_concrete = frozenset(
        m
        for anc in rem_ancs
        if (af := index.classes_by_symbol.get(anc) or verdicts.ancestor(anc))
        for m in af.method_names
        if m not in af.abstract_method_names
    )
    left_syms_all = tuple(child_base_syms[i] for i in range(mixin_pos) if i in child_base_syms)
    left_anc_members: set[str] = set()
    if left_syms_all:
        for asym in _ancestor_closure_for_symbols(snapshot, left_syms_all):
            if af := (index.classes_by_symbol.get(asym) or verdicts.ancestor(asym)):
                left_anc_members.update(
                    d.name
                    for d in af.direct_member_declarations
                    if af.dataclass_declaration.generates_construction or getattr(d, 'has_value', True)
                )
                left_anc_members.update(m for m in af.method_names if m not in af.abstract_method_names)
    effective_child_members = child_members | frozenset(left_anc_members)

    kept_stmts = _kept_mixin_body_statements(mixin.node, effective_child_members, inherited_concrete)
    if inter_refusal := _intervening_mro_refusal(
        snapshot,
        mixin,
        child,
        mixin_pos=mixin_pos,
        owner_base_syms=child_base_syms,
        kept_stmts=kept_stmts,
        extra_super_stmts=(),
    ):
        raise NeedsInput(inter_refusal, NeededInput.PROOF)

    is_dc_hier = (
        xfer_dc
        or child.facts.dataclass_declaration.generates_construction
        or any(
            s in index.classes_by_symbol and index.classes_by_symbol[s].dataclass_declaration.generates_construction
            for s in index.descendant_symbols(child.symbol)
        )
    )
    hoisted_fields: dict[str, list[str]] = {}
    hoisted_stmts: list[ast.stmt] = []
    if is_dc_hier and mixin.facts.dataclass_declaration.generates_construction and (mf_names := frozenset(n for st in mixin.node.body if (n := _dataclass_field_name(st)))):
        c_lines = child_source.splitlines(keepends=True)
        seen_kw = False
        for i, st in enumerate(child.node.body):
            if (ann_st := as_ast(st, ast.AnnAssign)) and _ast_leaf_name(ann_st.annotation) == 'KW_ONLY':
                seen_kw = True
                continue
            if not (nm := _dataclass_field_name(st)) or nm not in mf_names:
                continue
            NeedsInput.fail_if(
                seen_kw,
                f'`{child.qualname}` overrides `{mixin.qualname}` dataclass field `{nm}` after `KW_ONLY`.',
                NeededInput.PROOF,
            )
            s_ln, e_ln = statement_start_line(st), st.end_lineno or st.lineno
            hoisted_stmts.append(st)
            if ad := _following_attr_doc(child.node.body, i):
                e_ln = ad.end_lineno or ad.lineno
                hoisted_stmts.append(ad)
            hoisted_fields[nm] = list(c_lines[s_ln - 1 : e_ln])
        if hoisted_stmts and not force_field_kw_only and not (child.option('kw_only') == 'True'):
            hoisted_has_default = any(_dc_field_positional_kind(hst) == 'pos_def' for hst in hoisted_stmts)
            remaining_has_non_default = any(
                st not in hoisted_stmts and _dc_field_positional_kind(st) == 'pos_req'
                for st in child.node.body
            )
            NeedsInput.fail_if(
                hoisted_has_default and remaining_has_non_default,
                f'hoisting defaulted field override on `{child.qualname}` ahead of non-defaulted field would raise TypeError in `@dataclass`.',
                NeededInput.PROOF,
            )

    raw_field_lines, raw_other_lines = _extract_mixin_member_lines(
        mixin.node,
        mixin_source,
        effective_child_members,
        ' ' * (child.node.col_offset + 4),
        inherited_concrete=inherited_concrete,
        self_ref_reps=self_ref_reps,
        mixin_name=mixin_simple,
        hoisted_owner_fields=hoisted_fields,
        type_param_subs=type_param_subs,
        force_field_kw_only=force_field_kw_only,
    )
    field_lines = _wrap_member_lines(raw_field_lines, limit=190)
    other_lines = _wrap_member_lines(raw_other_lines, limit=190)
    NeedsInput.fail_if(
        (child.facts.dataclass_declaration.generates_construction or xfer_dc)
        and not mixin.facts.dataclass_declaration.generates_construction
        and _has_annassign_fields(mixin.node, excluded_names=effective_child_members),
        f'`{mixin.qualname}` is not a dataclass while `{child.qualname}` is a dataclass; '
        'inlining annotated attributes would turn them into dataclass fields.',
        NeededInput.PROOF,
    )
    if is_dc_hier and not force_field_kw_only and not (child.option('kw_only') == 'True'):
        mixin_has_default_dc_field = any(_dc_field_positional_kind(st) == 'pos_def' for st in kept_stmts)
        if mixin_has_default_dc_field:
            for sym_chk in (child.symbol, *index.descendant_symbols(child.symbol)):
                if sym_chk in index.classes_by_symbol:
                    oc_chk = OverlapClass.for_symbol(snapshot, sym_chk)
                    if not (oc_chk.option('kw_only') == 'True') and any(
                        _dc_field_positional_kind(cst) == 'pos_req' and cst not in hoisted_stmts
                        for cst in oc_chk.node.body
                    ):
                        raise NeedsInput(
                            f'folding defaulted field from `{mixin.qualname}` ahead of non-defaulted field on `{oc_chk.qualname}` would raise TypeError in `@dataclass`.',
                            NeededInput.PROOF,
                        )
    has_moved_dc_fields = bool(is_dc_hier and any(_dataclass_field_name(st) for st in kept_stmts))
    if has_moved_dc_fields and not _dataclass_reordering_is_order_safe(
        snapshot, mixin, child, force_field_kw_only=force_field_kw_only
    ):
        if blocking_anc := _left_dataclass_ancestor_name(snapshot, left_syms_all):
            raise NeedsInput(
                f'`{child.qualname}` inherits dataclass base `{blocking_anc}` before `{mixin.qualname}`; '
                f"inlining `{mixin.qualname}`'s fields would reorder `dataclasses.fields()` relative to `{blocking_anc}`.",
                NeededInput.PROOF,
            )

    mixin_kws = CallKeywords.of(mixin.node.keywords)
    child_kws = CallKeywords.of(child.node.keywords)
    NeedsInput.fail_if(
        mixin_kws.splats,
        f'`{mixin.qualname}` unpacks `**` class-header keywords.',
        NeededInput.PROOF,
    )
    if 'metaclass' in mixin_kws.by_name and 'metaclass' in child_kws.by_name:
        mm = ast.unparse(mixin_kws.by_name['metaclass'])
        cm = ast.unparse(child_kws.by_name['metaclass'])
        NeedsInput.fail_if(
            cm != mm,
            f'`{mixin.qualname}` declares `metaclass={mm}` while `{child.qualname}` declares `metaclass={cm}`.',
            NeededInput.PROOF,
        )
    carried_kws = tuple(
        k.node
        for k in mixin_kws.named
        if not (k.name == 'declared_name' and _is_none_const(k.value)) and k.name not in child_kws.by_name
    )
    merged_kws = (
        *(child_header.item_source_in(child_header.source, k) for k in child.node.keywords),
        *(ClassHeaderSpanSourceAuthority.item_source_in(mixin_source, k) for k in carried_kws),
    )

    edits: list[NominalSourceEdit] = []
    hdr_lines = tuple(
        _wrap_member_lines(
            child_header.with_items(tuple(rebuilt_bases), merged_kws)
            if merged_kws
            else child_header.with_base_items(tuple(rebuilt_bases)),
            limit=190,
        )
    )
    if xfer_dec_lines:
        wrapped_decs = tuple(_wrap_member_lines(xfer_dec_lines, limit=190))
        if child.node.decorator_list:
            fdl = child.node.decorator_list[0].lineno
            edits.append(
                SourceSpanEdit.from_replacement_lines(
                    file_path=child.file_path,
                    start_line=fdl,
                    end_line=fdl,
                    replacement_lines=(*wrapped_decs, child_source.splitlines(keepends=True)[fdl - 1]),
                    rationale=rationale,
                )
            )
        else:
            hdr_lines = (*wrapped_decs, *hdr_lines)

    inline_pass_folded = (
        len(child.node.body) == 1
        and is_ast(child.node.body[0], ast.Pass)
        and child.node.body[0].lineno <= child_header.end_line
        and bool(field_lines or other_lines)
    )
    if inline_pass_folded:
        comb = [*field_lines, *(['\n'] if field_lines and other_lines else []), *other_lines]
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=child.file_path,
                start_line=child_header.start_line,
                end_line=child_header.end_line,
                replacement_lines=(*hdr_lines, *comb),
                rationale=rationale,
            )
        )
    else:
        edits.extend(child_header.source_edits(hdr_lines, file_path=child.file_path, rationale=rationale))
        _append_folded_member_edits(
            edits,
            child,
            child_source,
            field_lines,
            other_lines,
            rationale,
            hoisted_owner_stmts=tuple(hoisted_stmts),
        )

    imports_to_add: tuple[str, ...] = ()
    if child.file_path != mixin.file_path:
        child_parsed = parsed_by_path[child.file_path]
        mb = _module_top_bindings(snapshot, mixin_parsed)
        cb = _module_top_bindings(snapshot, child_parsed)
        imports_to_add = _collect_cross_file_imports(
            mixin_node=mixin.node,
            mixin_module_name=mixin_parsed.module_name,
            mixin_bindings=mb,
            owner_module_name=child_parsed.module_name,
            owner_bindings=cb,
            mixin_name=mixin_simple,
            owner_name=child.facts.simple_name,
            include_decorators=bool(xfer_dec_lines),
            carried_keywords=carried_kws,
            carried_bases=tuple(promoted_nodes),
            carried_body=kept_stmts,
        )
    needs_dc_field = force_field_kw_only in (True, False) and bool(field_lines)
    return _PlannedChildFold(
        child=child,
        rebuilt_override=rebuilt_override,
        edits=tuple(edits),
        imports_to_add=imports_to_add,
        needs_dc_field_import=needs_dc_field,
    )


def _delete_class_span(source: str, node: ast.ClassDef) -> tuple[int, int]:
    raw_s, raw_e = _class_line_bounds(node)
    ms_lines = source.splitlines(keepends=True)
    prev_nb = next((i for i in range(raw_s - 1, 0, -1) if ms_lines[i - 1].strip()), 0)
    next_nb = next((i for i in range(raw_e + 1, len(ms_lines) + 1) if ms_lines[i - 1].strip()), 0)
    if not next_nb:
        return (prev_nb + 1, len(ms_lines))
    if not prev_nb:
        return (1, next_nb - 1)
    excess = (raw_s - 1 - prev_nb) + (next_nb - 1 - raw_e) - 2
    if excess <= 0:
        return (raw_s, raw_e)
    eat_after = min(next_nb - 1 - raw_e, excess)
    return (raw_s - min(raw_s - 1 - prev_nb, excess - eat_after), raw_e + eat_after)


def _exact_edits_delta(
    snapshot: CodemodSourceSnapshot,
    edits: Sequence[NominalSourceEdit],
) -> tuple[int, int]:
    lines_cache: dict[str, list[str]] = {}
    net_loc = 0
    net_chars = 0
    for edit in edits:
        for window in edit.resolved_windows(snapshot):
            phys = window.physical_edit
            fp = phys.file_path
            if fp not in lines_cache:
                lines_cache[fp] = snapshot.sources_by_file_path[fp].splitlines(keepends=True)
            old_slice = lines_cache[fp][phys.start_line - 1 : phys.end_line]
            repl = phys.replacement_lines
            net_loc += len(repl) - len(old_slice)
            net_chars += sum(len(ln) for ln in repl) - sum(len(ln) for ln in old_slice)
    return (net_loc, net_chars)


def _new_import_target_modules(import_lines: Iterable[str]) -> tuple[str, ...]:
    mods: list[str] = []
    for raw in import_lines:
        stripped = raw.strip()
        if stripped.startswith('from ') and ' import ' in stripped:
            mod = stripped[5:].split(' import ', 1)[0].strip()
            if mod and mod not in mods:
                mods.append(mod)
        elif stripped.startswith('import '):
            mod = stripped[7:].split(' as ', 1)[0].strip()
            if mod and mod not in mods:
                mods.append(mod)
    return tuple(mods)


@dataclass(frozen=True, kw_only=True)
class CollapseFieldSubsetMixinOperation(DynamicTargetLoweringOperation):
    """Collapse a net-bloating zero-method field-subset or empty compound-MI mixin into its ``2..max_children`` direct subclasses."""

    max_children: int = _DEFAULT_MAX_CHILDREN

    def source_edits_from_snapshot(self, snapshot: CodemodSourceSnapshot) -> tuple[NominalSourceEdit, ...]:
        try:
            mixin = OverlapClass.require(snapshot, self.target)
        except ValueError as exc:
            raise NeedsInput(
                f'`{self.target.qualname or self.target.target_id}` is not a rewritable `class` statement ({exc}).',
                NeededInput.OPERATION,
            ) from exc

        NeedsInput.fail_if(
            not is_field_subset_mixin_ast_candidate(mixin.node),
            f'`{mixin.qualname}` declares methods, nested classes, or unsupported statements; '
            'Paper 1 Theorem 4.7 forbids duplicating behavior across multiple subclasses.',
            NeededInput.PROOF,
        )
        index = snapshot.overlap_class_index
        direct_sub_facts = sorted(
            (
                index.classes_by_symbol[ds]
                for ds in index.descendant_symbols(mixin.symbol)
                if ds in index.classes_by_symbol and mixin.symbol in index.classes_by_symbol[ds].resolved_base_symbols
            ),
            key=lambda cf: (cf.file_path, cf.line, cf.symbol),
        )
        child_direct_member_sets = [
            frozenset(d.name for d in sf.direct_member_declarations) | frozenset(sf.method_names)
            for sf in direct_sub_facts
        ]
        callable_member_count = sum(
            1
            for st in mixin.node.body
            if isinstance(st, ast.FunctionDef)
            and not _is_abstractmethod_fn(st)
            and not all(st.name in cms for cms in child_direct_member_sets)
        )
        NeedsInput.fail_if(
            callable_member_count > 6
            or (callable_member_count > 4 and len(direct_sub_facts) > 2)
            or (callable_member_count > 2 and len(direct_sub_facts) > 4)
            or (callable_member_count > 0 and len(direct_sub_facts) > 6),
            f'`{mixin.qualname}` declares {callable_member_count} uncovered concrete callable member(s) across {len(direct_sub_facts)} direct subclasses.',
            NeededInput.PROOF,
        )
        NeedsInput.fail_if(
            len(direct_sub_facts) < 2,
            f'`{mixin.qualname}` has {len(direct_sub_facts)} direct subclass(es); '
            'use `collapse-mixin` for single-consumer mixins (requires >= 2 direct subclasses).',
            NeededInput.SOURCE_CHANGE,
        )
        NeedsInput.fail_if(
            len(direct_sub_facts) > self.max_children,
            f'`{mixin.qualname}` has {len(direct_sub_facts)} direct subclasses (> max_children={self.max_children}).',
            NeededInput.PROOF,
        )
        mixin_has_own_fields = any(isinstance(st, (ast.AnnAssign, ast.Assign)) and not _is_empty_slots_stmt(st) for st in mixin.node.body)
        is_pure_empty_inter = not mixin_has_own_fields and not mixin.facts.declares_autoregister_meta and '__registry__' not in {name_id(single_assign_target(s)) for s in mixin.node.body if isinstance(s, ast.Assign)} and not any(kw.arg in ('affix', 'metaclass') for kw in mixin.node.keywords)
        NeedsInput.fail_if(
            (r := _registered_family_refusal_reason(snapshot, mixin, allow_declared_family=is_pure_empty_inter, allow_value_family=is_pure_empty_inter, allow_autoregister=is_pure_empty_inter)),
            r,
            NeededInput.SOURCE_CHANGE,
        )
        NeedsInput.fail_if(
            (r := _open_extension_ancestor_refusal_reason(snapshot, mixin)),
            r,
            NeededInput.PROOF,
        )

        verdicts = snapshot.class_overlap_verdicts
        lineage = (mixin.symbol, *_lineage_symbols(verdicts, mixin.symbol, mixin.facts.resolved_base_symbols))
        for sym in lineage:
            if sym.rsplit('.', 1)[-1] in _FORBIDDEN_LINEAGE_TAILS:
                raise NeedsInput(
                    f'`{mixin.qualname}` inherits protected base `{sym}` and cannot be collapsed.',
                    NeededInput.PROOF,
                )
            if (anc := verdicts.ancestor(sym)) and any(
                b.rsplit('.', 1)[-1] in _FORBIDDEN_LINEAGE_TAILS for b in anc.declared_base_names
            ):
                raise NeedsInput(
                    f'`{mixin.qualname}` inherits protected lineage via `{sym}` and cannot be collapsed.',
                    NeededInput.PROOF,
                )

        if mixin.facts.dataclass_declaration.generates_construction and mixin.symbol in _inherited_from_sensitive_symbols(snapshot):
            raise NeedsInput(
                f'`{mixin.qualname}` is a shared `@dataclass` ancestor of a class calling `.inherited_from(...)`; '
                'collapsing it would remove it from `cls.__mro__` shared-field introspection.',
                NeededInput.PROOF,
            )

        parsed_by_path = _parsed_modules_by_path(snapshot)
        mixin_parsed = parsed_by_path[mixin.file_path]
        mixin_simple = mixin.facts.simple_name
        children: list[OverlapClass] = []
        bases_introspected = _direct_bases_introspected_names(snapshot)
        for sub_fact in direct_sub_facts:
            try:
                child_cls = OverlapClass.for_symbol(snapshot, sub_fact.symbol)
            except ValueError as exc:
                raise NeedsInput(
                    f'direct subclass `{sub_fact.symbol}` is not a rewritable `class` statement ({exc}).',
                    NeededInput.OPERATION,
                ) from exc
            NeedsInput.fail_if(
                child_cls.facts.simple_name in bases_introspected,
                f'`{child_cls.qualname}.__bases__` is directly introspected; collapsing `{mixin.qualname}` would alter `.__bases__`.',
                NeededInput.PROOF,
            )
            mixin_own_members = {st.name for st in mixin.node.body if isinstance(st, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if mixin_own_members:
                for sub_node in ast.walk(child_cls.node):
                    if isinstance(sub_node, ast.Attribute) and sub_node.attr in mixin_own_members and isinstance(sub_node.value, ast.Call) and isinstance(sub_node.value.func, ast.Name) and sub_node.value.func.id == 'super':
                        raise NeedsInput(f'`{child_cls.qualname}` calls `super().{sub_node.attr}` targeting `{mixin.qualname}`; cannot drop cooperative MRO target.', NeededInput.PROOF)
            children.append(child_cls)

        body_self_ref_reps: list[tuple[int, int, int, str]] = []
        if any(name_id(n) == mixin_simple for st in mixin.node.body for n in iter_ast_nodes(st, ast.Name)):
            child_names_self = [c.facts.simple_name for c in children]
            can_body_union = (
                2 <= len(children) <= 6
                and len(set(child_names_self)) == len(child_names_self)
                and not _declared_type_param_names(mixin.node)
                and not any(_declared_type_param_names(c.node) for c in children)
            )
            NeedsInput.fail_if(
                not can_body_union,
                f'`{mixin.qualname}` references itself inside its own body.',
                NeededInput.PROOF,
            )
            # Require `from __future__ import annotations` in every child file so sibling forward refs evaluate cleanly
            for c_chk in children:
                c_tree = as_ast(parsed_by_path[c_chk.file_path].module, ast.Module)
                NeedsInput.fail_if(
                    c_tree is None or not _module_has_future_annotations(c_tree),
                    f'`{mixin.qualname}` self-references in body and `{c_chk.file_path}` lacks `from __future__ import annotations`.',
                    NeededInput.PROOF,
                )
            b_parents: dict[int, ast.AST] = {}
            for pnode in ast.walk(mixin.node):
                for ch_node in ast.iter_child_nodes(pnode):
                    b_parents[id(ch_node)] = pnode
            u_self = ' | '.join(child_names_self)
            for st in mixin.node.body:
                for n in iter_ast_nodes(st, ast.Name):
                    if n.id == mixin_simple:
                        NeedsInput.fail_if(
                            not (isinstance(n.ctx, ast.Load) and _is_pure_instance_annotation_name(n, b_parents) and n.end_lineno == n.lineno and n.end_col_offset is not None),
                            f'`{mixin.qualname}` references itself as a runtime value inside its own body.',
                            NeededInput.PROOF,
                        )
                        assert n.end_col_offset is not None
                        par_b = b_parents.get(id(n))
                        rep_b = f'({u_self})' if (isinstance(par_b, ast.Attribute) or (isinstance(par_b, ast.Subscript) and par_b.value is n)) else u_self
                        body_self_ref_reps.append((n.lineno, n.col_offset, n.end_col_offset, rep_b))

        rationale_preview = self.rationale_text(
            f'Collapses net-bloating field-subset/micro-mixin `{mixin.qualname}` into its '
            f'{len(children)} direct subclass(es) and deletes `{mixin.qualname}` (zero shims).'
        )
        nb_refusal, ann_byte_reps_by_fp, ann_extra_imports_by_fp, ext_importer_fps = _plan_non_base_annotation_and_all_redirects(
            snapshot, mixin, mixin_parsed, children, parsed_by_path, rationale_preview
        )
        NeedsInput.fail_if(nb_refusal, nb_refusal, NeededInput.SOURCE_CHANGE)
        if body_self_ref_reps:
            imp_graph = snapshot.class_overlap_verdicts.module_imports
            sib_edges: set[tuple[str, str]] = set()
            for dst_child in children:
                dst_fp = dst_child.file_path
                dst_pm = parsed_by_path[dst_fp]
                dst_bind = _module_top_bindings(snapshot, dst_pm)
                for sib_child in children:
                    if sib_child.file_path == dst_fp:
                        continue
                    sname = sib_child.facts.simple_name
                    smod = parsed_by_path[sib_child.file_path].module_name
                    if sname in dst_bind.all_bound:
                        same_b = any(
                            isinstance(im, ast.ImportFrom)
                            and ((res := dst_bind._resolve_import_from_module(im)) == smod or res.endswith(f'.{smod}'))
                            and any((a.asname or a.name) == sname and a.name == sname for a in im.names)
                            for im in dst_bind.import_nodes
                        )
                        NeedsInput.fail_if(not same_b, f'`{dst_fp}` already binds `{sname}` to another symbol.', NeededInput.PROOF)
                        continue
                    NeedsInput.fail_if(
                        (smod in imp_graph.imports and dst_pm.module_name in imp_graph.reachable(smod)) or (smod, dst_pm.module_name) in sib_edges,
                        f'body self-reference union across `{dst_pm.module_name}` and `{smod}` would close an import cycle.',
                        NeededInput.PROOF,
                    )
                    sib_edges.add((dst_pm.module_name, smod))
                    imp_ln = f'from {smod} import {sname}'
                    if imp_ln not in ann_extra_imports_by_fp.setdefault(dst_fp, []):
                        ann_extra_imports_by_fp[dst_fp].append(imp_ln)
        NeedsInput.fail_if(
            (r := _string_import_refusal_reason(snapshot, mixin_parsed.module_name, mixin_simple)),
            r,
            NeededInput.PROOF,
        )
        NeedsInput.fail_if(
            (
                r := _non_direct_import_refusal_reason(
                    snapshot,
                    {mixin_parsed.module_name: frozenset({mixin_simple})},
                    {mixin_simple: mixin.file_path},
                )
            ),
            r,
            NeededInput.PROOF,
        )
        short_mod = mixin_parsed.module_name.rsplit('.', 1)[-1]
        for parsed in _snapshot_modules_by_token(snapshot).get(mixin_simple, ()):
            if parsed.module_name != mixin_parsed.module_name and short_mod in parsed.source:
                try:
                    _SourceModuleObjectReads.of(
                        parsed,
                        PythonModulePathIdentity.from_retained_name(Path(parsed.file_path), parsed.module_name),
                        source_module_name=mixin_parsed.module_name,
                        moved_names=frozenset({mixin_simple}),
                        file_path=parsed.file_path,
                        selector_context=snapshot,
                    )
                except ValueError as exc:
                    raise NeedsInput(
                        f'module `{mixin_parsed.module_name}` escapes as a module object ({exc}).',
                        NeededInput.PROOF,
                    ) from exc

        mixin_source = snapshot.sources_by_file_path[mixin.file_path]
        mixin_base_syms = _base_symbol_map(snapshot, mixin)
        mixin_tparams = _declared_type_param_names(mixin.node)
        rationale = self.rationale_text(
            f'Collapses net-bloating zero-method field-subset mixin `{mixin.qualname}` into its '
            f'{len(children)} direct subclass(es) and deletes `{mixin.qualname}` (zero shims).'
        )

        planned_folds: list[_PlannedChildFold] = []
        overrides: dict[str, tuple[str, ...]] = {}
        for child in children:
            fold = _plan_single_child_fold(
                snapshot,
                mixin,
                mixin_source,
                mixin_parsed,
                mixin_base_syms,
                mixin_tparams,
                child,
                parsed_by_path,
                rationale,
                self_ref_reps=tuple(body_self_ref_reps),
            )
            planned_folds.append(fold)
            overrides[child.symbol] = fold.rebuilt_override

        c3_ok, c3_broken = _all_children_c3_consistent(
            snapshot, overrides, [c.symbol for c in children]
        )
        NeedsInput.fail_if(
            not c3_ok,
            f'collapsing `{mixin.qualname}` across {len(children)} subclass(es) produces an inconsistent C3 MRO for `{c3_broken}`.',
            NeededInput.PROOF,
        )

        edits: list[NominalSourceEdit] = []
        for fold in planned_folds:
            edits.extend(fold.edits)

        del_s, del_e = _delete_class_span(mixin_source, mixin.node)
        edits.append(
            SourceSpanEdit.from_replacement_lines(
                file_path=mixin.file_path,
                start_line=del_s,
                end_line=del_e,
                replacement_lines=(),
                rationale=rationale,
            )
        )

        imports_by_file: dict[str, list[str]] = defaultdict(list)
        needs_dc_field_files: set[str] = set()
        for fold in planned_folds:
            fp = fold.child.file_path
            for imp_line in fold.imports_to_add:
                if imp_line not in imports_by_file[fp]:
                    imports_by_file[fp].append(imp_line)
            if fold.needs_dc_field_import:
                needs_dc_field_files.add(fp)

        import_graph = verdicts.module_imports
        for fp_extra, extra_imps in ann_extra_imports_by_fp.items():
            for imp_ln in extra_imps:
                if imp_ln not in imports_by_file[fp_extra]:
                    imports_by_file[fp_extra].append(imp_ln)

        for fp in sorted(set(imports_by_file) | needs_dc_field_files | {c.file_path for c in children} | ext_importer_fps):
            target_parsed = parsed_by_path[fp]
            target_mod = as_ast(target_parsed.module, ast.Module)
            if not target_mod:
                continue
            tb = _module_top_bindings(snapshot, target_parsed)
            file_imports = list(imports_by_file.get(fp, ()))
            if fp in needs_dc_field_files and 'field' not in tb.all_bound:
                if 'from dataclasses import field' not in file_imports:
                    file_imports.append('from dataclasses import field')

            if fp != mixin.file_path:
                for new_mod in _new_import_target_modules(file_imports):
                    if new_mod == target_parsed.module_name:
                        continue
                    if new_mod in import_graph.imports and target_parsed.module_name in import_graph.reachable(new_mod):
                        raise NeedsInput(
                            f'inlining `{mixin.qualname}` into `{target_parsed.module_name}` would import '
                            f'`{new_mod}` in an import cycle.',
                            NeededInput.PROOF,
                        )
                _apply_cross_file_import_edits(
                    edits=edits,
                    mixin_module_name=mixin_parsed.module_name,
                    owner_file_path=fp,
                    owner_source=snapshot.sources_by_file_path[fp],
                    owner_mod=target_mod,
                    owner_bindings=tb,
                    mixin_name=mixin_simple,
                    imports_to_add=tuple(file_imports),
                    rationale=rationale,
                )
            elif file_imports:
                edits.extend(
                    _merge_or_append_import_lines_edits(
                        fp,
                        snapshot.sources_by_file_path[fp],
                        target_mod,
                        tb.import_nodes,
                        tuple(file_imports),
                        frozenset(),
                        rationale,
                    )
                )

        if ann_byte_reps_by_fp:
            # Ensure zero line overlap with existing structural/import edits
            touched_lines_by_fp: dict[str, set[int]] = defaultdict(set)
            for ed in edits:
                for win in ed.resolved_windows(snapshot):
                    pe = win.physical_edit
                    touched_lines_by_fp[pe.file_path].update(range(pe.start_line, pe.end_line + 1))
            for fp_ann, breps in sorted(ann_byte_reps_by_fp.items()):
                fp_src = snapshot.sources_by_file_path[fp_ann]
                fp_lines = fp_src.splitlines(keepends=True)
                offs = _line_byte_offsets(fp_src)
                # Group byte replacements by Affected line span
                reps_by_line_span: dict[tuple[int, int], list[tuple[int, int, str]]] = defaultdict(list)
                for sb, eb, rtxt in sorted(breps, key=lambda it: (it[0], it[1])):
                    # find 1-based start_line and end_line
                    sl = next(i for i in range(1, len(offs)) if offs[i] > sb)
                    el = next(i for i in range(sl, len(offs)) if offs[i] >= eb)
                    if sl != el:
                        # multi-line __all__ or annotation
                        pass
                    reps_by_line_span[(sl, el)].append((sb, eb, rtxt))
                # Merge overlapping line spans if multiple annotations sit on the same line
                merged_spans: list[tuple[int, int, list[tuple[int, int, str]]]] = []
                for (sl, el), grp in sorted(reps_by_line_span.items()):
                    if merged_spans and sl <= merged_spans[-1][1]:
                        psl, pel, pgrp = merged_spans[-1]
                        merged_spans[-1] = (psl, max(pel, el), pgrp + grp)
                    else:
                        merged_spans.append((sl, el, list(grp)))
                for sl, el, grp in merged_spans:
                    if any(ln in touched_lines_by_fp[fp_ann] for ln in range(sl, el + 1)):
                        raise NeedsInput(
                            f'annotation/`__all__` rewrite in `{fp_ann}:{sl}` overlaps structural edit span.',
                            NeededInput.PROOF,
                        )
                    span_sb = offs[sl - 1]
                    span_eb = offs[el]
                    chunk = fp_src[span_sb:span_eb]
                    ordered = sorted(grp, key=lambda it: (it[0], it[1]))
                    prev_e = -1
                    parts: list[str] = []
                    cur_c = 0
                    for sb, eb, rtxt in ordered:
                        rel_s, rel_e = sb - span_sb, eb - span_sb
                        if rel_s < prev_e:
                            raise NeedsInput(f'overlapping annotation spans in `{fp_ann}:{sl}`.', NeededInput.PROOF)
                        parts.append(chunk[cur_c:rel_s])
                        parts.append(rtxt)
                        cur_c = rel_e
                        prev_e = rel_e
                    parts.append(chunk[cur_c:])
                    new_chunk = ''.join(parts)
                    edits.append(
                        SourceSpanEdit.from_replacement_lines(
                            file_path=fp_ann,
                            start_line=sl,
                            end_line=el,
                            replacement_lines=tuple(new_chunk.splitlines(keepends=True)),
                            rationale=rationale,
                        )
                    )

        net_loc, net_chars = _exact_edits_delta(snapshot, edits)
        non_compressing = net_loc > 24
        NeedsInput.fail_if(
            non_compressing,
            f'collapsing `{mixin.qualname}` across {len(children)} subclass(es) is non-compressing '
            f'(net_loc={net_loc:+d}, net_chars={net_chars:+d}); keeping shared base.',
            NeededInput.PROOF,
        )
        return tuple(edits)


__all__ = (
    'CollapseFieldSubsetMixinOperation',
    'is_field_subset_mixin_ast_candidate',
)
